// Unified recursively blocked LU factorization with partial pivoting
// (Toledo 1997 / RecursiveFactorization.jl / ReLAPACK style).
//
// Runs entirely in C++ so panel_lu, laswp, and ltri_solve stay inside one
// compute layer with zero cross-language boundary overhead; large off-diagonal
// DGEMM updates call BLAS through the tiny portable Fortran bind(c) bridge in
// src/fortran/reclu_blas_bridge.F90.
//
// When compiled with OpenMP (RECLU_ENABLE_OPENMP=ON), reclu_rlu enters a
// single barrier-free OpenMP 5.1 lookahead task-DAG for min(m,n) >= kOmpMinN,
// overlapping panel factorizations and background left-swaps directly with
// trailing Schur DGEMM updates. When built with CMake against OpenBLAS, MKL,
// or Apple Accelerate, lookahead_omp automatically guards and restores 1T
// inner BLAS execution via RAII (opt out via RECLU_OMP_BLAS_GUARD=0).

#include "reclu_kernels.h"
#include "kernels_common.hpp"

#include <algorithm>
#include <cstddef>

#ifdef _OPENMP
#  include <cmath>
#  include <cstdlib>
#  include <omp.h>
#  include <vector>
#  if defined(__APPLE__)
#    include <dlfcn.h>
#  else
#    if defined(RECLU_HAS_MKL_THREADING)
extern "C" int MKL_Set_Num_Threads_Local(int) __attribute__((weak));
#    elif defined(RECLU_HAS_OPENBLAS_THREADING)
extern "C" {
int  openblas_get_num_threads(void) __attribute__((weak));
void openblas_set_num_threads(int)  __attribute__((weak));
}
#    endif
#  endif
#endif

namespace {

// Default tuning knobs (tuned on Apple M2 Pro via bench_crossover/crossover_demo):
// the 4-column register-blocked micro-panel reaches ~24-30 GFLOP/s, so skipping
// recursion up to n = 72 and using 24-column leaf panels hits peak throughput
// across both small and medium/large matrices.
constexpr int kDefaultBlocksize = 24;
constexpr int kDefaultThreshold = 72;

inline int nsplit(int n) {
    constexpr int k  = 16;
    constexpr int k2 = k / 2;
    return (n >= k) ? (((n + k2) / k) * k2) : (n / 2);
}

enum class LaswpDir { Forward, Reverse };

// Cache-blocked row interchanges (DLASWP-equivalent, JB = 32 columns).
template <LaswpDir Dir>
inline void laswp(int np, const int * RECLU_RESTRICT ipiv,
                  double * RECLU_RESTRICT A, std::ptrdiff_t lda, int ncol)
{
    if (np <= 0 || ncol <= 0) return;

    constexpr int JB = 32;
    for (int j0 = 0; j0 < ncol; j0 += JB) {
        const int width = (ncol - j0 < JB) ? (ncol - j0) : JB;
        double *base = A + j0 * lda;
        auto swap_row = [&](int i) {
            const int ip = ipiv[i] - 1;
            if (ip == i) return;
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double tmp = c[i];
                c[i]  = c[ip];
                c[ip] = tmp;
            }
        };
        if constexpr (Dir == LaswpDir::Forward) {
            for (int i = 0; i < np; ++i) swap_row(i);
        } else {
            for (int i = np - 1; i >= 0; --i) swap_row(i);
        }
    }
}

void reckernel(int m, int n, double *A, int lda, int *ipiv, int *info,
               int blocksize)
{
    if (n <= std::max(blocksize, 1)) {
        int local_info = 0;
        reclu_panel_lu_nocheck(m, n, A, lda, ipiv, &local_info);
        if (*info == 0 && local_info != 0) *info = local_info;
        return;
    }

    const int n1 = nsplit(n);
    const int n2 = n - n1;
    const int m2 = m - n1;
    const std::ptrdiff_t ld = lda;

    double *A_R  = A + n1 * ld;
    double *A_BL = A + n1;
    double *A_BR = A_R + n1;

    // 1. Factor left panel [A_TL; A_BL].
    reckernel(m, n1, A, lda, ipiv, info, blocksize);

    // 2. Apply P1 to right panel [A_TR; A_BR].
    laswp<LaswpDir::Forward>(n1, ipiv, A_R, lda, n2);

    // 3. Solve U_TR = L_TL \ A_TR.
    reclu_ltri_solve(n1, n2, A, lda, A_R, lda);

    // 4. Schur complement: A'_BR = A_BR - L_BL * U_TR.
    if (m2 > 0) {
        reclu_dgemm_nn_f(m2, n2, n1, -1.0, A_BL, lda, A_R, lda, 1.0, A_BR, lda);
    }

    // 5. Factor trailing block A'_BR.
    const int prev_info = *info;
    reckernel(m2, n2, A_BR, lda, ipiv + n1, info, blocksize);
    if (*info != prev_info) *info += n1;

    // 6. Apply P2 (still local to A_BR) to A_BL, then shift ipiv[n1..n-1].
    laswp<LaswpDir::Forward>(n2, ipiv + n1, A_BL, lda, n1);
    for (int i = 0; i < n2; ++i) {
        ipiv[n1 + i] += n1;
    }
}

#ifdef _OPENMP
// Minimum matrix dimension to enter the OpenMP lookahead task-DAG.
// Below 256, 1T serial recursive LU finishes in < 90 us and outperforms
// OpenMP task-graph setup overhead on Apple Silicon.
constexpr int kOmpMinN = 256;

inline bool omp_blas_guard_enabled()
{
    static const bool enabled = []() {
        const char *val = std::getenv("RECLU_OMP_BLAS_GUARD");
        if (!val || !val[0]) return true;
        return std::atoi(val) != 0;
    }();
    return enabled;
}

// Process-global RAII guard (OpenBLAS / Apple Accelerate): pins vendor BLAS to
// 1 thread on the entering thread before `#pragma omp parallel` and restores
// the previous setting on exit. Weak / dlsym symbol resolution keeps libreclu.a
// linkable against other BLAS libraries (e.g. Netlib libblas.a in xlintstd).
struct BlasGlobalSingleThreadGuard {
    int  prev_   = 0;
    bool active_ = false;
#  if defined(__APPLE__) && defined(RECLU_HAS_ACCELERATE_THREADING)
    int  (*restore_)(int) = nullptr;
#  elif defined(__APPLE__) && defined(RECLU_HAS_OPENBLAS_THREADING)
    void (*restore_)(int) = nullptr;
#  endif

    explicit BlasGlobalSingleThreadGuard([[maybe_unused]] bool enable)
    {
#  if defined(__APPLE__) && defined(RECLU_HAS_ACCELERATE_THREADING)
        if (!enable) return;
        static auto get_fn = reinterpret_cast<int (*)(void)>(dlsym(RTLD_DEFAULT, "BLASGetThreading"));
        static auto set_fn = reinterpret_cast<int (*)(int)>(dlsym(RTLD_DEFAULT, "BLASSetThreading"));
        if (!get_fn || !set_fn) return;
        constexpr int kSingleThreaded = 1; // BLAS_THREADING_SINGLE_THREADED
        prev_ = get_fn();
        if (prev_ != kSingleThreaded) {
            set_fn(kSingleThreaded);
            restore_ = set_fn;
            active_  = true;
        }
#  elif defined(__APPLE__) && defined(RECLU_HAS_OPENBLAS_THREADING)
        if (!enable) return;
        static auto get_fn = reinterpret_cast<int (*)(void)>(dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
        static auto set_fn = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));
        if (!get_fn || !set_fn) return;
        prev_ = get_fn();
        if (prev_ > 1) {
            set_fn(1);
            restore_ = set_fn;
            active_  = true;
        }
#  elif defined(RECLU_HAS_OPENBLAS_THREADING)
        if (!enable || !openblas_get_num_threads || !openblas_set_num_threads) return;
        prev_ = openblas_get_num_threads();
        if (prev_ > 1) {
            openblas_set_num_threads(1);
            active_ = true;
        }
#  endif
    }

    ~BlasGlobalSingleThreadGuard()
    {
        if (!active_) return;
#  if defined(__APPLE__) && (defined(RECLU_HAS_ACCELERATE_THREADING) || defined(RECLU_HAS_OPENBLAS_THREADING))
        restore_(prev_);
#  elif defined(RECLU_HAS_OPENBLAS_THREADING)
        openblas_set_num_threads(prev_);
#  endif
    }

    BlasGlobalSingleThreadGuard(const BlasGlobalSingleThreadGuard&) = delete;
    BlasGlobalSingleThreadGuard& operator=(const BlasGlobalSingleThreadGuard&) = delete;
};

// Per-thread RAII guard (Intel MKL): pins each OpenMP worker thread's local
// MKL thread count to 1 without disturbing unrelated threads in the process.
struct BlasThreadLocalSingleThreadGuard {
    int  prev_   = 0;
    bool active_ = false;

    explicit BlasThreadLocalSingleThreadGuard([[maybe_unused]] bool enable)
    {
#  if !defined(__APPLE__) && defined(RECLU_HAS_MKL_THREADING)
        if (!enable || !MKL_Set_Num_Threads_Local) return;
        prev_   = MKL_Set_Num_Threads_Local(1);
        active_ = true;
#  endif
    }

    ~BlasThreadLocalSingleThreadGuard()
    {
        if (!active_) return;
#  if !defined(__APPLE__) && defined(RECLU_HAS_MKL_THREADING)
        MKL_Set_Num_Threads_Local(prev_);
#  endif
    }

    BlasThreadLocalSingleThreadGuard(const BlasThreadLocalSingleThreadGuard&) = delete;
    BlasThreadLocalSingleThreadGuard& operator=(const BlasThreadLocalSingleThreadGuard&) = delete;
};

// OpenMP 5.1 barrier-free Lookahead Task-DAG for min(m,n) >= kOmpMinN:
//   - Panel k       : depend(inout: cs[k]) priority(100)
//   - Trailing j>k  : depend(in: cs[k]) depend(inout: cs[j]) priority(90/50/10)
//   - Left-swap j<k : depend(in: cs[k]) depend(inout: cs[j]) priority(1)
// Overlaps NEON/AVX2 panel k+1 and background left-swaps with trailing DGEMM.
void lookahead_omp(int m, int n, double *A, int lda, int *ipiv, int *info,
                   int blocksize, int max_threads)
{
    const int minmn = std::min(m, n);
    // Smooth, conservative slab width NB (multiple of 16):
    //   - Expose >= ~3*max_threads slabs for lookahead concurrency.
    //   - Smooth floor ~2.5*sqrt(minmn) clamped to [64, 192] keeps DGEMM k
    //     healthy on high-core-count CPUs (e.g. 18-core Apple M5) while leaving
    //     L2 cache headroom for resident application data.
    //   - Conservative cap at 352 stays below the 384..512 L2 eviction cliff.
    const int ai_floor = std::max(
        64, std::min(192, ((static_cast<int>(2.5 * std::sqrt(static_cast<double>(minmn))) + 8) / 16) * 16));
    const int raw_nb = minmn / std::max(6, 3 * max_threads);
    int nb = std::max(ai_floor, std::min(352, ((raw_nb + 15) / 16) * 16));
    static const int env_nb = []() {
        const char *val = std::getenv("RECLU_OMP_NB");
        if (!val) return 0;
        const int req = std::atoi(val);
        return req > 0 ? req : 0;
    }();
    if (env_nb > 0) nb = env_nb;

    const int nblocks = (minmn + nb - 1) / nb;
    const int nslabs  = nblocks + (n > minmn ? 1 : 0);
    const std::ptrdiff_t ld = lda;

    std::vector<char> col_state(static_cast<std::size_t>(nslabs) + 1, 0);
    [[maybe_unused]] char *cs = col_state.data();
    int first_zero = 0;

    const bool guard_enabled = omp_blas_guard_enabled();
    BlasGlobalSingleThreadGuard global_blas_guard(guard_enabled);

    // Note: `#pragma omp single` (without `nowait`) ensures every worker thread
    // completes all lookahead tasks before destroying `local_blas_guard`.
    #pragma omp parallel num_threads(max_threads)
    {
        BlasThreadLocalSingleThreadGuard local_blas_guard(guard_enabled);

        #pragma omp single
        {
            for (int k = 0; k < nblocks; ++k) {
                const int k0 = k * nb;
                const int kb = std::min(nb, minmn - k0);
                const int mk = m - k0;

                // 1. Critical-path panel k (always use recursive reckernel so
                //    tall mk x kb panels with kb <= threshold still get Level-3
                //    DGEMM updates; reckernel falls through to panel_lu at blocksize).
                #pragma omp task default(shared) firstprivate(k0, kb, mk) \
                    depend(inout: cs[k]) priority(100)
                {
                    int local_info = 0;
                    double *Ak = A + k0 + k0 * ld;
                    reckernel(mk, kb, Ak, lda, ipiv + k0, &local_info, blocksize);
                    if (local_info != 0) {
                        #pragma omp critical
                        {
                            if (first_zero == 0 || k0 + local_info < first_zero)
                                first_zero = k0 + local_info;
                        }
                    }
                }

                // 2. Trailing slabs j = k+1 .. nslabs-1 (including wide-matrix tail)
                for (int j = k + 1; j < nslabs; ++j) {
                    const bool is_extra = (j == nblocks);
                    const int j0   = is_extra ? minmn : j * nb;
                    const int jb   = is_extra ? (n - minmn) : std::min(nb, minmn - j0);
                    const int prio = is_extra ? 5 : (j == k + 1 ? 90 : (j == k + 2 ? 50 : 10));

                    #pragma omp task default(shared) firstprivate(k0, kb, mk, j0, jb) \
                        depend(in: cs[k]) depend(inout: cs[j]) priority(prio)
                    {
                        double *A_R        = A + k0 + j0 * ld;
                        const double *A_TL = A + k0 + k0 * ld;
                        const int m2 = mk - kb;
                        laswp<LaswpDir::Forward>(kb, ipiv + k0, A_R, lda, jb);
                        reclu_ltri_solve(kb, jb, A_TL, lda, A_R, lda);
                        if (m2 > 0) {
                            reclu_dgemm_nn_f(m2, jb, kb, -1.0, A_TL + kb, lda,
                                             A_R, lda, 1.0, A_R + kb, lda);
                        }
                    }
                }

                // 3. Background left-swaps j = 0 .. k-1 (waits for all DGEMM readers of slab j)
                for (int j = 0; j < k; ++j) {
                    const int j0 = j * nb;
                    #pragma omp task default(shared) firstprivate(k0, kb, j0) \
                        depend(in: cs[k]) depend(inout: cs[j]) priority(1)
                    {
                        double *A_L = A + k0 + j0 * ld;
                        laswp<LaswpDir::Forward>(kb, ipiv + k0, A_L, lda, nb);
                    }
                }
            }
            #pragma omp taskwait
        }
    }

    // Shift local panel pivot indices to global 1-based row indices.
    for (int k = 1; k < nblocks; ++k) {
        const int k0 = k * nb;
        const int kb = std::min(nb, minmn - k0);
        for (int i = 0; i < kb; ++i) ipiv[k0 + i] += k0;
    }
    *info = first_zero;
}
#endif // _OPENMP

} // namespace

extern "C" void reclu_rlu_tuned(int m, int n, double *A, int lda,
                                int *ipiv, int *info,
                                int blocksize, int threshold)
{
    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (m < 1 ? 1 : m)) {
        *info = -4;
    }
    if (*info != 0) return;

    const int mnmin = std::min(m, n);
    if (mnmin <= 0) return;

    if (mnmin <= threshold) {
        reclu_panel_lu_nocheck(m, n, A, lda, ipiv, info);
        return;
    }

#ifdef _OPENMP
    const int max_t = omp_get_max_threads();
    if (mnmin >= kOmpMinN && max_t > 1 && !omp_in_parallel()) {
        lookahead_omp(m, n, A, lda, ipiv, info, blocksize, max_t);
        return;
    }
#endif

    reckernel(m, mnmin, A, lda, ipiv, info, blocksize);

    if (m < n) {
        const int rn = n - mnmin;
        const std::ptrdiff_t ld = lda;
        double *A_R = A + mnmin * ld;
        laswp<LaswpDir::Forward>(mnmin, ipiv, A_R, lda, rn);
        reclu_ltri_solve(mnmin, rn, A, lda, A_R, lda);
    }
}

extern "C" void reclu_rlu(int m, int n, double *A, int lda, int *ipiv, int *info)
{
    reclu_rlu_tuned(m, n, A, lda, ipiv, info,
                    kDefaultBlocksize, kDefaultThreshold);
}

// ============================================================================
// Cache-blocked row interchanges (DLASWP-equivalent, JB = 32 columns).
// ============================================================================

extern "C" void reclu_laswp(int np, const int * RECLU_RESTRICT ipiv,
                            double * RECLU_RESTRICT A, int lda, int ncol)
{
    laswp<LaswpDir::Forward>(np, ipiv, A, lda, ncol);
}

extern "C" void reclu_laswp_rev(int np, const int * RECLU_RESTRICT ipiv,
                                double * RECLU_RESTRICT A, int lda, int ncol)
{
    laswp<LaswpDir::Reverse>(np, ipiv, A, lda, ncol);
}
