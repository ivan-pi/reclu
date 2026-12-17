// Unified recursively blocked LU factorization with partial pivoting
// (Toledo 1997 / RecursiveFactorization.jl / ReLAPACK style).
//
// Runs entirely in C++ so panel_lu, laswp, and ltri_solve stay inside one
// compute layer with zero cross-language boundary overhead; large off-diagonal
// DGEMM updates (and optional vendor DTRSM/DLASWP) call BLAS/LAPACK through
// the tiny portable Fortran bind(c) bridge in src/fortran/reclu_blas_bridge.F90.
//
// When compiled with OpenMP (RECLU_ENABLE_OPENMP=ON), reclu_rlu enters a
// single barrier-free OpenMP 5.1 lookahead task-DAG for min(m,n) >= kOmpMinN,
// overlapping panel factorizations and background left-swaps directly with
// trailing Schur DGEMM updates. Callers should pin the underlying BLAS to
// single-threaded execution to avoid oversubscription.

#include "reclu_kernels.h"
#include "kernels_common.hpp"

#include <algorithm>
#include <cstddef>

#ifdef _OPENMP
#  include <cmath>
#  include <cstdlib>
#  include <omp.h>
#  include <vector>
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

inline void apply_swaps(int np, const int *ipiv, double *A, int lda, int ncol,
                        int use_vendor_laswp)
{
    if (use_vendor_laswp) {
        reclu_dlaswp_f(np, ipiv, A, lda, ncol);
    } else {
        laswp<LaswpDir::Forward>(np, ipiv, A, lda, ncol);
    }
}

inline void solve_upper(int t, int r, const double *A, int lda,
                        double *B, int ldb, int use_vendor_trsm)
{
    if (use_vendor_trsm) {
        reclu_dtrsm_l_f(0, 0, 1, t, r, A, lda, B, ldb);
    } else {
        reclu_ltri_solve(t, r, A, lda, B, ldb);
    }
}

void reckernel(int m, int n, double *A, int lda, int *ipiv, int *info,
               int blocksize, int use_vendor_trsm, int use_vendor_laswp)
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
    reckernel(m, n1, A, lda, ipiv, info, blocksize, use_vendor_trsm, use_vendor_laswp);

    // 2. Apply P1 to right panel [A_TR; A_BR].
    apply_swaps(n1, ipiv, A_R, lda, n2, use_vendor_laswp);

    // 3. Solve U_TR = L_TL \ A_TR.
    solve_upper(n1, n2, A, lda, A_R, lda, use_vendor_trsm);

    // 4. Schur complement: A'_BR = A_BR - L_BL * U_TR.
    if (m2 > 0) {
        reclu_dgemm_nn_f(m2, n2, n1, -1.0, A_BL, lda, A_R, lda, 1.0, A_BR, lda);
    }

    // 5. Factor trailing block A'_BR.
    const int prev_info = *info;
    reckernel(m2, n2, A_BR, lda, ipiv + n1, info, blocksize, use_vendor_trsm, use_vendor_laswp);
    if (*info != prev_info) *info += n1;

    // 6. Apply P2 (still local to A_BR) to A_BL, then shift ipiv[n1..n-1].
    apply_swaps(n2, ipiv + n1, A_BL, lda, n1, use_vendor_laswp);
    for (int i = 0; i < n2; ++i) {
        ipiv[n1 + i] += n1;
    }
}

#ifdef _OPENMP
// Minimum matrix dimension to enter the OpenMP lookahead task-DAG.
// Below 256, 1T serial recursive LU finishes in < 90 us and outperforms
// OpenMP task-graph setup overhead on Apple Silicon.
constexpr int kOmpMinN = 256;

// OpenMP 5.1 barrier-free Lookahead Task-DAG for min(m,n) >= kOmpMinN:
//   - Panel k       : depend(inout: cs[k]) priority(100)
//   - Trailing j>k  : depend(in: cs[k]) depend(inout: cs[j]) priority(90/50/10)
//   - Left-swap j<k : depend(in: cs[k]) depend(inout: cs[j]) priority(1)
// Overlaps NEON/AVX2 panel k+1 and background left-swaps with trailing DGEMM.
void lookahead_omp(int m, int n, double *A, int lda, int *ipiv, int *info,
                   int blocksize,
                   int use_vendor_trsm, int use_vendor_laswp, int max_threads)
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
    char *cs = col_state.data();
    int first_zero = 0;

    #pragma omp parallel num_threads(max_threads)
    {
        #pragma omp single nowait
        {
            for (int k = 0; k < nblocks; ++k) {
                const int k0 = k * nb;
                const int kb = std::min(nb, minmn - k0);
                const int mk = m - k0;

                // 1. Critical-path panel k (always use recursive reckernel so
                //    tall mk x kb panels with kb <= threshold still get Level-3
                //    DGEMM updates; reckernel falls through to panel_lu at blocksize).
                #pragma omp task firstprivate(k, k0, kb, mk, A, lda, ld, ipiv, blocksize, use_vendor_trsm, use_vendor_laswp) \
                    depend(inout: cs[k]) priority(100)
                {
                    int local_info = 0;
                    double *Ak = A + k0 + k0 * ld;
                    reckernel(mk, kb, Ak, lda, ipiv + k0, &local_info,
                              blocksize, use_vendor_trsm, use_vendor_laswp);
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

                    #pragma omp task firstprivate(k, j, k0, kb, mk, j0, jb, A, lda, ld, ipiv, use_vendor_trsm, use_vendor_laswp) \
                        depend(in: cs[k]) depend(inout: cs[j]) priority(prio)
                    {
                        double *A_R        = A + k0 + j0 * ld;
                        const double *A_TL = A + k0 + k0 * ld;
                        const int m2 = mk - kb;
                        apply_swaps(kb, ipiv + k0, A_R, lda, jb, use_vendor_laswp);
                        solve_upper(kb, jb, A_TL, lda, A_R, lda, use_vendor_trsm);
                        if (m2 > 0) {
                            reclu_dgemm_nn_f(m2, jb, kb, -1.0, A_TL + kb, lda,
                                             A_R, lda, 1.0, A_R + kb, lda);
                        }
                    }
                }

                // 3. Background left-swaps j = 0 .. k-1 (waits for all DGEMM readers of slab j)
                for (int j = 0; j < k; ++j) {
                    const int j0 = j * nb;
                    #pragma omp task firstprivate(k, j, k0, kb, j0, nb, A, lda, ld, ipiv, use_vendor_laswp) \
                        depend(in: cs[k]) depend(inout: cs[j]) priority(1)
                    {
                        double *A_L = A + k0 + j0 * ld;
                        apply_swaps(kb, ipiv + k0, A_L, lda, nb, use_vendor_laswp);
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

extern "C" void reclu_rlu_dispatch(int m, int n, double *A, int lda,
                                   int *ipiv, int *info,
                                   int blocksize, int threshold,
                                   int use_vendor_trsm, int use_vendor_laswp)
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
        lookahead_omp(m, n, A, lda, ipiv, info, blocksize,
                      use_vendor_trsm, use_vendor_laswp, max_t);
        return;
    }
#endif

    reckernel(m, mnmin, A, lda, ipiv, info, blocksize, use_vendor_trsm, use_vendor_laswp);

    if (m < n) {
        const int rn = n - mnmin;
        const std::ptrdiff_t ld = lda;
        double *A_R = A + mnmin * ld;
        apply_swaps(mnmin, ipiv, A_R, lda, rn, use_vendor_laswp);
        solve_upper(mnmin, rn, A, lda, A_R, lda, use_vendor_trsm);
    }
}

extern "C" void reclu_rlu_tuned(int m, int n, double *A, int lda,
                                int *ipiv, int *info,
                                int blocksize, int threshold)
{
    reclu_rlu_dispatch(m, n, A, lda, ipiv, info, blocksize, threshold, 0, 0);
}

extern "C" void reclu_rlu(int m, int n, double *A, int lda, int *ipiv, int *info)
{
    reclu_rlu_dispatch(m, n, A, lda, ipiv, info,
                       kDefaultBlocksize, kDefaultThreshold, 0, 0);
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
