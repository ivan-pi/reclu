// Unified recursively blocked LU factorization with partial pivoting
// (Toledo 1997 / RecursiveFactorization.jl / ReLAPACK style).
//
// Runs entirely in C++ so panel_lu, laswp, and ltri_solve stay inside one
// compute layer with zero cross-language boundary overhead; large off-diagonal
// DGEMM updates (and optional vendor DTRSM/DLASWP) call BLAS/LAPACK through
// the tiny portable Fortran bind(c) bridge in src/fortran/reclu_blas_bridge.F90.
//
// When compiled with OpenMP (RECLU_ENABLE_OPENMP=ON), reclu_rlu enters a single
// outer `#pragma omp parallel` / `#pragma omp single` region for matrices with
// min(m,n) >= kOmpMinN and parallelizes the fused right-panel column strips
// (laswp + ltri_solve + Schur DGEMM), 2D tall-panel Schur DGEMM, and left-panel
// laswp via OpenMP tasks with work-clamped thread counts. Callers should pin
// the underlying BLAS to single-threaded execution to avoid oversubscription.

#include "reclu_kernels.h"
#include "isa.hpp"

#include <algorithm>
#include <cstddef>

#ifdef _OPENMP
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

inline void apply_swaps(int np, const int *ipiv, double *A, int lda, int ncol,
                        int use_vendor_laswp)
{
    if (use_vendor_laswp) {
        reclu_dlaswp_f(np, ipiv, A, lda, ncol);
    } else {
        reclu_laswp(np, ipiv, A, lda, ncol);
    }
}

inline void solve_upper(int t, int r, const double *A, int lda,
                        double *B, int ldb, int use_vendor_trsm)
{
    if (use_vendor_trsm) {
        reclu_dtrsm_llnu_f(t, r, A, lda, B, ldb);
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
    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);

    double *A_R  = A + static_cast<std::ptrdiff_t>(n1) * ld;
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
// Minimum matrix dimension to enter an OpenMP parallel region.
constexpr int kOmpMinN = 192;
// Minimum column strip width per task (aligns with laswp JB=32 & L1/L2 lines).
constexpr int kOmpMinCols = 32;
// Minimum row tile height for 2D tall-panel Schur DGEMM splitting.
constexpr int kOmpMinRows = 64;
// Minimum flops per task to amortize OpenMP task scheduling overhead.
constexpr long long kOmpMinFlopsPerTask = 250000LL;
// Minimum swap operations (np * ncol) to parallelize laswp.
constexpr long long kOmpMinSwapWork = 16384LL;

inline int clamp_tasks(long long work, long long min_work, int max_t) {
    if (max_t <= 1 || work < 2 * min_work) return 1;
    const long long want = work / min_work;
    return static_cast<int>(std::min<long long>(want, max_t));
}

inline void apply_swaps_omp(int np, const int *ipiv, double *A, int lda, int ncol,
                            int use_vendor_laswp, int max_threads)
{
    const long long work = static_cast<long long>(np) * ncol;
    int nt = std::min(clamp_tasks(work, kOmpMinSwapWork, max_threads),
                      std::max(1, ncol / kOmpMinCols));
    if (nt <= 1) {
        apply_swaps(np, ipiv, A, lda, ncol, use_vendor_laswp);
        return;
    }

    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);
    const int base_w = ncol / nt;
    const int rem    = ncol % nt;
    int j0 = 0;
    for (int t = 0; t < nt; ++t) {
        const int jb = base_w + (t < rem ? 1 : 0);
        double *As = A + static_cast<std::ptrdiff_t>(j0) * ld;
        if (t + 1 < nt) {
            #pragma omp task firstprivate(np, ipiv, As, lda, jb, use_vendor_laswp)
            apply_swaps(np, ipiv, As, lda, jb, use_vendor_laswp);
        } else {
            apply_swaps(np, ipiv, As, lda, jb, use_vendor_laswp);
        }
        j0 += jb;
    }
    #pragma omp taskwait
}

// Parallel right-panel update: Steps 2 (laswp), 3 (ltri_solve), and 4 (DGEMM).
// When n2 has enough column strips to saturate threads, fuses all three steps
// per column strip (one taskwait, hot U_TR in L1/L2). For tall narrow panels
// (m2 >> n2), splits the Schur DGEMM along m2 rows as well.
inline void update_right_omp(int n1, int n2, int m2,
                             const int *ipiv, double *A, int lda,
                             int use_vendor_trsm, int use_vendor_laswp,
                             int max_threads)
{
    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);
    double *A_R  = A + static_cast<std::ptrdiff_t>(n1) * ld;
    double *A_BL = A + n1;
    double *A_BR = A_R + n1;

    const long long trsm_flops = static_cast<long long>(n1) * n1 * n2;
    const long long gemm_flops = 2LL * m2 * n2 * n1;
    const int nt_want = clamp_tasks(trsm_flops + gemm_flops, kOmpMinFlopsPerTask, max_threads);
    const int nt_cols = std::min(nt_want, std::max(1, n2 / kOmpMinCols));

    // Case A: Tall panel where column strips alone under-utilize threads and
    // Schur DGEMM is large enough to benefit from 2D (row x col) tiling.
    const bool split_rows = (m2 >= 2 * kOmpMinRows) && (nt_cols < nt_want) &&
                            (gemm_flops >= 2 * kOmpMinFlopsPerTask);
    if (split_rows) {
        // Steps 2 + 3 fused over nt_cols strips
        if (nt_cols <= 1) {
            apply_swaps(n1, ipiv, A_R, lda, n2, use_vendor_laswp);
            solve_upper(n1, n2, A, lda, A_R, lda, use_vendor_trsm);
        } else {
            const int base_w = n2 / nt_cols;
            const int rem    = n2 % nt_cols;
            int j0 = 0;
            for (int t = 0; t < nt_cols; ++t) {
                const int jb = base_w + (t < rem ? 1 : 0);
                double *Ars = A_R + static_cast<std::ptrdiff_t>(j0) * ld;
                if (t + 1 < nt_cols) {
                    #pragma omp task firstprivate(n1, jb, ipiv, A, Ars, lda, use_vendor_trsm, use_vendor_laswp)
                    {
                        apply_swaps(n1, ipiv, Ars, lda, jb, use_vendor_laswp);
                        solve_upper(n1, jb, A, lda, Ars, lda, use_vendor_trsm);
                    }
                } else {
                    apply_swaps(n1, ipiv, Ars, lda, jb, use_vendor_laswp);
                    solve_upper(n1, jb, A, lda, Ars, lda, use_vendor_trsm);
                }
                j0 += jb;
            }
            #pragma omp taskwait
        }

        // Step 4: 2D row x col tiled Schur DGEMM
        const int nr_max = std::max(1, m2 / kOmpMinRows);
        const int nr     = std::min(nr_max, std::max(1, nt_want / nt_cols));
        const int base_h = m2 / nr, rem_h = m2 % nr;
        const int base_w = n2 / nt_cols, rem_w = n2 % nt_cols;

        int j0 = 0;
        for (int tc = 0; tc < nt_cols; ++tc) {
            const int jb = base_w + (tc < rem_w ? 1 : 0);
            const double *U_s = A_R + static_cast<std::ptrdiff_t>(j0) * ld;
            int i0 = 0;
            for (int tr = 0; tr < nr; ++tr) {
                const int ib = base_h + (tr < rem_h ? 1 : 0);
                const double *L_s = A_BL + i0;
                double *C_s = A_BR + i0 + static_cast<std::ptrdiff_t>(j0) * ld;
                if (tc + 1 < nt_cols || tr + 1 < nr) {
                    #pragma omp task firstprivate(ib, jb, n1, L_s, U_s, C_s, lda)
                    reclu_dgemm_nn_f(ib, jb, n1, -1.0, L_s, lda, U_s, lda, 1.0, C_s, lda);
                } else {
                    reclu_dgemm_nn_f(ib, jb, n1, -1.0, L_s, lda, U_s, lda, 1.0, C_s, lda);
                }
                i0 += ib;
            }
            j0 += jb;
        }
        #pragma omp taskwait
        return;
    }

    // Case B: Fused column-strip tasks (laswp + ltri_solve + DGEMM per strip,
    // single barrier, U_TR stays cache-resident from ltri_solve into DGEMM).
    if (nt_cols <= 1) {
        apply_swaps(n1, ipiv, A_R, lda, n2, use_vendor_laswp);
        solve_upper(n1, n2, A, lda, A_R, lda, use_vendor_trsm);
        if (m2 > 0) {
            reclu_dgemm_nn_f(m2, n2, n1, -1.0, A_BL, lda, A_R, lda, 1.0, A_BR, lda);
        }
        return;
    }

    const int base_w = n2 / nt_cols;
    const int rem    = n2 % nt_cols;
    int j0 = 0;
    for (int t = 0; t < nt_cols; ++t) {
        const int jb = base_w + (t < rem ? 1 : 0);
        double *Ars = A_R  + static_cast<std::ptrdiff_t>(j0) * ld;
        double *C_s = A_BR + static_cast<std::ptrdiff_t>(j0) * ld;
        if (t + 1 < nt_cols) {
            #pragma omp task firstprivate(n1, jb, m2, ipiv, A, A_BL, Ars, C_s, lda, use_vendor_trsm, use_vendor_laswp)
            {
                apply_swaps(n1, ipiv, Ars, lda, jb, use_vendor_laswp);
                solve_upper(n1, jb, A, lda, Ars, lda, use_vendor_trsm);
                if (m2 > 0) {
                    reclu_dgemm_nn_f(m2, jb, n1, -1.0, A_BL, lda, Ars, lda, 1.0, C_s, lda);
                }
            }
        } else {
            apply_swaps(n1, ipiv, Ars, lda, jb, use_vendor_laswp);
            solve_upper(n1, jb, A, lda, Ars, lda, use_vendor_trsm);
            if (m2 > 0) {
                reclu_dgemm_nn_f(m2, jb, n1, -1.0, A_BL, lda, Ars, lda, 1.0, C_s, lda);
            }
        }
        j0 += jb;
    }
    #pragma omp taskwait
}

void reckernel_omp(int m, int n, double *A, int lda, int *ipiv, int *info,
                   int blocksize, int use_vendor_trsm, int use_vendor_laswp,
                   int max_threads)
{
    if (n <= std::max(blocksize, 1)) {
        int local_info = 0;
        reclu_panel_lu_nocheck(m, n, A, lda, ipiv, &local_info);
        if (*info == 0 && local_info != 0) *info = local_info;
        return;
    }

    // Fall back to zero-overhead serial recursion once subproblem is small.
    const long long sub_flops = (2LL * m * n * n) / 3LL;
    if (sub_flops < 2 * kOmpMinFlopsPerTask || n < 2 * kOmpMinCols) {
        reckernel(m, n, A, lda, ipiv, info, blocksize, use_vendor_trsm, use_vendor_laswp);
        return;
    }

    const int n1 = nsplit(n);
    const int n2 = n - n1;
    const int m2 = m - n1;
    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);

    double *A_BL = A + n1;
    double *A_BR = A + static_cast<std::ptrdiff_t>(n1) * ld + n1;

    // 1. Factor left panel [A_TL; A_BL].
    reckernel_omp(m, n1, A, lda, ipiv, info, blocksize,
                  use_vendor_trsm, use_vendor_laswp, max_threads);

    // 2, 3, 4. Parallel right-panel swap + LTRI solve + Schur DGEMM.
    update_right_omp(n1, n2, m2, ipiv, A, lda,
                     use_vendor_trsm, use_vendor_laswp, max_threads);

    // 5. Factor trailing block A'_BR.
    const int prev_info = *info;
    reckernel_omp(m2, n2, A_BR, lda, ipiv + n1, info, blocksize,
                  use_vendor_trsm, use_vendor_laswp, max_threads);
    if (*info != prev_info) *info += n1;

    // 6. Parallel left-panel swap on A_BL, then shift local pivots to global.
    apply_swaps_omp(n2, ipiv + n1, A_BL, lda, n1, use_vendor_laswp, max_threads);
    for (int i = 0; i < n2; ++i) {
        ipiv[n1 + i] += n1;
    }
}

// OpenMP 5.1 barrier-free Lookahead Task-DAG for larger matrices (minmn >= 384):
//   - Panel k       : depend(inout: cs[k]) priority(100)
//   - Trailing j>k  : depend(in: cs[k]) depend(inout: cs[j]) priority(90/50/10)
//   - Left-swap j<k : depend(in: cs[k]) depend(inout: cs[j]) priority(1)
// Overlaps NEON panel k+1 and background left-swaps directly with trailing DGEMM.
void lookahead_omp(int m, int n, double *A, int lda, int *ipiv, int *info,
                   int blocksize, int threshold,
                   int use_vendor_trsm, int use_vendor_laswp, int max_threads)
{
    const int minmn = std::min(m, n);
    // Choose slab width NB (multiple of 16) to expose >= ~3*max_threads slabs
    // for lookahead while scaling NB up to 384 for large out-of-L2 matrices
    // (cuts DRAM traffic on trailing updates by up to 3x at n = 8192).
    int raw_nb = minmn / std::max(6, 3 * max_threads);
    int nb = ((raw_nb + 15) / 16) * 16;
    nb = std::max(64, std::min(384, nb));

    const int nblocks = (minmn + nb - 1) / nb;
    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);
    const bool has_extra = (n > minmn);

    std::vector<char> col_state(static_cast<std::size_t>(nblocks) + 2, 0);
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

                // 1. Critical-path panel k (factored serially with reclu_rlu leaf)
                #pragma omp task firstprivate(k, k0, kb, mk, A, lda, ld, ipiv, blocksize, threshold, use_vendor_trsm, use_vendor_laswp) \
                    depend(inout: cs[k]) priority(100)
                {
                    int local_info = 0;
                    double *Ak = A + k0 + static_cast<std::ptrdiff_t>(k0) * ld;
                    if (kb <= threshold) {
                        reclu_panel_lu_nocheck(mk, kb, Ak, lda, ipiv + k0, &local_info);
                    } else {
                        reckernel(mk, kb, Ak, lda, ipiv + k0, &local_info,
                                  blocksize, use_vendor_trsm, use_vendor_laswp);
                    }
                    if (local_info != 0) {
                        #pragma omp critical
                        {
                            if (first_zero == 0 || k0 + local_info < first_zero)
                                first_zero = k0 + local_info;
                        }
                    }
                }

                // 2. Trailing slabs j = k+1 .. nblocks-1 (slab k+1 highest priority)
                for (int j = k + 1; j < nblocks; ++j) {
                    const int j0 = j * nb;
                    const int jb = std::min(nb, minmn - j0);
                    const int prio = (j == k + 1) ? 90 : (j == k + 2 ? 50 : 10);

                    #pragma omp task firstprivate(k, j, k0, kb, mk, j0, jb, A, lda, ld, ipiv, use_vendor_trsm, use_vendor_laswp) \
                        depend(in: cs[k]) depend(inout: cs[j]) priority(prio)
                    {
                        double *A_R        = A + k0 + static_cast<std::ptrdiff_t>(j0) * ld;
                        const double *A_TL = A + k0 + static_cast<std::ptrdiff_t>(k0) * ld;
                        const int m2 = mk - kb;
                        apply_swaps(kb, ipiv + k0, A_R, lda, jb, use_vendor_laswp);
                        solve_upper(kb, jb, A_TL, lda, A_R, lda, use_vendor_trsm);
                        if (m2 > 0) {
                            reclu_dgemm_nn_f(m2, jb, kb, -1.0, A_TL + kb, lda,
                                             A_R, lda, 1.0, A_R + kb, lda);
                        }
                    }
                }

                if (has_extra) {
                    const int j0 = minmn;
                    const int jb = n - minmn;
                    #pragma omp task firstprivate(k, k0, kb, mk, j0, jb, A, lda, ld, ipiv, use_vendor_trsm, use_vendor_laswp) \
                        depend(in: cs[k]) depend(inout: cs[nblocks]) priority(5)
                    {
                        double *A_R        = A + k0 + static_cast<std::ptrdiff_t>(j0) * ld;
                        const double *A_TL = A + k0 + static_cast<std::ptrdiff_t>(k0) * ld;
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
                        double *A_L = A + k0 + static_cast<std::ptrdiff_t>(j0) * ld;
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
        if (mnmin >= 384) {
            lookahead_omp(m, n, A, lda, ipiv, info, blocksize, threshold,
                          use_vendor_trsm, use_vendor_laswp, max_t);
            return;
        }
        #pragma omp parallel num_threads(max_t)
        {
            #pragma omp single nowait
            {
                reckernel_omp(m, mnmin, A, lda, ipiv, info, blocksize,
                              use_vendor_trsm, use_vendor_laswp, max_t);
                if (m < n) {
                    update_right_omp(mnmin, n - mnmin, 0, ipiv, A, lda,
                                     use_vendor_trsm, use_vendor_laswp, max_t);
                }
            }
        }
        return;
    }
#endif

    reckernel(m, mnmin, A, lda, ipiv, info, blocksize, use_vendor_trsm, use_vendor_laswp);

    if (m < n) {
        const int rn = n - mnmin;
        double *A_R = A + static_cast<std::ptrdiff_t>(mnmin) * static_cast<std::ptrdiff_t>(lda);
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

template <bool Reverse>
static inline void laswp_impl(int np, const int * RECLU_RESTRICT ipiv,
                              double * RECLU_RESTRICT A, int lda, int ncol)
{
    if (np <= 0 || ncol <= 0) return;

    constexpr int JB = 32;
    auto apply_strip = [&](double *base, int width) {
        auto swap_row = [&](int i) {
            const int ip = ipiv[i] - 1;
            if (ip == i) return;
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + static_cast<std::ptrdiff_t>(jj) * lda;
                const double tmp = c[i];
                c[i]  = c[ip];
                c[ip] = tmp;
            }
        };
        if constexpr (!Reverse) {
            for (int i = 0; i < np; ++i) swap_row(i);
        } else {
            for (int i = np - 1; i >= 0; --i) swap_row(i);
        }
    };

    int j0 = 0;
    for (; j0 + JB <= ncol; j0 += JB) {
        apply_strip(A + static_cast<std::ptrdiff_t>(j0) * lda, JB);
    }
    if (j0 < ncol) {
        apply_strip(A + static_cast<std::ptrdiff_t>(j0) * lda, ncol - j0);
    }
}

extern "C" void reclu_laswp(int np, const int * RECLU_RESTRICT ipiv,
                            double * RECLU_RESTRICT A, int lda, int ncol)
{
    laswp_impl<false>(np, ipiv, A, lda, ncol);
}

extern "C" void reclu_laswp_rev(int np, const int * RECLU_RESTRICT ipiv,
                                double * RECLU_RESTRICT A, int lda, int ncol)
{
    laswp_impl<true>(np, ipiv, A, lda, ncol);
}
