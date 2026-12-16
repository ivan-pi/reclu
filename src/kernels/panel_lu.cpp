// Unified unblocked / 4-column register-blocked micro-panel LU factorization
// with partial (row) pivoting:  A = P * L * U  in place.
//
// In the default production configuration (RECLU_USE_DGER_C without experimental
// ISPC/VCL overrides), factors the matrix in 4-column micro-panels:
//   1. Left-looking local factorization of jb <= 4 columns with fused column
//      update + SIMD pivot search (eliminating standalone pivot-scan passes),
//      micro-panel row swaps, and SIMD sfmin-guarded column scaling.
//   2. Batched cache-blocked row swaps (reclu_laswp) applied left and right.
//   3. In-register 4x4 unit-lower triangular solve for the upper block U12.
//   4. Register-blocked rank-4 trailing update (dger4_kernel: 4x less A memory
//      traffic than rank-1 DGER).
//
// Both the C API (reclu_lu) and Fortran (reclu_lu / reclu_lu_nocheck) enter
// here via a single call per panel, eliminating per-column cross-language
// overhead without requiring cross-language LTO.

#include "reclu_kernels.h"
#include "lu_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#ifdef RECLU_USE_ISPC
extern "C" void dger_ispc(int m, int n,
    const double *x, const double *y, int incy, double *A, int lda);
#endif

#ifdef RECLU_USE_VECTORCLASS
extern "C" void update_vc(int m, int n, double *A, int lda, int k);
#endif

namespace {

// SIMD column scaling: col[0..len-1] /= akk, multiplying by a precomputed
// reciprocal when |akk| >= sfmin and dividing directly for subnormal pivots
// (matches LAPACK DGETF2).
inline void scale_subcol_inv(int len, double * RECLU_RESTRICT col,
                             double akk, double inv) {
    constexpr double sfmin = std::numeric_limits<double>::min();
    if (RECLU_LIKELY(std::fabs(akk) >= sfmin)) {
        int i = 0;
#if defined(RECLU_ISA_NEON)
        const float64x2_t vinv = vdupq_n_f64(inv);
        for (; i + 8 <= len; i += 8) {
            vst1q_f64(col + i + 0, vmulq_f64(vld1q_f64(col + i + 0), vinv));
            vst1q_f64(col + i + 2, vmulq_f64(vld1q_f64(col + i + 2), vinv));
            vst1q_f64(col + i + 4, vmulq_f64(vld1q_f64(col + i + 4), vinv));
            vst1q_f64(col + i + 6, vmulq_f64(vld1q_f64(col + i + 6), vinv));
        }
        for (; i + 2 <= len; i += 2) {
            vst1q_f64(col + i, vmulq_f64(vld1q_f64(col + i), vinv));
        }
#elif defined(RECLU_ISA_AVX2)
        const __m256d vinv = _mm256_set1_pd(inv);
        for (; i + 8 <= len; i += 8) {
            _mm256_storeu_pd(col + i + 0, _mm256_mul_pd(_mm256_loadu_pd(col + i + 0), vinv));
            _mm256_storeu_pd(col + i + 4, _mm256_mul_pd(_mm256_loadu_pd(col + i + 4), vinv));
        }
        for (; i + 4 <= len; i += 4) {
            _mm256_storeu_pd(col + i, _mm256_mul_pd(_mm256_loadu_pd(col + i), vinv));
        }
#endif
        for (; i < len; ++i) col[i] *= inv;
    } else {
        for (int i = 0; i < len; ++i) col[i] /= akk;
    }
}

inline void scale_subcol(int len, double * RECLU_RESTRICT col, double akk) {
    constexpr double sfmin = std::numeric_limits<double>::min();
    if (RECLU_LIKELY(std::fabs(akk) >= sfmin)) {
        scale_subcol_inv(len, col, akk, 1.0 / akk);
    } else {
        for (int i = 0; i < len; ++i) col[i] /= akk;
    }
}

#if defined(RECLU_USE_ISPC) || defined(RECLU_USE_VECTORCLASS) || !defined(RECLU_USE_DGER_C)
// Classic rank-1 right-looking panel LU, used only when experimental ISPC/VCL
// update kernels are enabled or RECLU_USE_DGER_C is explicitly turned OFF.
void panel_lu_rank1(int m, int n, double * RECLU_RESTRICT A, int lda,
                    int * RECLU_RESTRICT ipiv, int * RECLU_RESTRICT info)
{
    *info = 0;
    const int minmn = std::min(m, n);
    if (minmn <= 0) return;

    for (int k = 0; k < minmn; ++k) {
        double *colk = A + static_cast<std::ptrdiff_t>(k) * lda;
        const int kp = k + (find_pivot_inline(colk + k, m - k) - 1);
        ipiv[k] = kp + 1;

        const double akk = colk[kp];
        if (akk != 0.0) {
            if (kp != k) {
                for (int j = 0; j < n; ++j) {
                    double *cj = A + static_cast<std::ptrdiff_t>(j) * lda;
                    const double tmp = cj[k];
                    cj[k]  = cj[kp];
                    cj[kp] = tmp;
                }
            }
            if (k + 1 < m) scale_subcol(m - k - 1, colk + k + 1, akk);
        } else if (*info == 0) {
            *info = k + 1;
        }

        if (k + 1 < minmn) {
            const int mr = m - k - 1;
            const int nr = n - k - 1;
#if defined(RECLU_USE_ISPC)
            dger_ispc(mr, nr,
                colk + k + 1,
                A + k + static_cast<std::ptrdiff_t>(k + 1) * lda, lda,
                A + (k + 1) + static_cast<std::ptrdiff_t>(k + 1) * lda, lda);
#elif defined(RECLU_USE_VECTORCLASS)
            update_vc(m, n, A, lda, k);
#else
            dger_fallback_kernel(mr, nr,
                colk + k + 1,
                A + k + static_cast<std::ptrdiff_t>(k + 1) * lda, lda,
                A + (k + 1) + static_cast<std::ptrdiff_t>(k + 1) * lda, lda);
#endif
        }
    }
}
#else
// Production 4-column register-blocked micro-panel LU factorization.
// Fuses the next micro-panel's column-0 pivot scan into the first strip of the
// trailing dger4 update and issues 1.0 / akk_next before the remaining columns
// so the FP divide latency overlaps the trailing rank-4 FMAs.
void panel_lu_blocked4(int m, int n, double * RECLU_RESTRICT A, int lda,
                       int * RECLU_RESTRICT ipiv, int * RECLU_RESTRICT info)
{
    *info = 0;
    const int minmn = std::min(m, n);
    if (minmn <= 0) return;

    constexpr double sfmin = std::numeric_limits<double>::min();
    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);

    int kp_next = find_pivot_inline(A, m) - 1;
    double akk_next = A[kp_next];
    double inv_next = 1.0 / ((std::fabs(akk_next) >= sfmin) ? akk_next : 1.0);

    for (int k0 = 0; k0 < minmn; k0 += 4) {
        const int jb    = std::min(4, minmn - k0);
        const int m_sub = m - k0;
        double *panel   = A + k0 + static_cast<std::ptrdiff_t>(k0) * ld;

        int local_ipiv[4];

        // 1. Factor the jb-column micro-panel locally (fused update + pivot).
        for (int j = 0; j < jb; ++j) {
            double *col = panel + static_cast<std::ptrdiff_t>(j) * ld;

            // Update the j upper entries col[0..j-1] from previous micro-panel cols.
            if (j >= 2) {
                col[1] -= panel[1] * col[0];
            }
            if (j >= 3) {
                col[2] -= panel[2] * col[0] + panel[ld + 2] * col[1];
            }

            // Fused sub-diagonal update + pivot search over rows j..m_sub-1.
            int kp;
            double akk, inv;
            if (j == 0) {
                kp  = kp_next;
                akk = akk_next;
                inv = inv_next;
            } else {
                if (j == 1) {
                    kp = 1 + update_col_and_find_pivot<1>(
                        m_sub - 1, col + 1, panel + 1, lda, col);
                } else if (j == 2) {
                    kp = 2 + update_col_and_find_pivot<2>(
                        m_sub - 2, col + 2, panel + 2, lda, col);
                } else {
                    kp = 3 + update_col_and_find_pivot<3>(
                        m_sub - 3, col + 3, panel + 3, lda, col);
                }
                akk = col[kp];
                inv = 1.0 / ((std::fabs(akk) >= sfmin) ? akk : 1.0);
            }

            if (akk != 0.0) {
                local_ipiv[j] = kp + 1;
                ipiv[k0 + j]  = k0 + kp + 1;

                if (kp != j) {
                    RECLU_FULL_UNROLL
                    for (int c = 0; c < jb; ++c) {
                        double *pc = panel + static_cast<std::ptrdiff_t>(c) * ld;
                        const double tmp = pc[j];
                        pc[j]  = pc[kp];
                        pc[kp] = tmp;
                    }
                }
                if (j + 1 < m_sub) {
                    scale_subcol_inv(m_sub - j - 1, col + j + 1, akk, inv);
                }
            } else {
                local_ipiv[j] = j + 1;
                ipiv[k0 + j]  = k0 + j + 1;
                if (*info == 0) *info = k0 + j + 1;
            }
        }

        // 2. Apply the jb micro-panel row swaps as a batch to left & right cols.
        if (k0 > 0) {
            reclu_laswp(jb, local_ipiv, A + k0, lda, k0);
        }
        const int nr = n - (k0 + jb);
        if (nr > 0) {
            double *A12 = A + k0 + static_cast<std::ptrdiff_t>(k0 + jb) * ld;
            reclu_laswp(jb, local_ipiv, A12, lda, nr);

            // 3. Solve jb x nr upper block U12 = L11 \ A12 in registers.
            ltri_small_panel_inline(jb, nr, panel, lda, A12, lda);

            // 4. Rank-4 trailing Schur-complement update (jb == 4 whenever mr > 0).
            //    First strip fuses the next micro-panel's col-0 pivot scan and
            //    issues 1.0 / akk_next before the remaining columns execute.
            const int mr = m - (k0 + jb);
            if (mr > 0) {
                const int w = dger4_first_strip_pivot_kernel(
                    mr, nr, panel + 4, lda, A12, lda, A12 + 4, lda, &kp_next);
                akk_next = (A12 + 4)[kp_next];
                inv_next = 1.0 / ((std::fabs(akk_next) >= sfmin) ? akk_next : 1.0);

                if (nr > w) {
                    dger4_kernel(mr, nr - w,
                        panel + 4, lda,
                        A12 + static_cast<std::ptrdiff_t>(w) * ld, lda,
                        A12 + 4 + static_cast<std::ptrdiff_t>(w) * ld, lda);
                }
            }
        }
    }
}
#endif

} // namespace

extern "C" void reclu_panel_lu_nocheck(int m, int n, double *A, int lda,
                                       int *ipiv, int *info)
{
#if defined(RECLU_USE_ISPC) || defined(RECLU_USE_VECTORCLASS) || !defined(RECLU_USE_DGER_C)
    panel_lu_rank1(m, n, A, lda, ipiv, info);
#else
    panel_lu_blocked4(m, n, A, lda, ipiv, info);
#endif
}

extern "C" void reclu_lu(int m, int n, double *A, int lda, int *ipiv, int *info)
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
    if (m == 0 || n == 0) return;

    reclu_panel_lu_nocheck(m, n, A, lda, ipiv, info);
}

// Standalone C ABI exports for pivot search and rank-1 / rank-4 updates.
extern "C" int32_t find_pivot_c(const double *a, int32_t n)
{
    return find_pivot_inline(a, n);
}

extern "C" void dger_c(int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, int incy,
    double * RECLU_RESTRICT A, int lda)
{
    dger_kernel<8, 4>(m, n, x, y, incy, A, lda);
}

extern "C" void dger4_c(int m, int n,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT A, int lda)
{
    dger4_kernel(m, n, L, ldl, U, ldu, A, lda);
}
