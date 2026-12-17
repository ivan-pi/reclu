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

// Register-only 4-row swap helper for panel_lu (0-based swap targets p0..p3).
// Taking p0..p3 by value avoids any address-taken stack array / stack canary
// and eliminates cross-TU calls to reclu_laswp inside the micro-panel loop.
inline void laswp_panel4(int p0, int p1, int p2, int p3,
                         double * RECLU_RESTRICT A, std::ptrdiff_t lda, int ncol)
{
    if (ncol <= 0) return;
    constexpr int JB = 32;
    for (int j0 = 0; j0 < ncol; j0 += JB) {
        const int width = (ncol - j0 < JB) ? (ncol - j0) : JB;
        double *base = A + j0 * lda;
        if (p0 != 0) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[0]; c[0] = c[p0]; c[p0] = t;
            }
        }
        if (p1 != 1) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[1]; c[1] = c[p1]; c[p1] = t;
            }
        }
        if (p2 != 2) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[2]; c[2] = c[p2]; c[p2] = t;
            }
        }
        if (p3 != 3) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[3]; c[3] = c[p3]; c[p3] = t;
            }
        }
    }
}

// Register-only 1..3-row swap helper for the panel_lu remainder (jb < 4).
inline void laswp_panel_rem(int jb, int p0, int p1, int p2,
                            double * RECLU_RESTRICT A, std::ptrdiff_t lda, int ncol)
{
    if (ncol <= 0 || jb <= 0) return;
    constexpr int JB = 32;
    for (int j0 = 0; j0 < ncol; j0 += JB) {
        const int width = (ncol - j0 < JB) ? (ncol - j0) : JB;
        double *base = A + j0 * lda;
        if (p0 != 0) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[0]; c[0] = c[p0]; c[p0] = t;
            }
        }
        if (jb >= 2 && p1 != 1) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[1]; c[1] = c[p1]; c[p1] = t;
            }
        }
        if (jb >= 3 && p2 != 2) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[2]; c[2] = c[p2]; c[p2] = t;
            }
        }
    }
}

// SIMD column scaling: col[0..len-1] *= inv (safe path, |akk| >= sfmin) or
// col[0..len-1] /= akk (cold subnormal path, matches LAPACK DGETF2).
inline void scale_subcol_mul(int len, double * RECLU_RESTRICT col, double inv) {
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
}

inline void scale_subcol_inv(int len, double * RECLU_RESTRICT col,
                             double akk, double inv, bool safe_inv) {
    if (RECLU_LIKELY(safe_inv)) {
        scale_subcol_mul(len, col, inv);
    } else {
        for (int i = 0; i < len; ++i) col[i] /= akk;
    }
}

#if defined(RECLU_USE_ISPC) || defined(RECLU_USE_VECTORCLASS) || !defined(RECLU_USE_DGER_C)
inline void scale_subcol(int len, double * RECLU_RESTRICT col, double akk) {
    constexpr double sfmin = std::numeric_limits<double>::min();
    if (RECLU_LIKELY(std::fabs(akk) >= sfmin)) {
        scale_subcol_mul(len, col, 1.0 / akk);
    } else {
        for (int i = 0; i < len; ++i) col[i] /= akk;
    }
}

// Classic rank-1 right-looking panel LU, used only when experimental ISPC/VCL
// update kernels are enabled or RECLU_USE_DGER_C is explicitly turned OFF.
void panel_lu_rank1(int m, int n, double * RECLU_RESTRICT A, int lda,
                    int * RECLU_RESTRICT ipiv, int * RECLU_RESTRICT info)
{
    *info = 0;
    const int minmn = std::min(m, n);
    if (minmn <= 0) return;
    const std::ptrdiff_t ld = lda;

    for (int k = 0; k < minmn; ++k) {
        double *colk = A + k * ld;
        const int kp = k + (find_pivot_inline(colk + k, m - k) - 1);
        ipiv[k] = kp + 1;

        const double akk = colk[kp];
        if (akk != 0.0) {
            if (kp != k) {
                for (int j = 0; j < n; ++j) {
                    double *cj = A + j * ld;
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
                A + k + (k + 1) * ld, lda,
                A + (k + 1) + (k + 1) * ld, lda);
#elif defined(RECLU_USE_VECTORCLASS)
            update_vc(m, n, A, lda, k);
#else
            dger_fallback_kernel(mr, nr,
                colk + k + 1,
                A + k + (k + 1) * ld, ld,
                A + (k + 1) + (k + 1) * ld, ld);
#endif
        }
    }
}
#else
// Production 4-column register-blocked micro-panel LU factorization.
// Specializes the hot jb == 4 loop (compile-time 4-col unrolling, register-only
// inline laswp with zero stack canary / cross-TU calls, fused update+pivot, and
// early reciprocal divide overlapping trailing rank-4 FMAs) and keeps a compact
// remainder path for the final 1..3 columns.
void panel_lu_blocked4(int m, int n, double * RECLU_RESTRICT A, int lda,
                       int * RECLU_RESTRICT ipiv, int * RECLU_RESTRICT info)
{
    *info = 0;
    const int minmn = std::min(m, n);
    if (minmn <= 0) return;

    constexpr double sfmin = std::numeric_limits<double>::min();
    const std::ptrdiff_t ld = lda;

    int kp_next = find_pivot_inline(A, m) - 1;
    double akk_next = A[kp_next];
    bool safe_next = (std::fabs(akk_next) >= sfmin);
    double inv_next = (m > 1 && safe_next) ? (1.0 / akk_next) : 1.0;

    int k0 = 0;
    for (; k0 + 4 <= minmn; k0 += 4) {
        const int m_sub = m - k0;
        double * RECLU_RESTRICT p0c = A + k0 + k0 * ld;
        double * RECLU_RESTRICT p1c = p0c + ld;
        double * RECLU_RESTRICT p2c = p0c + 2 * ld;
        double * RECLU_RESTRICT p3c = p0c + 3 * ld;

        auto swap4 = [&](int r1, int r2) {
            double t;
            t = p0c[r1]; p0c[r1] = p0c[r2]; p0c[r2] = t;
            t = p1c[r1]; p1c[r1] = p1c[r2]; p1c[r2] = t;
            t = p2c[r1]; p2c[r1] = p2c[r2]; p2c[r2] = t;
            t = p3c[r1]; p3c[r1] = p3c[r2]; p3c[r2] = t;
        };

        // --- j = 0 (pivot & reciprocal precomputed from previous strip) ---
        int piv0 = 0;
        if (RECLU_LIKELY(akk_next != 0.0)) {
            piv0 = kp_next;
            ipiv[k0] = k0 + kp_next + 1;
            if (kp_next != 0) swap4(0, kp_next);
            scale_subcol_inv(m_sub - 1, p0c + 1, akk_next, inv_next, safe_next);
        } else {
            ipiv[k0] = k0 + 1;
            if (*info == 0) *info = k0 + 1;
        }

        // --- j = 1 ---
        int piv1 = 1;
        {
            const int kp = 1 + update_col_and_find_pivot<1>(
                m_sub - 1, p1c + 1, p0c + 1, ld, p1c);
            const double akk = p1c[kp];
            const bool safe = (std::fabs(akk) >= sfmin);
            const double inv = safe ? (1.0 / akk) : 1.0;
            if (RECLU_LIKELY(akk != 0.0)) {
                piv1 = kp;
                ipiv[k0 + 1] = k0 + kp + 1;
                if (kp != 1) swap4(1, kp);
                scale_subcol_inv(m_sub - 2, p1c + 2, akk, inv, safe);
            } else {
                ipiv[k0 + 1] = k0 + 2;
                if (*info == 0) *info = k0 + 2;
            }
        }

        // --- j = 2 ---
        int piv2 = 2;
        {
            p2c[1] -= p0c[1] * p2c[0];
            const int kp = 2 + update_col_and_find_pivot<2>(
                m_sub - 2, p2c + 2, p0c + 2, ld, p2c);
            const double akk = p2c[kp];
            const bool safe = (std::fabs(akk) >= sfmin);
            const double inv = safe ? (1.0 / akk) : 1.0;
            if (RECLU_LIKELY(akk != 0.0)) {
                piv2 = kp;
                ipiv[k0 + 2] = k0 + kp + 1;
                if (kp != 2) swap4(2, kp);
                scale_subcol_inv(m_sub - 3, p2c + 3, akk, inv, safe);
            } else {
                ipiv[k0 + 2] = k0 + 3;
                if (*info == 0) *info = k0 + 3;
            }
        }

        // --- j = 3 ---
        int piv3 = 3;
        {
            p3c[1] -= p0c[1] * p3c[0];
            p3c[2] -= p0c[2] * p3c[0] + p1c[2] * p3c[1];
            const int kp = 3 + update_col_and_find_pivot<3>(
                m_sub - 3, p3c + 3, p0c + 3, ld, p3c);
            const double akk = p3c[kp];
            if (RECLU_LIKELY(akk != 0.0)) {
                piv3 = kp;
                ipiv[k0 + 3] = k0 + kp + 1;
                const bool has_sub = (m_sub > 4);
                const bool safe = (std::fabs(akk) >= sfmin);
                const double inv = (has_sub && safe) ? (1.0 / akk) : 1.0;
                if (kp != 3) swap4(3, kp);
                if (has_sub) {
                    scale_subcol_inv(m_sub - 4, p3c + 4, akk, inv, safe);
                }
            } else {
                ipiv[k0 + 3] = k0 + 4;
                if (*info == 0) *info = k0 + 4;
            }
        }

        // 2. Apply the 4 micro-panel row swaps inline to left & right cols.
        if (k0 > 0) {
            laswp_panel4(piv0, piv1, piv2, piv3, A + k0, ld, k0);
        }
        const int nr = n - (k0 + 4);
        if (nr > 0) {
            double *A12 = A + k0 + (k0 + 4) * ld;
            laswp_panel4(piv0, piv1, piv2, piv3, A12, ld, nr);

            // 3. Solve 4 x nr upper block U12 = L11 \ A12 in registers.
            ltri_small_panel_inline(4, nr, p0c, ld, A12, ld);

            // 4. Rank-4 trailing Schur-complement update; first strip fuses
            //    the next micro-panel's col-0 pivot scan + early reciprocal.
            const int mr = m - (k0 + 4);
            if (mr > 0) {
                const int w = dger4_first_strip_pivot_kernel(
                    mr, nr, p0c + 4, ld, A12, ld, A12 + 4, ld, &kp_next);
                akk_next = (A12 + 4)[kp_next];
                safe_next = (std::fabs(akk_next) >= sfmin);
                inv_next = (mr > 1 && safe_next) ? (1.0 / akk_next) : 1.0;

                if (nr > w) {
                    dger4_kernel(mr, nr - w,
                        p0c + 4, ld,
                        A12 + w * ld, ld,
                        A12 + 4 + w * ld, ld);
                }
            }
        }
    }

    // Compact remainder for the final jb = 1..3 columns (odd/ragged sizes).
    if (k0 < minmn) {
        const int jb    = minmn - k0;
        const int m_sub = m - k0;
        double *panel   = A + k0 + k0 * ld;
        int piv0 = 0, piv1 = 1, piv2 = 2;

        for (int j = 0; j < jb; ++j) {
            double *col = panel + j * ld;
            if (j >= 2) col[1] -= panel[1] * col[0];

            int kp;
            double akk, inv;
            bool safe;
            if (j == 0) {
                kp   = kp_next;
                akk  = akk_next;
                safe = safe_next;
                inv  = inv_next;
            } else {
                if (j == 1) {
                    kp = 1 + update_col_and_find_pivot<1>(
                        m_sub - 1, col + 1, panel + 1, ld, col);
                } else {
                    kp = 2 + update_col_and_find_pivot<2>(
                        m_sub - 2, col + 2, panel + 2, ld, col);
                }
                akk  = col[kp];
                safe = (std::fabs(akk) >= sfmin);
                inv  = (j + 1 < m_sub && safe) ? (1.0 / akk) : 1.0;
            }

            if (RECLU_LIKELY(akk != 0.0)) {
                if (j == 0) piv0 = kp;
                else if (j == 1) piv1 = kp;
                else piv2 = kp;
                ipiv[k0 + j] = k0 + kp + 1;

                if (kp != j) {
                    for (int c = 0; c < jb; ++c) {
                        double *pc = panel + c * ld;
                        const double tmp = pc[j];
                        pc[j]  = pc[kp];
                        pc[kp] = tmp;
                    }
                }
                if (j + 1 < m_sub) {
                    scale_subcol_inv(m_sub - j - 1, col + j + 1, akk, inv, safe);
                }
            } else {
                ipiv[k0 + j] = k0 + j + 1;
                if (*info == 0) *info = k0 + j + 1;
            }
        }

        if (k0 > 0) {
            laswp_panel_rem(jb, piv0, piv1, piv2, A + k0, ld, k0);
        }
        const int nr = n - (k0 + jb);
        if (nr > 0) {
            double *A12 = A + k0 + (k0 + jb) * ld;
            laswp_panel_rem(jb, piv0, piv1, piv2, A12, ld, nr);
            ltri_small_panel_inline(jb, nr, panel, ld, A12, ld);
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

#if defined(RECLU_USE_ISPC) || defined(RECLU_USE_VECTORCLASS) || !defined(RECLU_USE_DGER_C)
    panel_lu_rank1(m, n, A, lda, ipiv, info);
#else
    panel_lu_blocked4(m, n, A, lda, ipiv, info);
#endif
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
