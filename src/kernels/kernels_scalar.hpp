#ifndef RECLU_KERNELS_SCALAR_HPP
#define RECLU_KERNELS_SCALAR_HPP

// Portable scalar fallbacks for all reclu micro-kernels:
//   * Partial-pivot search (find_pivot_scalar)
//   * Rank-1 / rank-4 trailing updates & fused column update+pivot
//   * Unit-lower triangular solve (ltri_small_panel_scalar, ltri_base_scalar)
//   * LU triangular solve (dgetrs_scalar_n, dgetrs_scalar_t)

#include "reclu_kernels.h"
#include "kernels_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

// --- Pivot search -----------------------------------------------------------

inline int32_t find_pivot_scalar(const double* RECLU_RESTRICT a, int32_t n) {
    if (n < 1) return 0;

    int32_t best_idx = 0;
    double  best_val = std::fabs(a[0]);
    for (int32_t i = 1; i < n; ++i) {
        const double av = std::fabs(a[i]);
        if (av > best_val) {
            best_val = av;
            best_idx = i;
        }
    }
    return best_idx + 1;
}

// --- Trailing updates (DGER / DGER4 / fused update+pivot) -------------------

inline void dger_fallback_kernel(int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, int incy,
    double * RECLU_RESTRICT A, int lda)
{
    for (int j = 0; j < n; ++j) {
        const double yj = y[static_cast<std::ptrdiff_t>(j) * incy];
        double * RECLU_RESTRICT c = A + static_cast<std::ptrdiff_t>(j) * lda;
        for (int i = 0; i < m; ++i)
            c[i] -= x[i] * yj;
    }
}

inline void dger4_scalar_kernel(int m, int n,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT A, int lda)
{
    const double * RECLU_RESTRICT L0 = L;
    const double * RECLU_RESTRICT L1 = L + ldl;
    const double * RECLU_RESTRICT L2 = L + static_cast<std::ptrdiff_t>(2) * ldl;
    const double * RECLU_RESTRICT L3 = L + static_cast<std::ptrdiff_t>(3) * ldl;

    for (int j = 0; j < n; ++j) {
        const double * RECLU_RESTRICT uj = U + static_cast<std::ptrdiff_t>(j) * ldu;
        const double u0 = uj[0], u1 = uj[1], u2 = uj[2], u3 = uj[3];
        double * RECLU_RESTRICT c = A + static_cast<std::ptrdiff_t>(j) * lda;
        for (int i = 0; i < m; ++i) {
            c[i] -= L0[i]*u0 + L1[i]*u1 + L2[i]*u2 + L3[i]*u3;
        }
    }
}

template<int K>
inline int update_col_and_find_pivot_scalar(int len,
    double * RECLU_RESTRICT col,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT u)
{
    static_assert(K >= 1 && K <= 3, "K must be 1, 2, or 3");
    if (len <= 0) return 0;

    const double * RECLU_RESTRICT L0 = L;
    const double * RECLU_RESTRICT L1 = (K >= 2) ? (L + ldl) : nullptr;
    const double * RECLU_RESTRICT L2 = (K >= 3) ? (L + static_cast<std::ptrdiff_t>(2) * ldl) : nullptr;

    double best_val = -1.0;
    int best_idx = 0;
    for (int i = 0; i < len; ++i) {
        double v = col[i] - L0[i] * u[0];
        if constexpr (K >= 2) v -= L1[i] * u[1];
        if constexpr (K >= 3) v -= L2[i] * u[2];
        col[i] = v;
        const double av = std::fabs(v);
        if (av > best_val) {
            best_val = av;
            best_idx = i;
        }
    }
    if (!(std::fabs(col[best_idx]) > std::fabs(col[0]))) best_idx = 0;
    return best_idx;
}

inline int dger4_first_strip_pivot_scalar(int m, int n,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT A, int lda,
    int * RECLU_RESTRICT kp_out)
{
    (void)n;
    (void)ldu;
    (void)lda;
    const double * RECLU_RESTRICT L0 = L;
    const double * RECLU_RESTRICT L1 = L + ldl;
    const double * RECLU_RESTRICT L2 = L + static_cast<std::ptrdiff_t>(2) * ldl;
    const double * RECLU_RESTRICT L3 = L + static_cast<std::ptrdiff_t>(3) * ldl;
    const double u0 = U[0], u1 = U[1], u2 = U[2], u3 = U[3];

    double best_val = -1.0;
    int best_idx = 0;
    for (int i = 0; i < m; ++i) {
        const double v = A[i] - (L0[i]*u0 + L1[i]*u1 + L2[i]*u2 + L3[i]*u3);
        A[i] = v;
        const double av = std::fabs(v);
        if (av > best_val) {
            best_val = av;
            best_idx = i;
        }
    }
    if (m > 0 && !(std::fabs(A[best_idx]) > std::fabs(A[0]))) best_idx = 0;
    *kp_out = best_idx;
    return 1;
}

// --- Unit-lower triangular solve (LTRI) -------------------------------------

inline void ltri_base_scalar(int t, int r,
    const double * RECLU_RESTRICT A, int lda,
    double * RECLU_RESTRICT B, int ldb)
{
    if (t <= 1 || r <= 0) return;
    for (int j = 0; j < r; ++j) {
        double * RECLU_RESTRICT bj = B + static_cast<std::ptrdiff_t>(j) * ldb;
        for (int i = 1; i < t; ++i) {
            double s = bj[i];
            for (int k = 0; k < i; ++k)
                s -= A[i + static_cast<std::ptrdiff_t>(k) * lda] * bj[k];
            bj[i] = s;
        }
    }
}

inline void ltri_small_panel_scalar(int jb, int nrhs,
    const double * RECLU_RESTRICT L, int lda,
    double * RECLU_RESTRICT U, int ldb)
{
    ltri_base_scalar(jb, nrhs, L, lda, U, ldb);
}

// Exact ragged tail (1..3 remaining rows) shared by NEON & AVX2 ltri_strip.
template <int NB>
inline void ltri_tail_scalar(int t, int i0,
    const double * RECLU_RESTRICT A, int lda,
    double * RECLU_RESTRICT Bs, int ldb)
{
    for (int row = i0; row < t; ++row) {
        double s[NB];
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j)
            s[j] = Bs[row + static_cast<std::ptrdiff_t>(j) * ldb];
        for (int k = 0; k < row; ++k) {
            const double lrk = A[row + static_cast<std::ptrdiff_t>(k) * lda];
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j)
                s[j] -= lrk * Bs[k + static_cast<std::ptrdiff_t>(j) * ldb];
        }
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j)
            Bs[row + static_cast<std::ptrdiff_t>(j) * ldb] = s[j];
    }
}

// --- LU triangular solve (DGETRS) -------------------------------------------

// Portable scalar LU triangular solve (also used as exact IEEE fallback when
// any diagonal |U(k,k)| < sfmin so 1.0/U(k,k) could overflow).

inline void dgetrs_scalar_n(int n, int nrhs,
                            const double * RECLU_RESTRICT A, int lda,
                            const int * RECLU_RESTRICT ipiv,
                            double * RECLU_RESTRICT B, int ldb)
{
    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);
    reclu_laswp(n, ipiv, B, ldb, nrhs);

    for (int r = 0; r < nrhs; ++r) {
        double * RECLU_RESTRICT x = B + static_cast<std::ptrdiff_t>(r) * ldb;

        // Forward substitution: L * y = P^T * b (unit diagonal)
        for (int k = 0; k < n; ++k) {
            const double xk = x[k];
            if (xk != 0.0) {
                const double * RECLU_RESTRICT col = A + static_cast<std::ptrdiff_t>(k) * ld;
                for (int i = k + 1; i < n; ++i) x[i] -= col[i] * xk;
            }
        }

        // Back substitution: U * x = y (non-unit diagonal)
        for (int k = n - 1; k >= 0; --k) {
            const double * RECLU_RESTRICT col = A + static_cast<std::ptrdiff_t>(k) * ld;
            const double xk = x[k] / col[k];
            x[k] = xk;
            if (xk != 0.0) {
                for (int i = 0; i < k; ++i) x[i] -= col[i] * xk;
            }
        }
    }
}

inline void dgetrs_scalar_t(int n, int nrhs,
                            const double * RECLU_RESTRICT A, int lda,
                            const int * RECLU_RESTRICT ipiv,
                            double * RECLU_RESTRICT B, int ldb)
{
    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);

    for (int r = 0; r < nrhs; ++r) {
        double * RECLU_RESTRICT x = B + static_cast<std::ptrdiff_t>(r) * ldb;

        // Forward substitution: U^T * y = b (non-unit diagonal)
        for (int k = 0; k < n; ++k) {
            const double * RECLU_RESTRICT col = A + static_cast<std::ptrdiff_t>(k) * ld;
            double sum = x[k];
            for (int i = 0; i < k; ++i) sum -= col[i] * x[i];
            x[k] = sum / col[k];
        }

        // Back substitution: L^T * z = y (unit diagonal)
        for (int k = n - 1; k >= 0; --k) {
            const double * RECLU_RESTRICT col = A + static_cast<std::ptrdiff_t>(k) * ld;
            double sum = x[k];
            for (int i = k + 1; i < n; ++i) sum -= col[i] * x[i];
            x[k] = sum;
        }
    }

    reclu_laswp_rev(n, ipiv, B, ldb, nrhs);
}

#endif // RECLU_KERNELS_SCALAR_HPP
