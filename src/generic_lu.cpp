#include "reclu.h"

#include <cmath>
#include <limits>

/* Column-major linear index into a matrix with leading dimension lda. */
#define ida(i, j) ((i) + (j) * lda)

/* Index (0-based) of the largest magnitude entry in column k, searched over
 * rows k..m-1 (the sub-diagonal block including the diagonal). */
static inline int find_pivot(int m, const double *__restrict A, int lda, int k) {

    int kp = k;
    double pmax = std::fabs(A[ida(k, k)]);

    for (int i = k + 1; i < m; i++) {
        const double aik = std::fabs(A[ida(i, k)]);
        if (aik > pmax) {
            pmax = aik;
            kp = i;
        }
    }
    return kp;
}

/* Swap rows k and kp across all n columns (stride lda). */
static inline void rowswap(int n, double *__restrict A, int lda, int k, int kp) {

    for (int j = 0; j < n; j++) {
        const double tmp = A[ida(k, j)];
        A[ida(k, j)] = A[ida(kp, j)];
        A[ida(kp, j)] = tmp;
    }
}

/* Compute the multipliers in the sub-diagonal of column k (rows k+1..m-1).
 * Akk is the (already pivoted) diagonal element. For pivots at or above the
 * safe minimum we multiply by the reciprocal; for tiny/denormal pivots we
 * divide directly, to avoid overflow (matches LAPACK DGETF2). */
static inline void scale_column(int m, double *__restrict A, int lda, int k,
                                double Akk, double sfmin) {

    if (std::fabs(Akk) >= sfmin) {
        const double Akkinv = 1.0 / Akk;
        #pragma omp simd
        for (int i = k + 1; i < m; i++) {
            A[ida(i, k)] *= Akkinv;
        }
    } else {
        for (int i = k + 1; i < m; i++) {
            A[ida(i, k)] /= Akk;
        }
    }
}

/* Rank-1 update of the trailing submatrix:
 *     A(i,j) -= A(i,k) * A(k,j)   for i,j in k+1..m-1, k+1..n-1.
 *
 * The pivot column is read once; each trailing column is a contiguous
 * stride-1 loop. Columns j > k never alias column k, so __restrict is safe. */
static inline void update_trailing(int m, int n, double *__restrict A, int lda, int k) {

    const double *__restrict pivcol = &A[ida(0, k)]; /* column k */

    for (int j = k + 1; j < n; j++) {
        const double akj = A[ida(k, j)];
        double *__restrict colj = &A[ida(0, j)];
        #pragma omp simd
        for (int i = k + 1; i < m; i++) {
            colj[i] -= pivcol[i] * akj;
        }
    }
}

extern "C"
void reclu_lu(int m, int n, double *A, int lda, int *ipiv, int *info) {

    /* Test the input parameters (argument positions match the reference:
     * m, n, A, lda -> a bad value sets info to the negated position). */
    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (m < 1 ? 1 : m)) {
        *info = -4;
    }
    if (*info != 0) {
        return;
    }

    /* Quick return if possible. */
    if (m == 0 || n == 0) {
        return;
    }

    /* Smallest safe number such that 1/sfmin does not overflow
     * (LAPACK DLAMCH('S')). */
    const double sfmin = std::numeric_limits<double>::min();

    const int minmn = m < n ? m : n;

    for (int k = 0; k < minmn; k++) {

        /* Find pivot and record it (Fortran 1-based indexing). */
        const int kp = find_pivot(m, A, lda, k);
        ipiv[k] = kp + 1;

        /* Pivot value (read before the swap; afterwards it sits at (k,k)). */
        const double Akk = A[ida(kp, k)];

        if (Akk != 0.0) {

            if (kp != k) {
                rowswap(n, A, lda, k, kp);
            }

            if (k < m - 1) {
                scale_column(m, A, lda, k, Akk, sfmin);
            }

        } else if (*info == 0) {
            /* Singular U: record the first zero pivot (Fortran 1-based). */
            *info = k + 1;
        }

        if (k < minmn - 1) {
            update_trailing(m, n, A, lda, k);
        }
    }
}

#undef ida
