#include "reclu.h"

#include <cmath>
#include <limits>

/* Column-major linear index into a matrix with leading dimension lda. */
#define ida(i, j) ((i) + (j) * lda)

/* Unblocked, right-looking LU factorization with partial pivoting.
 *
 * Mathematically equivalent to the recursive LAPACK DGETRF2 (the recursion
 * there is only a blocking strategy over BLAS calls). All the inner kernels
 * -- pivot search, row interchange, column scaling and the rank-1 trailing
 * update -- are inlined into a single routine so the compiler can keep
 * everything hot and vectorize the inner loops. */
extern "C"
void reclu_lu(int m, int n, double *__restrict A, int lda,
              int *__restrict ipiv, int *info) {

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
     * (LAPACK DLAMCH('S')). Below it we divide instead of multiplying by
     * the reciprocal, to avoid overflow on tiny/denormal pivots. */
    const double sfmin = std::numeric_limits<double>::min();

    const int minmn = m < n ? m : n;

    for (int k = 0; k < minmn; k++) {

        /* --- Find pivot: largest magnitude entry in column k, rows k..m-1. */
        int kp = k;
        {
            double pmax = std::fabs(A[ida(k, k)]);
            for (int i = k + 1; i < m; i++) {
                const double aik = std::fabs(A[ida(i, k)]);
                if (aik > pmax) {
                    pmax = aik;
                    kp = i;
                }
            }
        }
        ipiv[k] = kp + 1; /* Fortran 1-based pivot index. */

        /* Pivot value (read before the swap; afterwards it sits at (k,k)). */
        const double Akk = A[ida(kp, k)];

        if (Akk != 0.0) {

            /* --- Apply the row interchange across all n columns. */
            if (kp != k) {
                for (int j = 0; j < n; j++) {
                    const double tmp = A[ida(k, j)];
                    A[ida(k, j)] = A[ida(kp, j)];
                    A[ida(kp, j)] = tmp;
                }
            }

            /* --- Compute multipliers in the sub-diagonal of column k. */
            if (k < m - 1) {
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

        } else if (*info == 0) {
            /* Singular U: record the first zero pivot (Fortran 1-based). */
            *info = k + 1;
        }

        /* --- Rank-1 update of the trailing submatrix:
         *        A(i,j) -= A(i,k) * A(k,j),   i,j in k+1..
         *     The pivot column is read once; each trailing column j > k is a
         *     contiguous stride-1 loop and never aliases the pivot column. */
        if (k < minmn - 1) {
            const double *__restrict pivcol = &A[ida(0, k)];
            for (int j = k + 1; j < n; j++) {
                const double akj = A[ida(k, j)];
                double *__restrict colj = &A[ida(0, j)];
                #pragma omp simd
                for (int i = k + 1; i < m; i++) {
                    colj[i] -= pivcol[i] * akj;
                }
            }
        }
    }
}

#undef ida
