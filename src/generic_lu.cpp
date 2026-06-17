#include "reclu.h"

#include <cmath>

/* Column-major linear index into a matrix with leading dimension lda. */
#define ida(i, j) ((i) + (j) * lda)

/* Index (0-based) of the row with the largest magnitude entry in column k,
 * searched over rows k..m-1 (the sub-diagonal block including the diagonal). */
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

/* Scale the sub-diagonal of column k (rows k+1..m-1) by alpha. */
static inline void scale_column(int m, double *__restrict A, int lda, double alpha, int k) {

    #pragma omp simd
    for (int i = k + 1; i < m; i++) {
        A[ida(i, k)] *= alpha;
    }
}

/* Rank-1 update of the trailing submatrix:
 *     A(i,j) -= A(i,k) * A(k,j)   for i,j in k+1..m-1, k+1..n-1.
 *
 * The pivot column (column k) is read once and reused; each trailing
 * column is updated as a contiguous stride-1 loop. Columns j > k never
 * alias column k, so __restrict is safe here. */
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
void cxx_generic_lu(int m, int n, double *A, int lda, int *ipiv, int *info) {

    *info = 0;

    const int minmn = m < n ? m : n;

    for (int k = 0; k < minmn; k++) {

        /* Find pivot and record it (Fortran 1-based indexing). */
        const int kp = find_pivot(m, A, lda, k);
        ipiv[k] = kp + 1;

        if (A[ida(kp, k)] != 0.0) {

            if (kp != k) {
                rowswap(n, A, lda, k, kp);
            }

            /* Compute multipliers below the diagonal of column k. */
            if (k < m - 1) {
                const double Akkinv = 1.0 / A[ida(k, k)];
                scale_column(m, A, lda, Akkinv, k);
            }

        } else if (*info == 0) {
            /* Singular U: record first zero pivot (Fortran 1-based). */
            *info = k + 1;
        }

        /* Apply the rank-1 update to the trailing submatrix. */
        if (k < minmn - 1) {
            update_trailing(m, n, A, lda, k);
        }
    }
}

#undef ida
