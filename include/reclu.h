#ifndef RECLU_H
#define RECLU_H

#ifdef __cplusplus
extern "C" {
#endif

/* Unblocked LU factorization with partial (row) pivoting.
 *
 * Computes  A = P * L * U  in place, where P is a permutation matrix,
 * L is unit lower triangular (m-by-min(m,n)) and U is upper triangular
 * (min(m,n)-by-n). This mirrors the LAPACK xGETRF2 reference behaviour
 * and uses Fortran (1-based) indexing for the outputs.
 *
 *   m     number of rows of A                       (m >= 0)
 *   n     number of columns of A                    (n >= 0)
 *   A     column-major matrix, dimension lda*n;
 *         overwritten by L (below the diagonal,
 *         unit diagonal not stored) and U.
 *   lda   leading dimension of A                    (lda >= max(1,m))
 *   ipiv  pivot indices, dimension min(m,n); row i
 *         was interchanged with row ipiv[i]         (1-based)
 *   info  0  : success
 *         >0 : U(info,info) is exactly zero; the factorization
 *              completed but U is singular.
 */
void cxx_generic_lu(int m, int n, double *A, int lda, int *ipiv, int *info);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RECLU_H */
