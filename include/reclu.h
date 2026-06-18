#ifndef RECLU_H
#define RECLU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Unblocked LU factorization with partial (row) pivoting.
 *
 * Computes  A = P * L * U  in place, where P is a permutation matrix,
 * L is unit lower triangular (m-by-min(m,n)) and U is upper triangular
 * (min(m,n)-by-n). It mirrors the LAPACK DGETF2 / DGETRF reference
 * algorithm (same pivoting and outputs); with floating-point contraction
 * enabled (e.g. fused multiply-add, the default on many targets) the trailing
 * update rounds differently from the non-FMA reference, so results can differ
 * by a rounding unit and exact-zero singularity detection is not guaranteed
 * for near-singular inputs. Outputs use Fortran (1-based) indexing.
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
 *         <0 : argument -info had an illegal value
 *              (-1: m, -2: n, -4: lda)
 *         >0 : U(info,info) is exactly zero; the factorization
 *              completed but U is singular.
 */
void reclu_lu(int m, int n, double *A, int lda, int *ipiv, int *info);

/* Partial-pivot search (LAPACK idamax): the 1-based index of the
 * largest-magnitude element of a[0:n], with ties resolved to the lowest index.
 * NEON-vectorized on AArch64, with a scalar fallback on other targets. This is
 * the trailing-update-independent pivot scan used by the LU; exposed for reuse
 * by other kernels.
 *
 *   a   contiguous column of n doubles (unit stride, incx == 1)
 *   n   element count
 *
 * Returns the 1-based pivot index, or 0 when n < 1.
 */
int32_t find_pivot_neon(const double *a, int32_t n);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RECLU_H */
