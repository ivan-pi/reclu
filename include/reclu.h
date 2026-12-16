#ifndef RECLU_H
#define RECLU_H

#ifdef __cplusplus
extern "C" {
#endif

/* Unblocked (register-blocked micro-panel) LU factorization with partial
 * (row) pivoting.
 *
 * Computes  A = P * L * U  in place, where P is a permutation matrix,
 * L is unit lower triangular (m-by-min(m,n)) and U is upper triangular
 * (min(m,n)-by-n). Mirrors LAPACK DGETF2 / DGETRF semantics with Fortran
 * 1-based pivot indices in `ipiv`.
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

/* Recursively blocked LU factorization with partial pivoting (Toledo 1997 /
 * RecursiveFactorization.jl style). Uses the default tuned blocksize and
 * crossover threshold; identical contract and calling convention to reclu_lu.
 */
void reclu_rlu(int m, int n, double *A, int lda, int *ipiv, int *info);

/* Recursively blocked LU factorization with explicit tuning knobs:
 *   blocksize  leaf panel width handed to the unblocked micro-panel kernel
 *   threshold  min(m, n) at/below which recursion is skipped entirely
 */
void reclu_rlu_tuned(int m, int n, double *A, int lda, int *ipiv, int *info,
                     int blocksize, int threshold);

/* In-place unit-lower triangular solve:  B := L^{-1} * B, where L is the
 * t-by-t unit lower triangle stored in the strictly lower part of A (diagonal
 * and upper triangle are never read) and B is t-by-r.
 */
void reclu_ltri_solve(int t, int r, const double *A, int lda,
                      double *B, int ldb);

/* Cache-blocked row interchange (DLASWP-equivalent): applies the np 1-based
 * row swaps in `ipiv` (rows 0..np-1 swapped with ipiv[i]-1) to `ncol` columns
 * of the column-major matrix A with leading dimension lda.
 */
void reclu_laswp(int np, const int *ipiv, double *A, int lda, int ncol);

/* Solve a system of linear equations using the LU factorization computed by
 * reclu_lu / reclu_rlu / LAPACK DGETRF:
 *   trans = 'N' / 'n' :  A   * X = B   (P * L * U * X = B)
 *   trans = 'T' / 't' /
 *           'C' / 'c' :  A^T * X = B   (U^T * L^T * P^T * X = B)
 *
 * Mirrors LAPACK DGETRS semantics with 1-based pivot indices in `ipiv`.
 * Uses upfront vectorized diagonal reciprocals, 4-pivot blocking, and
 * RHS-in-SIMD-lanes kernels for small/medium problems, dispatching to vendor
 * BLAS DTRSM for large multi-RHS solves.
 *
 *   trans 'N'/'n' (no transpose) or 'T'/'t'/'C'/'c' (transpose)
 *   n     order of A                                (n >= 0)
 *   nrhs  number of right-hand sides (columns of B) (nrhs >= 0)
 *   A     LU factors, dimension lda*n
 *   lda   leading dimension of A                    (lda >= max(1,n))
 *   ipiv  1-based pivot indices, dimension n
 *   B     column-major RHS matrix (ldb*nrhs); overwritten by solution X
 *   ldb   leading dimension of B                    (ldb >= max(1,n))
 *   info  0  : success
 *         <0 : argument -info had an illegal value
 *              (-1: trans, -2: n, -3: nrhs, -5: lda, -8: ldb)
 */
void reclu_dgetrs(char trans, int n, int nrhs,
                  const double *A, int lda, const int *ipiv,
                  double *B, int ldb, int *info);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RECLU_H */
