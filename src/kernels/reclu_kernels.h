#ifndef RECLU_KERNELS_H
#define RECLU_KERNELS_H

#include "reclu.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- Internal C ABI micro-kernels (consumed by C++ engine & Fortran bind(c)) */

/* Partial-pivot search (IDAMAX): returns 1-based index of largest-magnitude
 * element in a[0..n-1] (earliest index on ties), or 0 if n < 1. */
int32_t find_pivot_c(const double *a, int32_t n);

/* Rank-1 update: A(0:m-1, 0:n-1) -= x(0:m-1) * y(0:n-1; stride incy)^T. */
void dger_c(int m, int n,
            const double *x, const double *y, int incy,
            double *A, int lda);

/* Rank-4 update: A(0:m-1, 0:n-1) -= L(0:m-1, 0:3) * U(0:3, 0:n-1).
 * L is m-by-4 (stride ldl), U is 4-by-n (stride ldu), A is m-by-n (stride lda). */
void dger4_c(int m, int n,
             const double *L, int ldl,
             const double *U, int ldu,
             double *A, int lda);

/* Base-case SIMD register-blocked unit-lower triangular solve (no DGEMM). */
void reclu_ltri_base_c(int t, int r,
                       const double *A, int lda,
                       double *B, int ldb);

/* Unchecked panel LU factorization (callers guarantee m>=0, n>=0, lda>=max(1,m)). */
void reclu_panel_lu_nocheck(int m, int n, double *A, int lda,
                            int *ipiv, int *info);

/* Recursively blocked LU with configurable backend policy:
 *   use_vendor_trsm  : 0 = reclu_ltri_solve, 1 = vendor DTRSM
 *   use_vendor_laswp : 0 = reclu_laswp,      1 = vendor DLASWP (when available)
 */
void reclu_rlu_dispatch(int m, int n, double *A, int lda,
                        int *ipiv, int *info,
                        int blocksize, int threshold,
                        int use_vendor_trsm, int use_vendor_laswp);

/* --- Portable Fortran BLAS/LAPACK bridge (implemented in reclu_blas_bridge.F90) */

/* C := beta*C + alpha*A*B  (transa='N', transb='N'). */
void reclu_dgemm_nn_f(int m, int n, int k,
                      double alpha, const double *A, int lda,
                      const double *B, int ldb,
                      double beta, double *C, int ldc);

/* Reverse-order cache-blocked row interchange (i = np-1 down to 0). */
void reclu_laswp_rev(int np, const int *ipiv, double *A, int lda, int ncol);

/* B := L^{-1} * B  via vendor BLAS DTRSM('L','L','N','U', alpha=1). */
void reclu_dtrsm_llnu_f(int m, int n,
                        const double *A, int lda,
                        double *B, int ldb);

/* General left-side vendor BLAS DTRSM('L', uplo, trans, diag, alpha=1):
 *   uplo_upper: 0 -> 'L', 1 -> 'U'
 *   trans_t   : 0 -> 'N', 1 -> 'T'
 *   diag_unit : 0 -> 'N', 1 -> 'U'
 */
void reclu_dtrsm_l_f(int uplo_upper, int trans_t, int diag_unit,
                     int m, int n,
                     const double *A, int lda,
                     double *B, int ldb);

/* Row interchange via vendor LAPACK DLASWP (falls back to reclu_laswp if no LAPACK). */
void reclu_dlaswp_f(int np, const int *ipiv, double *A, int lda, int ncol);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RECLU_KERNELS_H */
