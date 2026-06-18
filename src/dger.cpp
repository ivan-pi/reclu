#include "dger.hpp"

// Rank-1 update  A -= x * y^T  (the LU trailing-submatrix update, with the
// DGETF2 -one scale baked in), exported under a stable C ABI for the Fortran LU
// trailing update. The architecture is selected entirely inside dger.hpp; this
// file only picks the production <MR, JBS> tile per instruction set.
//
// x is the (contiguous) pivot column; y is the pivot row, passed with incy = lda
// so it is read in place. See dger_neon.hpp / dger_avx2.hpp for the operand
// contract and for the MR (row vectors) / JBS (jammed columns) tile parameters.
extern "C"
void dger_c(int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
#if defined(__ARM_NEON)
    dger_kernel<1, 6>(m, n, x, y, incy, A, lda);
#elif defined(__AVX2__) && defined(__FMA__)
    dger_kernel<2, 4, /*vec_rem=*/true>(m, n, x, y, incy, A, lda);
#else
    dger_kernel<1, 4>(m, n, x, y, incy, A, lda);   // scalar fallback
#endif
}
