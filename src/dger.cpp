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

// Fortran-ABI entry point for the same kernel. The Fortran LU calls this as a
// plain external subroutine `dger_c` (declared via src/dger_c_interface.inc),
// which gfortran mangles to the symbol `dger_c_` defined here -- a single
// trailing underscore (gfortran's default; note -fsecond-underscore would
// instead expect dger_c__). Calling it directly avoids the bind(c) Fortran
// adapter that used to sit between the LU and dger_c.
//
// Arguments arrive by reference in the kernel-menu order (m, n, a, lda, x, y,
// incy); this forwards to the C-ABI dger_c above so the architecture dispatch
// stays in one place (the forward is inlined within this translation unit).
extern "C"
void dger_c_(const int *m, const int *n,
    double * __restrict__ A, const int *lda,
    const double * __restrict__ x,
    const double * __restrict__ y, const int *incy)
{
    dger_c(*m, *n, x, y, *incy, A, *lda);
}
