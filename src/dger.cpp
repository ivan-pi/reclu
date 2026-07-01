#include "dger.hpp"

// Rank-1 update  A -= x * y^T  (the LU trailing-submatrix update). x is the
// (contiguous) pivot column; y is the pivot row, passed with incy = lda so it is
// read in place. dger.hpp selects the per-ISA kernel (dger_neon_kernel /
// dger_avx2_kernel / dger_fallback_kernel) behind dger_kernel<RB, JBS>, so both
// ABI entry points below share one call. The tile is <rows, cols>; <8,4> is an
// 8-row x 4-column tile and measured best on the NEON LU walk (the scalar
// fallback ignores it). Re-confirm with bench_kernels when retuning.
namespace {
inline void dger_dispatch(int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    dger_kernel<8, 4>(m, n, x, y, incy, A, lda);
}
} // namespace

// Stable C ABI symbol, used by the C++ LU (src/generic_lu.cpp).
extern "C"
void dger_c(int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    dger_dispatch(m, n, x, y, incy, A, lda);
}

// Fortran ABI symbol dger_c_ (gfortran's single trailing underscore), called by
// the Fortran LU as the external subroutine dger_c -- no bind(c) adapter.
// Arguments arrive by reference in the kernel order (m, n, a, lda, x, y, incy).
extern "C"
void dger_c_(const int *m, const int *n,
    double * __restrict__ A, const int *lda,
    const double * __restrict__ x,
    const double * __restrict__ y, const int *incy)
{
    dger_dispatch(*m, *n, x, y, *incy, A, *lda);
}
