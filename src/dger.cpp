#include "dger.hpp"

// Rank-1 update  A -= x * y^T  (the LU trailing-submatrix update). x is the
// (contiguous) pivot column; y is the pivot row, passed with incy = lda so it
// is read in place. The architecture is
// selected entirely inside dger.hpp; dger_dispatch picks the production
// <MR, JBS> tile per instruction set so both ABI entry points below inline the
// same kernel body. See dger_neon.hpp / dger_avx2.hpp for the operand contract
// and the MR (row vectors) / JBS (jammed columns) tile parameters.
namespace {
inline void dger_dispatch(int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    // Tile is <rows, cols>; the row count is a multiple of the ISA's vector width
    // (2 for NEON, 4 for AVX2). All three below are the same 8-row x 4-column tile.
#if defined(__ARM_NEON)
    // <8,4> (8 rows x 4 jammed columns) measured best on the NEON LU-walk
    // micro-benchmark. dger_kernel 16-byte-aligns every column store (peeling a
    // leading row, and for odd lda splitting the columns by parity) to avoid the
    // Apple-Silicon misalignment penalty -- see dger_neon.hpp. Re-confirm with
    // bench_kernels when retuning; the grid now also covers wider tiles.
    dger_kernel<8, 4>(m, n, x, y, incy, A, lda);
#elif defined(__AVX2__) && defined(__FMA__)
    dger_kernel<8, 4, /*vec_rem=*/true>(m, n, x, y, incy, A, lda);
#else
    dger_kernel<4, 4>(m, n, x, y, incy, A, lda);   // scalar fallback (RB == 4)
#endif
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
