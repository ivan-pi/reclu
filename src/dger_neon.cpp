#include "dger_neon.hpp"

// Rank-1 update  A -= x * y^T  (the LU trailing-submatrix update, with the
// DGETF2 -one scale baked in), exported under a stable C ABI for the Fortran LU
// trailing update. The register-tiled kernel lives in dger_neon.hpp; this picks
// the production <MR, JBS> tile.
//
// x is the (contiguous) pivot column; y is the pivot row, passed with incy = lda
// so it is read in place. See the header for the operand contract and for the
// MR (row vectors) / JBS (jammed columns) tile parameters.
extern "C"
void dger_c(int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    dger_kernel<1, 6>(m, n, x, y, incy, A, lda);
}
