// SPMD rank-1 update kernel for the unblocked LU factorization, written in
// Intel ISPC (https://ispc.github.io). See experiments/ispc/README.md.
//
// Enabled with -DRECLU_USE_ISPC=ON, this replaces the `update_trailing` step in
// src/generic_lu.cpp. `dger_ispc` matches the in-tree DGER kernel dger_c
// (src/dger.cpp): the BLAS-shaped (m, n, x, y, incy, A, lda) signature, scale
// fixed at -1, computing A -= x * y^T over the trailing block. x is the
// contiguous pivot column (incx == 1); y is the pivot row read with incy = lda.
//
// `foreach` does the lane splitting (4 doubles/AVX2, 8/AVX-512, 2/NEON, ...) and
// masks the ragged row tail automatically, re-targeting to other ISAs from the
// same source -- so only the column tiling is written by hand.

// Number of trailing columns updated per pass: x[i] is held in a register and
// reused across JBS columns (JBS independent fnmadd chains, latency hiding). Also
// sizes the broadcast array below, so it bounds the strip width. Overridable at
// compile time via -DRECLU_ISPC_JBS= (wired to the CMake cache var).
#ifndef RECLU_ISPC_JBS
#define RECLU_ISPC_JBS 4
#endif

// Rank-1 update of a jb-column strip:  As -= x * ys^T, where As is the strip's
// first column (stride lda) and ys its first pivot-row entry (stride incy). Only
// the row dimension is vectorized -- `foreach` splits it into gangs and masks the
// tail. The jb pivot-row multipliers are broadcast once into yb[] to stay
// register-resident; each loaded xv then feeds jb independent fnmadds. When jb is
// constant at the (inlined) call site both loops unroll.
inline void rank1_strip_ispc(
        uniform int jb,
        uniform int m,
        const uniform double x[],         // pivot column, stride 1
        const uniform double ys[],        // pivot-row strip base, stride incy
        uniform int incy,
        uniform double As[],              // strip base, column stride lda
        uniform int lda)
{
    assume(jb <= RECLU_ISPC_JBS);         // yb[] spans every live entry

    uniform double yb[RECLU_ISPC_JBS];
    for (uniform int jj = 0; jj < jb; jj++)
        yb[jj] = ys[jj * incy];

    foreach (i = 0 ... m) {
        double xv = x[i];
        for (uniform int jj = 0; jj < jb; jj++)
            As[i + jj * lda] -= yb[jj] * xv;
    }
}

// Core trailing-panel update, matching the dger_c ABI:
//
//    A_ij -= x_i * y_j   for i = 0..m-1, j = 0..n-1
//
// with x the contiguous pivot column (incx = 1), y the pivot row (stride incy),
// and A the trailing block in column-major order with leading dimension lda.
//
// Kept unexported so the exported entry points below can call it without ISPC
// warning about ISPC-to-ISPC calls into an exported symbol. Since ISPC 1.29 such
// calls warn, and from 1.30 exported functions generate only their external
// (C/C++-callable) version by default -- so the internal call would break -- the
// fix being to route ISPC-to-ISPC calls through a non-exported function. See
// "Updating ISPC Programs For Changes In ISPC 1.29.0" at
// https://ispc.github.io/ispc.html.
static void dger_ispc_impl(
        uniform int m, uniform int n,
        const uniform double x[],         // pivot column, stride 1
        const uniform double y[],         // pivot row,    stride incy
        uniform int incy,
        uniform double A[],               // trailing block, column stride lda
        uniform int lda)
{
    // Fully general: degenerate extents fall out of the loop bounds -- n <= 0
    // skips both loops, and m <= 0 leaves each strip's row `foreach` empty -- so
    // m == 0 or n == 0 is a no-op without a special case.
    uniform int j = 0;

    // Main sweep: JBS columns per pass (constant width -> unrolled strip).
    for (; j + RECLU_ISPC_JBS <= n; j += RECLU_ISPC_JBS)
        rank1_strip_ispc(RECLU_ISPC_JBS, m, x, &y[j * incy], incy,
                         &A[j * lda], lda);

    // Column remainder (< JBS columns left): drain by halving -- strips of
    // JBS/2, JBS/4, ..., 1, largest-first, to keep the wider jammed strips in
    // play as long as possible. The `while` lets a non-power-of-two JBS leave
    // more than one block of a given width and still drain completely.
    for (uniform int w = RECLU_ISPC_JBS / 2; w >= 1; w /= 2)
        while (j + w <= n) {
            rank1_strip_ispc(w, m, x, &y[j * incy], incy, &A[j * lda], lda);
            j += w;
        }
}

// C-linkage entry point. `export` gives the symbol C linkage; generic_lu.cpp
// declares the prototype directly rather than relying on the ispc-generated
// header.
export void dger_ispc(
        uniform int m, uniform int n,
        const uniform double x[],         // pivot column, stride 1
        const uniform double y[],         // pivot row,    stride incy
        uniform int incy,
        uniform double A[],               // trailing block, column stride lda
        uniform int lda)
{
    dger_ispc_impl(m, n, x, y, incy, A, lda);
}

// Fortran entry point, platform-specific name mangling (trailing underscore):
// lets the subroutine `dger_ispc` be called straight from Fortran -- e.g. the
// bench_dger driver -- with no bind(c) wrapper. Arguments arrive by reference in
// the kernel order (m, n, A, lda, x, y, incy), mirroring dger_c_ in src/dger.cpp.
export void dger_ispc_(
        const uniform int * uniform m, const uniform int * uniform n,
        uniform double * uniform A, const uniform int * uniform lda,
        const uniform double * uniform x, const uniform double * uniform y,
        const uniform int * uniform incy)
{
    dger_ispc_impl(*m, *n, x, y, *incy, A, *lda);
}
