// SPMD rank-1 update kernel for the unblocked LU factorization, written in
// Intel ISPC (https://ispc.github.io). See experiments/ispc/README.md.
//
// This is the `foreach_tiled` companion to update_ispc.ispc. Both express the
// same trailing-update DGER (A -= x * y^T, scale fixed at -1) and match the
// in-tree dger_c ABI (src/dger.cpp): the BLAS-shaped (m, n, x, y, incy, A, lda)
// signature, x the contiguous pivot column (incx == 1), y the pivot row read
// with stride incy. They differ only in how the iteration domain is mapped to
// the gang:
//
//   * update_ispc.ispc uses `foreach` over the rows of a hand-tiled JBS-column
//     strip -- the gang vectorizes the row dimension, so each program instance
//     walks contiguous rows of one trailing column (coherent loads/stores), and
//     the column tiling is written by hand.
//
//   * this file uses `foreach_tiled` over the full 2D (j, i) domain and lets
//     ispc tile *both* dimensions compactly across the gang (e.g. a 2x4 block of
//     the (j, i) domain per gang on an 8-wide target). There is no hand tiling
//     and no inner column loop -- the whole rank-1 update is one statement.
//
// The trade-off is the one the ispc Performance Guide describes for
// foreach_tiled: a compact 2D decomposition improves control-flow coherence at
// the cost of memory coherence. Here the loop body has no divergent control
// flow, so there is nothing for the tiling to help, while A[i + j*lda] is no
// longer a contiguous run within a gang (the j component strides by lda), so the
// accesses become gather/scatter. The kernel is therefore expected to be slower
// than the `foreach` strip on this workload; it is included to make that
// contrast measurable side by side (test_rank1_update / bench_dger time both).

// Update the trailing panel of the factorization, matching the dger_c ABI:
//
//    A_ij -= x_i * y_j   for i = 0..m-1, j = 0..n-1
//
// with x the contiguous pivot column (incx = 1), y the pivot row (stride incy),
// and A the trailing block in column-major order with leading dimension lda.
// `export` gives the symbol C linkage; generic_lu.cpp declares the prototype
// directly rather than relying on the ispc-generated header.
export void dger_ispc_tiled(
        uniform int m, uniform int n,
        const uniform double x[],         // pivot column, stride 1
        const uniform double y[],         // pivot row,    stride incy
        uniform int incy,
        uniform double A[],               // trailing block, column stride lda
        uniform int lda)
{
    // Fully general: degenerate extents fall out of the loop bounds. n <= 0 or
    // m <= 0 makes the iteration domain empty, so the foreach_tiled body never
    // runs and m == 0 / n == 0 are no-ops without a special case.
    //
    // i and j are const varying int32 over the gang; ispc maps a compact tile of
    // the (j, i) domain to the program instances each pass and masks the ragged
    // edges of either dimension automatically. x[i], y[j*incy] and A[i + j*lda]
    // become per-lane gather/scatter (the j stride is lda, the y stride incy).
    foreach_tiled (j = 0 ... n, i = 0 ... m) {
        A[i + j * lda] -= x[i] * y[j * incy];
    }
}

// Fortran ABI adapter (gfortran's single trailing underscore): lets the external
// subroutine `dger_ispc_tiled` be called straight from Fortran -- e.g. the
// bench_dger driver -- with no bind(c) wrapper. Arguments arrive by reference in
// the kernel order (m, n, A, lda, x, y, incy), mirroring dger_ispc_ in
// update_ispc.ispc and dger_c_ in src/dger.cpp.
export void dger_ispc_tiled_(
        const uniform int * uniform m, const uniform int * uniform n,
        uniform double * uniform A, const uniform int * uniform lda,
        const uniform double * uniform x, const uniform double * uniform y,
        const uniform int * uniform incy)
{
    dger_ispc_tiled(*m, *n, x, y, *incy, A, *lda);
}
