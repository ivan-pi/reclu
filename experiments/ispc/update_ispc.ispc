// SPMD rank-1 update kernel for the unblocked LU factorization, written in
// Intel ISPC (https://ispc.github.io).
//
// This is an experiment: when reclu is configured with -DRECLU_USE_ISPC=ON the
// `update_trailing` step in src/generic_lu.cpp is replaced by a call to
// `dger_ispc` below (see experiments/ispc/README.md). The numerical result is
// identical to the scalar C++ kernel; only the trailing rank-1 update is
// vectorized through ISPC's foreach/gang model.
//
// Interface. `dger_ispc` mirrors the in-tree DGER micro-kernel dger_c
// (src/dger.cpp): the BLAS-shaped (m, n, x, y, incy, A, lda) signature with the
// scale factor hard-wired to -1, computing A -= x * y^T over the trailing block.
// generic_lu.cpp drives the ISPC path with exactly the same operands it passes
// to dger_c, so the two are drop-in interchangeable. x is the contiguous pivot
// column (incx == 1, length m); y is the pivot row read in place with incy = lda
// (length n); A is the trailing block with column stride lda.
//
// Note what ISPC handles for us, compared to a hand-written AVX2/NEON intrinsics
// kernel (dger_avx2.hpp / dger_neon.hpp): `foreach` performs the lane splitting
// (4 doubles/AVX2, 8/AVX-512, 2/NEON, ...) AND masks the ragged row tail
// automatically, and the kernel re-targets to other ISAs from the same source.
// So the explicit vector loads/stores, the scalar/masked row remainder, and any
// `vec_rem`-style switch have no counterpart here -- only the *column* tiling and
// the column remainder are expressed by hand.
//
// Column block width as a plain parameter. The strip kernel takes the block
// width `jb` as an ordinary uniform int rather than a template parameter. ISPC
// has function templates, but its support is minimal (a template argument must
// be a single literal or template-parameter name -- <jb/2> is a syntax error --
// and there is no `if constexpr`), which made the recursive column drain awkward.
// Passing the width as a value avoids all of that: the strip is `inline`, so when
// the main sweep calls it with the compile-time constant JBS the inlined `jb`
// becomes a constant, the inner loop's trip count is known, and the compiler
// unrolls it and hoists the y-broadcasts with no `#pragma unroll` needed; when
// the drain calls it with a runtime width it stays a plain loop. Benchmarks put
// this at parity with the former templated+unrolled kernel.

// Number of trailing columns updated per pass. Holding the pivot-column value
// x[i] in a register and reusing it across JBS columns gives JBS independent
// fnmadd chains in flight (latency hiding) and amortizes the x[i] load and loop
// overhead. Overridable at compile time (-DRECLU_ISPC_JBS=, wired to the CMake
// cache var); it also sizes the broadcast array below, so it bounds the width.
#ifndef RECLU_ISPC_JBS
#define RECLU_ISPC_JBS 4
#endif

// Rank-1 update of a fixed-width jb-column strip:  As -= x * ys^T, where As is
// the strip's first column (column stride lda) and ys is the strip's first
// pivot-row entry (stride incy). The row dimension is the long one and is the
// only one vectorized -- `foreach` splits it into gangs and masks the tail.
//
// The jb pivot-row multipliers are broadcast once into yb[] so they stay
// register-resident across the row sweep; each loaded xv then feeds jb
// independent fnmadds. yb[] is sized to the max width JBS, and every caller
// passes jb <= JBS (the main sweep uses JBS, the drain less), so the array
// always spans the live entries. When jb is a constant at the (inlined) call
// site both loops have constant trip counts and the compiler unrolls them.
inline void rank1_strip_ispc(
        uniform int jb,
        uniform int m,
        const uniform double x[],         // pivot column, stride 1
        const uniform double ys[],        // pivot-row strip base, stride incy
        uniform int incy,
        uniform double As[],              // strip base, column stride lda
        uniform int lda)
{
    uniform double yb[RECLU_ISPC_JBS];
    for (uniform int jj = 0; jj < jb; jj++)
        yb[jj] = ys[jj * incy];

    foreach (i = 0 ... m) {
        double xv = x[i];
        for (uniform int jj = 0; jj < jb; jj++)
            As[i + jj * lda] -= yb[jj] * xv;
    }
}

// Update the trailing panel of the factorization, matching the dger_c ABI:
//
//    A_ij -= x_i * y_j   for i = 0..m-1, j = 0..n-1
//
// with x the contiguous pivot column (incx = 1), y the pivot row (stride incy),
// and A the trailing block in column-major order with leading dimension lda.
// `export` gives the symbol C linkage; generic_lu.cpp declares the prototype
// directly rather than relying on the ispc-generated header.
export void dger_ispc(
        uniform int m, uniform int n,
        const uniform double x[],         // pivot column, stride 1
        const uniform double y[],         // pivot row,    stride incy
        uniform int incy,
        uniform double A[],               // trailing block, column stride lda
        uniform int lda)
{
    // Invariants at the LU trailing-update call site (k < min(m,n) - 1): the
    // trailing block is non-empty and lda spans its rows. These let ISPC drop
    // redundant bounds reasoning; they hold for every call generic_lu.cpp makes.
    assume(m > 0);
    assume(n > 0);
    assume(lda >= m);

    uniform int j = 0;

    // Main sweep: JBS columns per pass (constant width -> unrolled strip).
    for (; j + RECLU_ISPC_JBS <= n; j += RECLU_ISPC_JBS)
        rank1_strip_ispc(RECLU_ISPC_JBS, m, x, &y[j * incy], incy,
                         &A[j * lda], lda);

    // Column remainder (< JBS columns left): drain by recursive halving --
    // strips of JBS/2, JBS/4, ..., 2, 1, largest-first, to keep the wider jammed
    // strips (and their latency hiding) in play as long as possible. Plain
    // arithmetic on the width here -- unlike a template argument, `w / 2` is
    // perfectly legal. The guard is a `while`, not an `if`: for a power-of-two
    // JBS each width fits at most once (the remainder's binary decomposition),
    // but a non-power-of-two JBS can leave more than one block of a given width,
    // so re-checking drains any remainder correctly for any JBS.
    for (uniform int w = RECLU_ISPC_JBS / 2; w >= 1; w /= 2)
        while (j + w <= n) {
            rank1_strip_ispc(w, m, x, &y[j * incy], incy, &A[j * lda], lda);
            j += w;
        }
}
