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
// Templating on JBS. ISPC supports function templates, so the per-strip kernel
// is templated on the column-block width and the production width JBS is chosen
// once at the entry point. ISPC's template support is minimal, though: a
// template argument must be a single literal or template-parameter name -- an
// arithmetic expression like <JB/2> is a syntax error -- and there is no `if
// constexpr`. The recursive column drain (see below) therefore threads the
// halving through an explicit chain of integer specializations rather than a
// <JB/2> self-call.

// Column block width: number of trailing columns updated per pass. Holding the
// pivot-column value x[i] in a register and reusing it across JBS columns gives
// JBS independent fnmadd chains in flight (latency hiding) and amortizes the
// x[i] load and loop overhead. Must be a power of two (the drain halves it);
// overridable at compile time (-DRECLU_ISPC_JBS=, wired to the CMake cache var).
#ifndef RECLU_ISPC_JBS
#define RECLU_ISPC_JBS 4
#endif

// Rank-1 update of a fixed-width JB-column strip:  As -= x * ys^T, where As is
// the strip's first column (column stride lda) and ys is the strip's first
// pivot-row entry (stride incy). The row dimension is the long one and is the
// only one vectorized -- `foreach` splits it into gangs and masks the tail; JB
// is a compile-time width so the JB pivot-row broadcasts (yb[]) stay resident
// and the inner loop fully unrolls. Each loaded xv feeds JB independent fnmadds.
template<int JB>
inline void rank1_strip_ispc(
        uniform int m,
        const uniform double x[],         // pivot column, stride 1
        const uniform double ys[],        // pivot-row strip base, stride incy
        uniform int incy,
        uniform double As[],              // strip base, column stride lda
        uniform int lda)
{
    // Broadcast the JB pivot-row multipliers once for the whole strip.
    uniform double yb[JB];
    #pragma unroll
    for (uniform int jj = 0; jj < JB; jj++) {
        yb[jj] = ys[jj * incy];
    }

    // foreach vectorizes over rows and masks the tail; the inner unrolled loop
    // reuses xv across the JB columns -> JB fnmadds per loaded xv.
    foreach (i = 0 ... m) {
        double xv = x[i];
        #pragma unroll
        for (uniform int jj = 0; jj < JB; jj++) {
            As[i + jj * lda] -= yb[jj] * xv;
        }
    }
}

// Recursive column drain. After the JBS-wide main sweep, fewer than JBS columns
// remain; rather than finishing them with a single-column axpy each, drain them
// with progressively halved strips JBS/2, JBS/4, ..., 2, 1. The leftover count
// rem (< JBS) has a unique binary decomposition into distinct powers of two, so
// each width fires at most once -- this `if` ladder reproduces that split while
// keeping the wider jammed strips (and their latency hiding) for as long as
// possible.
//
// The halving is expressed as an explicit chain of integer specializations
// because ISPC rejects <JB/2> as a template argument (see the header note): each
// level names the next literal width and stops at the JB == 0 base case below.
//
// For a power-of-two JBS the kickoff drain_columns_ispc<JBS> resolves to a
// specialization and the chain takes over. The primary template below is the
// safety net for a non-power-of-two JBS (no matching specialization): it simply
// drains every remaining column one at a time, so the result stays correct --
// only the drain is then less tiled. Picking a power-of-two JBS keeps the fast
// recursive-halving path.
template<int JB>
inline void drain_columns_ispc(
        uniform int m, uniform int n, uniform int j0,
        const uniform double x[],
        const uniform double y[], uniform int incy,
        uniform double A[], uniform int lda) {
    for (uniform int j = j0; j < n; j++) {
        rank1_strip_ispc<1>(m, x, &y[j * incy], incy, &A[j * lda], lda);
    }
}

// Base case: nothing left to drain.
template<> inline void drain_columns_ispc<0>(
        uniform int m, uniform int n, uniform int j0,
        const uniform double x[],
        const uniform double y[], uniform int incy,
        uniform double A[], uniform int lda) { }

#define RECLU_ISPC_DRAIN_LEVEL(W, HALF)                                        \
template<> inline void drain_columns_ispc<W>(                                  \
        uniform int m, uniform int n, uniform int j0,                          \
        const uniform double x[],                                             \
        const uniform double y[], uniform int incy,                          \
        uniform double A[], uniform int lda) {                                \
    uniform int j = j0;                                                       \
    if (j + W <= n) {                                                         \
        rank1_strip_ispc<W>(m, x, &y[j * incy], incy, &A[j * lda], lda);      \
        j += W;                                                               \
    }                                                                         \
    drain_columns_ispc<HALF>(m, n, j, x, y, incy, A, lda);                    \
}
RECLU_ISPC_DRAIN_LEVEL(1, 0)
RECLU_ISPC_DRAIN_LEVEL(2, 1)
RECLU_ISPC_DRAIN_LEVEL(4, 2)
RECLU_ISPC_DRAIN_LEVEL(8, 4)
RECLU_ISPC_DRAIN_LEVEL(16, 8)
RECLU_ISPC_DRAIN_LEVEL(32, 16)
RECLU_ISPC_DRAIN_LEVEL(64, 32)
#undef RECLU_ISPC_DRAIN_LEVEL

// Rank-1 update  A -= x * y^T, column-tiled and templated on the block width.
// Full JBS-wide strips go through rank1_strip_ispc<JBS>; the < JBS leftover
// columns are finished by the recursive halving drain.
template<int JBS>
inline void dger_ispc_kernel(
        uniform int m, uniform int n,
        const uniform double x[],
        const uniform double y[], uniform int incy,
        uniform double A[], uniform int lda)
{
    // Invariants at the LU trailing-update call site (k < min(m,n) - 1): the
    // trailing block is non-empty and lda spans its rows. These let ISPC drop
    // redundant bounds reasoning; they hold for every call generic_lu.cpp makes.
    assume(m > 0);
    assume(n > 0);
    assume(lda >= m);

    uniform int j = 0;

    // Main sweep: JBS columns per pass.
    for (; j + JBS <= n; j += JBS) {
        rank1_strip_ispc<JBS>(m, x, &y[j * incy], incy, &A[j * lda], lda);
    }

    // Column remainder: < JBS columns left. Kicked off at width JBS -- that top
    // guard never fires (rem < JBS) and the chain immediately steps to JBS/2,
    // JBS/4, ... Passing JBS (a template-parameter name) sidesteps ISPC's ban on
    // an expression template argument; the halving lives inside the chain.
    drain_columns_ispc<JBS>(m, n, j, x, y, incy, A, lda);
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
    dger_ispc_kernel<RECLU_ISPC_JBS>(m, n, x, y, incy, A, lda);
}
