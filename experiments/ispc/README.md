# Experiment: ISPC update kernels

This folder holds an experimental, vectorized version of the LU trailing-update
step written in [Intel ISPC](https://ispc.github.io/) (the Implicit SPMD
Program Compiler).

The single hot loop of the unblocked factorization is the rank-1 update of the
trailing submatrix:

```
A(i,j) -= A(i,k) * A(k,j)    for i = k+1..m-1, j = k+1..n-1
```

In the default build this is the scalar C++ `update_trailing` kernel in
[`src/generic_lu.cpp`](../../src/generic_lu.cpp). When the library is
configured with `RECLU_USE_ISPC`, that function instead calls `dger_ispc`
from [`update_ispc.ispc`](update_ispc.ispc), which expresses the inner row loop
with ISPC's `foreach` so the compiler emits SIMD gangs across the rows of each
trailing column. The numerical result is identical; only the code generation of
the update differs.

### Matching the `dger_c` interface

`dger_ispc` mirrors the in-tree DGER micro-kernel
[`dger_c`](../../src/dger.cpp): the BLAS-shaped
`(m, n, x, y, incy, A, lda)` signature with the scale factor hard-wired to `-1`,
computing `A -= x * y^T` over the trailing block. `generic_lu.cpp` drives the
ISPC path with exactly the same operands it passes to `dger_c` — the contiguous
pivot column (`incx = 1`), the pivot row read in place with `incy = lda`, and the
trailing block base — so the two kernels are drop-in interchangeable. (The
earlier `update_ispc(m, n, A, lda, k)` entry, which took the whole matrix and the
pivot index, has been replaced by this DGER-shaped one.)

### Column blocking (JBS)

The update is still a sequence of rank-1 (BLAS-2) updates, but rather than
sweeping one trailing column at a time, the kernel processes `JBS` columns per
pass through `rank1_strip_ispc<JBS>`. Within a `foreach` over the rows it loads
the pivot-column value `x[i]` once and reuses it across the `JBS` columns,
issuing `JBS` independent `fnmadd` chains. That keeps more work in flight
(latency hiding) and amortizes the `x[i]` load and loop overhead — the same idea
as a hand-written AVX2/NEON kernel that holds `x` in a register and jams columns.

The strip kernel is **templated on the block width** (`template<int JB>`), so the
production `JBS` is chosen once at the entry point and the same source serves any
width. ISPC's template support is minimal: a template argument must be a single
literal or template-parameter name (an arithmetic expression like `<JB/2>` is a
syntax error), and there is no `if constexpr`.

What ISPC removes versus the intrinsics version: `foreach` does the lane
splitting **and** masks the ragged row tail automatically, and re-targets to
AVX-512/NEON from the same source. So the explicit vector loads/stores, the
scalar/masked row remainder, and any `vec_rem` switch are unnecessary here — only
the *column* tiling is expressed by hand.

### Recursive column drain

After the `JBS`-wide main sweep, fewer than `JBS` columns remain. Instead of
finishing them with a single-column axpy each (the previous behaviour), they are
drained with progressively halved strips `JBS/2, JBS/4, …, 2, 1`. The leftover
count has a unique binary decomposition into distinct powers of two, so each
width fires at most once; draining largest-first keeps the wider jammed strips
(and their latency hiding) in play for as long as possible.

Because ISPC rejects `<JB/2>` as a template argument, the halving is threaded
through an explicit chain of integer specializations of `drain_columns_ispc<JB>`
— each level names the next literal width and stops at the `JB == 0` base case.
The drain is kicked off at width `JBS` (a template-parameter name, which *is*
allowed); that top guard never fires (the remainder is `< JBS`) and the chain
immediately steps down through the halves. `JBS` must therefore be a power of two.

`JBS` defaults to 4 and is set at compile time via `-DRECLU_ISPC_JBS=` (wired to
the `RECLU_ISPC_JBS` CMake cache variable below).

## Building

The build uses CMake's native ISPC language support (`enable_language(ISPC)`,
CMake >= 3.19). Enable the experiment when configuring:

```sh
cmake -B build -DRECLU_USE_ISPC=ON
cmake --build build
ctest --test-dir build      # the same test suite, now exercising the ISPC path
```

If `ispc` is not on `PATH`, point CMake at it explicitly:

```sh
cmake -B build -DRECLU_USE_ISPC=ON -DCMAKE_ISPC_COMPILER=/opt/ispc/bin/ispc
```

By default the compilation ISA is left to ispc's autodetection (the most
capable target the build host supports). To pin it, pass `--target` through
the standard `CMAKE_ISPC_FLAGS`:

```sh
cmake -B build -DRECLU_USE_ISPC=ON -DCMAKE_ISPC_FLAGS="--target=avx512skx-i64x8"
```

The column block width can likewise be tuned (default 4); it is passed to ISPC
as `-DRECLU_ISPC_JBS=`:

```sh
cmake -B build -DRECLU_USE_ISPC=ON -DRECLU_ISPC_JBS=8
```

This reproduces the original experiment's recipe, `ispc -O3
--target=avx2-i64x4`, with CMake compiling `update_ispc.ispc` and linking the
resulting object into the `reclu` library.

## Notes

- `dger_ispc` is declared `export`, so it has C linkage; `generic_lu.cpp`
  declares the prototype directly rather than relying on the ispc-generated
  header.
- The `assume(...)` hints in `dger_ispc_kernel` encode invariants that always
  hold at the call site (the trailing block is non-empty, `lda` spans its rows),
  letting ISPC drop bounds reasoning. They are only valid because
  `update_trailing` is called exclusively for `k < min(m,n) - 1`.
- The symbol matches `dger_c` but is not a strict BLAS DGER: it computes
  `A -= x * y^T` with the scalar hard-wired to `-1` (the LU trailing update), so
  there is no `alpha` argument. The inner per-column step is an axpy
  (`y -= a * x`) rather than a Level-1 DAXPY (`y += a * x`).
- ISPC emits fused multiply-add (`fnmadd`) for the update, so results can
  differ from the non-FMA scalar C++ path by a rounding ulp. The factorization
  stays correct (reconstruction error is at the roundoff level), but a
  mathematically singular matrix may not produce an *exactly* zero pivot under
  FMA. The singular-detection test therefore uses a structurally zero column
  rather than relying on exact cancellation.
