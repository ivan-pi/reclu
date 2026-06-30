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

`dger_ispc` matches the in-tree DGER kernel [`dger_c`](../../src/dger.cpp): the
BLAS-shaped `(m, n, x, y, incy, A, lda)` signature with the scale fixed at `-1`,
so `generic_lu.cpp` drives the ISPC path with the same operands it passes to
`dger_c` and the two are interchangeable.

### Column blocking (JBS)

Rather than sweeping one trailing column at a time, `rank1_strip_ispc` processes
`JBS` columns per pass: inside a `foreach` over the rows it loads the pivot value
`x[i]` once and reuses it across the `JBS` columns (`JBS` independent `fnmadd`
chains for latency hiding), with the `JBS` pivot-row multipliers broadcast once
into a small `yb[]` array. The block width is a plain `uniform int` parameter;
the strip is `inline`, so the main sweep's compile-time-constant `JBS` lets the
compiler unroll the inner loop on its own (`yb[]` is sized to `JBS`, which bounds
the width). The drain reuses the same strip at a runtime width.

### Column drain

After the `JBS`-wide main sweep, fewer than `JBS` columns remain. They are
drained by progressively halved strips `JBS/2, JBS/4, …, 1`, largest-first, to
keep the wider jammed strips (and their latency hiding) in play as long as
possible — a `for (w = JBS/2; w >= 1; w /= 2)` loop with a `while (j + w <= n)`
guard. The `while` (not `if`) lets a non-power-of-two `JBS` leave more than one
block of a given width and still drain completely.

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
  header. The file also exports a Fortran-ABI adapter `dger_ispc_` (kernel
  argument order `m, n, A, lda, x, y, incy`), which the `bench_dger` driver
  benches next to the shipped kernels when the library is built with
  `RECLU_USE_ISPC`.
- The `assume(...)` hints in `dger_ispc` encode invariants that always hold at
  the call site (the trailing block is non-empty, `lda` spans its rows), letting
  ISPC drop bounds reasoning. They are only valid because `update_trailing` is
  called exclusively for `k < min(m,n) - 1`.
- The symbol matches `dger_c` but is not a strict BLAS DGER: it computes
  `A -= x * y^T` with the scalar hard-wired to `-1` (the LU trailing update), so
  there is no `alpha` argument.
- ISPC emits fused multiply-add (`fnmadd`) for the update, so results can
  differ from the non-FMA scalar C++ path by a rounding ulp. The factorization
  stays correct (reconstruction error is at the roundoff level), but a
  mathematically singular matrix may not produce an *exactly* zero pivot under
  FMA. The singular-detection test therefore uses a structurally zero column
  rather than relying on exact cancellation.
