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
configured with `RECLU_USE_ISPC`, that function instead calls an ISPC kernel.
Two are provided, differing only in how they map the iteration domain to the
SIMD gang:

- [`update_ispc.ispc`](update_ispc.ispc) — `dger_ispc`. Expresses the inner row
  loop with ISPC's `foreach` over a hand-tiled `JBS`-column strip, so the
  compiler emits SIMD gangs across the rows of each trailing column.
- [`update_ispc_tiled.ispc`](update_ispc_tiled.ispc) — `dger_ispc_tiled`.
  Expresses the whole rank-1 update as a single `foreach_tiled` over the 2D
  `(j, i)` domain, letting ISPC tile *both* dimensions compactly across the
  gang. No hand tiling and no inner column loop.

The numerical result is identical for both (and to the scalar baseline up to an
FMA rounding ulp); only the code generation of the update differs.

Both kernels match the in-tree DGER kernel [`dger_c`](../../src/dger.cpp): the
BLAS-shaped `(m, n, x, y, incy, A, lda)` signature with the scale fixed at `-1`,
so `generic_lu.cpp` drives the ISPC path with the same operands it passes to
`dger_c` and the three are interchangeable.

### `foreach` vs `foreach_tiled`

The two ISPC constructs decompose the iteration domain differently (see the
[ispc Performance Guide](https://ispc.github.io/perfguide.html#improving-control-flow-coherence-with-foreach-tiled)).
`foreach` selects contiguous runs of the inner-most dimension, which gives
coherent memory access but can leave control flow incoherent; `foreach_tiled`
maps a compact multi-dimensional block of the domain to the gang, trading some
memory coherence for better control-flow coherence.

For this kernel the loop body has no divergent control flow, so the tiling has
nothing to improve, while `A[i + j*lda]` is no longer a contiguous run within a
gang under `foreach_tiled` (the `j` component strides by `lda`), so the accesses
become gather/scatter. The `foreach_tiled` variant is therefore expected to be
*slower* on this workload — it is included so the contrast can be measured
directly: `test_rank1_update` checks both for correctness and `bench_dger` times
them next to each other.

Both kernels are always compiled into the library when `RECLU_USE_ISPC` is ON.
Which one drives the C++ LU `update_trailing` is selected by the
`RECLU_ISPC_KERNEL` CMake cache variable (`foreach`, the default, or
`foreach_tiled`):

```sh
cmake -B build -DRECLU_USE_ISPC=ON -DRECLU_ISPC_KERNEL=foreach_tiled
```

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
--target=avx2-i64x4`, with CMake compiling `update_ispc.ispc` and
`update_ispc_tiled.ispc` and linking the resulting objects into the `reclu`
library. (`RECLU_ISPC_JBS` affects only the `foreach` strip kernel; the
`foreach_tiled` kernel has no column blocking.)

## Notes

- Both kernels are declared `export`, so they have C linkage; `generic_lu.cpp`
  declares the prototypes directly rather than relying on the ispc-generated
  headers. Each file also exports a Fortran-ABI adapter (`dger_ispc_` /
  `dger_ispc_tiled_`, kernel argument order `m, n, A, lda, x, y, incy`); when the
  library is built with `RECLU_USE_ISPC`, the `test_rank1_update` suite checks
  both on the same strided/sub-block and degenerate-extent cases as the shipped
  kernels, and the `bench_dger` driver times them next to them.
- Both are fully general rank-1 updates: degenerate extents fall out of the loop
  bounds, so `m == 0` / `n == 0` are no-ops without a special case (`n <= 0`
  skips `dger_ispc`'s loops and empties `dger_ispc_tiled`'s domain; `m <= 0`
  leaves each strip's row `foreach` empty and likewise empties the tiled domain).
  `dger_ispc`'s one remaining `assume` is internal to the strip
  (`jb <= RECLU_ISPC_JBS`), which bounds the `yb[]` broadcast array and always
  holds by construction; `dger_ispc_tiled` has no `assume`.
- The symbols match `dger_c` but are not a strict BLAS DGER: they compute
  `A -= x * y^T` with the scalar hard-wired to `-1` (the LU trailing update), so
  there is no `alpha` argument.
- ISPC emits fused multiply-add (`fnmadd`) for the update, so results can
  differ from the non-FMA scalar C++ path by a rounding ulp. The factorization
  stays correct (reconstruction error is at the roundoff level), but a
  mathematically singular matrix may not produce an *exactly* zero pivot under
  FMA. The singular-detection test therefore uses a structurally zero column
  rather than relying on exact cancellation.
