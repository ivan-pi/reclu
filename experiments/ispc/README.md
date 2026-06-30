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
configured with `RECLU_USE_ISPC`, that function instead calls `update_ispc`
from [`update_ispc.ispc`](update_ispc.ispc), which expresses the inner row loop
with ISPC's `foreach` so the compiler emits SIMD gangs across the rows of each
trailing column. The numerical result is identical; only the code generation of
the update differs.

### Column blocking (JBS)

The update is still a sequence of rank-1 (BLAS-2) updates, but rather than
sweeping one trailing column at a time, `rank1_update_ispc` processes `JBS`
columns per pass. Within a `foreach` over the rows it loads the pivot-column
value `x[i]` once and reuses it across the `JBS` columns, issuing `JBS`
independent `fnmadd` chains. That keeps more work in flight (latency hiding) and
amortizes the `x[i]` load and loop overhead — the same idea as a hand-written
AVX2 kernel that holds `x` in a register and unrolls over columns.

What ISPC removes versus that AVX2 version: `foreach` does the lane splitting
**and** masks the ragged row tail automatically, and re-targets to AVX-512/NEON
from the same source. So the explicit vector loads/stores, the scalar/masked
remainder path, and any `vec_rem` switch are unnecessary here — only the column
remainder (fewer than `JBS` columns left) is handled, with a plain rank-1
`foreach`.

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

By default the compilation ISA is chosen per host: `neon-i32x4` on an aarch64
host (Apple Silicon) and ispc's host default on x86. ispc's own `--target`
autodetection assumes an x86 host, so without this it would fall back to an AVX
target such as `avx2-i64x4` even on Apple Silicon. To pin the ISA, pass
`--target` through the standard `CMAKE_ISPC_FLAGS` (this takes precedence over
the per-host default):

```sh
cmake -B build -DRECLU_USE_ISPC=ON -DCMAKE_ISPC_FLAGS="--target=avx512skx-i64x8"
```

On Apple Silicon a native build needs nothing beyond `-DRECLU_USE_ISPC=ON`;
`--target=neon-i32x4` is selected automatically. Put any `--target` / `--arch`
overrides in `CMAKE_ISPC_FLAGS`, not in `CMAKE_ISPC_COMPILER` (which is just the
path to the `ispc` executable):

```sh
# correct: compiler is just the path; ISA goes in the flags
cmake -B build -DRECLU_USE_ISPC=ON \
  -DCMAKE_ISPC_COMPILER=/opt/homebrew/bin/ispc \
  -DCMAKE_ISPC_FLAGS="--target=neon-i32x4"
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

- `update_ispc` is declared `export`, so it has C linkage; `generic_lu.cpp`
  declares the prototype directly rather than relying on the ispc-generated
  header.
- The `assume(...)` hints in `rank1_update_ispc` encode invariants that always
  hold at the call site (the trailing block is non-empty), letting ISPC drop
  bounds and remainder handling. They are only valid because `update_trailing`
  is called exclusively for `k < min(m,n) - 1`.
- The kernel is named `rank1_update` rather than after a BLAS routine on
  purpose: it computes `A22 -= x * y^T`, which resembles DGER but is not a
  strict DGER (the scalar is hard-wired to -1 and the signature differs), and
  the inner per-column step is an axpy (`y -= a * x`) rather than a Level-1
  DAXPY (`y += a * x`).
- ISPC emits fused multiply-add (`fnmadd`) for the update, so results can
  differ from the non-FMA scalar C++ path by a rounding ulp. The factorization
  stays correct (reconstruction error is at the roundoff level), but a
  mathematically singular matrix may not produce an *exactly* zero pivot under
  FMA. The singular-detection test therefore uses a structurally zero column
  rather than relying on exact cancellation.
