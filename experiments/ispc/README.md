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

## Building

ISPC must be installed and on `PATH`. Enable the experiment when configuring:

```sh
cmake -B build -DRECLU_USE_ISPC=ON
cmake --build build
ctest --test-dir build      # the same test suite, now exercising the ISPC path
```

The compilation ISA can be overridden (default `avx2-i64x4`):

```sh
cmake -B build -DRECLU_USE_ISPC=ON -DRECLU_ISPC_TARGET=avx512skx-i64x8
```

CMake invokes ISPC with the same recipe used during the original experiments:

```sh
ispc -O3 --target=avx2-i64x4 -o update_ispc.o update_ispc.ispc
```

and links the resulting object into the `reclu` library.

## Notes

- `update_ispc` is declared `export`, so it has C linkage; `generic_lu.cpp`
  declares the prototype directly rather than relying on the ispc-generated
  header.
- The `assume(...)` hints in `daxpy_ispc` encode invariants that always hold at
  the call site (the trailing block is non-empty), letting ISPC drop bounds and
  remainder handling. They are only valid because `update_trailing` is called
  exclusively for `k < min(m,n) - 1`.
