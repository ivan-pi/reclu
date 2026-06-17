# Experiment: AVX2 update kernels

This folder holds an experimental, vectorized version of the LU trailing-update
step written with AVX2 intrinsics.

The hot loop is the same trailing rank-1 update used by the default scalar C++
path in [`/home/runner/work/reclu/reclu/src/generic_lu.cpp`](../../src/generic_lu.cpp):

```
A(i,j) -= A(i,k) * A(k,j)    for i = k+1..m-1, j = k+1..n-1
```

When the library is configured with `RECLU_USE_AVX`, `update_trailing` calls
`update_avx` from [`update_kernels.cpp`](update_kernels.cpp) instead of the
scalar kernel.

### Column blocking (JBS)

Like the ISPC experiment, the AVX2 kernel updates `JBS` columns per pass. It
loads a 4-lane vector from the pivot column, reuses it across `JBS` broadcast
pivot-row scalars, and issues `JBS` independent fused negative multiply-add
chains. The column block width defaults to 4 and can be changed at configure
time with `-DRECLU_AVX_JBS=`.

## Building

Enable the experiment when configuring:

```sh
cmake -B build -DRECLU_USE_AVX=ON
cmake --build build
ctest --test-dir build
```

Tune the column block width if desired:

```sh
cmake -B build -DRECLU_USE_AVX=ON -DRECLU_AVX_JBS=8
```

## Notes

- The AVX2 source is compiled with AVX2/FMA enabled only for
  `update_kernels.cpp`; the rest of the library keeps the baseline compiler
  flags.
- `RECLU_USE_AVX` currently requires an x86-family target and a compiler that
  accepts AVX2/FMA code-generation flags.
- The kernel uses fused negative multiply-add (`fnmadd`), so results can differ
  from the non-FMA scalar path by a rounding ulp while remaining numerically
  correct.
