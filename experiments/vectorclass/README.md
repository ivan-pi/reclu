# Experiment: VCL (vector class) update kernel

This folder holds an experimental, vectorized version of the LU trailing-update
step written with [Agner Fog's Vector Class Library (VCL)][vcl] — a header-only
C++ wrapper over x86 SSE2/AVX/AVX-512 intrinsics. The upstream repository is
[`vectorclass/version2`](https://github.com/vectorclass/version2).

The single hot loop of the unblocked factorization is the rank-1 update of the
trailing submatrix:

```
A(i,j) -= A(i,k) * A(k,j)    for i = k+1..m-1, j = k+1..n-1
```

In the default build this is the scalar C++ `update_trailing` kernel in
[`src/generic_lu.cpp`](../../src/generic_lu.cpp). When the library is
configured with `RECLU_USE_VECTORCLASS`, that function instead calls `update_vc`
from [`update_vc.cpp`](update_vc.cpp), which expresses the inner row loop with
VCL vector types (`Vec4d`, four doubles per AVX register) so the compiler emits
SIMD over the rows of each trailing column. The numerical result matches the
scalar kernel up to FMA rounding; only the code generation of the update
differs.

> **x86-64 only.** VCL wraps x86 intrinsics, so this experiment does not build
> on Arm/NEON or other ISAs. The CMake option below enforces an x86-64 host.

### Column blocking (JBS)

The update is still a sequence of rank-1 (BLAS-2) updates, but rather than
sweeping one trailing column at a time, `rank1_update` processes `JBS` columns per
pass. Within the row loop it loads the pivot-column vector `xv` once and reuses
it across the `JBS` columns, issuing `JBS` independent `fnmadd` chains. That
keeps more work in flight (latency hiding) and amortizes the `xv` load and loop
overhead — the same idea as the [ISPC experiment](../ispc/README.md) and as a
hand-written AVX2 kernel that holds `x` in a register and unrolls over columns.

`JBS` defaults to 4 and is set at compile time via `-DRECLU_VCL_JBS=` (wired to
the `RECLU_VCL_JBS` CMake cache variable below).

### Remainder handling

Unlike ISPC's `foreach`, VCL does not mask ragged tails automatically, so the
kernel handles them explicitly:

- **Row remainder** (fewer than `vec_size` rows left): VCL's `load_partial` /
  `store_partial` perform masked loads and stores. A scalar fallback is
  available through the `vec_rem` template parameter (default masked).
- **Column remainder** (fewer than `JBS` columns left): a trailing single-column
  vectorized rank-1 update. The original sketch left this as a `FIXME`; it is
  completed here so the kernel is correct for any column count, not only
  multiples of `JBS`.

## Building

VCL is header-only. Enable the experiment when configuring; by default the
headers are fetched from GitHub at configure time (mirrors the Google Benchmark
recipe in the top-level `CMakeLists.txt`):

```sh
cmake -B build -DRECLU_USE_VECTORCLASS=ON
cmake --build build
ctest --test-dir build      # the same test suite, now exercising the VCL path
```

To avoid the network fetch, point CMake at a local checkout of the headers (the
directory that contains `vectorclass.h`):

```sh
cmake -B build -DRECLU_USE_VECTORCLASS=ON \
      -DRECLU_VCL_INCLUDE_DIR=/path/to/version2
```

For best performance, build with an AVX2 (or AVX-512) baseline so `Vec4d`
(`Vec8d`) maps to native registers instead of VCL's split-register emulation:

```sh
cmake -B build -DRECLU_USE_VECTORCLASS=ON -DCMAKE_CXX_FLAGS="-O3 -mavx2 -mfma"
```

The vector type and column block width can be tuned (defaults `Vec4d` and 4):

```sh
cmake -B build -DRECLU_USE_VECTORCLASS=ON \
      -DRECLU_VCL_VEC=Vec8d -DRECLU_VCL_JBS=8 \
      -DCMAKE_CXX_FLAGS="-O3 -mavx512f -mavx512dq"
```

`RECLU_USE_VECTORCLASS` and `RECLU_USE_ISPC` are mutually exclusive — both
replace the C++ `update_trailing` kernel — and CMake errors if both are set.

## Notes

- `update_vc` is declared `extern "C"`, so `generic_lu.cpp` declares the
  prototype directly rather than including `<vectorclass.h>` (which keeps VCL,
  and the C++17 requirement, confined to this translation unit).
- VCL version2 requires C++17; the CMake block raises the `reclu` target's C++
  standard accordingly when the experiment is enabled.
- The kernel computes `A := alpha*x*y**T + A` with `alpha = -1` over the
  trailing block — a rank-1 update (outer product) — and its variables follow
  that BLAS DGER naming: `x` is the pivot column, `y` the pivot row, `A` the
  trailing matrix. It is deliberately *not* named after a BLAS routine though:
  it is not a strict DGER (the scalar is hard-wired to -1 and the signature is
  column-range based rather than the BLAS form). The per-column step is a fused
  multiply-subtract (`A -= x * y`), not a Level-1 DAXPY.
- VCL emits fused multiply-add for the update, so results can differ from the
  non-FMA scalar C++ path by a rounding ulp — the same caveat as the ISPC
  experiment. The factorization stays correct (reconstruction error at the
  roundoff level).

[vcl]: https://agner.org/optimize/#vectorclass
