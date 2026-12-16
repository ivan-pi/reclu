# reclu — High-Performance Recursive LU Factorization & Solve

[![CI](https://github.com/ivan-pi/reclu/actions/workflows/ci.yml/badge.svg)](https://github.com/ivan-pi/reclu/actions/workflows/ci.yml)

A compact, high-performance **LU factorization with partial pivoting and triangular solve** (`A = P * L * U`, `A * X = B`, `A^T * X = B`), providing both a Fortran API and a C/C++ API backed by a unified C++ SIMD compute engine (AArch64 NEON, x86-64 AVX2/FMA, and portable scalar) plus an always-compiled pure-Fortran comparison suite.

Inspired by [RecursiveFactorization.jl](https://github.com/JuliaLinearAlgebra/RecursiveFactorization.jl) and [Toledo (1997)](https://doi.org/10.1137/S0895479896297744), the public interface matches LAPACK's `DGETF2`, `DGETRF`, and `DGETRS` calling conventions (column-major, 1-based `ipiv`), allowing drop-in replacement.

## Highlights

- **Unified C++ SIMD compute engine** (`src/kernels/`):
  - 4-column register-blocked micro-panel LU (`panel_lu.cpp`) with fused column-update + SIMD pivot search, early next-panel reciprocal divide, in-register 4×`nr` unit-lower TRSM, and register-tiled rank-4 trailing update (`4×4` NEON / `8×4` AVX2).
  - Recursive Toledo LU (`rlu.cpp`) combining the SIMD panel kernel, write-once SIMD unit-lower triangular solve (`ltri.cpp`), 32-column cache-blocked row swaps, vendor BLAS `DGEMM`, and an optional OpenMP 5.1 barrier-free lookahead task-DAG (`-DRECLU_ENABLE_OPENMP=ON`).
  - Vectorized LU solve (`dgetrs.cpp`): parallel reciprocal diagonal with `sfmin` IEEE fallback, 4-pivot blocked `nrhs = 1` and RHS-in-SIMD-lanes (`W = 8, 4, 2`) multi-RHS kernels for both `'N'` and `'T'/'C'`, with automatic BLAS `DTRSM` dispatch for large `(n, nrhs)`.
- **Pure-Fortran comparison suite** (`src/fortran/reclu_fortran.F90`, `reclu_pivot_kernels.F90`, `reclu_rank1_update_kernels.F90`): always built alongside the C++ engine (`reclu_lu_f`, `reclu_lu_f4`, `reclu_rlu_f`, `reclu_ltri_solve_f`, `reclu_dgetrs_f`) to measure what Fortran compilers (`flang`, `gfortran`, `ifx`) achieve directly.
- **LAPACK drop-in wrappers**: `reclu_dgetf2`, `reclu_dgetrf`, `reclu_dgetrs` (or bare `dgetf2`, `dgetrf`, `dgetrs` with `-DRECLU_EXPORT_LAPACK_SYMBOLS=ON`, including `XERBLA` error exits), verified against the upstream Reference-LAPACK `xlintstd` linear-equation test drivers (`DCHKGE`, `DDRVGE`, `DERRGE`, and Reference-`DGETRF` + `reclu`-`DGETRS` interoperability).
- **Dual build system**: modular CMake (`CMakePresets.json`, installable `reclu::reclu` package) and [`fpm`](https://fpm.fortran-lang.org/).

## Building

### CMake (recommended)

Requires CMake >= 3.15 (presets require >= 3.21), a Fortran compiler, a C++17 compiler, and BLAS (`find_package(BLAS REQUIRED)`). LAPACK is optional and enables reference comparison tests and benchmarks.

```sh
# Release + native SIMD + tests & examples
cmake --preset release-native
cmake --build --preset release-native
ctest --preset release-native --output-on-failure

# Build standalone Fortran + C++ benchmarks (or `bench-omp` with OpenMP task-DAG)
cmake --preset bench
cmake --build --preset bench

# Debug + AddressSanitizer / UndefinedBehaviorSanitizer (C++ kernels)
cmake --preset asan
cmake --build --preset asan
ctest --preset asan --output-on-failure
```

Manual configure/install (e.g. pinning a specific BLAS vendor):

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DRECLU_ARCH=native -DBLA_VENDOR=OpenBLAS
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix /your/prefix
```

Downstream CMake projects consume the installed package with:

```cmake
find_package(reclu REQUIRED)
target_link_libraries(your_target PRIVATE reclu::reclu)
```

### Fortran Package Manager (fpm)

```sh
fpm test --profile release
fpm install --prefix /your/prefix
```

Override the BLAS library with e.g. `fpm build --profile release --link-flag -lopenblas`.

### Upstream LAPACK test suite (`xlintstd`)

To verify `reclu`'s `dgetf2`, `dgetrf`, and `dgetrs` drop-ins directly against the upstream Reference-LAPACK double-precision linear-equation test drivers (including `DGESV`/`DGESVX`/`DGERFS`, `DERRGE` error exits, extended `M, N <= 132` / `NRHS <= 16` sweeps, and Reference-`DGETRF` + `reclu`-`DGETRS` interoperability):

```sh
./test/run_lapack_xlintstd.sh
# Or with OpenMP task parallelism enabled:
RECLU_ENABLE_OPENMP=ON OMP_NUM_THREADS=4 ./test/run_lapack_xlintstd.sh
```

### CMake options

| Option | Default | Description |
|---|:-:|---|
| `RECLU_ARCH` | `portable` | Target ISA flags: `portable`, `native`, `neon`, `avx2`. |
| `RECLU_BUILD_TESTS` | `ON` | Build the unit and LU invariant test suites. |
| `RECLU_BUILD_EXAMPLES` | `ON` | Build crossover example drivers (`crossover_demo`, `crossover_demo_fortran`). |
| `RECLU_BUILD_BENCHMARKS` | `OFF` | Build standalone Fortran & C++ benchmarks (no external deps). |
| `RECLU_EXPORT_LAPACK_SYMBOLS` | `OFF` | Export drop-ins as bare `dgetf2`/`dgetrf`/`dgetrs` (also routes invalid args through `XERBLA`). |
| `RECLU_CALL_XERBLA` | `OFF` | Call LAPACK `XERBLA` on invalid arguments in `reclu_dgetf2`/`reclu_dgetrf`/`reclu_dgetrs`. |
| `RECLU_ENABLE_OPENMP` | `OFF` | Enable OpenMP 5.1 task-DAG parallelization in `reclu_rlu`. |
| `RECLU_ENABLE_LTO` | `OFF` | Enable interprocedural / link-time optimization if supported. |
| `RECLU_ENABLE_ASAN` | `OFF` | Enable ASan + UBSan on C++ kernels (GCC/Clang). |
| `RECLU_PANEL_BACKEND` | `cpp` | Panel backend for `reclu_lu`: `cpp` (default) or `fortran` (study path). |
| `RECLU_RANK1_KERNEL` | `dger_c` | Rank-1 kernel for `RECLU_PANEL_BACKEND=fortran` (`dger_c`, `dger_blas`, `dger_dc`, `dger_nested`, `dger_col`, `dger_forall`). |
| `RECLU_USE_DGER_C` | `ON` | Use SIMD `dger4`/`dger` kernels inside C++ `panel_lu`. |
| `RECLU_USE_ISPC` / `RECLU_USE_VECTORCLASS` | `OFF` | Enable experimental ISPC / VCL update kernels under `experiments/`. |

See [cmake/RecluOptions.cmake](cmake/RecluOptions.cmake) for all tuning knobs.

## Usage

### Fortran

```fortran
use, intrinsic :: iso_fortran_env, only: dp => real64
use reclu,           only: reclu_lu, reclu_solve, reclu_lu_flops
use reclu_recursive, only: reclu_rlu
! Pure-Fortran equivalents for compiler studies:
use reclu_fortran,   only: reclu_lu_f, reclu_lu_f4, reclu_rlu_f, reclu_dgetrs_f

integer  :: n = 128, lda = 128, nrhs = 4, info
integer  :: ipiv(128)
real(dp) :: A(128, 128), B(128, 4)

! Factor A = P * L * U (recursive BLAS-3 LU, drop-in for DGETRF)
call reclu_rlu(n, n, A, lda, ipiv, info)

! Solve A * X = B in place (drop-in for DGETRS; supports 'N', 'T', 'C')
call reclu_solve('N', n, nrhs, A, lda, ipiv, B, n, info)
```

### C / C++

```c
#include "reclu.h"

int n = 128, lda = 128, nrhs = 4, info = 0;
int ipiv[128];
double A[128 * 128], B[128 * 4]; /* column-major */

reclu_rlu(n, n, A, lda, ipiv, &info);
reclu_dgetrs('N', n, nrhs, A, lda, ipiv, B, n, &info);
```

On return, `info == 0` indicates success, `info < 0` flags an illegal argument (LAPACK convention), and `info > 0` reports the first exact zero pivot `U(info, info) == 0`. See [include/reclu.h](include/reclu.h) for the full C ABI.

## Project layout

| Path | Contents |
|---|---|
| `include/reclu.h` | Public C ABI (`reclu_lu`, `reclu_rlu`, `reclu_rlu_tuned`, `reclu_ltri_solve`, `reclu_laswp`, `reclu_dgetrs`). |
| `src/kernels/` | Unified C++ SIMD compute engine (`panel_lu.cpp`, `ltri.cpp`, `rlu.cpp`, `dgetrs.cpp`, with ISA-separated `lu_{neon,avx2}.hpp`, `dgetrs_{neon,avx2}.hpp`, and `kernels_scalar.hpp`). |
| `src/fortran/` | Fortran API (`reclu.F90`, `reclu_recursive.F90`, `reclu_dgetf2/rf/rs.F90`), portable BLAS bridge (`reclu_blas_bridge.F90`), and pure-Fortran comparison suite (`reclu_fortran.F90`, `reclu_pivot_kernels.F90`, `reclu_rank1_update_kernels.F90`, `reclu_blas.F90`). |
| `test/` | Unit tests (`test_pivot`, `test_dger`, `test_ltri`, `test_laswp`), exhaustive LU + solve invariant suites (`test_lu_invariants.F90`, `test/cxx/test_reclu_lu.cpp`), and upstream LAPACK `xlintstd` runner (`run_lapack_xlintstd.sh`). |
| `examples/` | Unblocked-vs-recursive crossover drivers (`crossover_demo.cpp`, `crossover_demo.F90`). |
| `benchmarks/` | Fortran, C++, and Julia benchmarks + gnuplot scripts (see [benchmarks/README.md](benchmarks/README.md)). |
| `cmake/` | Build options, compiler/ISA flags, and package config template. |
| `experiments/` | Optional experimental kernels and codegen studies (ISPC, VectorClass, Julia assembly inspection). |

## References & Roadmap

- Literature, related implementations, and vectorization references: [REFERENCES.md](REFERENCES.md)
- Open design questions and future work: [PLANS.md](PLANS.md)

## Acknowledgements

Thanks to [@jalvesz](https://github.com/jalvesz) for testing and friendly discussions.

## License

See [LICENSE](LICENSE).
