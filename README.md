# reclu — recursive LU factorization

[![CI](https://github.com/ivan-pi/reclu/actions/workflows/ci.yml/badge.svg)](https://github.com/ivan-pi/reclu/actions/workflows/ci.yml)

A compact **LU factorization with partial pivoting**, provided as a Fortran
library with a matching C/C++ implementation. The project is a port and study
of the approach used in
[RecursiveFactorization.jl](https://github.com/JuliaLinearAlgebra/RecursiveFactorization.jl),
which in turn builds on the recursive algorithm described by
[Toledo (1997)](https://doi.org/10.1137/S0895479896297744).

The public interface follows LAPACK's `DGETF2`/`DGETRF` — same arguments,
pivoting, and outputs, with Fortran (1-based) `ipiv` indexing — so the routines
can serve as drop-in replacements. The two LU kernels mirror that pair: the
unblocked panel kernel (`reclu_dgetf2`) plays the role of `DGETF2`, and the
recursively blocked driver (`reclu_dgetrf`) plays the role of `DGETRF`, built on
top of the panel kernel and the BLAS level-3 routines.

## Features

- **Fortran library** (`reclu::fortran`) — the primary interface — exporting the
  unblocked panel kernel as the `reclu_dgetf2` drop-in. Optionally export it
  under the bare LAPACK name `dgetf2`: place reclu *before* LAPACK on the link
  line and the linker keeps reclu's symbol (first definition wins).
- **Recursively blocked LU** (`reclu::recursive`, `reclu_rlu`) layered on the
  unblocked kernel and the BLAS level-3 routines, built when a BLAS is found.
  It is exported as the `reclu_dgetrf` drop-in (optionally the bare `dgetrf`),
  so together with `reclu_dgetf2` it forms a quasi LAPACK-compatible pair.
- **C++ library** (`reclu`) with a stable C ABI (`reclu_lu`).
- Vectorization-friendly kernels (`#pragma omp simd`, `do concurrent`) with no
  required external dependencies.
- A small test suite run on Linux and macOS via CTest.

## Building

The project uses CMake (>= 3.15):

```sh
cmake -B build
cmake --build build
ctest --test-dir build
```

A C++ compiler is required; the Fortran library is built automatically when a
Fortran compiler is found.

### Build options

| Option                     | Default | Description                                                                 |
| -------------------------- | :-----: | --------------------------------------------------------------------------- |
| `RECLU_BUILD_TESTS`        | `ON`    | Build the test suite.                                                       |
| `RECLU_BUILD_CXX_BENCH`    | `OFF`   | Build the C++ kernel micro-benchmarks (fetches Google Benchmark).           |
| `RECLU_BUILD_FORTRAN`      | `ON`    | Build the Fortran module/library (skipped if no Fortran compiler is found). |
| `RECLU_EXPORT_DGETF2`      | `OFF`   | Export the unblocked drop-in under the bare LAPACK name `dgetf2` (otherwise `reclu_dgetf2`). |
| `RECLU_EXPORT_DGETRF`      | `OFF`   | Export the blocked drop-in under the bare LAPACK name `dgetrf` (otherwise `reclu_dgetrf`). |
| `RECLU_USE_DO_CONCURRENT`  | `OFF`   | Use `do concurrent` for the trailing-submatrix update (vectorization hint). |
| `RECLU_USE_ISPC`           | `OFF`   | Replace the C++ update kernel with the experimental ISPC kernel.            |

See [`experiments/ispc/README.md`](experiments/ispc/README.md) for the ISPC
target and column-blocking knobs.

## Usage (Fortran)

```fortran
use reclu, only: reclu_lu, reclu_lu_flops

integer :: m = 4, n = 4, lda = 4, info
integer :: ipiv(4)
real(real64) :: A(4,4)   ! column-major, dimension (lda, n)

! ... fill A ...

call reclu_lu(m, n, A, lda, ipiv, info)
! A now holds L (below the diagonal) and U; ipiv holds the row swaps.

print *, reclu_lu_flops(m, n)
! Estimated flop count for this unblocked LU factorization.
```

### Recursively blocked variant

`reclu_rlu` (module `reclu_recursive`) is a recursively blocked LU built on top
of the unblocked `reclu_lu` panel kernel, in the style of Julia's
[RecursiveFactorization.jl](https://github.com/JuliaLinearAlgebra/RecursiveFactorization.jl).
It shares the `DGETRF` calling convention exactly, so it is a drop-in
replacement — only the import changes:

```fortran
use reclu_recursive, only: reclu_lu => reclu_rlu

call reclu_lu(m, n, A, lda, ipiv, info)   ! identical call site
```

The triangular solve and Schur-complement update are delegated to the BLAS
level-3 routines `DTRSM`/`DGEMM`, so `reclu_recursive` links a BLAS and is built
only when one is available. Optional trailing arguments `blocksize` and
`threshold` tune the recursion; the defaults are sensible. Currently double
precision and single-threaded.

## Usage (C / C++)

```c
#include "reclu.h"

int m = 4, n = 4, lda = 4, info;
int ipiv[4];
double A[16]; /* column-major, dimension lda*n */

/* ... fill A ... */

reclu_lu(m, n, A, lda, ipiv, &info);
/* A now holds L (below the diagonal) and U; ipiv holds the row swaps. */
```

On return, `info == 0` indicates success, `info < 0` flags an illegal argument,
and `info > 0` reports that `U(info,info)` is exactly zero (the factorization
completed but `U` is singular). See [`include/reclu.h`](include/reclu.h) for the
full contract.

## Project layout

| Path                | Contents                                             |
| ------------------- | ---------------------------------------------------- |
| `src/reclu.F90`     | Unblocked panel kernel (`reclu_lu`).                 |
| `src/reclu_recursive.F90` | Recursively blocked kernel (`reclu_rlu`).      |
| `src/reclu_dgetf2.F90` | Unblocked `DGETF2` drop-in (`reclu_dgetf2`).      |
| `src/reclu_dgetrf.F90` | Blocked `DGETRF` drop-in (`reclu_dgetrf`).        |
| `src/generic_lu.cpp`| C++ implementation.                                  |
| `include/reclu.h`   | Public C header.                                     |
| `test/`             | Fortran and C++ tests.                               |
| `experiments/`      | Experimental kernels (ISPC).                         |

## References

Background literature, related implementations, and the research notes
collected while developing this project are gathered in
[`REFERENCES.md`](REFERENCES.md).

## License

See [`LICENSE`](LICENSE).
