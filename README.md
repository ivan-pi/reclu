# reclu

[![CI](https://github.com/ivan-pi/reclu/actions/workflows/ci.yml/badge.svg)](https://github.com/ivan-pi/reclu/actions/workflows/ci.yml)

A compact, cache-friendly **LU factorization with partial pivoting**, provided
in both C++ and Fortran. The project is a port and study of the approach used in
[RecursiveFactorization.jl](https://github.com/JuliaLinearAlgebra/RecursiveFactorization.jl),
which in turn builds on the recursive, locality-of-reference algorithm described
by Toledo (1997).

The routines mirror the LAPACK `DGETF2`/`DGETRF` reference algorithm — same
pivoting, same outputs, Fortran (1-based) `ipiv` indexing — so they can serve as
drop-in replacements while remaining easy to read and experiment with.

## Features

- **C++ library** (`reclu`) with a stable C ABI (`reclu_lu`).
- **Fortran library** (`reclu::fortran`) exposing the same algorithm, plus an
  optional drop-in `DGETRF`/`DGETF2` replacement that can be slotted ahead of
  LAPACK on the link line.
- **Experimental SIMD kernels** for the trailing-submatrix update written in
  [Intel ISPC](https://ispc.github.io/) (see [`experiments/ispc`](experiments/ispc)).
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
| `RECLU_BUILD_FORTRAN`      | `ON`    | Build the Fortran module/library (skipped if no Fortran compiler is found). |
| `RECLU_FAKE_DGETF2`        | `OFF`   | Export the Fortran drop-in under the name `dgetf2` (otherwise `my_dgetrf`). |
| `RECLU_USE_DO_CONCURRENT`  | `OFF`   | Use `do concurrent` for the trailing-submatrix update (vectorization hint). |
| `RECLU_USE_ISPC`           | `OFF`   | Replace the C++ update kernel with the experimental ISPC kernel.            |

See [`experiments/ispc/README.md`](experiments/ispc/README.md) for the ISPC
target and column-blocking knobs.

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
| `include/reclu.h`   | Public C header.                                     |
| `src/generic_lu.cpp`| C++ implementation.                                  |
| `src/reclu.F90`     | Fortran implementation.                              |
| `src/reclu_dgetrf.F90` | Optional drop-in `DGETRF`/`DGETF2` replacement.   |
| `test/`             | C++ and Fortran tests.                               |
| `experiments/`      | Experimental kernels (ISPC).                         |

## References

Background literature, related implementations, and the research notes
collected while developing this project are gathered in
[`REFERENCES.md`](REFERENCES.md).

## License

See [`LICENSE`](LICENSE).
