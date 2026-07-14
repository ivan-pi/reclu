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

The project builds a single library target, `reclu` (alias `reclu::reclu`),
that combines the C++ kernels and both Fortran layers:

- **Fortran modules** — the unblocked panel kernel (module `reclu`,
  `reclu_dgetf2` drop-in) and the recursively blocked LU (module
  `reclu_recursive`, `reclu_dgetrf` drop-in), a quasi LAPACK-compatible pair.
- **C++ kernels** with a stable C ABI (`reclu_lu`) and AVX2/NEON/scalar SIMD paths.
- A small test suite run on Linux and macOS via CTest.

## Building

The project uses CMake (>= 3.15):

```sh
cmake -B build
cmake --build build
ctest --test-dir build
```

A Fortran compiler, a C++ compiler, and a BLAS implementation are all required
(the project enables both languages and uses `find_package(BLAS REQUIRED)`). Set
the standard CMake `BLA_VENDOR` variable to
select the BLAS/LAPACK backend (e.g. `-DBLA_VENDOR=OpenBLAS`). LAPACK is
optional; when found it enables the additional comparison/drop-in tests.

### Installing

The project provides install rules and a CMake package config:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/your/prefix
cmake --build build
cmake --install build
```

This installs the library, the public header `reclu.h`, the Fortran `.mod`
files, and a package config. Downstream CMake projects can then consume it with:

```cmake
find_package(reclu REQUIRED)
target_link_libraries(your_target PRIVATE reclu::reclu)
```

The imported target re-resolves its BLAS dependency, so no extra wiring is
needed (pass `-DBLA_VENDOR=...` to the consumer if you need a specific backend).

### Fortran Package Manager (fpm)

The library also ships an [`fpm`](https://fpm.fortran-lang.org/) manifest, so it
can be built and consumed as an fpm package:

```sh
fpm build
fpm install --prefix /your/prefix
```

BLAS is linked via the generic `-lblas`; if your BLAS is published under a
different name, override the link flag, e.g.
`fpm build --link-flag -lopenblas`. To depend on reclu from another fpm
project, add it to that project's `fpm.toml`:

```toml
[dependencies]
reclu = { git = "https://github.com/ivan-pi/reclu.git" }
```

### Build options

| Option                        | Default | Description                                                                                  |
| ----------------------------- | :-----: | -------------------------------------------------------------------------------------------- |
| `RECLU_BUILD_TESTS`           | `ON`    | Build the test suite.                                                                        |
| `RECLU_BUILD_BENCHMARKS`      | `OFF`   | Build the standalone Fortran micro-benchmarks.                                               |
| `RECLU_BUILD_CXX_BENCH`       | `OFF`   | Build the C++ kernel micro-benchmarks (fetches Google Benchmark from the internet).          |
| `RECLU_EXPORT_LAPACK_SYMBOLS` | `OFF`   | Export both drop-ins under the bare LAPACK names `dgetf2`/`dgetrf` (otherwise the `reclu_` prefixed names). |
| `RECLU_RANK1_KERNEL`          | `dger_c`| Rank-1 trailing-update kernel compiled into the **Fortran** unblocked LU (`reclu_lu`): one of `dger_c`, `dger_blas` (reference BLAS DGER), `dger_dc`, `dger_nested`, `dger_col`, `dger_forall`. The named procedure (from `src/rank1_update_kernels.inc`) is inlined, so swapping it has no dispatch overhead. |
| `RECLU_USE_DGER_C`            | `ON`    | Use the C `dger_c` kernel (AVX2/NEON/scalar) in the **C++** LU trailing update (otherwise the scalar baseline; turn off with the ISPC/VCL options too for no SIMD-intrinsic path). The Fortran kernel is chosen with `RECLU_RANK1_KERNEL`. |
| `RECLU_USE_ISPC`              | `OFF`   | Replace the C++ update kernel with the experimental ISPC kernel.                             |
| `RECLU_USE_VECTORCLASS`       | `OFF`   | Replace the C++ update kernel with the experimental VCL (vector class) kernel (x86-64 only). |

Architecture-specific SIMD paths (AVX2, NEON) activate from the compiler's own
predefined macros (`__AVX2__`/`__FMA__`, `__ARM_NEON`), falling back to a
portable scalar path otherwise; pass architecture flags through
`CMAKE_CXX_FLAGS` / `CMAKE_Fortran_FLAGS` (e.g. `-march=native`) rather than
relying on CMake feature detection.

See [`experiments/ispc/README.md`](experiments/ispc/README.md) for the ISPC
target and column-blocking knobs, and
[`experiments/vectorclass/README.md`](experiments/vectorclass/README.md) for the
x86-64 [vector class library](https://agner.org/optimize/#vectorclass) variant.
For the register-pressure and performance sweep of the NEON DGER/IDAMAX kernels
(reproducible heat-maps of live registers, spills, and throughput across tile
sizes and unroll widths), see
[`experiments/tile_sweep/README.md`](experiments/tile_sweep/README.md).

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
level-3 routines `DTRSM`/`DGEMM`; since BLAS is a mandatory dependency of the
`reclu` target, this kernel is always built. Optional trailing arguments
`blocksize` and `threshold` tune the recursion.
Currently double precision and single-threaded.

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

| Path                                | Contents                                          |
| ----------------------------------- | ------------------------------------------------- |
| `src/reclu.F90`                     | Unblocked panel kernel (`reclu_lu`).              |
| `src/reclu_recursive.F90`           | Recursively blocked kernel (`reclu_rlu`).         |
| `src/reclu_dgetf2.F90`              | Unblocked `DGETF2` drop-in (`reclu_dgetf2`).      |
| `src/reclu_dgetrf.F90`              | Blocked `DGETRF` drop-in (`reclu_dgetrf`).        |
| `src/reclu_pivot_kernels.F90`       | Pivot-search kernels for the Fortran LU.          |
| `src/reclu_rank1_update_kernels.F90`| Rank-1 trailing-update kernel menu (`dger_c`, `dger_blas`, `dger_dc`, ...) for the Fortran LU; bodies in `rank1_update_kernels.inc`. |
| `src/rank1_update_kernels.inc`      | Shared rank-1 update kernel bodies, included into both the menu module and `reclu_lu` (so the selected kernel inlines). |
| `src/generic_lu.cpp`                | C++ implementation.                               |
| `src/dger.cpp`                      | Rank-1 update (`dger_c`) kernel: exports the C ABI symbol, dispatches via `dger.hpp`. |
| `src/dger.hpp`                      | Architecture-opaque dispatch for the rank-1 update kernel (AVX2/NEON/scalar). |
| `src/dger_avx2.hpp`                 | AVX2/FMA (and scalar fallback) rank-1 update micro-kernel. |
| `src/dger_neon.hpp`                 | NEON rank-1 update micro-kernel.                  |
| `src/find_pivot.cpp`                | Pivot-search kernel (`find_pivot_c`): AVX2/NEON/scalar. |
| `include/reclu.h`                   | Public C header.                                  |
| `test/`                             | Fortran and C++ tests.                            |
| `benchmarks/`                       | Fortran and C++ micro-benchmarks.                 |
| `experiments/`                      | Experimental kernels (ISPC, vector class) and the tile/unroll register-pressure sweep. |

## References

Background literature, related implementations, and the research notes
collected while developing this project are gathered in
[`REFERENCES.md`](REFERENCES.md).

## License

See [`LICENSE`](LICENSE).
