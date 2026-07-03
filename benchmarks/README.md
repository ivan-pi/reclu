# Benchmarks

## Collecting results across machines

`collect.sh` is a one-shot data-collection harness meant to be handed to anyone
willing to test the library: it builds reclu, runs the `bench_lu`, `bench_dger`,
and `bench_idamax`/`bench_idamax_tri` benchmarks, records machine and toolchain
metadata, and bundles the numeric tables into a single `tar.gz` to send back.
It needs only the build prerequisites (a Fortran compiler, a C++ compiler,
CMake, and BLAS) — **gnuplot is not required**, since the plots are produced
later from the collected `.dat` tables.

```sh
# full sweep (a few minutes)
./benchmarks/collect.sh

# quick smoke test first
./benchmarks/collect.sh --quick
```

`collect.py` is an equivalent harness that also runs on Windows (the shell
script is POSIX-only). It takes the same options — run
`python3 benchmarks/collect.py --help` — and additionally supports
`--run-tests` (build with tests and run ctest) and `--generator` (e.g.
`--generator Ninja`, the default on Windows):

```sh
python3 benchmarks/collect.py --quick
```

It prints the path of an archive named after the architecture and date, e.g.
`reclu-results-x86_64-linux-20260619.tar.gz`. Inside:

| Entry                  | Contents                                             |
| ---------------------- | ---------------------------------------------------- |
| `metadata.txt`         | CPU, OS, compiler/BLAS versions, compiler flags, git commit |
| `data/bench_*.dat`     | The gnuplot-friendly tables from each benchmark      |
| `cmake-configure.log`  | Configure log (records which BLAS/LAPACK was found)  |

The metadata is deliberately minimal — OS family, CPU, toolchain, and BLAS
info only. It records no hostname, user name, exact OS build, or other
identifying details.

The script auto-detects the compilers (override with `FC`/`CXX`). Some useful
flags:

- `--fflags FLAGS` / `--cxxflags FLAGS` — Fortran/C++ compiler flags. With
  neither given, the build just uses `CMAKE_BUILD_TYPE=Release` (CMake's `-O3
  -DNDEBUG` defaults). Supplying either makes the given flags the single source
  of truth (no build type, so nothing overrides them); pass e.g.
  `--fflags "-O3 -march=native"` (or `-mcpu=native` on arm64) to light up the
  architecture-specific SIMD paths.
- `--bla-vendor OpenBLAS` — pin a BLAS backend, or `--blas-libraries
  /path/to/libblas.so` to point CMake straight at a specific library.
- `--min-time SEC` — per-point timing budget; `--quick` for a fast smoke test.
- `--rank1-kernel KERNEL` — Fortran rank-1 update kernel used by the unblocked
  `reclu_lu` (the `reclu` line in `bench_lu`): one of `dger_c` (default),
  `dger_blas`, `dger_dc`, `dger_nested`, `dger_col`, `dger_forall`, or
  `dger_ispc` (the experimental ISPC kernel, which additionally needs
  `--use-ispc`). Passed through as `-DRECLU_RANK1_KERNEL=...`.
- `--use-ispc` — build the experimental ISPC update kernels
  (`-DRECLU_USE_ISPC=ON`; needs `ispc` on `PATH`). The target ISA is left to
  ispc's autodetection — the most capable one for the host. Add
  `--ispc-jbs N` to set the blocked kernel's column block width (JBS).

**Run `./benchmarks/collect.sh --help` to see all available options.**

Once results come back, the collected `.dat` files feed straight into the
gnuplot scripts described below.

The Fortran/C++ benchmarks (`bench_*`) are built by CMake along with the rest
of the project. The Julia scripts (`perf_*.jl`) are standalone and drive
reclu's compiled kernels through `ccall`, so they need reclu built as a
**shared** library:

```sh
cmake -B build -DBUILD_SHARED_LIBS=ON
cmake --build build --config Release
```

The scripts find the library automatically under `../build` (override with the
`RECLU_LIB` environment variable).

## Crossover / blocksize sweep

`bench_crossover` sweeps the recursive base-case width — `blocksize` for
`reclu_rlu` and `crossover` for `reclu_relapack_dgetrf` — across a square-size
range and reports GFLOP/s per point, so the knee can be located on the target
machine. The optimum is not a hardware constant: faster level-3 BLAS
(DGEMM/DTRSM) pushes it down (splitting pays off sooner), while a faster
level-2 panel kernel pushes it up. Re-run after changing the BLAS backend or
the panel kernel.

It is built with the other Fortran benchmarks when `RECLU_BUILD_BENCHMARKS=ON`:

```sh
cmake -B build -DRECLU_BUILD_BENCHMARKS=ON
cmake --build build

# default sweep: crossovers 8,12,16,20,24,32,48 over n = 64,128,...,1024
./build/benchmarks/bench_crossover > cross.dat

# custom: only reclu_rlu, a focused crossover list and size range
./build/benchmarks/bench_crossover --kernel rlu --crossover 12,16,20,24 \
    256 1537 256 > cross.dat
```

When CMake finds LAPACK, a `dgetrf (reference)` block is appended so the tuned
crossover can be compared against vendor BLAS on the same plot.

Options: `--crossover LIST`, `--kernel rlu|relapack|dgetrf|both|all`,
`--min-time SECONDS`, and a positional `START STOP STEP` size range with
standard Fortran do-loop semantics (inclusive of STOP). See
`bench_crossover --help`.

The output is gnuplot-friendly — one `index` block per kernel, a wide table of
GFLOP/s with one column per crossover value (the reference block has a single
column). Plot one kernel's curves, optionally overlaying the reference:

```sh
# kindex 0 = reclu_rlu, 1 = reclu_relapack_dgetrf (when both are run);
# refindex points at the dgetrf block (2 with all three blocks present; omit
# for no baseline). cvals must match the --crossover list used.
gnuplot -e "cvals='8 12 16 20 24 32 48'; kindex=0; refindex=2" \
        -c benchmarks/plot_bench_crossover.gp cross.dat
```

## Benchmark size ranges

All the standalone benchmarks (`bench_lu`, `bench_crossover`, `bench_dger`,
`bench_idamax`, `bench_idamax_tri`) take an optional `--min-time SECONDS` flag
and a positional `START STOP STRIDE` size range. The range follows standard
Fortran do-loop semantics (`do n = START, STOP, STRIDE`) — it is **inclusive**,
visiting STOP when the stride lands on it exactly. With no range given, each
falls back to its built-in default size list.

```sh
# sizes 64, 128, 192, ..., 1024 (1024 included), 0.2 s per point
./build/benchmarks/bench_dger --min-time 0.2 64 1024 64 > dger.dat
```

See each program's `--help` for its usage summary (`bench_crossover` also takes
`--crossover` and `--kernel`).

## Level-3 BLAS upper bounds (`bench_lu`)

`bench_lu` also times square `dgemm` (`C := C - A*B`, `2n³` flop), the in-repo
`ltri_solve` kernel, and BLAS `dtrsm` for the exact same solve
(`L*X = B` in place with unit-lower `L`, `n³` flop). The `ltri_solve` and
`dtrsm` rows therefore time the precise triangular-solve operation the recursive
LU drivers issue, while `dgemm` and `dtrsm` remain the level-3 BLAS building
blocks / upper bounds for a blocked LU on the linked BLAS backend. Swapping the
BLAS backend (`--bla-vendor`, `--blas-libraries`) shifts that ceiling visibly on
the same plot. `plot_bench_lu.gp` plots them alongside the LU curves by default.

## Leading-dimension alignment (`BENCH_LU_PAD`)

Column alignment is a known source of measurement bias for the SIMD kernels, so
`bench_lu` can align the leading dimension. Set the `BENCH_LU_PAD` environment
variable to a positive integer `p` to round `lda` **up to the next multiple of
`p`** (so `mod(lda, p) == 0`) for every size; leaving it unset (or empty) keeps
`lda = n`. The chosen alignment is echoed as a `#` comment line at the top of
the table, and the `lda` column always records the value actually used.

```sh
# align the leading dimension to a multiple of 8 elements (64-byte rows)
BENCH_LU_PAD=8 ./build/benchmarks/bench_lu --min-time 0.2 128 1024 128 > lu.dat
```

## Apple Accelerate threading (`BENCH_LU_ACCELERATE_THREADING`)

When CMake finds **Apple Accelerate** as the BLAS backend, `bench_lu` is built
with its threading-control API (`BLASSetThreading`, from Accelerate's
`thread_api.h`) and pins the threading mode at startup so the `dgemm`/`dtrsm`
ceilings and `dgetrf` row are timed reproducibly rather than at the mercy of
Accelerate's runtime default. Accelerate exposes only a binary choice — it does
**not** let you set an explicit thread count — so this fixes *whether* it
threads, not how many threads multi-threaded mode uses.

The default is single-threaded. Override with the
`BENCH_LU_ACCELERATE_THREADING` environment variable (`single` or `multi`); the
mode actually set is echoed as a `#` comment line at the top of the table.

```sh
# multi-threaded Accelerate (macOS, Accelerate-linked build)
BENCH_LU_ACCELERATE_THREADING=multi ./build/benchmarks/bench_lu > lu.dat
```

On any non-Accelerate backend the API does not exist, so this support is
compiled out entirely and the variable is ignored.

## C++ kernel micro-benchmarks (Google Benchmark)

Two C++ drivers use [Google Benchmark](https://github.com/google/benchmark) for
finer-grained kernel tuning than the Fortran sweeps. They are off by default and
gated behind `RECLU_BUILD_CXX_BENCH=ON`, which fetches Google Benchmark via
CMake `FetchContent` (needs internet at configure time):

```sh
cmake -B build -DRECLU_BUILD_CXX_BENCH=ON -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS="-O3 -march=native"   # -mcpu=native on arm64
cmake --build build --target bench_kernels bench_pivot
./build/benchmarks/bench_kernels
./build/benchmarks/bench_pivot
```

- `bench_kernels` — the rank-1 update (DGER) register tile, replayed over the LU
  trailing-update walk; sweeps `(MR, JBS)` tiles against a naive loop and
  reference BLAS DGER.
- `bench_pivot` — the partial-pivot search (IDAMAX). Two workloads per kernel: a
  small-weighted fixed-length **scan** (n = 10…200, the regime the LU recursion
  actually hits) and an **LU pivot walk** that sums the search over columns of
  length N…1. Columns compared: the shipped `find_pivot_c`, reference BLAS
  `idamax`, a scalar reference, and — **only on AArch64** — the NEON `algo_a` /
  `algo_b` variants at unroll 1…5 (compiled out elsewhere, so on x86 only the
  scalar / AVX2 / BLAS columns appear). Both report `Gelem/s`.

Standard Google Benchmark flags apply, e.g. `--benchmark_min_time=0.2s`,
`--benchmark_filter=AlgoA`, or `--benchmark_format=csv` to capture a table.

## Julia packages

Beyond the standard library (`LinearAlgebra`, `Libdl`, `Printf`, `Random`),
each script needs:

| Script            | Packages                                  |
| ----------------- | ----------------------------------------- |
| `perf_lu.jl`      | `BenchmarkTools`, `RecursiveFactorization` |
| `perf_idamax.jl`  | `BenchmarkTools`, `LoopVectorization`      |

Install them with:

```sh
julia -e 'import Pkg; Pkg.add(["BenchmarkTools", "RecursiveFactorization", "LoopVectorization"])'
```

## Running

Each script writes a whitespace-separated table to stdout that the matching
gnuplot script turns into a PNG:

```sh
export GNUPLOT_LIB=benchmarks   # so the plot scripts find palette.gp (see below)

julia benchmarks/perf_lu.jl > lu.dat
gnuplot -c benchmarks/plot_bench_lu.gp lu.dat

julia benchmarks/perf_idamax.jl > idamax.dat
gnuplot -c benchmarks/plot_bench_idamax.gp idamax.dat
```

The `plot_bench_*.gp` scripts share their line colors through `palette.gp`,
loaded by bare filename — so set `GNUPLOT_LIB=benchmarks` (as above) or run
gnuplot from inside `benchmarks/`. They also default to the Fortran kernel names;
to plot the Julia tables instead, pass the strategy list with gnuplot's `-e` flag
(it runs before `-c` and overrides the script's default):

```sh
gnuplot -e 'strategies="findmax blas turbo find_pivot_c"' \
        -c benchmarks/plot_bench_idamax.gp idamax.dat
```

See the comment header of each script for its environment-variable options.
