# Benchmarks

## Collecting results across machines

`collect.sh` is a one-shot data-collection harness meant to be handed to anyone
willing to test the library: it builds reclu, runs the `bench_lu`, `bench_dger`,
`bench_ltri_solve`, and `bench_idamax`/`bench_idamax_tri` benchmarks, records
machine and toolchain metadata, and bundles the numeric tables into a single
`tar.gz` to send back.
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

`bench_lu` also times square `dgemm` (`C := C - A*B`, `2n³` flop) and `dtrsm`
(`solve L*X = B` in place, `n³` flop) at each size, reported as the `dgemm` and
`dtrsm` rows. They are the level-3 building blocks of a blocked/recursive LU, so
their rates are practical **upper bounds** on what the LU kernels can reach on
the linked BLAS — and since they come from whichever BLAS was found at configure
time, swapping the BLAS backend (`--bla-vendor`, `--blas-libraries`) shifts the
ceiling visibly on the same plot. `plot_bench_lu.gp` plots them alongside the LU
curves by default.

## Triangular solve (`bench_ltri_solve`) and picking a strategy

`bench_ltri_solve` times the one triangular-solve case the recursive LU issues
— `DTRSM('L','L','N','U')`, unit-lower, in place — five ways: vendor `dtrsm`,
reclu's recursive `ltri_solve`, the iterative blocked `ltri_solve_blk`, and the
two level-2 kernels `ltri_solve_rank1` and `ltri_solve_dot` (see
`docs/ltri_solve.md`). A solve consumes its right-hand sides, so each batch runs
over a pool of pre-filled B slices, each solved once (see the source header);
the rate is the exact `(t-1)·t·r` unit-diagonal flop count. Plot with
`plot_bench_ltri_solve.gp` (same conventions as `plot_bench_dger.gp`).

```sh
cmake -B build -DRECLU_BUILD_BENCHMARKS=ON
cmake --build build
./build/benchmarks/bench_ltri_solve 8 256 8 > ltri.dat
gnuplot -c benchmarks/plot_bench_ltri_solve.gp ltri.dat   # -> ltri.png
```

Whether the vendor `dtrsm` beats `ltri_solve`, and from what order on (if at
all), depends entirely on the linked BLAS — use the benchmark to find out on the
target machine. If there is a crossover, read it off (the order where the
`dtrsm` row overtakes `ltri_solve`) and either point the LU at the vendor-reliant
`reclu_relapack` driver, or keep `reclu_recursive` and set `RECLU_LTRI_XOVER` to
that order so larger triangles delegate to `dtrsm`. Run single-threaded so the
vendor row is comparable (see **Single-threaded comparison** below).

Compile-time knobs (CMake cache variables), no source edits:

| Variable            | Effect                                                         |
| ------------------- | -------------------------------------------------------------- |
| `RECLU_LTRI_KERNEL` | level-2 kernel: `ltri_solve_rank1` (default) or `ltri_solve_dot` |
| `RECLU_LTRI_XOVER`  | triangle order at/above which `ltri_solve` calls vendor DTRSM (`0` = never) |
| `RECLU_LTRI_BLK`    | block-row width for the iterative `ltri_solve_blk` (default 16) |

```sh
cmake -B build -DRECLU_LTRI_XOVER=64 -DRECLU_LTRI_KERNEL=ltri_solve_rank1
```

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

## Single-threaded comparison

`bench_lu` and `bench_ltri_solve` time reclu's single-threaded kernels next to
vendor BLAS rows (`dgemm`, `dtrsm`, `dgetrf`). If the vendor BLAS runs
multi-threaded those rows are one-core-vs-many and not comparable, so run the
whole benchmark single-threaded. Most BLAS honour an environment variable
(`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, …).

One backend has no thread-count variable but a runtime switch instead; when CMake
detects it, the benchmarks call `configure_accelerate_threading` at startup to
pin the mode (single-threaded by default; the mode set is echoed as a `#` comment
above the table). Override with `RECLU_BENCH_ACCELERATE_THREADING=multi`. On every
other backend that call is a compiled-out no-op.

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
