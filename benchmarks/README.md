# Benchmarks

## Quick start

`collect.py` builds `reclu` with native SIMD (`-DRECLU_ARCH=native`), pins
nested BLAS threads to 1 for fair single-core comparisons, runs the benchmarks,
records machine/toolchain metadata, and optionally renders PNG plots:

```sh
# Fast smoke test (~30 s) + PNG plots (requires gnuplot for --plot)
python3 benchmarks/collect.py --quick --plot

# Full sweep (bundles data + metadata into reclu-results-<arch>-<os>-<date>.tar.gz)
python3 benchmarks/collect.py --plot

# Run only LU factorization + triangular solve
python3 benchmarks/collect.py --only bench_lu,bench_dgetrs --plot

# OpenMP multi-threaded LU sweep (4 threads, BLAS pinned to 1 thread)
python3 benchmarks/collect.py --openmp --threads 4 --only bench_lu --plot
```

Prerequisites: Python 3, CMake (`>= 3.15`), a Fortran compiler, a C++17
compiler, and BLAS (`gnuplot` is optional and only needed for `--plot`).
Run `python3 benchmarks/collect.py --help` for all options (including
`--bla-vendor`, `--blas-libraries`, `--arch`, `--fc`/`--cxx`, `--all`,
`--run-tests`, and `--no-archive`).

Output layout inside `reclu-results/` (and the `.tar.gz` archive):

- `metadata.txt` — OS, CPU, compiler/BLAS versions, git commit, and flags (no hostname or user info)
- `data/bench_*.dat` — gnuplot-friendly numeric tables
- `plots/*.png` — rendered plots (when `--plot` is passed)
- `cmake-configure.log` / `cmake-build.log` — CMake logs

## Available benchmarks

| Target | Default in `collect.py` | What it measures | Plot script |
|---|:-:|---|---|
| `bench_lu` | yes | `reclu_lu`, `reclu_rlu`, pure-Fortran `reclu_{lu,rlu}_f`, naive C++, LAPACK `dgetrf`, plus `dgemm`/`dtrsm` ceilings | `plot_bench_lu.gp` |
| `bench_dgetrs` | yes | `reclu_dgetrs`, pure-Fortran `reclu_dgetrs_f`, scalar, and LAPACK `dgetrs` across `TRANS='N'/'T'` and `nrhs = 1..32` | `plot_bench_dgetrs.gp` |
| `bench_ltri_solve` | yes | Unit-lower `L \ B`: `ltri_solve`, `ltri_solve_c`, `ltri_solve_f`, `ltri_solve_blk`, rank-1/dot, and vendor `dtrsm` | `plot_bench_ltri_solve.gp` |
| `bench_dger` | yes | Rank-1 trailing-update kernels (`dger_c`, Fortran variants, BLAS `dger`, optional ISPC) | `plot_bench_dger.gp` |
| `bench_idamax` (`--tri`) | yes | Pivot search on flat vectors and shrinking LU lower-triangle columns (`find_pivot_c`, Fortran variants, BLAS `idamax`) | `plot_bench_idamax*.gp` |
| `bench_microkernels` | yes | All 6 production `dgetrf` steps (`PIVOT_TRI`, `LASWP`, `UPDATE_WALK`, `LTRI`, `PANEL`, `SCHUR_GEMM`) vs BLAS/LAPACK | `plot_bench_microkernels.gp` |
| `bench_crossover` | `--all` | Sweeps recursive `blocksize` (`reclu_rlu`) and `crossover` (`reclu_relapack_dgetrf`) vs `dgetrf` | `plot_bench_crossover.gp` |
| `bench_register_tiles` | `--all` | Sweeps `(RB x NB)` register tiles for rank-1 `DGER` and rank-4 `DGER4` | `plot_bench_register_tiles.gp` |
| `perf_lu.jl` / `perf_idamax.jl` | Julia | Standalone Julia comparison against `RecursiveFactorization.jl` and `LoopVectorization.jl` | `plot_bench_{lu,idamax}.gp` |

## Running benchmarks manually

Build with the CMake benchmark preset (`bench` or `bench-omp`):

```sh
cmake --preset bench
cmake --build --preset bench
```

All Fortran drivers accept `--min-time SECONDS` and an optional inclusive
`START STOP STRIDE` size range (`--help` prints usage):

```sh
# Single-threaded LU sweep with 64-byte column alignment (BENCH_LU_PAD=8)
OPENBLAS_NUM_THREADS=1 BENCH_LU_PAD=8 \
    ./build-bench/benchmarks/bench_lu --min-time 0.2 64 1024 64 > lu.dat

# All 6 C++ micro-kernel steps
./build-bench/benchmarks/bench_microkernels --min-time 0.06 > micro.dat

# Render plots manually (GNUPLOT_LIB lets scripts find plot_lines.gp and palette.gp)
GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_lu.gp lu.dat
GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_microkernels.gp micro.dat
```

Notes:
- **Threading**: On Apple Accelerate, Fortran benchmarks default to
  single-threaded BLAS via `BLASSetThreading` (override with
  `RECLU_BENCH_ACCELERATE_THREADING=multi`). On OpenBLAS/MKL/BLIS/ArmPL, pin
  `*_NUM_THREADS=1` (done automatically by `collect.py`).
- **Triangular-solve tuning**: `RECLU_LTRI_XOVER` (default `0`),
  `RECLU_LTRI_KERNEL` (default `ltri_solve_c`), and `RECLU_LTRI_BLK` (default
  `16`) can be passed at CMake configure time to study `ltri_solve` strategies
  (see `docs/ltri_solve.md`).

## Julia comparison (`perf_lu.jl`, `perf_idamax.jl`)

Build `reclu` as a **shared** library (`ccall` finds `../build` automatically,
or set `RECLU_LIB=/path/to/libreclu.{so,dylib}`):

```sh
cmake -B build-shared -DCMAKE_BUILD_TYPE=Release -DRECLU_ARCH=native -DBUILD_SHARED_LIBS=ON
cmake --build build-shared

julia -e 'import Pkg; Pkg.add(["BenchmarkTools", "RecursiveFactorization", "LoopVectorization"])'
RECLU_LIB=$PWD/build-shared/src/libreclu.dylib julia benchmarks/perf_lu.jl > lu_jl.dat
GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_lu.gp lu_jl.dat
```
