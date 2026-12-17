# Benchmarks

## Quick start

`collect.py` builds `reclu` with native SIMD (`-DRECLU_ARCH=native`), pins
nested BLAS threads for fair comparisons, runs the benchmarks on a uniform
half-octave geometric size grid (~1 minute with default settings), records
machine/toolchain metadata, and optionally renders consistent PNG plots:

```sh
# Full default collection (~1 min) + unified PNG plots (requires gnuplot)
python3 benchmarks/collect.py --plot

# Fast smoke test (~20 s, coarser power-of-2 grid)
python3 benchmarks/collect.py --quick --plot

# OpenMP multi-threaded collection (automatically includes large-scale LU up to 4096)
python3 benchmarks/collect.py --openmp --threads 6 --plot

# Large-scale OpenMP LU sweep only, up to n = 8192
python3 benchmarks/collect.py --openmp --threads 6 --only bench_lu_large --max-n 8192 --plot
```

Prerequisites: Python 3, CMake (`>= 3.15`), a Fortran compiler, a C++17
compiler, and BLAS (`gnuplot` is optional and only needed for `--plot`).
Run `python3 benchmarks/collect.py --help` for all options (including
`--large`, `--max-n`, `--min-time`, `--bla-vendor`, `--blas-libraries`,
`--arch`, `--fc`/`--cxx`, `--all`, `--run-tests`, and `--no-archive`).

Output layout inside `reclu-results/` (and the `.tar.gz` archive):

- `metadata.txt` — OS, CPU, compiler/BLAS versions, git commit, and flags (no hostname or user info)
- `data/bench_*.dat` — gnuplot-friendly numeric tables
- `plots/*.png` — rendered plots (when `--plot` is passed)
- `cmake-configure.log` / `cmake-build.log` — CMake logs

## Available benchmarks

| Target | Default in `collect.py` | What it measures | Plot script |
|---|:-:|---|---|
| `bench_lu` | yes | `reclu_lu`, `reclu_rlu`, pure-Fortran `reclu_{lu,rlu}_f`, naive C++, LAPACK `dgetrf`, plus `dgemm`/`dtrsm` ceilings (`n = 8..512`) | `plot_bench_lu.gp` |
| `bench_lu_large` | `--large` / `--openmp` | Large-scale Level-3 LU (`reclu_rlu`, `reclu_rlu_f`, LAPACK `dgetrf`, `dgemm` ceiling) from `n = 128..4096` (customizable via `--max-n`) | `plot_bench_lu.gp` (`large=1`) |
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

All Fortran drivers accept `--min-time SECONDS` and either `--sizes N1,N2,...`
or an inclusive `START STOP STRIDE` size range (`--help` prints usage):

```sh
# Single-threaded LU sweep with 64-byte column alignment (BENCH_LU_PAD=8)
OPENBLAS_NUM_THREADS=1 BENCH_LU_PAD=8 \
    ./build-bench/benchmarks/bench_lu --min-time 0.1 --sizes 8,16,32,64,128,256,512 > lu.dat

# Large-scale OpenMP LU sweep up to n = 4096 (built with --preset bench-omp)
OMP_NUM_THREADS=6 RECLU_BENCH_ACCELERATE_THREADING=auto \
    ./build-bench-omp/benchmarks/bench_lu --large --min-time 0.1 > lu_large.dat

# All 6 C++ micro-kernel steps
./build-bench/benchmarks/bench_microkernels --min-time 0.05 > micro.dat

# Render plots manually (GNUPLOT_LIB lets scripts find plot_lines.gp and palette.gp)
GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_lu.gp lu.dat
GNUPLOT_LIB=benchmarks gnuplot -e "large=1" -c benchmarks/plot_bench_lu.gp lu_large.dat
GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_microkernels.gp micro.dat
```

Notes:
- **Threading**: On Apple Accelerate, Fortran benchmarks default to
  single-threaded BLAS via `BLASSetThreading` (override with
  `RECLU_BENCH_ACCELERATE_THREADING=multi`, or `auto` for OpenMP runs where
  `reclu_rlu` uses 1-thread inner BLAS and vendor `dgetrf`/`dgemm` run
  multi-threaded). On OpenBLAS/MKL/BLIS/ArmPL, pin `*_NUM_THREADS=1` (done
  automatically by `collect.py`). When `--openmp` is passed without `--threads`,
  `collect.py` uses all non-Efficiency cores on macOS (e.g., Super + Performance
  tiers via `sysctl hw.perflevel*`) and all logical CPUs elsewhere. For OpenMP
  slab-width studies, `RECLU_OMP_NB=<width>` overrides the automatic block size.
- **Triangular-solve tuning**: `RECLU_LTRI_XOVER` (default `32`, set `0` to
  disable BLAS `dtrsm` delegation), `RECLU_LTRI_KERNEL` (default
  `ltri_solve_c`), and `RECLU_LTRI_BLK` (default `16`) can be passed at CMake
  configure time to study `ltri_solve` strategies (see `docs/ltri_solve.md`).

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
