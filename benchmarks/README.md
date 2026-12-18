# Benchmarks

## Quick start

`collect.py` builds `reclu` with native SIMD (`-DRECLU_ARCH=native`), pins
nested BLAS threads for fair comparisons, runs the benchmarks on a uniform
decimal geometric size grid (`10..500`, `100..4000`, avoiding `2^k`
cache-aliasing spikes; ~1 minute with default settings), records
machine/toolchain metadata, and optionally renders consistent PNG plots:

```sh
# Default public-API collection (bench_lu + bench_dgetrs, ~30 s) + PNG plots
python3 benchmarks/collect.py --plot

# Fast smoke test (~15 s, coarser 1-2-5 grid)
python3 benchmarks/collect.py --quick --plot

# OpenMP multi-threaded collection (adds bench_lu_large up to n = 4000)
python3 benchmarks/collect.py --openmp --threads 6 --plot

# Full suite including internal micro-benchmarks (ltri, dger, idamax, microkernels, ...)
python3 benchmarks/collect.py --all --plot

# Large-scale OpenMP LU sweep only, up to n = 8000
python3 benchmarks/collect.py --openmp --threads 6 --only bench_lu_large --max-n 8000 --plot
```

Prerequisites: Python 3, CMake (`>= 3.15`), a Fortran compiler, a C++17
compiler, and BLAS (`matplotlib` is optional and only needed for `--plot`).
Run `python3 benchmarks/collect.py --help` for all options (including
`--large`, `--max-n`, `--grid pow2`, `--min-time`, `--bla-vendor`,
`--blas-libraries`, `--arch`, `--fc`/`--cxx`, `--all`, `--run-tests`, and
`--no-archive`).

Output layout inside `reclu-results/` (and the timestamped `.tar.gz` archive):

- `metadata.txt` — OS, CPU, compiler/BLAS versions, git commit, and flags (no hostname or user info)
- `data/bench_*.dat` — plain-text numeric tables
- `plots/*.png` — rendered `matplotlib` plots (when `--plot` is passed, or later via `python3 benchmarks/plot.py reclu-results/`)
- `cmake-configure.log` / `cmake-build.log` — CMake logs

## Available benchmarks

| Target | Included in `collect.py` | What it measures |
|---|:-:|---|
| `bench_lu` | default | `reclu_lu`, `reclu_rlu`, pure-Fortran `reclu_{lu,rlu}_f`, naive C++, LAPACK `dgetrf`, plus `dgemm`/`dtrsm`/`ltri_solve` (`n = 10..500`, median + IQR% spread) |
| `bench_dgetrs` | default | `reclu_dgetrs`, pure-Fortran `reclu_dgetrs_f`, scalar, and LAPACK `dgetrs` across `TRANS='N'/'T'` and `nrhs = 1..32` (`n = 10..500`) |
| `bench_lu_large` | `--large` / `--openmp` | Large-scale Level-3 LU (`reclu_rlu`, `reclu_rlu_f`, LAPACK `dgetrf`) and Level-3 BLAS (`dgemm`, `dtrsm`) from `n = 100..4000` (customizable via `--max-n`, default `--min-time 0.5`) |
| `bench_dgetrs_large` | `--large` / `--openmp` | Large-scale LU solve (`reclu_dgetrs`, `reclu_dgetrs_f`, LAPACK `dgetrs`) across `TRANS='N'/'T'` and `nrhs = 1..64` from `n = 100..4000` |
| `bench_ltri_solve` | `--all` | Unit-lower `L \ B`: `ltri_solve`, `ltri_solve_c`, `ltri_solve_f`, `ltri_solve_blk`, rank-1/dot, and vendor `dtrsm` |
| `bench_dger` | `--all` | Rank-1 trailing-update kernels (`dger_c`, Fortran variants, BLAS `dger`, optional ISPC) |
| `bench_idamax` (`--tri`) | `--all` | Pivot search on flat vectors and shrinking LU lower-triangle columns (`find_pivot_c`, Fortran variants, BLAS `idamax`) |
| `bench_microkernels` | `--all` | Internal `dgetrf` micro-kernel study (`PIVOT_TRI`, `LASWP`, `UPDATE_WALK`, `LTRI`, `PANEL`, `SCHUR_GEMM`) vs BLAS/LAPACK |
| `bench_crossover` | `--all` | Sweeps recursive `blocksize` (`reclu_rlu`) and `crossover` (`reclu_relapack_dgetrf`) vs `dgetrf` |
| `bench_register_tiles` | `--all` | Sweeps `(RB x NB)` register tiles for rank-1 `DGER` and rank-4 `DGER4` |
| `perf_lu.jl` / `perf_idamax.jl` | Julia | Standalone Julia comparison against `RecursiveFactorization.jl` and `LoopVectorization.jl` |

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
OMP_NUM_THREADS=6,1 OMP_MAX_ACTIVE_LEVELS=1 RECLU_BENCH_BLAS_THREADING=auto \
    ./build-bench-omp/benchmarks/bench_lu --large --min-time 0.5 > lu_large.dat

# All 6 C++ micro-kernel steps
./build-bench/benchmarks/bench_microkernels --min-time 0.05 > micro.dat

# Render plots manually (requires matplotlib; works on a folder or single .dat)
python3 benchmarks/plot.py reclu-results/
python3 benchmarks/plot.py lu.dat
python3 benchmarks/plot.py lu_large.dat --kind bench_lu_large -o lu_large.png
python3 benchmarks/plot.py micro.dat --kind bench_microkernels
```

Notes:
- **Threading**: CMake probes the linked BLAS library for runtime threading
  hooks (`BLASSetThreading` on Apple Accelerate, `MKL_Set_Num_Threads` on Intel
  MKL, `openblas_set_num_threads` on OpenBLAS). Fortran benchmarks default to
  single-threaded BLAS (`RECLU_BENCH_BLAS_THREADING=single`); pass `multi` for
  multi-threaded BLAS everywhere or `auto` for OpenMP runs where `reclu_rlu`
  uses 1-thread inner BLAS and vendor `dgetrf`/`dgemm` run multi-threaded.
  In `--openmp` mode, `collect.py` sets `OMP_NUM_THREADS=<T>,1`,
  `OMP_MAX_ACTIVE_LEVELS=1`, and `RECLU_BENCH_BLAS_THREADING=auto` for
  `bench_lu_large` while pinning all single-threaded micro-benchmarks to 1
  thread. When `--openmp` is passed without `--threads`, `collect.py` uses all
  non-Efficiency cores on macOS (e.g., Super + Performance tiers via
  `sysctl hw.perflevel*`) and all logical CPUs elsewhere. For OpenMP slab-width
  studies, `RECLU_OMP_NB=<width>` overrides the automatic block size.
- **Triangular-solve tuning**: `RECLU_LTRI_XOVER` (default `32`, `0` disables
  BLAS `dtrsm` delegation in `ltri_solve`) and `RECLU_DGETRS_BLAS_WORK`
  (default `1536`, `0` disables BLAS `dtrsm` delegation in `reclu_dgetrs`) can
  be set at CMake configure time or overridden at runtime via environment
  variables. Use `benchmarks/tune_trsm.py` to measure the optimal crossovers
  for your CPU/BLAS without rebuilding, or to diagnose an existing `collect.py`
  directory:

  ```sh
  python3 benchmarks/tune_trsm.py -b build-bench     # live probe (~15 s)
  python3 benchmarks/tune_trsm.py reclu-results/     # offline diagnosis
  ```

  `RECLU_LTRI_KERNEL` (default `ltri_solve_c`) and `RECLU_LTRI_BLK` (default
  `16`) remain available at configure time for Fortran reference studies
  (see `docs/ltri_solve.md`).

## Julia comparison (`perf_lu.jl`, `perf_idamax.jl`)

Build `reclu` as a **shared** library (`ccall` finds `../build` automatically,
or set `RECLU_LIB=/path/to/libreclu.{so,dylib}`):

```sh
cmake -B build-shared -DCMAKE_BUILD_TYPE=Release -DRECLU_ARCH=native -DBUILD_SHARED_LIBS=ON
cmake --build build-shared

julia -e 'import Pkg; Pkg.add(["BenchmarkTools", "RecursiveFactorization", "LoopVectorization"])'
RECLU_LIB=$PWD/build-shared/src/libreclu.dylib julia benchmarks/perf_lu.jl > lu_jl.dat
python3 benchmarks/plot.py lu_jl.dat --kind bench_lu -o lu_jl.png
```
