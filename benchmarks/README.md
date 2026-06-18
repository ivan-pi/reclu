# Benchmarks

The Fortran/C++ benchmarks (`bench_*`) are built by CMake along with the rest
of the project. The Julia scripts (`perf_*.jl`) are standalone and drive
reclu's compiled kernels through `ccall`, so they need reclu built as a
**shared** library:

```sh
cmake -B build -DBUILD_SHARED_LIBS=ON
cmake --build build --config Release
```

The scripts find the library automatically under `../build` (override with the
`RECLU_LIB` environment variable). A single `libreclu` now exports the C++
kernel and both Fortran drop-ins.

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
julia benchmarks/perf_lu.jl > lu.dat
gnuplot -c benchmarks/plot_bench_lu.gp lu.dat

julia benchmarks/perf_idamax.jl > idamax.dat
gnuplot -c benchmarks/plot_bench_idamax.gp idamax.dat
```

The gnuplot scripts default to the Fortran kernel names. To plot the Julia
table instead, pass the strategy list on the command line with gnuplot's `-e`
flag (which runs before `-c` and takes precedence over the script's default):

```sh
gnuplot -e 'strategies="findmax blas turbo neon"' \
        -c benchmarks/plot_bench_idamax.gp idamax.dat
```

See the comment header of each script for its environment-variable options.
