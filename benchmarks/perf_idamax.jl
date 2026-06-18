# perf_idamax.jl
#
# Cross-platform pivot-search (IDAMAX) throughput benchmark for reclu, the
# Julia counterpart of the Fortran bench_idamax. It times maxloc(abs(a)) -- the
# search BLAS calls IDAMAX -- across a sweep of sizes, comparing several Julia
# spellings against reclu's compiled NEON kernel (when the shared library is
# available).
#
# Variants (single-token names, matching the column-2 convention the gnuplot
# script selects on):
#
#   findmax    Base.findmax(abs, v)            -- generic, no SIMD over a view
#   blas       LinearAlgebra.BLAS.iamax(v)     -- the vendor BLAS IDAMAX
#   turbo      a hand-written @turbo scan      -- LoopVectorization SIMD
#   neon       reclu's idamax_neon_algo_a_u4   -- compiled kernel, if linked
#
# Two scan modes (select with IDAMAX_MODE, or edit `MODE` below):
#
#   linear   scan one contiguous vector of length n (elements scanned = n).
#   tri      scan the lower-triangle columns of an n-by-n matrix, as an LU
#            factorization does (column k is A[k:n, k]); elements scanned =
#            n(n+1)/2. This is the reclu benchmark_idamax_tri workload and is
#            the more representative one for pivoting.
#
# Build the shared library (ccall needs a *shared*, not static, library) so the
# `neon` variant can be timed; without it the script still runs the pure-Julia
# variants:
#
#     cmake -B build -DBUILD_SHARED_LIBS=ON
#     cmake --build build --config Release
#
# Install the Julia dependencies:
#
#     julia -e 'import Pkg; Pkg.add(["BenchmarkTools", "LoopVectorization"])'
#
# Run, saving the table for plotting:
#
#     julia benchmarks/perf_idamax.jl > idamax.dat          # linear scan
#     IDAMAX_MODE=tri julia benchmarks/perf_idamax.jl > idamax.dat
#     gnuplot -c benchmarks/plot_bench_idamax.gp idamax.dat
#
# The columns line up with the Fortran bench_idamax output (n, kernel, Gelem/s,
# time(s)) so plot_bench_idamax.gp reuses the table directly -- just point its
# `strategies` list at the names above:
#
#     strategies = "findmax blas turbo neon"
#
# Environment overrides (all optional):
#   IDAMAX_MODE   "linear" (default) or "tri"
#   RECLU_LIB     path to the reclu shared library exporting the NEON kernel
#                 (otherwise found automatically under ../build)

using BenchmarkTools, Random, LinearAlgebra, Libdl, Printf, LoopVectorization

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5
BLAS.set_num_threads(1)   # single thread is fairer/quieter at these small sizes

# Scan mode: :linear (one vector) or :tri (lower-triangle columns of a matrix).
const MODE = Symbol(get(ENV, "IDAMAX_MODE", "linear"))
MODE in (:linear, :tri) || error("IDAMAX_MODE must be \"linear\" or \"tri\", got \"$MODE\"")

# Locate a shared library by name (find_library appends the platform extension
# .so/.dylib/.dll and tolerates the "lib" prefix that MSVC drops) or via an
# explicit path in `envvar`. Returns nothing if not found.
function find_lib(names, envvar)
    explicit = get(ENV, envvar, "")
    if !isempty(explicit)
        isfile(explicit) || error("$envvar='$explicit' does not exist")
        return explicit
    end
    dirs = [joinpath(@__DIR__, "..", "build", sub) for sub in ("", "Release", "Debug")]
    lib = Libdl.find_library(names, dirs)
    return isempty(lib) ? nothing : lib
end

# --- Pivot finders -----------------------------------------------------------
# Each takes a vector (or a contiguous column view) and returns the index of the
# entry of largest magnitude. The index base is irrelevant here -- we only time
# the scan -- so the kernels are compared on throughput, not on their result.

findmax_finder(v) = findmax(abs, v)[2]

blas_finder(v) = BLAS.iamax(v)

# Hand-written SIMD scan via LoopVectorization. Returns (index, max-abs-value).
function turbo_idamax(v::AbstractVector)
    amax = abs(zero(eltype(v)))
    kp = firstindex(v)
    @turbo warn_check_args=false for i in eachindex(v)
        absi = abs(v[i])
        isnewmax = absi > amax
        kp = isnewmax ? i : kp
        amax = isnewmax ? absi : amax
    end
    return kp, amax
end
turbo_finder(v) = turbo_idamax(v)[1]

# Build a closure around reclu's compiled NEON kernel
#   int idamax_neon_algo_a_u4(const double *a, const int *n)
# resolving the symbol once. Returns nothing if the library or symbol is
# unavailable, so the rest of the script still runs without it. `pointer(a)`
# (under GC.@preserve) hands the kernel the column directly -- a contiguous
# column view is unit-stride -- avoiding a per-call copy of the view.
function make_neon_finder(lib)
    lib === nothing && return nothing
    fptr = try
        Libdl.dlsym(Libdl.dlopen(lib), :idamax_neon_algo_a_u4)
    catch
        return nothing
    end
    return function (a::AbstractVector{Float64})
        n = Ref{Cint}(length(a))
        idx = GC.@preserve a ccall(fptr, Cint,
                                   (Ptr{Float64}, Ref{Cint}), pointer(a), n)
        return Int(idx)
    end
end

# --- Workloads ---------------------------------------------------------------
# A single pass over the lower-triangle columns of A, mirroring the pivot search
# of an unblocked LU factorization (column k spans rows k:m).
function lu_pivot_pass!(pivots, A, find_pivot)
    m, n = size(A)
    for k in 1:min(m, n)
        pivots[k] = find_pivot(@view A[k:m, k])
    end
    return pivots
end

# Number of elements scanned for size n in the current mode (the throughput
# numerator): a single length-n vector, or n + (n-1) + ... + 1 = n(n+1)/2 for
# the triangular column sweep.
nelems(n) = MODE === :linear ? n : (n * (n + 1)) ÷ 2

# Time one finder at size n; returns (elements/second-in-Gelem time, seconds).
function bench_finder(finder, n, rng)
    if MODE === :linear
        x = randn(rng, n)
        t = @belapsed $finder($x)
    else
        A = randn(rng, n, n)
        pivots = Vector{Int}(undef, n)
        t = @belapsed lu_pivot_pass!($pivots, $A, $finder)
    end
    return nelems(n) / t / 1e9, t
end

# --- Variant list ------------------------------------------------------------
finders = Pair{String, Function}[
    "findmax" => findmax_finder,
    "blas"    => blas_finder,
    "turbo"   => turbo_finder,
]
const LIBRECLU = find_lib(["libreclu", "reclu"], "RECLU_LIB")
let neon = make_neon_finder(LIBRECLU)
    neon === nothing || push!(finders, "neon" => neon)
end

@info "Benchmarking idamax variants" mode = MODE variants = first.(finders) LIBRECLU

# --- Sweep -------------------------------------------------------------------
# Columns: n, kernel, Gelem/s, time(s). The kernel name in column 2 and the
# rate in column 3 match the Fortran bench_idamax table, so plot_bench_idamax.gp
# (which filters on $2 and plots columns 1 and 3) reuses this directly.
sizes = [5, 10, 20, 50, 100, 200, 500, 1000]
rng = MersenneTwister(123)

@printf("# %7s  %-10s %10s  %12s\n", "n", "kernel", "Gelem/s", "time(s)")
println("# mode=$(MODE), elements scanned per size = " *
        (MODE === :linear ? "n" : "n(n+1)/2"))
for n in sizes
    for (name, f) in finders
        gelems, t = bench_finder(f, n, rng)
        @printf("%9d  %-10s %10.3f  %12.3E\n", n, name, gelems, t)
    end
    println()   # blank separator between size blocks, like bench_idamax
end
