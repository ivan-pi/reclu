# perf_idamax.jl
#
# Pivot-search (IDAMAX) throughput benchmark, the Julia counterpart of the
# Fortran bench_idamax. It times maxloc(abs(a)) -- the search BLAS calls IDAMAX
# -- comparing pure-Julia spellings (findmax, BLAS.iamax, a @turbo scan) against
# reclu's compiled find_pivot_c kernel (the architecture-specialized SIMD pivot
# search), which is included only when the shared library is linked. See
# benchmarks/README.md for the required packages.
#
#     julia benchmarks/perf_idamax.jl > idamax.dat          # linear scan
#     IDAMAX_MODE=tri julia benchmarks/perf_idamax.jl > idamax.dat
#     python3 benchmarks/plot.py idamax.dat --kind bench_idamax
#
# The columns match the Fortran bench_idamax output (n, kernel, Gelem/s,
# time(s)) so benchmarks/plot.py reuses the table directly.
#
# Environment overrides (all optional):
#   IDAMAX_MODE   scan a single length-n vector ("linear", default) or the
#                 lower-triangle columns of an n-by-n matrix as an LU does,
#                 column k spanning rows k:n ("tri")
#   RECLU_LIB     path to the reclu shared library exporting find_pivot_c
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
    dirs = [joinpath(@__DIR__, "..", "build", sub)
            for sub in ("src", joinpath("src", "Release"), joinpath("src", "Debug"),
                        "", "Release", "Debug")]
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

# Build a closure around reclu's compiled find_pivot_c kernel
#   int32_t find_pivot_c(const double *a, int32_t n)
# resolving the symbol once. Returns nothing if the library or symbol is
# unavailable, so the rest of the script still runs without it. `pointer(a)`
# (under GC.@preserve) hands the kernel the column directly -- a contiguous
# column view is unit-stride -- avoiding a per-call copy of the view. Note n is
# passed by value (int32_t), not by pointer.
function make_find_pivot_c_finder(lib)
    lib === nothing && return nothing
    fptr = try
        Libdl.dlsym(Libdl.dlopen(lib), :find_pivot_c)
    catch
        return nothing
    end
    return function (a::AbstractVector{Float64})
        idx = GC.@preserve a ccall(fptr, Cint,
                                   (Ptr{Float64}, Cint), pointer(a), length(a))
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
let fpc = make_find_pivot_c_finder(LIBRECLU)
    fpc === nothing || push!(finders, "find_pivot_c" => fpc)
end

@info "Benchmarking idamax variants" mode = MODE variants = first.(finders) LIBRECLU

# --- Sweep -------------------------------------------------------------------
# Columns: n, kernel, Gelem/s, time(s). The kernel name in column 2 and the
# rate in column 3 match the Fortran bench_idamax table, so plot_bench_idamax.gp
# (which filters on $2 and plots columns 1 and 3) reuses this directly.
sizes = [5, 10, 20, 30, 40, 50, 100, 200, 500]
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
