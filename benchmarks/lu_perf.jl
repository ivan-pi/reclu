# lu_perf.jl
#
# Cross-platform LU-factorization throughput benchmark for reclu.
#
# It times reclu's `reclu_lu` (the stable C ABI from the `reclu` C++ library)
# against Julia's LAPACK `lu!` and, when available, RecursiveFactorization.jl --
# the implementation reclu is a port of -- over a sweep of square matrix sizes,
# reporting GFLOP/s using BenchmarkTools' `@belapsed` harness.
#
# ---------------------------------------------------------------------------
# Building the shared library (Linux / macOS / Windows)
# ---------------------------------------------------------------------------
# reclu's C++ library is STATIC by default; ccall needs a *shared* library, so
# configure with BUILD_SHARED_LIBS=ON:
#
#     cmake -B build -DBUILD_SHARED_LIBS=ON
#     cmake --build build --config Release
#
# This produces (depending on the platform):
#     build/libreclu.so            (Linux)
#     build/libreclu.dylib         (macOS)
#     build/Release/reclu.dll      (Windows / MSVC)
#
# The script searches the usual build locations automatically. To point it at a
# specific file instead, set the RECLU_LIB environment variable to the full path
# of the shared library, e.g.
#
#     RECLU_LIB=/path/to/libreclu.so julia benchmarks/lu_perf.jl
#
# To compare different compiler builds (the gfortran-vs-ifort style comparison),
# build each into its own directory and re-run the script with RECLU_LIB set to
# each one.
#
# ---------------------------------------------------------------------------
# Julia dependencies
# ---------------------------------------------------------------------------
#     import Pkg
#     Pkg.add(["BenchmarkTools", "RecursiveFactorization"])  # Plots is optional
#
# BenchmarkTools and (optionally) RecursiveFactorization and Plots are used;
# Random, LinearAlgebra and Libdl ship with Julia. RecursiveFactorization and
# Plots are optional -- the script skips them gracefully if they are not
# installed.
#
# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------
#     julia benchmarks/lu_perf.jl
#
# Environment variables:
#     RECLU_LIB         full path to the reclu shared library (overrides search)
#     RECLU_BUILD_DIR   directory to search for the library (default: ../build)
#     RECLU_NS          size sweep as "start:step:stop" (default: 4:8:500)
#     RECLU_BLAS_THREADS number of BLAS threads (default: 1, for fair small-n)
#     RECLU_DAT         path to write the GFLOP/s table (default: lu_perf.dat)

using BenchmarkTools, Random, LinearAlgebra, Libdl

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5

# Small dense factorizations do not benefit from threaded BLAS; a single thread
# gives a fairer, lower-noise comparison. Override with RECLU_BLAS_THREADS.
BLAS.set_num_threads(parse(Int, get(ENV, "RECLU_BLAS_THREADS", "1")))

# ---------------------------------------------------------------------------
# Locate the reclu shared library (cross-platform)
# ---------------------------------------------------------------------------
function find_reclu()
    # 1. Explicit override wins.
    explicit = get(ENV, "RECLU_LIB", "")
    if !isempty(explicit)
        isfile(explicit) || error("RECLU_LIB is set to '$explicit' but no such file exists")
        return explicit
    end

    # 2. Search the usual CMake build locations. find_library appends the right
    #    extension (.so/.dylib/.dll) and the leading "lib" is dropped by MSVC,
    #    so we try both name forms.
    root = normpath(joinpath(@__DIR__, ".."))
    searchdirs = unique!(filter(isdir, [
        get(ENV, "RECLU_BUILD_DIR", joinpath(root, "build")),
        joinpath(root, "build"),
        joinpath(root, "build", "Release"),
        joinpath(root, "build", "Debug"),
    ]))

    found = Libdl.find_library(["libreclu", "reclu"], searchdirs)
    isempty(found) && error("""
        Could not locate the reclu shared library.
        Build it with a shared target:
            cmake -B build -DBUILD_SHARED_LIBS=ON
            cmake --build build --config Release
        or set RECLU_LIB to the shared library path.
        Searched: $(isempty(searchdirs) ? "(no existing build dirs)" : join(searchdirs, ", "))""")
    return found
end

const LIBRECLU = find_reclu()
@info "Using reclu shared library" LIBRECLU

# ---------------------------------------------------------------------------
# Julia wrapper around the reclu_lu C ABI:
#   void reclu_lu(int m, int n, double *A, int lda, int *ipiv, int *info);
# ints are passed by value; A is overwritten with L and U in place.
# ---------------------------------------------------------------------------
function reclu_lu!(A::Matrix{Float64})
    m, n = size(A)
    lda = max(1, m)
    ipiv = Vector{Cint}(undef, min(m, n))
    info = Ref{Cint}(0)
    ccall((:reclu_lu, LIBRECLU), Cvoid,
          (Cint, Cint, Ptr{Float64}, Cint, Ptr{Cint}, Ptr{Cint}),
          m, n, A, lda, ipiv, info)
    return A, ipiv, info[]
end

# ---------------------------------------------------------------------------
# Flop count for an m-by-n unblocked LU factorization (matches the SciML and
# RecursiveFactorization benchmark conventions).
# ---------------------------------------------------------------------------
function luflop(m, n = m; innerflop = 2)
    sum(1:min(m, n)) do k
        invflop = 1
        scaleflop = max(m - k, 0)
        updateflop = innerflop * max(m - k, 0) * max(n - k, 0)
        invflop + scaleflop + updateflop
    end
end

# ---------------------------------------------------------------------------
# Assemble the list of algorithms to benchmark. RecursiveFactorization is
# optional; the others ship with reclu / Julia.
# ---------------------------------------------------------------------------
const HAVE_RF = try
    @eval import RecursiveFactorization
    true
catch
    @warn "RecursiveFactorization.jl not installed; skipping it " *
          "(install with `Pkg.add(\"RecursiveFactorization\")`)"
    false
end

# Each entry is (label, factorize!) where factorize! mutates its argument.
algs = Tuple{String, Function}[
    ("reclu",        B -> reclu_lu!(B)),
    ("LAPACK getrf", B -> lu!(B)),
]
if HAVE_RF
    push!(algs, ("RecursiveFactorization", B -> RecursiveFactorization.lu!(B)))
end

# ---------------------------------------------------------------------------
# Sanity check: reclu must agree with LAPACK before we trust the timings.
# ---------------------------------------------------------------------------
let
    rng = MersenneTwister(123)
    A = rand(rng, 64, 64)
    _, _, info = reclu_lu!(copy(A))
    info == 0 || error("reclu_lu reported info=$info on the warm-up matrix")
    err = norm(lu!(copy(A)).factors - reclu_lu!(copy(A))[1]) / norm(A)
    @info "reclu vs LAPACK relative factor difference (64x64)" err
    err < 1e-10 || @warn "reclu and LAPACK factors differ more than expected" err
end

# ---------------------------------------------------------------------------
# Benchmark sweep
# ---------------------------------------------------------------------------
ns = let s = get(ENV, "RECLU_NS", "4:8:500")
    r = eval(Meta.parse(s))
    r isa AbstractRange ? collect(r) : collect(Int, r)
end

res = [Float64[] for _ in algs]   # GFLOP/s per algorithm per size

println("# n  ", join((label for (label, _) in algs), "  "))
for n in ns
    @info "$n x $n"
    rng = MersenneTwister(123)
    A = rand(rng, n, n)
    gflops = Float64[]
    for (j, (label, f)) in enumerate(algs)
        bt = @belapsed $f(B) setup=(B = copy($A))
        g = luflop(n) / bt / 1e9
        push!(res[j], g)
        push!(gflops, g)
    end
    println(rpad(n, 4), "  ", join((string(round(g; digits = 3)) for g in gflops), "  "))
end

# ---------------------------------------------------------------------------
# Write a plain-text table (one column per algorithm) for external plotting.
# ---------------------------------------------------------------------------
datfile = get(ENV, "RECLU_DAT", joinpath(@__DIR__, "lu_perf.dat"))
open(datfile, "w") do io
    println(io, "# GFLOP/s for NxN LU factorization")
    println(io, "# n  ", join((label for (label, _) in algs), "  "))
    for (i, n) in enumerate(ns)
        println(io, n, "  ", join((res[j][i] for j in eachindex(algs)), "  "))
    end
end
@info "Wrote GFLOP/s table" datfile

# ---------------------------------------------------------------------------
# Optional plot (mirrors the SciML LinearSolve benchmark style).
# ---------------------------------------------------------------------------
try
    @eval using Plots
    p = plot(; xlabel = "N", ylabel = "GFLOPs",
             title = "GFLOPs for NxN LU Factorization", legend = :outertopright)
    for (j, (label, _)) in enumerate(algs)
        plot!(p, ns, res[j]; label = label, lw = 2, marker = :circle, ms = 2)
    end
    pngfile = splitext(datfile)[1] * ".png"
    savefig(p, pngfile)
    @info "Saved plot" pngfile
catch err
    @info "Plots.jl not available; skipping the figure " *
          "(install with `Pkg.add(\"Plots\")`)" err
end
