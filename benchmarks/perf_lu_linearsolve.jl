# perf_lu_linearsolve.jl
#
# The upstream SciMLBenchmarks LU-factorization throughput benchmark
# (https://docs.sciml.ai/SciMLBenchmarksOutput/stable/LinearSolve/LinearSolve/),
# adapted to a standalone script that also benchmarks reclu's public
# recursively-blocked drop-in, reclu_dgetrf.
#
# reclu ships reclu_dgetrf as a free Fortran external procedure with the LAPACK
# DGETRF calling convention (exported as the symbol reclu_dgetrf_). LinearSolve.jl
# has no built-in algorithm for it, so this script defines one,
# RecluLUFactorization, that conforms to the LinearSolve.jl algorithm interface by
# overloading init_cacheval and SciMLBase.solve!: the factorization ccalls
# reclu_dgetrf_ to factor the matrix in place and caches a LinearAlgebra.LU, while
# solve! reuses that cached factorization through ldiv!. That is all LinearSolve.jl
# needs to treat reclu as a peer of LUFactorization, RFLUFactorization, etc.
#
# (A lighter-weight alternative is LinearSolveFunction(f), which wraps a bare
# f(A, b, u, p, newA, Pl, Pr, solverdata; kwargs...) callback without defining a
# new algorithm type. The init_cacheval/solve! route is used here because it
# integrates with LinearSolve.jl's caching -- the factorization is reused when the
# same matrix is solved against several right-hand sides.)
#
# reclu must be built as a shared library so the symbol can be loaded:
#
#     cmake -B build -DBUILD_SHARED_LIBS=ON
#     cmake --build build --config Release
#
# The library is found automatically under ../build; override with the RECLU_LIB
# environment variable (a path to libreclu).
#
# Packages (besides the standard library LinearAlgebra/Libdl):
#     BenchmarkTools, VectorizationBase, LinearSolve, SciMLBase, ArrayInterface,
#     RecursiveFactorization, MKL_jll, Plots
#
#     julia -e 'import Pkg; Pkg.add(["BenchmarkTools", "VectorizationBase", \
#         "LinearSolve", "SciMLBase", "ArrayInterface", "RecursiveFactorization", \
#         "MKL_jll", "Plots"])'
#
# Usage:
#     julia benchmarks/perf_lu_linearsolve.jl [output.png]
#
# Writes a GFLOP/s-vs-N plot to the given path (default lu_linearsolve.png) and
# prints the underlying table to stdout.

# --- reclu_dgetrf as a LinearSolve.jl algorithm ----------------------------
using LinearSolve, SciMLBase, ArrayInterface, LinearAlgebra, Libdl

# Locate libreclu (Libdl.find_library appends the platform extension and tolerates
# the dropped "lib" prefix) or take an explicit path from RECLU_LIB.
function find_reclu_lib()
    explicit = get(ENV, "RECLU_LIB", "")
    if !isempty(explicit)
        isfile(explicit) || error("RECLU_LIB='$explicit' does not exist")
        return explicit
    end
    dirs = [joinpath(@__DIR__, "..", "build", sub) for sub in ("", "Release", "Debug")]
    lib = Libdl.find_library(["libreclu", "reclu"], dirs)
    isempty(lib) && error("reclu shared library not found; build with " *
                          "-DBUILD_SHARED_LIBS=ON or set RECLU_LIB")
    return lib
end

const RECLU_DGETRF = Libdl.dlsym(Libdl.dlopen(find_reclu_lib()), :reclu_dgetrf_)

struct RecluLUFactorization <: LinearSolve.SciMLLinearSolveAlgorithm end

# reclu_dgetrf(m, n, a, lda, ipiv, info) follows the LAPACK DGETRF ABI (Fortran:
# scalars by reference) and factors `A` in place. Wrap the result in a
# LinearAlgebra.LU so ldiv! can solve. reclu uses default Fortran integers (Cint)
# for ipiv/info, so convert ipiv to BlasInt for the LU object.
function reclu_lu!(A::AbstractMatrix{Float64})
    m, n = size(A)
    ipiv = Vector{Cint}(undef, min(m, n))
    info = Ref{Cint}(0)
    ccall(RECLU_DGETRF, Cvoid,
          (Ref{Cint}, Ref{Cint}, Ptr{Float64}, Ref{Cint}, Ptr{Cint}, Ref{Cint}),
          m, n, A, max(1, stride(A, 2)), ipiv, info)
    return LinearAlgebra.LU(A, convert(Vector{LinearAlgebra.BlasInt}, ipiv),
                            convert(LinearAlgebra.BlasInt, info[]))
end

# Placeholder cacheval (an uninitialized LU of the right type); replaced on the
# first solve!. ArrayInterface.lu_instance avoids factoring (and mutating) A here.
function LinearSolve.init_cacheval(
        alg::RecluLUFactorization, A, b, u, Pl, Pr, maxiters::Int, abstol, reltol,
        verbose::Bool, assump::LinearSolve.OperatorAssumptions)
    ArrayInterface.lu_instance(convert(AbstractMatrix, A))
end

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::RecluLUFactorization;
        kwargs...)
    if cache.isfresh
        A = convert(AbstractMatrix, cache.A)
        cache.cacheval = reclu_lu!(A)
        cache.isfresh = false
    end
    y = ldiv!(cache.u, cache.cacheval, cache.b)
    SciMLBase.build_linear_solution(alg, y, nothing, cache)
end
# ---------------------------------------------------------------------------

using BenchmarkTools, Random, VectorizationBase, Printf
using RecursiveFactorization, MKL_jll
nc = min(Int(VectorizationBase.num_cores()), Threads.nthreads())
BLAS.set_num_threads(nc)
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5

function luflop(m, n = m; innerflop = 2)
    sum(1:min(m, n)) do k
        invflop = 1
        scaleflop = max(m - k, 0)
        updateflop = innerflop * max(m - k, 0) * max(n - k, 0)
        invflop + scaleflop + updateflop
    end
end

algs = [LUFactorization(), GenericLUFactorization(), RFLUFactorization(),
    MKLLUFactorization(), FastLUFactorization(), SimpleLUFactorization(),
    RecluLUFactorization()]
# Explicit legend labels: most are the parameterless type name, but reclu is
# labelled by the underlying routine it calls.
labels = ["LUFactorization", "GenericLUFactorization", "RFLUFactorization",
    "MKLLUFactorization", "FastLUFactorization", "SimpleLUFactorization",
    "reclu_dgetrf"]
res = [Float64[] for i in 1:length(algs)]

ns = 4:8:500
for i in 1:length(ns)
    n = ns[i]
    @info "$n × $n"
    rng = MersenneTwister(123)
    global A = rand(rng, n, n)
    global b = rand(rng, n)
    global u0 = rand(rng, n)

    for j in 1:length(algs)
        bt = @belapsed solve(prob, $(algs[j])).u setup=(prob = LinearProblem(
            copy(A), copy(b); u0 = copy(u0), alias_A = true, alias_b = true))
        push!(res[j], luflop(n) / bt / 1e9)
    end
end

# Echo the table (N followed by GFLOP/s per algorithm) to stdout.
@printf("# %5s", "N")
for name in labels
    @printf("  %22s", name)
end
println()
for (i, n) in enumerate(ns)
    @printf("%7d", n)
    for j in 1:length(algs)
        @printf("  %22.3f", res[j][i])
    end
    println()
end

using Plots

p = plot(
    ns, res[1]; ylabel = "GFLOPs", xlabel = "N", title = "GFLOPs for NxN LU Factorization",
    label = labels[1], legend = :outertopright)
for i in 2:length(res)
    plot!(p, ns, res[i]; label = labels[i])
end

outfile = isempty(ARGS) ? "lu_linearsolve.png" : ARGS[1]
savefig(p, outfile)
@info "Saved plot" outfile
