# lu_perf.jl
#
# Cross-platform LU-factorization throughput benchmark for reclu.
#
# Times reclu's `reclu_lu` (the stable C ABI from the `reclu` C++ library)
# against Julia's LAPACK `lu!` and RecursiveFactorization.jl -- the
# implementation reclu is a port of -- over a sweep of square matrix sizes,
# reporting GFLOP/s via BenchmarkTools' `@belapsed`.
#
# Build the shared library (ccall needs a *shared*, not static, library):
#
#     cmake -B build -DBUILD_SHARED_LIBS=ON
#     cmake --build build --config Release
#
# Julia dependencies:
#
#     import Pkg; Pkg.add(["BenchmarkTools", "RecursiveFactorization"])
#
# Run:
#
#     julia benchmarks/lu_perf.jl
#
# The reclu library is found automatically under ../build; set RECLU_LIB to a
# specific shared-library path to override (e.g. to compare compiler builds).

using BenchmarkTools, Random, LinearAlgebra, Libdl, RecursiveFactorization

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5
BLAS.set_num_threads(1)   # single thread is fairer/quieter at these small sizes

# Locate the reclu shared library. find_library appends the platform extension
# (.so/.dylib/.dll) and tolerates the "lib" prefix that MSVC drops.
const LIBRECLU = let explicit = get(ENV, "RECLU_LIB", "")
    if !isempty(explicit)
        isfile(explicit) || error("RECLU_LIB='$explicit' does not exist")
        explicit
    else
        dirs = [joinpath(@__DIR__, "..", "build", sub) for sub in ("", "Release", "Debug")]
        lib = Libdl.find_library(["libreclu", "reclu"], dirs)
        isempty(lib) && error("reclu library not found; build with " *
                              "-DBUILD_SHARED_LIBS=ON or set RECLU_LIB")
        lib
    end
end

# void reclu_lu(int m, int n, double *A, int lda, int *ipiv, int *info);
function reclu_lu!(A::Matrix{Float64})
    m, n = size(A)
    ipiv = Vector{Cint}(undef, min(m, n))
    info = Ref{Cint}(0)
    ccall((:reclu_lu, LIBRECLU), Cvoid,
          (Cint, Cint, Ptr{Float64}, Cint, Ptr{Cint}, Ptr{Cint}),
          m, n, A, max(1, m), ipiv, info)
    return A
end

# Flop count for an m-by-n unblocked LU factorization (SciML convention).
function luflop(m, n = m; innerflop = 2)
    sum(1:min(m, n)) do k
        1 + max(m - k, 0) + innerflop * max(m - k, 0) * max(n - k, 0)
    end
end

algs = ["reclu"                  => reclu_lu!,
        "LAPACK getrf"           => lu!,
        "RecursiveFactorization" => RecursiveFactorization.lu!]

println("# GFLOP/s per algorithm")
println("# n  ", join(first.(algs), "  "))
for n in 4:8:500
    A = rand(MersenneTwister(123), n, n)
    gflops = map(algs) do (_, f)
        bt = @belapsed $f(B) setup=(B = copy($A))
        luflop(n) / bt / 1e9
    end
    println(rpad(n, 4), "  ", join(round.(gflops; digits = 3), "  "))
end
