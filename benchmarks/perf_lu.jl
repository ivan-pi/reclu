# perf_lu.jl
#
# Cross-platform LU-factorization throughput benchmark for reclu.
#
# Compares, over a sweep of square matrix sizes (GFLOP/s via BenchmarkTools'
# `@belapsed`):
#
#   reclu                  reclu's unblocked Fortran drop-in (reclu_dgetf2_)
#   reclu_rlu              reclu's recursively blocked drop-in (reclu_dgetrf_)
#   reclu_cxx              reclu's C++ implementation (reclu_lu, the C ABI)
#   dgetrf                 a vendor LAPACK's reference DGETRF, if available
#   LinearAlgebra          Julia's LinearAlgebra.lu! (its default LAPACK backend)
#   RF_generic_lufact      RecursiveFactorization's unblocked base-case kernel
#   RecursiveFactorization RecursiveFactorization.jl -- what reclu is a port of
#
# See benchmarks/README.md for the required packages.
#
#     julia benchmarks/perf_lu.jl > lu.dat
#     python3 benchmarks/plot.py lu.dat --kind bench_lu
#
# The columns match the Fortran bench_lu output (n, lda, variant, GFLOP/s, ...)
# and the variant names line up too, so benchmarks/plot.py reuses it.
#
# Environment overrides (all optional):
#   RECLU_LIB           path to the reclu shared library (libreclu); it exports
#                       the C++ kernel (reclu_lu) and both Fortran drop-ins
#                       (reclu_dgetf2_, reclu_dgetrf_)
#   LAPACK_LIB          path to a vendor LAPACK with a `dgetrf_` symbol
#                       (defaults to Apple Accelerate on macOS)
#   LAPACK_NAME         label for that vendor variant (default "dgetrf")
# The reclu library is otherwise found automatically under ../build.

using BenchmarkTools, Random, LinearAlgebra, Libdl, Printf, RecursiveFactorization

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5
BLAS.set_num_threads(1)   # single thread is fairer/quieter at these small sizes

# Apple Accelerate ships its own BLAS threading control (BLASSetThreading, from
# thread_api.h). BLAS.set_num_threads above governs only Julia's default
# (LBT/OpenBLAS) backend, not Accelerate, so pin Accelerate to single-threaded
# too -- otherwise the vendor `dgetrf` row (and lu! when it routes to
# Accelerate) is timed multi-threaded while everything else is single-threaded.
# Accelerate offers only a binary choice (mirrors "enum BLAS_THREADING :
# unsigned int"), not an explicit thread count.
const ACCELERATE_LIB =
    "/System/Library/Frameworks/Accelerate.framework/Versions/Current/Accelerate"
const BLAS_THREADING_MULTI_THREADED  = Cuint(0)
const BLAS_THREADING_SINGLE_THREADED = Cuint(1)

# Pin Accelerate to single-threaded, mirroring BLAS.set_num_threads(1) above for
# the backend that call does not reach. A deliberate no-op on every non-Apple
# system: it returns immediately off macOS, and otherwise dlopen-probes the
# Accelerate umbrella for BLASSetThreading, bailing quietly if Accelerate is
# absent or too old to expose the API. We never ispath the framework -- since
# macOS 11 the system libraries live only in the dyld shared cache, so the binary
# is not a file on disk (ispath is false) even though dlopen resolves it.
function configure_accelerate_threading()
    Sys.isapple() || return            # Accelerate exists only on Apple platforms
    fptr = try
        Libdl.dlsym(Libdl.dlopen(ACCELERATE_LIB), :BLASSetThreading)
    catch
        return                         # no Accelerate, or no threading API
    end
    status = ccall(fptr, Cint, (Cuint,), BLAS_THREADING_SINGLE_THREADED)
    status == 0 || error("BLASSetThreading failed with status $status")
    @info "Apple Accelerate pinned to single-threaded"
    return
end

configure_accelerate_threading()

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

# A single library, libreclu, now exports the C++ kernel and both Fortran
# drop-ins (reclu_dgetf2_, reclu_dgetrf_).
const LIBRECLU = let lib = find_lib(["libreclu", "reclu"], "RECLU_LIB")
    lib === nothing && error("reclu library not found; build with " *
                             "-DBUILD_SHARED_LIBS=ON or set RECLU_LIB")
    lib
end

# C++ reclu: void reclu_lu(int m, int n, double *A, int lda, int *ipiv, int *info)
# -- C ABI, scalars passed by value.
function reclu_lu!(A::Matrix{Float64})
    m, n = size(A)
    ipiv = Vector{Cint}(undef, min(m, n))
    info = Ref{Cint}(0)
    ccall((:reclu_lu, LIBRECLU), Cvoid,
          (Cint, Cint, Ptr{Float64}, Cint, Ptr{Cint}, Ptr{Cint}),
          m, n, A, max(1, m), ipiv, info)
    return A
end

# Build a closure for a LAPACK-style DGETF2/DGETRF (Fortran ABI: scalars by
# reference). Used for a vendor LAPACK's `dgetrf_` and for reclu's Fortran
# drop-ins `reclu_dgetf2_` (unblocked) and `reclu_dgetrf_` (blocked). Returns
# nothing if the library or symbol is unavailable.
function getrf_wrapper(lib, sym)
    lib === nothing && return nothing
    fptr = try
        Libdl.dlsym(Libdl.dlopen(lib), sym)
    catch
        return nothing
    end
    return function (A::Matrix{Float64})
        m, n = size(A)
        ipiv = Vector{Cint}(undef, min(m, n))
        info = Ref{Cint}(0)
        ccall(fptr, Cvoid,
              (Ref{Cint}, Ref{Cint}, Ptr{Float64}, Ref{Cint}, Ptr{Cint}, Ref{Cint}),
              m, n, A, max(1, m), ipiv, info)
        return A
    end
end

# RecursiveFactorization's unblocked base-case kernel (_generic_lufact!) -- the
# direct analogue of reclu (both are unblocked DGETF2-style factorizations).
# RecursiveFactorization.lu! falls back to it below its recursion threshold
# (~40-48), so above that size the blocked lu! and this kernel diverge.
function rf_generic_lufact!(A::Matrix{Float64})
    ipiv = Vector{LinearAlgebra.BlasInt}(undef, minimum(size(A)))
    RecursiveFactorization._generic_lufact!(A, Val(true), ipiv, zero(LinearAlgebra.BlasInt))
    return A
end

# A vendor LAPACK exporting `dgetrf_`: explicit LAPACK_LIB, else Apple Accelerate.
function vendor_lapack_lib()
    lib = get(ENV, "LAPACK_LIB", "")
    isempty(lib) || return lib
    # No ispath check: the Accelerate binary lives in the dyld shared cache, not
    # on disk (ispath would be false), but dlopen resolves it. getrf_wrapper
    # dlopen-probes this path and returns nothing if it cannot be loaded.
    Sys.isapple() && return ACCELERATE_LIB
    return nothing
end

# Flop count for an m-by-n unblocked LU factorization (SciML convention).
function luflop(m, n = m; innerflop = 2)
    sum(1:min(m, n)) do k
        1 + max(m - k, 0) + innerflop * max(m - k, 0) * max(n - k, 0)
    end
end

# Variant names must be single tokens and match the Fortran bench_lu names
# where they overlap so benchmarks/plot.py reuses the table directly.
algs = Pair{String, Function}[]
let f = getrf_wrapper(LIBRECLU, :reclu_dgetf2_)        # reclu unblocked drop-in
    f === nothing || push!(algs, "reclu" => f)
end
let f = getrf_wrapper(LIBRECLU, :reclu_dgetrf_)        # reclu blocked drop-in
    f === nothing || push!(algs, "reclu_rlu" => f)
end
push!(algs, "reclu_cxx" => reclu_lu!)                  # reclu C++ (C ABI)
let f = getrf_wrapper(vendor_lapack_lib(), :dgetrf_)   # vendor reference DGETRF
    f === nothing || push!(algs, get(ENV, "LAPACK_NAME", "dgetrf") => f)
end
push!(algs, "LinearAlgebra" => lu!)                    # Julia's default backend
isdefined(RecursiveFactorization, :_generic_lufact!) &&  # RF unblocked base case
    push!(algs, "RF_generic_lufact" => rf_generic_lufact!)
push!(algs, "RecursiveFactorization" => RecursiveFactorization.lu!)  # RF blocked

@info "Benchmarking variants" variants = first.(algs) LIBRECLU

# Columns: n, lda, variant, GFLOP/s, time(s) -- matching the Fortran bench_lu
# table so benchmarks/plot.py reuses it directly.
@printf("# %5s %6s  %-24s %10s  %12s\n", "n", "lda", "variant", "GFLOP/s", "time(s)")
for n in 8:16:500
    A = rand(MersenneTwister(123), n, n)
    for (name, f) in algs
        bt = @belapsed $f(B) setup=(B = copy($A))
        @printf("%7d %6d  %-24s %10.3f  %12.4E\n", n, n, name, luflop(n) / bt / 1e9, bt)
    end
end
