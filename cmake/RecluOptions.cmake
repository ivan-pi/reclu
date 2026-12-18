# Build options and tuning cache variables for reclu.

option(RECLU_BUILD_TESTS "Build the reclu test suite" ON)
option(RECLU_BUILD_EXAMPLES "Build the reclu example drivers (crossover demo)" ON)
option(RECLU_BUILD_BENCHMARKS "Build the standalone benchmarks (Fortran + C++)" OFF)

# Export drop-ins under bare LAPACK names dgetf2/dgetrf/dgetrs instead of reclu_*.
option(RECLU_EXPORT_LAPACK_SYMBOLS
    "Export drop-ins under bare LAPACK names dgetf2/dgetrf/dgetrs (also enables XERBLA)"
    OFF)

# Route invalid arguments in drop-in wrappers through LAPACK XERBLA even when
# exported as reclu_dgetf2/reclu_dgetrf/reclu_dgetrs (automatically ON under
# RECLU_EXPORT_LAPACK_SYMBOLS=ON).
option(RECLU_CALL_XERBLA
    "Call LAPACK XERBLA on invalid arguments in drop-in wrappers"
    OFF)

# Compile-time target ISA/architecture flag selection:
#   portable  No extra -march/-mcpu flags (safe for packaging; AArch64 NEON is always on)
#   native    Host-tuned flags (-mcpu=native on AArch64, -march=native on x86-64, -xHost on ifx)
#   neon      AArch64 baseline NEON
#   avx2      x86-64 AVX2 + FMA (-mavx2 -mfma)
set(RECLU_ARCH "portable" CACHE STRING
    "Target ISA flags (portable, native, neon, avx2)")
set_property(CACHE RECLU_ARCH PROPERTY STRINGS portable native neon avx2)

# Optional link-time optimization (when supported by the active toolchain).
option(RECLU_ENABLE_LTO "Enable interprocedural / link-time optimization if supported" OFF)

# Optional AddressSanitizer + UndefinedBehaviorSanitizer on C++ kernels.
option(RECLU_ENABLE_ASAN "Enable ASan/UBSan on C++ kernels (GCC/Clang)" OFF)

# Optional OpenMP task parallelism in recursive LU (src/kernels/rlu.cpp).
option(RECLU_ENABLE_OPENMP "Enable OpenMP task parallelism in recursive LU" OFF)

# Direct base-case kernel for Fortran ltri_solve reference variants.
set(RECLU_LTRI_KERNEL "ltri_solve_c" CACHE STRING
    "Direct base-case kernel for ltri_solve (ltri_solve_c, ltri_solve_rank1, ltri_solve_dot)")

# Triangle order at/above which ltri_solve delegates multi-RHS solves
# (r >= 16, t * r >= 768) to vendor Level-3 DTRSM (0 disables delegation).
# Apple Accelerate's AMX DTRSM beats recursive ltri_base+DGEMM above 32;
# on x86-64/Linux (OpenBLAS, MKL, BLIS), recursive ltri_base+DGEMM matches or
# beats vendor DTRSM without a dispatch cliff, so default to 0.
if(APPLE)
    set(_reclu_default_ltri_xover "32")
else()
    set(_reclu_default_ltri_xover "0")
endif()
set(RECLU_LTRI_XOVER "${_reclu_default_ltri_xover}" CACHE STRING
    "Order at/above which ltri_solve delegates multi-RHS solves to vendor DTRSM (0 = never)")

# Minimum (n * nrhs) work product at/above which reclu_dgetrs delegates
# multi-RHS solves (nrhs >= 8) to vendor Level-3 DTRSM (0 disables delegation).
# Apple Accelerate's AMX DTRSM takes over around 1536; on x86-64/Linux
# (OpenBLAS, MKL), the AVX2 packed-lane solver beats vendor DTRSM across
# small/medium solves without a dispatch cliff, so default to 0.
if(APPLE)
    set(_reclu_default_dgetrs_blas_work "1536")
else()
    set(_reclu_default_dgetrs_blas_work "0")
endif()
set(RECLU_DGETRS_BLAS_WORK "${_reclu_default_dgetrs_blas_work}" CACHE STRING
    "Work product n*nrhs at/above which reclu_dgetrs delegates nrhs>=8 solves to vendor DTRSM (0 = never)")

# Block-row width for the iterative blocked solve ltri_solve_blk.
set(RECLU_LTRI_BLK "16" CACHE STRING
    "Block-row width for the iterative blocked ltri_solve_blk")

# Toggle SIMD C++ DGER kernel inside panel_lu (OFF uses scalar fallback unless ISPC/VCL is ON).
option(RECLU_USE_DGER_C "Use the SIMD dger/dger4 kernels in C++ LU" ON)

# Experimental ISPC / VectorClass rank-1 kernels (kept optional).
option(RECLU_USE_ISPC "Use the experimental ISPC update kernels" OFF)
set(RECLU_ISPC_JBS "4" CACHE STRING
    "Column block width (JBS) for the blocked ISPC update kernel")
option(RECLU_USE_VECTORCLASS "Use the experimental VCL (vector class) update kernel (x86-64 only)" OFF)
