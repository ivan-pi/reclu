cmake_minimum_required(VERSION 3.15)

project(reclu
    VERSION 0.1.0
    DESCRIPTION "Recursive LU factorization"
    LANGUAGES CXX Fortran)

option(RECLU_BUILD_TESTS "Build the reclu test suite" ON)
option(RECLU_BUILD_BENCHMARKS "Build the standalone Fortran micro-benchmarks" OFF)
# Note: this option fetches Google Benchmark from the internet at configure time.
option(RECLU_BUILD_CXX_BENCH "Build the C++ kernel micro-benchmarks (fetches Google Benchmark)" OFF)

# Switches forwarded to the Fortran preprocessor (see src/reclu_dgetf2.F90,
# src/reclu_dgetrf.F90 and src/reclu.F90). When ON, the two drop-ins are
# exported under the bare LAPACK names dgetf2/dgetrf for weak-linkage
# substitution; otherwise they use the reclu_dgetf2/reclu_dgetrf names.
option(RECLU_EXPORT_LAPACK_SYMBOLS
    "Export drop-ins under the bare LAPACK names dgetf2/dgetrf (otherwise reclu_dgetf2/reclu_dgetrf)"
    OFF)
option(RECLU_USE_DO_CONCURRENT "Use do concurrent for the trailing-submatrix update" ON)
# Use the C/NEON dger_c kernel for the Fortran LU trailing-submatrix update
# instead of the pure-Fortran rank1_update fallback.
option(RECLU_USE_DGER_C "Use the C/NEON dger_c kernel in the Fortran LU trailing update" ON)

# Experimental: replace the C++ `update_trailing` kernel with the Intel ISPC
# kernel in experiments/ispc/update_ispc.ispc. See that folder's README.
option(RECLU_USE_ISPC "Use the experimental ISPC update kernels" OFF)
set(RECLU_ISPC_TARGET "avx2-i64x4" CACHE STRING
    "ISPC --target ISA used when RECLU_USE_ISPC is ON")
set(RECLU_ISPC_JBS "4" CACHE STRING
    "Column block width (JBS) for the blocked ISPC update kernel")

# Experimental: replace the C++ `update_trailing` kernel with the kernel in
# experiments/vectorclass/update_vc.cpp, written with Agner Fog's Vector Class
# Library (VCL). x86-64 only. See that folder's README.
option(RECLU_USE_VECTORCLASS "Use the experimental VCL (vector class) update kernel" OFF)
set(RECLU_VCL_VEC "Vec4d" CACHE STRING
    "VCL vector type for the update kernel (e.g. Vec4d, Vec8d)")
set(RECLU_VCL_JBS "4" CACHE STRING
    "Column block width (JBS) for the blocked VCL update kernel")
set(RECLU_VCL_INCLUDE_DIR "" CACHE PATH
    "Path to the VCL headers (dir containing vectorclass.h); if empty, VCL is fetched from GitHub")

# BLAS is a mandatory dependency (required by the recursive LU kernel).
find_package(BLAS REQUIRED)

# --- Library -----------------------------------------------------------------
# Single target combining the C++ kernels and both Fortran layers (unblocked
# panel and recursively blocked driver). Architecture-specific SIMD paths
# (NEON, AVX) activate via the compiler's own predefined macros (__ARM_NEON,
# __AVX__); pass architecture flags through CMAKE_CXX_FLAGS / CMAKE_Fortran_FLAGS
# (e.g. -march=native) rather than relying on CMake feature detection.
add_library(reclu
    src/generic_lu.cpp
    src/dger_neon.cpp
    src/find_pivot.cpp
    src/reclu.F90
    src/reclu_dgetf2.F90
    src/reclu_pivot_kernels.F90
    src/reclu_rank1_update_kernels.F90
    src/reclu_recursive.F90
    src/reclu_relapack.F90
    src/reclu_dgetrf.F90)
add_library(reclu::reclu ALIAS reclu)

target_include_directories(reclu PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

target_compile_features(reclu PUBLIC cxx_std_11)

# Emit/consume .mod files from a dedicated directory and expose it so
# downstream targets can `use reclu`, `use reclu_recursive`, etc.
set(reclu_mod_dir ${CMAKE_CURRENT_BINARY_DIR}/fortran_mod)
set_target_properties(reclu PROPERTIES Fortran_MODULE_DIRECTORY ${reclu_mod_dir})
target_include_directories(reclu
    PUBLIC  $<BUILD_INTERFACE:${reclu_mod_dir}>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_link_libraries(reclu PUBLIC BLAS::BLAS)

if(RECLU_EXPORT_LAPACK_SYMBOLS)
    target_compile_definitions(reclu PRIVATE RECLU_EXPORT_LAPACK_SYMBOLS=1)
endif()
if(RECLU_USE_DO_CONCURRENT)
    target_compile_definitions(reclu PRIVATE USE_DO_CONCURRENT=1)
endif()
if(RECLU_USE_DGER_C)
    target_compile_definitions(reclu PRIVATE RECLU_USE_DGER_C=1)
endif()

# --- Experimental ISPC kernels -----------------------------------------------
if(RECLU_USE_ISPC)
    enable_language(ISPC OPTIONAL)
    if(NOT CMAKE_ISPC_COMPILER)
        message(FATAL_ERROR
            "RECLU_USE_ISPC is ON but no ISPC compiler was found. Install ispc "
            "or point CMake at it with -DCMAKE_ISPC_COMPILER=/path/to/ispc.")
    endif()

    target_sources(reclu PRIVATE experiments/ispc/update_ispc.ispc)
    target_compile_definitions(reclu PRIVATE RECLU_USE_ISPC)
    set_target_properties(reclu PROPERTIES
        ISPC_INSTRUCTION_SETS "${RECLU_ISPC_TARGET}")
    target_compile_options(reclu PRIVATE
        $<$<COMPILE_LANGUAGE:ISPC>:-O3>
        $<$<COMPILE_LANGUAGE:ISPC>:-DRECLU_ISPC_JBS=${RECLU_ISPC_JBS}>)
    message(STATUS "reclu: using experimental ISPC update kernels "
                   "(${CMAKE_ISPC_COMPILER}, --target=${RECLU_ISPC_TARGET}, "
                   "JBS=${RECLU_ISPC_JBS})")
endif()

# --- Experimental VCL (vector class) kernel ----------------------------------
if(RECLU_USE_VECTORCLASS)
    if(RECLU_USE_ISPC)
        message(FATAL_ERROR
            "RECLU_USE_ISPC and RECLU_USE_VECTORCLASS are mutually exclusive: "
            "both replace the C++ update_trailing kernel.")
    endif()

    # VCL wraps x86 SSE2/AVX/AVX-512 intrinsics and does not build on other ISAs.
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
        message(FATAL_ERROR
            "RECLU_USE_VECTORCLASS is ON but the target processor is "
            "'${CMAKE_SYSTEM_PROCESSOR}'. Agner Fog's vector class library is "
            "x86-64 only.")
    endif()

    # Locate the VCL headers: use a caller-provided path, or fetch version2 from
    # GitHub (mirrors the Google Benchmark FetchContent recipe above).
    if(RECLU_VCL_INCLUDE_DIR)
        set(_reclu_vcl_include "${RECLU_VCL_INCLUDE_DIR}")
    else()
        include(FetchContent)
        FetchContent_Declare(vectorclass
            GIT_REPOSITORY https://github.com/vectorclass/version2.git
            GIT_TAG v2.02.01)
        FetchContent_MakeAvailable(vectorclass)
        set(_reclu_vcl_include "${vectorclass_SOURCE_DIR}")
    endif()

    target_sources(reclu PRIVATE experiments/vectorclass/update_vc.cpp)
    set_source_files_properties(experiments/vectorclass/update_vc.cpp
        PROPERTIES INCLUDE_DIRECTORIES "${_reclu_vcl_include}")
    target_compile_definitions(reclu PRIVATE
        RECLU_USE_VECTORCLASS
        RECLU_VCL_VEC=${RECLU_VCL_VEC}
        RECLU_VCL_JBS=${RECLU_VCL_JBS})
    # VCL version2 requires C++17.
    target_compile_features(reclu PRIVATE cxx_std_17)
    message(STATUS "reclu: using experimental VCL update kernel "
                   "(headers: ${_reclu_vcl_include}, vec=${RECLU_VCL_VEC}, "
                   "JBS=${RECLU_VCL_JBS})")
endif()

# --- LAPACK (optional) -------------------------------------------------------
find_package(LAPACK)
if(LAPACK_FOUND)
    message(STATUS "LAPACK found: ${LAPACK_LIBRARIES}")
endif()

# --- Benchmarks --------------------------------------------------------------
if(RECLU_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# --- C++ kernel micro-benchmarks (fetches Google Benchmark; requires internet)
if(RECLU_BUILD_CXX_BENCH)
    include(FetchContent)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_WERROR  OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googlebenchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.9.5)
    FetchContent_MakeAvailable(googlebenchmark)

    add_executable(bench_kernels benchmarks/bench_kernels.cpp)
    target_link_libraries(bench_kernels PRIVATE benchmark::benchmark)
    target_include_directories(bench_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_features(bench_kernels PRIVATE cxx_std_17)
endif()

# --- Tests -------------------------------------------------------------------
if(RECLU_BUILD_TESTS)
    enable_testing()

    add_executable(test_reclu_lu test/test_reclu_lu.cpp)
    target_link_libraries(test_reclu_lu PRIVATE reclu)
    target_compile_features(test_reclu_lu PRIVATE cxx_std_20)
    add_test(NAME reclu_lu COMMAND test_reclu_lu)

    # Unblocked Fortran kernel.
    add_executable(test_reclu_fortran test/test_reclu_fortran.F90)
    target_link_libraries(test_reclu_fortran PRIVATE reclu)
    add_test(NAME reclu_fortran COMMAND test_reclu_fortran)

    # Recursively blocked Fortran kernel (same source, different preprocessor symbol).
    add_executable(test_reclu_fortran_recursive test/test_reclu_fortran.F90)
    target_link_libraries(test_reclu_fortran_recursive PRIVATE reclu)
    target_compile_definitions(test_reclu_fortran_recursive PRIVATE RECLU_TEST_RECURSIVE=1)
    add_test(NAME reclu_fortran_recursive COMMAND test_reclu_fortran_recursive)

    # Systematic size sweep (square/rectangular, reconstruction + solve + singular info).
    add_executable(test_reclu_sweep test/test_reclu_sweep.f90)
    target_link_libraries(test_reclu_sweep PRIVATE reclu)
    add_test(NAME reclu_sweep COMMAND test_reclu_sweep)

    add_executable(test_find_pivot test/test_find_pivot.F90)
    target_link_libraries(test_find_pivot PRIVATE reclu)
    add_test(NAME find_pivot COMMAND test_find_pivot)

    if(LAPACK_FOUND)
        # Factorisation comparison and solve verification against LAPACK.
        add_executable(test_reclu_fortran_lapack
            test/test_reclu_fortran_lapack.F90)
        target_link_libraries(test_reclu_fortran_lapack PRIVATE
            reclu ${LAPACK_LIBRARIES})
        add_test(NAME reclu_fortran_lapack COMMAND test_reclu_fortran_lapack)

        # Same comparison suite against the recursively blocked kernel.
        add_executable(test_reclu_fortran_lapack_recursive
            test/test_reclu_fortran_lapack.F90)
        target_link_libraries(test_reclu_fortran_lapack_recursive PRIVATE
            reclu ${LAPACK_LIBRARIES})
        target_compile_definitions(test_reclu_fortran_lapack_recursive PRIVATE
            RECLU_TEST_RECURSIVE=1)
        add_test(NAME reclu_fortran_lapack_recursive
            COMMAND test_reclu_fortran_lapack_recursive)

        # Smoke test for the unblocked DGETF2 drop-in.
        add_executable(test_reclu_dgetf2 test/test_reclu_dropin.F90)
        target_link_libraries(test_reclu_dgetf2 PRIVATE reclu ${LAPACK_LIBRARIES})
        if(RECLU_EXPORT_LAPACK_SYMBOLS)
            target_compile_definitions(test_reclu_dgetf2 PRIVATE RECLU_DROPIN=dgetf2)
        else()
            target_compile_definitions(test_reclu_dgetf2 PRIVATE RECLU_DROPIN=reclu_dgetf2)
        endif()
        add_test(NAME reclu_dgetf2 COMMAND test_reclu_dgetf2)

        # Smoke test for the blocked DGETRF drop-in.
        add_executable(test_reclu_dgetrf test/test_reclu_dropin.F90)
        target_link_libraries(test_reclu_dgetrf PRIVATE reclu ${LAPACK_LIBRARIES})
        if(RECLU_EXPORT_LAPACK_SYMBOLS)
            target_compile_definitions(test_reclu_dgetrf PRIVATE RECLU_DROPIN=dgetrf)
        else()
            target_compile_definitions(test_reclu_dgetrf PRIVATE RECLU_DROPIN=reclu_dgetrf)
        endif()
        add_test(NAME reclu_dgetrf COMMAND test_reclu_dgetrf)

        # Recursively blocked kernel vs LAPACK.
        add_executable(test_reclu_recursive test/test_reclu_recursive.f90)
        target_link_libraries(test_reclu_recursive PRIVATE reclu ${LAPACK_LIBRARIES})
        add_test(NAME reclu_recursive COMMAND test_reclu_recursive)

        # ReLAPACK-style recursive kernel vs LAPACK.
        add_executable(test_reclu_relapack test/test_reclu_relapack.f90)
        target_link_libraries(test_reclu_relapack PRIVATE reclu ${LAPACK_LIBRARIES})
        add_test(NAME reclu_relapack COMMAND test_reclu_relapack)
    else()
        message(STATUS
            "LAPACK not found; skipping test_reclu_fortran_lapack, "
            "test_reclu_dgetf2, test_reclu_dgetrf, test_reclu_recursive, "
            "test_reclu_relapack")
    endif()
endif()
