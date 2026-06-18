cmake_minimum_required(VERSION 3.15)

project(reclu
    VERSION 0.1.0
    DESCRIPTION "Recursive LU factorization"
    LANGUAGES CXX)

option(RECLU_BUILD_TESTS "Build the reclu test suite" ON)
option(RECLU_BUILD_BENCHMARKS "Build the standalone Fortran micro-benchmarks" OFF)
option(RECLU_BUILD_CXX_BENCH "Build the C++ kernel micro-benchmarks (fetches Google Benchmark)" OFF)
option(RECLU_BUILD_FORTRAN "Build the Fortran reclu module/library" ON)

# Switches forwarded to the Fortran preprocessor (see src/reclu_dgetf2.F90,
# src/reclu_dgetrf.F90 and src/reclu.F90). The two drop-ins mirror the LAPACK
# DGETF2/DGETRF pair: reclu_dgetf2 wraps the unblocked panel kernel, reclu_dgetrf
# the recursively blocked driver. Each option swaps its wrapper to the bare
# LAPACK name for weak-linkage substitution.
option(RECLU_EXPORT_DGETF2 "Export the unblocked drop-in under the LAPACK name dgetf2 (otherwise reclu_dgetf2)" OFF)
option(RECLU_EXPORT_DGETRF "Export the blocked drop-in under the LAPACK name dgetrf (otherwise reclu_dgetrf)" OFF)
# `do concurrent` here only asserts loop independence to aid vectorization;
# it does NOT request multi-threading or GPU offload. It governs the pure-
# Fortran trailing-update fallback (used when RECLU_USE_DGER_C is OFF).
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

# --- Library -----------------------------------------------------------------
add_library(reclu src/generic_lu.cpp src/dger_neon.cpp src/find_pivot_neon.cpp)
add_library(reclu::reclu ALIAS reclu)

target_include_directories(reclu PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

target_compile_features(reclu PUBLIC cxx_std_11)

# Optional OpenMP: enables the `#pragma omp simd` hints in the kernels.
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(reclu PUBLIC OpenMP::OpenMP_CXX)
endif()

# --- Experimental ISPC kernels -----------------------------------------------
# Compile experiments/ispc/update_ispc.ispc with CMake's native ISPC language
# support (CMake >= 3.19) and link it into the library, defining RECLU_USE_ISPC
# so generic_lu.cpp dispatches to it. The compiler can be selected with
# -DCMAKE_ISPC_COMPILER=/path/to/ispc.
if(RECLU_USE_ISPC)
    # OPTIONAL so configuration continues without an ISPC compiler, letting us
    # emit a clearer diagnostic than the raw language-enable failure.
    enable_language(ISPC OPTIONAL)

    # With OPTIONAL, a missing compiler leaves CMAKE_ISPC_COMPILER as
    # *-NOTFOUND rather than aborting; turn that into a clear configure error.
    if(NOT CMAKE_ISPC_COMPILER)
        message(FATAL_ERROR
            "RECLU_USE_ISPC is ON but no ISPC compiler was found. Install ispc "
            "or point CMake at it with -DCMAKE_ISPC_COMPILER=/path/to/ispc.")
    endif()

    target_sources(reclu PRIVATE experiments/ispc/update_ispc.ispc)
    target_compile_definitions(reclu PRIVATE RECLU_USE_ISPC)

    # Mirror the original `ispc -O3 --target=avx2-i64x4` recipe: the instruction
    # set maps to ISPC's --target; -O3 and the JBS column-block define are
    # applied to ISPC sources only.
    set_target_properties(reclu PROPERTIES
        ISPC_INSTRUCTION_SETS "${RECLU_ISPC_TARGET}")
    target_compile_options(reclu PRIVATE
        $<$<COMPILE_LANGUAGE:ISPC>:-O3>
        $<$<COMPILE_LANGUAGE:ISPC>:-DRECLU_ISPC_JBS=${RECLU_ISPC_JBS}>)

    message(STATUS "reclu: using experimental ISPC update kernels "
                   "(${CMAKE_ISPC_COMPILER}, --target=${RECLU_ISPC_TARGET}, "
                   "JBS=${RECLU_ISPC_JBS})")
endif()

# --- Fortran library ---------------------------------------------------------
# The Fortran port lives in its own target so a missing Fortran compiler never
# breaks the C++ build. Sources use the .F90 extension so the compiler runs the
# preprocessor and the option-driven -D switches below take effect.
if(RECLU_BUILD_FORTRAN)
    include(CheckLanguage)
    check_language(Fortran)
    if(CMAKE_Fortran_COMPILER)
        enable_language(Fortran)

        add_library(reclu_fortran
            src/reclu.F90
            src/reclu_dgetf2.F90
            src/reclu_pivot_kernels.F90
            src/reclu_rank1_update_kernels.F90)
        add_library(reclu::fortran ALIAS reclu_fortran)
        target_link_libraries(reclu_fortran PUBLIC reclu)

        # Emit/consume .mod files from a dedicated directory and expose it so
        # downstream targets can `use reclu`.
        set(reclu_mod_dir ${CMAKE_CURRENT_BINARY_DIR}/fortran_mod)
        set_target_properties(reclu_fortran PROPERTIES Fortran_MODULE_DIRECTORY ${reclu_mod_dir})
        target_include_directories(reclu_fortran
            PUBLIC  $<BUILD_INTERFACE:${reclu_mod_dir}>
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

        if(RECLU_EXPORT_DGETF2)
            target_compile_definitions(reclu_fortran PRIVATE RECLU_EXPORT_DGETF2=1)
        endif()
        if(RECLU_USE_DO_CONCURRENT)
            target_compile_definitions(reclu_fortran PRIVATE USE_DO_CONCURRENT=1)
        endif()
        if(RECLU_USE_DGER_C)
            target_compile_definitions(reclu_fortran PRIVATE RECLU_USE_DGER_C=1)
        endif()

        # Recursively blocked LU built on top of the unblocked kernel. It calls
        # the BLAS level-3 routines DTRSM/DGEMM, so it lives in its own target
        # that links BLAS and is only built when a BLAS is available (keeping the
        # BLAS-free reclu_fortran library and its tests self-contained).
        find_package(BLAS QUIET)
        if(BLAS_FOUND)
            # The recursive kernel and its blocked DGETRF drop-in wrapper.
            add_library(reclu_recursive
                src/reclu_recursive.F90
                src/reclu_dgetrf.F90)
            add_library(reclu::recursive ALIAS reclu_recursive)
            target_link_libraries(reclu_recursive PUBLIC reclu_fortran BLAS::BLAS)
            set_target_properties(reclu_recursive PROPERTIES
                Fortran_MODULE_DIRECTORY ${reclu_mod_dir})
            target_include_directories(reclu_recursive
                PUBLIC $<BUILD_INTERFACE:${reclu_mod_dir}>)
            if(RECLU_EXPORT_DGETRF)
                target_compile_definitions(reclu_recursive PRIVATE RECLU_EXPORT_DGETRF=1)
            endif()
        else()
            message(STATUS "BLAS not found; skipping the recursive LU library")
        endif()
    else()
        message(STATUS "No Fortran compiler found; skipping the Fortran library")
        set(RECLU_BUILD_FORTRAN OFF)
    endif()
endif()

# --- Benchmarks --------------------------------------------------------------
if(RECLU_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# --- C++ kernel micro-benchmarks ---------------------------------------------
# Optional Google Benchmark-based sweep of the rank-1 update (DGER) register
# tile. Independent of the Fortran benchmarks above; fetches Google Benchmark.
if(RECLU_BUILD_CXX_BENCH)
    include(FetchContent)

    # Build only Google Benchmark's own library, not its test suite -- the
    # latter pulls in a GoogleTest dependency we do not want to fetch.
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    # Keep Google Benchmark out of this project's `install` set.
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    # Google Benchmark builds itself with -Werror by default; a newer compiler
    # emitting a new warning would then fail our build, so disable it.
    set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googlebenchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.9.5)
    FetchContent_MakeAvailable(googlebenchmark)

    add_executable(bench_kernels benchmarks/bench_kernels.cpp)
    target_link_libraries(bench_kernels PRIVATE benchmark::benchmark)
    # The DGER kernel is header-only (src/dger_neon.hpp); make src/ visible.
    target_include_directories(bench_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    # C++17: Google Benchmark requires >= C++14; nothing here caps the upper end.
    target_compile_features(bench_kernels PRIVATE cxx_std_17)

    # NOTE: optimization/architecture flags are intentionally left to the user
    # (e.g. -DCMAKE_BUILD_TYPE=Release plus CMAKE_CXX_FLAGS / a toolchain file).
    # -march=native is x86-only and rejected by Arm compilers, so it is not set
    # here; on AArch64 NEON is already enabled by the base ABI.
endif()

# --- Tests -------------------------------------------------------------------
if(RECLU_BUILD_TESTS)
    enable_testing()
    add_executable(test_reclu_lu test/test_reclu_lu.cpp)
    target_link_libraries(test_reclu_lu PRIVATE reclu)
    target_compile_features(test_reclu_lu PRIVATE cxx_std_20) # std::span
    add_test(NAME reclu_lu COMMAND test_reclu_lu)

    if(RECLU_BUILD_FORTRAN)
        # The reconstruction-based tests are compiled once against the unblocked
        # kernel and, when the BLAS-backed recursive library is available, a
        # second time against the recursively blocked kernel. The single source
        # serves both via -DRECLU_TEST_RECURSIVE (reclu_rlu shares the reclu_lu
        # calling convention).
        add_executable(test_reclu_fortran test/test_reclu_fortran.F90)
        target_link_libraries(test_reclu_fortran PRIVATE reclu_fortran)
        add_test(NAME reclu_fortran COMMAND test_reclu_fortran)

        if(TARGET reclu_recursive)
            add_executable(test_reclu_fortran_recursive test/test_reclu_fortran.F90)
            target_link_libraries(test_reclu_fortran_recursive PRIVATE reclu_recursive)
            target_compile_definitions(test_reclu_fortran_recursive PRIVATE RECLU_TEST_RECURSIVE=1)
            add_test(NAME reclu_fortran_recursive COMMAND test_reclu_fortran_recursive)
        endif()

        # Systematic size sweep adapted from the upstream Julia test suite
        # (square/rectangular, reconstruction + e_n solve + singular info).
        # Self-contained: no LAPACK link required.
        add_executable(test_reclu_sweep test/test_reclu_sweep.f90)
        target_link_libraries(test_reclu_sweep PRIVATE reclu_fortran)
        add_test(NAME reclu_sweep COMMAND test_reclu_sweep)

        # Pivot-search kernels (benchmarks/find_pivot.F90). Compiled directly so
        # the test does not depend on the optional benchmark build. A BLAS, if
        # present, additionally exercises the reference idamax variant.
        add_executable(test_find_pivot
            test/test_find_pivot.F90
            src/reclu_pivot_kernels.F90)

        if(CMAKE_CXX_COMPILER_ID)
            target_sources(test_find_pivot PRIVATE benchmarks/find_pivot_avx2.cpp)
            target_compile_definitions(test_find_pivot PRIVATE RECLU_BENCH_HAS_AVX2=1)
            include(CheckCXXCompilerFlag)
            check_cxx_compiler_flag("-mavx2" HAS_MAVX2)
            if(HAS_MAVX2)
                set_source_files_properties(benchmarks/find_pivot_avx2.cpp PROPERTIES COMPILE_FLAGS "-mavx2")
            endif()

            # The library's NEON pivot search (src/find_pivot_neon.cpp). Compiled
            # in directly -- like the AVX2 variant -- so the test stays standalone;
            # its vector path is active on AArch64 and falls back to scalar
            # elsewhere (needs no extra arch flag: NEON is the AArch64 base ABI).
            target_sources(test_find_pivot PRIVATE src/find_pivot_neon.cpp)
            target_compile_definitions(test_find_pivot PRIVATE RECLU_BENCH_HAS_NEON=1)
        endif()

        # reclu_pivot_kernels.F90 includes src/find_pivot_chunk.inc.
        target_include_directories(test_find_pivot PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        find_package(BLAS QUIET)
        if(BLAS_FOUND)
            target_link_libraries(test_find_pivot PRIVATE BLAS::BLAS)
            target_compile_definitions(test_find_pivot PRIVATE RECLU_BENCH_HAS_BLAS=1)
        endif()
        add_test(NAME find_pivot COMMAND test_find_pivot)

        # LAPACK-dependent tests: factorisation comparison and solve verification.
        find_package(LAPACK)
        if(LAPACK_FOUND)
            add_executable(test_reclu_fortran_lapack
                test/test_reclu_fortran_lapack.F90)
            target_link_libraries(test_reclu_fortran_lapack PRIVATE
                reclu_fortran ${LAPACK_LIBRARIES})
            add_test(NAME reclu_fortran_lapack COMMAND test_reclu_fortran_lapack)

            # Same comparison suite, run against the recursively blocked kernel.
            # The size sweep reaches well past the recursion threshold, so the
            # blocked path is genuinely exercised here.
            if(TARGET reclu_recursive)
                add_executable(test_reclu_fortran_lapack_recursive
                    test/test_reclu_fortran_lapack.F90)
                target_link_libraries(test_reclu_fortran_lapack_recursive PRIVATE
                    reclu_recursive ${LAPACK_LIBRARIES})
                target_compile_definitions(test_reclu_fortran_lapack_recursive PRIVATE
                    RECLU_TEST_RECURSIVE=1)
                add_test(NAME reclu_fortran_lapack_recursive
                    COMMAND test_reclu_fortran_lapack_recursive)
            endif()

            # Smoke test for the unblocked DGETF2 drop-in (reclu_dgetf2). The
            # single source test_reclu_dropin.F90 is parametrized by the symbol
            # name via RECLU_DROPIN, matching the export option in effect.
            add_executable(test_reclu_dgetf2 test/test_reclu_dropin.F90)
            target_link_libraries(test_reclu_dgetf2 PRIVATE
                reclu_fortran ${LAPACK_LIBRARIES})
            if(RECLU_EXPORT_DGETF2)
                target_compile_definitions(test_reclu_dgetf2 PRIVATE RECLU_DROPIN=dgetf2)
            else()
                target_compile_definitions(test_reclu_dgetf2 PRIVATE RECLU_DROPIN=reclu_dgetf2)
            endif()
            add_test(NAME reclu_dgetf2 COMMAND test_reclu_dgetf2)

            # Smoke test for the blocked DGETRF drop-in (reclu_dgetrf) and the
            # recursively blocked kernel vs LAPACK. Both need the BLAS-backed
            # reclu_recursive target.
            if(TARGET reclu_recursive)
                add_executable(test_reclu_dgetrf test/test_reclu_dropin.F90)
                target_link_libraries(test_reclu_dgetrf PRIVATE
                    reclu_recursive ${LAPACK_LIBRARIES})
                if(RECLU_EXPORT_DGETRF)
                    target_compile_definitions(test_reclu_dgetrf PRIVATE RECLU_DROPIN=dgetrf)
                else()
                    target_compile_definitions(test_reclu_dgetrf PRIVATE RECLU_DROPIN=reclu_dgetrf)
                endif()
                add_test(NAME reclu_dgetrf COMMAND test_reclu_dgetrf)

                add_executable(test_reclu_recursive test/test_reclu_recursive.f90)
                target_link_libraries(test_reclu_recursive PRIVATE
                    reclu_recursive ${LAPACK_LIBRARIES})
                add_test(NAME reclu_recursive COMMAND test_reclu_recursive)
            endif()
        else()
            message(STATUS
                "LAPACK not found; skipping test_reclu_fortran_lapack, "
                "test_reclu_dgetf2, test_reclu_dgetrf")
        endif()
    endif()
endif()
