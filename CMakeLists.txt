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

# Compile-time selection of the rank-1 trailing-update kernel for the *Fortran*
# unblocked LU (reclu_lu). The named procedure comes from
# src/rank1_update_kernels.inc (also exposed via the reclu_rank1_update_kernels
# module and timed by bench_dger); it is textually included into reclu_lu so the
# choice is inlined rather than dispatched. Valid names:
#   dger_c      C SIMD kernel (AVX2/NEON/scalar, dger.hpp)   [default]
#   dger_blas   reference BLAS DGER
#   dger_dc     do concurrent loops
#   dger_nested classic nested loops
#   dger_col    column-wise array syntax
#   dger_forall forall
set(RECLU_RANK1_KERNEL "dger_c" CACHE STRING
    "Rank-1 trailing-update kernel for the unblocked LU (dger_c, dger_blas, dger_dc, dger_nested, dger_col, dger_forall; dger_ispc requires RECLU_USE_ISPC)")

# Compile-time selection of ltri_solve's direct (base-case) kernel in
# src/reclu_blas.F90. Both variants are timed by bench_ltri_solve. Valid names:
#   ltri_solve_rank1  right-looking rank-1 eliminations               [default]
#   ltri_solve_dot    left-looking dot-product form (register accumulation,
#                     one store per element, TriangularSolve.jl-style)
set(RECLU_LTRI_KERNEL "ltri_solve_rank1" CACHE STRING
    "Direct base-case kernel for ltri_solve (ltri_solve_rank1, ltri_solve_dot)")

# Triangle order at/above which ltri_solve delegates to vendor DTRSM instead of
# recursing (0 disables; read the machine-specific crossover off bench_ltri_solve
# -- the size where the dtrsm row overtakes ltri_solve).
set(RECLU_LTRI_XOVER "0" CACHE STRING
    "Order at/above which ltri_solve calls vendor DTRSM (0 = never)")

# Block-row width for the iterative blocked solve ltri_solve_blk (the libflame
# blk_var1 alternative to the recursive ltri_solve); tuned via bench_ltri_solve.
set(RECLU_LTRI_BLK "16" CACHE STRING
    "Block-row width for the iterative blocked ltri_solve_blk")

# Use the architecture-opaque C dger_c kernel (AVX2/NEON/scalar, selected in
# dger.hpp) for the *C++* LU trailing-submatrix update, in place of the
# #pragma omp simd loop in generic_lu.cpp. Turn OFF -- together with
# RECLU_USE_ISPC / RECLU_USE_VECTORCLASS -- to compile in no SIMD-intrinsic
# update path at all.
option(RECLU_USE_DGER_C "Use the C dger_c kernel (AVX2/NEON/scalar) in the C++ LU trailing update (otherwise the scalar baseline)" ON)

# Experimental: replace the C++ `update_trailing` kernel with the Intel ISPC
# kernel in experiments/ispc/update_ispc.ispc. See that folder's README.
option(RECLU_USE_ISPC "Use the experimental ISPC update kernels" OFF)
# The ISPC --target ISA is left to ispc's autodetection (the most capable ISA
# the build host supports). To pin it, pass --target through the standard
# CMAKE_ISPC_FLAGS, e.g. -DCMAKE_ISPC_FLAGS="--target=avx512skx-i64x8".
set(RECLU_ISPC_JBS "4" CACHE STRING
    "Column block width (JBS) for the blocked ISPC update kernel")

# Experimental: replace the C++ `update_trailing` kernel with the kernel in
# experiments/vectorclass/update_vc.cpp, written with Agner Fog's Vector Class
# Library (VCL). x86-64 only. The supporting build logic and its tuning cache
# variables live in experiments/vectorclass/CMakeLists.txt, pulled in below only
# when this option is ON. See that folder's README.
option(RECLU_USE_VECTORCLASS "Use the experimental VCL (vector class) update kernel" OFF)

# BLAS is a mandatory dependency (required by the recursive LU kernel).
find_package(BLAS REQUIRED)

# --- Library -----------------------------------------------------------------
# Single target combining the C++ kernels and both Fortran layers (unblocked
# panel and recursively blocked driver). Architecture-specific SIMD paths
# (AVX2, NEON) activate via the compiler's own predefined macros
# (__AVX2__/__FMA__, __ARM_NEON), falling back to a portable scalar path
# otherwise; pass architecture flags through CMAKE_CXX_FLAGS /
# CMAKE_Fortran_FLAGS (e.g. -march=native) rather than relying on CMake feature
# detection.
add_library(reclu
    src/generic_lu.cpp
    src/dger.cpp
    src/find_pivot.cpp
    src/reclu.F90
    src/reclu_dgetf2.F90
    src/reclu_pivot_kernels.F90
    src/reclu_rank1_update_kernels.F90
    src/reclu_blas.F90
    src/reclu_recursive.F90
    src/reclu_relapack.F90
    src/reclu_dgetrf.F90)
add_library(reclu::reclu ALIAS reclu)

target_include_directories(reclu PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

# C++17 is required for the `if constexpr` tail-handling switch in
# src/dger_avx2.hpp (the vec_rem template flag).
target_compile_features(reclu PUBLIC cxx_std_17)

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
if(RECLU_USE_DGER_C)
    target_compile_definitions(reclu PRIVATE RECLU_USE_DGER_C=1)
endif()
# The dger_ispc kernel is external and only compiled/linked in when
# RECLU_USE_ISPC is ON, so reject that combination up front rather than failing
# at link time.
if(RECLU_RANK1_KERNEL STREQUAL "dger_ispc" AND NOT RECLU_USE_ISPC)
    message(FATAL_ERROR
        "RECLU_RANK1_KERNEL=dger_ispc requires RECLU_USE_ISPC=ON "
        "(the dger_ispc kernel is only built with the ISPC kernels).")
endif()
# Kernel/tuning selections forwarded to the Fortran preprocessor (see the
# option definitions above for what each controls).
target_compile_definitions(reclu PRIVATE
    RECLU_RANK1_UPDATE=${RECLU_RANK1_KERNEL}
    RECLU_LTRI_KERNEL=${RECLU_LTRI_KERNEL}
    RECLU_LTRI_XOVER=${RECLU_LTRI_XOVER}
    RECLU_LTRI_BLK=${RECLU_LTRI_BLK})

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
    # No ISPC_INSTRUCTION_SETS: let ispc pick the most capable target for the
    # host (override with -DCMAKE_ISPC_FLAGS="--target=...").
    target_compile_options(reclu PRIVATE
        $<$<COMPILE_LANGUAGE:ISPC>:-O3>
        $<$<COMPILE_LANGUAGE:ISPC>:-DRECLU_ISPC_JBS=${RECLU_ISPC_JBS}>)
    message(STATUS "reclu: using experimental ISPC update kernels "
                   "(${CMAKE_ISPC_COMPILER}, JBS=${RECLU_ISPC_JBS})")
endif()

# --- Experimental VCL (vector class) kernel ----------------------------------
if(RECLU_USE_VECTORCLASS)
    add_subdirectory(experiments/vectorclass)
endif()

# --- LAPACK (optional) -------------------------------------------------------
# When RECLU_HAS_LAPACK is ON, reclu_relapack uses vendor LAPACK's DLASWP for
# the row interchange (otherwise reclu's own apply_perm, and no LAPACK is
# needed). It defaults to whether a LAPACK was found. When ON, link it to the
# reclu library so DLASWP resolves for shared-library builds.
find_package(LAPACK)
if(LAPACK_FOUND)
    message(STATUS "LAPACK found: ${LAPACK_LIBRARIES}")
endif()
option(RECLU_HAS_LAPACK
    "reclu_relapack uses vendor LAPACK DLASWP (else reclu's apply_perm)"
    ${LAPACK_FOUND})
if(RECLU_HAS_LAPACK)
    if(NOT LAPACK_FOUND)
        message(FATAL_ERROR "RECLU_HAS_LAPACK is ON but no LAPACK was found")
    endif()
    target_compile_definitions(reclu PRIVATE RECLU_HAS_LAPACK=1)
    target_link_libraries(reclu PUBLIC ${LAPACK_LIBRARIES})
    # When reclu also exports the bare-name dgetf2/dgetrf drop-ins, both they
    # and the vendor's like-named routines are now on the link line; which one
    # an external caller binds is link-order dependent. DLASWP itself is
    # unaffected (reclu defines no dlaswp).
    if(RECLU_EXPORT_LAPACK_SYMBOLS)
        message(WARNING "RECLU_HAS_LAPACK with RECLU_EXPORT_LAPACK_SYMBOLS: "
            "reclu's dgetf2/dgetrf and the vendor LAPACK's coexist on the link "
            "line; symbol resolution is link-order dependent.")
    endif()
endif()

# --- Benchmarks --------------------------------------------------------------
if(RECLU_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# --- Tests -------------------------------------------------------------------
if(RECLU_BUILD_TESTS)
    enable_testing()

    add_executable(test_reclu_lu test/cxx/test_reclu_lu.cpp)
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

    # Rank-1 trailing-update kernels: every kernel must agree on the in-place
    # update, including the strided (incy /= 1) and sub-block (lda > m) cases the
    # LU panel actually exercises. BLAS DGER comes transitively via reclu.
    add_executable(test_rank1_update test/test_rank1_update.F90)
    target_link_libraries(test_rank1_update PRIVATE reclu)
    # When the library carries the experimental ISPC kernel, expose its Fortran
    # symbol (dger_ispc_) so the test checks it on the same strided/sub-block and
    # degenerate-extent cases as the shipped kernels.
    if(RECLU_USE_ISPC)
        target_compile_definitions(test_rank1_update PRIVATE RECLU_USE_ISPC)
    endif()
    add_test(NAME rank1_update COMMAND test_rank1_update)

    # Row-interchange helpers (apply_perm / laswp).
    add_executable(test_permutation test/test_permutation.f90)
    target_link_libraries(test_permutation PRIVATE reclu)
    add_test(NAME permutation COMMAND test_permutation)

    # Specialized unit-lower triangular solve (ltri_solve vs reference substitution).
    add_executable(test_ltri_solve test/test_ltri_solve.f90)
    target_link_libraries(test_ltri_solve PRIVATE reclu)
    add_test(NAME ltri_solve COMMAND test_ltri_solve)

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

# --- Install -----------------------------------------------------------------
# Installs the reclu library, the public C header, the generated Fortran .mod
# files, and a CMake package config so downstream projects can consume reclu
# with find_package(reclu) and link against reclu::reclu.
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS reclu
    EXPORT reclu-targets
    ARCHIVE  DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY  DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME  DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(FILES include/reclu.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# Fortran module (.mod) files needed by downstream `use reclu`, etc.
install(DIRECTORY ${reclu_mod_dir}/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.mod")

set(reclu_install_cmakedir ${CMAKE_INSTALL_LIBDIR}/cmake/reclu)

install(EXPORT reclu-targets
    FILE reclu-targets.cmake
    NAMESPACE reclu::
    DESTINATION ${reclu_install_cmakedir})

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/reclu-config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/reclu-config.cmake
    INSTALL_DESTINATION ${reclu_install_cmakedir})

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/reclu-config-version.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/reclu-config.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/reclu-config-version.cmake
    DESTINATION ${reclu_install_cmakedir})
