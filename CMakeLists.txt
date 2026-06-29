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
    "Rank-1 trailing-update kernel for the unblocked LU (dger_c, dger_blas, dger_dc, dger_nested, dger_col, dger_forall)")

# Use the architecture-opaque C dger_c kernel (AVX2/NEON/scalar, selected in
# dger.hpp) for the *C++* LU trailing-submatrix update, in place of the
# #pragma omp simd loop in generic_lu.cpp. Turn OFF -- together with
# RECLU_USE_ISPC / RECLU_USE_VECTORCLASS -- to compile in no SIMD-intrinsic
# update path at all.
option(RECLU_USE_DGER_C "Use the C dger_c kernel (AVX2/NEON/scalar) in the C++ LU trailing update (otherwise the scalar baseline)" ON)

# Experimental: replace the C++ `update_trailing` kernel with the Intel ISPC
# kernel in experiments/ispc/update_ispc.ispc. See that folder's README.
option(RECLU_USE_ISPC "Use the experimental ISPC update kernels" OFF)
set(RECLU_ISPC_TARGET "avx2-i64x4" CACHE STRING
    "ISPC --target ISA used when RECLU_USE_ISPC is ON")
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
# Fortran rank-1 trailing-update kernel (see RECLU_RANK1_KERNEL above).
target_compile_definitions(reclu PRIVATE RECLU_RANK1_UPDATE=${RECLU_RANK1_KERNEL})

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
    add_subdirectory(experiments/vectorclass)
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

# --- Tests -------------------------------------------------------------------
# Helper: register a single Fortran test executable that links the reclu
# library, wiring up the source, optional preprocessor definitions and extra
# libraries in one call. The target is named test_<name> and the CTest case is
# registered under <name>.
#
# reclu is a single static archive that bundles the C++ kernels alongside the
# Fortran layers. Because C++ has a higher linker-language preference than
# Fortran -- and that preference propagates from a linked archive -- CMake would
# otherwise pick the *C++* compiler to link these pure-Fortran programs. On
# Linux/GCC the C++ driver happens to pull in the Fortran runtime, but with other
# compilers and on Windows that mixed C++-driver / Fortran-runtime link breaks
# (the reported "linker language" errors). Forcing LINKER_LANGUAGE to Fortran
# makes the Fortran compiler drive the link, giving the Fortran main program its
# correct runtime and startup; CMake then adds the C++ implicit link libraries
# (libstdc++/libc++) automatically so the bundled C++ objects still resolve.
function(reclu_add_fortran_test name)
    cmake_parse_arguments(ARG "" "SOURCE" "DEFINITIONS;LIBRARIES" ${ARGN})
    add_executable(test_${name} ${ARG_SOURCE})
    target_link_libraries(test_${name} PRIVATE reclu ${ARG_LIBRARIES})
    if(ARG_DEFINITIONS)
        target_compile_definitions(test_${name} PRIVATE ${ARG_DEFINITIONS})
    endif()
    set_target_properties(test_${name} PROPERTIES LINKER_LANGUAGE Fortran)
    add_test(NAME ${name} COMMAND test_${name})
endfunction()

if(RECLU_BUILD_TESTS)
    enable_testing()

    # The lone C++ test links reclu directly; its linker language is already C++.
    add_executable(test_reclu_lu test/test_reclu_lu.cpp)
    target_link_libraries(test_reclu_lu PRIVATE reclu)
    target_compile_features(test_reclu_lu PRIVATE cxx_std_20)
    add_test(NAME reclu_lu COMMAND test_reclu_lu)

    # Fortran tests that need only the reclu library. Each entry is
    # "name|source|definitions" (definitions optional).
    #   reclu_fortran           - unblocked Fortran kernel
    #   reclu_fortran_recursive - recursively blocked kernel (same source, symbol)
    #   reclu_sweep             - square/rectangular size sweep
    #   find_pivot              - pivot-search helper
    #   rank1_update            - all rank-1 update kernels agree (BLAS DGER via reclu)
    #   permutation             - row-interchange helpers (apply_perm / laswp)
    set(_reclu_fortran_tests
        "reclu_fortran|test_reclu_fortran.F90|"
        "reclu_fortran_recursive|test_reclu_fortran.F90|RECLU_TEST_RECURSIVE=1"
        "reclu_sweep|test_reclu_sweep.f90|"
        "find_pivot|test_find_pivot.F90|"
        "rank1_update|test_rank1_update.F90|"
        "permutation|test_permutation.f90|")

    foreach(_entry IN LISTS _reclu_fortran_tests)
        string(REPLACE "|" ";" _fields "${_entry}")
        list(GET _fields 0 _name)
        list(GET _fields 1 _src)
        list(GET _fields 2 _defs)
        reclu_add_fortran_test(${_name}
            SOURCE test/${_src}
            DEFINITIONS ${_defs})
    endforeach()

    if(LAPACK_FOUND)
        # The DGETF2/DGETRF drop-in smoke tests share one source and are selected
        # by the RECLU_DROPIN symbol, which tracks RECLU_EXPORT_LAPACK_SYMBOLS.
        if(RECLU_EXPORT_LAPACK_SYMBOLS)
            set(_dgetf2_sym dgetf2)
            set(_dgetrf_sym dgetrf)
        else()
            set(_dgetf2_sym reclu_dgetf2)
            set(_dgetrf_sym reclu_dgetrf)
        endif()

        # LAPACK-backed Fortran tests; entries are "name|source|definitions".
        #   reclu_fortran_lapack[_recursive] - factorisation + solve vs LAPACK
        #   reclu_dgetf2 / reclu_dgetrf      - drop-in smoke tests (shared source)
        #   reclu_recursive                  - recursively blocked kernel vs LAPACK
        #   reclu_relapack                   - ReLAPACK-style recursive kernel vs LAPACK
        set(_reclu_lapack_tests
            "reclu_fortran_lapack|test_reclu_fortran_lapack.F90|"
            "reclu_fortran_lapack_recursive|test_reclu_fortran_lapack.F90|RECLU_TEST_RECURSIVE=1"
            "reclu_dgetf2|test_reclu_dropin.F90|RECLU_DROPIN=${_dgetf2_sym}"
            "reclu_dgetrf|test_reclu_dropin.F90|RECLU_DROPIN=${_dgetrf_sym}"
            "reclu_recursive|test_reclu_recursive.f90|"
            "reclu_relapack|test_reclu_relapack.f90|")

        foreach(_entry IN LISTS _reclu_lapack_tests)
            string(REPLACE "|" ";" _fields "${_entry}")
            list(GET _fields 0 _name)
            list(GET _fields 1 _src)
            list(GET _fields 2 _defs)
            reclu_add_fortran_test(${_name}
                SOURCE test/${_src}
                DEFINITIONS ${_defs}
                LIBRARIES ${LAPACK_LIBRARIES})
        endforeach()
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
