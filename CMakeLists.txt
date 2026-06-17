cmake_minimum_required(VERSION 3.15)

project(reclu
    VERSION 0.1.0
    DESCRIPTION "Recursive LU factorization"
    LANGUAGES CXX)

option(RECLU_BUILD_TESTS "Build the reclu test suite" ON)
option(RECLU_BUILD_BENCHMARKS "Build the standalone Fortran micro-benchmarks" OFF)

# Experimental: replace the C++ `update_trailing` kernel with the Intel ISPC
# kernel in experiments/ispc/update_ispc.ispc. See that folder's README.
option(RECLU_USE_ISPC "Use the experimental ISPC update kernels" OFF)
set(RECLU_ISPC_TARGET "avx2-i64x4" CACHE STRING
    "ISPC --target ISA used when RECLU_USE_ISPC is ON")
set(RECLU_ISPC_JBS "4" CACHE STRING
    "Column block width (JBS) for the blocked ISPC update kernel")

# --- Library -----------------------------------------------------------------
add_library(reclu src/generic_lu.cpp)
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

# --- Benchmarks --------------------------------------------------------------
if(RECLU_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# --- Tests -------------------------------------------------------------------
if(RECLU_BUILD_TESTS)
    enable_testing()
    add_executable(test_reclu_lu test/test_reclu_lu.cpp)
    target_link_libraries(test_reclu_lu PRIVATE reclu)
    target_compile_features(test_reclu_lu PRIVATE cxx_std_20) # std::span
    add_test(NAME reclu_lu COMMAND test_reclu_lu)
endif()
