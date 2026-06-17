cmake_minimum_required(VERSION 3.15)

project(reclu
    VERSION 0.1.0
    DESCRIPTION "Recursive LU factorization"
    LANGUAGES CXX)

option(RECLU_BUILD_TESTS "Build the reclu test suite" ON)

# Experimental: replace the C++ `update_trailing` kernel with the Intel ISPC
# kernel in experiments/ispc/update_ispc.ispc. See that folder's README.
option(RECLU_USE_ISPC "Use the experimental ISPC update kernels" OFF)
set(RECLU_ISPC_TARGET "avx2-i64x4" CACHE STRING
    "ISPC --target ISA used when RECLU_USE_ISPC is ON")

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
# Compile experiments/ispc/update_ispc.ispc to an object file and link it into
# the library, defining RECLU_USE_ISPC so generic_lu.cpp dispatches to it. The
# ispc invocation mirrors the original `ispc -O3 --target=avx2-i64x4` recipe.
if(RECLU_USE_ISPC)
    find_program(ISPC_EXECUTABLE ispc REQUIRED)

    set(_reclu_ispc_src ${CMAKE_CURRENT_SOURCE_DIR}/experiments/ispc/update_ispc.ispc)
    set(_reclu_ispc_obj ${CMAKE_CURRENT_BINARY_DIR}/update_ispc${CMAKE_CXX_OUTPUT_EXTENSION})

    add_custom_command(
        OUTPUT ${_reclu_ispc_obj}
        COMMAND ${ISPC_EXECUTABLE} -O3 --target=${RECLU_ISPC_TARGET}
                -o ${_reclu_ispc_obj} ${_reclu_ispc_src}
        DEPENDS ${_reclu_ispc_src}
        VERBATIM
        COMMENT "Compiling ISPC kernels (--target=${RECLU_ISPC_TARGET})")

    # Tell CMake this is a prebuilt object, not something it should compile.
    set_source_files_properties(${_reclu_ispc_obj} PROPERTIES
        EXTERNAL_OBJECT TRUE
        GENERATED TRUE)

    target_sources(reclu PRIVATE ${_reclu_ispc_obj})
    target_compile_definitions(reclu PRIVATE RECLU_USE_ISPC)

    message(STATUS "reclu: using experimental ISPC update kernels "
                   "(${ISPC_EXECUTABLE}, --target=${RECLU_ISPC_TARGET})")
endif()

# --- Tests -------------------------------------------------------------------
if(RECLU_BUILD_TESTS)
    enable_testing()
    add_executable(test_reclu_lu test/test_reclu_lu.cpp)
    target_link_libraries(test_reclu_lu PRIVATE reclu)
    target_compile_features(test_reclu_lu PRIVATE cxx_std_20) # std::span
    add_test(NAME reclu_lu COMMAND test_reclu_lu)
endif()
