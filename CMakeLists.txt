cmake_minimum_required(VERSION 3.15)

project(reclu
    VERSION 0.1.0
    DESCRIPTION "Recursive LU factorization"
    LANGUAGES CXX)

option(RECLU_BUILD_TESTS "Build the reclu test suite" ON)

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

# --- Tests -------------------------------------------------------------------
if(RECLU_BUILD_TESTS)
    enable_testing()
    add_executable(test_reclu_lu test/test_reclu_lu.cpp)
    target_link_libraries(test_reclu_lu PRIVATE reclu)
    target_compile_features(test_reclu_lu PRIVATE cxx_std_20) # std::span
    add_test(NAME reclu_lu COMMAND test_reclu_lu)
endif()
