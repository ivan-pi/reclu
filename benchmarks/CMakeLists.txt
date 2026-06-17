cmake_minimum_required(VERSION 3.15)

# Can be built standalone: cmake -S benchmarks -B build/benchmarks
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(reclu_benchmarks LANGUAGES Fortran)
endif()

enable_language(Fortran)

add_executable(rank1_update rank1_update.f90)
set_source_files_properties(rank1_update.f90 PROPERTIES Fortran_PREPROCESS ON)

# Optional BLAS reference kernel
find_package(BLAS QUIET)
if(BLAS_FOUND)
    target_link_libraries(rank1_update PRIVATE BLAS::BLAS)
    target_compile_definitions(rank1_update PRIVATE RECLU_BENCH_HAS_BLAS=1)
else()
    message(STATUS "rank1_update: BLAS not found, skipping DGER reference")
endif()

# Optional C/NEON kernel: requires a C++ compiler; falls back to scalar on
# non-NEON targets via the column-saxpy remainder loop.
if(NOT CMAKE_CXX_COMPILER_ID)
    include(CheckLanguage)
    check_language(CXX)
    if(CMAKE_CXX_COMPILER)
        enable_language(CXX)
    endif()
endif()
if(CMAKE_CXX_COMPILER_ID)
    target_sources(rank1_update PRIVATE dger_neon.cpp)
    target_compile_definitions(rank1_update PRIVATE RECLU_BENCH_HAS_DGER_C=1)
    message(STATUS "rank1_update: including C/NEON kernel (dger_c)")
else()
    message(STATUS "rank1_update: no C++ compiler, skipping C/NEON kernel")
endif()
