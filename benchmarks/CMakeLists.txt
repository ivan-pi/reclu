cmake_minimum_required(VERSION 3.15)

# Can be built standalone: cmake -S benchmarks -B build/benchmarks
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(reclu_benchmarks LANGUAGES Fortran)
endif()

enable_language(Fortran)

add_executable(rank1_update rank1_update.f90)
set_source_files_properties(rank1_update.f90 PROPERTIES Fortran_PREPROCESS ON)

find_package(BLAS QUIET)
if(BLAS_FOUND)
    target_link_libraries(rank1_update PRIVATE BLAS::BLAS)
    target_compile_definitions(rank1_update PRIVATE RECLU_BENCH_HAS_BLAS=1)
else()
    message(STATUS "BLAS not found; building rank1_update without the external BLAS DGER path")
endif()
