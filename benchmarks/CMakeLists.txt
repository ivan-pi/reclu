cmake_minimum_required(VERSION 3.15)

# Can be built standalone: cmake -S benchmarks -B build/benchmarks
if(NOT DEFINED PROJECT_NAME)
    project(reclu_benchmarks LANGUAGES Fortran)
endif()

enable_language(Fortran)

find_package(BLAS REQUIRED)

add_executable(rank1_update rank1_update.f90)
target_link_libraries(rank1_update PRIVATE BLAS::BLAS)
