cmake_minimum_required(VERSION 3.15)

enable_language(Fortran)

add_executable(bench_dger rank1_update_kernels.F90 bench_dger.F90)
add_executable(bench_lu bench_lu.F90 reclu_cxx_binding.F90)
target_link_libraries(bench_lu PRIVATE reclu_fortran reclu)
target_compile_definitions(bench_lu PRIVATE RECLU_BENCH_HAS_CPP=1)

find_package(BLAS)
if(BLAS_FOUND)
    target_link_libraries(bench_dger PRIVATE BLAS::BLAS)
    target_compile_definitions(bench_dger PRIVATE RECLU_BENCH_HAS_BLAS=1)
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
    target_sources(bench_dger PRIVATE dger_neon.cpp)
    target_compile_definitions(bench_dger PRIVATE RECLU_BENCH_HAS_DGER_C=1)
    message(STATUS "bench_dger: including C/NEON kernel (dger_c)")
else()
    message(STATUS "bench_dger: no C++ compiler, skipping C/NEON kernel")
endif()

# Pivot search: maxloc(abs(a)), i.e. the BLAS IDAMAX operation. The kernels
# live in the reusable find_pivot module; bench_idamax times them and
# test/test_find_pivot (in the main test suite) pins their correctness.
add_executable(bench_idamax bench_idamax.F90 find_pivot.F90)
# find_pivot.F90 pulls in find_pivot_chunk.inc from this directory.
target_include_directories(bench_idamax PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(BLAS_FOUND)
    target_link_libraries(bench_idamax PRIVATE BLAS::BLAS)
    target_compile_definitions(bench_idamax PRIVATE RECLU_BENCH_HAS_BLAS=1)
endif()

if(CMAKE_CXX_COMPILER_ID)
    target_sources(bench_idamax PRIVATE find_pivot_avx2.cpp)
    target_compile_definitions(bench_idamax PRIVATE RECLU_BENCH_HAS_AVX2=1)

    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" HAS_MAVX2)
    if(HAS_MAVX2)
        set_source_files_properties(find_pivot_avx2.cpp PROPERTIES COMPILE_FLAGS "-mavx2")
    endif()
    message(STATUS "bench_idamax: including C++ AVX2 kernel (find_pivot_avx2)")
else()
    message(STATUS "bench_idamax: no C++ compiler, skipping C++ AVX2 kernel")
endif()

find_package(LAPACK)
if(LAPACK_FOUND)
    target_link_libraries(bench_lu PRIVATE ${LAPACK_LIBRARIES})
    target_compile_definitions(bench_lu PRIVATE RECLU_BENCH_HAS_LAPACK=1)
endif()
