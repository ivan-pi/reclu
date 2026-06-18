cmake_minimum_required(VERSION 3.15)

enable_language(Fortran)

add_executable(bench_dger ../src/reclu_rank1_update_kernels.F90 bench_dger.F90)
target_link_libraries(bench_dger PRIVATE reclu)
add_executable(bench_lu bench_lu.F90)
target_link_libraries(bench_lu PRIVATE reclu_fortran)

# Include the recursively blocked kernel in the LU sweep when its BLAS-backed
# library was built (see the top-level CMakeLists).
if(TARGET reclu_recursive)
    target_link_libraries(bench_lu PRIVATE reclu_recursive)
    target_compile_definitions(bench_lu PRIVATE RECLU_BENCH_HAS_RECURSIVE=1)
endif()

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
    target_compile_definitions(bench_dger PRIVATE RECLU_BENCH_HAS_DGER_C=1)
    message(STATUS "bench_dger: dger_c available (via reclu library)")
else()
    message(STATUS "bench_dger: no C++ compiler, dger_c not available")
endif()

# Pivot search: maxloc(abs(a)), i.e. the BLAS IDAMAX operation. The kernels
# live in the reusable find_pivot module; bench_idamax times them and
# test/test_find_pivot (in the main test suite) pins their correctness.
add_executable(bench_idamax bench_idamax.F90 ../src/reclu_pivot_kernels.F90)
# reclu_pivot_kernels.F90 pulls in find_pivot_chunk.inc from src/.
target_include_directories(bench_idamax PRIVATE ${CMAKE_SOURCE_DIR}/src)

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

    # The library's NEON pivot search. Compiled in directly (like the AVX2
    # variant) so the benchmark stays self-contained; its vector path is active
    # on AArch64 and falls back to scalar elsewhere, needing no extra arch flag.
    target_sources(bench_idamax PRIVATE ../src/find_pivot_neon.cpp)
    target_compile_definitions(bench_idamax PRIVATE RECLU_BENCH_HAS_NEON=1)
    message(STATUS "bench_idamax: including C++ NEON kernel (find_pivot_neon)")
else()
    message(STATUS "bench_idamax: no C++ compiler, skipping C++ AVX2/NEON kernels")
endif()

# Triangular variant of bench_idamax: sweeps the pivot search over the whole
# lower triangle of a square matrix (the pivot pass of a right-looking LU)
# rather than over a single fixed-length panel. Reuses the same kernels.
add_executable(bench_idamax_tri bench_idamax_tri.F90 ../src/reclu_pivot_kernels.F90)
target_include_directories(bench_idamax_tri PRIVATE ${CMAKE_SOURCE_DIR}/src)

if(BLAS_FOUND)
    target_link_libraries(bench_idamax_tri PRIVATE BLAS::BLAS)
    target_compile_definitions(bench_idamax_tri PRIVATE RECLU_BENCH_HAS_BLAS=1)
endif()

if(CMAKE_CXX_COMPILER_ID)
    target_sources(bench_idamax_tri PRIVATE find_pivot_avx2.cpp)
    target_compile_definitions(bench_idamax_tri PRIVATE RECLU_BENCH_HAS_AVX2=1)
    if(HAS_MAVX2)
        set_source_files_properties(find_pivot_avx2.cpp PROPERTIES COMPILE_FLAGS "-mavx2")
    endif()
endif()

find_package(LAPACK)
if(LAPACK_FOUND)
    target_link_libraries(bench_lu PRIVATE ${LAPACK_LIBRARIES})
    target_compile_definitions(bench_lu PRIVATE RECLU_BENCH_HAS_LAPACK=1)
endif()
