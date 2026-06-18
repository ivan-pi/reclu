cmake_minimum_required(VERSION 3.15)

# bench_dger: rank-1 update kernel comparison. reclu_rank1_update_kernels is
# part of the reclu library; link it rather than recompiling the source.
add_executable(bench_dger bench_dger.F90)
target_link_libraries(bench_dger PRIVATE reclu)
# dger_c is always present (part of reclu); BLAS is a mandatory reclu dep.
target_compile_definitions(bench_dger PRIVATE RECLU_BENCH_HAS_BLAS=1 RECLU_BENCH_HAS_DGER_C=1)

# bench_lu: LU timing sweep. reclu_fortran and reclu_recursive are merged into
# the reclu library; the reclu_recursive Fortran module is always available.
add_executable(bench_lu bench_lu.F90)
target_link_libraries(bench_lu PRIVATE reclu)
target_compile_definitions(bench_lu PRIVATE RECLU_BENCH_HAS_RECURSIVE=1)

if(LAPACK_FOUND)
    target_link_libraries(bench_lu PRIVATE ${LAPACK_LIBRARIES})
    target_compile_definitions(bench_lu PRIVATE RECLU_BENCH_HAS_LAPACK=1)
endif()

# bench_idamax / bench_idamax_tri: pivot-search kernel timing.
# reclu_pivot_kernels is in the reclu library. find_pivot_avx2.cpp is compiled
# directly so the benchmark stays self-contained; its SIMD path activates when
# __AVX2__ is defined (i.e. the user passes -mavx2 / -march=native via
# CMAKE_CXX_FLAGS). Architecture detection and automatic flag injection are
# intentionally omitted -- see the top-level CMakeLists for rationale.
add_executable(bench_idamax bench_idamax.F90 find_pivot_avx2.cpp)
target_link_libraries(bench_idamax PRIVATE reclu)
target_include_directories(bench_idamax PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(bench_idamax PRIVATE RECLU_BENCH_HAS_BLAS=1)

add_executable(bench_idamax_tri bench_idamax_tri.F90 find_pivot_avx2.cpp)
target_link_libraries(bench_idamax_tri PRIVATE reclu)
target_include_directories(bench_idamax_tri PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(bench_idamax_tri PRIVATE RECLU_BENCH_HAS_BLAS=1)
