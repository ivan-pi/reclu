cmake_minimum_required(VERSION 3.15)

add_executable(bench_dger bench_dger.F90)
target_link_libraries(bench_dger PRIVATE reclu)

add_executable(bench_lu bench_lu.F90)
target_link_libraries(bench_lu PRIVATE reclu)

if(LAPACK_FOUND)
    target_link_libraries(bench_lu PRIVATE ${LAPACK_LIBRARIES})
    target_compile_definitions(bench_lu PRIVATE RECLU_BENCH_HAS_LAPACK=1)
endif()

add_executable(bench_crossover bench_crossover.F90)
target_link_libraries(bench_crossover PRIVATE reclu)

if(LAPACK_FOUND)
    target_link_libraries(bench_crossover PRIVATE ${LAPACK_LIBRARIES})
    target_compile_definitions(bench_crossover PRIVATE RECLU_BENCH_HAS_LAPACK=1)
endif()

add_executable(bench_idamax bench_idamax.F90)
target_link_libraries(bench_idamax PRIVATE reclu)

add_executable(bench_idamax_tri bench_idamax_tri.F90)
target_link_libraries(bench_idamax_tri PRIVATE reclu)
