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

# These three share the size-range parser via a Fortran `include` of
# bench_range.inc; make the benchmarks source dir part of the include search
# path so it is found regardless of the build directory layout.
foreach(_t bench_dger bench_idamax bench_idamax_tri)
    target_include_directories(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()

# --- C++ kernel micro-benchmarks (fetches Google Benchmark; requires internet)
if(RECLU_BUILD_CXX_BENCH)
    include(FetchContent)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_WERROR  OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googlebenchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.9.5)
    FetchContent_MakeAvailable(googlebenchmark)

    add_executable(bench_kernels bench_kernels.cpp)
    target_link_libraries(bench_kernels PRIVATE benchmark::benchmark)
    target_include_directories(bench_kernels PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_features(bench_kernels PRIVATE cxx_std_17)
endif()
