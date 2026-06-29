cmake_minimum_required(VERSION 3.15)

# Shared benchmark helpers (command-line size-range parsing), built once as an
# object library and consumed by the kernel micro-benchmark drivers below. Its
# .mod is emitted to a dedicated directory exposed on the INTERFACE include
# path, mirroring how the main reclu library publishes its modules.
add_library(reclu_benchmark_utils OBJECT reclu_benchmark_utils.F90)
set(bench_mod_dir ${CMAKE_CURRENT_BINARY_DIR}/bench_mod)
set_target_properties(reclu_benchmark_utils PROPERTIES
    Fortran_MODULE_DIRECTORY ${bench_mod_dir})
target_include_directories(reclu_benchmark_utils
    PUBLIC $<BUILD_INTERFACE:${bench_mod_dir}>)

# Fortran micro-benchmark drivers. Each links the reclu library and the shared
# size-range parser object library (which pulls in its objects and module
# include path). reclu bundles C++ objects into the same archive, so -- exactly
# as for the tests -- CMake would otherwise link these pure-Fortran programs with
# the C++ compiler, which breaks on some compilers and on Windows. Forcing
# LINKER_LANGUAGE to Fortran makes the Fortran compiler drive the link; CMake
# adds the C++ implicit link libraries automatically. See the note in the
# top-level CMakeLists.txt.
set(_reclu_fortran_benchmarks
    bench_dger bench_lu bench_crossover bench_idamax bench_idamax_tri)

foreach(_b IN LISTS _reclu_fortran_benchmarks)
    add_executable(${_b} ${_b}.F90)
    target_link_libraries(${_b} PRIVATE reclu reclu_benchmark_utils)
    set_target_properties(${_b} PROPERTIES LINKER_LANGUAGE Fortran)
endforeach()

# bench_lu and bench_crossover additionally compare against LAPACK when present.
if(LAPACK_FOUND)
    foreach(_b bench_lu bench_crossover)
        target_link_libraries(${_b} PRIVATE ${LAPACK_LIBRARIES})
        target_compile_definitions(${_b} PRIVATE RECLU_BENCH_HAS_LAPACK=1)
    endforeach()
endif()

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

    # Baseline the kernels against reference BLAS DGER (raw Fortran interface,
    # no cblas). BLAS is a mandatory project dependency, so the target exists.
    target_link_libraries(bench_kernels PRIVATE BLAS::BLAS)
    target_compile_definitions(bench_kernels PRIVATE RECLU_BENCH_HAS_BLAS=1)

    # Pivot-search (IDAMAX) micro-benchmark. Links libreclu for the shipped
    # find_pivot_c kernel and BLAS for the reference idamax baseline. The NEON
    # algo_a / algo_b candidates compile only on AArch64 (guarded in the source).
    add_executable(bench_pivot bench_pivot.cpp)
    target_link_libraries(bench_pivot PRIVATE benchmark::benchmark reclu BLAS::BLAS)
    target_compile_features(bench_pivot PRIVATE cxx_std_17)
endif()
