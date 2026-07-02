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

add_executable(bench_dger bench_dger.F90)
target_link_libraries(bench_dger PRIVATE reclu)

# When the library carries the experimental ISPC kernel, expose its Fortran
# symbol (dger_ispc_) to the driver so it benches alongside the shipped kernels.
if(RECLU_USE_ISPC)
    target_compile_definitions(bench_dger PRIVATE RECLU_USE_ISPC)
endif()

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

add_executable(bench_ltri_solve bench_ltri_solve.F90)
target_link_libraries(bench_ltri_solve PRIVATE reclu)

# Apple Accelerate ships a threading-control API (BLASSetThreading /
# BLASGetThreading, declared in <Accelerate/.../thread_api.h>). When Accelerate
# is the BLAS backend, define a macro so the benchmarks that time vendor BLAS
# against reclu's single-threaded kernels (bench_lu, bench_ltri_solve) can pin
# the threading mode -- otherwise the vendor rows run multi-threaded (one core
# vs many). No extra linking is needed: the symbols come in with the Accelerate
# framework that BLAS::BLAS already pulls in; the benchmarks declare the bind(c)
# interface themselves (src/accelerate_thread_api.inc).
#
# Detection: FindBLAS resolves Accelerate with find_library(NAMES Accelerate),
# so BLAS_LIBRARIES holds the framework path (".../Accelerate.framework"), which
# the regex matches. We also honour an explicit -DBLA_VENDOR=Apple pin, which is
# the deterministic signal of intent and does not depend on a path string.
if(BLAS_LIBRARIES MATCHES "Accelerate" OR BLA_VENDOR MATCHES "Apple")
    foreach(_t bench_lu bench_ltri_solve)
        target_compile_definitions(${_t} PRIVATE RECLU_BENCH_HAS_ACCELERATE=1)
        target_include_directories(${_t} PRIVATE ${PROJECT_SOURCE_DIR}/src)
    endforeach()
    message(STATUS
        "bench_lu, bench_ltri_solve: Apple Accelerate threading control enabled")
endif()

add_executable(bench_idamax bench_idamax.F90)
target_link_libraries(bench_idamax PRIVATE reclu)

add_executable(bench_idamax_tri bench_idamax_tri.F90)
target_link_libraries(bench_idamax_tri PRIVATE reclu)

# These benchmarks consume the shared size-range parser module. Linking the
# object library pulls in its objects and the module include path.
foreach(_t bench_lu bench_crossover bench_dger bench_ltri_solve bench_idamax
        bench_idamax_tri)
    target_link_libraries(${_t} PRIVATE reclu_benchmark_utils)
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
