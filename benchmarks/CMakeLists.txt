cmake_minimum_required(VERSION 3.15)

add_library(reclu_benchmark_utils OBJECT reclu_benchmark_utils.F90)
set(bench_mod_dir ${CMAKE_CURRENT_BINARY_DIR}/bench_mod)
set_target_properties(reclu_benchmark_utils PROPERTIES
    Fortran_MODULE_DIRECTORY ${bench_mod_dir})
target_include_directories(reclu_benchmark_utils
    PUBLIC $<BUILD_INTERFACE:${bench_mod_dir}>)

# Probe the resolved BLAS library for vendor runtime thread-control symbols so
# benchmarks can toggle 1T/multi-threaded vendor BLAS automatically without
# requiring BLA_VENDOR to be set explicitly.
include(CMakePushCheckState)
include(CheckCXXSourceCompiles)

cmake_push_check_state(RESET)
if(TARGET BLAS::BLAS)
    set(CMAKE_REQUIRED_LIBRARIES BLAS::BLAS)
else()
    set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
endif()

check_cxx_source_compiles(
    "extern \"C\" int BLASSetThreading(int);
     int main() { return BLASSetThreading(0); }"
    RECLU_BENCH_HAS_ACCELERATE)
check_cxx_source_compiles(
    "extern \"C\" void openblas_set_num_threads(int);
     extern \"C\" int openblas_get_num_threads(void);
     int main() { openblas_set_num_threads(openblas_get_num_threads()); return 0; }"
    RECLU_BENCH_HAS_OPENBLAS)
check_cxx_source_compiles(
    "extern \"C\" void MKL_Set_Num_Threads(int);
     extern \"C\" int MKL_Get_Max_Threads(void);
     int main() { MKL_Set_Num_Threads(MKL_Get_Max_Threads()); return 0; }"
    RECLU_BENCH_HAS_MKL)
cmake_pop_check_state()

if(RECLU_BENCH_HAS_ACCELERATE)
    target_compile_definitions(reclu_benchmark_utils
        PRIVATE RECLU_BENCH_HAS_ACCELERATE=1)
    message(STATUS "reclu_benchmark_utils: Accelerate threading control enabled")
elseif(RECLU_BENCH_HAS_MKL)
    target_compile_definitions(reclu_benchmark_utils
        PRIVATE RECLU_BENCH_HAS_MKL=1)
    message(STATUS "reclu_benchmark_utils: MKL threading control enabled")
elseif(RECLU_BENCH_HAS_OPENBLAS)
    target_compile_definitions(reclu_benchmark_utils
        PRIVATE RECLU_BENCH_HAS_OPENBLAS=1)
    message(STATUS "reclu_benchmark_utils: OpenBLAS threading control enabled")
endif()

# Fortran benchmarks (end-to-end LU/solve + Fortran vs C++ micro-kernel studies)
add_executable(bench_lu bench_lu.F90 lu_naive.cpp)
target_link_libraries(bench_lu PRIVATE reclu reclu_benchmark_utils)
target_compile_features(bench_lu PRIVATE cxx_std_17)
reclu_apply_compiler_flags(bench_lu)

foreach(_bench bench_dgetrs bench_crossover bench_dger bench_ltri_solve bench_idamax)
    add_executable(${_bench} ${_bench}.F90)
    target_link_libraries(${_bench} PRIVATE reclu reclu_benchmark_utils)
endforeach()

# Direct C++ micro-kernel benchmarks (all 6 production dgetrf steps + register-tile sweep)
foreach(_bench bench_microkernels bench_register_tiles)
    add_executable(${_bench} ${_bench}.cpp)
    target_link_libraries(${_bench} PRIVATE reclu BLAS::BLAS)
    target_include_directories(${_bench} PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels)
    target_compile_features(${_bench} PRIVATE cxx_std_17)
    reclu_apply_compiler_flags(${_bench})
endforeach()

if(RECLU_USE_ISPC)
    target_compile_definitions(bench_dger PRIVATE RECLU_USE_ISPC)
endif()

if(LAPACK_FOUND)
    foreach(_bench bench_lu bench_crossover bench_dgetrs bench_microkernels)
        if(TARGET LAPACK::LAPACK)
            target_link_libraries(${_bench} PRIVATE LAPACK::LAPACK)
        else()
            target_link_libraries(${_bench} PRIVATE ${LAPACK_LIBRARIES})
        endif()
        target_compile_definitions(${_bench} PRIVATE RECLU_BENCH_HAS_LAPACK=1)
    endforeach()
endif()
