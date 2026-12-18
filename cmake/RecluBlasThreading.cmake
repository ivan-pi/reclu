# Probe the resolved BLAS library for vendor runtime thread-control symbols.
#
# Used by:
#   - src/kernels/rlu.cpp (lookahead_omp RAII 1T BLAS guard, preventing
#     OpenBLAS pthread warnings/oversubscription, OpenBLAS USE_OPENMP=1
#     nested-barrier deadlocks, and MKL nesting overhead/oversubscription)
#   - benchmarks/reclu_benchmark_utils.F90 (1T/multi-threaded vendor toggles)
#
# Sets cache-backed variables:
#   RECLU_HAS_ACCELERATE_THREADING
#   RECLU_HAS_MKL_THREADING
#   RECLU_HAS_OPENBLAS_THREADING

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
     extern \"C\" int BLASGetThreading(void);
     int main() { return BLASSetThreading(BLASGetThreading()); }"
    RECLU_HAS_ACCELERATE_THREADING)

check_cxx_source_compiles(
    "extern \"C\" void MKL_Set_Num_Threads(int);
     extern \"C\" int MKL_Get_Max_Threads(void);
     extern \"C\" int MKL_Set_Num_Threads_Local(int);
     int main() {
         int prev = MKL_Set_Num_Threads_Local(1);
         MKL_Set_Num_Threads_Local(prev);
         MKL_Set_Num_Threads(MKL_Get_Max_Threads());
         return 0;
     }"
    RECLU_HAS_MKL_THREADING)

check_cxx_source_compiles(
    "extern \"C\" void openblas_set_num_threads(int);
     extern \"C\" int openblas_get_num_threads(void);
     int main() {
         openblas_set_num_threads(openblas_get_num_threads());
         return 0;
     }"
    RECLU_HAS_OPENBLAS_THREADING)

cmake_pop_check_state()
