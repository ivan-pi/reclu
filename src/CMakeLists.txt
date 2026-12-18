# Core reclu library: unified C++ SIMD compute engine + thin Fortran API & BLAS bridge.

add_library(reclu
    # Unified C++ SIMD compute engine (NEON / AVX2 / scalar via compile-time ISA guards)
    kernels/panel_lu.cpp
    kernels/ltri.cpp
    kernels/rlu.cpp
    kernels/dgetrs.cpp

    # Portable Fortran BLAS bridge + bind(c) kernel interfaces
    fortran/reclu_blas_bridge.F90
    fortran/reclu_kernels_iface.f90

    # Public Fortran modules & LAPACK drop-ins
    fortran/reclu_blas.F90
    fortran/reclu_pivot_kernels.F90
    fortran/reclu_rank1_update_kernels.F90
    fortran/reclu_fortran.F90
    fortran/reclu.F90
    fortran/reclu_recursive.F90
    fortran/reclu_relapack.F90
    fortran/reclu_dgetf2.F90
    fortran/reclu_dgetrf.F90
    fortran/reclu_dgetrs.F90
)
add_library(reclu::reclu ALIAS reclu)

target_compile_features(reclu PUBLIC cxx_std_17)
reclu_apply_compiler_flags(reclu)

set(RECLU_MOD_DIR "${CMAKE_BINARY_DIR}/fortran_mod" PARENT_SCOPE)
set(_reclu_mod_dir "${CMAKE_BINARY_DIR}/fortran_mod")
set_target_properties(reclu PROPERTIES Fortran_MODULE_DIRECTORY "${_reclu_mod_dir}")

target_include_directories(reclu
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${_reclu_mod_dir}>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels
        ${CMAKE_CURRENT_SOURCE_DIR}/fortran)

target_link_libraries(reclu PUBLIC BLAS::BLAS)

if(RECLU_ENABLE_OPENMP)
    if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
        foreach(_omp_prefix /opt/homebrew/opt/libomp /usr/local/opt/libomp)
            if(EXISTS "${_omp_prefix}/include/omp.h")
                set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${_omp_prefix}/include"
                    CACHE STRING "OpenMP C++ compiler flags")
                set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "OpenMP C++ library names")
                set(OpenMP_omp_LIBRARY "${_omp_prefix}/lib/libomp.dylib"
                    CACHE FILEPATH "OpenMP omp library")
                break()
            endif()
        endforeach()
    endif()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(reclu PUBLIC OpenMP::OpenMP_CXX)
    message(STATUS "reclu: OpenMP task parallelism enabled (${OpenMP_CXX_VERSION})")
    if(RECLU_HAS_ACCELERATE_THREADING)
        target_compile_definitions(reclu PRIVATE RECLU_HAS_ACCELERATE_THREADING=1)
        message(STATUS "reclu: Accelerate 1T BLAS guard enabled inside OpenMP lookahead")
    elseif(RECLU_HAS_MKL_THREADING)
        target_compile_definitions(reclu PRIVATE RECLU_HAS_MKL_THREADING=1)
        message(STATUS "reclu: MKL 1T BLAS guard enabled inside OpenMP lookahead")
    elseif(RECLU_HAS_OPENBLAS_THREADING)
        target_compile_definitions(reclu PRIVATE RECLU_HAS_OPENBLAS_THREADING=1)
        message(STATUS "reclu: OpenBLAS 1T BLAS guard enabled inside OpenMP lookahead")
    endif()
endif()

if(RECLU_HAS_LAPACK)
    target_compile_definitions(reclu PRIVATE RECLU_HAS_LAPACK=1)
    if(TARGET LAPACK::LAPACK)
        target_link_libraries(reclu PUBLIC LAPACK::LAPACK)
    else()
        target_link_libraries(reclu PUBLIC ${LAPACK_LIBRARIES})
    endif()
    if(RECLU_EXPORT_LAPACK_SYMBOLS)
        message(WARNING "RECLU_HAS_LAPACK with RECLU_EXPORT_LAPACK_SYMBOLS: "
            "reclu's dgetf2/dgetrf and the vendor LAPACK's coexist on the link "
            "line; symbol resolution is link-order dependent.")
    endif()
endif()

if(RECLU_EXPORT_LAPACK_SYMBOLS)
    target_compile_definitions(reclu PRIVATE RECLU_EXPORT_LAPACK_SYMBOLS=1)
endif()
if(RECLU_CALL_XERBLA)
    target_compile_definitions(reclu PRIVATE RECLU_CALL_XERBLA=1)
endif()
if(RECLU_USE_DGER_C)
    target_compile_definitions(reclu PRIVATE RECLU_USE_DGER_C=1)
endif()

target_compile_definitions(reclu PRIVATE
    RECLU_LTRI_KERNEL=${RECLU_LTRI_KERNEL}
    RECLU_LTRI_XOVER=${RECLU_LTRI_XOVER}
    RECLU_LTRI_BLK=${RECLU_LTRI_BLK}
    RECLU_DGETRS_BLAS_WORK=${RECLU_DGETRS_BLAS_WORK})
