cmake_minimum_required(VERSION 3.15)

project(reclu
    VERSION 0.2.0
    DESCRIPTION "High-performance recursive LU factorization"
    LANGUAGES CXX Fortran)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(RecluOptions)
include(RecluCompilerFlags)

# BLAS is a mandatory dependency (required by the recursive LU kernel).
find_package(BLAS REQUIRED)
include(RecluBlasThreading)

# LAPACK is optional: when found and RECLU_HAS_LAPACK=ON, reclu_relapack uses
# vendor DLASWP and LAPACK comparison/drop-in tests are enabled.
find_package(LAPACK)
if(LAPACK_FOUND)
    message(STATUS "reclu: LAPACK found: ${LAPACK_LIBRARIES}")
endif()
option(RECLU_HAS_LAPACK
    "reclu_relapack uses vendor LAPACK DLASWP (else reclu's cache-blocked laswp)"
    ${LAPACK_FOUND})
if(RECLU_HAS_LAPACK AND NOT LAPACK_FOUND)
    message(FATAL_ERROR "RECLU_HAS_LAPACK is ON but no LAPACK was found")
endif()

# Enable ISPC language BEFORE add_subdirectory(src) so targets created in src/
# inherit CMAKE_ISPC_COMPILE_OBJECT and ISPC compiler rules.
if(RECLU_USE_ISPC)
    enable_language(ISPC OPTIONAL)
    if(NOT CMAKE_ISPC_COMPILER)
        message(FATAL_ERROR
            "RECLU_USE_ISPC is ON but no ISPC compiler was found. Install ispc "
            "or point CMake at it with -DCMAKE_ISPC_COMPILER=/path/to/ispc.")
    endif()
endif()

# --- Core library ------------------------------------------------------------
add_subdirectory(src)

# --- Optional experimental update kernels ------------------------------------
if(RECLU_USE_ISPC)
    target_sources(reclu PRIVATE experiments/ispc/update_ispc.ispc)
    target_compile_definitions(reclu PRIVATE RECLU_USE_ISPC)
    target_compile_options(reclu PRIVATE
        $<$<COMPILE_LANGUAGE:ISPC>:-O3>
        $<$<COMPILE_LANGUAGE:ISPC>:-DRECLU_ISPC_JBS=${RECLU_ISPC_JBS}>)
    message(STATUS "reclu: using experimental ISPC update kernels "
                   "(${CMAKE_ISPC_COMPILER}, JBS=${RECLU_ISPC_JBS})")
endif()

if(RECLU_USE_VECTORCLASS)
    add_subdirectory(experiments/vectorclass)
endif()

# --- Examples, benchmarks & tests --------------------------------------------
if(RECLU_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(RECLU_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(RECLU_BUILD_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()

# --- Install & package export ------------------------------------------------
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS reclu
    EXPORT reclu-targets
    ARCHIVE  DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY  DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME  DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(FILES include/reclu.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(DIRECTORY ${RECLU_MOD_DIR}/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.mod")

set(reclu_install_cmakedir ${CMAKE_INSTALL_LIBDIR}/cmake/reclu)

install(EXPORT reclu-targets
    FILE reclu-targets.cmake
    NAMESPACE reclu::
    DESTINATION ${reclu_install_cmakedir})

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/reclu-config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/reclu-config.cmake
    INSTALL_DESTINATION ${reclu_install_cmakedir})

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/reclu-config-version.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/reclu-config.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/reclu-config-version.cmake
    DESTINATION ${reclu_install_cmakedir})
