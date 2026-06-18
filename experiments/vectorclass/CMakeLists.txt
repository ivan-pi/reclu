# Experimental VCL (Agner Fog's vector class library) trailing-update kernel.
#
# This file is pulled in from the top-level CMakeLists.txt via add_subdirectory
# only when RECLU_USE_VECTORCLASS is ON, so all of the VCL-specific machinery
# below — the x86-64 guard, the header fetch, and the tuning cache variables —
# stays out of the main build file. It attaches update_vc.cpp to the `reclu`
# target (defined in the parent scope). See README.md in this folder.

# Tuning knobs (only surfaced when the experiment is enabled).
set(RECLU_VCL_VEC "Vec4d" CACHE STRING
    "VCL vector type for the update kernel (e.g. Vec4d, Vec8d)")
set(RECLU_VCL_JBS "4" CACHE STRING
    "Column block width (JBS) for the blocked VCL update kernel")
set(RECLU_VCL_INCLUDE_DIR "" CACHE PATH
    "Path to the VCL headers (dir containing vectorclass.h); if empty, VCL is fetched from GitHub")

# RECLU_USE_VECTORCLASS and RECLU_USE_ISPC both replace the C++ update_trailing
# kernel, so only one may be active.
if(RECLU_USE_ISPC)
    message(FATAL_ERROR
        "RECLU_USE_ISPC and RECLU_USE_VECTORCLASS are mutually exclusive: "
        "both replace the C++ update_trailing kernel.")
endif()

# VCL wraps x86 SSE2/AVX/AVX-512 intrinsics and does not build on other ISAs.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    message(FATAL_ERROR
        "RECLU_USE_VECTORCLASS is ON but the target processor is "
        "'${CMAKE_SYSTEM_PROCESSOR}'. Agner Fog's vector class library is "
        "x86-64 only.")
endif()

# Locate the VCL headers: use a caller-provided path, or fetch version2 from
# GitHub (mirrors the Google Benchmark FetchContent recipe in the parent).
if(RECLU_VCL_INCLUDE_DIR)
    set(_reclu_vcl_include "${RECLU_VCL_INCLUDE_DIR}")
else()
    include(FetchContent)
    FetchContent_Declare(vectorclass
        GIT_REPOSITORY https://github.com/vectorclass/version2.git
        GIT_TAG v2.02.01)
    FetchContent_MakeAvailable(vectorclass)
    set(_reclu_vcl_include "${vectorclass_SOURCE_DIR}")
endif()

target_sources(reclu PRIVATE update_vc.cpp)
# Added target-wide (PRIVATE) rather than as a source-file property: source-file
# properties are directory-scoped and would not be seen by `reclu` (defined in
# the parent dir) before CMake 3.18. Only update_vc.cpp includes <vectorclass.h>,
# so a private include path on the whole target is equivalent here.
target_include_directories(reclu PRIVATE "${_reclu_vcl_include}")
target_compile_definitions(reclu PRIVATE
    RECLU_USE_VECTORCLASS
    RECLU_VCL_VEC=${RECLU_VCL_VEC}
    RECLU_VCL_JBS=${RECLU_VCL_JBS})
# VCL version2 requires C++17.
target_compile_features(reclu PRIVATE cxx_std_17)

message(STATUS "reclu: using experimental VCL update kernel "
               "(headers: ${_reclu_vcl_include}, vec=${RECLU_VCL_VEC}, "
               "JBS=${RECLU_VCL_JBS})")
