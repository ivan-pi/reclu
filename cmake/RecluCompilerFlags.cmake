# Compiler-aware optimization and ISA flags for reclu.
#
# Never enables -Ofast globally because IEEE 754 NaN/Inf/sign semantics are
# required by LAPACK pivoting and NaN-poisoned triangular-solve tests.

function(reclu_apply_compiler_flags target)
    # --- Architecture / ISA flags --------------------------------------------
    set(_cxx_arch_flags "")
    set(_ftn_arch_flags "")

    if(RECLU_ARCH STREQUAL "native")
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
            if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
                list(APPEND _cxx_arch_flags -mcpu=native)
            endif()
            if(CMAKE_Fortran_COMPILER_ID MATCHES "GNU|LLVMFlang|Flang")
                list(APPEND _ftn_arch_flags -mcpu=native)
            endif()
        else()
            if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
                list(APPEND _cxx_arch_flags -march=native)
            elseif(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM|Intel")
                if(WIN32)
                    list(APPEND _cxx_arch_flags /QxHost)
                else()
                    list(APPEND _cxx_arch_flags -xHost)
                endif()
            endif()
            if(CMAKE_Fortran_COMPILER_ID MATCHES "GNU|LLVMFlang|Flang")
                list(APPEND _ftn_arch_flags -march=native)
            elseif(CMAKE_Fortran_COMPILER_ID MATCHES "IntelLLVM|Intel")
                if(WIN32)
                    list(APPEND _ftn_arch_flags /QxHost)
                else()
                    list(APPEND _ftn_arch_flags -xHost)
                endif()
            endif()
        endif()
    elseif(RECLU_ARCH STREQUAL "avx2")
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
            list(APPEND _cxx_arch_flags -mavx2 -mfma)
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM|Intel")
            if(WIN32)
                list(APPEND _cxx_arch_flags /QxCORE-AVX2)
            else()
                list(APPEND _cxx_arch_flags -mavx2 -mfma)
            endif()
        elseif(MSVC)
            list(APPEND _cxx_arch_flags /arch:AVX2)
        endif()
        if(CMAKE_Fortran_COMPILER_ID MATCHES "GNU|LLVMFlang|Flang")
            list(APPEND _ftn_arch_flags -mavx2 -mfma)
        elseif(CMAKE_Fortran_COMPILER_ID MATCHES "IntelLLVM|Intel")
            if(WIN32)
                list(APPEND _ftn_arch_flags /QxCORE-AVX2)
            else()
                list(APPEND _ftn_arch_flags -mavx2 -mfma)
            endif()
        endif()
    elseif(RECLU_ARCH STREQUAL "neon" OR RECLU_ARCH STREQUAL "portable")
        # AArch64 enables NEON by default; portable leaves baseline ISA untouched.
    else()
        message(FATAL_ERROR
            "Unknown RECLU_ARCH='${RECLU_ARCH}'. Expected one of: portable, native, neon, avx2.")
    endif()

    # --- Safe high-performance FP flags for Release/RelWithDebInfo -----------
    set(_cxx_opt_flags "")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        list(APPEND _cxx_opt_flags -ffp-contract=fast)
    endif()
    # AppleClang enables the machine outliner (-moutline) by default on arm64,
    # which can splice function calls (bl _OUTLINED_FUNCTION_*) inside hot NEON
    # loops. Disable it for Release builds of our compute kernels.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|AppleClang"
       AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
        list(APPEND _cxx_opt_flags -mno-outline)
    endif()

    set(_ftn_opt_flags "")
    if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
        list(APPEND _ftn_opt_flags -ffp-contract=fast)
    endif()

    if(_cxx_arch_flags)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${_cxx_arch_flags}>)
    endif()
    if(_ftn_arch_flags)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:Fortran>:${_ftn_arch_flags}>)
    endif()
    if(_cxx_opt_flags)
        target_compile_options(${target} PRIVATE
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>>:${_cxx_opt_flags}>)
    endif()
    if(_ftn_opt_flags)
        target_compile_options(${target} PRIVATE
            $<$<AND:$<COMPILE_LANGUAGE:Fortran>,$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>>:${_ftn_opt_flags}>)
    endif()

    # --- Optional ASan/UBSan on C++ kernels ----------------------------------
    if(RECLU_ENABLE_ASAN)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
            target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined -fno-omit-frame-pointer>)
            target_link_options(${target} PUBLIC
                $<$<LINK_LANGUAGE:CXX>:-fsanitize=address,undefined>)
            message(STATUS "reclu: ASan/UBSan enabled for C++ on ${target}")
        else()
            message(WARNING "reclu: RECLU_ENABLE_ASAN ignored for ${CMAKE_CXX_COMPILER_ID}")
        endif()
    endif()

    # --- Optional LTO / IPO --------------------------------------------------
    if(RECLU_ENABLE_LTO)
        include(CheckIPOSupported)
        check_ipo_supported(RESULT _ipo_ok OUTPUT _ipo_err)
        if(_ipo_ok)
            set_target_properties(${target} PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
            message(STATUS "reclu: LTO/IPO enabled on ${target}")
        else()
            message(WARNING "reclu: RECLU_ENABLE_LTO=ON requested, but IPO is not supported: ${_ipo_err}")
        endif()
    endif()
endfunction()
