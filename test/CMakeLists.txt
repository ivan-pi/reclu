# Unit and exhaustive invariant tests for reclu.
set(RECLU_TESTS
    test_pivot          test_find_pivot.F90
    test_dger           test_rank1_update.F90
    test_ltri           test_ltri_solve.f90
    test_laswp          test_permutation.f90
    test_lu_invariants  test_lu_invariants.F90
    test_lu_cxx         cxx/test_reclu_lu.cpp
)

while(RECLU_TESTS)
    list(POP_FRONT RECLU_TESTS _name _src)
    add_executable(${_name} ${_src})
    target_link_libraries(${_name} PRIVATE reclu)
    add_test(NAME ${_name} COMMAND ${_name})
endwhile()

target_compile_features(test_lu_cxx PRIVATE cxx_std_17)
if(RECLU_USE_ISPC)
    target_compile_definitions(test_dger PRIVATE RECLU_USE_ISPC)
endif()
if(RECLU_HAS_LAPACK)
    target_compile_definitions(test_lu_invariants PRIVATE RECLU_HAS_LAPACK=1)
endif()
if(RECLU_EXPORT_LAPACK_SYMBOLS)
    target_compile_definitions(test_lu_invariants PRIVATE RECLU_EXPORT_LAPACK_SYMBOLS=1)
endif()
if(RECLU_CALL_XERBLA)
    target_compile_definitions(test_lu_invariants PRIVATE RECLU_CALL_XERBLA=1)
endif()
