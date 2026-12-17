! Portable Fortran bind(c) bridge for calling external BLAS (DGEMM, DTRSM)
! from the unified C++ compute engine (src/kernels/).
!
! Avoids fragile trailing-underscore and hidden Fortran character-length ABI
! assumptions in C++. Only invoked on large blocks (thousands of FLOPs), so
! the tail call has negligible overhead (<0.05%) while working identically on
! gfortran, flang, ifx, Accelerate, OpenBLAS, MKL, NVPL, Netlib, and fpm.
module reclu_blas_bridge
    use, intrinsic :: iso_c_binding, only: c_int, c_double
    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu_blas, only: dgemm, dtrsm
    implicit none
    private

contains

    subroutine reclu_dgemm_nn_f(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) &
            bind(c, name="reclu_dgemm_nn_f")
        integer(c_int), value         :: m, n, k, lda, ldb, ldc
        real(c_double), value         :: alpha, beta
        real(c_double), intent(in)    :: a(lda, *), b(ldb, *)
        real(c_double), intent(inout) :: c(ldc, *)

        call dgemm('N', 'N', int(m), int(n), int(k), &
            real(alpha, dp), a, int(lda), b, int(ldb), &
            real(beta, dp), c, int(ldc))
    end subroutine reclu_dgemm_nn_f

    subroutine reclu_dtrsm_l_f(uplo_upper, trans_t, diag_unit, &
            m, n, a, lda, b, ldb) bind(c, name="reclu_dtrsm_l_f")
        integer(c_int), value         :: uplo_upper, trans_t, diag_unit
        integer(c_int), value         :: m, n, lda, ldb
        real(c_double), intent(in)    :: a(lda, *)
        real(c_double), intent(inout) :: b(ldb, *)
        character :: uplo, trans, diag

        uplo  = merge('U', 'L', uplo_upper /= 0_c_int)
        trans = merge('T', 'N', trans_t    /= 0_c_int)
        diag  = merge('U', 'N', diag_unit  /= 0_c_int)
        call dtrsm('L', uplo, trans, diag, int(m), int(n), 1.0_dp, &
            a, int(lda), b, int(ldb))
    end subroutine reclu_dtrsm_l_f

end module reclu_blas_bridge
