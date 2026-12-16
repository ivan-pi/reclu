! Portable Fortran bind(c) bridge for calling external BLAS (DGEMM, DTRSM) and
! optional LAPACK (DLASWP) from the unified C++ compute engine (src/kernels/).
!
! Avoids fragile trailing-underscore and hidden Fortran character-length ABI
! assumptions in C++. Only invoked on large blocks (thousands of FLOPs), so
! the tail call has negligible overhead (<0.05%) while working identically on
! gfortran, flang, ifx, Accelerate, OpenBLAS, MKL, NVPL, Netlib, and fpm.
module reclu_blas_bridge
    use, intrinsic :: iso_c_binding, only: c_int, c_double
    use, intrinsic :: iso_fortran_env, only: dp => real64
    implicit none
    private

    interface
        subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, &
                beta, c, ldc)
            import :: dp
            character, intent(in)    :: transa, transb
            integer,   intent(in)    :: m, n, k, lda, ldb, ldc
            real(dp),  intent(in)    :: alpha, beta
            real(dp),  intent(in)    :: a(lda, *), b(ldb, *)
            real(dp),  intent(inout) :: c(ldc, *)
        end subroutine dgemm

        subroutine dtrsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
            import :: dp
            character, intent(in)    :: side, uplo, transa, diag
            integer,   intent(in)    :: m, n, lda, ldb
            real(dp),  intent(in)    :: alpha
            real(dp),  intent(in)    :: a(lda, *)
            real(dp),  intent(inout) :: b(ldb, *)
        end subroutine dtrsm

#ifdef RECLU_HAS_LAPACK
        subroutine dlaswp(n, a, lda, k1, k2, ipiv, incx)
            import :: dp
            integer,  intent(in)    :: n, lda, k1, k2, incx
            integer,  intent(in)    :: ipiv(*)
            real(dp), intent(inout) :: a(lda, *)
        end subroutine dlaswp
#else
        subroutine c_reclu_laswp(np, ipiv, a, lda, ncol) bind(c, name="reclu_laswp")
            import :: c_int, c_double
            integer(c_int), value         :: np, lda, ncol
            integer(c_int), intent(in)    :: ipiv(*)
            real(c_double), intent(inout) :: a(*)
        end subroutine c_reclu_laswp
#endif
    end interface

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

    subroutine reclu_dtrsm_llnu_f(m, n, a, lda, b, ldb) &
            bind(c, name="reclu_dtrsm_llnu_f")
        integer(c_int), value         :: m, n, lda, ldb
        real(c_double), intent(in)    :: a(lda, *)
        real(c_double), intent(inout) :: b(ldb, *)

        call dtrsm('L', 'L', 'N', 'U', int(m), int(n), 1.0_dp, &
            a, int(lda), b, int(ldb))
    end subroutine reclu_dtrsm_llnu_f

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

    subroutine reclu_dlaswp_f(np, ipiv, a, lda, ncol) &
            bind(c, name="reclu_dlaswp_f")
        integer(c_int), value         :: np, lda, ncol
        integer(c_int), intent(in)    :: ipiv(*)
        real(c_double), intent(inout) :: a(lda, *)

#ifdef RECLU_HAS_LAPACK
        call dlaswp(int(ncol), a, int(lda), 1, int(np), ipiv, 1)
#else
        call c_reclu_laswp(np, ipiv, a, lda, ncol)
#endif
    end subroutine reclu_dlaswp_f

end module reclu_blas_bridge
