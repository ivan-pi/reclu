! Explicit interfaces for the handful of external BLAS level-3 routines used by
! the recursively blocked LU drivers (reclu_recursive, reclu_relapack).
!
! Declaring these explicitly — rather than leaning on an implicit interface —
! lets the drivers build cleanly under strict compiler settings (e.g. gfortran's
! -Werror=implicit-interface, which the Fortran Package Manager enables by
! default) and gives the compiler the argument contract for the calls. The
! interfaces follow the standard reference BLAS signatures; only double
! precision is used by reclu.
module reclu_blas

    use, intrinsic :: iso_fortran_env, only: dp => real64
    implicit none
    private

    public :: dtrsm, dgemm

    interface
        ! Triangular solve with multiple right-hand sides:
        !   B := alpha * op(A)^{-1} * B   (side = 'L')
        !   B := alpha * B * op(A)^{-1}   (side = 'R')
        subroutine dtrsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
            import :: dp
            character, intent(in)   :: side, uplo, transa, diag
            integer,   intent(in)   :: m, n, lda, ldb
            real(dp),  intent(in)   :: alpha
            real(dp),  intent(in)   :: a(lda, *)
            real(dp),  intent(inout) :: b(ldb, *)
        end subroutine dtrsm

        ! General matrix-matrix product:
        !   C := alpha * op(A) * op(B) + beta * C
        subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, &
                beta, c, ldc)
            import :: dp
            character, intent(in)   :: transa, transb
            integer,   intent(in)   :: m, n, k, lda, ldb, ldc
            real(dp),  intent(in)   :: alpha, beta
            real(dp),  intent(in)   :: a(lda, *), b(ldb, *)
            real(dp),  intent(inout) :: c(ldc, *)
        end subroutine dgemm
    end interface

end module reclu_blas
