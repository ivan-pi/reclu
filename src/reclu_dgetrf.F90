! Optional drop-in replacement for the LAPACK LU factorization.
!
! Built as a free (non-module) external procedure so it can be slotted into a
! production library through "weak" linkage: the linker keeps the first symbol
! it encounters, so placing reclu's object file ahead of LAPACK on the link
! line transparently substitutes this routine for the reference one -- no
! source changes in the host application.
!
! Preprocessor switches (define at build time):
!   FAKE_DGETF2        export the routine under the name `dgetf2`
!                      (otherwise it is exported as `my_dgetrf`)
!   USE_EXTERNAL_LAPACK forward to the real `dgetrf` instead of factoring here
!                      (useful as an A/B baseline)
#if FAKE_DGETF2
subroutine dgetf2(m, n, a, lda, ipiv, info)
#else
subroutine my_dgetrf(m, n, a, lda, ipiv, info)
#endif

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu, only: reclu_lu
    implicit none

    integer, intent(in) :: m, n, lda
    real(dp), intent(inout) :: a(lda,n)
    integer, intent(out) :: ipiv(*)
    integer, intent(out) :: info

#if USE_EXTERNAL_LAPACK
    external dgetrf
    call dgetrf(m, n, a, lda, ipiv, info)
#else
    integer :: minmn, i

    info = 0
    minmn = min(m,n)

    do i = 1, minmn
        ipiv(i) = i
    end do

    call reclu_lu(m, n, a, lda, ipiv(1:minmn), info)
#endif

end subroutine
