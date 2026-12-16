! Optional drop-in replacement for the LAPACK *unblocked* LU panel kernel,
! DGETF2.
!
! Built as a free (non-module) external procedure so it can be slotted into a
! production library through "weak" linkage: the linker keeps the first symbol
! it encounters, so placing reclu's object file ahead of LAPACK on the link
! line transparently substitutes this routine for the reference one -- no
! source changes in the host application.
!
! This routine wraps the unblocked panel kernel reclu_lu. Its blocked
! counterpart, the DGETRF driver, lives in src/reclu_dgetrf.F90 (and is built
! on the recursive kernel reclu_rlu).
!
! Preprocessor switches (define at build time):
!   RECLU_EXPORT_LAPACK_SYMBOLS   export under the bare LAPACK name `dgetf2`
!                                 (otherwise exported as `reclu_dgetf2`) and
!                                 route negative `info` through LAPACK XERBLA
!   RECLU_CALL_XERBLA             also call XERBLA on invalid arguments when
!                                 exported as `reclu_dgetf2`
#ifdef RECLU_EXPORT_LAPACK_SYMBOLS
subroutine dgetf2(m, n, a, lda, ipiv, info)
#else
subroutine reclu_dgetf2(m, n, a, lda, ipiv, info)
#endif

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu, only: reclu_lu
    implicit none

    integer,  intent(in)    :: m, n, lda
    real(dp), intent(inout) :: a(lda, *)
    integer,  intent(out)   :: ipiv(*)
    integer,  intent(out)   :: info

#if defined(RECLU_EXPORT_LAPACK_SYMBOLS) || defined(RECLU_CALL_XERBLA)
    external :: xerbla
#endif

    call reclu_lu(m, n, a, lda, ipiv, info)

#if defined(RECLU_EXPORT_LAPACK_SYMBOLS) || defined(RECLU_CALL_XERBLA)
    if (info < 0) then
        call xerbla('DGETF2', -info)
    end if
#endif

end subroutine
