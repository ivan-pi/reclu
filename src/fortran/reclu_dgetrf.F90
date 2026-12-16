! Optional drop-in replacement for the LAPACK *blocked* LU driver, DGETRF.
!
! Built as a free (non-module) external procedure so it can be slotted into a
! production library through "weak" linkage: the linker keeps the first symbol
! it encounters, so placing reclu's object file ahead of LAPACK on the link
! line transparently substitutes this routine for the reference one -- no
! source changes in the host application.
!
! This routine wraps the recursively blocked kernel reclu_rlu, which in turn
! uses the BLAS level-3 routines DTRSM/DGEMM. Its unblocked counterpart, the
! DGETF2 panel kernel, lives in src/reclu_dgetf2.F90. Together they mirror the
! LAPACK DGETF2/DGETRF pair.
!
! Preprocessor switches (define at build time):
!   RECLU_EXPORT_LAPACK_SYMBOLS   export under the bare LAPACK name `dgetrf`
!                                 (otherwise exported as `reclu_dgetrf`) and
!                                 route negative `info` through LAPACK XERBLA
!   RECLU_CALL_XERBLA             also call XERBLA on invalid arguments when
!                                 exported as `reclu_dgetrf`
#ifdef RECLU_EXPORT_LAPACK_SYMBOLS
subroutine dgetrf(m, n, a, lda, ipiv, info)
#else
subroutine reclu_dgetrf(m, n, a, lda, ipiv, info)
#endif

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu_recursive, only: reclu_rlu
    implicit none

    integer,  intent(in)    :: m, n, lda
    real(dp), intent(inout) :: a(lda, *)
    integer,  intent(out)   :: ipiv(*)
    integer,  intent(out)   :: info

#if defined(RECLU_EXPORT_LAPACK_SYMBOLS) || defined(RECLU_CALL_XERBLA)
    external :: xerbla
#endif

    call reclu_rlu(m, n, a, lda, ipiv, info)

#if defined(RECLU_EXPORT_LAPACK_SYMBOLS) || defined(RECLU_CALL_XERBLA)
    if (info < 0) then
        call xerbla('DGETRF', -info)
    end if
#endif

end subroutine
