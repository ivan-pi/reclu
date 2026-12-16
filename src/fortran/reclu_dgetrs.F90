! Optional drop-in replacement for the LAPACK LU triangular solver, DGETRS.
!
! Built as a free (non-module) external procedure matching reclu_dgetf2.F90 and
! reclu_dgetrf.F90. Define RECLU_EXPORT_LAPACK_SYMBOLS to export under the bare
! LAPACK symbol name `dgetrs` instead of `reclu_dgetrs` and route invalid
! arguments through LAPACK XERBLA (or define RECLU_CALL_XERBLA explicitly).
#ifdef RECLU_EXPORT_LAPACK_SYMBOLS
subroutine dgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb, info)
#else
subroutine reclu_dgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb, info)
#endif

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu, only: reclu_solve
    implicit none

    character(len=*), intent(in)    :: trans
    integer,          intent(in)    :: n, nrhs, lda, ldb
    real(dp),         intent(in)    :: a(lda, *)
    integer,          intent(in)    :: ipiv(*)
    real(dp),         intent(inout) :: b(ldb, *)
    integer,          intent(out)   :: info

#if defined(RECLU_EXPORT_LAPACK_SYMBOLS) || defined(RECLU_CALL_XERBLA)
    external :: xerbla
#endif

    call reclu_solve(trans, n, nrhs, a, lda, ipiv, b, ldb, info)

#if defined(RECLU_EXPORT_LAPACK_SYMBOLS) || defined(RECLU_CALL_XERBLA)
    if (info < 0) then
        call xerbla('DGETRS', -info)
    end if
#endif

end subroutine
