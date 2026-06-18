! Basic smoke test for the external LAPACK-style drop-in wrappers.
!
! Factors a fixed 4x4 diagonally dominant matrix, solves A*x = b with DGETRS,
! and checks that the residual is within a tight tolerance. Links against LAPACK
! solely for DGETRS; the factorization is performed by the reclu external
! wrapper named by the RECLU_DROPIN macro.
!
! The same source covers both the unblocked panel wrapper (reclu_dgetf2) and the
! blocked driver wrapper (reclu_dgetrf): the calling convention is the LAPACK
! DGETF2/DGETRF one in either case, so CMake just sets RECLU_DROPIN to the symbol
! under test (e.g. -DRECLU_DROPIN=reclu_dgetrf, or the bare LAPACK name when the
! corresponding RECLU_EXPORT_* option is on).
#ifndef RECLU_DROPIN
#define RECLU_DROPIN reclu_dgetrf
#endif
program test_reclu_dropin

    use, intrinsic :: iso_fortran_env, only: dp => real64
    implicit none

    external :: RECLU_DROPIN, dgetrs

    integer, parameter :: n = 4
    real(dp) :: A(n,n), b(n), x_ref(n)
    integer  :: ipiv(n), info
    real(dp) :: err, tol

    A(1,:) = [10.0_dp,  2.0_dp,  1.0_dp,  0.5_dp]
    A(2,:) = [ 2.0_dp, 10.0_dp,  2.0_dp,  1.0_dp]
    A(3,:) = [ 1.0_dp,  2.0_dp, 10.0_dp,  2.0_dp]
    A(4,:) = [ 0.5_dp,  1.0_dp,  2.0_dp, 10.0_dp]

    x_ref = [1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp]
    b = matmul(A, x_ref)

    call RECLU_DROPIN(n, n, A, n, ipiv, info)
    if (info /= 0) then
        write(*,'(A,I0)') 'drop-in factorization failed, info=', info
        error stop 1
    end if

    call dgetrs('N', n, 1, A, n, ipiv, b, n, info)
    if (info /= 0) then
        write(*,'(A,I0)') 'dgetrs failed, info=', info
        error stop 1
    end if

    err = maxval(abs(b - x_ref))
    tol = n * 100.0_dp * epsilon(1.0_dp)
    write(*,'(4X,A,ES10.3,A,ES10.3)') 'err=', err, '  tol=', tol
    if (err > tol) then
        write(*,'(A)') '[FAIL] drop-in 4x4 solve'
        error stop 1
    end if
    print '(A)', '[PASS] drop-in 4x4 solve'

end program test_reclu_dropin
