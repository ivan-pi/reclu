! Basic smoke test for the external reclu_dgetrf wrapper.
!
! Factors a fixed 4x4 diagonally dominant matrix, solves A*x = b with
! DGETRS, and checks that the residual is within a tight tolerance.
! Links against LAPACK solely for DGETRS; the factorization is performed
! by the reclu external wrapper.
!
! When RECLU_EXPORT_DGETF2 is ON the wrapper is compiled under the name
! `dgetf2` instead of `reclu_dgetrf`; the RECLU_EXPORT_DGETF2 preprocessor flag
! selects the matching call site.
program test_reclu_dgetrf

    use, intrinsic :: iso_fortran_env, only: dp => real64
    implicit none

#if RECLU_EXPORT_DGETF2
    external :: dgetf2, dgetrs
#else
    external :: reclu_dgetrf, dgetrs
#endif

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

#if RECLU_EXPORT_DGETF2
    call dgetf2(n, n, A, n, ipiv, info)
    if (info /= 0) then
        write(*,'(A,I0)') 'dgetf2 failed, info=', info
        error stop 1
    end if
#else
    call reclu_dgetrf(n, n, A, n, ipiv, info)
    if (info /= 0) then
        write(*,'(A,I0)') 'reclu_dgetrf failed, info=', info
        error stop 1
    end if
#endif

    call dgetrs('N', n, 1, A, n, ipiv, b, n, info)
    if (info /= 0) then
        write(*,'(A,I0)') 'dgetrs failed, info=', info
        error stop 1
    end if

    err = maxval(abs(b - x_ref))
    tol = n * 100.0_dp * epsilon(1.0_dp)
    write(*,'(4X,A,ES10.3,A,ES10.3)') 'err=', err, '  tol=', tol
    if (err > tol) then
        write(*,'(A)') '[FAIL] reclu_dgetrf 4x4 solve'
        error stop 1
    end if
    print '(A)', '[PASS] reclu_dgetrf 4x4 solve'

end program test_reclu_dgetrf
