! Basic correctness tests for the Fortran LU factorization.
!
! Each factorization is checked by reconstructing P*A from the computed L, U
! and pivots and comparing against the original matrix, mirroring the C++ test
! suite. A nonzero exit code signals failure.
!
! The same test logic exercises both the unblocked panel kernel (reclu_lu) and
! the recursively blocked kernel (reclu_rlu): the two share the LAPACK DGETRF
! calling convention, so building with -DRECLU_TEST_RECURSIVE simply imports the
! recursive routine under the name reclu_lu.
program test_reclu_fortran

    use, intrinsic :: iso_fortran_env, only: dp => real64
#ifdef RECLU_TEST_RECURSIVE
    use reclu_recursive, only: reclu_lu => reclu_rlu
#else
    use reclu, only: reclu_lu
#endif
    implicit none

    integer :: failures = 0

    call test_square()
    call test_tall()
    call test_wide()
    call test_identity()
    call test_singular()
    call test_argcheck()

    if (failures == 0) then
        print '(A)', ''
        print '(A)', 'All tests passed.'
    else
        print '(A)', ''
        print '(I0,A)', failures, ' test(s) FAILED.'
        error stop 1
    end if

contains

    subroutine check(ok, name)
        logical, intent(in) :: ok
        character(*), intent(in) :: name
        if (ok) then
            print '(A,A)', '[PASS] ', name
        else
            print '(A,A)', '[FAIL] ', name
            failures = failures + 1
        end if
    end subroutine

    ! Max |P*Aorig - L*U| for the packed m-by-n factorization.
    function recon_err(m, n, lda, Aorig, packed, ipiv) result(e)
        integer, intent(in) :: m, n, lda, ipiv(:)
        real(dp), intent(in) :: Aorig(lda,n), packed(lda,n)
        real(dp) :: e
        integer :: perm(m), i, j, k, mn, t
        real(dp) :: lu, lik, ukj, pa

        mn = min(m,n)

        ! Reproduce the row permutation P from the recorded swaps.
        do i = 1, m
            perm(i) = i
        end do
        do k = 1, mn
            t = perm(k); perm(k) = perm(ipiv(k)); perm(ipiv(k)) = t
        end do

        e = 0.0_dp
        do i = 1, m
            do j = 1, n
                lu = 0.0_dp
                do k = 1, mn
                    if (i == k) then
                        lik = 1.0_dp
                    else if (i > k) then
                        lik = packed(i,k)
                    else
                        lik = 0.0_dp
                    end if
                    if (k <= j) then
                        ukj = packed(k,j)
                    else
                        ukj = 0.0_dp
                    end if
                    lu = lu + lik*ukj
                end do
                pa = Aorig(perm(i),j)
                e = max(e, abs(pa - lu))
            end do
        end do
    end function

    subroutine check_factor(name, m, n, lda, Aorig)
        character(*), intent(in) :: name
        integer, intent(in) :: m, n, lda
        real(dp), intent(in) :: Aorig(lda,n)
        real(dp) :: work(lda,n)
        integer :: ipiv(min(m,n)), info
        real(dp) :: err

        work = Aorig
        ipiv = 0
        call reclu_lu(m, n, work, lda, ipiv, info)
        err = recon_err(m, n, lda, Aorig, work, ipiv)
        print '(A,A,A,I0,A,ES9.2)', '    ', name, ': info=', info, &
            '  max|P*A - L*U|=', err
        call check(info == 0 .and. err < 1.0e-12_dp, name)
    end subroutine

    subroutine test_square()
        integer, parameter :: m = 3, n = 3, lda = 3
        real(dp) :: A(lda,n)
        A = reshape([2._dp, 4._dp, -2._dp,  1._dp, -6._dp, 7._dp, &
                     1._dp, 0._dp, 2._dp], [lda,n])
        call check_factor('3x3', m, n, lda, A)
    end subroutine

    subroutine test_tall()
        integer, parameter :: m = 4, n = 2, lda = 4
        real(dp) :: A(lda,n)
        A = reshape([4._dp, 3._dp, 2._dp, 1._dp,  1._dp, 5._dp, 9._dp, 2._dp], &
                    [lda,n])
        call check_factor('4x2 tall', m, n, lda, A)
    end subroutine

    subroutine test_wide()
        integer, parameter :: m = 2, n = 5, lda = 2
        real(dp) :: A(lda,n)
        A = reshape([1._dp, 6._dp, 2._dp, 7._dp, 3._dp, 8._dp, &
                     4._dp, 9._dp, 5._dp, 10._dp], [lda,n])
        call check_factor('2x5 wide', m, n, lda, A)
    end subroutine

    subroutine test_identity()
        integer, parameter :: m = 3, n = 3, lda = 3
        real(dp) :: A(lda,n)
        A = reshape([1._dp, 0._dp, 0._dp,  0._dp, 1._dp, 0._dp, &
                     0._dp, 0._dp, 1._dp], [lda,n])
        call check_factor('3x3 identity', m, n, lda, A)
    end subroutine

    subroutine test_singular()
        integer, parameter :: m = 3, n = 3, lda = 3
        real(dp) :: A(lda,n)
        integer :: ipiv(3), info
        ! Second column is structurally zero, so the step-2 pivot is an exact
        ! zero regardless of FMA contraction in the trailing update.
        A = reshape([1._dp, 2._dp, 3._dp,  0._dp, 0._dp, 0._dp, &
                     4._dp, 5._dp, 6._dp], [lda,n])
        info = 0
        ipiv = 0
        call reclu_lu(m, n, A, lda, ipiv, info)
        call check(info == 2, 'singular info=2')
    end subroutine

    ! LAPACK-style argument checking: an invalid argument sets info to the
    ! negated argument position, and a zero-size problem is a quick return with
    ! info == 0. Exercises the public entry point (reclu_lu, or reclu_rlu under
    ! -DRECLU_TEST_RECURSIVE).
    subroutine test_argcheck()
        real(dp) :: A(1,1)
        integer  :: ipiv(1), info

        A = 1.0_dp

        info = -99
        ipiv = 0
        call reclu_lu(-1, 1, A, 1, ipiv, info)
        call check(info == -1, 'm<0 -> info=-1')

        info = -99
        call reclu_lu(1, -1, A, 1, ipiv, info)
        call check(info == -2, 'n<0 -> info=-2')

        info = -99
        call reclu_lu(3, 3, A, 2, ipiv, info)
        call check(info == -4, 'lda<m -> info=-4')

        info = -99
        call reclu_lu(0, 5, A, 1, ipiv, info)
        call check(info == 0, 'm=0 quick return')

        info = -99
        call reclu_lu(5, 0, A, 5, ipiv, info)
        call check(info == 0, 'n=0 quick return')
    end subroutine

end program test_reclu_fortran
