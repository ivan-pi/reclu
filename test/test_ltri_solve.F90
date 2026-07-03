program test_ltri_solve

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu_recursive, only: ltri_solve, dtrsm
    implicit none

    integer :: failures = 0

    call seed_rng(2024)

    call test_case(0, 5, 1, 5, 't=0, r=5')
    call test_case(5, 0, 5, 1, 't=5, r=0')
    call test_case(1, 1, 1, 1, '1x1')
    call test_case(4, 3, 4, 4, '4x3 contiguous')
    call test_case(7, 5, 9, 10, '7x5 padded')
    call test_case(16, 8, 20, 19, '16x8 padded')
    call test_case(17, 9, 21, 24, '17x9 padded')
    call test_case(9, 17, 12, 20, '9x17 wide padded')
    call test_case(23, 13, 29, 27, '23x13 blocked remainder')
    call test_case(32, 1, 35, 32, '32x1 padded')

    if (failures == 0) then
        print '(A)', 'All ltri_solve tests passed.'
    else
        write(*,'(I0,A)') failures, ' ltri_solve test(s) FAILED.'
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
    end subroutine check

    subroutine seed_rng(val)
        integer, intent(in) :: val
        integer :: sz, i
        integer, allocatable :: seed(:)
        call random_seed(size=sz)
        allocate(seed(sz))
        seed = [(val + i*7, i = 1, sz)]
        call random_seed(put=seed)
    end subroutine seed_rng

    subroutine make_unit_lower(A, t)
        real(dp), intent(out) :: A(:,:)
        integer, intent(in) :: t
        integer :: i

        A = 0.0_dp
        if (t <= 0) return

        call random_number(A(1:t, 1:t))
        A(1:t, 1:t) = 2.0_dp * A(1:t, 1:t) - 1.0_dp
        do i = 1, t
            A(i, i) = 1.0_dp
            if (i < t) A(i, i+1:t) = 0.0_dp
        end do
    end subroutine make_unit_lower

    subroutine test_case(t, r, lda, ldb, name)
        integer, intent(in) :: t, r, lda, ldb
        character(*), intent(in) :: name
        real(dp), allocatable :: A(:,:), B(:,:), Bref(:,:)
        real(dp) :: err, tol

        allocate(A(max(lda, 1), max(t, 1)))
        allocate(B(max(ldb, 1), max(r, 1)))
        allocate(Bref(max(ldb, 1), max(r, 1)))

        call make_unit_lower(A, t)
        call random_number(B)
        B = 2.0_dp * B - 1.0_dp
        Bref = B

        call ltri_solve(t, r, A, lda, B, ldb)
        call dtrsm('L', 'L', 'N', 'U', t, r, 1.0_dp, A, lda, Bref, ldb)

        err = 0.0_dp
        err = maxval(abs(B - Bref))
        tol = max(1, t) * 100.0_dp * epsilon(1.0_dp)
        write(*,'(2X,A,2X,A,ES10.3,2X,A,ES10.3)') trim(name), 'err=', err, 'tol=', tol
        call check(err <= tol, name)
    end subroutine test_case

end program test_ltri_solve
