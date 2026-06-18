! Unit tests for the row-interchange helpers used by the recursive drivers:
!   apply_perm (reclu_recursive) and laswp (reclu_relapack).
!
! Both apply a *sequence* of swaps in LAPACK DLASWP order: for i = 1..np swap
! rows i and ipiv(i) across all columns. They are not a permutation-by-map, so
! the inverse of a sequence is the same swaps applied in reverse order, not the
! inverse permutation. The tests therefore check fixed/known cases and agreement
! with an independent row-order reference rather than a forward/inverse round
! trip. Failures stop with a distinct code per test (error stop 1, 2, 3).
program test_permutation

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu_recursive, only: apply_perm
    use reclu_relapack, only: laswp
    implicit none

    integer, parameter :: szs(*) = [1, 2, 4, 8, 16, 32]
    integer :: k, n

    ! --- Test 1: identity pivots leave the block untouched -------------------
    block
        real(dp) :: a(4,3), a0(4,3)
        integer :: ipiv(4), i
        call fill(a0)
        do i = 1, 4
            ipiv(i) = i
        end do
        a = a0
        call apply_perm(4, ipiv, a, 4, 3)
        if (.not. all(a == a0)) error stop 1
        a = a0
        call laswp(3, a, 4, 4, ipiv)
        if (.not. all(a == a0)) error stop 1
    end block

    ! --- Test 2: a hand-worked swap sequence --------------------------------
    block
        ! Rows tagged with the value 10*i + j so each row is identifiable.
        real(dp), parameter :: a0(4,2) = reshape( &
            [11._dp, 21._dp, 31._dp, 41._dp, &
             12._dp, 22._dp, 32._dp, 42._dp], [4,2])
        ! ipiv = [3,3,4] applied to row order 1,2,3,4:
        !   i=1 swap 1,3 -> 3,2,1,4
        !   i=2 swap 2,3 -> 3,1,2,4
        !   i=3 swap 3,4 -> 3,1,4,2
        real(dp), parameter :: expected(4,2) = reshape( &
            [31._dp, 11._dp, 41._dp, 21._dp, &
             32._dp, 12._dp, 42._dp, 22._dp], [4,2])
        integer, parameter :: ipiv(3) = [3, 3, 4]
        real(dp) :: a(4,2)
        a = a0
        call apply_perm(3, ipiv, a, 4, 2)
        if (.not. all(a == expected)) error stop 2
        a = a0
        call laswp(2, a, 4, 3, ipiv)
        if (.not. all(a == expected)) error stop 2
    end block

    ! --- Test 3: agreement with an independent row-order reference ----------
    do k = 1, size(szs)
        n = szs(k)
        block
            real(dp), allocatable :: a(:,:), aperm(:,:), aref(:,:)
            integer, allocatable :: ipiv(:), order(:)
            integer :: i, j, ip, tmp
            allocate(a(n,n), aperm(n,n), aref(n,n), ipiv(n), order(n))
            call fill(a)
            call randpiv(ipiv, n)   ! valid LAPACK pivots: ipiv(i) in [i, n]

            ! Track which original row ends up in each position by applying the
            ! same swaps to an index array, then gather the reference block.
            do i = 1, n
                order(i) = i
            end do
            do i = 1, n
                ip = ipiv(i)
                tmp = order(i); order(i) = order(ip); order(ip) = tmp
            end do
            do j = 1, n
                do i = 1, n
                    aref(i,j) = a(order(i), j)
                end do
            end do

            aperm = a
            call apply_perm(n, ipiv, aperm, n, n)
            if (.not. all(aperm == aref)) error stop 3

            aperm = a
            call laswp(n, aperm, n, n, ipiv)
            if (.not. all(aperm == aref)) error stop 3

            deallocate(a, aperm, aref, ipiv, order)
        end block
    end do

    print *, "TEST PASSED"

contains

    !> Fill with a distinct value per entry (10*i + j) for exact comparisons.
    subroutine fill(a)
        real(dp), intent(out) :: a(:,:)
        integer :: i, j
        do j = 1, size(a,2)
            do i = 1, size(a,1)
                a(i,j) = real(10*i + j, dp)
            end do
        end do
    end subroutine

    !> Random valid LAPACK pivot sequence: ipiv(i) drawn uniformly from [i, n].
    subroutine randpiv(ipiv, n)
        integer, intent(out) :: ipiv(:)
        integer, intent(in) :: n
        integer :: i
        real(dp) :: r
        do i = 1, n
            call random_number(r)
            ipiv(i) = min(n, i + int(r * real(n - i + 1, dp)))
        end do
    end subroutine

end program test_permutation
