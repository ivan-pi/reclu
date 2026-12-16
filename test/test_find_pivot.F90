program test_find_pivot
    !! Correctness tests for the find_pivot kernels. Every kernel must return
    !! the 1-based index of the largest-magnitude entry (ties to the first),
    !! and 0 for an empty array. Adapted from a standalone driver.
    use iso_fortran_env, only: dp => real64
    use reclu_pivot_kernels, only: find_pivot_proc, find_pivot_maxloc, &
        find_pivot_runmax, find_pivot_reclu, find_pivot_cmp, &
        find_pivot_chunk8, find_pivot_chunk16, find_pivot_chunk32
    use reclu_pivot_kernels, only: find_pivot_idamax
    use reclu_pivot_kernels, only: find_pivot_c
    implicit none

    call test(find_pivot_maxloc, "find_pivot_maxloc")
    call test(find_pivot_runmax, "find_pivot_runmax")
    call test(find_pivot_reclu,  "find_pivot_reclu")
    call test(find_pivot_cmp,    "find_pivot_cmp")
    call test(find_pivot_chunk8,  "find_pivot_chunk8")
    call test(find_pivot_chunk16, "find_pivot_chunk16")
    call test(find_pivot_chunk32, "find_pivot_chunk32")
    call test(find_pivot_idamax, "find_pivot_idamax")
    call test(find_pivot_c,      "find_pivot_c")

    print '(A)', "All find_pivot tests passed."

contains

    subroutine test(find_pivot, name)
        procedure(find_pivot_proc)   :: find_pivot
        character(len=*), intent(in) :: name

        real(dp), allocatable :: x(:)
        integer :: res, i

        print '(A)', "testing "//trim(name)

        ! 3-elements
        x = [1, 3, 2]
        res = find_pivot(x, size(x))
        if (res /= 2) error stop 1

        ! 2-elements
        x = [2, 1]
        res = find_pivot(x, size(x))
        if (res /= 1) error stop 2

        ! 2-elements with duplicate (first wins)
        x = [7, 7]
        res = find_pivot(x, size(x))
        if (res /= 1) error stop 3

        ! Empty array
        x = [real(dp) ::]
        res = find_pivot(x, size(x))
        if (res /= 0) error stop 4

        ! 4-elements
        x = [1, 3, 5, 2]
        res = find_pivot(x, size(x))
        if (res /= 3) error stop 5

        ! 4-elements with duplicate (first wins)
        x = [1, 5, 5, 2]
        res = find_pivot(x, size(x))
        if (res /= 2) error stop 6

        ! 8-elements
        x = [-4, -5, 0, 3, 4, 5, 6, 8]
        res = find_pivot(x, size(x))
        if (res /= 8) then
            print *, "res = ", res
            error stop 7
        end if

        ! 8-elements
        x = [-4, -5, -9, 3, 4, 5, 6, 8]
        res = find_pivot(x, size(x))
        if (res /= 3) error stop 8

        ! 5-elements
        x = [-4, -5, -9, 3, 12]
        res = find_pivot(x, size(x))
        if (res /= 5) error stop 9

        ! 6-elements
        x = [-4, -5, -9, 3, 12, 10]
        res = find_pivot(x, size(x))
        if (res /= 5) error stop 10

        ! 7-elements
        x = [-4, -5, -9, 3, 12, 10, 13]
        res = find_pivot(x, size(x))
        if (res /= 7) error stop 11

        ! 3-elements, last-two are equal (first wins)
        x = [1, 3, 3]
        res = find_pivot(x, size(x))
        if (res /= 2) error stop 12

        ! 13-elements, sweep the max across each lane of a wide vector body
        x = [-4, -5, -9, 3, 4, 5, 6, 8, 11, 2, 3, 4, 5]
        res = find_pivot(x, size(x))
        if (res /= 9) error stop 13

        x = [-4, -5, -9, 3, 4, 5, 6, 8, 2, 11, 3, 4, 5]
        res = find_pivot(x, size(x))
        if (res /= 10) error stop 14

        x = [-4, -5, -9, 3, 4, 5, 6, 8, 2, 3, 11, 4, 5]
        res = find_pivot(x, size(x))
        if (res /= 11) error stop 15

        x = [-4, -5, -9, 3, 4, 5, 6, 8, 2, 3, 4, 11, 5]
        res = find_pivot(x, size(x))
        if (res /= 12) error stop 16

        x = [-4, -5, -9, 3, 4, 5, 6, 8, 2, 3, 4, 5, 11]
        res = find_pivot(x, size(x))
        if (res /= 13) error stop 17

        ! 1-element
        x = [1.0_dp]
        res = find_pivot(x, size(x))
        if (res /= 1) error stop 18

        ! 32-elements, max hidden in the middle
        x = [(real(i, dp), i = 1, 32)]
        x(17) = -42
        res = find_pivot(x, size(x))
        if (res /= 17) error stop 19

        ! 32-elements, all zero (first wins)
        x(1:32) = 0.0_dp
        res = find_pivot(x, size(x))
        if (res /= 1) error stop 20

        ! Sweep all lengths 1..65 with max placed at every lane + tie-breaking
        block
            integer :: len, pos
            do len = 1, 65
                if (allocated(x)) deallocate(x)
                allocate(x(len))
                x = 1.0_dp
                ! Earliest tie wins across all equal values
                res = find_pivot(x, len)
                if (res /= 1) error stop 101
                ! Sweep single strict maximum across start/middle/end positions
                do pos = 1, len, max(1, len / 7)
                    x = 0.5_dp
                    x(pos) = -2.0_dp
                    if (pos < len) x(len) = 2.0_dp   ! tie at tail: earlier pos must win
                    res = find_pivot(x, len)
                    if (res /= pos) error stop 102
                end do
                ! Subnormal values must not flush to zero
                x = 1.0e-316_dp
                x(len) = -5.0e-316_dp
                res = find_pivot(x, len)
                if (res /= len) error stop 103
            end do
        end block

        ! Random test against the maxloc reference
        if (allocated(x)) deallocate(x)
        allocate(x(100))
        call random_number(x)
        x = x - 0.5_dp
        res = find_pivot(x, size(x))
        associate(tr => maxloc(abs(x), dim=1))
            if (res /= tr) error stop 100
        end associate

    end subroutine

end program
