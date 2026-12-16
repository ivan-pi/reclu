! Unit tests for ltri_solve (reclu_blas), the specialized in-place
! unit-lower triangular solve replacing DTRSM('L','L','N','U', t, r, 1.0, ...)
! in the recursive LU drivers, and for both of its direct kernels
! (ltri_solve_rank1, ltri_solve_dot), which are complete solves in their own
! right and are checked over the full size sweep, not just the base-case
! orders.
!
! Checks, over a sweep of triangle orders t (direct-kernel sizes, recursion
! sizes, ragged and power-of-two) and RHS counts r:
!   1. agreement with an independent column-by-column forward substitution,
!      to a tolerance that allows for the different summation order of the
!      DGEMM-based recursion;
!   2. that only the strictly lower triangle of A is read: the diagonal and
!      upper part are seeded with NaN, which would propagate into the result
!      and fail test 1 if touched;
!   3. the sub-block case (lda > t, ldb > t) with live data in the padding
!      rows/columns, which must come through untouched.
! Failures stop with a distinct code per check.
program test_ltri_solve

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
    use reclu_blas, only: ltri_solve, ltri_solve_c, ltri_solve_blk, &
        ltri_solve_rank1, ltri_solve_dot, ltri_solve_proc
    implicit none

    integer, parameter :: ts(*) = [1, 2, 3, 7, 8, 15, 16, 17, 24, 31, 32, &
                                   33, 48, 63, 64, 65, 100, 128, 200]
    integer, parameter :: rs(*) = [1, 2, 3, 4, 5, 8, 13, 16, 32, 40]
    integer :: it, ir

    call random_seed()

    do it = 1, size(ts)
        do ir = 1, size(rs)
            ! Tight leading dimensions and sub-block strides, for the
            ! recursive driver and both direct kernels.
            call check_case("ltri_solve", ltri_solve, ts(it), rs(ir), pad=0)
            call check_case("ltri_solve", ltri_solve, ts(it), rs(ir), pad=7)
            call check_case("ltri_solve_c", ltri_solve_c, ts(it), rs(ir), pad=0)
            call check_case("ltri_solve_c", ltri_solve_c, ts(it), rs(ir), pad=7)
            call check_case("ltri_solve_blk", ltri_solve_blk, &
                ts(it), rs(ir), pad=0)
            call check_case("ltri_solve_blk", ltri_solve_blk, &
                ts(it), rs(ir), pad=7)
            call check_case("ltri_solve_rank1", ltri_solve_rank1, &
                ts(it), rs(ir), pad=0)
            call check_case("ltri_solve_rank1", ltri_solve_rank1, &
                ts(it), rs(ir), pad=7)
            call check_case("ltri_solve_dot", ltri_solve_dot, &
                ts(it), rs(ir), pad=0)
            call check_case("ltri_solve_dot", ltri_solve_dot, &
                ts(it), rs(ir), pad=7)
        end do
    end do

    print *, "TEST PASSED"

contains

    subroutine check_case(name, solve, t, r, pad)
        character(len=*), intent(in) :: name
        procedure(ltri_solve_proc) :: solve
        integer, intent(in) :: t, r, pad

        real(dp), allocatable :: A(:,:), B(:,:), Bref(:,:), Bpad(:,:)
        real(dp) :: nan, tol, scale
        integer :: lda, ldb, i, j, k

        lda = t + pad
        ldb = t + pad
        allocate(A(lda, t), B(ldb, r + pad), Bref(ldb, r + pad), &
            Bpad(ldb, r + pad))

        ! L entries in [-1, 1]: the magnitude bound partial pivoting guarantees
        ! for the multipliers, so the solve is representative and well-behaved.
        call random_number(A)
        A = 2.0_dp * A - 1.0_dp

        ! Everything ltri_solve must not read is NaN: diagonal, upper
        ! triangle, and the padding rows of A.
        nan = ieee_value(1.0_dp, ieee_quiet_nan)
        do j = 1, t
            do i = 1, min(j, lda)
                A(i, j) = nan
            end do
        end do
        A(t+1:, :) = nan

        call random_number(B)
        B = 2.0_dp * B - 1.0_dp
        Bpad = B                     ! remember padding rows/columns
        Bref = B

        ! Independent reference: plain column-by-column forward substitution
        ! reading only the strictly lower part of A.
        do j = 1, r
            do k = 1, t - 1
                do i = k + 1, t
                    Bref(i, j) = Bref(i, j) - A(i, k) * Bref(k, j)
                end do
            end do
        end do

        call solve(t, r, A, lda, B, ldb)

        ! 1./2. Agreement with the reference (NaN from a stray read of the
        ! seeded entries fails this comparison too). The recursion sums in
        ! DGEMM order, so allow a modest multiple of eps scaled by the data.
        scale = max(1.0_dp, maxval(abs(Bref(1:t, 1:r))))
        tol = 50.0_dp * epsilon(1.0_dp) * real(max(t, 8), dp) * scale
        do j = 1, r
            do i = 1, t
                if (.not. (abs(B(i, j) - Bref(i, j)) <= tol)) then
                    print *, "mismatch in ", name, ": t=", t, " r=", r, &
                        " pad=", pad, " at (", i, ",", j, "): ", B(i, j), &
                        " vs ", Bref(i, j)
                    error stop 1
                end if
            end do
        end do

        ! 3. Padding rows below B and columns beyond r are untouched.
        if (pad > 0) then
            if (.not. all(B(t+1:, :) == Bpad(t+1:, :))) error stop 2
            if (.not. all(B(1:t, r+1:) == Bpad(1:t, r+1:))) error stop 3
        end if

        deallocate(A, B, Bref, Bpad)
    end subroutine check_case

end program test_ltri_solve
