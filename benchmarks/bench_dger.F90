program bench_dger
    use iso_fortran_env, only: dp => real64, int64
    use reclu_rank1_update_kernels, only: rank1_update_kernel, dger_nested, dger_col, &
        dger_dc, dger_forall, dger_arr, dger_elem, dger_pack, dger_ptr_matmul, &
        dger_reshape, dger_c
    use reclu_benchmark_utils, only: parse_args, next_reps
    implicit none

    ! Default size sweep: the rank-1 update is on the unblocked path most for
    ! N < 100, so concentrate there with one larger point for reference. (Used
    ! when no size range is given on the command line; see reclu_benchmark_utils
    ! for the START STOP STRIDE option.)
    integer, parameter :: default_sizes(*) = [10, 20, 40, 60, 80, 100, 200]
    integer, allocatable :: sizes(:)
    real(dp) :: min_time
    real(dp), parameter :: check_tol = 1.0e-12_dp

    real(dp), allocatable :: A(:,:), A_ref(:,:), x(:), y(:)
    real(dp) :: alpha
    integer  :: n, k, i

    ! Set by the timing helpers, read by `report` (host association) so the
    ! iteration count and wall time behind each rate can be printed too.
    integer  :: last_reps
    real(dp) :: last_time

    interface
        subroutine dger(m, n, alpha, x, incx, y, incy, a, lda)
            import :: dp
            integer,  intent(in)    :: m, n, incx, incy, lda
            real(dp), intent(in)    :: alpha, x(*), y(*)
            real(dp), intent(inout) :: a(lda,*)
        end subroutine
    end interface

    call parse_args(default_sizes, sizes, min_time)

    ! dger_c is now subtract-only (A -= x*y^T, the DGETF2 update); driving every
    ! variant -- and the reference BLAS DGER -- with alpha = -1 keeps the
    ! correctness comparison consistent across all of them.
    alpha = -1.0_dp

    ! --- Correctness checks ---
    allocate(A(3,4), A_ref(3,4), x(3), y(4))
    x = [1.0_dp, 2.0_dp, 3.0_dp]
    y = [1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp]
    A_ref = 0.0_dp
    call dger_dc(alpha, A_ref, x, y)

    A = 0.0_dp; call dger(3,4,alpha,x,1,y,1,A,3)
    call assert_close("dger",         A, A_ref, check_tol)
    A = 0.0_dp; call dger_c(alpha, A, x, y)
    call assert_close("dger_c",       A, A_ref, check_tol)
    A = 0.0_dp; call dger_nested(alpha,A,x,y);  call assert_close("dger_nested",  A, A_ref, check_tol)
    A = 0.0_dp; call dger_col(alpha,A,x,y);     call assert_close("dger_col",     A, A_ref, check_tol)
    A = 0.0_dp; call dger_dc(alpha,A,x,y);      call assert_close("dger_dc",      A, A_ref, check_tol)
    A = 0.0_dp; call dger_forall(alpha,A,x,y);  call assert_close("dger_forall",  A, A_ref, check_tol)
    A = 0.0_dp; call dger_arr(alpha,A,x,y);     call assert_close("dger_arr",     A, A_ref, check_tol)
    A = 0.0_dp; call dger_elem(alpha,A,x,y);    call assert_close("dger_elem",    A, A_ref, check_tol)
    A = 0.0_dp; call dger_pack(alpha,A,x,y);    call assert_close("dger_pack",    A, A_ref, check_tol)
    A = 0.0_dp; call dger_ptr_matmul(alpha,A,x,y); call assert_close("dger_ptr_matmul", A, A_ref, check_tol)
    A = 0.0_dp; call dger_reshape(alpha,A,x,y); call assert_close("dger_reshape", A, A_ref, check_tol)
    print '(A)', "All correctness checks passed."
    deallocate(A, A_ref, x, y)
    print '()'

    ! --- Benchmark sweep ---
    ! One result per line: n, kernel name, GFLOP/s, the auto-scaled iteration
    ! count, and the total elapsed time.
    write(*, '(A6, 2X, A, T28, A9, 2X, A12, 2X, A12)') &
        "n", "kernel", "GFLOP/s", "iters", "time(s)"
    write(*, '(A)') repeat('-', 64)

    do k = 1, size(sizes)
        n = sizes(k)
        allocate(A(n,n), x(n), y(n))
        do i = 1, n
            x(i) = real(i, dp)
            y(i) = real(i, dp)
        end do

        ! The whole-array spread/reshape variants (dger_arr, dger_elem,
        ! dger_pack, dger_reshape) and the pointer-remap matmul (dger_ptr_matmul)
        ! materialize m*n temporaries and are an order of magnitude slower than
        ! the loop-based kernels on every compiler tested, so they dominate the
        ! sweep runtime (they need the most reps to reach min_time) while telling
        ! us nothing new. They stay in the correctness checks above for coverage
        ! but are left out of the timed sweep.
        call report(n, "dger",         bench_blas(n, n, alpha, A, n, x, 1, y, 1))
        call report(n, "dger_c",       bench(dger_c,      alpha, A, x, y))
        call report(n, "dger_nested",  bench(dger_nested,  alpha, A, x, y))
        call report(n, "dger_col",     bench(dger_col,     alpha, A, x, y))
        call report(n, "dger_dc",      bench(dger_dc,      alpha, A, x, y))
        call report(n, "dger_forall",  bench(dger_forall,  alpha, A, x, y))
        print '()'

        deallocate(A, x, y)
    end do

contains

    subroutine report(n, name, gflops)
        integer,          intent(in) :: n
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: gflops
        write(*, '(I6, 2X, A, T28, F9.2, 2X, I12, 2X, ES12.3)') &
            n, name, gflops, last_reps, last_time
    end subroutine

    real(dp) function bench(routine, alpha, a, x, y)
        procedure(rank1_update_kernel) :: routine
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer(int64) :: t0, t1, rate
        integer        :: reps, i
        real(dp)       :: elapsed
        reps = 1
        do
            a = 0.0_dp
            call system_clock(t0, rate)
            do i = 1, reps
                call routine(alpha, a, x, y)
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= min_time .or. reps >= huge(reps)) exit
            reps = next_reps(reps, elapsed, min_time)
        end do
        last_reps = reps
        last_time = elapsed
        bench = 2.0_dp * size(a,1) * size(a,2) * reps / (elapsed * 1.0e9_dp)
    end function

    ! Uses the full BLAS calling convention so non-unit incx/incy need no copy.
    real(dp) function bench_blas(m, n, alpha, a, lda, x, incx, y, incy)
        integer,  intent(in)    :: m, n, incx, incy, lda
        real(dp), intent(in)    :: alpha, x(*), y(*)
        real(dp), intent(inout) :: a(lda,*)
        integer(int64) :: t0, t1, rate
        integer        :: reps, i
        real(dp)       :: elapsed
        reps = 1
        do
            a(1:m, 1:n) = 0.0_dp
            call system_clock(t0, rate)
            do i = 1, reps
                call dger(m, n, alpha, x, incx, y, incy, a, lda)
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= min_time .or. reps >= huge(reps)) exit
            reps = next_reps(reps, elapsed, min_time)
        end do
        last_reps = reps
        last_time = elapsed
        bench_blas = 2.0_dp * m * n * reps / (elapsed * 1.0e9_dp)
    end function

    subroutine assert_close(name, got, expected, tol)
        character(*), intent(in) :: name
        real(dp), intent(in) :: got(:,:), expected(:,:), tol
        real(dp) :: err
        err = maxval(abs(got - expected))
        if (err > tol) then
            write(*, '(A,1X,A,1X,ES12.5)') "FAIL:", trim(name), err
            error stop 1
        end if
    end subroutine

end program
