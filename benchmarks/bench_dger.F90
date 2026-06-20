program bench_dger
    !! Micro-benchmark for the rank-1 trailing-update kernels, timed in the
    !! in-place (m, n, a, lda, x, y, incy) form they run in inside reclu_lu. The
    !! sweep uses square contiguous blocks (lda = n, incy = 1); the strided
    !! incy /= 1 / lda > m paths are covered for correctness in
    !! test/test_rank1_update.F90.
    use iso_fortran_env, only: dp => real64, int64
    use reclu_rank1_update_kernels, only: rank1_update_kernel, &
        dger_nested, dger_dc, dger_col, dger_forall, dger_blas, dger_c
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
    integer  :: n, k, i, j

    ! Set by the timing helper, read by `report` (host association) so the
    ! iteration count and wall time behind each rate can be printed too.
    integer  :: last_reps
    real(dp) :: last_time

    call parse_args(default_sizes, sizes, min_time)

    ! --- Correctness checks ---
    ! Reference A_ref(i,j) = -x(i)*y(j) (all kernels start from a zeroed block).
    allocate(A(3,4), A_ref(3,4), x(3), y(4))
    x = [1.0_dp, 2.0_dp, 3.0_dp]
    y = [1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp]
    do j = 1, 4
        do i = 1, 3
            A_ref(i,j) = -x(i)*y(j)
        end do
    end do

    call check("dger_nested", dger_nested, A, A_ref, x, y)
    call check("dger_dc",     dger_dc,     A, A_ref, x, y)
    call check("dger_col",    dger_col,    A, A_ref, x, y)
    call check("dger_forall", dger_forall, A, A_ref, x, y)
    call check("dger_blas",   dger_blas,   A, A_ref, x, y)
    call check("dger_c",      dger_c,      A, A_ref, x, y)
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

        call report(n, "dger_blas",   bench(dger_blas,   A, x, y))
        call report(n, "dger_c",      bench(dger_c,      A, x, y))
        call report(n, "dger_nested", bench(dger_nested, A, x, y))
        call report(n, "dger_col",    bench(dger_col,    A, x, y))
        call report(n, "dger_dc",     bench(dger_dc,     A, x, y))
        call report(n, "dger_forall", bench(dger_forall, A, x, y))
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

    ! Times `routine` on a square contiguous block (lda = n, incy = 1).
    real(dp) function bench(routine, a, x, y)
        procedure(rank1_update_kernel) :: routine
        real(dp), intent(inout) :: a(:,:)
        real(dp), intent(in)    :: x(:), y(:)
        integer(int64) :: t0, t1, rate
        integer        :: reps, i, m, n
        real(dp)       :: elapsed
        m = size(a,1); n = size(a,2)
        reps = 1
        do
            a = 0.0_dp
            call system_clock(t0, rate)
            do i = 1, reps
                call routine(m, n, a, m, x, y, 1)
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= min_time .or. reps >= huge(reps)) exit
            reps = next_reps(reps, elapsed, min_time)
        end do
        last_reps = reps
        last_time = elapsed
        bench = 2.0_dp * m * n * reps / (elapsed * 1.0e9_dp)
    end function

    subroutine check(name, kernel, a, expected, x, y)
        character(len=*), intent(in)   :: name
        procedure(rank1_update_kernel) :: kernel
        real(dp), intent(inout) :: a(:,:)
        real(dp), intent(in)    :: expected(:,:), x(:), y(:)
        real(dp) :: err
        a = 0.0_dp
        call kernel(size(a,1), size(a,2), a, size(a,1), x, y, 1)
        err = maxval(abs(a - expected))
        if (err > check_tol) then
            write(*, '(A,1X,A,1X,ES12.5)') "FAIL:", trim(name), err
            error stop 1
        end if
    end subroutine

end program
