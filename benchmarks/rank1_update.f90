program rank1_update
    use iso_fortran_env, only: dp => real64, int64
    implicit none

    integer, parameter :: sizes(*) = [5, 10, 20, 50, 100, 200, 500]
    real(dp), parameter :: check_tol = 1.0e-12_dp

    real(dp), allocatable :: A(:,:), A_ref(:,:), x(:), y(:)
    real(dp) :: alpha
    integer  :: n, k, i

#ifdef RECLU_BENCH_HAS_BLAS
    interface
        subroutine dger(m, n, alpha, x, incx, y, incy, a, lda)
            import :: dp
            integer,  intent(in)    :: m, n, incx, incy, lda
            real(dp), intent(in)    :: alpha, x(*), y(*)
            real(dp), intent(inout) :: a(lda,*)
        end subroutine
    end interface
#endif

    abstract interface
        subroutine rank1_update_kernel(alpha, a, x, y)
            import :: dp
            real(dp), intent(in)    :: alpha, x(:), y(:)
            real(dp), intent(inout) :: a(:,:)
        end subroutine
    end interface

    alpha = 1.0_dp

    ! --- Correctness check on 3x4 ---
    allocate(A(3,4), A_ref(3,4), x(3), y(4))
    x = [1.0_dp, 2.0_dp, 3.0_dp]
    y = [1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp]

    A_ref = 0.0_dp
    call dger_dc(alpha, A_ref, x, y)

#ifdef RECLU_BENCH_HAS_BLAS
    A = 0.0_dp
    call dger(3, 4, alpha, x, 1, y, 1, A, 3)
    call assert_close("dger", A, A_ref, check_tol)
#endif
    A = 0.0_dp
    call dger_dc(alpha, A, x, y)
    call assert_close("dger_dc", A, A_ref, check_tol)

    A = 0.0_dp
    call dger_arr(alpha, A, x, y)
    call assert_close("dger_arr", A, A_ref, check_tol)

    A = 0.0_dp
    call dger_mm(alpha, A, x, y)
    call assert_close("dger_mm", A, A_ref, check_tol)

    A = 0.0_dp
    call dger_reshape(alpha, A, x, y)
    call assert_close("dger_reshape", A, A_ref, check_tol)

    deallocate(A, A_ref, x, y)

    ! --- Benchmark sweep ---
#ifdef RECLU_BENCH_HAS_BLAS
    print '(A6, 5(A14))', "n", "dger", "dger_dc", "dger_arr", "dger_mm", "dger_reshape"
    print '(A6, 5(A14))', " ", "(GFLOP/s)", "(GFLOP/s)", "(GFLOP/s)", "(GFLOP/s)", "(GFLOP/s)"
    print '(A)', repeat("-", 76)
#else
    print '(A6, 4(A14))', "n", "dger_dc", "dger_arr", "dger_mm", "dger_reshape"
    print '(A6, 4(A14))', " ", "(GFLOP/s)", "(GFLOP/s)", "(GFLOP/s)", "(GFLOP/s)"
    print '(A)', repeat("-", 62)
#endif

    do k = 1, size(sizes)
        n = sizes(k)
        allocate(A(n,n), x(n), y(n))
        do i = 1, n
            x(i) = real(i, dp)
            y(i) = real(i, dp)
        end do

        write(*, '(I6)', advance='no') n
#ifdef RECLU_BENCH_HAS_BLAS
        call bench_blas(n, n, alpha, A, n, x, 1, y, 1)
#endif
        call bench(dger_dc,      alpha, A, x, y)
        call bench(dger_arr,     alpha, A, x, y)
        call bench(dger_mm,      alpha, A, x, y)
        call bench(dger_reshape, alpha, A, x, y)
        write(*, '()')

        deallocate(A, x, y)
    end do

contains

    ! Timing harness for BLAS dger: uses the full BLAS calling convention so
    ! non-unit incx/incy can be passed without any intervening copy.
#ifdef RECLU_BENCH_HAS_BLAS
    subroutine bench_blas(m, n, alpha, a, lda, x, incx, y, incy)
        integer,  intent(in)    :: m, n, incx, incy, lda
        real(dp), intent(in)    :: alpha, x(*), y(*)
        real(dp), intent(inout) :: a(lda,*)

        integer(int64) :: t0, t1, rate
        integer        :: reps, i
        real(dp)       :: elapsed, gflops

        reps = 1
        do
            a(1:m, 1:n) = 0.0_dp
            call system_clock(t0, rate)
            do i = 1, reps
                call dger(m, n, alpha, x, incx, y, incy, a, lda)
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= 0.5_dp) exit
            reps = reps * 2
        end do

        gflops = 2.0_dp * m * n * reps / (elapsed * 1.0e9_dp)
        write(*, '(F14.3)', advance='no') gflops
    end subroutine
#endif

    ! Double the number of reps until 500 ms of wall time is accumulated,
    ! then report average GFLOP/s (2 flops per element: one multiply, one add).
    subroutine bench(routine, alpha, a, x, y)
        procedure(rank1_update_kernel) :: routine
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)

        integer(int64) :: t0, t1, rate
        integer        :: reps, i
        real(dp)       :: elapsed, gflops

        reps = 1
        do
            a = 0.0_dp
            call system_clock(t0, rate)
            do i = 1, reps
                call routine(alpha, a, x, y)
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= 0.5_dp) exit
            reps = reps * 2
        end do

        gflops = 2.0_dp * size(a,1) * size(a,2) * reps / (elapsed * 1.0e9_dp)
        write(*, '(F14.3)', advance='no') gflops
    end subroutine

    subroutine assert_close(name, got, expected, tol)
        character(*), intent(in) :: name
        real(dp), intent(in) :: got(:,:), expected(:,:), tol
        real(dp) :: err

        err = maxval(abs(got - expected))
        if (err > tol) then
            write(*, '(A,1X,A,1X,ES12.5)') "Correctness check failed for", trim(name), err
            error stop 1
        end if
    end subroutine

    ! do concurrent loops
    subroutine dger_dc(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: i, j
        do concurrent (i=1:size(a,1), j=1:size(a,2))
            a(i,j) = a(i,j) + alpha * x(i) * y(j)
        end do
    end subroutine

    ! array syntax with spread
    subroutine dger_arr(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        a = a + alpha * spread(x, 2, size(a,2)) &
                      * spread(y, 1, size(a,1))
    end subroutine

    ! Wrapper for procedure-argument compatibility; target attribute on
    ! dummy arguments is not part of the abstract interface.
    subroutine dger_mm(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        call dger_mm_impl(alpha, a, x, y)
    end subroutine

    ! matmul via pointer reshape (avoids temporary allocation)
    subroutine dger_mm_impl(alpha, a, x, y)
        real(dp), intent(in)           :: alpha
        real(dp), intent(in),   target :: x(:), y(:)
        real(dp), intent(inout)        :: a(:,:)
        real(dp), pointer :: x2(:,:), y2T(:,:)
        x2 (1:size(x), 1:1      ) => x
        y2T(1:1,       1:size(y)) => y
        a = a + alpha * matmul(x2, y2T)
    end subroutine

    ! matmul with reshape + transpose
    subroutine dger_reshape(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        associate(x2 => reshape(x, [size(x), 1]), &
                  y2 => reshape(y, [size(y), 1]))
            a = a + alpha * matmul(x2, transpose(y2))
        end associate
    end subroutine

end program
