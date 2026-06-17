program rank1_update
    use iso_fortran_env, only: dp => real64, int64
    implicit none

    integer, parameter :: sizes(*) = [5, 10, 20, 50, 100, 200, 500]

    real(dp), allocatable :: A(:,:), x(:), y(:)
    real(dp) :: alpha
    integer  :: n, k, i

    abstract interface
        subroutine sger_t(alpha, a, x, y)
            import :: dp
            real(dp), intent(in)    :: alpha, x(:), y(:)
            real(dp), intent(inout) :: a(:,:)
        end subroutine
    end interface

    alpha = 1.0_dp

    ! --- Correctness check on 3x4 ---
    allocate(A(3,4), x(3), y(4))
    x = [1, 2, 3]; y = [1, 2, 3, 4]
    print '(A)', "Correctness check (3x4):"
    A = 0; call sger_dc(alpha,A,x,y);      print '(4(F8.3))', (A(i,:), i=1,3)
    A = 0; call sger_arr(alpha,A,x,y);     print '(4(F8.3))', (A(i,:), i=1,3)
    A = 0; call sger_mm(alpha,A,x,y);      print '(4(F8.3))', (A(i,:), i=1,3)
    A = 0; call sger_reshape(alpha,A,x,y); print '(4(F8.3))', (A(i,:), i=1,3)
    deallocate(A, x, y)
    print '()'

    ! --- Benchmark sweep ---
    print '(A6, 4(A14))', "n", "sger_dc", "sger_arr", "sger_mm", "sger_reshape"
    print '(A6, 4(A14))', " ", "(GFLOP/s)", "(GFLOP/s)", "(GFLOP/s)", "(GFLOP/s)"
    print '(A)', repeat("-", 62)

    do k = 1, size(sizes)
        n = sizes(k)
        allocate(A(n,n), x(n), y(n))
        do i = 1, n
            x(i) = real(i, dp)
            y(i) = real(i, dp)
        end do

        write(*, '(I6)', advance='no') n
        call bench(sger_dc,      alpha, A, x, y)
        call bench(sger_arr,     alpha, A, x, y)
        call bench(sger_mm,      alpha, A, x, y)
        call bench(sger_reshape, alpha, A, x, y)
        write(*, '()')

        deallocate(A, x, y)
    end do

contains

    ! Double the number of reps until 500 ms of wall time is accumulated,
    ! then report average GFLOP/s (2 flops per element: one multiply, one add).
    subroutine bench(routine, alpha, a, x, y)
        procedure(sger_t) :: routine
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

    ! do concurrent loops
    subroutine sger_dc(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: i, j
        do concurrent (i=1:size(a,1), j=1:size(a,2))
            a(i,j) = a(i,j) + alpha * x(i) * y(j)
        end do
    end subroutine

    ! array syntax with spread
    subroutine sger_arr(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        a = a + alpha * spread(x, 2, size(a,2)) &
                      * spread(y, 1, size(a,1))
    end subroutine

    ! matmul via pointer reshape (avoids temporary allocation)
    subroutine sger_mm(alpha, a, x, y)
        real(dp), intent(in)           :: alpha
        real(dp), intent(in),   target :: x(:), y(:)
        real(dp), intent(inout)        :: a(:,:)
        real(dp), pointer :: x2(:,:), y2T(:,:)
        x2 (1:size(x), 1:1      ) => x
        y2T(1:1,       1:size(y)) => y
        a = a + alpha * matmul(x2, y2T)
    end subroutine

    ! matmul with reshape + transpose
    subroutine sger_reshape(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        associate(x2 => reshape(x, [size(x), 1]), &
                  y2 => reshape(y, [size(y), 1]))
            a = a + alpha * matmul(x2, transpose(y2))
        end associate
    end subroutine

end program
