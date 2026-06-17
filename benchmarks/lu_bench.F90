program lu_bench
    !! Micro-benchmark for the project's unblocked LU factorization. Times the
    !! public reclu_lu routine on a square-size sweep and, when LAPACK is
    !! available, prints a side-by-side reference DGETRF result too.
    use iso_fortran_env, only: dp => real64, int64
    use reclu, only: reclu_lu, reclu_lu_flops
    implicit none

    integer, parameter :: sizes(*) = [10, 20, 50, 100, 200, 500, 1000]
    real(dp), parameter :: min_time = 0.5_dp

    integer :: n, lda, k
    integer :: last_reps
    real(dp) :: last_time

#ifdef RECLU_BENCH_HAS_LAPACK
    interface
        subroutine dgetrf(m, n, a, lda, ipiv, info)
            import :: dp
            integer,  intent(in)    :: m, n, lda
            real(dp), intent(inout) :: a(lda,n)
            integer,  intent(inout) :: ipiv(*)
            integer,  intent(out)   :: info
        end subroutine
    end interface
#endif

    abstract interface
        subroutine lu_factor_proc(m, n, a, lda, ipiv, info)
            import :: dp
            integer,  intent(in)    :: m, n, lda
            real(dp), intent(inout) :: a(lda,n)
            integer,  intent(inout) :: ipiv(*)
            integer,  intent(out)   :: info
        end subroutine
    end interface

    write(*, '(A6, 2X, A6, 2X, A, T34, A9, 2X, A12, 2X, A12)') &
        "n", "lda", "kernel", "GFLOP/s", "iters", "time(s)"
    write(*, '(A)') repeat('-', 70)

    do k = 1, size(sizes)
        n = sizes(k)
        lda = n

        call report(n, lda, "reclu", bench(reclu_lu, n, n, lda))
#ifdef RECLU_BENCH_HAS_LAPACK
        call report(n, lda, "dgetrf", bench(dgetrf, n, n, lda))
#endif
        print '()'
    end do

contains

    subroutine report(n, lda, name, gflops)
        integer,          intent(in) :: n, lda
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: gflops
        write(*, '(I6, 2X, I6, 2X, A, T34, F9.3, 2X, I12, 2X, ES12.3)') &
            n, lda, name, gflops, last_reps, last_time
    end subroutine

    real(dp) function bench(routine, m, n, lda)
        procedure(lu_factor_proc) :: routine
        integer,  intent(in) :: m, n, lda
        real(dp), allocatable :: work(:,:,:)
        integer,  allocatable :: ipiv(:)
        integer(int64) :: t0, t1, rate
        integer :: reps, i, info
        real(dp) :: elapsed, flops

        allocate(ipiv(min(m,n)))
        flops = reclu_lu_flops(m, n)
        reps = 1

        do
            if (allocated(work)) deallocate(work)
            allocate(work(lda, n, reps))
            call random_number(work)
            work = 2.0_dp * work - 1.0_dp

            info = 0
            call system_clock(t0, rate)
            do i = 1, reps
                call routine(m, n, work(:,:,i), lda, ipiv, info)
                if (info /= 0) exit
            end do
            call system_clock(t1)

            if (info /= 0) then
                write(*, '(A,1X,A,1X,I0)') "FAIL:", "factorization returned info =", info
                error stop 1
            end if

            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= min_time .or. reps > huge(reps) / 2) exit
            reps = reps * 2
        end do

        last_reps = reps
        last_time = elapsed
        bench = flops * real(reps, dp) / (elapsed * 1.0e9_dp)
    end function

end program
