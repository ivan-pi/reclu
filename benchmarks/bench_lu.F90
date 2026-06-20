!! Micro-benchmark for the project's LU factorizations. Times the public
!! reclu_lu (unblocked) routine on a square-size sweep and, when available, the
!! recursively blocked reclu_rlu and the reference LAPACK DGETRF alongside it.
program lu_bench
    use iso_fortran_env, only: dp => real64, int64
    use reclu, only: reclu_lu, reclu_lu_cxx, reclu_lu_flops
    use reclu_recursive, only: reclu_rlu
    use reclu_benchmark_utils, only: parse_args, inclusive_range, next_reps, fill_tiled
    implicit none

    integer, allocatable :: sizes(:), default_sizes(:)
    real(dp) :: min_time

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

    ! Default sweep when no size range is given: do n = 8, 500, 16, i.e.
    ! 8, 24, 40, ..., 488 (standard Fortran do-loop semantics, inclusive STOP).
    default_sizes = inclusive_range(8, 500, 16)
    call parse_args(default_sizes, sizes, min_time)

    write(*, '(A6, 2X, A6, 2X, A, T34, A9, 2X, A12, 2X, A12)') &
        "n", "lda", "kernel", "GFLOP/s", "iters", "time(s)"
    write(*, '(A)') repeat('-', 70)

    do k = 1, size(sizes)
        n = sizes(k)
        lda = n

        call report(n, lda, "reclu", bench(reclu_lu, n, n, lda))
        call report(n, lda, "reclu_cxx", bench(reclu_lu_cxx, n, n, lda))
        call report(n, lda, "reclu_rlu", bench(reclu_rlu_default, n, n, lda))
#ifdef RECLU_BENCH_HAS_LAPACK
        call report(n, lda, "dgetrf", bench(dgetrf, n, n, lda, initial_reps=3))
#endif
        print '()'
    end do

contains

    ! Adapter so reclu_rlu (which carries optional blocksize/threshold knobs)
    ! matches the no-optionals lu_factor_proc interface used by bench(). The
    ! default tuning is used.
    subroutine reclu_rlu_default(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda,n)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call reclu_rlu(m, n, a, lda, ipiv, info)
    end subroutine

    subroutine report(n, lda, name, gflops)
        integer,          intent(in) :: n, lda
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: gflops
        write(*, '(I6, 2X, I6, 2X, A, T34, F9.3, 2X, I12, 2X, ES12.3)') &
            n, lda, name, gflops, last_reps, last_time
    end subroutine

    real(dp) function bench(routine, m, n, lda, initial_reps)
        procedure(lu_factor_proc) :: routine
        integer,  intent(in) :: m, n, lda
        integer,  intent(in), optional :: initial_reps
        integer,  parameter :: ntiles = 16
        real(dp), allocatable :: work(:,:,:), tiles(:,:,:)
        integer,  allocatable :: ipiv(:)
        integer(int64) :: t0, t1, rate
        integer :: reps, i, info
        real(dp) :: elapsed, flops

        allocate(ipiv(min(m,n)))
        flops = reclu_lu_flops(m, n)
        if (present(initial_reps)) then
            reps = initial_reps
        else
            reps = 1
        end if

        ! A small set of distinct random matrices, drawn once and tiled across
        ! the rep slices by fill_tiled (see reclu_benchmark_utils) so the
        ! per-rep fill is a cheap copy rather than a full random_number pass.
        allocate(tiles(lda, n, ntiles))
        call random_number(tiles)
        tiles = 2.0_dp * tiles - 1.0_dp

        do
            if (allocated(work)) deallocate(work)
            allocate(work(lda, n, reps))
            call fill_tiled(work, tiles)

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
            if (elapsed >= min_time .or. reps >= huge(reps)) exit
            reps = next_reps(reps, elapsed, min_time)
        end do

        last_reps = reps
        last_time = elapsed
        bench = flops * real(reps, dp) / (elapsed * 1.0e9_dp)
    end function

end program
