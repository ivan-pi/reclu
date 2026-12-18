program bench_dger
    !! Micro-benchmark for the rank-1 trailing-update kernels, timed in the
    !! in-place (m, n, a, lda, x, y, incy) form they run in inside reclu_lu. The
    !! sweep uses square contiguous blocks (lda = n, incy = 1); the strided
    !! incy /= 1 / lda > m paths are covered for correctness in
    !! test/test_rank1_update.F90.
    use iso_fortran_env, only: dp => real64, int64
    use reclu_rank1_update_kernels, only: rank1_update_kernel, &
        dger_nested, dger_dc, dger_col, dger_forall, dger_blas, dger_c
    use reclu_benchmark_utils, only: parse_args, next_reps, sample_stats, &
        configure_blas_threading, print_bench_header, report_bench_row
    implicit none

    ! Default size sweep: the rank-1 update is on the unblocked path most for
    ! N < 100, so concentrate there with one larger point for reference. (Used
    ! when no size range is given on the command line; see reclu_benchmark_utils
    ! for the START STOP STRIDE option.)
    integer, parameter :: default_sizes(*) = [10, 15, 20, 30, 50, 75, &
                                              100, 150, 200, 300, 500]
    integer, allocatable :: sizes(:)
    real(dp) :: min_time
    real(dp), parameter :: check_tol = 1.0e-12_dp

    real(dp), allocatable :: A(:,:), A_ref(:,:), x(:), y(:)
    integer  :: n, k, i, j

    ! Set by the timing helper, read by `report` (host association) so the
    ! iteration count and wall time behind each rate can be printed too.
    integer  :: last_reps
    real(dp) :: last_time

#if defined(RECLU_USE_ISPC)
    ! Experimental ISPC kernel (experiments/ispc/update_ispc.ispc, symbol
    ! dger_ispc_). Same shape as rank1_update_kernel, so it benches alongside the
    ! shipped kernels; only present when the library is built with RECLU_USE_ISPC.
    interface
        subroutine dger_ispc(m, n, a, lda, x, y, incy)
            import :: dp
            integer,  intent(in)    :: m, n, lda, incy
            real(dp), intent(in)    :: x(m), y(*)
            real(dp), intent(inout) :: a(lda,*)
        end subroutine
    end interface
#endif

    call parse_args(default_sizes, sizes, min_time)
    call configure_blas_threading()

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
#if defined(RECLU_USE_ISPC)
    call check("dger_ispc",   dger_ispc,   A, A_ref, x, y)
#endif
    print '(A)', "All correctness checks passed."
    deallocate(A, A_ref, x, y)
    print '()'

    ! --- Benchmark sweep ---
    ! One result per line: n, kernel name, GFLOP/s, the auto-scaled iteration
    ! count, and the total elapsed time.
    call print_bench_header("GFLOP/s", "iters")

    ! Mirror the LU panel's memory layout: the n x n trailing block, the pivot
    ! column (x) and the pivot row (y) are all slices of one (n+1) x (n+1) matrix.
    ! So x is contiguous (incx = 1) but y is read with stride lda = n+1, exactly
    ! as in reclu_lu -- unlike a separate contiguous y (incy = 1), which has a
    ! different cache pattern. bench() works the block A(2:,2:) with the pivot
    ! column A(2:,1) and pivot row A(1,2:).
    do k = 1, size(sizes)
        n = sizes(k)
        allocate(A(n+1, n+1))
        do i = 1, n
            A(i+1, 1) = real(i, dp)   ! pivot column (contiguous x)
            A(1, i+1) = real(i, dp)   ! pivot row    (strided y, stride lda)
        end do

        call report(n, "dger_blas",   bench(dger_blas,   n+1, A))
        call report(n, "dger_c",      bench(dger_c,      n+1, A))
#if defined(RECLU_USE_ISPC)
        call report(n, "dger_ispc",   bench(dger_ispc,   n+1, A))
#endif
        call report(n, "dger_nested", bench(dger_nested, n+1, A))
        call report(n, "dger_col",    bench(dger_col,    n+1, A))
        call report(n, "dger_dc",     bench(dger_dc,     n+1, A))
        call report(n, "dger_forall", bench(dger_forall, n+1, A))
        print '()'

        deallocate(A)
    end do

contains

    subroutine report(n, name, gflops)
        integer,          intent(in) :: n
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: gflops
        call report_bench_row(n, name, gflops, last_reps, last_time)
    end subroutine

    ! Times `routine` on the nb x nb trailing block A(2:lda,2:lda), with the
    ! pivot column A(2,1) (contiguous) and pivot row A(1,2) (stride lda) -- the
    ! in-place, aliased layout reclu_lu uses. amat is taken assumed-size with an
    ! explicit leading dimension so passing the element addresses needs no copy.
    real(dp) function bench(routine, lda, amat)
        procedure(rank1_update_kernel) :: routine
        integer, intent(in)     :: lda
        real(dp), intent(inout) :: amat(lda,*)
        integer, parameter :: NSAMP = 5
        integer(int64) :: t0, t1, rate
        integer        :: reps, i, s, nb
        real(dp)       :: elapsed, sample_target, samples(NSAMP), med_t, iqr_pct
        nb = lda - 1
        ! Unmeasured warmup
        amat(2:lda, 2:lda) = 0.0_dp
        call routine(nb, nb, amat(2,2), lda, amat(2,1), amat(1,2), lda)

        sample_target = min_time / real(NSAMP, dp)
        reps = 1
        do
            amat(2:lda, 2:lda) = 0.0_dp   ! reset the block; pivot row/col persist
            call system_clock(t0, rate)
            do i = 1, reps
                call routine(nb, nb, amat(2,2), lda, amat(2,1), amat(1,2), lda)
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= sample_target .or. reps >= huge(reps)) exit
            reps = next_reps(reps, elapsed, sample_target)
        end do

        samples(1) = elapsed / real(reps, dp)
        do s = 2, NSAMP
            amat(2:lda, 2:lda) = 0.0_dp
            call system_clock(t0, rate)
            do i = 1, reps
                call routine(nb, nb, amat(2,2), lda, amat(2,1), amat(1,2), lda)
            end do
            call system_clock(t1)
            samples(s) = real(t1 - t0, dp) / (real(rate, dp) * real(reps, dp))
        end do

        call sample_stats(samples, NSAMP, med_t, iqr_pct)
        last_reps = reps * NSAMP
        last_time = med_t * real(reps * NSAMP, dp)
        if (med_t > 0.0_dp) then
            bench = 2.0_dp * real(nb, dp) * real(nb, dp) / (med_t * 1.0e9_dp)
        else
            bench = 0.0_dp
        end if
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
