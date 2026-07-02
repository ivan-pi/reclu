program bench_ltri_solve
    !! Micro-benchmark for the unit-lower triangular solve, in the in-place
    !! (t, r, A, lda, B, ldb) form it runs in inside the recursive LU. Compares
    !! the BLAS DTRSM against reclu's recursive ltri_solve driver, the iterative
    !! blocked ltri_solve_blk, and both direct kernels (ltri_solve_rank1,
    !! ltri_solve_dot), so the base-case kernel choice (RECLU_LTRI_KERNEL), the
    !! recursive-vs-blocked question, and the crossover against the vendor DTRSM
    !! can all be located on the target machine.
    !!
    !! When the linked BLAS is Apple Accelerate, its threading mode is pinned at
    !! startup (single-threaded by default, like bench_lu) so the vendor DTRSM
    !! row is timed on the same single core as reclu's kernels rather than
    !! against Accelerate's multi-threaded default -- otherwise the comparison
    !! is one core versus many. Override with BENCH_LTRI_ACCELERATE_THREADING.
    !!
    !! The sweep uses square problems (order t = n with r = n right-hand
    !! sides, lda = ldb = n), matching bench_lu's dtrsm row; the strided
    !! lda/ldb > t paths are covered for correctness in test/test_ltri_solve.
    !! The rate is (t-1)*t*r flops per solve, the exact count of the
    !! unit-diagonal solve (same convention as bench_lu).
    !!
    !! A solve consumes its right-hand sides, so unlike the rank-1 update in
    !! bench_dger it cannot be re-applied to the same block: repeated
    !! application of L^{-1} grows the values exponentially. Each timed batch
    !! therefore runs over a pool of pre-filled B slices, each solved exactly
    !! once, and the pool is refilled (outside the timed section) between
    !! batches until the accumulated time reaches min_time. The pool is sized
    !! at ~8 MiB so a batch is long enough to time cleanly, while the refill
    !! stays a plain copy from a few random tiles (see fill_tiled).
    use iso_fortran_env, only: dp => real64, int64
    use reclu_blas, only: dtrsm, ltri_solve, ltri_solve_blk, &
        ltri_solve_rank1, ltri_solve_dot, ltri_solve_proc
    use reclu_benchmark_utils, only: parse_args, fill_tiled
    implicit none

#ifdef RECLU_BENCH_HAS_ACCELERATE
#include "accelerate_thread_api.inc"
#endif

    ! Default size sweep: the solve runs on the recursion's small triangles
    ! (orders 16, 32, 64, ...) most of the time, so concentrate there, with
    ! larger points to show the recursion-into-DGEMM regime.
    integer, parameter :: default_sizes(*) = [8, 16, 24, 32, 48, 64, 96, &
                                              128, 192, 256]
    integer, allocatable :: sizes(:)
    real(dp) :: min_time
    real(dp), parameter :: check_tol = 1.0e-12_dp

    real(dp), allocatable :: L(:,:)
    integer :: n, k, i, j

    ! Set by the timing helper, read by `report` (host association) so the
    ! solve count and wall time behind each rate can be printed too.
    integer(int64) :: last_solves
    real(dp)       :: last_time

    call parse_args(default_sizes, sizes, min_time)

#ifdef RECLU_BENCH_HAS_ACCELERATE
    call configure_accelerate_threading()
#endif

    ! --- Correctness checks ---
    ! All variants against an independent forward substitution, on a size that
    ! exercises both a ragged base case and one recursion level of the driver.
    call check("dtrsm",            dtrsm_wrap)
    call check("ltri_solve",       ltri_solve)
    call check("ltri_solve_blk",   ltri_solve_blk)
    call check("ltri_solve_rank1", ltri_solve_rank1)
    call check("ltri_solve_dot",   ltri_solve_dot)
    print '(A)', "All correctness checks passed."
    print '()'

    ! --- Benchmark sweep ---
    write(*, '(A6, 2X, A, T28, A9, 2X, A12, 2X, A12)') &
        "n", "kernel", "GFLOP/s", "solves", "time(s)"
    write(*, '(A)') repeat('-', 64)

    do k = 1, size(sizes)
        n = sizes(k)
        ! Fixed unit-lower operand: random entries in [-1, 1], the magnitude
        ! bound partial pivoting guarantees. Only the strictly lower part is
        ! read (unit diagonal), so no explicit diagonal is needed.
        allocate(L(n, n))
        call random_number(L)
        L = 2.0_dp * L - 1.0_dp

        call report(n, "dtrsm",            bench(dtrsm_wrap,       n))
        call report(n, "ltri_solve",       bench(ltri_solve,       n))
        call report(n, "ltri_solve_blk",   bench(ltri_solve_blk,   n))
        call report(n, "ltri_solve_rank1", bench(ltri_solve_rank1, n))
        call report(n, "ltri_solve_dot",   bench(ltri_solve_dot,   n))
        print '()'

        deallocate(L)
    end do

contains

#ifdef RECLU_BENCH_HAS_ACCELERATE
    ! Pin Apple Accelerate's BLAS threading so the vendor DTRSM row is timed on
    ! one core, matching reclu's single-threaded kernels (Accelerate's default
    ! is multi-threaded, which would otherwise be one-core-vs-many). Accelerate
    ! offers only single/multi, not a thread count. Controlled by
    ! BENCH_LTRI_ACCELERATE_THREADING = single (default) | multi.
    subroutine configure_accelerate_threading()
        character(len=*), parameter :: var = "BENCH_LTRI_ACCELERATE_THREADING"
        character(len=64) :: val
        character(len=16) :: label
        integer :: length, status, rc, mode

        mode  = BLAS_THREADING_SINGLE_THREADED
        label = "single-threaded"
        call get_environment_variable(var, val, length, status)
        if (status == 0 .and. length > 0) then
            select case (trim(adjustl(val)))
            case ("single", "single-threaded")
                mode  = BLAS_THREADING_SINGLE_THREADED
                label = "single-threaded"
            case ("multi", "multi-threaded")
                mode  = BLAS_THREADING_MULTI_THREADED
                label = "multi-threaded"
            case default
                write(*, '(A)') "ERROR: "//var//" must be 'single' or 'multi'"
                error stop 1
            end select
        end if

        rc = BLASSetThreading(mode)
        if (rc /= 0) then
            write(*, '(A,I0)') "ERROR: BLASSetThreading failed with status ", rc
            error stop 1
        end if
        write(*, '(A)') "# Accelerate threading = "//trim(label)
    end subroutine
#endif

    ! DTRSM presented through the ltri_solve interface: the exact case the LU
    ! drivers issue ('L','L','N','U', alpha = 1), so all variants time the
    ! same operation.
    subroutine dtrsm_wrap(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)
        call dtrsm('L', 'L', 'N', 'U', t, r, 1.0_dp, A, lda, B, ldb)
    end subroutine

    subroutine report(n, name, gflops)
        integer,          intent(in) :: n
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: gflops
        write(*, '(I6, 2X, A, T28, F9.2, 2X, I12, 2X, ES12.3)') &
            n, name, gflops, last_solves, last_time
    end subroutine

    ! Times `solve` on the fixed n x n unit-lower operand L (host association)
    ! with n right-hand sides per solve, over a pool of pre-filled B slices as
    ! described in the header. Returns GFLOP/s.
    real(dp) function bench(solve, n) result(gflops)
        procedure(ltri_solve_proc) :: solve
        integer, intent(in) :: n

        integer,        parameter :: ntiles = 16
        integer(int64), parameter :: pool_bytes = 8_int64 * 1024 * 1024

        real(dp), allocatable :: work(:,:,:), tiles(:,:,:)
        integer(int64) :: t0, t1, rate, solves
        integer  :: nslices, s
        real(dp) :: elapsed, flops

        ! Pool of B slices: ~8 MiB, at least 8 slices so a batch amortizes the
        ! timer calls even when one slice is large.
        nslices = int(max(8_int64, &
            pool_bytes / max(1_int64, int(n, int64) * n * 8)))
        allocate(work(n, n, nslices), tiles(n, n, min(ntiles, nslices)))
        call random_number(tiles)
        tiles = 2.0_dp * tiles - 1.0_dp

        flops = real(n - 1, dp) * real(n, dp) * real(n, dp)
        solves = 0
        elapsed = 0.0_dp
        do
            call fill_tiled(work, tiles)   ! refill outside the timed section
            call system_clock(t0, rate)
            do s = 1, nslices
                call solve(n, n, L, n, work(:,:,s), n)
            end do
            call system_clock(t1)
            elapsed = elapsed + real(t1 - t0, dp) / real(rate, dp)
            solves = solves + nslices
            if (elapsed >= min_time) exit
        end do

        last_solves = solves
        last_time = elapsed
        gflops = flops * real(solves, dp) / (elapsed * 1.0e9_dp)
    end function

    ! Correctness: `solve` against a plain column-by-column forward
    ! substitution on a fixed ragged case (t = 29 spans one recursion level of
    ! the driver plus a ragged base case; r = 7 exercises the JB tail paths).
    subroutine check(name, solve)
        character(len=*), intent(in) :: name
        procedure(ltri_solve_proc) :: solve

        integer, parameter :: t = 29, r = 7
        real(dp) :: A(t, t), B(t, r), Bref(t, r), err
        integer :: i, jc, kc

        call random_number(A)
        A = 2.0_dp * A - 1.0_dp
        call random_number(B)
        B = 2.0_dp * B - 1.0_dp
        Bref = B

        do jc = 1, r
            do kc = 1, t - 1
                do i = kc + 1, t
                    Bref(i, jc) = Bref(i, jc) - A(i, kc) * Bref(kc, jc)
                end do
            end do
        end do

        call solve(t, r, A, t, B, t)

        err = maxval(abs(B - Bref)) / max(1.0_dp, maxval(abs(Bref)))
        if (err > check_tol) then
            write(*, '(A,1X,A,1X,ES12.5)') "FAIL:", trim(name), err
            error stop 1
        end if
    end subroutine

end program
