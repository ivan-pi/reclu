!! Micro-benchmark for the project's LU factorizations. Times the public
!! reclu_lu (unblocked) routine on a square-size sweep and, when available, the
!! recursively blocked reclu_rlu and the reference LAPACK DGETRF alongside it.
!!
!! Two level-3 BLAS kernels, DGEMM and DTRSM, are timed as well. They are the
!! building blocks of a blocked/recursive LU, so their rates are practical upper
!! bounds on what any LU built on this BLAS can reach -- and, because they come
!! from whichever BLAS was linked, they make that library's ceiling visible on
!! the same plot.
!!
!! Leading-dimension alignment can be requested through the BENCH_LU_PAD
!! environment variable:  undefined (or empty) means no rounding (lda = n), a
!! positive integer p rounds lda up to the next multiple of p (so that
!! mod(lda, p) == 0) for every size. Alignment of the columns is a known source
!! of measurement bias for SIMD kernels, so exposing it as a deliberate,
!! documented factor (rather than always lda = n) lets it be varied and
!! reported instead of hiding in the result.
program lu_bench
    use iso_fortran_env, only: dp => real64, int64
    use iso_c_binding,   only: c_int, c_double
    use reclu, only: reclu_lu, reclu_lu_flops
    use reclu_recursive, only: reclu_rlu
    use reclu_fortran, only: reclu_lu_f, reclu_lu_f4, reclu_rlu_f
    use reclu_blas, only: dtrsm, dgemm, ltri_solve
    use reclu_benchmark_utils, only: parse_args, next_reps, fill_tiled, &
        configure_accelerate_threading, set_accelerate_threading, &
        accelerate_auto_threading
    implicit none

    integer, parameter :: default_sizes(*) = [8, 12, 16, 24, 32, 48, 64, 96, &
                                              128, 192, 256, 384, 512]
    integer, parameter :: large_sizes(*)   = [128, 192, 256, 384, 512, 768, &
                                              1024, 1536, 2048, 3072, 4096]
    integer, allocatable :: sizes(:)
    real(dp) :: min_time
    logical  :: large_mode, auto_thr

    integer :: n, lda, k, pad
    integer(int64) :: last_reps
    real(dp) :: last_time
    real(dp) :: lu_flops, gemm_flops, trsm_flops

    ! Fixed operands for the DGEMM/DTRSM upper-bound kernels, (re)built per size
    ! by setup_gemm/setup_trsm and read by the gemm_wrap/trsm_wrap adapters via
    ! host association. The per-rep mutated matrix (C for DGEMM, B for DTRSM) is
    ! supplied by bench() as the usual work slice.
    real(dp), allocatable :: gemm_a(:,:), gemm_b(:,:), trsm_a(:,:)

    interface
        subroutine c_reclu_lu_naive(m, n, a, lda, ipiv, info) bind(c, name="reclu_lu_naive_c")
            import :: c_int, c_double
            integer(c_int), value         :: m, n, lda
            real(c_double), intent(inout) :: a(*)
            integer(c_int), intent(inout) :: ipiv(*)
            integer(c_int), intent(out)   :: info
        end subroutine
    end interface

#ifdef RECLU_BENCH_HAS_LAPACK
    interface
        subroutine dgetrf(m, n, a, lda, ipiv, info)
            import :: dp
            integer,  intent(in)    :: m, n, lda
            real(dp), intent(inout) :: a(lda,*)
            integer,  intent(inout) :: ipiv(*)
            integer,  intent(out)   :: info
        end subroutine
    end interface
#endif


    ! Common LU signature timed by bench(). Declared with an assumed-size
    ! a(lda,*) to match LAPACK's DGETRF exactly, so any conforming routine --
    ! module or external -- is a drop-in here without an adapter just to bridge
    ! the array shape.
    abstract interface
        subroutine lu_factor_proc(m, n, a, lda, ipiv, info)
            import :: dp
            integer,  intent(in)    :: m, n, lda
            real(dp), intent(inout) :: a(lda,*)
            integer,  intent(inout) :: ipiv(*)
            integer,  intent(out)   :: info
        end subroutine
    end interface

    call parse_args(default_sizes, sizes, min_time, &
        large=large_mode, large_sizes=large_sizes)
    pad = read_pad()
    call configure_accelerate_threading()   ! no-op off the vendor with a switch
    auto_thr = accelerate_auto_threading()

    if (pad > 0) write(*, '(A,I0,A)') &
        "# BENCH_LU_PAD = ", pad, "  (lda rounded up to a multiple of pad)"
    write(*, '(A6, 2X, A6, 2X, A, T34, A9, 2X, A12, 2X, A12)') &
        "n", "lda", "kernel", "GFLOP/s", "iters", "time(s)"
    write(*, '(A)') repeat('-', 70)

    do k = 1, size(sizes)
        n = sizes(k)
        ! Round lda up to a multiple of pad (column alignment); pad == 0 (unset)
        ! leaves lda = n.
        if (pad > 0) then
            lda = ((n + pad - 1) / pad) * pad
        else
            lda = n
        end if

        lu_flops   = reclu_lu_flops(n, n)
        gemm_flops = 2.0_dp * real(n, dp)**3
        trsm_flops = real(n, dp)**2 * real(n - 1, dp)

        if (auto_thr) call set_accelerate_threading(.false.)
        if (.not. large_mode) then
            call report(n, lda, "naive_cxx",   bench(reclu_lu_naive_wrap, n, n, lda, lu_flops))
            call report(n, lda, "reclu_f",     bench(reclu_lu_f,        n, n, lda, lu_flops))
            call report(n, lda, "reclu_f4",    bench(reclu_lu_f4,       n, n, lda, lu_flops))
            call report(n, lda, "reclu",       bench(reclu_lu,          n, n, lda, lu_flops))
        end if
        call report(n, lda, "reclu_rlu_f", bench(reclu_rlu_f_wrap,  n, n, lda, lu_flops))
        call report(n, lda, "reclu_rlu",   bench(reclu_rlu_default, n, n, lda, lu_flops))

        if (auto_thr) call set_accelerate_threading(.true.)
#ifdef RECLU_BENCH_HAS_LAPACK
        call report(n, lda, "dgetrf", bench(dgetrf, n, n, lda, lu_flops))
#endif
        ! Level-3 BLAS upper bounds (square shapes the size of the problem).
        call setup_gemm(n, lda)
        call report(n, lda, "dgemm", bench(gemm_wrap, n, n, lda, gemm_flops))
        if (.not. large_mode) then
            call setup_trsm(n, lda)
            call report(n, lda, "dtrsm", bench(trsm_wrap, n, n, lda, trsm_flops))
            if (auto_thr) call set_accelerate_threading(.false.)
            call report(n, lda, "ltri_solve", bench(ltri_solve_wrap, n, n, lda, trsm_flops))
        end if
        print '()'
    end do

contains

    ! Adapter so reclu_rlu (which carries optional blocksize/threshold knobs)
    ! matches the no-optionals lu_factor_proc interface used by bench(). The
    ! default tuning is used.
    subroutine reclu_lu_naive_wrap(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda,*)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call c_reclu_lu_naive(int(m, c_int), int(n, c_int), a, int(lda, c_int), &
            ipiv, info)
    end subroutine

    subroutine reclu_rlu_default(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda,*)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call reclu_rlu(m, n, a, lda, ipiv, info)
    end subroutine

    subroutine reclu_rlu_f_wrap(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda,*)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call reclu_rlu_f(m, n, a, lda, ipiv, info)
    end subroutine

    ! Adapter presenting a square DGEMM (C := C - A*B, all n-by-n) through the
    ! lu_factor_proc interface: `a` is the per-rep C, A and B are the fixed
    ! gemm_a/gemm_b operands. ipiv is unused; flop count is 2*n^3.
    subroutine gemm_wrap(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda,*)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call dgemm('N', 'N', m, n, n, -1.0_dp, gemm_a, lda, gemm_b, lda, &
                   1.0_dp, a, lda)
        info = 0
    end subroutine

    ! Adapter presenting a square DTRSM (solve L*X = B in place, L unit-lower
    ! n-by-n, B n-by-n) through the lu_factor_proc interface: `a` is the per-rep
    ! B, L is the fixed trsm_a operand. ipiv is unused; flop count is n^3.
    subroutine trsm_wrap(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda,*)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call dtrsm('L', 'L', 'N', 'U', m, n, 1.0_dp, trsm_a, lda, a, lda)
        info = 0
    end subroutine

    ! Adapter presenting reclu's ltri_solve on the same fixed trsm_a operand (the
    ! exact DTRSM case above, computed by the specialized routine).
    subroutine ltri_solve_wrap(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda,*)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call ltri_solve(m, n, trsm_a, lda, a, lda)
        info = 0
    end subroutine

    ! (Re)allocate and fill the fixed DGEMM operands A, B for size nn (leading
    ! dimension ld). Padding rows are filled too but never referenced.
    subroutine setup_gemm(nn, ld)
        integer, intent(in) :: nn, ld
        if (allocated(gemm_a)) deallocate(gemm_a)
        if (allocated(gemm_b)) deallocate(gemm_b)
        allocate(gemm_a(ld, nn), gemm_b(ld, nn))
        call random_number(gemm_a)
        call random_number(gemm_b)
        gemm_a = 2.0_dp * gemm_a - 1.0_dp
        gemm_b = 2.0_dp * gemm_b - 1.0_dp
    end subroutine

    ! (Re)allocate and fill the fixed DTRSM operand. Only the strictly-lower part
    ! is read (diag = 'U', unit diagonal), so random entries keep the solve
    ! well-behaved without needing an explicit diagonal.
    subroutine setup_trsm(nn, ld)
        integer, intent(in) :: nn, ld
        if (allocated(trsm_a)) deallocate(trsm_a)
        allocate(trsm_a(ld, nn))
        call random_number(trsm_a)
        trsm_a = 2.0_dp * trsm_a - 1.0_dp
    end subroutine

    ! Leading-dimension alignment from BENCH_LU_PAD: unset/empty -> 0 (lda = n);
    ! otherwise a positive integer that lda is rounded up to a multiple of. Any
    ! other value is a hard error.
    integer function read_pad() result(pad)
        character(len=64) :: val
        integer :: length, status, ios
        pad = 0
        call get_environment_variable("BENCH_LU_PAD", val, length, status)
        if (status > 0 .or. length == 0) return   ! unset, unsupported, or empty
        if (length > len(val)) then
            write(*, '(A)') "ERROR: BENCH_LU_PAD value is too long"
            error stop 1
        end if
        read(val(:length), *, iostat=ios) pad
        if (ios /= 0 .or. pad <= 0) then
            write(*, '(A)') "ERROR: BENCH_LU_PAD must be a positive integer"
            error stop 1
        end if
    end function

    subroutine report(n, lda, name, gflops)
        integer,          intent(in) :: n, lda
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: gflops
        write(*, '(I6, 2X, I6, 2X, A, T34, F9.3, 2X, I12, 2X, ES12.3)') &
            n, lda, name, gflops, last_reps, last_time
    end subroutine

    real(dp) function bench(routine, m, n, lda, flops)
        procedure(lu_factor_proc) :: routine
        integer,  intent(in) :: m, n, lda
        real(dp), intent(in) :: flops
        integer(int64), parameter :: pool_bytes = 32_int64 * 1024 * 1024
        integer(int64) :: bytes_per_mat, total_reps, t0, t1, rate
        integer :: ntiles, batch_cap, batch, i, info
        real(dp), allocatable :: work(:,:,:), tiles(:,:,:)
        integer,  allocatable :: ipiv(:)
        real(dp) :: elapsed, total_elapsed

        allocate(ipiv(min(m, n)))

        ! Cap both the random tile pool and per-batch work array to ~32 MiB so
        ! large matrices (n = 2048..8192) use only a single slice instead of GiB.
        bytes_per_mat = max(1_int64, int(lda, int64) * int(n, int64) * 8_int64)
        ntiles    = int(max(1_int64, min(16_int64, pool_bytes / bytes_per_mat)))
        batch_cap = int(max(1_int64, min(65536_int64, pool_bytes / bytes_per_mat)))

        allocate(tiles(lda, n, ntiles))
        call random_number(tiles)
        tiles = 2.0_dp * tiles - 1.0_dp

        ! One unmeasured warmup pass so thread pools / caches are initialized.
        allocate(work(lda, n, 1))
        work(:,:,1) = tiles(:,:,1)
        info = 0
        call routine(m, n, work(:,:,1), lda, ipiv, info)
        if (info /= 0) then
            write(*, '(A,1X,A,1X,I0)') "FAIL:", "factorization returned info =", info
            error stop 1
        end if

        batch = 1
        total_reps = 0_int64
        total_elapsed = 0.0_dp
        do
            if (size(work, 3) /= batch) then
                deallocate(work)
                allocate(work(lda, n, batch))
            end if
            call fill_tiled(work, tiles)   ! refill outside the timed section

            info = 0
            call system_clock(t0, rate)
            do i = 1, batch
                call routine(m, n, work(:,:,i), lda, ipiv, info)
                if (info /= 0) exit
            end do
            call system_clock(t1)

            if (info /= 0) then
                write(*, '(A,1X,A,1X,I0)') "FAIL:", "factorization returned info =", info
                error stop 1
            end if

            elapsed = real(t1 - t0, dp) / real(rate, dp)
            total_reps = total_reps + int(batch, int64)
            total_elapsed = total_elapsed + elapsed
            if (total_elapsed >= min_time) exit

            if (batch < batch_cap) then
                batch = min(batch_cap, next_reps(batch, elapsed, min_time - total_elapsed))
            end if
        end do

        last_reps = total_reps
        last_time = total_elapsed
        bench = flops * real(total_reps, dp) / (total_elapsed * 1.0e9_dp)
    end function

end program
