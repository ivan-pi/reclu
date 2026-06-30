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
!! environment variable: undefined (or empty) means no rounding (lda = n), a
!! positive integer p rounds lda up to the next multiple of p (so that
!! mod(lda, p) == 0) for every size. Alignment of the columns is a known source
!! of measurement bias for SIMD kernels, so exposing it as a deliberate,
!! documented factor (rather than always lda = n) lets it be varied and
!! reported instead of hiding in the result.
program lu_bench
    use iso_fortran_env, only: dp => real64, int64
#ifdef RECLU_BENCH_HAS_ACCELERATE
    use, intrinsic :: iso_c_binding, only: c_int
#endif
    use reclu, only: reclu_lu, reclu_lu_cxx, reclu_lu_flops
    use reclu_recursive, only: reclu_rlu, dtrsm, dgemm
    use reclu_benchmark_utils, only: parse_args, inclusive_range, next_reps, fill_tiled
    implicit none

    integer, allocatable :: sizes(:), default_sizes(:)
    real(dp) :: min_time

    integer :: n, lda, k, pad
    integer :: last_reps
    real(dp) :: last_time
    real(dp) :: lu_flops, gemm_flops, trsm_flops

    ! Fixed operands for the DGEMM/DTRSM upper-bound kernels, (re)built per size
    ! by setup_gemm/setup_trsm and read by the gemm_wrap/trsm_wrap adapters via
    ! host association. The per-rep mutated matrix (C for DGEMM, B for DTRSM) is
    ! supplied by bench() as the usual work slice.
    real(dp), allocatable :: gemm_a(:,:), gemm_b(:,:), trsm_a(:,:)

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

#ifdef RECLU_BENCH_HAS_ACCELERATE
    ! Apple Accelerate's threading control (thread_api.h). BLASSetThreading sets
    ! the mode and returns 0 on success (nonzero on failure); BLASGetThreading
    ! takes no argument and returns the current mode. The enum mirrors
    ! BLASThreading_t -- note Accelerate offers only a binary choice (single- vs
    ! multi-threaded), not an explicit thread count.
    enum, bind(c)
        enumerator :: BLAS_THREADING_MULTI_THREADED = 0
        enumerator :: BLAS_THREADING_SINGLE_THREADED
        enumerator :: BLAS_THREADING_MAX_OPTIONS
    end enum

    interface
        function BLASSetThreading(threading) result(status) &
                bind(c, name="BLASSetThreading")
            import :: c_int
            integer(c_int), value :: threading
            integer(c_int) :: status
        end function
        function BLASGetThreading() result(threading) &
                bind(c, name="BLASGetThreading")
            import :: c_int
            integer(c_int) :: threading
        end function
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

    ! Default sweep when no size range is given: do n = 8, 500, 16, i.e.
    ! 8, 24, 40, ..., 488 (standard Fortran do-loop semantics, inclusive STOP).
    default_sizes = inclusive_range(8, 500, 16)
    call parse_args(default_sizes, sizes, min_time)
    pad = read_pad()

#ifdef RECLU_BENCH_HAS_ACCELERATE
    call configure_accelerate_threading()
#endif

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

        ! Flop counts shared by the run: the LU count is the same for every LU
        ! factorization of this n-by-n matrix, so compute it once. The GEMM and
        ! TRSM counts are the exact operation counts of the square shapes timed
        ! below (TRSM is unit-diagonal, hence n^2*(n-1), not n^3).
        lu_flops   = reclu_lu_flops(n, n)
        gemm_flops = 2.0_dp * real(n, dp)**3
        trsm_flops = real(n, dp)**2 * real(n - 1, dp)

        call report(n, lda, "reclu", bench(reclu_lu, n, n, lda, lu_flops))
        call report(n, lda, "reclu_cxx", bench(reclu_lu_cxx, n, n, lda, lu_flops))
        call report(n, lda, "reclu_rlu", bench(reclu_rlu_default, n, n, lda, lu_flops))
#ifdef RECLU_BENCH_HAS_LAPACK
        call report(n, lda, "dgetrf", bench(dgetrf, n, n, lda, lu_flops, initial_reps=3))
#endif
        ! Level-3 BLAS upper bounds (square shapes the size of the problem).
        call setup_gemm(n, lda)
        call report(n, lda, "dgemm", &
            bench(gemm_wrap, n, n, lda, gemm_flops, initial_reps=3))
        call setup_trsm(n, lda)
        call report(n, lda, "dtrsm", &
            bench(trsm_wrap, n, n, lda, trsm_flops, initial_reps=3))
        print '()'
    end do

contains

    ! Adapter so reclu_rlu (which carries optional blocksize/threshold knobs)
    ! matches the no-optionals lu_factor_proc interface used by bench(). The
    ! default tuning is used.
    subroutine reclu_rlu_default(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda,*)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call reclu_rlu(m, n, a, lda, ipiv, info)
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

#ifdef RECLU_BENCH_HAS_ACCELERATE
    ! Pin Apple Accelerate's BLAS/LAPACK threading mode so the timings are
    ! reproducible rather than at the mercy of Accelerate's runtime default.
    ! Accelerate exposes only a binary choice, so this fixes *whether* it threads
    ! (single- vs multi-threaded), not how many threads multi-threaded mode uses.
    ! Controlled by BENCH_LU_ACCELERATE_THREADING = single (default) | multi; the
    ! mode actually set is echoed as a "#" comment line above the table.
    subroutine configure_accelerate_threading()
        character(len=*), parameter :: var = "BENCH_LU_ACCELERATE_THREADING"
        character(len=64) :: val
        character(len=16) :: label
        integer :: length, status, rc
        integer(c_int) :: mode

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

    subroutine report(n, lda, name, gflops)
        integer,          intent(in) :: n, lda
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: gflops
        write(*, '(I6, 2X, I6, 2X, A, T34, F9.3, 2X, I12, 2X, ES12.3)') &
            n, lda, name, gflops, last_reps, last_time
    end subroutine

    real(dp) function bench(routine, m, n, lda, flops, initial_reps)
        procedure(lu_factor_proc) :: routine
        integer,  intent(in) :: m, n, lda
        real(dp), intent(in) :: flops
        integer,  intent(in), optional :: initial_reps
        integer,  parameter :: ntiles = 16
        real(dp), allocatable :: work(:,:,:), tiles(:,:,:)
        integer,  allocatable :: ipiv(:)
        integer(int64) :: t0, t1, rate
        integer :: reps, i, info
        real(dp) :: elapsed

        allocate(ipiv(min(m,n)))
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
