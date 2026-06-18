!! Micro-benchmark for the project's LU factorizations. Times the public
!! reclu_lu (unblocked) routine on a square-size sweep and, when available, the
!! recursively blocked reclu_rlu and the reference LAPACK DGETRF alongside it.
program lu_bench
    use iso_fortran_env, only: dp => real64, int64
    use reclu, only: reclu_lu, reclu_lu_cxx, reclu_lu_flops
#ifdef RECLU_BENCH_HAS_RECURSIVE
    use reclu_recursive, only: reclu_rlu
#endif
    implicit none

    real(dp), parameter :: default_min_time = 0.5_dp
    integer, allocatable :: sizes(:)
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

    call parse_command_line(sizes, min_time)

    write(*, '(A6, 2X, A6, 2X, A, T34, A9, 2X, A12, 2X, A12)') &
        "n", "lda", "kernel", "GFLOP/s", "iters", "time(s)"
    write(*, '(A)') repeat('-', 70)

    do k = 1, size(sizes)
        n = sizes(k)
        lda = n

        call report(n, lda, "reclu", bench(reclu_lu, n, n, lda))
        call report(n, lda, "reclu_cxx", bench(reclu_lu_cxx, n, n, lda))
#ifdef RECLU_BENCH_HAS_RECURSIVE
        call report(n, lda, "reclu_rlu", bench(reclu_rlu_default, n, n, lda))
#endif
#ifdef RECLU_BENCH_HAS_LAPACK
        call report(n, lda, "dgetrf", bench(dgetrf, n, n, lda, initial_reps=3))
#endif
        print '()'
    end do

contains

#ifdef RECLU_BENCH_HAS_RECURSIVE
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
#endif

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
        real(dp), allocatable :: work(:,:,:)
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

    subroutine parse_command_line(sizes, min_time)
        integer, allocatable, intent(out) :: sizes(:)
        real(dp),            intent(out) :: min_time
        integer :: argc, i, npos, positional(3)
        character(len=128) :: arg

        min_time = default_min_time
        argc = command_argument_count()
        npos = 0

        i = 1
        do while (i <= argc)
            call get_command_argument(i, arg)
            select case (trim(arg))
            case ('-h', '--help')
                call print_usage()
                stop
            case ('--min-time')
                i = i + 1
                if (i > argc) call fail("missing value after --min-time")
                call get_command_argument(i, arg)
                call parse_min_time(arg, min_time)
            case default
                if (index(arg, '--min-time=') == 1) then
                    call parse_min_time(arg(len('--min-time=') + 1:), min_time)
                else
                    npos = npos + 1
                    if (npos > size(positional)) then
                        call fail("expected size range as START STOP STEP")
                    end if
                    call parse_integer(arg, positional(npos))
                end if
            end select
            i = i + 1
        end do

        if (npos == 0) then
            call build_sizes(8, 500, 16, sizes)
        else if (npos == 3) then
            call build_sizes(positional(1), positional(2), positional(3), sizes)
        else
            call fail("expected size range as START STOP STEP")
        end if
    end subroutine

    subroutine build_sizes(first, last, step, sizes)
        integer,              intent(in)  :: first, last, step
        integer, allocatable, intent(out) :: sizes(:)
        integer :: count, i, n

        if (step == 0) call fail("size step must be nonzero")

        count = 0
        n = first
        do while ((step > 0 .and. n < last) .or. (step < 0 .and. n > last))
            if (n <= 0) call fail("benchmark sizes must be positive integers")
            count = count + 1
            n = n + step
        end do

        if (count == 0) call fail("size range is empty")

        allocate(sizes(count))
        n = first
        do i = 1, count
            sizes(i) = n
            n = n + step
        end do
    end subroutine

    subroutine parse_min_time(text, min_time)
        character(len=*), intent(in)  :: text
        real(dp),         intent(out) :: min_time
        integer :: ios

        read(text, *, iostat=ios) min_time
        if (ios /= 0 .or. min_time <= 0.0_dp) then
            call fail("expected a positive real value for --min-time")
        end if
    end subroutine

    subroutine parse_integer(text, n)
        character(len=*), intent(in)  :: text
        integer,          intent(out) :: n
        integer :: ios

        read(text, *, iostat=ios) n
        if (ios /= 0) then
            call fail("expected integer size-range values")
        end if
    end subroutine

    subroutine print_usage()
        write(*, '(A)') "Usage: bench_lu [--min-time SECONDS] [START STOP STEP]"
        write(*, '(A)') "Sizes use Python range semantics: START, START+STEP, ..., STOP excluded."
        write(*, '(A)') "Defaults: sizes = 8 500 16 (i.e. 8, 24, 40, ..., 496), min-time = 0.5 s"
    end subroutine

    subroutine fail(message)
        character(len=*), intent(in) :: message

        write(*, '(A,1X,A)') "ERROR:", trim(message)
        call print_usage()
        error stop 1
    end subroutine

end program
