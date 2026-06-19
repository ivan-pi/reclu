module reclu_benchmark_utils
    !! Shared command-line helpers for the standalone micro-benchmark drivers
    !! (bench_idamax, bench_idamax_tri, bench_dger).
    !!
    !! Built once as an object library (reclu_benchmark_utils) and consumed by
    !! the individual benchmark executables. It parses an optional
    !! `--min-time SECONDS` flag and an optional positional `START STOP STRIDE`
    !! size range. Unlike bench_lu/bench_crossover (which use Python range
    !! semantics, STOP excluded), the range here is INCLUSIVE: STOP is visited
    !! when the stride lands on it exactly. With no range given, the caller's
    !! built-in default size list is used.
    use iso_fortran_env, only: dp => real64
    implicit none
    private

    public :: parse_size_args, build_sizes_inclusive

contains

    !! Parse the command line for `--min-time SECONDS` and an optional positional
    !! `START STOP STRIDE` size range. With no range, `default_sizes` is copied
    !! into `sizes`; `--help`/`-h` prints usage and stops the program.
    subroutine parse_size_args(default_sizes, sizes, min_time)
        integer,              intent(in)  :: default_sizes(:)
        integer, allocatable, intent(out) :: sizes(:)
        real(dp),             intent(out) :: min_time
        integer :: argc, i, npos, positional(3)
        character(len=128) :: arg

        min_time = 0.5_dp
        argc = command_argument_count()
        npos = 0

        i = 1
        do while (i <= argc)
            call get_command_argument(i, arg)
            select case (trim(arg))
            case ('-h', '--help')
                call print_size_usage()
                stop
            case ('--min-time')
                i = i + 1
                if (i > argc) call size_fail("missing value after --min-time")
                call get_command_argument(i, arg)
                call parse_size_real(arg, min_time)
            case default
                if (index(arg, '--min-time=') == 1) then
                    call parse_size_real(arg(len('--min-time=') + 1:), min_time)
                else
                    npos = npos + 1
                    if (npos > size(positional)) then
                        call size_fail("expected size range as START STOP STRIDE")
                    end if
                    call parse_size_int(arg, positional(npos))
                end if
            end select
            i = i + 1
        end do

        if (npos == 0) then
            sizes = default_sizes
        else if (npos == 3) then
            call build_sizes_inclusive(positional(1), positional(2), positional(3), sizes)
        else
            call size_fail("expected size range as START STOP STRIDE")
        end if
    end subroutine

    !! Inclusive integer range: START, START+STRIDE, ..., up to and including
    !! STOP (STOP is visited only when the stride lands on it exactly).
    subroutine build_sizes_inclusive(first, last, step, sizes)
        integer,              intent(in)  :: first, last, step
        integer, allocatable, intent(out) :: sizes(:)
        integer :: count, i, n

        if (step == 0) call size_fail("size stride must be nonzero")

        count = 0
        n = first
        do while ((step > 0 .and. n <= last) .or. (step < 0 .and. n >= last))
            if (n <= 0) call size_fail("benchmark sizes must be positive integers")
            count = count + 1
            n = n + step
        end do

        if (count == 0) call size_fail("size range is empty")

        allocate(sizes(count))
        n = first
        do i = 1, count
            sizes(i) = n
            n = n + step
        end do
    end subroutine

    subroutine parse_size_int(text, n)
        character(len=*), intent(in)  :: text
        integer,          intent(out) :: n
        integer :: ios
        read(text, *, iostat=ios) n
        if (ios /= 0) call size_fail("expected integer size-range values")
    end subroutine

    subroutine parse_size_real(text, x)
        character(len=*), intent(in)  :: text
        real(dp),         intent(out) :: x
        integer :: ios
        read(text, *, iostat=ios) x
        if (ios /= 0 .or. x <= 0.0_dp) then
            call size_fail("expected a positive real value for --min-time")
        end if
    end subroutine

    subroutine print_size_usage()
        character(len=256) :: prog
        call get_command_argument(0, prog)
        write(*, '(A)') "Usage: " // trim(prog) // " [--min-time SECONDS] [START STOP STRIDE]"
        write(*, '(A)') "Size range is INCLUSIVE: START, START+STRIDE, ..., up to and including STOP."
        write(*, '(A)') "With no range given, a built-in default size list is used."
    end subroutine

    subroutine size_fail(message)
        character(len=*), intent(in) :: message
        write(*, '(A,1X,A)') "ERROR:", trim(message)
        call print_size_usage()
        error stop 1
    end subroutine

end module reclu_benchmark_utils
