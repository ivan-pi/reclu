module reclu_benchmark_utils
    !! Shared command-line helpers for the standalone micro-benchmark drivers
    !! (bench_lu, bench_crossover, bench_dger, bench_idamax, bench_idamax_tri):
    !! an optional `--min-time SECONDS` flag and an optional positional
    !! `START STOP STRIDE` size range, falling back to the caller's default list.
    use iso_fortran_env, only: dp => real64
    implicit none
    private

    public :: parse_args, inclusive_range, next_reps

contains

    !! Extrapolate the repetition count for the next timing pass from a single
    !! (reps, elapsed) measurement, replacing the plain reps*2 doubling the
    !! drivers used to ramp up with. If `reps` repetitions took `elapsed`
    !! seconds, a proportional cost model (time grows linearly with reps, with
    !! negligible fixed overhead) predicts that reps * min_time / elapsed
    !! repetitions clear the `min_time` bar; we scale that by a small safety
    !! margin so a single extra pass usually lands just past the target instead
    !! of creeping up to it.
    !!
    !! The callers only invoke this while `elapsed < min_time`, so the predicted
    !! factor is always > margin (> 1) and forward progress is guaranteed without
    !! a lower clamp -- importantly, when a sample already spans most of min_time
    !! the factor stays near 1.2 instead of being forced up to a full doubling,
    !! which would overshoot. The factor is only capped from *above* by
    !! max_growth, which bounds the jump when `elapsed` is so small it is
    !! dominated by system_clock granularity (or exactly zero, where the model is
    !! useless): there the next pass still spans at most ~max_growth * elapsed,
    !! well under min_time, so a large cap never makes a pass run long -- it just
    !! means the loop takes another (cheap) sample and re-extrapolates from it.
    !! Each pass thus refines the estimate from a progressively more reliable
    !! sample rather than betting everything on the first tiny one. The result is
    !! capped at huge(reps); the caller still checks `elapsed >= min_time` to
    !! decide when to stop, so overshooting min_time on the final pass is
    !! harmless.
    pure function next_reps(reps, elapsed, min_time) result(nreps)
        integer,  intent(in) :: reps
        real(dp), intent(in) :: elapsed, min_time
        integer :: nreps
        real(dp), parameter :: margin = 1.2_dp
        real(dp), parameter :: max_growth = 100.0_dp
        real(dp) :: factor, predicted

        if (elapsed > 0.0_dp) then
            factor = min(margin * min_time / elapsed, max_growth)
        else
            factor = max_growth
        end if

        predicted = real(reps, dp) * factor
        if (predicted >= real(huge(reps), dp)) then
            nreps = huge(reps)
        else
            ! max(.., reps+1) guarantees progress even for a degenerate call
            ! with factor <= 1; in normal use factor > margin makes it a no-op.
            nreps = max(ceiling(predicted), reps + 1)
        end if
    end function

    !! Parse the command line for `--min-time SECONDS` and an optional positional
    !! `START STOP STRIDE` size range. With no range, `default_sizes` is copied
    !! into `sizes`; `--help`/`-h` prints usage and stops the program.
    subroutine parse_args(default_sizes, sizes, min_time)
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
                call print_usage()
                stop
            case ('--min-time')
                i = i + 1
                if (i > argc) call fail("missing value after --min-time")
                call get_command_argument(i, arg)
                call read_real(arg, min_time)
            case default
                if (index(arg, '--min-time=') == 1) then
                    call read_real(arg(len('--min-time=') + 1:), min_time)
                else
                    npos = npos + 1
                    if (npos > size(positional)) then
                        call fail("expected size range as START STOP STRIDE")
                    end if
                    call read_int(arg, positional(npos))
                end if
            end select
            i = i + 1
        end do

        if (npos == 0) then
            sizes = default_sizes
        else if (npos == 3) then
            sizes = inclusive_range(positional(1), positional(2), positional(3))
        else
            call fail("expected size range as START STOP STRIDE")
        end if
    end subroutine

    !! The values of `do n = first, last, step` as an array: first, first+step,
    !! ..., up to and including last when the stride lands on it exactly. Errors
    !! out on a zero stride or an empty range.
    impure function inclusive_range(first, last, step) result(values)
        integer, intent(in)  :: first, last, step
        integer, allocatable :: values(:)
        integer :: n

        if (step == 0) call fail("stride must be nonzero")
        values = [(n, n = first, last, step)]
        if (size(values) == 0) call fail("range is empty")
    end function

    subroutine read_int(text, n)
        character(len=*), intent(in)  :: text
        integer,          intent(out) :: n
        integer :: ios
        read(text, *, iostat=ios) n
        if (ios /= 0) call fail("expected an integer value")
    end subroutine

    subroutine read_real(text, x)
        character(len=*), intent(in)  :: text
        real(dp),         intent(out) :: x
        integer :: ios
        read(text, *, iostat=ios) x
        if (ios /= 0 .or. x <= 0.0_dp) then
            call fail("expected a positive real value for --min-time")
        end if
    end subroutine

    subroutine print_usage()
        character(len=256) :: prog
        call get_command_argument(0, prog)
        write(*, '(A)') "Usage: " // trim(prog) // " [--min-time SECONDS] [START STOP STRIDE]"
        write(*, '(A)') "Size range START STOP STRIDE is inclusive, like the slice START:STOP:STRIDE."
        write(*, '(A)') "With no range given, a built-in default size list is used."
    end subroutine

    subroutine fail(message)
        character(len=*), intent(in) :: message
        write(*, '(A,1X,A)') "ERROR:", trim(message)
        call print_usage()
        error stop 1
    end subroutine

end module reclu_benchmark_utils
