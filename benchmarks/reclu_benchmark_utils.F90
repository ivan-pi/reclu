module reclu_benchmark_utils
    !! Shared helpers for the standalone micro-benchmark drivers (bench_lu,
    !! bench_crossover, bench_dger, bench_ltri_solve, bench_idamax,
    !! bench_idamax_tri): command-line parsing (`--min-time SECONDS` and an
    !! optional positional `START STOP STRIDE` size range), timing helpers, and
    !! the vendor-BLAS threading pin used by the drivers that compare against a
    !! vendor kernel (configure_accelerate_threading).
    use iso_fortran_env, only: dp => real64
#ifdef RECLU_BENCH_HAS_ACCELERATE
    use, intrinsic :: iso_c_binding, only: c_int
#endif
    implicit none
    private

    public :: parse_args, inclusive_range, next_reps, fill_tiled
    public :: configure_accelerate_threading

#ifdef RECLU_BENCH_HAS_ACCELERATE
    ! Apple Accelerate's threading-control API (thread_api.h): BLASSetThreading
    ! selects single/multi and returns 0 on success. It is the only vendor BLAS
    ! exposing such a switch, so this whole block compiles in only for it.
    enum, bind(c)
        enumerator :: BLAS_THREADING_MULTI_THREADED = 0
        enumerator :: BLAS_THREADING_SINGLE_THREADED
    end enum
    interface
        function BLASSetThreading(threading) result(status) &
                bind(c, name="BLASSetThreading")
            import :: c_int
            integer(c_int), value :: threading
            integer(c_int) :: status
        end function
    end interface
#endif

contains

    !! Pin the vendor BLAS threading mode so a vendor kernel is timed on one
    !! core, matching reclu's single-threaded kernels (else it is one-core-vs-
    !! many). Only the backend with a threading switch is affected; on every
    !! other backend this is a no-op. When it acts, the mode is echoed as a "#"
    !! comment above the table. Controlled by
    !! RECLU_BENCH_ACCELERATE_THREADING = single (default) | multi.
    subroutine configure_accelerate_threading()
#ifdef RECLU_BENCH_HAS_ACCELERATE
        character(len=*), parameter :: var = "RECLU_BENCH_ACCELERATE_THREADING"
        character(len=64) :: val
        character(len=16) :: label
        integer :: length, status, rc, mode

        mode  = BLAS_THREADING_SINGLE_THREADED
        label = "single-threaded"
        call get_environment_variable(var, val, length, status)
        if (status == 0 .and. length > 0) then
            select case (trim(adjustl(val)))
            case ("single", "single-threaded")
                mode = BLAS_THREADING_SINGLE_THREADED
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
        write(*, '(A)') "# vendor BLAS threading = "//trim(label)
#endif
    end subroutine

    !! Fill each rep-slice work(:,:,i) by cycling through the pre-drawn `tiles`.
    !! The destructive LU drivers need a fresh matrix per rep; tiling a few
    !! random matrices (instead of random_number over the whole work array) makes
    !! each fill a cheap copy while keeping the pivot path varied across reps.
    subroutine fill_tiled(work, tiles)
        real(dp), intent(out) :: work(:,:,:)
        real(dp), intent(in)  :: tiles(:,:,:)
        integer :: i, ntiles
        ntiles = size(tiles, 3)
        do i = 1, size(work, 3)
            work(:,:,i) = tiles(:,:, mod(i - 1, ntiles) + 1)
        end do
    end subroutine

    !! Predict the rep count for the next timing pass from one (reps, elapsed)
    !! sample, replacing plain reps*2 doubling. Principles:
    !!
    !!   * Cost is modelled as proportional to reps, so reps*min_time/elapsed
    !!     reps clear the bar; `margin` overshoots a little to land past min_time
    !!     in a single pass.
    !!   * Callers only call this while elapsed < min_time, so the factor is
    !!     always > margin > 1 -- progress needs no lower clamp, and a sample
    !!     already near min_time grows gently rather than always doubling.
    !!   * `max_growth` caps the jump from a sub-tick or zero `elapsed`; the next
    !!     pass then spans at most ~max_growth*elapsed (< min_time), so it never
    !!     runs long -- the loop just re-extrapolates from a better sample.
    !!   * The result is capped at huge(reps).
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
