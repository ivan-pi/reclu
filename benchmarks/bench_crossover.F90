!! Crossover/blocksize sweep for the recursively blocked LU factorizations.
!!
!! Both blocked drivers expose the base-case width at which the recursion stops
!! splitting and hands the block to the unblocked panel kernel:
!!
!!   * reclu_rlu               -- `blocksize` (module reclu_recursive)
!!   * reclu_relapack_dgetrf   -- `crossover`  (module reclu_relapack)
!!
!! This benchmark sweeps that width across a square-size range and reports the
!! achieved GFLOP/s, so the knee can be located on the target machine. The
!! optimum is not a hardware constant: faster level-3 BLAS (DGEMM/DTRSM) pushes
!! it down (splitting pays off sooner), while a faster level-2 panel kernel
!! pushes it up. Re-run after changing the BLAS backend or the panel kernel.
!!
!! Output is gnuplot-friendly: one data block per kernel (separated by two blank
!! lines, so gnuplot's `index` selects the kernel), each a wide table whose first
!! column is the matrix size n and whose remaining columns are GFLOP/s, one per
!! swept crossover value. The crossover values label the columns in a `#` header.
!!
!! When built with LAPACK (RECLU_BENCH_HAS_LAPACK) a final `dgetrf (reference)`
!! block is appended with a single GFLOP/s column -- it has no crossover knob --
!! so the tuned width can be compared against vendor BLAS on the same plot.
program crossover_bench
    use iso_fortran_env, only: dp => real64, int64
    use reclu, only: reclu_lu_flops
    use reclu_recursive, only: reclu_rlu
    use reclu_relapack, only: reclu_relapack_dgetrf
    implicit none

    ! Kernel identifiers.
    integer, parameter :: KERNEL_RLU = 1, KERNEL_RELAPACK = 2, KERNEL_DGETRF = 3

    real(dp), parameter :: default_min_time = 0.5_dp

    integer, allocatable :: sizes(:), crossovers(:)
    logical :: do_rlu, do_relapack, do_dgetrf
    real(dp) :: min_time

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

    call parse_command_line(sizes, crossovers, min_time, &
        do_rlu, do_relapack, do_dgetrf)

    call print_preamble(sizes, crossovers, min_time, &
        do_rlu, do_relapack, do_dgetrf)

    if (do_rlu) then
        call sweep_kernel(KERNEL_RLU, "reclu_rlu", sizes, crossovers, min_time)
    end if
    if (do_relapack) then
        call sweep_kernel(KERNEL_RELAPACK, "reclu_relapack_dgetrf", &
            sizes, crossovers, min_time)
    end if
    if (do_dgetrf) then
        ! LAPACK reference: no crossover knob, so a single GFLOP/s column.
        call sweep_reference("dgetrf", sizes, min_time)
    end if

contains

    ! Emit one gnuplot index block for a single kernel: a wide table with n in
    ! the first column and one GFLOP/s column per swept crossover value.
    subroutine sweep_kernel(kernel_id, name, sizes, crossovers, min_time)
        integer,          intent(in) :: kernel_id
        character(len=*), intent(in) :: name
        integer,          intent(in) :: sizes(:), crossovers(:)
        real(dp),         intent(in) :: min_time

        integer :: i, j, n
        real(dp) :: gflops
        character(len=16) :: cell

        write(*, '(A)') "# kernel: " // trim(name)
        ! Column header: n followed by one column per crossover value.
        write(*, '(A)', advance='no') "#       n"
        do j = 1, size(crossovers)
            write(cell, '(A,I0)') "c", crossovers(j)
            write(*, '(2X,A12)', advance='no') trim(cell)
        end do
        write(*, '()')

        do i = 1, size(sizes)
            n = sizes(i)
            write(*, '(I9)', advance='no') n
            do j = 1, size(crossovers)
                gflops = bench_one(kernel_id, crossovers(j), n, min_time)
                write(*, '(2X,F12.3)', advance='no') gflops
            end do
            write(*, '()')
        end do

        ! Two blank lines terminate the gnuplot index block.
        write(*, '()')
        write(*, '()')
    end subroutine sweep_kernel

    ! Emit a one-column reference block: a kernel with no crossover knob (LAPACK
    ! dgetrf), measured once per size. Same block layout as sweep_kernel so the
    ! gnuplot script reads it the same way, just with a single GFLOP/s column.
    subroutine sweep_reference(name, sizes, min_time)
        character(len=*), intent(in) :: name
        integer,          intent(in) :: sizes(:)
        real(dp),         intent(in) :: min_time

        integer :: i, n
        real(dp) :: gflops

        write(*, '(A)') "# kernel: " // trim(name) // " (reference)"
        write(*, '(A,2X,A12)') "#       n", "gflops"
        do i = 1, size(sizes)
            n = sizes(i)
            gflops = bench_one(KERNEL_DGETRF, 0, n, min_time)
            write(*, '(I9,2X,F12.3)') n, gflops
        end do

        write(*, '()')
        write(*, '()')
    end subroutine sweep_reference

    ! Time one (kernel, crossover, n) point and return GFLOP/s. Doubles the
    ! repetition count until the elapsed wall time reaches min_time, so the
    ! measurement clears system_clock granularity. Mirrors bench_lu's scheme.
    real(dp) function bench_one(kernel_id, cval, n, min_time) result(gflops)
        integer,  intent(in) :: kernel_id, cval, n
        real(dp), intent(in) :: min_time

        real(dp), allocatable :: work(:,:,:)
        integer,  allocatable :: ipiv(:)
        integer(int64) :: t0, t1, rate
        integer :: reps, i, info, lda
        real(dp) :: elapsed, flops

        lda = n
        flops = reclu_lu_flops(n, n)
        allocate(ipiv(n))
        reps = 1

        do
            if (allocated(work)) deallocate(work)
            allocate(work(lda, n, reps))
            call random_number(work)
            work = 2.0_dp * work - 1.0_dp

            info = 0
            call system_clock(t0, rate)
            do i = 1, reps
                call factor(kernel_id, cval, n, work(:,:,i), lda, ipiv, info)
                if (info /= 0) exit
            end do
            call system_clock(t1)

            if (info /= 0) then
                write(*, '(A,1X,I0)') &
                    "FAIL: factorization returned info =", info
                error stop 1
            end if

            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= min_time .or. reps > huge(reps) / 2) exit
            reps = reps * 2
        end do

        gflops = flops * real(reps, dp) / (elapsed * 1.0e9_dp)
    end function bench_one

    ! Dispatch to the selected blocked driver, feeding the swept value into its
    ! base-case knob. For reclu_rlu both blocksize and threshold are set to the
    ! swept value so the comparison with reclu_relapack's single `crossover` knob
    ! is apples-to-apples: "below this width, use the unblocked panel".
    subroutine factor(kernel_id, cval, n, A, lda, ipiv, info)
        integer,  intent(in)    :: kernel_id, cval, n, lda
        real(dp), intent(inout) :: A(lda, n)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info

        select case (kernel_id)
        case (KERNEL_RLU)
            call reclu_rlu(n, n, A, lda, ipiv, info, &
                blocksize=cval, threshold=cval)
        case (KERNEL_RELAPACK)
            call reclu_relapack_dgetrf(n, n, A, lda, ipiv, info, crossover=cval)
#ifdef RECLU_BENCH_HAS_LAPACK
        case (KERNEL_DGETRF)
            ! Reference LAPACK; cval is ignored (no crossover knob).
            call dgetrf(n, n, A, lda, ipiv, info)
#endif
        case default
            info = -1
        end select
    end subroutine factor

    subroutine print_preamble(sizes, crossovers, min_time, &
            do_rlu, do_relapack, do_dgetrf)
        integer,  intent(in) :: sizes(:), crossovers(:)
        real(dp), intent(in) :: min_time
        logical,  intent(in) :: do_rlu, do_relapack, do_dgetrf
        integer :: j

        write(*, '(A)') "# reclu crossover/blocksize sweep"
        write(*, '(A,F0.3,A)') "# min-time per point: ", min_time, " s"
        write(*, '(A)', advance='no') "# crossover values:"
        do j = 1, size(crossovers)
            write(*, '(1X,I0)', advance='no') crossovers(j)
        end do
        write(*, '()')
        write(*, '(A,I0,A,I0,A)') "# sizes: ", sizes(1), " .. ", &
            sizes(size(sizes)), ""
        write(*, '(A)', advance='no') "# kernels:"
        if (do_rlu)      write(*, '(A)', advance='no') " reclu_rlu"
        if (do_relapack) write(*, '(A)', advance='no') " reclu_relapack_dgetrf"
        if (do_dgetrf)   write(*, '(A)', advance='no') " dgetrf"
        write(*, '()')
        write(*, '(A)') "#"
    end subroutine print_preamble

    subroutine parse_command_line(sizes, crossovers, min_time, &
            do_rlu, do_relapack, do_dgetrf)
        integer, allocatable, intent(out) :: sizes(:), crossovers(:)
        real(dp),             intent(out) :: min_time
        logical,              intent(out) :: do_rlu, do_relapack, do_dgetrf

        integer :: argc, i, npos, positional(3)
        logical :: kernel_set, have_lapack
        character(len=256) :: arg

#ifdef RECLU_BENCH_HAS_LAPACK
        have_lapack = .true.
#else
        have_lapack = .false.
#endif

        min_time = default_min_time
        do_rlu = .true.
        do_relapack = .true.
        do_dgetrf = have_lapack
        kernel_set = .false.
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
            case ('--crossover')
                i = i + 1
                if (i > argc) call fail("missing value after --crossover")
                call get_command_argument(i, arg)
                call parse_int_list(arg, crossovers)
            case ('--kernel')
                i = i + 1
                if (i > argc) call fail("missing value after --kernel")
                call get_command_argument(i, arg)
                call select_kernels(arg, have_lapack, do_rlu, do_relapack, do_dgetrf)
                kernel_set = .true.
            case default
                if (index(arg, '--min-time=') == 1) then
                    call parse_min_time(arg(len('--min-time=') + 1:), min_time)
                else if (index(arg, '--crossover=') == 1) then
                    call parse_int_list(arg(len('--crossover=') + 1:), crossovers)
                else if (index(arg, '--kernel=') == 1) then
                    call select_kernels(arg(len('--kernel=') + 1:), &
                        have_lapack, do_rlu, do_relapack, do_dgetrf)
                    kernel_set = .true.
                else
                    npos = npos + 1
                    if (npos > size(positional)) &
                        call fail("expected size range as START STOP STEP")
                    call parse_integer(arg, positional(npos))
                end if
            end select
            i = i + 1
        end do

        if (.not. kernel_set) then
            do_rlu = .true.
            do_relapack = .true.
        end if

        ! Default crossover sweep brackets the empirically interesting 16-32 band.
        if (.not. allocated(crossovers)) then
            crossovers = [8, 12, 16, 20, 24, 32, 48]
        end if

        ! Default size range: blocked LU only pulls ahead at moderate sizes.
        if (npos == 0) then
            call build_sizes(64, 1025, 64, sizes)
        else if (npos == 3) then
            call build_sizes(positional(1), positional(2), positional(3), sizes)
        else
            call fail("expected size range as START STOP STEP")
        end if
    end subroutine parse_command_line

    subroutine select_kernels(text, have_lapack, do_rlu, do_relapack, do_dgetrf)
        character(len=*), intent(in)  :: text
        logical,          intent(in)  :: have_lapack
        logical,          intent(out) :: do_rlu, do_relapack, do_dgetrf

        do_rlu = .false.; do_relapack = .false.; do_dgetrf = .false.
        select case (trim(text))
        case ('rlu', 'reclu_rlu')
            do_rlu = .true.
        case ('relapack', 'reclu_relapack_dgetrf')
            do_relapack = .true.
        case ('dgetrf', 'lapack', 'reference')
            do_dgetrf = .true.
        case ('both')
            do_rlu = .true.;  do_relapack = .true.
        case ('all')
            do_rlu = .true.;  do_relapack = .true.;  do_dgetrf = .true.
        case default
            call fail("unknown --kernel value (use rlu, relapack, dgetrf, both, or all)")
        end select

        if (do_dgetrf .and. .not. have_lapack) &
            call fail("dgetrf reference unavailable: built without LAPACK")
    end subroutine select_kernels

    ! Parse a comma-separated list of positive integers, e.g. "8,12,16".
    subroutine parse_int_list(text, list)
        character(len=*),     intent(in)  :: text
        integer, allocatable, intent(out) :: list(:)
        integer :: count, i, start, v

        count = 1
        do i = 1, len_trim(text)
            if (text(i:i) == ',') count = count + 1
        end do
        allocate(list(count))

        count = 0
        start = 1
        do i = 1, len_trim(text) + 1
            if (i > len_trim(text)) then
                call parse_integer(text(start:i-1), v)
                count = count + 1
                list(count) = v
            else if (text(i:i) == ',') then
                call parse_integer(text(start:i-1), v)
                count = count + 1
                list(count) = v
                start = i + 1
            end if
        end do

        do i = 1, size(list)
            if (list(i) <= 0) call fail("crossover values must be positive")
        end do
    end subroutine parse_int_list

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
    end subroutine build_sizes

    subroutine parse_min_time(text, min_time)
        character(len=*), intent(in)  :: text
        real(dp),         intent(out) :: min_time
        integer :: ios

        read(text, *, iostat=ios) min_time
        if (ios /= 0 .or. min_time <= 0.0_dp) &
            call fail("expected a positive real value for --min-time")
    end subroutine parse_min_time

    subroutine parse_integer(text, n)
        character(len=*), intent(in)  :: text
        integer,          intent(out) :: n
        integer :: ios

        read(text, *, iostat=ios) n
        if (ios /= 0) call fail("expected integer value")
    end subroutine parse_integer

    subroutine print_usage()
        write(*, '(A)') "Usage: bench_crossover [options] [START STOP STEP]"
        write(*, '(A)') ""
        write(*, '(A)') "Sweep the recursive base-case width (blocksize/crossover) for the"
        write(*, '(A)') "blocked LU drivers and report GFLOP/s per (size, crossover) point."
        write(*, '(A)') ""
        write(*, '(A)') "Options:"
        write(*, '(A)') "  --crossover LIST   comma-separated widths (default: 8,12,16,20,24,32,48)"
        write(*, '(A)') "  --kernel WHICH     rlu | relapack | dgetrf | both | all"
        write(*, '(A)') "                     (default: all blocked kernels, plus dgetrf if built"
        write(*, '(A)') "                      with LAPACK; dgetrf is the no-crossover reference)"
        write(*, '(A)') "  --min-time SECONDS minimum wall time per point  (default: 0.5)"
        write(*, '(A)') "  -h, --help         show this message"
        write(*, '(A)') ""
        write(*, '(A)') "Size range uses Python range semantics (STOP excluded);"
        write(*, '(A)') "default is 64 1025 64 (i.e. 64, 128, ..., 1024)."
    end subroutine print_usage

    subroutine fail(message)
        character(len=*), intent(in) :: message
        write(*, '(A,1X,A)') "ERROR:", trim(message)
        call print_usage()
        error stop 1
    end subroutine fail

end program crossover_bench
