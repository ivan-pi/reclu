module reclu_benchmark_utils
    !! Shared helpers for the standalone micro-benchmark drivers (bench_lu,
    !! bench_crossover, bench_dger, bench_ltri_solve, bench_idamax,
    !! bench_dgetrs): command-line parsing (`--min-time SECONDS`,
    !! `--sizes N1,N2,...`, optional `--tri` / `--large`, and optional positional
    !! `START STOP STRIDE`), timing/statistics helpers, and vendor-BLAS
    !! threading control (configure_blas_threading / set_blas_threading).
    use iso_fortran_env, only: dp => real64, int64
    use, intrinsic :: iso_c_binding, only: c_int
    implicit none
    private

    public :: parse_args, inclusive_range, next_reps, fill_tiled, sample_stats
    public :: configure_blas_threading, set_blas_threading, blas_auto_threading
    public :: print_bench_header, report_bench_row

    interface report_bench_row
        module procedure report_bench_row_i32
        module procedure report_bench_row_i64
    end interface

    logical, save :: auto_threading_mode = .false.
#if defined(RECLU_BENCH_HAS_MKL) || defined(RECLU_BENCH_HAS_OPENBLAS)
    integer, save :: vendor_multi_threads = 1
#endif

#ifdef RECLU_BENCH_HAS_ACCELERATE
    ! Apple Accelerate's threading-control API (BLASSetThreading).
#include "accelerate_thread_api.inc"
#elif defined(RECLU_BENCH_HAS_MKL)
    interface
        subroutine MKL_Set_Num_Threads(nt) bind(c, name="MKL_Set_Num_Threads")
            use, intrinsic :: iso_c_binding, only: c_int
            integer(c_int), value :: nt
        end subroutine
        function MKL_Get_Max_Threads() result(nt) bind(c, name="MKL_Get_Max_Threads")
            use, intrinsic :: iso_c_binding, only: c_int
            integer(c_int) :: nt
        end function
    end interface
#elif defined(RECLU_BENCH_HAS_OPENBLAS)
    interface
        subroutine openblas_set_num_threads(nt) bind(c, name="openblas_set_num_threads")
            use, intrinsic :: iso_c_binding, only: c_int
            integer(c_int), value :: nt
        end subroutine
        function openblas_get_num_threads() result(nt) bind(c, name="openblas_get_num_threads")
            use, intrinsic :: iso_c_binding, only: c_int
            integer(c_int) :: nt
        end function
    end interface
#endif

contains

#if defined(RECLU_BENCH_HAS_MKL) || defined(RECLU_BENCH_HAS_OPENBLAS)
    !! Parse the leading positive integer from OMP_NUM_THREADS (which may be a
    !! comma-separated list over nesting levels, e.g. "6,1"). Returns 0 if unset
    !! or invalid.
    integer function read_omp_outer_threads() result(nt)
        character(len=64) :: val
        integer :: length, status, comma, ios
        nt = 0
        call get_environment_variable("OMP_NUM_THREADS", val, length, status)
        if (status /= 0 .or. length <= 0) return
        comma = index(val(:length), ',')
        if (comma > 1) length = comma - 1
        read(val(:length), *, iostat=ios) nt
        if (ios /= 0 .or. nt < 1) nt = 0
    end function
#endif

    !! Pin the vendor BLAS threading mode so a vendor kernel is timed fairly.
    !! Controlled by RECLU_BENCH_BLAS_THREADING (or legacy alias
    !! RECLU_BENCH_ACCELERATE_THREADING):
    !!   - single (default): single-threaded vendor BLAS everywhere
    !!   - multi           : multi-threaded vendor BLAS everywhere
    !!   - auto            : single-threaded during reclu calls (avoiding
    !!                       OpenMP oversubscription), multi-threaded during
    !!                       vendor BLAS/LAPACK reference calls (bench_lu)
    !! Active whenever CMake detects Accelerate, Intel MKL, or OpenBLAS runtime
    !! thread-control symbols; a no-op on backends without a runtime toggle.
    subroutine configure_blas_threading()
#if defined(RECLU_BENCH_HAS_ACCELERATE) || defined(RECLU_BENCH_HAS_MKL) || defined(RECLU_BENCH_HAS_OPENBLAS)
        character(len=*), parameter :: var = "RECLU_BENCH_BLAS_THREADING"
        character(len=*), parameter :: legacy_var = "RECLU_BENCH_ACCELERATE_THREADING"
        character(len=64) :: val, label
        integer :: length, status
        logical :: want_multi
#ifdef RECLU_BENCH_HAS_ACCELERATE
        integer(c_int) :: rc
#else
        integer :: omp_nt
#endif

        auto_threading_mode = .false.
        want_multi = .false.
        label = "single-threaded"

        call get_environment_variable(var, val, length, status)
        if (status /= 0 .or. length == 0) then
            call get_environment_variable(legacy_var, val, length, status)
        end if
        if (status == 0 .and. length > 0) then
            select case (trim(adjustl(val)))
            case ("single", "single-threaded")
                want_multi = .false.
            case ("multi", "multi-threaded")
                want_multi = .true.
                label = "multi-threaded"
            case ("auto")
                auto_threading_mode = .true.
                want_multi = .false.
                label = "auto (reclu=1T BLAS, vendor=multi)"
            case default
                write(*, '(A)') "ERROR: "//var//" must be 'single', 'multi', or 'auto'"
                error stop 1
            end select
        end if

#ifdef RECLU_BENCH_HAS_ACCELERATE
        rc = BLASSetThreading(merge(BLAS_THREADING_MULTI_THREADED, &
                                    BLAS_THREADING_SINGLE_THREADED, want_multi))
        if (rc /= 0) then
            write(*, '(A,I0)') "ERROR: BLASSetThreading failed with status ", rc
            error stop 1
        end if
        write(*, '(A)') "# vendor BLAS threading (Accelerate) = "//trim(label)
#elif defined(RECLU_BENCH_HAS_MKL)
        vendor_multi_threads = max(1, int(MKL_Get_Max_Threads()))
        omp_nt = read_omp_outer_threads()
        if (auto_threading_mode .and. omp_nt > 0) vendor_multi_threads = omp_nt
        if (.not. want_multi) then
            call MKL_Set_Num_Threads(1_c_int)
        else
            call MKL_Set_Num_Threads(int(vendor_multi_threads, c_int))
        end if
        write(*, '(A,A,I0,A)') "# vendor BLAS threading (MKL) = "//trim(label), &
            " [multi=", vendor_multi_threads, "T]"
#elif defined(RECLU_BENCH_HAS_OPENBLAS)
        vendor_multi_threads = max(1, int(openblas_get_num_threads()))
        omp_nt = read_omp_outer_threads()
        if (auto_threading_mode .and. omp_nt > 0) vendor_multi_threads = omp_nt
        if (.not. want_multi) then
            call openblas_set_num_threads(1_c_int)
        else
            call openblas_set_num_threads(int(vendor_multi_threads, c_int))
        end if
        write(*, '(A,A,I0,A)') "# vendor BLAS threading (OpenBLAS) = "//trim(label), &
            " [multi=", vendor_multi_threads, "T]"
#endif
#endif
    end subroutine

    !! True when RECLU_BENCH_BLAS_THREADING=auto is active.
    logical function blas_auto_threading()
        blas_auto_threading = auto_threading_mode
    end function

    !! Switch vendor BLAS threading at runtime (used in `auto` mode).
    !! No-op when no runtime BLAS threading API was detected.
    subroutine set_blas_threading(multi)
        logical, intent(in) :: multi
#ifdef RECLU_BENCH_HAS_ACCELERATE
        integer(c_int) :: rc, mode
        if (multi) then
            mode = BLAS_THREADING_MULTI_THREADED
        else
            mode = BLAS_THREADING_SINGLE_THREADED
        end if
        rc = BLASSetThreading(mode)
        if (rc /= 0) then
            write(*, '(A,I0)') "ERROR: BLASSetThreading failed with status ", rc
            error stop 1
        end if
#elif defined(RECLU_BENCH_HAS_MKL)
        if (multi) then
            call MKL_Set_Num_Threads(int(vendor_multi_threads, c_int))
        else
            call MKL_Set_Num_Threads(1_c_int)
        end if
#elif defined(RECLU_BENCH_HAS_OPENBLAS)
        if (multi) then
            call openblas_set_num_threads(int(vendor_multi_threads, c_int))
        else
            call openblas_set_num_threads(1_c_int)
        end if
#else
        if (.false. .and. multi) continue
#endif
    end subroutine

    !! Compute the median and robust relative spread (IQR / median, in percent)
    !! of `samples(1:n)` using insertion sort (fast for small sample counts).
    pure subroutine sample_stats(samples, n, median_val, iqr_pct)
        real(dp), intent(in)  :: samples(:)
        integer,  intent(in)  :: n
        real(dp), intent(out) :: median_val, iqr_pct
        real(dp) :: s(n), key, q25, q75
        integer  :: i, j, m

        if (n <= 0) then
            median_val = 0.0_dp
            iqr_pct = 0.0_dp
            return
        end if

        s = samples(1:n)
        do i = 2, n
            key = s(i)
            j = i - 1
            do while (j >= 1)
                if (s(j) <= key) exit
                s(j + 1) = s(j)
                j = j - 1
            end do
            s(j + 1) = key
        end do

        if (mod(n, 2) == 1) then
            median_val = s((n + 1) / 2)
        else
            median_val = 0.5_dp * (s(n / 2) + s(n / 2 + 1))
        end if

        if (n < 4 .or. median_val <= 0.0_dp) then
            iqr_pct = 0.0_dp
            return
        end if

        ! Tukey hinges: medians of the lower and upper halves of the sorted sample.
        m = n / 2
        if (mod(m, 2) == 1) then
            q25 = s((m + 1) / 2)
            q75 = s(n - (m - 1) / 2)
        else
            q25 = 0.5_dp * (s(m / 2) + s(m / 2 + 1))
            q75 = 0.5_dp * (s(n - m / 2) + s(n - m / 2 + 1))
        end if
        iqr_pct = 100.0_dp * (q75 - q25) / median_val
    end subroutine

    !! Fill each rep-slice work(:,:,i) by cycling through the pre-drawn `tiles`.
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
    !! sample, replacing plain reps*2 doubling.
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
            nreps = max(ceiling(predicted), reps + 1)
        end if
    end function

    !! Print the standard 5-column micro-benchmark table header:
    !!   n | kernel | <rate_label> | <count_label> | time(s)
    subroutine print_bench_header(rate_label, count_label)
        character(len=*), intent(in) :: rate_label, count_label
        write(*, '(A9, 2X, A, T30, A9, 2X, A12, 2X, A12)') &
            "n", "kernel", trim(rate_label), trim(count_label), "time(s)"
        write(*, '(A)') repeat('-', 66)
    end subroutine

    subroutine report_bench_row_i32(n, name, rate, count, elapsed)
        integer,          intent(in) :: n, count
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: rate, elapsed
        call report_bench_row_i64(n, name, rate, int(count, int64), elapsed)
    end subroutine

    subroutine report_bench_row_i64(n, name, rate, count, elapsed)
        integer,          intent(in) :: n
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: rate, elapsed
        integer(int64),   intent(in) :: count
        write(*, '(I9, 2X, A, T30, F9.3, 2X, I12, 2X, ES12.3)') &
            n, name, rate, count, elapsed
    end subroutine

    !! Parse the command line for `--min-time SECONDS`, `--sizes N1,N2,...`,
    !! optional `--tri` / `--large`, and an optional positional
    !! `START STOP STRIDE` size range. With no sizes given, `default_sizes` is
    !! copied into `sizes` (unless `large` is set and caller supplies its own
    !! default afterwards by checking `size(sizes)` or passing `large_sizes`).
    subroutine parse_args(default_sizes, sizes, min_time, tri, large, large_sizes)
        integer,              intent(in)  :: default_sizes(:)
        integer, allocatable, intent(out) :: sizes(:)
        real(dp),             intent(out) :: min_time
        logical, optional,    intent(out) :: tri
        logical, optional,    intent(out) :: large
        integer, optional,    intent(in)  :: large_sizes(:)
        integer :: argc, i, npos, positional(3)
        character(len=512) :: arg
        logical :: has_tri, has_large, got_sizes_list

        min_time = 0.5_dp
        has_tri = present(tri)
        has_large = present(large)
        if (has_tri) tri = .false.
        if (has_large) large = .false.
        got_sizes_list = .false.
        argc = command_argument_count()
        npos = 0

        i = 1
        do while (i <= argc)
            call get_command_argument(i, arg)
            select case (trim(arg))
            case ('-h', '--help')
                call print_usage(has_tri, has_large)
                stop
            case ('--tri')
                if (has_tri) then
                    tri = .true.
                else
                    call fail("unknown option: --tri", has_tri, has_large)
                end if
            case ('--large')
                if (has_large) then
                    large = .true.
                else
                    call fail("unknown option: --large", has_tri, has_large)
                end if
            case ('--min-time')
                i = i + 1
                if (i > argc) call fail("missing value after --min-time", has_tri, has_large)
                call get_command_argument(i, arg)
                call read_real(arg, min_time, has_tri, has_large)
            case ('--sizes')
                i = i + 1
                if (i > argc) call fail("missing value after --sizes", has_tri, has_large)
                call get_command_argument(i, arg)
                call parse_sizes_list(trim(arg), sizes, has_tri, has_large)
                got_sizes_list = .true.
            case default
                if (index(arg, '--min-time=') == 1) then
                    call read_real(arg(len('--min-time=') + 1:), min_time, has_tri, has_large)
                else if (index(arg, '--sizes=') == 1) then
                    call parse_sizes_list(trim(arg(len('--sizes=') + 1:)), sizes, has_tri, has_large)
                    got_sizes_list = .true.
                else
                    npos = npos + 1
                    if (npos > size(positional)) then
                        call fail("expected size range as START STOP STRIDE", has_tri, has_large)
                    end if
                    call read_int(arg, positional(npos), has_tri, has_large)
                end if
            end select
            i = i + 1
        end do

        if (got_sizes_list .and. npos > 0) then
            call fail("cannot combine --sizes with positional START STOP STRIDE", has_tri, has_large)
        else if (got_sizes_list) then
            return
        else if (npos == 0) then
            if (has_large .and. present(large_sizes)) then
                if (large) then
                    sizes = large_sizes
                    return
                end if
            end if
            sizes = default_sizes
        else if (npos == 3) then
            sizes = inclusive_range(positional(1), positional(2), positional(3))
        else
            call fail("expected size range as START STOP STRIDE", has_tri, has_large)
        end if
    end subroutine

    !! Parse a comma-separated list of positive integers (e.g. "8,16,32,64").
    subroutine parse_sizes_list(text, values, has_tri, has_large)
        character(len=*),     intent(in)  :: text
        integer, allocatable, intent(out) :: values(:)
        logical, optional,    intent(in)  :: has_tri, has_large
        integer :: count, p, q, idx, nlen, val

        nlen = len_trim(text)
        if (nlen == 0) call fail("empty --sizes list", has_tri, has_large)

        count = 1
        do p = 1, nlen
            if (text(p:p) == ',') count = count + 1
        end do
        allocate(values(count))

        idx = 1
        p = 1
        do while (p <= nlen)
            q = index(text(p:nlen), ',')
            if (q == 0) then
                call read_int(text(p:nlen), val, has_tri, has_large)
                p = nlen + 1
            else
                call read_int(text(p:p+q-2), val, has_tri, has_large)
                p = p + q
            end if
            if (val <= 0) call fail("sizes must be positive integers", has_tri, has_large)
            values(idx) = val
            idx = idx + 1
        end do
    end subroutine

    !! The values of `do n = first, last, step` as an array.
    impure function inclusive_range(first, last, step) result(values)
        integer, intent(in)  :: first, last, step
        integer, allocatable :: values(:)
        integer :: n

        if (step == 0) call fail("stride must be nonzero")
        values = [(n, n = first, last, step)]
        if (size(values) == 0) call fail("range is empty")
    end function

    subroutine read_int(text, n, has_tri, has_large)
        character(len=*),  intent(in)  :: text
        integer,           intent(out) :: n
        logical, optional, intent(in)  :: has_tri, has_large
        integer :: ios
        read(text, *, iostat=ios) n
        if (ios /= 0) call fail("expected an integer value", has_tri, has_large)
    end subroutine

    subroutine read_real(text, x, has_tri, has_large)
        character(len=*),  intent(in)  :: text
        real(dp),          intent(out) :: x
        logical, optional, intent(in)  :: has_tri, has_large
        integer :: ios
        read(text, *, iostat=ios) x
        if (ios /= 0 .or. x <= 0.0_dp) then
            call fail("expected a positive real value for --min-time", has_tri, has_large)
        end if
    end subroutine

    subroutine print_usage(has_tri, has_large)
        logical, optional, intent(in) :: has_tri, has_large
        character(len=256) :: prog
        character(len=64)  :: extra
        extra = ""
        if (present(has_tri)) then
            if (has_tri) extra = trim(extra) // " [--tri]"
        end if
        if (present(has_large)) then
            if (has_large) extra = trim(extra) // " [--large]"
        end if
        call get_command_argument(0, prog)
        write(*, '(A)') "Usage: " // trim(prog) // trim(extra) // &
            " [--min-time SECONDS] [--sizes N1,N2,... | START STOP STRIDE]"
        write(*, '(A)') "Size range START STOP STRIDE is inclusive; --sizes accepts a comma-separated list."
        write(*, '(A)') "With no sizes given, a built-in geometric size list is used."
    end subroutine

    subroutine fail(message, has_tri, has_large)
        character(len=*),  intent(in) :: message
        logical, optional, intent(in) :: has_tri, has_large
        write(*, '(A,1X,A)') "ERROR:", trim(message)
        call print_usage(has_tri, has_large)
        error stop 1
    end subroutine

end module reclu_benchmark_utils
