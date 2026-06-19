program bench_idamax
    !! Micro-benchmark for the pivot search maxloc(abs(a)) used by an LU
    !! factorization. In BLAS this is the IDAMAX function. The kernels live in
    !! the find_pivot module; here we time several spellings against each other
    !! (and against the reference BLAS idamax, when linked).
    !!
    !! Compiler notes gathered while writing this benchmark:
    !!   - ifort 2021.9 and gfortran 14.2 vectorize maxloc(abs(a)) well.
    !!   - flang-new v19.1 materializes abs(a) into a heap temporary, so the
    !!     explicit scalar loop is much faster there.
    use iso_fortran_env, only: dp => real64, int64
    use reclu_pivot_kernels, only: find_pivot_proc, find_pivot_maxloc, &
        find_pivot_runmax, find_pivot_reclu, find_pivot_cmp, &
        find_pivot_chunk8, find_pivot_chunk16, find_pivot_chunk32
    use reclu_pivot_kernels, only: find_pivot_idamax
    use reclu_pivot_kernels, only: find_pivot_c
    use reclu_benchmark_utils, only: parse_size_args
    implicit none

    ! The pivot search is dominated by the small sizes: an LU factorization
    ! recurses by splitting into blocks, so the panel handed to the search stays
    ! small (roughly 1..1000) and large N never reach this kernel. The unblocked
    ! path is triggered most for N < 100, so the default list samples that range
    ! densely and keeps only a few larger points for reference. (Used when no
    ! size range is given on the command line; see reclu_benchmark_utils for the
    ! START STOP STRIDE option.)
    integer, parameter :: default_sizes(*) = &
        [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 500, 1000]
    integer, allocatable :: sizes(:)
    real(dp) :: min_time

    real(dp), allocatable :: a(:)
    integer  :: n, k
    integer(int64) :: sink  ! consumes results so the search is not elided

    ! Set by `bench`, read by `report` (host association) so the iteration count
    ! and wall time behind each rate can be printed alongside it.
    integer  :: last_reps
    real(dp) :: last_time

    sink = 0_int64

    call parse_size_args(default_sizes, sizes, min_time)

    ! --- Benchmark sweep ---
    ! One result per line: n, kernel name, Gelem/s (billion elements scanned per
    ! second), the auto-scaled iteration count, and the total elapsed time. At
    ! these sizes the panel fits in cache, so the rate is set by per-call
    ! overhead and how well the scan vectorizes rather than by memory bandwidth.
    write(*, '(A9, 2X, A, T30, A9, 2X, A12, 2X, A12)') &
        "n", "kernel", "Gelem/s", "iters", "time(s)"
    write(*, '(A)') repeat('-', 66)

    do k = 1, size(sizes)
        n = sizes(k)
        allocate(a(n))
        call random_number(a)
        a = 2.0_dp * a - 1.0_dp   ! shift to [-1,1) so abs() actually matters

        call report(n, "idamax",      bench(find_pivot_idamax, n, a))
        call report(n, "maxloc",      bench(find_pivot_maxloc, n, a))
        call report(n, "loop_runmax", bench(find_pivot_runmax, n, a))
        call report(n, "reclu",       bench(find_pivot_reclu,  n, a))
        call report(n, "loop_cmp",    bench(find_pivot_cmp,     n, a))
        call report(n, "chunk8",      bench(find_pivot_chunk8,  n, a))
        call report(n, "chunk16",     bench(find_pivot_chunk16, n, a))
        call report(n, "chunk32",     bench(find_pivot_chunk32, n, a))
        call report(n, "find_pivot_c", bench(find_pivot_c,      n, a))
        print '()'

        deallocate(a)
    end do

    ! Touch the accumulator so the optimizer cannot discard the whole sweep.
    if (sink == -1_int64) print '(A)', "unreachable"

contains

    subroutine report(n, name, gelems)
        integer,          intent(in) :: n
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: gelems
        write(*, '(I9, 2X, A, T30, F9.3, 2X, I12, 2X, ES12.3)') &
            n, name, gelems, last_reps, last_time
    end subroutine

    ! Auto-scales the repetition count until at least half a second of wall
    ! time has elapsed, then reports throughput in Gelem/s.
    !
    ! The kernels are pure and the input is loop invariant, so an optimizing
    ! compiler is free to hoist the call out of the timing loop and evaluate it
    ! once -- which would report a meaningless near-infinite rate (and, since
    ! `elapsed` then stays ~0, spin the rep-doubling loop until `reps`
    ! overflows). To prevent that we work on a private copy and feed each
    ! result back into a single element via the host-associated `sink`, giving a
    ! genuine loop-carried dependency the optimizer must respect. The
    ! perturbation is bounded and tiny, so it never changes the work done.
    real(dp) function bench(routine, n, a)
        procedure(find_pivot_proc) :: routine
        integer,  intent(in)       :: n
        real(dp), intent(in)       :: a(n)
        real(dp), allocatable :: work(:)
        integer(int64) :: t0, t1, rate
        integer        :: reps, i, j
        real(dp)       :: elapsed
        work = a
        reps = 1
        do
            call system_clock(t0, rate)
            do i = 1, reps
                sink = sink + routine(work, n)
                j = int(modulo(sink, int(n, int64)), kind(j)) + 1
                work(j) = a(j) + real(modulo(sink, 8_int64), dp) * 1.0e-13_dp
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= min_time .or. reps > huge(reps)/2) exit
            reps = reps * 2
        end do
        last_reps = reps
        last_time = elapsed
        bench = real(n, dp) * reps / (elapsed * 1.0e9_dp)
    end function

end program
