program bench_idamax_tri
    !! Micro-benchmark for the pivot search as it actually appears in a
    !! right-looking LU factorization. Where bench_idamax times a *single*
    !! maxloc(abs(a)) call over a panel of fixed length, this benchmark sweeps
    !! the whole lower triangle of a square matrix: for each column k it searches
    !! a(k:n, k) for the largest-magnitude entry, exactly the pivot pass an
    !! unblocked right-looking factorization performs.
    !!
    !! The work per pass is therefore N + (N-1) + ... + 1 = N(N+1)/2 elements,
    !! and -- unlike the flat panel benchmark -- it is dominated by the *short*
    !! columns near the bottom-right corner, where per-call overhead and the
    !! scalar tail matter far more than peak vectorized bandwidth. This is the
    !! more representative pattern for pivot search during factorization.
    !!
    !! The kernels live in the find_pivot module and are shared with bench_idamax;
    !! here we drive each of them across the same triangular sweep and time them
    !! against each other (and against the reference BLAS idamax, when linked).
    use iso_fortran_env, only: dp => real64, int64
    use reclu_pivot_kernels, only: find_pivot_proc, find_pivot_maxloc, &
        find_pivot_runmax, find_pivot_reclu, find_pivot_cmp, &
        find_pivot_chunk8, find_pivot_chunk16, find_pivot_chunk32
    use reclu_pivot_kernels, only: find_pivot_idamax
    use reclu_pivot_kernels, only: find_pivot_c
    use reclu_benchmark_utils, only: parse_size_args
    implicit none

    ! Matrix order N. The pass touches N(N+1)/2 elements, so the largest sizes
    ! here already scan as many elements as the largest panel in bench_idamax.
    ! The unblocked path matters most for N < 100, so the default list samples
    ! that range densely and keeps a couple of larger points for reference.
    ! (Used when no size range is given on the command line; see
    ! reclu_benchmark_utils for the START STOP STRIDE option.)
    integer, parameter :: default_sizes(*) = &
        [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200]
    integer, allocatable :: sizes(:)
    real(dp) :: min_time

    real(dp), allocatable :: a(:,:)
    integer  :: n, k
    integer(int64) :: sink  ! consumes results so the search is not elided

    ! Set by `bench`, read by `report` (host association) so the iteration count
    ! and wall time behind each rate can be printed alongside it.
    integer  :: last_reps
    real(dp) :: last_time

    sink = 0_int64

    call parse_size_args(default_sizes, sizes, min_time)

    ! --- Benchmark sweep ---
    ! One result per line: N, kernel name, Gelem/s (billion elements scanned per
    ! second, counting the full lower triangle), the auto-scaled iteration count,
    ! and the total elapsed time.
    write(*, '(A9, 2X, A, T30, A9, 2X, A12, 2X, A12)') &
        "n", "kernel", "Gelem/s", "iters", "time(s)"
    write(*, '(A)') repeat('-', 66)

    do k = 1, size(sizes)
        n = sizes(k)
        allocate(a(n, n))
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

    ! Auto-scales the repetition count until at least half a second of wall time
    ! has elapsed, then reports throughput in Gelem/s over the full triangular
    ! sweep (N(N+1)/2 elements per pass).
    !
    ! As in bench_idamax, the kernels are pure and the matrix is loop invariant,
    ! so the optimizer could hoist the whole pass out of the timing loop. We work
    ! on a private copy and fold every pivot index into the host-associated
    ! `sink`, then perturb one element of `work` from `sink` before the next
    ! pass -- a genuine loop-carried dependency the optimizer must respect. The
    ! perturbation is bounded and tiny, so it never changes the work done.
    real(dp) function bench(routine, n, a)
        procedure(find_pivot_proc) :: routine
        integer,  intent(in)       :: n
        real(dp), intent(in)       :: a(n, n)
        real(dp), allocatable :: work(:,:)
        integer(int64) :: t0, t1, rate
        integer        :: reps, i, k, ip, j
        real(dp)       :: elapsed, elems
        work = a
        elems = real(n, dp) * real(n + 1, dp) / 2.0_dp
        reps = 1
        do
            call system_clock(t0, rate)
            do i = 1, reps
                ! The pivot pass of a right-looking factorization: column k
                ! searches the trailing segment a(k:n, k), which is contiguous
                ! in column-major storage.
                do k = 1, n
                    ip = routine(work(k:n, k), n - k + 1)
                    sink = sink + int(ip + k - 1, int64)
                end do
                j = int(modulo(sink, int(n, int64)), kind(j)) + 1
                work(j, j) = a(j, j) + real(modulo(sink, 8_int64), dp) * 1.0e-13_dp
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= min_time .or. reps > huge(reps)/2) exit
            reps = reps * 2
        end do
        last_reps = reps
        last_time = elapsed
        bench = elems * reps / (elapsed * 1.0e9_dp)
    end function

end program
