program bench_idamax
    !! Micro-benchmark for the pivot search maxloc(abs(a)) used by an LU
    !! factorization (BLAS IDAMAX).
    !!
    !! Modes:
    !!   - Default: times a single scan over a flat vector of length n.
    !!   - `--tri`: times a full lower-triangle sweep of an n x n matrix
    !!     (columns k = 1..n searching a(k:n, k), total n(n+1)/2 elements),
    !!     matching the shrinking-column pivot pass of right-looking LU.
    !!
    !! Compiler notes gathered while writing this benchmark:
    !!   - ifort 2021.9 and gfortran 14.2 vectorize maxloc(abs(a)) well.
    !!   - flang-new v19.1 materializes abs(a) into a heap temporary, so the
    !!     explicit scalar loop is much faster there.
    use iso_fortran_env, only: dp => real64, int64
    use reclu_pivot_kernels, only: find_pivot_proc, find_pivot_maxloc, &
        find_pivot_runmax, find_pivot_reclu, find_pivot_cmp, &
        find_pivot_chunk8, find_pivot_chunk16, find_pivot_chunk32, &
        find_pivot_idamax, find_pivot_c
    use reclu_benchmark_utils, only: parse_args, next_reps, &
        print_bench_header, report_bench_row
    implicit none

    integer, parameter :: default_sizes(*) = [8, 12, 16, 24, 32, 48, 64, 96, &
                                              128, 192, 256, 384, 512]
    integer, allocatable :: sizes(:)
    real(dp) :: min_time
    logical  :: tri_mode

    real(dp), allocatable :: a(:), mat(:,:)
    integer  :: n, k
    integer(int64) :: sink  ! consumes results so the search is not elided

    sink = 0_int64

    call parse_args(default_sizes, sizes, min_time, tri=tri_mode)
    call print_bench_header("Gelem/s", "iters")

    do k = 1, size(sizes)
        n = sizes(k)
        if (tri_mode) then
            allocate(mat(n, n))
            call random_number(mat)
            mat = 2.0_dp * mat - 1.0_dp   ! shift to [-1,1) so abs() matters
        else
            allocate(a(n))
            call random_number(a)
            a = 2.0_dp * a - 1.0_dp
        end if

        call run_one("idamax",       find_pivot_idamax)
        call run_one("maxloc",       find_pivot_maxloc)
        call run_one("loop_runmax",  find_pivot_runmax)
        call run_one("reclu",        find_pivot_reclu)
        call run_one("loop_cmp",     find_pivot_cmp)
        call run_one("chunk8",       find_pivot_chunk8)
        call run_one("chunk16",      find_pivot_chunk16)
        call run_one("chunk32",      find_pivot_chunk32)
        call run_one("find_pivot_c", find_pivot_c)
        print '()'

        if (tri_mode) then
            deallocate(mat)
        else
            deallocate(a)
        end if
    end do

    ! Touch the accumulator so the optimizer cannot discard the whole sweep.
    if (sink == -1_int64) print '(A)', "unreachable"

contains

    subroutine run_one(name, routine)
        character(len=*), intent(in) :: name
        procedure(find_pivot_proc)   :: routine
        integer  :: reps
        real(dp) :: gelems, elapsed

        if (tri_mode) then
            call bench_tri(routine, n, mat, gelems, reps, elapsed)
        else
            call bench_flat(routine, n, a, gelems, reps, elapsed)
        end if
        call report_bench_row(n, name, gelems, reps, elapsed)
    end subroutine

    ! Auto-scales the repetition count until at least min_time has elapsed.
    ! Because the kernels are pure, each pass feeds `sink` back into one element
    ! of a private copy `work`, creating a genuine loop-carried dependency so
    ! the optimizer cannot hoist the call out of the timing loop.
    subroutine bench_flat(routine, n, vec, gelems, reps, elapsed)
        procedure(find_pivot_proc) :: routine
        integer,  intent(in)       :: n
        real(dp), intent(in)       :: vec(n)
        real(dp), intent(out)      :: gelems, elapsed
        integer,  intent(out)      :: reps
        real(dp), allocatable :: work(:)
        integer(int64) :: t0, t1, rate
        integer        :: i, j

        work = vec
        reps = 1
        do
            call system_clock(t0, rate)
            do i = 1, reps
                sink = sink + routine(work, n)
                j = int(modulo(sink, int(n, int64)), kind(j)) + 1
                work(j) = vec(j) + real(modulo(sink, 8_int64), dp) * 1.0e-13_dp
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= min_time .or. reps >= huge(reps)) exit
            reps = next_reps(reps, elapsed, min_time)
        end do
        gelems = real(n, dp) * reps / (elapsed * 1.0e9_dp)
    end subroutine

    ! Full lower-triangle sweep: for each column col = 1..n, search
    ! work(col:n, col) (n(n+1)/2 elements per pass).
    subroutine bench_tri(routine, n, m, gelems, reps, elapsed)
        procedure(find_pivot_proc) :: routine
        integer,  intent(in)       :: n
        real(dp), intent(in)       :: m(n, n)
        real(dp), intent(out)      :: gelems, elapsed
        integer,  intent(out)      :: reps
        real(dp), allocatable :: work(:,:)
        integer(int64) :: t0, t1, rate
        integer        :: i, col, ip, j
        real(dp)       :: elems

        work = m
        elems = real(n, dp) * real(n + 1, dp) / 2.0_dp
        reps = 1
        do
            call system_clock(t0, rate)
            do i = 1, reps
                do col = 1, n
                    ip = routine(work(col:n, col), n - col + 1)
                    sink = sink + int(ip + col - 1, int64)
                end do
                j = int(modulo(sink, int(n, int64)), kind(j)) + 1
                work(j, j) = m(j, j) + real(modulo(sink, 8_int64), dp) * 1.0e-13_dp
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= min_time .or. reps >= huge(reps)) exit
            reps = next_reps(reps, elapsed, min_time)
        end do
        gelems = elems * reps / (elapsed * 1.0e9_dp)
    end subroutine

end program
