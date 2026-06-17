program idamax_bench
    !! Micro-benchmark for the pivot search maxloc(abs(a)) used by an LU
    !! factorization. In BLAS this is the IDAMAX function. Several Fortran
    !! spellings are compared against the reference BLAS idamax (when linked).
    !!
    !! Compiler notes gathered while writing this benchmark:
    !!   - ifort 2021.9 and gfortran 14.2 vectorize maxloc(abs(a)) well.
    !!   - flang-new v19.1 materializes abs(a) into a heap temporary, so the
    !!     explicit scalar loop is much faster there.
    use iso_fortran_env, only: dp => real64, int64
    implicit none

    ! The pivot search is dominated by the small sizes: an LU factorization
    ! recurses by splitting into blocks, so the panel handed to the search stays
    ! small (roughly 1..1000) and large N never reach this kernel. The large-N,
    ! memory-bound regime is interesting in its own right but belongs in a
    ! separate benchmark.
    integer, parameter :: sizes(*) = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]

    real(dp), allocatable :: a(:)
    integer  :: n, k
    integer(int64) :: sink  ! consumes results so the search is not elided

#ifdef RECLU_BENCH_HAS_BLAS
    interface
        integer function idamax(n, dx, incx)
            import :: dp
            integer,  intent(in) :: n, incx
            real(dp), intent(in) :: dx(*)
        end function
    end interface
#endif

    abstract interface
        integer function pivot_kernel(n, a)
            import :: dp
            integer,  intent(in) :: n
            real(dp), intent(in) :: a(n)
        end function
    end interface

    sink = 0_int64

    ! --- Correctness checks ---
    ! A small array whose extremum (in magnitude) sits at a known, unique
    ! position so every kernel must agree on the index.
    block
        real(dp) :: t(7)
        integer  :: want
        t    = [0.3_dp, -0.1_dp, 0.7_dp, -2.5_dp, 1.2_dp, 0.4_dp, -0.9_dp]
        want = 4  ! |-2.5| is the largest
#ifdef RECLU_BENCH_HAS_BLAS
        call check("idamax",       pivot_blas(size(t), t),       want)
#endif
        call check("maxloc",       pivot_maxloc(size(t), t),     want)
        call check("loop_runmax",  pivot_runmax(size(t), t),     want)
        call check("loop_cmp",     pivot_cmp(size(t), t),        want)
        print '(A)', "All correctness checks passed."
        print '()'
    end block

    ! --- Benchmark sweep ---
    ! One result per line: n, kernel name, Gelem/s (billion elements scanned per
    ! second). At these sizes the panel fits in cache, so the rate is set by
    ! per-call overhead and how well the scan vectorizes rather than by memory
    ! bandwidth.
    write(*, '(A9, 2X, A, T30, A)') "n", "kernel", "Gelem/s"
    write(*, '(A)') repeat('-', 40)

    do k = 1, size(sizes)
        n = sizes(k)
        allocate(a(n))
        call random_number(a)
        a = 2.0_dp * a - 1.0_dp   ! shift to [-1,1) so abs() actually matters

#ifdef RECLU_BENCH_HAS_BLAS
        call report(n, "idamax",      bench(pivot_blas,   n, a))
#endif
        call report(n, "maxloc",      bench(pivot_maxloc, n, a))
        call report(n, "loop_runmax", bench(pivot_runmax, n, a))
        call report(n, "loop_cmp",    bench(pivot_cmp,    n, a))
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
        write(*, '(I9, 2X, A, T30, F9.3)') n, name, gelems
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
        procedure(pivot_kernel) :: routine
        integer,  intent(in)    :: n
        real(dp), intent(in)    :: a(n)
        real(dp), allocatable :: work(:)
        integer(int64) :: t0, t1, rate
        integer        :: reps, i, j
        real(dp)       :: elapsed
        work = a
        reps = 1
        do
            call system_clock(t0, rate)
            do i = 1, reps
                sink = sink + routine(n, work)
                j = int(modulo(sink, int(n, int64)), kind(j)) + 1
                work(j) = a(j) + real(modulo(sink, 8_int64), dp) * 1.0e-13_dp
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= 0.5_dp .or. reps > huge(reps)/2) exit
            reps = reps * 2
        end do
        bench = real(n, dp) * reps / (elapsed * 1.0e9_dp)
    end function

    subroutine check(name, got, want)
        character(len=*), intent(in) :: name
        integer,          intent(in) :: got, want
        if (got /= want) then
            write(*, '(A,1X,A,1X,A,I0,A,I0)') &
                "FAIL:", trim(name), "got ", got, " expected ", want
            error stop 1
        end if
    end subroutine

#ifdef RECLU_BENCH_HAS_BLAS
    ! Thin wrapper giving the BLAS idamax the abstract-interface signature.
    integer function pivot_blas(n, a)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        pivot_blas = idamax(n, a, 1)
    end function
#endif

    ! The idiomatic Fortran spelling.
    pure integer function pivot_maxloc(n, a)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        pivot_maxloc = maxloc(abs(a), dim=1)
    end function

    ! Explicit loop carrying the running maximum, so abs() is evaluated once
    ! per element (the spelling BLAS idamax uses).
    pure integer function pivot_runmax(n, a)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        integer  :: i
        real(dp) :: amax, aa
        pivot_runmax = 1
        amax = abs(a(1))
        do i = 2, n
            aa = abs(a(i))
            if (aa > amax) then
                amax = aa
                pivot_runmax = i
            end if
        end do
    end function

    ! Explicit loop comparing against abs(a(ip)) each time; recomputes the
    ! incumbent's magnitude but keeps no extra scalar.
    pure integer function pivot_cmp(n, a)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        integer :: i
        pivot_cmp = 1
        do i = 2, n
            if (abs(a(i)) > abs(a(pivot_cmp))) pivot_cmp = i
        end do
    end function

end program
