module find_pivot
    !! Pivot-search kernels for an LU factorization: each returns the 1-based
    !! index of the entry of largest magnitude in a(1:n) -- the BLAS IDAMAX
    !! operation -- or 0 when n < 1.
    !!
    !! Ties are resolved towards the first occurrence, matching maxloc and the
    !! reference BLAS idamax. Several spellings are provided so the micro-
    !! benchmark (idamax_bench) can compare how compilers vectorize them; their
    !! shared semantics are pinned by test/test_find_pivot.F90.
    use iso_fortran_env, only: dp => real64
    implicit none
    private

    public :: find_pivot_proc
    public :: find_pivot_maxloc, find_pivot_runmax, find_pivot_reclu, &
        find_pivot_cmp, find_pivot_chunk3
#ifdef RECLU_BENCH_HAS_BLAS
    public :: find_pivot_idamax
#endif

    abstract interface
        ! Common shape of every kernel. Deliberately *not* pure so the impure
        ! BLAS wrapper below also conforms; the pure kernels still match.
        integer function find_pivot_proc(a, n)
            import :: dp
            integer,  intent(in) :: n
            real(dp), intent(in) :: a(n)
        end function
    end interface

#ifdef RECLU_BENCH_HAS_BLAS
    interface
        integer function idamax(n, dx, incx)
            import :: dp
            integer,  intent(in) :: n, incx
            real(dp), intent(in) :: dx(*)
        end function
    end interface
#endif

contains

    ! The idiomatic Fortran spelling. maxloc of a zero-size array yields 0.
    pure integer function find_pivot_maxloc(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        ip = maxloc(abs(a), dim=1)
    end function

    ! Explicit loop carrying the running maximum, so abs() is evaluated once
    ! per element (the spelling BLAS idamax uses).
    pure integer function find_pivot_runmax(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        integer  :: i
        real(dp) :: amax, aa
        ip = 0
        if (n < 1) return
        ip = 1
        amax = abs(a(1))
        do i = 2, n
            aa = abs(a(i))
            if (aa > amax) then
                amax = aa
                ip = i
            end if
        end do
    end function

    ! Branchless-friendly variant after RecursiveFactorization.jl:
    !   https://github.com/JuliaLinearAlgebra/RecursiveFactorization.jl/blob/6e2de52/src/lu.jl#L291
    ! Like find_pivot_runmax, but the comparison is hoisted into a logical so the
    ! loop body has no data-dependent branch -- some compilers turn the update
    ! into a predicated (conditional-move) sequence. Fortran < 2023 has no
    ! conditional expression, so the update itself is still written with an if.
    pure integer function find_pivot_reclu(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        integer  :: i
        real(dp) :: amax, absi
        logical  :: isnewmax
        ip = 0
        if (n < 1) return
        ip = 1
        amax = abs(a(1))
        do i = 2, n
            absi = abs(a(i))
            isnewmax = absi > amax
            if (isnewmax) then
                ip = i
                amax = absi
            end if
        end do
    end function

    ! Explicit loop comparing against abs(a(ip)) each time; recomputes the
    ! incumbent's magnitude but keeps no extra scalar.
    pure integer function find_pivot_cmp(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        integer :: i
        ip = 0
        if (n < 1) return
        ip = 1
        do i = 2, n
            if (abs(a(i)) > abs(a(ip))) ip = i
        end do
    end function

    ! Chunked, SIMD-friendly search (runs well with gfortran). The array is
    ! scanned in fixed 32-element blocks: amax_32 reduces each block to its
    ! largest magnitude with a vectorizable max-reduction, and only the winning
    ! block is rescanned by find_32 to recover the index; a scalar tail mops up
    ! the < 32-element remainder. Not pure -- keeps a defensive error stop.
    integer function find_pivot_chunk3(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        integer  :: i, k, rem, offset
        real(dp) :: aa, best, val

        ip = 0
        if (n < 1) return

        rem  = n - 1
        best = abs(a(1))
        ip   = 1

        if (n >= 32) then
            do i = 1, n - 31, 32
                val = amax_32(a(i:i+31))
                if (val > best) then
                    best = val
                    ip   = i
                end if
            end do
            rem = n - i + 1

            offset = find_32(a(ip:ip+31), best)
            if (offset > 0) then
                ip = offset + (ip - 1)
            else
                error stop "find_pivot_chunk3: winning value not found in block"
            end if
        end if

        ! Tail loop over the remaining < 32 elements.
        !GCC$ unroll 0
        do k = n - rem, n
            aa = abs(a(k))
            if (aa > best) then
                ip   = k
                best = aa
            end if
        end do

    contains

        ! Largest magnitude in a 32-element block, as a max-reduction the
        ! compiler can vectorize.
        function amax_32(a) result(best)
            real(dp), intent(in) :: a(32)
            real(dp) :: best
            integer  :: i
            best = 0.0_dp
            !$omp simd reduction(max: best)
            do i = 1, 32
                best = max(abs(a(i)), best)
            end do
        end function

        ! Index (1..32) of the first block entry whose magnitude equals val, or
        ! 0 if none. val comes from amax_32 over this same block, so the equality
        ! is exact.
        function find_32(a, val) result(idx)
            real(dp), intent(in) :: a(32)
            real(dp), intent(in) :: val
            integer :: i, idx
            !GCC$ unroll 0
            do i = 1, 32
                if (abs(a(i)) == val) then
                    idx = i
                    return
                end if
            end do
            idx = 0
        end function

    end function

#ifdef RECLU_BENCH_HAS_BLAS
    ! Thin wrapper around the reference BLAS idamax (returns 0 for n < 1).
    integer function find_pivot_idamax(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        ip = idamax(n, a, 1)
    end function
#endif

end module
