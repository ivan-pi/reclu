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
    public :: find_pivot_maxloc, find_pivot_runmax, find_pivot_cmp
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

#ifdef RECLU_BENCH_HAS_BLAS
    ! Thin wrapper around the reference BLAS idamax (returns 0 for n < 1).
    integer function find_pivot_idamax(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        ip = idamax(n, a, 1)
    end function
#endif

end module
