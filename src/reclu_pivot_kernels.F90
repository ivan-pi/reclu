module reclu_pivot_kernels
    !! Pivot-search kernels for an LU factorization: each returns the 1-based
    !! index of the entry of largest magnitude in a(1:n) -- the BLAS IDAMAX
    !! operation -- or 0 when n < 1.
    !!
    !! Ties are resolved towards the first occurrence, matching maxloc and the
    !! reference BLAS idamax. Several spellings are provided so the micro-
    !! benchmark (bench_idamax) can compare how compilers vectorize them; their
    !! shared semantics are pinned by test/test_find_pivot.F90.
    use iso_fortran_env, only: dp => real64
    implicit none
    private

    public :: find_pivot_proc
    public :: find_pivot_maxloc, find_pivot_runmax, find_pivot_reclu, &
        find_pivot_cmp
    public :: find_pivot_chunk8, find_pivot_chunk16, find_pivot_chunk32
#ifdef RECLU_BENCH_HAS_BLAS
    public :: find_pivot_idamax
#endif
#ifdef RECLU_BENCH_HAS_AVX2
    public :: find_pivot_avx2
#endif
#ifdef RECLU_BENCH_HAS_NEON
    public :: find_pivot_neon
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

#ifdef RECLU_BENCH_HAS_AVX2
    interface
        function c_find_pivot_avx2(a, n) bind(c, name="find_pivot_avx2")
            use iso_c_binding, only: c_double, c_int
            integer(c_int) :: c_find_pivot_avx2
            real(c_double), intent(in) :: a(*)
            integer(c_int), value :: n
        end function
    end interface
#endif

#ifdef RECLU_BENCH_HAS_NEON
    interface
        function c_find_pivot_neon(a, n) bind(c, name="find_pivot_neon")
            use iso_c_binding, only: c_double, c_int
            integer(c_int) :: c_find_pivot_neon
            real(c_double), intent(in) :: a(*)
            integer(c_int), value :: n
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

    ! Chunked, SIMD-friendly search (runs well with gfortran): a vectorizable
    ! max-reduction over fixed clen-element blocks (chunk_amax), rescanning only
    ! the winning block for the index (chunk_find), with a scalar tail. The block
    ! length is the only difference between chunk8/chunk16/chunk32 -- the body is
    ! shared via find_pivot_chunk.inc so each is specialized on a compile-time-
    ! constant clen. Assumes a well-formed (finite) input, which keeps it pure.
    pure integer function find_pivot_chunk8(a, n) result(ip)
        integer, parameter :: clen = 8
#include "find_pivot_chunk.inc"
    end function

    pure integer function find_pivot_chunk16(a, n) result(ip)
        integer, parameter :: clen = 16
#include "find_pivot_chunk.inc"
    end function

    pure integer function find_pivot_chunk32(a, n) result(ip)
        integer, parameter :: clen = 32
#include "find_pivot_chunk.inc"
    end function

#ifdef RECLU_BENCH_HAS_BLAS
    ! Thin wrapper around the reference BLAS idamax (returns 0 for n < 1).
    integer function find_pivot_idamax(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        ip = idamax(n, a, 1)
    end function
#endif

#ifdef RECLU_BENCH_HAS_AVX2
    integer function find_pivot_avx2(a, n) result(ip)
        use iso_c_binding, only: c_int
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        ip = c_find_pivot_avx2(a, int(n, c_int))
    end function
#endif

#ifdef RECLU_BENCH_HAS_NEON
    integer function find_pivot_neon(a, n) result(ip)
        use iso_c_binding, only: c_int
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        ip = c_find_pivot_neon(a, int(n, c_int))
    end function
#endif

end module reclu_pivot_kernels
