module reclu_pivot_kernels
    !! Pivot-search kernels for LU factorization (BLAS IDAMAX semantics:
    !! 1-based index of largest-magnitude element, earliest on ties, 0 if n < 1).
    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: iso_c_binding,   only: c_int
    use reclu_blas,          only: idamax
    use reclu_kernels_iface, only: c_find_pivot
    implicit none
    private

    public :: find_pivot_proc
    public :: find_pivot_maxloc, find_pivot_runmax, find_pivot_reclu, &
        find_pivot_cmp
    public :: find_pivot_chunk8, find_pivot_chunk16, find_pivot_chunk32
    public :: find_pivot_idamax
    public :: find_pivot_c

    abstract interface
        integer function find_pivot_proc(a, n)
            import :: dp
            integer,  intent(in) :: n
            real(dp), intent(in) :: a(n)
        end function
    end interface

contains

    pure integer function find_pivot_maxloc(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        ip = 0
        if (n < 1) return
        ip = maxloc(abs(a), dim=1)
    end function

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

    integer function find_pivot_idamax(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        ip = idamax(n, a, 1)
    end function

    integer function find_pivot_c(a, n) result(ip)
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        ip = int(c_find_pivot(a, int(n, c_int)))
    end function

end module reclu_pivot_kernels
