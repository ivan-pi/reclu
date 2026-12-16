module reclu_rank1_update_kernels
    !! Rank-1 (and rank-4) trailing-update kernels for LU panel benchmarks
    !! and unit tests. All C kernels are reached through standard ISO_C_BINDING
    !! interfaces in reclu_kernels_iface (no trailing-underscore hacks).
    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: iso_c_binding,   only: c_int
    use reclu_kernels_iface, only: c_dger, c_dger4
    implicit none
    private

    public :: rank1_update_kernel
    public :: dger_nested, dger_dc, dger_col, dger_forall
    public :: dger_blas, dger_c, dger4_c

    abstract interface
        subroutine rank1_update_kernel(m, n, a, lda, x, y, incy)
            import :: dp
            integer,  intent(in)    :: m, n, lda, incy
            real(dp), intent(in)    :: x(m), y(*)
            real(dp), intent(inout) :: a(lda, *)
        end subroutine
    end interface

contains

#include "rank1_update_kernels.inc"

    ! Rank-4 SIMD update: a(1:m, 1:n) -= l(1:m, 1:4) * u(1:4, 1:n).
    subroutine dger4_c(m, n, l, ldl, u, ldu, a, lda)
        integer,  intent(in)    :: m, n, ldl, ldu, lda
        real(dp), intent(in)    :: l(ldl, *), u(ldu, *)
        real(dp), intent(inout) :: a(lda, *)
        call c_dger4(int(m, c_int), int(n, c_int), l, int(ldl, c_int), &
            u, int(ldu, c_int), a, int(lda, c_int))
    end subroutine dger4_c

end module reclu_rank1_update_kernels
