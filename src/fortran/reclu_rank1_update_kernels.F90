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

    subroutine dger_c(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda, *)
        call c_dger(int(m, c_int), int(n, c_int), x, y, int(incy, c_int), &
            a, int(lda, c_int))
    end subroutine

    subroutine dger_nested(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda, *)
        integer :: i, j
        do j = 1, n
            do i = 1, m
                a(i, j) = a(i, j) - x(i) * y(1 + (j - 1) * incy)
            end do
        end do
    end subroutine

    subroutine dger_dc(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda, *)
        integer :: i, j
        do concurrent (j = 1:n, i = 1:m)
            a(i, j) = a(i, j) - x(i) * y(1 + (j - 1) * incy)
        end do
    end subroutine

    subroutine dger_col(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda, *)
        integer :: j
        do j = 1, n
            a(:m, j) = a(:m, j) - y(1 + (j - 1) * incy) * x
        end do
    end subroutine

    subroutine dger_forall(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda, *)
        integer :: i, j
        forall (j = 1:n, i = 1:m)
            a(i, j) = a(i, j) - x(i) * y(1 + (j - 1) * incy)
        end forall
    end subroutine

    subroutine dger_blas(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda, *)
        interface
            subroutine dger(m, n, alpha, x, incx, y, incy, a, lda)
                import :: dp
                integer,  intent(in)    :: m, n, incx, incy, lda
                real(dp), intent(in)    :: alpha, x(*), y(*)
                real(dp), intent(inout) :: a(lda, *)
            end subroutine
        end interface
        call dger(m, n, -1.0_dp, x, 1, y, incy, a, lda)
    end subroutine

    ! Rank-4 SIMD update: a(1:m, 1:n) -= l(1:m, 1:4) * u(1:4, 1:n).
    subroutine dger4_c(m, n, l, ldl, u, ldu, a, lda)
        integer,  intent(in)    :: m, n, ldl, ldu, lda
        real(dp), intent(in)    :: l(ldl, *), u(ldu, *)
        real(dp), intent(inout) :: a(lda, *)
        call c_dger4(int(m, c_int), int(n, c_int), l, int(ldl, c_int), &
            u, int(ldu, c_int), a, int(lda, c_int))
    end subroutine dger4_c

end module reclu_rank1_update_kernels
