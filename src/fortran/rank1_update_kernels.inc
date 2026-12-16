! Bodies of the rank-1 trailing-update kernels, shared by
! reclu_rank1_update_kernels and the optional Fortran study path in reclu.F90.
! The including scope provides `dp`, `c_int`, and `c_dger` by host association.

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
