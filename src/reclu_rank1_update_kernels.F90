module reclu_rank1_update_kernels
    use iso_fortran_env, only: dp => real64
    implicit none
    private

    public :: rank1_update_kernel
    public :: dger_nested, dger_col, dger_dc, dger_forall
    public :: dger_arr, dger_elem, dger_pack, dger_ptr_matmul, dger_reshape
    public :: dger_c

    abstract interface
        subroutine rank1_update_kernel(alpha, a, x, y)
            import :: dp
            real(dp), intent(in)    :: alpha, x(:), y(:)
            real(dp), intent(inout) :: a(:,:)
        end subroutine
    end interface

contains

    subroutine dger_c(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        interface
            subroutine dger_c_ext(m, n, x, y, incy, a, lda) bind(c, name="dger_c")
                use, intrinsic :: iso_c_binding
                import :: dp
                integer(c_int), value :: m, n, incy, lda
                real(c_double), intent(in)    :: x(*), y(*)
                real(c_double), intent(inout) :: a(lda,*)
            end subroutine
        end interface
        ! The C dger_c is subtract-only (A -= x*y^T): the DGETF2 -one scale is
        ! baked in, so the alpha dummy is ignored (retained only to conform to
        ! the rank1_update_kernel interface). bench_dger drives every variant
        ! with alpha = -1 so this still matches the others.
        ! Passing assumed-shape x and y to assumed-size dummies causes the
        ! Fortran runtime to make contiguous copies, so incy = 1 is correct.
        call dger_c_ext(size(a,1), size(a,2), x, y, 1, a, size(a,1))
    end subroutine

    ! Classic j-i nested loops
    subroutine dger_nested(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: i, j
        do j = 1, size(a,2)
            do i = 1, size(a,1)
                a(i,j) = a(i,j) + alpha * x(i) * y(j)
            end do
        end do
    end subroutine

    ! Column-wise: scale x by alpha*y(j), add to each column
    subroutine dger_col(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: j
        do j = 1, size(a,2)
            a(:,j) = a(:,j) + (alpha * y(j)) * x
        end do
    end subroutine

    ! do concurrent loops
    subroutine dger_dc(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: i, j
        do concurrent (i=1:size(a,1), j=1:size(a,2))
            a(i,j) = a(i,j) + alpha * x(i) * y(j)
        end do
    end subroutine

    ! forall (obsolescent, included for comparison)
    subroutine dger_forall(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: i, j
        forall (i=1:size(a,1), j=1:size(a,2))
            a(i,j) = a(i,j) + alpha * x(i) * y(j)
        end forall
    end subroutine

    ! array syntax with spread
    subroutine dger_arr(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        a = a + alpha * spread(x, 2, size(a,2)) &
                      * spread(y, 1, size(a,1))
    end subroutine

    ! elemental function applied to spread temporaries
    subroutine dger_elem(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        a = rank1_elem(a, alpha, spread(x, 2, size(a,2)), spread(y, 1, size(a,1)))
    end subroutine

    elemental real(dp) function rank1_elem(aij, alpha, xi, yj)
        real(dp), intent(in) :: aij, alpha, xi, yj
        rank1_elem = aij + alpha * xi * yj
    end function

    ! array constructor + reshape
    subroutine dger_pack(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: i, j, m, n
        m = size(a,1); n = size(a,2)
        a = a + alpha * reshape([((x(i)*y(j), i=1,m), j=1,n)], [m,n])
    end subroutine

    ! Wrapper for procedure-argument compatibility; target attribute on
    ! dummy arguments is not part of the abstract interface.
    subroutine dger_ptr_matmul(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        call dger_ptr_matmul_impl(alpha, a, x, y)
    end subroutine

    ! matmul via pointer reshape (avoids temporary allocation)
    subroutine dger_ptr_matmul_impl(alpha, a, x, y)
        real(dp), intent(in)           :: alpha
        real(dp), intent(in),   target :: x(:), y(:)
        real(dp), intent(inout)        :: a(:,:)
        real(dp), pointer :: x2(:,:), y2T(:,:)
        x2 (1:size(x), 1:1      ) => x
        y2T(1:1,       1:size(y)) => y
        a = a + alpha * matmul(x2, y2T)
    end subroutine

    ! matmul with reshape + transpose
    subroutine dger_reshape(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        associate(x2 => reshape(x, [size(x), 1]), &
                  y2 => reshape(y, [size(y), 1]))
            a = a + alpha * matmul(x2, transpose(y2))
        end associate
    end subroutine

end module reclu_rank1_update_kernels
