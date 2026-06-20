! Bodies of the rank-1 trailing-update kernels, shared by the standalone
! reclu_rank1_update_kernels module (used by bench_dger and as a normal library
! module) and -- textually included into reclu_lu -- by the unblocked LU, so the
! kernel selected with the RECLU_RANK1_UPDATE macro is inlined rather than called
! across a module boundary.
!
! Every kernel computes the subtract-only rank-1 update
!
!     a(1:m,1:n) := a(1:m,1:n) - x(1:m) * y(1:1+(n-1)*incy:incy)^T
!
! in place: `a` has leading dimension lda (so a(i,j) addresses the parent matrix
! entry directly, no copy), x is the contiguous pivot column (incx = 1), and y is
! the pivot row read with stride incy. The DGETF2 -1 scale is baked in, so there
! is no alpha argument; the BLAS adapter supplies alpha = -1. The including scope
! must provide `dp` (and, for dger_c, c_int/c_double) by host association.
!
! x is dimensioned x(m) explicitly -- pinning the extent helps the compiler.

    ! Classic j-i nested loops; the pivot-row entry is hoisted out of the inner
    ! loop, mirroring the reference DGETF2 update.
    subroutine dger_nested(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda,*)
        integer  :: i, j
        real(dp) :: yj
        do j = 1, n
            yj = y(1 + (j-1)*incy)
            do i = 1, m
                a(i,j) = a(i,j) - x(i)*yj
            end do
        end do
    end subroutine

    ! do concurrent loops: asserts the iterations are independent so the compiler
    ! may vectorize without aliasing checks (the pivot column/row never overlap
    ! the trailing block). NOT a request for threading or offload.
    subroutine dger_dc(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda,*)
        integer :: i, j
        do concurrent (j = 1:n, i = 1:m)
            a(i,j) = a(i,j) - x(i)*y(1 + (j-1)*incy)
        end do
    end subroutine

    ! Column-wise: scale x by the pivot-row entry, subtract from each column.
    subroutine dger_col(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda,*)
        integer :: j
        do j = 1, n
            a(1:m,j) = a(1:m,j) - y(1 + (j-1)*incy)*x(1:m)
        end do
    end subroutine

    ! forall (obsolescent, kept for comparison).
    subroutine dger_forall(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda,*)
        integer :: i, j
        forall (j = 1:n, i = 1:m)
            a(i,j) = a(i,j) - x(i)*y(1 + (j-1)*incy)
        end forall
    end subroutine

    ! Reference BLAS DGER (alpha = -1). x is contiguous so incx = 1; the pivot
    ! row is passed in place with stride incy.
    subroutine dger_blas(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda,*)
        interface
            subroutine dger(m, n, alpha, x, incx, y, incy, a, lda)
                import :: dp
                integer,  intent(in)    :: m, n, incx, incy, lda
                real(dp), intent(in)    :: alpha, x(*), y(*)
                real(dp), intent(inout) :: a(lda,*)
            end subroutine
        end interface
        call dger(m, n, -1.0_dp, x, 1, y, incy, a, lda)
    end subroutine

    ! Architecture-opaque C dger_c kernel (AVX2/NEON/scalar, selected at compile
    ! time in dger.hpp). Subtract-only with the -1 scale baked in on the C side.
    subroutine dger_c(m, n, a, lda, x, y, incy)
        integer,  intent(in)    :: m, n, lda, incy
        real(dp), intent(in)    :: x(m), y(*)
        real(dp), intent(inout) :: a(lda,*)
        interface
            subroutine dger_c_ext(m, n, x, y, incy, a, lda) bind(c, name="dger_c")
                import :: c_int, c_double
                integer(c_int), value         :: m, n, incy, lda
                real(c_double), intent(in)    :: x(*), y(*)
                real(c_double), intent(inout) :: a(*)
            end subroutine
        end interface
        call dger_c_ext(m, n, x, y, incy, a, lda)
    end subroutine
