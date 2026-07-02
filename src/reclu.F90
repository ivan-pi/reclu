! Unblocked LU factorization with partial (row) pivoting.
!
! This is the Fortran counterpart of the C++ reclu_lu routine in
! src/generic_lu.cpp: it computes  A = P * L * U  in place, mirroring the
! LAPACK DGETF2 / DGETRF reference algorithm. With floating-point contraction
! enabled (e.g. fused multiply-add, the default on many targets) the trailing
! update rounds differently from the non-FMA reference, so results can differ
! by a rounding unit and exact-zero singularity detection is not guaranteed
! for near-singular inputs. Outputs follow Fortran (1-based) indexing.
! The rank-1 trailing-update kernel is selected at compile time via the
! RECLU_RANK1_UPDATE macro (a procedure name from src/rank1_update_kernels.inc,
! which is textually included into reclu_lu below so the chosen kernel is
! inlined rather than called across a module boundary). The default, dger_c,
! matches the historical RECLU_USE_DGER_C=ON behaviour. Other choices:
! dger_blas (reference BLAS DGER), dger_nested, dger_dc, dger_col, dger_forall,
! and -- only when the library is built with RECLU_USE_ISPC -- dger_ispc, the
! experimental external ISPC kernel.
#ifndef RECLU_RANK1_UPDATE
#define RECLU_RANK1_UPDATE dger_c
#endif
module reclu

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: iso_c_binding,   only: c_int, c_double
    use reclu_pivot_kernels, only: find_pivot_chunk16
    implicit none
    private

    public :: reclu_lu, reclu_lu_cxx, reclu_lu_flops
    ! Unchecked unblocked kernel. Exposed only so the recursive drivers can call
    ! the hot base-case path without repeating the argument checks; not part of
    ! the supported public API (see PLANS.md).
    public :: reclu_lu_nocheck

    ! Explicit interface for the external C rank-1 update kernel dger_c, the
    ! default RECLU_RANK1_UPDATE (called below in update_trailing). The other
    ! kernels are contained procedures from rank1_update_kernels.inc; dger_c is
    ! external (src/dger.cpp), so it needs this interface in scope instead.
#include "dger_c_interface.inc"

#ifdef RECLU_USE_ISPC
    ! Explicit interface for the experimental external ISPC rank-1 update kernel
    ! (experiments/ispc/update_ispc.ispc, symbol dger_ispc). Same shape as
    ! dger_c; only in scope when the library is built with RECLU_USE_ISPC, so it
    ! can be selected as RECLU_RANK1_UPDATE=dger_ispc for the unblocked reclu_lu.
    interface
        subroutine dger_ispc(m, n, a, lda, x, y, incy)
            import :: dp
            integer,  intent(in)    :: m, n, lda, incy
            real(dp), intent(in)    :: x(m), y(*)
            real(dp), intent(inout) :: a(lda,*)
        end subroutine
    end interface
#endif

contains

    subroutine reclu_lu(m, n, A, lda, ipiv, info)
        integer, intent(in) :: m, n, lda
        real(dp), intent(inout) :: A(lda,*)
        integer, intent(inout) :: ipiv(*)
        integer, intent(out)   :: info

        info = 0
        if (m < 0) then
            info = -1
        else if (n < 0) then
            info = -2
        else if (lda < max(1, m)) then
            info = -4
        end if
        if (info /= 0) return

        call reclu_lu_nocheck(m, n, A, lda, ipiv, info)
    end subroutine reclu_lu

    ! Unchecked unblocked LU kernel: the actual factorization loop, with no
    ! argument validation. Callers must guarantee m >= 0, n >= 0 and
    ! lda >= max(1,m); the recursive drivers do this once at their entry points
    ! and then call here on every base case, so the panel path stays free of
    ! redundant checks.
    subroutine reclu_lu_nocheck(m, n, A, lda, ipiv, info)
        integer, intent(in) :: m, n, lda
        real(dp), intent(inout) :: A(lda,n)
        integer, intent(inout) :: ipiv(*)
        integer, intent(out)   :: info

        integer :: minmn, k, kp
        real(dp) :: akkinv

        info   = 0
        minmn  = min(m,n)

        outer: do k = 1, minmn

            kp = find_pivot_row(m, n, A, lda, k)
            ipiv(k) = kp

            if (A(kp,k) /= 0.0_dp) then
                if (k /= kp) then
                    ! interchange
                    call swap_rows(n, A, lda, k, kp)
                end if
                akkinv = 1.0_dp/A(k,k)
                call scale_column(m, n, A, lda, akkinv, k)
            else
                info = k
            end if

            if (k == minmn) exit outer

            call update_trailing(m, n, A, lda, k)

        end do outer

    contains

        subroutine swap_rows(n, A, lda, k, kp)
            integer, intent(in) :: n, lda, k, kp
            real(dp), intent(inout) :: A(lda,n)
            integer :: i
            real(dp) :: tmp
            do i = 1, n
                tmp = A(k,i)
                A(k,i) = A(kp,i)
                A(kp,i) = tmp
            end do
        end subroutine

        pure function find_pivot_row(m, n, A, lda, k) result(kp)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(in) :: A(lda,n)
            integer :: kp
            ! Reference: kp = k - 1 + maxloc(abs(A(k:m, k)), dim=1)
            kp = k - 1 + find_pivot_chunk16(A(k:m, k), m - k + 1)
        end function

        subroutine scale_column(m, n, A, lda, alpha, k)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(inout) :: A(lda,n)
            real(dp), value :: alpha
            integer :: i
            do i = k+1, m
                A(i,k) = A(i,k)*alpha
            end do
        end subroutine

        subroutine update_trailing(m, n, A, lda, k)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(inout) :: A(lda,n)
            ! Trailing update A(k+1:m,k+1:n) -= A(k+1:m,k) * A(k,k+1:n) via the
            ! compile-time-selected kernel (RECLU_RANK1_UPDATE; default dger_c).
            ! The pivot column A(k+1,k) is contiguous (incx = 1); the pivot row
            ! A(k,k+1) has stride lda, passed as incy so the kernel reads it in
            ! place. Passing the element addresses with lda keeps the trailing
            ! block in place too, so no array-section temporaries are created for
            ! any operand.
            call RECLU_RANK1_UPDATE(m - k, n - k, &
                A(k+1,k+1), lda, A(k+1,k), A(k,k+1), lda)
        end subroutine

        ! Rank-1 update kernel menu (dger_nested, dger_dc, dger_col, dger_forall,
        ! dger_blas, dger_c; plus the external dger_ispc under RECLU_USE_ISPC,
        ! whose interface is declared at module scope above);
        ! RECLU_RANK1_UPDATE picks which one update_trailing calls. Included here,
        ! rather than used from reclu_rank1_update_kernels, so the selected kernel
        ! inlines into reclu_lu without cross-module LTO.
#include "rank1_update_kernels.inc"

    end subroutine reclu_lu_nocheck

    ! Wrapper around the C++ reclu_lu (C ABI) matching the same interface.
    subroutine reclu_lu_cxx(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info

        interface
            subroutine reclu_lu_impl(m, n, a, lda, ipiv, info) &
                    bind(c, name='reclu_lu')
                import :: c_int, c_double
                integer(c_int), value         :: m, n, lda
                real(c_double), intent(inout) :: a(*)
                integer(c_int), intent(inout) :: ipiv(*)
                integer(c_int), intent(out)   :: info
            end subroutine
        end interface

        call reclu_lu_impl(m, n, a, lda, ipiv, info)
    end subroutine

    ! Estimated flop count for the unblocked LU factorisation implemented here.
    !
    ! The model matches the code above: one reciprocal per panel step, one
    ! multiply for each entry in the scaled column below the pivot, and one
    ! multiply plus one subtraction for each trailing-matrix update entry.
    pure function reclu_lu_flops(m, n) result(flops)
        integer, intent(in) :: m
        integer, intent(in), optional :: n
        real(dp) :: flops
        integer :: cols, minmn, k
        integer :: rows_below, cols_right

        cols = m
        if (present(n)) cols = n

        if (m <= 0 .or. cols <= 0) then
            flops = 0.0_dp
            return
        end if

        minmn = min(m, cols)
        flops = 0.0_dp

        do k = 1, minmn
            rows_below = max(m - k, 0)
            cols_right = max(cols - k, 0)
            flops = flops + 1.0_dp &
                + real(rows_below, dp) &
                + 2.0_dp * real(rows_below, dp) * real(cols_right, dp)
        end do
    end function reclu_lu_flops

end module reclu
