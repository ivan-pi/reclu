! Unblocked (micro-panel) LU factorization with partial (row) pivoting.
!
! By default (RECLU_PANEL_CPP=1, set by CMake RECLU_PANEL_BACKEND=cpp and
! fpm.toml), both reclu_lu and reclu_lu_nocheck delegate via a single bind(c)
! call to the unified 4-column register-blocked C++ SIMD micro-panel kernel in
! src/kernels/panel_lu.cpp -- eliminating per-column cross-language call
! overhead without requiring cross-language LTO.
!
! Configuring with -DRECLU_PANEL_BACKEND=fortran retains the pure-Fortran outer
! panel loop calling the compile-time-selected RECLU_RANK1_UPDATE kernel for
! compiler/kernel comparison studies.
#ifndef RECLU_RANK1_UPDATE
#define RECLU_RANK1_UPDATE dger_c
#endif
module reclu

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: iso_c_binding,   only: c_int, c_char
    use reclu_kernels_iface, only: c_reclu_lu, c_panel_lu_nocheck, c_dger, &
        c_reclu_dgetrs
#ifndef RECLU_PANEL_CPP
    use reclu_pivot_kernels, only: find_pivot_c
#endif
    implicit none
    private

    public :: reclu_lu, reclu_lu_cxx, reclu_lu_flops
    public :: reclu_lu_nocheck
    public :: reclu_solve

#ifdef RECLU_USE_ISPC
    interface
        subroutine dger_ispc(m, n, a, lda, x, y, incy)
            import :: dp
            integer,  intent(in)    :: m, n, lda, incy
            real(dp), intent(in)    :: x(m), y(*)
            real(dp), intent(inout) :: a(lda, *)
        end subroutine dger_ispc
    end interface
#endif

contains

    subroutine reclu_lu(m, n, A, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: A(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info

#ifdef RECLU_PANEL_CPP
        call c_reclu_lu(int(m, c_int), int(n, c_int), A, int(lda, c_int), &
            ipiv, info)
#else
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
#endif
    end subroutine reclu_lu

    subroutine reclu_lu_nocheck(m, n, A, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: A(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info

#ifdef RECLU_PANEL_CPP
        call c_panel_lu_nocheck(int(m, c_int), int(n, c_int), A, &
            int(lda, c_int), ipiv, info)
#else
        real(dp), parameter :: sfmin = tiny(1.0_dp)
        integer  :: minmn, k, kp, i
        real(dp) :: akk, akkinv, tmp

        info  = 0
        minmn = min(m, n)

        do k = 1, minmn
            kp = k - 1 + find_pivot_c(A(k:m, k), m - k + 1)
            ipiv(k) = kp
            akk = A(kp, k)

            if (akk /= 0.0_dp) then
                if (k /= kp) then
                    do i = 1, n
                        tmp = A(k, i)
                        A(k, i) = A(kp, i)
                        A(kp, i) = tmp
                    end do
                end if
                if (abs(akk) >= sfmin) then
                    akkinv = 1.0_dp / akk
                    do i = k + 1, m
                        A(i, k) = A(i, k) * akkinv
                    end do
                else
                    do i = k + 1, m
                        A(i, k) = A(i, k) / akk
                    end do
                end if
            else if (info == 0) then
                info = k
            end if

            if (k < minmn) then
                call RECLU_RANK1_UPDATE(m - k, n - k, &
                    A(k+1, k+1), lda, A(k+1, k), A(k, k+1), lda)
            end if
        end do
    contains
#include "rank1_update_kernels.inc"
#endif
    end subroutine reclu_lu_nocheck

    ! Direct wrapper around C ABI reclu_lu (kept for benchmark compatibility).
    subroutine reclu_lu_cxx(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call c_reclu_lu(int(m, c_int), int(n, c_int), a, int(lda, c_int), &
            ipiv, info)
    end subroutine reclu_lu_cxx

    ! Solve A*X = B (trans='N') or A^T*X = B (trans='T'/'C') using LU factors.
    subroutine reclu_solve(trans, n, nrhs, a, lda, ipiv, b, ldb, info)
        character(len=*), intent(in)    :: trans
        integer,          intent(in)    :: n, nrhs, lda, ldb
        real(dp),         intent(in)    :: a(lda, *)
        integer,          intent(in)    :: ipiv(*)
        real(dp),         intent(inout) :: b(ldb, *)
        integer,          intent(out)   :: info
        character(kind=c_char)          :: c_trans

        if (len(trans) >= 1) then
            c_trans = trans(1:1)
        else
            c_trans = ' '
        end if
        call c_reclu_dgetrs(c_trans, int(n, c_int), int(nrhs, c_int), &
            a, int(lda, c_int), ipiv, b, int(ldb, c_int), info)
    end subroutine reclu_solve

    pure function reclu_lu_flops(m, n) result(flops)
        integer, intent(in)           :: m
        integer, intent(in), optional :: n
        real(dp) :: flops
        integer  :: cols, minmn, k, rows_below, cols_right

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
