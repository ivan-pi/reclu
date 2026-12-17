! Unblocked (micro-panel) LU factorization with partial (row) pivoting and
! triangular solve entry points.
!
! Delegates via a single bind(c) call to the unified 4-column register-blocked
! C++ SIMD micro-panel kernel in src/kernels/panel_lu.cpp (and src/kernels/dgetrs.cpp),
! eliminating per-column cross-language call overhead without requiring LTO.
! Pure-Fortran equivalents live in module reclu_fortran (reclu_lu_f, reclu_lu_f4).
module reclu

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: iso_c_binding,   only: c_int, c_char
    use reclu_kernels_iface, only: c_reclu_lu, c_panel_lu_nocheck, c_reclu_dgetrs
    implicit none
    private

    public :: reclu_lu, reclu_lu_nocheck, reclu_lu_flops
    public :: reclu_solve

contains

    subroutine reclu_lu(m, n, A, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: A(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info

        call c_reclu_lu(int(m, c_int), int(n, c_int), A, int(lda, c_int), &
            ipiv, info)
    end subroutine reclu_lu

    subroutine reclu_lu_nocheck(m, n, A, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: A(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info

        call c_panel_lu_nocheck(int(m, c_int), int(n, c_int), A, &
            int(lda, c_int), ipiv, info)
    end subroutine reclu_lu_nocheck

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
            ! Empty string: pass an invalid char so c_reclu_dgetrs sets info = -1
            ! without taking an out-of-bounds trans(1:1) substring.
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
