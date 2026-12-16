! Standard ISO_C_BINDING interfaces to the unified C++ SIMD compute engine
! (src/kernels/). Eliminates hardcoded trailing-underscore ABI assumptions.
module reclu_kernels_iface
    use, intrinsic :: iso_c_binding, only: c_int, c_double, c_char
    implicit none
    private

    public :: c_find_pivot
    public :: c_dger, c_dger4
    public :: c_ltri_base, c_ltri_solve
    public :: c_laswp
    public :: c_panel_lu_nocheck, c_reclu_lu
    public :: c_reclu_rlu, c_reclu_rlu_dispatch
    public :: c_reclu_dgetrs

    interface
        function c_find_pivot(a, n) bind(c, name="find_pivot_c")
            import :: c_int, c_double
            integer(c_int)             :: c_find_pivot
            real(c_double), intent(in) :: a(*)
            integer(c_int), value      :: n
        end function c_find_pivot

        subroutine c_dger(m, n, x, y, incy, a, lda) bind(c, name="dger_c")
            import :: c_int, c_double
            integer(c_int), value         :: m, n, incy, lda
            real(c_double), intent(in)    :: x(*), y(*)
            real(c_double), intent(inout) :: a(*)
        end subroutine c_dger

        subroutine c_dger4(m, n, l, ldl, u, ldu, a, lda) bind(c, name="dger4_c")
            import :: c_int, c_double
            integer(c_int), value         :: m, n, ldl, ldu, lda
            real(c_double), intent(in)    :: l(*), u(*)
            real(c_double), intent(inout) :: a(*)
        end subroutine c_dger4

        subroutine c_ltri_base(t, r, a, lda, b, ldb) bind(c, name="reclu_ltri_base_c")
            import :: c_int, c_double
            integer(c_int), value         :: t, r, lda, ldb
            real(c_double), intent(in)    :: a(*)
            real(c_double), intent(inout) :: b(*)
        end subroutine c_ltri_base

        subroutine c_ltri_solve(t, r, a, lda, b, ldb) bind(c, name="reclu_ltri_solve")
            import :: c_int, c_double
            integer(c_int), value         :: t, r, lda, ldb
            real(c_double), intent(in)    :: a(*)
            real(c_double), intent(inout) :: b(*)
        end subroutine c_ltri_solve

        subroutine c_laswp(np, ipiv, a, lda, ncol) bind(c, name="reclu_laswp")
            import :: c_int, c_double
            integer(c_int), value         :: np, lda, ncol
            integer(c_int), intent(in)    :: ipiv(*)
            real(c_double), intent(inout) :: a(*)
        end subroutine c_laswp

        subroutine c_panel_lu_nocheck(m, n, a, lda, ipiv, info) &
                bind(c, name="reclu_panel_lu_nocheck")
            import :: c_int, c_double
            integer(c_int), value         :: m, n, lda
            real(c_double), intent(inout) :: a(*)
            integer(c_int), intent(inout) :: ipiv(*)
            integer(c_int), intent(out)   :: info
        end subroutine c_panel_lu_nocheck

        subroutine c_reclu_lu(m, n, a, lda, ipiv, info) bind(c, name="reclu_lu")
            import :: c_int, c_double
            integer(c_int), value         :: m, n, lda
            real(c_double), intent(inout) :: a(*)
            integer(c_int), intent(inout) :: ipiv(*)
            integer(c_int), intent(out)   :: info
        end subroutine c_reclu_lu

        subroutine c_reclu_rlu(m, n, a, lda, ipiv, info) bind(c, name="reclu_rlu")
            import :: c_int, c_double
            integer(c_int), value         :: m, n, lda
            real(c_double), intent(inout) :: a(*)
            integer(c_int), intent(inout) :: ipiv(*)
            integer(c_int), intent(out)   :: info
        end subroutine c_reclu_rlu

        subroutine c_reclu_rlu_dispatch(m, n, a, lda, ipiv, info, &
                blocksize, threshold, use_vendor_trsm, use_vendor_laswp) &
                bind(c, name="reclu_rlu_dispatch")
            import :: c_int, c_double
            integer(c_int), value         :: m, n, lda
            real(c_double), intent(inout) :: a(*)
            integer(c_int), intent(inout) :: ipiv(*)
            integer(c_int), intent(out)   :: info
            integer(c_int), value         :: blocksize, threshold
            integer(c_int), value         :: use_vendor_trsm, use_vendor_laswp
        end subroutine c_reclu_rlu_dispatch

        subroutine c_reclu_dgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb, info) &
                bind(c, name="reclu_dgetrs")
            import :: c_int, c_double, c_char
            character(kind=c_char), value :: trans
            integer(c_int), value         :: n, nrhs, lda, ldb
            real(c_double), intent(in)    :: a(*)
            integer(c_int), intent(in)    :: ipiv(*)
            real(c_double), intent(inout) :: b(*)
            integer(c_int), intent(out)   :: info
        end subroutine c_reclu_dgetrs
    end interface

end module reclu_kernels_iface
