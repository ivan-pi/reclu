! ReLAPACK-style recursive LU compatibility wrapper.
!
! Delegates to the unified C++ recursive engine (src/kernels/rlu.cpp) with the
! vendor-TRSM / vendor-DLASWP policy enabled (falling back to reclu_laswp when
! LAPACK is not linked), eliminating duplicated Toledo recursion code.
module reclu_relapack

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: iso_c_binding,   only: c_int
    use reclu_kernels_iface, only: c_reclu_rlu_dispatch
    implicit none
    private

    public :: reclu_relapack_dgetrf

    integer, parameter :: DEFAULT_CROSSOVER = 24

contains

    subroutine reclu_relapack_dgetrf(m, n, A, lda, ipiv, info, crossover)
        integer,  intent(in)           :: m, n, lda
        real(dp), intent(inout)        :: A(lda, *)
        integer,  intent(inout)        :: ipiv(*)
        integer,  intent(out)          :: info
        integer,  intent(in), optional :: crossover

        integer(c_int) :: co

        co = int(DEFAULT_CROSSOVER, c_int)
        if (present(crossover)) co = int(crossover, c_int)

        call c_reclu_rlu_dispatch(int(m, c_int), int(n, c_int), A, &
            int(lda, c_int), ipiv, info, co, co, 1_c_int, 1_c_int)
    end subroutine reclu_relapack_dgetrf

end module reclu_relapack
