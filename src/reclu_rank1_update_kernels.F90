module reclu_rank1_update_kernels
    !! Rank-1 trailing-update kernels for the unblocked LU panel, in the in-place
    !! BLAS-like form (m, n, a, lda, x, y, incy): each computes the subtract-only
    !! update a(1:m,1:n) -= x(1:m) * y(strided by incy)^T directly on the parent
    !! matrix (no array-section temporaries). The same kernels are selected into
    !! reclu_lu at compile time (RECLU_RANK1_UPDATE) and timed by bench_dger, so a
    !! candidate is benchmarked on exactly the form it runs in the factorization.
    !!
    !! Their shared semantics are pinned by test/test_rank1_update.F90.
    use iso_fortran_env, only: dp => real64
    implicit none
    private

    public :: rank1_update_kernel
    public :: dger_nested, dger_dc, dger_col, dger_forall
    public :: dger_blas, dger_c

    abstract interface
        ! Common shape of every kernel. Deliberately *not* pure: the BLAS and C
        ! adapters call external routines.
        subroutine rank1_update_kernel(m, n, a, lda, x, y, incy)
            import :: dp
            integer,  intent(in)    :: m, n, lda, incy
            real(dp), intent(in)    :: x(m), y(*)
            real(dp), intent(inout) :: a(lda,*)
        end subroutine
    end interface

    ! dger_c is the external C kernel (src/dger.cpp), declared here so it can be
    ! re-exported and passed as a rank1_update_kernel like the included kernels.
#include "dger_c_interface.inc"

contains

#include "rank1_update_kernels.inc"

end module reclu_rank1_update_kernels
