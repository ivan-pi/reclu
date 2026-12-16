! Recursively blocked LU factorization with partial (row) pivoting.
!
! Thin top-level Fortran interface to the unified C++ recursive LU engine in
! src/kernels/rlu.cpp (which calls the register-blocked SIMD panel kernel,
! write-once SIMD ltri_solve, cache-blocked laswp, and BLAS DGEMM via
! reclu_blas_bridge). Preserves the exact DGETRF calling convention and
! optional tuning knobs (`blocksize`, `threshold`).
module reclu_recursive

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: iso_c_binding,   only: c_int
    use reclu_kernels_iface, only: c_reclu_rlu, c_reclu_rlu_dispatch, c_laswp
    implicit none
    private

    public :: reclu_rlu
    public :: apply_perm

    integer, parameter :: DEFAULT_BLOCKSIZE = 24
    integer, parameter :: DEFAULT_THRESHOLD = 72

contains

    subroutine reclu_rlu(m, n, A, lda, ipiv, info, blocksize, threshold)
        integer,  intent(in)           :: m, n, lda
        real(dp), intent(inout)        :: A(lda, *)
        integer,  intent(inout)        :: ipiv(*)
        integer,  intent(out)          :: info
        integer,  intent(in), optional :: blocksize, threshold

        integer(c_int) :: bs, thr

        if (.not. present(blocksize) .and. .not. present(threshold)) then
            call c_reclu_rlu(int(m, c_int), int(n, c_int), A, int(lda, c_int), &
                ipiv, info)
            return
        end if

        bs  = int(DEFAULT_BLOCKSIZE, c_int)
        thr = int(DEFAULT_THRESHOLD, c_int)
        if (present(blocksize)) bs  = int(blocksize, c_int)
        if (present(threshold)) thr = int(threshold, c_int)

        call c_reclu_rlu_dispatch(int(m, c_int), int(n, c_int), A, &
            int(lda, c_int), ipiv, info, bs, thr, 0_c_int, 0_c_int)
    end subroutine reclu_rlu

    ! Cache-blocked (32-col) row interchange matching DLASWP semantics.
    subroutine apply_perm(np, P, A, lda, ncol)
        integer,  intent(in)    :: np, lda, ncol
        integer,  intent(in)    :: P(*)
        real(dp), intent(inout) :: A(lda, *)
        call c_laswp(int(np, c_int), P, A, int(lda, c_int), int(ncol, c_int))
    end subroutine apply_perm

end module reclu_recursive
