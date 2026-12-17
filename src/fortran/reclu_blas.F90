! Central home for reclu's BLAS interface surface and unit-lower triangular
! solve wrappers (ltri_solve -> C++ SIMD recursive solver, ltri_solve_c -> C++
! write-once register-blocked SIMD base kernel, plus reference Fortran variants
! ltri_solve_blk, ltri_solve_rank1, ltri_solve_dot for benchmarking).
#ifndef RECLU_LTRI_KERNEL
#define RECLU_LTRI_KERNEL ltri_solve_c
#endif
#ifndef RECLU_LTRI_BLK
#define RECLU_LTRI_BLK 16
#endif
module reclu_blas

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: iso_c_binding,   only: c_int
    use reclu_kernels_iface, only: c_ltri_base, c_ltri_solve
    implicit none
    private

    public :: dgemm, dtrsm, dger, idamax
    public :: ltri_solve, ltri_solve_c, ltri_solve_blk
    public :: ltri_solve_rank1, ltri_solve_dot
    public :: ltri_solve_proc

    abstract interface
        subroutine ltri_solve_proc(t, r, A, lda, B, ldb)
            import :: dp
            integer,  intent(in)    :: t, r, lda, ldb
            real(dp), intent(in)    :: A(lda, *)
            real(dp), intent(inout) :: B(ldb, *)
        end subroutine ltri_solve_proc
    end interface

    integer, parameter :: LTRI_SOLVE_BSIZE = RECLU_LTRI_BLK

    interface
        subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, &
                beta, c, ldc)
            import :: dp
            character, intent(in)    :: transa, transb
            integer,   intent(in)    :: m, n, k, lda, ldb, ldc
            real(dp),  intent(in)    :: alpha, beta
            real(dp),  intent(in)    :: a(lda, *), b(ldb, *)
            real(dp),  intent(inout) :: c(ldc, *)
        end subroutine dgemm

        subroutine dtrsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
            import :: dp
            character, intent(in)    :: side, uplo, transa, diag
            integer,   intent(in)    :: m, n, lda, ldb
            real(dp),  intent(in)    :: alpha
            real(dp),  intent(in)    :: a(lda, *)
            real(dp),  intent(inout) :: b(ldb, *)
        end subroutine dtrsm

        subroutine dger(m, n, alpha, x, incx, y, incy, a, lda)
            import :: dp
            integer,  intent(in)    :: m, n, incx, incy, lda
            real(dp), intent(in)    :: alpha, x(*), y(*)
            real(dp), intent(inout) :: a(lda, *)
        end subroutine dger

        integer function idamax(n, dx, incx)
            import :: dp
            integer,  intent(in) :: n, incx
            real(dp), intent(in) :: dx(*)
        end function idamax
    end interface

contains

    ! Production recursive unit-lower triangular solve (C++ SIMD base + DGEMM).
    subroutine ltri_solve(t, r, A, lda, B, ldb)
        integer,  intent(in)    :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda, *)
        real(dp), intent(inout) :: B(ldb, *)
        call c_ltri_solve(int(t, c_int), int(r, c_int), A, int(lda, c_int), &
            B, int(ldb, c_int))
    end subroutine ltri_solve

    ! Direct write-once register-blocked SIMD unit-lower solve (no DGEMM).
    subroutine ltri_solve_c(t, r, A, lda, B, ldb)
        integer,  intent(in)    :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda, *)
        real(dp), intent(inout) :: B(ldb, *)
        call c_ltri_base(int(t, c_int), int(r, c_int), A, int(lda, c_int), &
            B, int(ldb, c_int))
    end subroutine ltri_solve_c

    ! Iterative left-looking blocked solve (libflame FLA_Trsm_lln_blk_var1).
    subroutine ltri_solve_blk(t, r, A, lda, B, ldb)
        integer,  intent(in)    :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda, *)
        real(dp), intent(inout) :: B(ldb, *)
        integer :: i, bs

        if (t <= 0 .or. r <= 0) return

        do i = 1, t, LTRI_SOLVE_BSIZE
            bs = min(LTRI_SOLVE_BSIZE, t - i + 1)
            if (i > 1) call dgemm('N', 'N', bs, r, i - 1, -1.0_dp, &
                A(i, 1), lda, B, ldb, 1.0_dp, B(i, 1), ldb)
            call RECLU_LTRI_KERNEL(bs, r, A(i, i), lda, B(i, 1), ldb)
        end do
    end subroutine ltri_solve_blk

    ! Level-2 reference kernel: right-looking rank-1 elimination.
    subroutine ltri_solve_rank1(t, r, A, lda, B, ldb)
        integer,  intent(in)    :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda, *)
        real(dp), intent(inout) :: B(ldb, *)
        integer :: i, j, k

        do j = 1, r
            do k = 1, t - 1
                do i = k + 1, t
                    B(i, j) = B(i, j) - A(i, k) * B(k, j)
                end do
            end do
        end do
    end subroutine ltri_solve_rank1

    ! Level-2 reference kernel: left-looking dot-product form.
    subroutine ltri_solve_dot(t, r, A, lda, B, ldb)
        integer,  intent(in)    :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda, *)
        real(dp), intent(inout) :: B(ldb, *)
        integer  :: i, j, k
        real(dp) :: s

        do j = 1, r
            do i = 2, t
                s = B(i, j)
                do k = 1, i - 1
                    s = s - A(i, k) * B(k, j)
                end do
                B(i, j) = s
            end do
        end do
    end subroutine ltri_solve_dot

end module reclu_blas
