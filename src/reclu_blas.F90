! Central home for reclu's BLAS surface: explicit interfaces for the external
! BLAS routines the library calls (dgemm, dtrsm, idamax), so callers share one
! set of declarations. It also hosts ltri_solve, reclu's own unit-lower
! triangular solve standing in for the DTRSM('L','L','N','U', alpha=1) case the
! LU drivers issue -- a caller picks `dtrsm` or `ltri_solve` from the same shelf.
!
! (The LAPACK auxiliary DLASWP, used only by the vendor-reliant reclu_relapack
! driver, stays in that module so reclu_blas carries no LAPACK dependency.)
!
! ltri_solve, its blocked sibling ltri_solve_blk, and the two level-2 reference
! kernels are documented in docs/ltri_solve.md (variant taxonomy + tiling
! strategies). Compile-time knobs:
!   RECLU_LTRI_KERNEL  level-2 kernel: ltri_solve_rank1 (default) | ltri_solve_dot
!   RECLU_LTRI_XOVER   order at/above which ltri_solve delegates to vendor DTRSM
!                      (0 disables; the comparison folds away at compile time)
!   RECLU_LTRI_BLK     block-row width for ltri_solve_blk
#ifndef RECLU_LTRI_KERNEL
#define RECLU_LTRI_KERNEL ltri_solve_rank1
#endif
#ifndef RECLU_LTRI_XOVER
#define RECLU_LTRI_XOVER 0
#endif
#ifndef RECLU_LTRI_BLK
#define RECLU_LTRI_BLK 16
#endif
module reclu_blas

    use, intrinsic :: iso_fortran_env, only: dp => real64
    implicit none
    private

    public :: dgemm, dtrsm, idamax
    ! ltri_solve and its variants; the shared interface lets benchmarks/tests
    ! take any of them as a procedure argument.
    public :: ltri_solve, ltri_solve_blk
    public :: ltri_solve_rank1, ltri_solve_dot
    public :: ltri_solve_proc

    abstract interface
        ! Solve L * X = B in place, L the t-by-t unit lower triangle in the
        ! strictly lower part of A (diagonal and upper part not read).
        subroutine ltri_solve_proc(t, r, A, lda, B, ldb)
            import :: dp
            integer, intent(in) :: t, r, lda, ldb
            real(dp), intent(in)    :: A(lda,*)
            real(dp), intent(inout) :: B(ldb,*)
        end subroutine ltri_solve_proc
    end interface

    ! Triangle order at/below which ltri_solve calls the level-2 kernel, at/above
    ! which it delegates to vendor DTRSM (0 = never), and the ltri_solve_blk
    ! block width. LTRI_SOLVE_BSIZE is spelled differently from the ltri_solve_blk
    ! procedure to avoid a name clash (Fortran is case-insensitive).
    integer, parameter :: LTRI_SOLVE_NB    = 16
    integer, parameter :: LTRI_SOLVE_XOVER = RECLU_LTRI_XOVER
    integer, parameter :: LTRI_SOLVE_BSIZE = RECLU_LTRI_BLK

    interface
        ! General matrix-matrix product: C := alpha*op(A)*op(B) + beta*C.
        subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, &
                beta, c, ldc)
            import :: dp
            character, intent(in)    :: transa, transb
            integer,   intent(in)    :: m, n, k, lda, ldb, ldc
            real(dp),  intent(in)    :: alpha, beta
            real(dp),  intent(in)    :: a(lda, *), b(ldb, *)
            real(dp),  intent(inout) :: c(ldc, *)
        end subroutine dgemm

        ! Triangular solve with multiple RHS: B := alpha * op(A)^{-1} * B.
        subroutine dtrsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
            import :: dp
            character, intent(in)    :: side, uplo, transa, diag
            integer,   intent(in)    :: m, n, lda, ldb
            real(dp),  intent(in)    :: alpha
            real(dp),  intent(in)    :: a(lda, *)
            real(dp),  intent(inout) :: b(ldb, *)
        end subroutine dtrsm

        ! Index of the entry of largest magnitude in dx(1:n) (1-based).
        integer function idamax(n, dx, incx)
            import :: dp
            integer,  intent(in) :: n, incx
            real(dp), intent(in) :: dx(*)
        end function idamax
    end interface

contains

    ! Recursive unit-lower triangular solve, B := L^{-1} B in place (the
    ! DTRSM('L','L','N','U', alpha=1) case). No argument checks and no division
    ! (unit diagonal); the callers validate once at their entry points.
    !
    ! Small triangles go to a level-2 kernel; larger ones split so the bulk
    ! becomes one DGEMM per level (B2 := B2 - L21*X1). Above LTRI_SOLVE_XOVER the
    ! whole triangle is handed to vendor DTRSM (checked before the split, so the
    ! vendor gets the largest block). See docs/ltri_solve.md.
    recursive subroutine ltri_solve(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer :: t1, t2

        if (t <= 0 .or. r <= 0) return

        if (t <= LTRI_SOLVE_NB) then
            call RECLU_LTRI_KERNEL(t, r, A, lda, B, ldb)
            return
        end if

        if (LTRI_SOLVE_XOVER > 0 .and. t >= LTRI_SOLVE_XOVER) then
            call dtrsm('L', 'L', 'N', 'U', t, r, 1.0_dp, A, lda, B, ldb)
            return
        end if

        ! L = [ L11 0; L21 L22 ]: X1 = L11\B1, B2 -= L21*X1, X2 = L22\B2.
        t1 = tsplit(t)
        t2 = t - t1
        call ltri_solve(t1, r, A, lda, B, ldb)
        call dgemm('N', 'N', t2, r, t1, -1.0_dp, &
            A(t1+1, 1), lda, B, ldb, 1.0_dp, B(t1+1, 1), ldb)
        call ltri_solve(t2, r, A(t1+1, t1+1), lda, B(t1+1, 1), ldb)
    end subroutine ltri_solve

    ! Iterative blocked solve, libflame's left-looking FLA_Trsm_lln_blk_var1
    ! (see docs/ltri_solve.md). Sweep LTRI_SOLVE_BSIZE-wide block rows top to
    ! bottom: each block is B1 -= L10*X0 (one DGEMM against the already-solved
    ! rows) then tril(L11)\B1 (one level-2 solve on the bs-by-bs diagonal).
    subroutine ltri_solve_blk(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer :: i, bs

        if (t <= 0 .or. r <= 0) return

        do i = 1, t, LTRI_SOLVE_BSIZE
            bs = min(LTRI_SOLVE_BSIZE, t - i + 1)
            if (i > 1) call dgemm('N', 'N', bs, r, i - 1, -1.0_dp, &
                A(i, 1), lda, B, ldb, 1.0_dp, B(i, 1), ldb)
            call RECLU_LTRI_KERNEL(bs, r, A(i, i), lda, B(i, 1), ldb)
        end do
    end subroutine ltri_solve_blk

    ! Column split: round t down to a multiple of 8, matching reclu_recursive's
    ! nsplit. Only reached for t > LTRI_SOLVE_NB.
    pure function tsplit(t) result(t1)
        integer, intent(in) :: t
        integer :: t1
        integer, parameter :: k = 16, k2 = k / 2
        if (t >= k) then
            t1 = ((t + k2) / k) * k2
        else
            t1 = t / 2
        end if
    end function tsplit

    ! Level-2 reference kernel: right-looking (eager rank-1 / GER, libflame
    ! unb_var2). For each pivot k, eliminate it from the rows below. The inner
    ! i-loop is contiguous, so the compiler vectorizes it. See docs/ltri_solve.md
    ! for the register-tiling plan a hand-vectorized version would follow.
    subroutine ltri_solve_rank1(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer :: i, j, k

        do j = 1, r
            do k = 1, t - 1
                do i = k + 1, t
                    B(i, j) = B(i, j) - A(i, k) * B(k, j)
                end do
            end do
        end do
    end subroutine ltri_solve_rank1

    ! Level-2 reference kernel: left-looking (lazy dot-product / GEMV, libflame
    ! unb_var1). Each solved row is B(i,:) minus the dot of L's row with the
    ! already-solved rows above -- written once. See docs/ltri_solve.md.
    subroutine ltri_solve_dot(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer :: i, j, k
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
