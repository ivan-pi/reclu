! Central home for reclu's BLAS surface.
!
! Every external BLAS routine the library calls is declared here, once, with
! an explicit interface (dgemm, dtrsm, idamax), so the callers -- the
! recursive LU drivers, the pivot kernels -- share a single set of
! declarations instead of each carrying its own interface block.
!
! The module also hosts reclu's own replacements for BLAS routines whose
! vendor implementations fall short at the sizes the recursion produces.
! Currently that is ltri_solve, the specialized unit-lower triangular solve
! standing in for the one DTRSM case the LU drivers issue. Keeping the
! replacements next to the interfaces they shadow makes the substitution
! explicit: a caller picks `dtrsm` or `ltri_solve` from the same shelf.
module reclu_blas

    use, intrinsic :: iso_fortran_env, only: dp => real64
    implicit none
    private

    ! External BLAS routines (explicit interfaces below).
    public :: dgemm, dtrsm, idamax
    ! reclu's specialized unit-lower triangular solve (replaces the DTRSM
    ! 'L','L','N','U', alpha = 1 case; see the header comment on the routine).
    public :: ltri_solve

    ! Triangle order at or below which ltri_solve's direct kernel runs. 16
    ! matches the recursion's own splits (nsplit rounds to multiples of 8, so
    ! the drivers request orders 16, 32, 64, ... plus at most one ragged
    ! tail); it is also small enough that the triangle (1 KiB) stays
    ! L1-resident across the column-block sweeps of the kernel.
    integer, parameter :: LTRI_SOLVE_NB = 16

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

    ! Specialized triangular solve for the recursive LU drivers: the one DTRSM
    ! case they ever issue -- side 'L', uplo 'L', trans 'N', diag 'U',
    ! alpha = 1 -- computed in place, B := L^{-1} * B, with the
    ! unit-lower-triangular L stored in the strictly lower part of A (the
    ! diagonal and upper part are not read).
    !
    ! Motivation: vendor DTRSM is the weakest routine the recursion leans on.
    ! On an Nvidia Grace with sequential ArmPL the measured square DTRSM runs
    ! at 6.6-14 GFLOP/s for orders 16-50 while DGEMM does 20-30 GFLOP/s at the
    ! same sizes -- and the recursion calls DTRSM almost exclusively on such
    ! small triangles (orders 16, 32, 64, ...). So ltri_solve never hands a
    ! small triangle to the BLAS: triangles of order <= LTRI_SOLVE_NB are
    ! solved with the direct kernel below, and larger ones are split so that
    ! all remaining work becomes one DGEMM per level (B2 := B2 - L21 * X1),
    ! which the BLAS runs at matrix-multiply speed. This mirrors
    ! TriangularSolve.jl (the solve behind RecursiveFactorization.jl) and
    ! ReLAPACK's recursive xTRSM.
    !
    ! No argument checking is done (the callers validate once at their entry
    ! points), there is no alpha, and no division either: the unit diagonal
    ! makes the solve a pure sequence of rank-1 eliminations.
    !
    ! Solves L * X = B in place: B(1:t, 1:r) is overwritten with X, where L is
    ! the t-by-t unit lower triangle stored strictly below the diagonal of A.
    ! Equivalent to DTRSM('L','L','N','U', t, r, 1.0, A, lda, B, ldb).
    recursive subroutine ltri_solve(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer :: t1, t2

        if (t <= 0 .or. r <= 0) return

        if (t <= LTRI_SOLVE_NB) then
            call ltri_solve_kernel(t, r, A, lda, B, ldb)
            return
        end if

        ! Split L = [ L11  0  ; L21 L22 ] with t1 rounded to a multiple of 8
        ! (the same rounding as the LU drivers' nsplit, so their power-of-two
        ! triangle orders split into aligned halves all the way down):
        !   X1 = L11 \ B1, then B2 := B2 - L21*X1, then X2 = L22 \ B2.
        t1 = tsplit(t)
        t2 = t - t1

        call ltri_solve(t1, r, A, lda, B, ldb)
        call dgemm('N', 'N', t2, r, t1, -1.0_dp, &
            A(t1+1, 1), lda, B, ldb, 1.0_dp, B(t1+1, 1), ldb)
        call ltri_solve(t2, r, A(t1+1, t1+1), lda, B(t1+1, 1), ldb)
    end subroutine ltri_solve

    ! Split point for the recursion: round t down to a multiple of 8, same
    ! formula as reclu_recursive's nsplit. Only reached for t > LTRI_SOLVE_NB.
    pure function tsplit(t) result(t1)
        integer, intent(in) :: t
        integer :: t1
        integer, parameter :: k = 16
        integer, parameter :: k2 = k / 2
        if (t >= k) then
            t1 = ((t + k2) / k) * k2
        else
            t1 = t / 2
        end if
    end function tsplit

    ! Direct forward substitution for a triangle of order t <= LTRI_SOLVE_NB.
    !
    ! Right-looking form over JB-wide blocks of right-hand-side columns: for
    ! each pivot row k the block rows below are updated with a rank-1
    ! elimination, B(k+1:t, j:j+JB-1) -= A(k+1:t, k) * B(k, j:j+JB-1). The
    ! inner loop runs down a contiguous column (unit stride in both A and B)
    ! so it vectorizes, and the JB pivot-row values are scalars the compiler
    ! keeps in registers, giving JB independent FMA chains per vector of rows
    ! and amortizing each A(i,k) load over JB columns. JB is a tuning knob;
    ! this kernel is also the slot where a NEON micro-kernel (a la dger_c)
    ! goes if the compiler's code proves not good enough.
    subroutine ltri_solve_kernel(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer, parameter :: JB = 4
        integer :: i, j, k, jend
        real(dp) :: b0, b1, b2, b3

        jend = r - mod(r, JB)
        do j = 1, jend, JB
            do k = 1, t - 1
                b0 = B(k, j)
                b1 = B(k, j+1)
                b2 = B(k, j+2)
                b3 = B(k, j+3)
                do i = k + 1, t
                    B(i, j)   = B(i, j)   - A(i, k) * b0
                    B(i, j+1) = B(i, j+1) - A(i, k) * b1
                    B(i, j+2) = B(i, j+2) - A(i, k) * b2
                    B(i, j+3) = B(i, j+3) - A(i, k) * b3
                end do
            end do
        end do

        do j = jend + 1, r
            do k = 1, t - 1
                b0 = B(k, j)
                do i = k + 1, t
                    B(i, j) = B(i, j) - A(i, k) * b0
                end do
            end do
        end do
    end subroutine ltri_solve_kernel

end module reclu_blas
