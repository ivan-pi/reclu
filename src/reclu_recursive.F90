! Recursively blocked LU factorization with partial (row) pivoting.
!
! This is the Fortran port of the algorithm used by Julia's
! RecursiveFactorization.jl, built on top of the unblocked panel kernel
! `reclu_lu` (src/reclu.F90). It computes  A = P * L * U  in place and
! produces LAPACK-compatible pivots, so the result can be fed straight to
! LAPACK's DGETRS.
!
! The matrix is split by columns into [AL AR]; the left panel AL is factored
! recursively, the pivots are applied to AR, the upper block U12 is obtained
! with a unit-lower triangular solve, the Schur complement of the trailing block
! is formed with a matrix multiply (DGEMM), and the trailing block A22 is then
! factored recursively. Once a block is narrower than `blocksize`, the
! unblocked `reclu_lu` kernel takes over. The DGEMM and triangular-solve stages
! are where the arithmetic intensity — and the performance — of the blocked
! scheme comes from.
!
! Only double precision and the single-threaded path are implemented; threading
! (e.g. OpenMP tasks over the recursion) is left for a follow-up.
module reclu_recursive

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu, only: reclu_lu_nocheck
    implicit none
    private

    public :: reclu_rlu
    ! The DLASWP-style batched row interchange. Public so reclu_relapack can
    ! reuse it and so it can be unit tested directly.
    public :: apply_perm
    ! In-repo triangular solve for the exact LU-driver case (left, lower, no-transpose,
    ! unit diagonal), plus DGEMM for the Schur-complement update.
    public :: ltri_solve, dtrsm, dgemm

    ! Defaults mirroring RecursiveFactorization.jl. `blocksize` is the column
    ! width below which the unblocked kernel is used; `threshold` is the problem
    ! size below which the whole recursion is skipped in favour of the unblocked
    ! kernel. The factorization is not sensitive to these values, only its speed.
    integer, parameter :: DEFAULT_BLOCKSIZE = 16
    integer, parameter :: DEFAULT_THRESHOLD = 48

    ! Explicit interfaces for the external BLAS level-3 routines called below.
    interface
        ! Triangular solve with multiple RHS: B := alpha * op(A)^{-1} * B.
        subroutine dtrsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
            import :: dp
            character, intent(in)    :: side, uplo, transa, diag
            integer,   intent(in)    :: m, n, lda, ldb
            real(dp),  intent(in)    :: alpha
            real(dp),  intent(in)    :: a(lda, *)
            real(dp),  intent(inout) :: b(ldb, *)
        end subroutine dtrsm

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
    end interface

#ifdef RECLU_USE_LTRI_C
#include "ltri_c_interface.inc"
#endif

contains

    ! In-place left solve for the exact triangular system the recursive LU drivers
    ! issue:
    !
    !   B := L^{-1} * B
    !
    ! with L a t-by-t unit-lower-triangular matrix stored in A(1:t,1:t), and B a
    ! t-by-r right-hand side block. This is the DTRSM case
    ! ('L','L','N','U', alpha = 1). The loop ordering follows the same forward
    ! substitution as TriangularSolve.jl's lower-triangular ldiv! specialization,
    ! but written to match Fortran's column-major storage directly by solving one
    ! contiguous RHS column at a time.
    subroutine ltri_solve(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer :: j, i, k
        real(dp) :: bij

        if (t <= 0 .or. r <= 0) return

#ifdef RECLU_USE_LTRI_C
        call ltri_solve_c(t, r, A, lda, B, ldb)
        return
#endif

        do j = 1, r
            do i = 2, t
                bij = B(i, j)
                do k = 1, i - 1
                    bij = bij - A(i, k) * B(k, j)
                end do
                B(i, j) = bij
            end do
        end do
    end subroutine ltri_solve

    ! Recursively blocked LU of the m-by-n matrix A (lda its leading dimension),
    ! overwriting A with its L\U factors and recording 1-based pivots in ipiv.
    !
    !   info = 0  : success
    !   info = i  : U(i,i) is exactly zero; U is singular (matches LAPACK)
    !   info < 0  : the (-info)-th argument was invalid (matches LAPACK)
    !
    ! `blocksize` and `threshold` are optional tuning knobs (see the parameters
    ! above); the defaults are sensible and need not be supplied.
    subroutine reclu_rlu(m, n, A, lda, ipiv, info, blocksize, threshold)
        integer, intent(in) :: m, n, lda
        real(dp), intent(inout) :: A(lda,*)
        integer, intent(inout) :: ipiv(*)
        integer, intent(out) :: info
        integer, intent(in), optional :: blocksize, threshold

        integer :: mnmin, bs, thr

        ! Argument checks, matching LAPACK's negative-info convention. Done once
        ! here at the driver; the unblocked base-case kernel (reclu_lu_nocheck)
        ! is then called without repeating them.
        info = 0
        if (m < 0) then
            info = -1
        else if (n < 0) then
            info = -2
        else if (lda < max(1, m)) then
            info = -4
        end if
        if (info /= 0) return

        mnmin = min(m, n)
        if (mnmin <= 0) return

        bs = DEFAULT_BLOCKSIZE
        if (present(blocksize)) bs = blocksize
        thr = DEFAULT_THRESHOLD
        if (present(threshold)) thr = threshold

        if (mnmin <= thr) then
            ! Small problem: hand it straight to the unblocked kernel (arguments
            ! already validated above, so the no-check kernel is used).
            call reclu_lu_nocheck(m, n, A, lda, ipiv, info)
            return
        end if

        ! Factor the leading mnmin columns recursively.
        call reckernel(m, mnmin, A, lda, ipiv, info, bs)

        ! Wide matrix [AL AR]: the remaining columns AR = A(:, mnmin+1:n) become
        ! U12 once the recorded row swaps and the unit-lower-triangular solve
        ! with AL = A(1:mnmin, 1:mnmin) are applied.
        if (m < n) then
            call apply_perm(mnmin, ipiv, A(1, mnmin+1), lda, n - mnmin)
            call ltri_solve(mnmin, n - mnmin, A, lda, A(1, mnmin+1), lda)
        end if
    end subroutine reclu_rlu

    ! Factor the leading-n-columns / m-rows block at A (with n <= m). Pivots go
    ! into the first n entries of ipiv; `info` accumulates the global 1-based
    ! index of the first exactly-zero pivot (0 while still nonsingular).
    recursive subroutine reckernel(m, n, A, lda, ipiv, info, blocksize)
        integer, intent(in) :: m, n, lda, blocksize
        real(dp), intent(inout) :: A(lda,*)
        integer, intent(inout) :: ipiv(*)
        integer, intent(inout) :: info

        integer :: n1, n2, m2, i, previnfo, local_info

        if (n <= max(blocksize, 1)) then
            ! Base case: unblocked panel factorization. Only the first failure
            ! across the whole tree is kept, matching the reference.
            local_info = 0
            call reclu_lu_nocheck(m, n, A, lda, ipiv, local_info)
            if (info == 0 .and. local_info /= 0) info = local_info
            return
        end if

        n1 = nsplit(n)
        n2 = n - n1
        m2 = m - n1

        ! LU layout for this block (P the row permutation):
        !   [ A11 A12 ]   [ L11  0  ] [ U11 U12 ]
        ! P [         ] = [         ] [         ]
        !   [ A21 A22 ]   [ L21  I  ] [  0  A'22]
        !
        ! with A11 = A(1:n1,1:n1), A12 = A(1:n1,n1+1:n),
        !      A21 = A(n1+1:m,1:n1), A22 = A(n1+1:m,n1+1:n).

        ! Factor the left panel [A11; A21]; pivots P1 = ipiv(1:n1).
        call reckernel(m, n1, A, lda, ipiv, info, blocksize)

        ! Apply P1 to the right panel [A12; A22].
        call apply_perm(n1, ipiv, A(1, n1+1), lda, n2)

        ! U12 = L11 \ A12  (unit lower triangular solve in place).
        call ltri_solve(n1, n2, A, lda, A(1, n1+1), lda)

        ! Schur complement: A'22 = A22 - L21 * U12.
        call dgemm('N', 'N', m2, n2, n1, -1.0_dp, &
            A(n1+1, 1), lda, A(1, n1+1), lda, 1.0_dp, A(n1+1, n1+1), lda)

        ! Factor the trailing block A'22; pivots P2 = ipiv(n1+1:n).
        previnfo = info
        call reckernel(m2, n2, A(n1+1, n1+1), lda, ipiv(n1+1), info, blocksize)

        ! Apply P2 (still local to A22's rows) to A21, then shift both the
        ! recorded pivots and any new singular-pivot index into this block's
        ! global frame.
        call apply_perm(n2, ipiv(n1+1), A(n1+1, 1), lda, n1)
        if (info /= previnfo) info = info + n1
        do i = 1, n2
            ipiv(n1+i) = ipiv(n1+i) + n1
        end do
    end subroutine reckernel

    ! Column split point, matching RecursiveFactorization's `nsplit` for a
    ! 8-byte element type (k = 16): round n down to a multiple of k/2.
    pure function nsplit(n) result(n1)
        integer, intent(in) :: n
        integer :: n1
        integer, parameter :: k = max(2, 128 / 8)
        integer, parameter :: k2 = k / 2
        if (n >= k) then
            n1 = ((n + k2) / k) * k2
        else
            n1 = n / 2
        end if
    end function nsplit

    ! Sequentially apply the row interchanges in P (length np) to the ncol
    ! columns of the block at A: swap rows i and P(i) for i = 1..np.
    subroutine apply_perm(np, P, A, lda, ncol)
        integer, intent(in) :: np, lda, ncol
        integer, intent(in) :: P(*)
        real(dp), intent(inout) :: A(lda,*)

        integer :: i, ip, j
        real(dp) :: tmp

        do i = 1, np
            ip = P(i)
            if (ip == i) cycle
            do j = 1, ncol
                tmp = A(i, j)
                A(i, j) = A(ip, j)
                A(ip, j) = tmp
            end do
        end do
    end subroutine apply_perm

end module reclu_recursive
