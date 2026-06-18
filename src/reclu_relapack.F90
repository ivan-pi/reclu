! Recursively blocked LU factorization, ReLAPACK style.
!
! This is a Fortran transcription of the recursive DGETRF used by ReLAPACK
! (Peise & Bientinesi, https://github.com/HPAC/ReLAPACK). It computes the same
! A = P * L * U as reclu_recursive's reclu_rlu and the LAPACK reference, but is
! organized to mirror ReLAPACK's C kernel one step at a time: a thin driver that
! factors the leading min(m,n) columns and finishes a wide matrix with a single
! pivoted triangular solve, plus a recursive kernel that splits the column range
! in two, factors the left panel, updates the right panel (DLASWP + DTRSM), forms
! the Schur complement (DGEMM), and recurses on the trailing block.
!
! The recursion is the same Toledo (1997) scheme reclu_recursive already uses;
! in fact ReLAPACK's DREC_SPLIT and reclu's nsplit are the identical function.
! The two knobs that distinguish this module are taken straight from ReLAPACK:
!
!   * the column split DREC_SPLIT(n) = (n >= 16) ? ((n + 8) / 16) * 8 : n / 2,
!     which keeps one half divisible by 8 (a cache line of doubles), and
!   * the crossover size below which the unblocked panel kernel takes over,
!     CROSSOVER = 24.
!
! To stay within reclu's BLAS-only dependency footprint (LAPACK is optional in
! this project) two substitutions are made versus a literal transcription, both
! behaviour-preserving:
!
!   * the base case calls reclu's unblocked panel kernel reclu_lu in place of
!     LAPACK's DGETF2, and
!   * the batched row interchanges use the local `laswp` helper below in place
!     of LAPACK's DLASWP (same forward k1=1, k2=np, incx=1 semantics).
!
! The singular-pivot `info` is reported with reclu_recursive's first-failure
! bookkeeping (keep the earliest zero pivot, offset it into the global frame as
! the recursion unwinds) so the result stays LAPACK-compatible. ReLAPACK's
! literal kernel instead lets the trailing recursion overwrite `info` through a
! shared pointer; keeping the first failure is the only deliberate deviation.
!
! Only double precision and the single-threaded path are implemented.
module reclu_relapack

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu, only: reclu_lu
    implicit none
    private

    public :: reclu_relapack_dgetrf

    ! ReLAPACK's default crossover size (CROSSOVER in config.h): column width at
    ! or below which the unblocked panel kernel is used instead of recursing.
    integer, parameter :: DEFAULT_CROSSOVER = 24

    external :: dtrsm, dgemm  ! BLAS level 3

contains

    ! Recursively blocked LU of the m-by-n matrix A (lda its leading dimension),
    ! overwriting A with its L\U factors and recording 1-based pivots in ipiv.
    ! Mirrors ReLAPACK's RELAPACK_dgetrf.
    !
    !   info = 0  : success
    !   info = i  : U(i,i) is exactly zero; U is singular (matches LAPACK)
    !   info < 0  : the (-info)-th argument was invalid (matches LAPACK)
    !
    ! `crossover` is an optional tuning knob (see DEFAULT_CROSSOVER); the default
    ! is sensible and need not be supplied. A small value forces the recursive
    ! path on modest matrices, which is useful for testing.
    subroutine reclu_relapack_dgetrf(m, n, A, lda, ipiv, info, crossover)
        integer, intent(in) :: m, n, lda
        real(dp), intent(inout) :: A(lda,*)
        integer, intent(inout) :: ipiv(*)
        integer, intent(out) :: info
        integer, intent(in), optional :: crossover

        integer :: sn, rn, co

        ! Argument checks, matching LAPACK's negative-info convention.
        info = 0
        if (m < 0) then
            info = -1
        else if (n < 0) then
            info = -2
        else if (lda < max(1, m)) then
            info = -4
        end if
        if (info /= 0) return
        if (min(m, n) == 0) return

        co = DEFAULT_CROSSOVER
        if (present(crossover)) co = crossover

        ! Factor the leading sn = min(m,n) columns recursively.
        sn = min(m, n)
        call dgetrf_rec(m, sn, A, lda, ipiv, info, co)

        ! Right remainder for a wide matrix [A_L A_R] (m < n): apply the recorded
        ! row swaps to A_R, then U_R = L \ A_R via the unit-lower triangular solve.
        if (m < n) then
            rn = n - m
            call laswp(rn, A(1, m+1), lda, m, ipiv)
            call dtrsm('L', 'L', 'N', 'U', m, rn, 1.0_dp, A, lda, A(1, m+1), lda)
        end if
    end subroutine reclu_relapack_dgetrf

    ! ReLAPACK's recursive compute kernel (RELAPACK_dgetrf_rec). Factors the
    ! leading-n-columns / m-rows block at A (with n <= m). Pivots go into the
    ! first n entries of ipiv; `info` accumulates the global 1-based index of the
    ! first exactly-zero pivot (0 while still nonsingular).
    recursive subroutine dgetrf_rec(m, n, A, lda, ipiv, info, crossover)
        integer, intent(in) :: m, n, lda, crossover
        real(dp), intent(inout) :: A(lda,*)
        integer, intent(inout) :: ipiv(*)
        integer, intent(inout) :: info

        integer :: n1, n2, m2, i, previnfo, local_info

        if (n <= max(crossover, 1)) then
            ! Base case: unblocked panel factorization (reclu_lu in place of
            ! LAPACK's DGETF2). Only the first failure across the whole tree is
            ! kept, matching LAPACK's info semantics.
            local_info = 0
            call reclu_lu(m, n, A, lda, ipiv, local_info)
            if (info == 0 .and. local_info /= 0) info = local_info
            return
        end if

        n1 = drec_split(n)
        n2 = n - n1
        m2 = m - n1

        ! Quadrant layout for this block (P the row permutation):
        !   A_L  = A(:, 1:n1)        A_R  = A(:, n1+1:n)
        !   A_TL = A(1:n1, 1:n1)     A_TR = A(1:n1, n1+1:n)
        !   A_BL = A(n1+1:m, 1:n1)   A_BR = A(n1+1:m, n1+1:n)
        !   ipiv_T = ipiv(1:n1)      ipiv_B = ipiv(n1+1:n)
        !
        !     [ A_TL A_TR ]   [ L_TL  0  ] [ U_TL U_TR ]
        !   P [           ] = [          ] [          ]
        !     [ A_BL A_BR ]   [ L_BL  I  ] [  0   A'_BR]

        ! recursion(A_L, ipiv_T): factor the left panel.
        call dgetrf_rec(m, n1, A, lda, ipiv, info, crossover)

        ! apply pivots ipiv_T to A_R.
        call laswp(n2, A(1, n1+1), lda, n1, ipiv)

        ! A_TR = A_TL \ A_TR  (unit lower triangular solve in place).
        call dtrsm('L', 'L', 'N', 'U', n1, n2, 1.0_dp, A, lda, A(1, n1+1), lda)

        ! A_BR = A_BR - A_BL * A_TR  (Schur complement).
        call dgemm('N', 'N', m2, n2, n1, -1.0_dp, &
            A(n1+1, 1), lda, A(1, n1+1), lda, 1.0_dp, A(n1+1, n1+1), lda)

        ! recursion(A_BR, ipiv_B): factor the trailing block.
        previnfo = info
        call dgetrf_rec(m2, n2, A(n1+1, n1+1), lda, ipiv(n1+1), info, crossover)
        if (info /= previnfo) info = info + n1

        ! apply pivots ipiv_B to A_BL, then shift the recorded pivots into this
        ! block's global frame.
        call laswp(n1, A(n1+1, 1), lda, n2, ipiv(n1+1))
        do i = 1, n2
            ipiv(n1+i) = ipiv(n1+i) + n1
        end do
    end subroutine dgetrf_rec

    ! Column split point, identical to ReLAPACK's DREC_SPLIT for an 8-byte
    ! element type: for n >= 16 round to a multiple of 8 (half a cache line)
    ! keeping the halves as even as possible, otherwise split in the middle.
    pure function drec_split(n) result(n1)
        integer, intent(in) :: n
        integer :: n1
        if (n >= 16) then
            n1 = ((n + 8) / 16) * 8
        else
            n1 = n / 2
        end if
    end function drec_split

    ! Batched row interchanges, matching LAPACK's DLASWP with k1 = 1, k2 = np,
    ! incx = 1: for i = 1..np swap rows i and ipiv(i) across all ncol columns of
    ! the block at A. Used in place of DLASWP to avoid a LAPACK dependency.
    subroutine laswp(ncol, A, lda, np, ipiv)
        integer, intent(in) :: ncol, lda, np
        integer, intent(in) :: ipiv(*)
        real(dp), intent(inout) :: A(lda,*)

        integer :: i, ip, j
        real(dp) :: tmp

        do i = 1, np
            ip = ipiv(i)
            if (ip == i) cycle
            do j = 1, ncol
                tmp = A(i, j)
                A(i, j) = A(ip, j)
                A(ip, j) = tmp
            end do
        end do
    end subroutine laswp

end module reclu_relapack
