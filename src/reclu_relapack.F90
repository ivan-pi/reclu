! Recursively blocked LU factorization, ReLAPACK style.
!
! A Fortran transcription of ReLAPACK's recursive DGETRF (Peise & Bientinesi,
! https://github.com/HPAC/ReLAPACK). It computes the same A = P*L*U as
! reclu_recursive's reclu_rlu, but is organized to mirror ReLAPACK's C kernel:
! a thin driver factoring the leading min(m,n) columns (finishing a wide matrix
! with one pivoted DTRSM), and a recursive kernel that splits the columns,
! factors the left panel, updates the right panel (DLASWP + DTRSM), forms the
! Schur complement (DGEMM), and recurses on the trailing block.
!
! The recursion is the Toledo (1997) scheme reclu_recursive already uses (the
! split functions are in fact identical); the distinguishing knob is ReLAPACK's
! CROSSOVER (see DEFAULT_CROSSOVER below). To keep reclu's BLAS-only footprint,
! the base case uses reclu_lu in place of LAPACK's DGETF2 and reclu_recursive's
! apply_perm (aliased to `laswp`) in place of DLASWP; `info` uses reclu_recursive's first-failure
! bookkeeping for LAPACK-compatible singular detection. (Per-procedure docs
! below cover each of these.)
!
! Only double precision and the single-threaded path are implemented.
module reclu_relapack

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu, only: reclu_lu
    ! The batched row interchange is the same swap sequence as the recursive
    ! kernel's apply_perm; reuse it here under ReLAPACK's original DLASWP name to
    ! signal the lineage from the C library. Note apply_perm's argument order
    ! (np, P, A, lda, ncol), which differs from LAPACK's DLASWP.
    use reclu_recursive, only: laswp => apply_perm
    implicit none
    private

    public :: reclu_relapack_dgetrf

    ! ReLAPACK's default crossover size (CROSSOVER in config.h). Column blocks of
    ! this width or narrower are factored by the unblocked panel kernel instead
    ! of being split further. It is an empirically tuned value, not a hardware
    ! constant: below a couple dozen columns the recursive split's extra small
    ! DTRSM/DGEMM calls cost more than the level-3 BLAS locality they buy back, so
    ! the level-2 panel kernel wins. ReLAPACK ships 24 as a conservative default
    ! across architectures (its tuning sweeps put the knee in roughly the 16-32
    ! range); it can be overridden per call via the `crossover` argument.
    integer, parameter :: DEFAULT_CROSSOVER = 24

    ! Explicit interfaces for the external BLAS level-3 routines called below.
    ! Declaring them here rather than leaning on an implicit `external` lets the
    ! module build under strict settings such as gfortran's
    ! -Werror=implicit-interface (enabled by fpm's default profile).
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
            call laswp(m, ipiv, A(1, m+1), lda, rn)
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

        integer :: n1, n2, m2, previnfo, local_info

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
        call laswp(n1, ipiv, A(1, n1+1), lda, n2)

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
        call laswp(n2, ipiv(n1+1), A(n1+1, 1), lda, n1)
        ipiv(n1+1:n) = ipiv(n1+1:n) + n1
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

end module reclu_relapack
