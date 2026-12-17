! Pure-Fortran LU factorization and triangular solve kernels.
!
! Always compiled alongside the C++ SIMD compute engine so callers and
! benchmarks can compare pure-Fortran compiler auto-vectorization (flang,
! gfortran, ifx) directly against hand-tuned NEON/AVX2 and vendor LAPACK
! in a single build:
!
!   * reclu_lu_f          : unblocked rank-1 Fortran LU (DGETF2 baseline)
!   * reclu_lu_f4         : 4-column register-blocked Fortran micro-panel LU
!                           (same algorithm as src/kernels/panel_lu.cpp)
!   * reclu_rlu_f         : recursive Toledo LU calling reclu_lu_f4 +
!                           reclu_ltri_solve_f + BLAS DGEMM
!   * reclu_ltri_solve_f  : recursive + 4-col blocked Fortran unit-lower TRSM
!   * reclu_dgetrs_f      : 4-pivot blocked Fortran LU triangular solve
!                           (TRANS = 'N'/'T'/'C', reciprocal diagonal + sfmin)
!   * dger4_f             : L1-blocked 4-column register-tiled rank-4 update
module reclu_fortran

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu_blas,          only: dgemm
    use reclu_pivot_kernels, only: find_pivot_chunk16
    implicit none
    private

    public :: reclu_lu_f, reclu_lu_f4, reclu_rlu_f
    public :: reclu_ltri_solve_f, reclu_dgetrs_f
    public :: dger4_f, laswp_f

    integer,  parameter :: DEFAULT_BLOCKSIZE = 24
    integer,  parameter :: DEFAULT_THRESHOLD = 72
    integer,  parameter :: LTRI_BASE_NB      = 32
    real(dp), parameter :: SFMIN             = tiny(1.0_dp)

contains

    ! ========================================================================
    ! Cache-blocked (32-col) row interchanges matching LAPACK DLASWP:
    ! applies swaps ipiv(k1:k2) to columns 1:ncol of A(1:*, 1:ncol).
    ! ========================================================================
    pure subroutine laswp_f(k1, k2, ipiv, A, lda, ncol)
        integer,  intent(in)    :: k1, k2, lda, ncol
        integer,  intent(in)    :: ipiv(*)
        real(dp), intent(inout) :: A(lda, *)

        integer, parameter :: NB = 32
        integer  :: j0, j1, i, ip, j
        real(dp) :: tmp

        if (ncol <= 0 .or. k2 < k1) return

        do j0 = 1, ncol, NB
            j1 = min(j0 + NB - 1, ncol)
            do i = k1, k2
                ip = ipiv(i)
                if (ip /= i) then
                    do j = j0, j1
                        tmp      = A(i, j)
                        A(i, j)  = A(ip, j)
                        A(ip, j) = tmp
                    end do
                end if
            end do
        end do
    end subroutine laswp_f

    ! Reverse-order cache-blocked row interchanges (i = k2 down to k1).
    pure subroutine laswp_rev_f(k1, k2, ipiv, A, lda, ncol)
        integer,  intent(in)    :: k1, k2, lda, ncol
        integer,  intent(in)    :: ipiv(*)
        real(dp), intent(inout) :: A(lda, *)

        integer, parameter :: NB = 32
        integer  :: j0, j1, i, ip, j
        real(dp) :: tmp

        if (ncol <= 0 .or. k2 < k1) return

        do j0 = 1, ncol, NB
            j1 = min(j0 + NB - 1, ncol)
            do i = k2, k1, -1
                ip = ipiv(i)
                if (ip /= i) then
                    do j = j0, j1
                        tmp      = A(i, j)
                        A(i, j)  = A(ip, j)
                        A(ip, j) = tmp
                    end do
                end if
            end do
        end do
    end subroutine laswp_rev_f

    ! ========================================================================
    ! Pure-Fortran L1-blocked rank-4 update:
    !   A(1:m, 1:n) -= L(1:m, 1:4) * U(1:4, 1:n)
    ! Updates 4 columns of A simultaneously per MC=256 row panel so the 4 L
    ! columns are loaded once per 4 A columns and all 16 U scalars stay in
    ! registers (gives flang/gfortran maximum SIMD FMA reuse).
    ! ========================================================================
    pure subroutine dger4_f(m, n, L, ldl, U, ldu, A, lda)
        integer,  intent(in)    :: m, n, ldl, ldu, lda
        real(dp), intent(in)    :: L(ldl, *), U(ldu, *)
        real(dp), intent(inout) :: A(lda, *)

        integer, parameter :: MC = 256
        integer  :: i0, i1, i, j
        real(dp) :: u00, u10, u20, u30
        real(dp) :: u01, u11, u21, u31
        real(dp) :: u02, u12, u22, u32
        real(dp) :: u03, u13, u23, u33
        real(dp) :: l0, l1, l2, l3

        if (m <= 0 .or. n <= 0) return

        do i0 = 1, m, MC
            i1 = min(i0 + MC - 1, m)
            j = 1
            do while (j + 3 <= n)
                u00 = U(1, j);     u10 = U(2, j);     u20 = U(3, j);     u30 = U(4, j)
                u01 = U(1, j + 1); u11 = U(2, j + 1); u21 = U(3, j + 1); u31 = U(4, j + 1)
                u02 = U(1, j + 2); u12 = U(2, j + 2); u22 = U(3, j + 2); u32 = U(4, j + 2)
                u03 = U(1, j + 3); u13 = U(2, j + 3); u23 = U(3, j + 3); u33 = U(4, j + 3)
                do i = i0, i1
                    l0 = L(i, 1); l1 = L(i, 2); l2 = L(i, 3); l3 = L(i, 4)
                    A(i, j)     = A(i, j)     - l0*u00 - l1*u10 - l2*u20 - l3*u30
                    A(i, j + 1) = A(i, j + 1) - l0*u01 - l1*u11 - l2*u21 - l3*u31
                    A(i, j + 2) = A(i, j + 2) - l0*u02 - l1*u12 - l2*u22 - l3*u32
                    A(i, j + 3) = A(i, j + 3) - l0*u03 - l1*u13 - l2*u23 - l3*u33
                end do
                j = j + 4
            end do
            do while (j + 1 <= n)
                u00 = U(1, j);     u10 = U(2, j);     u20 = U(3, j);     u30 = U(4, j)
                u01 = U(1, j + 1); u11 = U(2, j + 1); u21 = U(3, j + 1); u31 = U(4, j + 1)
                do i = i0, i1
                    l0 = L(i, 1); l1 = L(i, 2); l2 = L(i, 3); l3 = L(i, 4)
                    A(i, j)     = A(i, j)     - l0*u00 - l1*u10 - l2*u20 - l3*u30
                    A(i, j + 1) = A(i, j + 1) - l0*u01 - l1*u11 - l2*u21 - l3*u31
                end do
                j = j + 2
            end do
            if (j <= n) then
                u00 = U(1, j); u10 = U(2, j); u20 = U(3, j); u30 = U(4, j)
                do i = i0, i1
                    A(i, j) = A(i, j) - L(i, 1)*u00 - L(i, 2)*u10 - L(i, 3)*u20 - L(i, 4)*u30
                end do
            end if
        end do
    end subroutine dger4_f

    ! ========================================================================
    ! 1. Pure-Fortran unblocked (rank-1) LU factorization (DGETF2 baseline).
    ! ========================================================================
    pure subroutine reclu_lu_f(m, n, A, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: A(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info

        integer  :: minmn, k, kp, i, j
        real(dp) :: akk, akkinv, tmp, uj

        info = 0
        if (m < 0) then
            info = -1
        else if (n < 0) then
            info = -2
        else if (lda < max(1, m)) then
            info = -4
        end if
        if (info /= 0) return

        minmn = min(m, n)
        if (minmn == 0) return

        do k = 1, minmn
            kp = k - 1 + find_pivot_chunk16(A(k:m, k), m - k + 1)
            ipiv(k) = kp
            akk = A(kp, k)

            if (akk /= 0.0_dp) then
                if (k /= kp) then
                    do j = 1, n
                        tmp      = A(k, j)
                        A(k, j)  = A(kp, j)
                        A(kp, j) = tmp
                    end do
                end if
                if (abs(akk) >= SFMIN) then
                    akkinv = 1.0_dp / akk
                    do i = k + 1, m
                        A(i, k) = A(i, k) * akkinv
                    end do
                else
                    do i = k + 1, m
                        A(i, k) = A(i, k) / akk
                    end do
                end if
            else if (info == 0) then
                info = k
            end if

            if (k < minmn) then
                do j = k + 1, n
                    uj = A(k, j)
                    do i = k + 1, m
                        A(i, j) = A(i, j) - A(i, k) * uj
                    end do
                end do
            end if
        end do
    end subroutine reclu_lu_f

    ! ========================================================================
    ! 2. Pure-Fortran 4-column register-blocked micro-panel LU factorization.
    !    Mirrors src/kernels/panel_lu.cpp in standard auto-vectorizable Fortran.
    ! ========================================================================
    pure subroutine reclu_lu_f4(m, n, A, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: A(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info

        integer  :: minmn, k0, jb, jj, k, kp, i, j, nr, mr
        real(dp) :: akk, inv, tmp, best, av, v
        real(dp) :: u0, u1, u2
        real(dp) :: l10, l20, l21, l30, l31, l32
        real(dp) :: b0, b1, b2, b3

        info = 0
        if (m < 0) then
            info = -1
        else if (n < 0) then
            info = -2
        else if (lda < max(1, m)) then
            info = -4
        end if
        if (info /= 0) return

        minmn = min(m, n)
        if (minmn == 0) return

        do k0 = 1, minmn, 4
            jb = min(4, minmn - k0 + 1)

            ! Step 1: Left-looking local factorization of jb <= 4 columns
            do jj = 0, jb - 1
                k = k0 + jj

                ! Update column k above diagonal from earlier panel columns
                if (jj == 2) then
                    A(k0 + 1, k) = A(k0 + 1, k) - A(k0 + 1, k0) * A(k0, k)
                else if (jj == 3) then
                    A(k0 + 1, k) = A(k0 + 1, k) - A(k0 + 1, k0) * A(k0, k)
                    A(k0 + 2, k) = A(k0 + 2, k) - A(k0 + 2, k0) * A(k0, k) &
                                                - A(k0 + 2, k0 + 1) * A(k0 + 1, k)
                end if

                ! Fused update of A(k:m, k) + pivot search
                if (jj == 0) then
                    kp = k - 1 + find_pivot_chunk16(A(k:m, k), m - k + 1)
                else if (jj == 1) then
                    u0 = A(k0, k)
                    best = -1.0_dp
                    kp = k
                    do i = k, m
                        v = A(i, k) - A(i, k0) * u0
                        A(i, k) = v
                        av = abs(v)
                        if (av > best) then
                            best = av
                            kp = i
                        end if
                    end do
                    if (.not. (abs(A(kp, k)) > abs(A(k, k)))) kp = k
                else if (jj == 2) then
                    u0 = A(k0, k); u1 = A(k0 + 1, k)
                    best = -1.0_dp
                    kp = k
                    do i = k, m
                        v = A(i, k) - A(i, k0) * u0 - A(i, k0 + 1) * u1
                        A(i, k) = v
                        av = abs(v)
                        if (av > best) then
                            best = av
                            kp = i
                        end if
                    end do
                    if (.not. (abs(A(kp, k)) > abs(A(k, k)))) kp = k
                else ! jj == 3
                    u0 = A(k0, k); u1 = A(k0 + 1, k); u2 = A(k0 + 2, k)
                    best = -1.0_dp
                    kp = k
                    do i = k, m
                        v = A(i, k) - A(i, k0) * u0 - A(i, k0 + 1) * u1 - A(i, k0 + 2) * u2
                        A(i, k) = v
                        av = abs(v)
                        if (av > best) then
                            best = av
                            kp = i
                        end if
                    end do
                    if (.not. (abs(A(kp, k)) > abs(A(k, k)))) kp = k
                end if

                ipiv(k) = kp
                akk = A(kp, k)

                if (akk /= 0.0_dp) then
                    if (kp /= k) then
                        do j = k0, k0 + jb - 1
                            tmp      = A(k, j)
                            A(k, j)  = A(kp, j)
                            A(kp, j) = tmp
                        end do
                    end if
                    if (abs(akk) >= SFMIN) then
                        inv = 1.0_dp / akk
                        do i = k + 1, m
                            A(i, k) = A(i, k) * inv
                        end do
                    else
                        do i = k + 1, m
                            A(i, k) = A(i, k) / akk
                        end do
                    end if
                else if (info == 0) then
                    info = k
                end if
            end do

            ! Step 2: Apply panel pivots to columns left and right of panel
            if (k0 > 1) then
                call laswp_f(k0, k0 + jb - 1, ipiv, A, lda, k0 - 1)
            end if

            nr = n - (k0 + jb - 1)
            if (nr > 0) then
                call laswp_f(k0, k0 + jb - 1, ipiv, A(1, k0 + jb), lda, nr)

                ! Step 3: In-register jb x nr unit-lower triangular solve for U12
                if (jb == 4) then
                    l10 = A(k0 + 1, k0)
                    l20 = A(k0 + 2, k0); l21 = A(k0 + 2, k0 + 1)
                    l30 = A(k0 + 3, k0); l31 = A(k0 + 3, k0 + 1); l32 = A(k0 + 3, k0 + 2)
                    do j = k0 + 4, n
                        b0 = A(k0,     j)
                        b1 = A(k0 + 1, j) - l10 * b0
                        b2 = A(k0 + 2, j) - l20 * b0 - l21 * b1
                        b3 = A(k0 + 3, j) - l30 * b0 - l31 * b1 - l32 * b2
                        A(k0 + 1, j) = b1
                        A(k0 + 2, j) = b2
                        A(k0 + 3, j) = b3
                    end do
                else if (jb == 3) then
                    l10 = A(k0 + 1, k0)
                    l20 = A(k0 + 2, k0); l21 = A(k0 + 2, k0 + 1)
                    do j = k0 + 3, n
                        b0 = A(k0,     j)
                        b1 = A(k0 + 1, j) - l10 * b0
                        b2 = A(k0 + 2, j) - l20 * b0 - l21 * b1
                        A(k0 + 1, j) = b1
                        A(k0 + 2, j) = b2
                    end do
                else if (jb == 2) then
                    l10 = A(k0 + 1, k0)
                    do j = k0 + 2, n
                        A(k0 + 1, j) = A(k0 + 1, j) - l10 * A(k0, j)
                    end do
                end if

                ! Step 4: Trailing rank-4 update (only needed when jb == 4 and rows remain)
                mr = m - (k0 + jb - 1)
                if (mr > 0 .and. jb == 4) then
                    call dger4_f(mr, nr, A(k0 + 4, k0), lda, &
                                 A(k0, k0 + 4), lda, A(k0 + 4, k0 + 4), lda)
                end if
            end if
        end do
    end subroutine reclu_lu_f4

    ! ========================================================================
    ! 3. Pure-Fortran recursive + 4-col blocked unit-lower triangular solve:
    !      B(1:t, 1:r) := L(1:t, 1:t)^{-1} * B(1:t, 1:r)  (L unit lower)
    ! ========================================================================
    recursive subroutine reclu_ltri_solve_f(t, r, A, lda, B, ldb)
        integer,  intent(in)    :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda, *)
        real(dp), intent(inout) :: B(ldb, *)

        integer  :: t1, t2, k, j, mr
        real(dp) :: l10, l20, l21, l30, l31, l32
        real(dp) :: b0, b1, b2, b3

        if (t <= 1 .or. r <= 0) return

        if (t <= LTRI_BASE_NB) then
            k = 1
            do while (k + 3 <= t)
                l10 = A(k + 1, k)
                l20 = A(k + 2, k); l21 = A(k + 2, k + 1)
                l30 = A(k + 3, k); l31 = A(k + 3, k + 1); l32 = A(k + 3, k + 2)
                do j = 1, r
                    b0 = B(k,     j)
                    b1 = B(k + 1, j) - l10 * b0
                    b2 = B(k + 2, j) - l20 * b0 - l21 * b1
                    b3 = B(k + 3, j) - l30 * b0 - l31 * b1 - l32 * b2
                    B(k + 1, j) = b1
                    B(k + 2, j) = b2
                    B(k + 3, j) = b3
                end do
                mr = t - (k + 3)
                if (mr > 0) then
                    call dger4_f(mr, r, A(k + 4, k), lda, B(k, 1), ldb, B(k + 4, 1), ldb)
                end if
                k = k + 4
            end do
            do while (k < t)
                do j = 1, r
                    b0 = B(k, j)
                    B(k + 1:t, j) = B(k + 1:t, j) - A(k + 1:t, k) * b0
                end do
                k = k + 1
            end do
            return
        end if

        t1 = t / 2
        t2 = t - t1
        call reclu_ltri_solve_f(t1, r, A, lda, B, ldb)
        call dgemm('N', 'N', t2, r, t1, -1.0_dp, A(t1 + 1, 1), lda, &
                   B, ldb, 1.0_dp, B(t1 + 1, 1), ldb)
        call reclu_ltri_solve_f(t2, r, A(t1 + 1, t1 + 1), lda, B(t1 + 1, 1), ldb)
    end subroutine reclu_ltri_solve_f

    ! ========================================================================
    ! 4. Pure-Fortran recursive Toledo LU factorization:
    !    Uses reclu_lu_f4 at leaves, laswp_f for row swaps, reclu_ltri_solve_f
    !    for U12, and BLAS DGEMM for the Schur complement.
    ! ========================================================================
    subroutine reclu_rlu_f(m, n, A, lda, ipiv, info, blocksize, threshold)
        integer,  intent(in)           :: m, n, lda
        real(dp), intent(inout)        :: A(lda, *)
        integer,  intent(inout)        :: ipiv(*)
        integer,  intent(out)          :: info
        integer,  intent(in), optional :: blocksize, threshold

        integer :: bs, thr

        info = 0
        if (m < 0) then
            info = -1
        else if (n < 0) then
            info = -2
        else if (lda < max(1, m)) then
            info = -4
        end if
        if (info /= 0) return

        bs  = DEFAULT_BLOCKSIZE
        thr = DEFAULT_THRESHOLD
        if (present(blocksize)) bs  = max(1, blocksize)
        if (present(threshold)) thr = max(bs, threshold)

        if (min(m, n) == 0) return

        if (min(m, n) <= thr) then
            call reclu_lu_f4(m, n, A, lda, ipiv, info)
            return
        end if

        call rlu_recurse_f(m, n, A, lda, ipiv, info, bs)
    end subroutine reclu_rlu_f

    recursive subroutine rlu_recurse_f(m, n, A, lda, ipiv, info, bs)
        integer,  intent(in)    :: m, n, lda, bs
        real(dp), intent(inout) :: A(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info

        integer :: minmn, n1, n2, i, info2

        minmn = min(m, n)
        if (minmn <= bs) then
            call reclu_lu_f4(m, n, A, lda, ipiv, info)
            return
        end if

        ! Split on a multiple of 4 so leaves align cleanly with 4-col micro-panels
        n1 = max(4, ((minmn / 2) / 4) * 4)
        if (n1 >= minmn) n1 = minmn / 2
        n2 = n - n1

        ! Quadrant layout for this block (P the row permutation):
        !   A_L  = A(:, 1:n1)        A_R  = A(:, n1+1:n)
        !   A_TL = A(1:n1, 1:n1)     A_TR = A(1:n1, n1+1:n)
        !   A_BL = A(n1+1:m, 1:n1)   A_BR = A(n1+1:m, n1+1:n)
        !   ipiv_T = ipiv(1:n1)      ipiv_B = ipiv(n1+1:minmn)
        !
        !     [ A_TL A_TR ]   [ L_TL  0  ] [ U_TL U_TR ]
        !   P [           ] = [          ] [          ]
        !     [ A_BL A_BR ]   [ L_BL  I  ] [  0   A'_BR]

        ! 1. Factor left panel A_L = A(1:m, 1:n1)
        call rlu_recurse_f(m, n1, A, lda, ipiv, info, bs)

        ! 2. Apply left pivots to right block A(1:m, n1+1:n)
        if (n2 > 0) then
            call laswp_f(1, n1, ipiv, A(1, n1 + 1), lda, n2)

            ! 3. Solve L11 * U12 = A12
            call reclu_ltri_solve_f(n1, n2, A, lda, A(1, n1 + 1), lda)

            ! 4. Schur complement A22 -= L21 * U12
            if (m > n1) then
                call dgemm('N', 'N', m - n1, n2, n1, -1.0_dp, &
                           A(n1 + 1, 1), lda, A(1, n1 + 1), lda, &
                           1.0_dp, A(n1 + 1, n1 + 1), lda)

                ! 5. Factor trailing block A22
                call rlu_recurse_f(m - n1, n2, A(n1 + 1, n1 + 1), lda, &
                                   ipiv(n1 + 1), info2, bs)

                ! Shift local pivot indices to global indices and propagate first zero pivot
                do i = 1, min(m - n1, n2)
                    ipiv(n1 + i) = ipiv(n1 + i) + n1
                end do
                if (info == 0 .and. info2 > 0) info = n1 + info2

                ! 6. Apply trailing pivots to left panel L21
                call laswp_f(n1 + 1, n1 + min(m - n1, n2), ipiv, A, lda, n1)
            end if
        end if
    end subroutine rlu_recurse_f

    ! ========================================================================
    ! 5. Pure-Fortran 4-pivot blocked LU triangular solve (DGETRS):
    !      TRANS='N'/'n': A * X = B   (X := U^{-1} * L^{-1} * P * B)
    !      TRANS='T'/'C': A^T * X = B (X := P^T * L^{-T} * U^{-T} * B)
    !
    !    Uses upfront reciprocal diagonal inv(k) = 1/U(k,k) with automatic
    !    sfmin exact-division fallback, 4-pivot blocking (4x less B traffic),
    !    and 4-RHS strip jamming so A columns are reused across 4 RHS columns.
    ! ========================================================================
    pure subroutine reclu_dgetrs_f(trans, n, nrhs, A, lda, ipiv, B, ldb, info)
        character(len=*), intent(in)    :: trans
        integer,          intent(in)    :: n, nrhs, lda, ldb
        real(dp),         intent(in)    :: A(lda, *)
        integer,          intent(in)    :: ipiv(*)
        real(dp),         intent(inout) :: B(ldb, *)
        integer,          intent(out)   :: info

        character(len=1) :: tr
        logical          :: notran, all_safe
        real(dp), allocatable :: inv(:)
        integer :: k, r

        info = 0
        if (len(trans) >= 1) then
            tr = trans(1:1)
        else
            tr = ' '
        end if
        notran = (tr == 'N' .or. tr == 'n')
        if (.not. notran .and. tr /= 'T' .and. tr /= 't' .and. tr /= 'C' .and. tr /= 'c') then
            info = -1
        else if (n < 0) then
            info = -2
        else if (nrhs < 0) then
            info = -3
        else if (lda < max(1, n)) then
            info = -5
        else if (ldb < max(1, n)) then
            info = -8
        end if
        if (info /= 0) return
        if (n == 0 .or. nrhs == 0) return

        allocate(inv(n))
        all_safe = .true.
        do k = 1, n
            if (.not. (abs(A(k, k)) >= SFMIN)) then
                all_safe = .false.
                exit
            end if
            inv(k) = 1.0_dp / A(k, k)
            if (.not. (abs(inv(k)) >= SFMIN)) then
                all_safe = .false.
                exit
            end if
        end do

        if (.not. all_safe) then
            call dgetrs_exact_f(notran, n, nrhs, A, lda, ipiv, B, ldb)
            return
        end if

        if (notran) then
            call laswp_f(1, n, ipiv, B, ldb, nrhs)
            r = 1
            do while (r + 3 <= nrhs)
                call dgetrs_n_4rhs_f(n, A, lda, inv, B(1, r), ldb)
                r = r + 4
            end do
            do while (r <= nrhs)
                call dgetrs_n_1rhs_f(n, A, lda, inv, B(1, r))
                r = r + 1
            end do
        else
            r = 1
            do while (r + 3 <= nrhs)
                call dgetrs_t_4rhs_f(n, A, lda, inv, B(1, r), ldb)
                r = r + 4
            end do
            do while (r <= nrhs)
                call dgetrs_t_1rhs_f(n, A, lda, inv, B(1, r))
                r = r + 1
            end do
            call laswp_rev_f(1, n, ipiv, B, ldb, nrhs)
        end if
    end subroutine reclu_dgetrs_f

    ! 4-pivot blocked TRANS='N' solve for 1 RHS (contiguous i-loops auto-vectorize)
    pure subroutine dgetrs_n_1rhs_f(n, A, lda, inv, x)
        integer,  intent(in)    :: n, lda
        real(dp), intent(in)    :: A(lda, *), inv(n)
        real(dp), intent(inout) :: x(n)

        integer  :: k, i, rem, ktop
        real(dp) :: x0, x1, x2, x3

        ! Forward: L * y = b
        k = 1
        do while (k + 3 <= n)
            x0 = x(k)
            x1 = x(k + 1) - A(k + 1, k) * x0
            x2 = x(k + 2) - A(k + 2, k) * x0 - A(k + 2, k + 1) * x1
            x3 = x(k + 3) - A(k + 3, k) * x0 - A(k + 3, k + 1) * x1 - A(k + 3, k + 2) * x2
            x(k + 1) = x1; x(k + 2) = x2; x(k + 3) = x3
            do i = k + 4, n
                x(i) = x(i) - A(i, k)*x0 - A(i, k+1)*x1 - A(i, k+2)*x2 - A(i, k+3)*x3
            end do
            k = k + 4
        end do
        do while (k < n)
            x0 = x(k)
            do i = k + 1, n
                x(i) = x(i) - A(i, k) * x0
            end do
            k = k + 1
        end do

        ! Back: U * x = y
        rem = mod(n, 4)
        ktop = n - rem
        do k = n, ktop + 1, -1
            x0 = x(k) * inv(k)
            x(k) = x0
            do i = 1, k - 1
                x(i) = x(i) - A(i, k) * x0
            end do
        end do
        do k = ktop - 3, 1, -4
            x3 = x(k + 3) * inv(k + 3)
            x2 = (x(k + 2) - A(k + 2, k + 3) * x3) * inv(k + 2)
            x1 = (x(k + 1) - A(k + 1, k + 3) * x3 - A(k + 1, k + 2) * x2) * inv(k + 1)
            x0 = (x(k)     - A(k,     k + 3) * x3 - A(k,     k + 2) * x2 - A(k, k + 1) * x1) * inv(k)
            x(k) = x0; x(k + 1) = x1; x(k + 2) = x2; x(k + 3) = x3
            do i = 1, k - 1
                x(i) = x(i) - A(i, k)*x0 - A(i, k+1)*x1 - A(i, k+2)*x2 - A(i, k+3)*x3
            end do
        end do
    end subroutine dgetrs_n_1rhs_f

    ! 4-pivot blocked + 4-RHS jammed TRANS='N' solve (reuses each A column 4x)
    pure subroutine dgetrs_n_4rhs_f(n, A, lda, inv, B, ldb)
        integer,  intent(in)    :: n, lda, ldb
        real(dp), intent(in)    :: A(lda, *), inv(n)
        real(dp), intent(inout) :: B(ldb, 4)

        integer  :: k, i, j, rem, ktop
        real(dp) :: x0(4), x1(4), x2(4), x3(4)
        real(dp) :: l10, l20, l21, l30, l31, l32, a0, a1, a2, a3

        ! Forward: L * Y = B
        k = 1
        do while (k + 3 <= n)
            l10 = A(k + 1, k)
            l20 = A(k + 2, k); l21 = A(k + 2, k + 1)
            l30 = A(k + 3, k); l31 = A(k + 3, k + 1); l32 = A(k + 3, k + 2)
            do j = 1, 4
                x0(j) = B(k, j)
                x1(j) = B(k + 1, j) - l10 * x0(j)
                x2(j) = B(k + 2, j) - l20 * x0(j) - l21 * x1(j)
                x3(j) = B(k + 3, j) - l30 * x0(j) - l31 * x1(j) - l32 * x2(j)
                B(k + 1, j) = x1(j); B(k + 2, j) = x2(j); B(k + 3, j) = x3(j)
            end do
            do i = k + 4, n
                a0 = A(i, k); a1 = A(i, k + 1); a2 = A(i, k + 2); a3 = A(i, k + 3)
                B(i, 1) = B(i, 1) - a0*x0(1) - a1*x1(1) - a2*x2(1) - a3*x3(1)
                B(i, 2) = B(i, 2) - a0*x0(2) - a1*x1(2) - a2*x2(2) - a3*x3(2)
                B(i, 3) = B(i, 3) - a0*x0(3) - a1*x1(3) - a2*x2(3) - a3*x3(3)
                B(i, 4) = B(i, 4) - a0*x0(4) - a1*x1(4) - a2*x2(4) - a3*x3(4)
            end do
            k = k + 4
        end do
        do while (k < n)
            x0 = B(k, 1:4)
            do i = k + 1, n
                a0 = A(i, k)
                B(i, 1) = B(i, 1) - a0 * x0(1)
                B(i, 2) = B(i, 2) - a0 * x0(2)
                B(i, 3) = B(i, 3) - a0 * x0(3)
                B(i, 4) = B(i, 4) - a0 * x0(4)
            end do
            k = k + 1
        end do

        ! Back: U * X = Y
        rem = mod(n, 4)
        ktop = n - rem
        do k = n, ktop + 1, -1
            x0 = B(k, 1:4) * inv(k)
            B(k, 1:4) = x0
            do i = 1, k - 1
                a0 = A(i, k)
                B(i, 1) = B(i, 1) - a0 * x0(1)
                B(i, 2) = B(i, 2) - a0 * x0(2)
                B(i, 3) = B(i, 3) - a0 * x0(3)
                B(i, 4) = B(i, 4) - a0 * x0(4)
            end do
        end do
        do k = ktop - 3, 1, -4
            do j = 1, 4
                x3(j) = B(k + 3, j) * inv(k + 3)
                x2(j) = (B(k + 2, j) - A(k + 2, k + 3) * x3(j)) * inv(k + 2)
                x1(j) = (B(k + 1, j) - A(k + 1, k + 3) * x3(j) - A(k + 1, k + 2) * x2(j)) * inv(k + 1)
                x0(j) = (B(k,     j) - A(k,     k + 3) * x3(j) - A(k,     k + 2) * x2(j) - A(k, k + 1) * x1(j)) * inv(k)
                B(k, j) = x0(j); B(k + 1, j) = x1(j); B(k + 2, j) = x2(j); B(k + 3, j) = x3(j)
            end do
            do i = 1, k - 1
                a0 = A(i, k); a1 = A(i, k + 1); a2 = A(i, k + 2); a3 = A(i, k + 3)
                B(i, 1) = B(i, 1) - a0*x0(1) - a1*x1(1) - a2*x2(1) - a3*x3(1)
                B(i, 2) = B(i, 2) - a0*x0(2) - a1*x1(2) - a2*x2(2) - a3*x3(2)
                B(i, 3) = B(i, 3) - a0*x0(3) - a1*x1(3) - a2*x2(3) - a3*x3(3)
                B(i, 4) = B(i, 4) - a0*x0(4) - a1*x1(4) - a2*x2(4) - a3*x3(4)
            end do
        end do
    end subroutine dgetrs_n_4rhs_f

    ! 4-pivot blocked TRANS='T' solve for 1 RHS (4 dots per pass over x)
    pure subroutine dgetrs_t_1rhs_f(n, A, lda, inv, x)
        integer,  intent(in)    :: n, lda
        real(dp), intent(in)    :: A(lda, *), inv(n)
        real(dp), intent(inout) :: x(n)

        integer  :: k, i, rem, ktop
        real(dp) :: d0, d1, d2, d3, y0, y1, y2, y3, xi, s

        ! Forward: U^T * y = b
        k = 1
        do while (k + 3 <= n)
            d0 = 0.0_dp; d1 = 0.0_dp; d2 = 0.0_dp; d3 = 0.0_dp
            do i = 1, k - 1
                xi = x(i)
                d0 = d0 + A(i, k)     * xi
                d1 = d1 + A(i, k + 1) * xi
                d2 = d2 + A(i, k + 2) * xi
                d3 = d3 + A(i, k + 3) * xi
            end do
            y0 = (x(k)     - d0) * inv(k)
            y1 = (x(k + 1) - d1 - A(k, k + 1) * y0) * inv(k + 1)
            y2 = (x(k + 2) - d2 - A(k, k + 2) * y0 - A(k + 1, k + 2) * y1) * inv(k + 2)
            y3 = (x(k + 3) - d3 - A(k, k + 3) * y0 - A(k + 1, k + 3) * y1 - A(k + 2, k + 3) * y2) * inv(k + 3)
            x(k) = y0; x(k + 1) = y1; x(k + 2) = y2; x(k + 3) = y3
            k = k + 4
        end do
        do while (k <= n)
            s = x(k)
            do i = 1, k - 1
                s = s - A(i, k) * x(i)
            end do
            x(k) = s * inv(k)
            k = k + 1
        end do

        ! Back: L^T * z = y
        rem = mod(n, 4)
        ktop = n - rem
        do k = n, ktop + 1, -1
            s = x(k)
            do i = k + 1, n
                s = s - A(i, k) * x(i)
            end do
            x(k) = s
        end do
        do k = ktop - 3, 1, -4
            d0 = 0.0_dp; d1 = 0.0_dp; d2 = 0.0_dp; d3 = 0.0_dp
            do i = k + 4, n
                xi = x(i)
                d0 = d0 + A(i, k)     * xi
                d1 = d1 + A(i, k + 1) * xi
                d2 = d2 + A(i, k + 2) * xi
                d3 = d3 + A(i, k + 3) * xi
            end do
            y3 = x(k + 3) - d3
            y2 = x(k + 2) - d2 - A(k + 3, k + 2) * y3
            y1 = x(k + 1) - d1 - A(k + 3, k + 1) * y3 - A(k + 2, k + 1) * y2
            y0 = x(k)     - d0 - A(k + 3, k)     * y3 - A(k + 2, k)     * y2 - A(k + 1, k) * y1
            x(k) = y0; x(k + 1) = y1; x(k + 2) = y2; x(k + 3) = y3
        end do
    end subroutine dgetrs_t_1rhs_f

    ! 4-pivot blocked + 4-RHS jammed TRANS='T' solve (reuses A columns 4x)
    pure subroutine dgetrs_t_4rhs_f(n, A, lda, inv, B, ldb)
        integer,  intent(in)    :: n, lda, ldb
        real(dp), intent(in)    :: A(lda, *), inv(n)
        real(dp), intent(inout) :: B(ldb, 4)

        integer  :: k, i, j, rem, ktop
        real(dp) :: d0(4), d1(4), d2(4), d3(4)
        real(dp) :: a0, a1, a2, a3, y0, y1, y2, y3

        ! Forward: U^T * Y = B
        k = 1
        do while (k + 3 <= n)
            d0 = 0.0_dp; d1 = 0.0_dp; d2 = 0.0_dp; d3 = 0.0_dp
            do i = 1, k - 1
                a0 = A(i, k); a1 = A(i, k + 1); a2 = A(i, k + 2); a3 = A(i, k + 3)
                d0 = d0 + a0 * B(i, 1:4)
                d1 = d1 + a1 * B(i, 1:4)
                d2 = d2 + a2 * B(i, 1:4)
                d3 = d3 + a3 * B(i, 1:4)
            end do
            do j = 1, 4
                y0 = (B(k,     j) - d0(j)) * inv(k)
                y1 = (B(k + 1, j) - d1(j) - A(k, k + 1) * y0) * inv(k + 1)
                y2 = (B(k + 2, j) - d2(j) - A(k, k + 2) * y0 - A(k + 1, k + 2) * y1) * inv(k + 2)
                y3 = (B(k + 3, j) - d3(j) - A(k, k + 3) * y0 - A(k + 1, k + 3) * y1 - A(k + 2, k + 3) * y2) * inv(k + 3)
                B(k, j) = y0; B(k + 1, j) = y1; B(k + 2, j) = y2; B(k + 3, j) = y3
            end do
            k = k + 4
        end do
        do while (k <= n)
            d0 = B(k, 1:4)
            do i = 1, k - 1
                d0 = d0 - A(i, k) * B(i, 1:4)
            end do
            B(k, 1:4) = d0 * inv(k)
            k = k + 1
        end do

        ! Back: L^T * Z = Y
        rem = mod(n, 4)
        ktop = n - rem
        do k = n, ktop + 1, -1
            d0 = B(k, 1:4)
            do i = k + 1, n
                d0 = d0 - A(i, k) * B(i, 1:4)
            end do
            B(k, 1:4) = d0
        end do
        do k = ktop - 3, 1, -4
            d0 = 0.0_dp; d1 = 0.0_dp; d2 = 0.0_dp; d3 = 0.0_dp
            do i = k + 4, n
                a0 = A(i, k); a1 = A(i, k + 1); a2 = A(i, k + 2); a3 = A(i, k + 3)
                d0 = d0 + a0 * B(i, 1:4)
                d1 = d1 + a1 * B(i, 1:4)
                d2 = d2 + a2 * B(i, 1:4)
                d3 = d3 + a3 * B(i, 1:4)
            end do
            do j = 1, 4
                y3 = B(k + 3, j) - d3(j)
                y2 = B(k + 2, j) - d2(j) - A(k + 3, k + 2) * y3
                y1 = B(k + 1, j) - d1(j) - A(k + 3, k + 1) * y3 - A(k + 2, k + 1) * y2
                y0 = B(k,     j) - d0(j) - A(k + 3, k)     * y3 - A(k + 2, k)     * y2 - A(k + 1, k) * y1
                B(k, j) = y0; B(k + 1, j) = y1; B(k + 2, j) = y2; B(k + 3, j) = y3
            end do
        end do
    end subroutine dgetrs_t_4rhs_f

    ! Exact IEEE division fallback when any |U(k,k)| < sfmin
    pure subroutine dgetrs_exact_f(notran, n, nrhs, A, lda, ipiv, B, ldb)
        logical,  intent(in)    :: notran
        integer,  intent(in)    :: n, nrhs, lda, ldb
        real(dp), intent(in)    :: A(lda, *)
        integer,  intent(in)    :: ipiv(*)
        real(dp), intent(inout) :: B(ldb, *)

        integer  :: r, k, i
        real(dp) :: xk, s

        if (notran) then
            call laswp_f(1, n, ipiv, B, ldb, nrhs)
            do r = 1, nrhs
                do k = 1, n
                    xk = B(k, r)
                    do i = k + 1, n
                        B(i, r) = B(i, r) - A(i, k) * xk
                    end do
                end do
                do k = n, 1, -1
                    xk = B(k, r) / A(k, k)
                    B(k, r) = xk
                    do i = 1, k - 1
                        B(i, r) = B(i, r) - A(i, k) * xk
                    end do
                end do
            end do
        else
            do r = 1, nrhs
                do k = 1, n
                    s = B(k, r)
                    do i = 1, k - 1
                        s = s - A(i, k) * B(i, r)
                    end do
                    B(k, r) = s / A(k, k)
                end do
                do k = n, 1, -1
                    s = B(k, r)
                    do i = k + 1, n
                        s = s - A(i, k) * B(i, r)
                    end do
                    B(k, r) = s
                end do
            end do
            call laswp_rev_f(1, n, ipiv, B, ldb, nrhs)
        end if
    end subroutine dgetrs_exact_f

end module reclu_fortran
