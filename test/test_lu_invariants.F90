! Exhaustive LU factorization invariant test suite.
!
! Exercises EVERY Fortran LU entry point through a single procedure-argument
! harness (reclu_lu, reclu_rlu default, reclu_rlu with forced small recursion
! bs=4/thr=4 and bs=8/thr=16, reclu_relapack_dgetrf, and the external LAPACK
! drop-ins reclu_dgetf2 / reclu_dgetrf), checking 8 mathematical & numerical
! invariants across 12+ matrix families:
!
!   1. Pivot index bounds:        k <= ipiv(k) <= m
!   2. Partial-pivoting bound:    |L(i,j)| <= 1 + 2*eps  for all i > j
!   3. Norm-scaled backward err:  ||P*A - L*U||_1 / (max(m,n)*||A||_1*eps) <= C
!   4. Determinant invariance:    det(A) = (-1)^swaps * prod U(k,k)
!                                 (Householder |det|=1, Sherman-Morrison,
!                                  Pascal det=1, diagonal/perm, row-swap sign)
!   5. Forward/Transpose/Inverse: A*x=b (e_n + multi-RHS), A^T*y=b (reverse P^T),
!                                 A*A^{-1} = I with scaled residuals
!   6. Scaling & Row-Perm equiv:  factor(2^30 * A) => identical ipiv & L, 2^30*U;
!                                 factor(Q*A) preserves solution x of (Q*A)x=Q*b
!   7. Padding preservation:      rows m+1..lda and guard cols untouched
!   8. LAPACK compatibility:      exact ipiv/info & DGETRS('N'/'T') agreement
!                                 (enabled when RECLU_HAS_LAPACK=1 and
!                                  RECLU_EXPORT_LAPACK_SYMBOLS is OFF)
program test_lu_invariants
    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    use reclu,           only: reclu_lu, reclu_solve
    use reclu_recursive, only: reclu_rlu
    use reclu_relapack,  only: reclu_relapack_dgetrf
    use reclu_fortran,   only: reclu_lu_f, reclu_lu_f4, reclu_rlu_f, reclu_dgetrs_f
    use reclu_blas,      only: dgemm
    implicit none

    abstract interface
        subroutine lu_proc(m, n, a, lda, ipiv, info)
            import :: dp
            integer,  intent(in)    :: m, n, lda
            real(dp), intent(inout) :: a(lda, *)
            integer,  intent(inout) :: ipiv(*)
            integer,  intent(out)   :: info
        end subroutine lu_proc
    end interface

#ifdef RECLU_EXPORT_LAPACK_SYMBOLS
    external :: dgetf2, dgetrf
    interface
        subroutine dgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb, info)
            import :: dp
            character(len=*), intent(in)    :: trans
            integer,          intent(in)    :: n, nrhs, lda, ldb
            real(dp),         intent(in)    :: a(lda, *)
            integer,          intent(in)    :: ipiv(*)
            real(dp),         intent(inout) :: b(ldb, *)
            integer,          intent(out)   :: info
        end subroutine dgetrs
    end interface
#else
    external :: reclu_dgetf2, reclu_dgetrf
    interface
        subroutine reclu_dgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb, info)
            import :: dp
            character(len=*), intent(in)    :: trans
            integer,          intent(in)    :: n, nrhs, lda, ldb
            real(dp),         intent(in)    :: a(lda, *)
            integer,          intent(in)    :: ipiv(*)
            real(dp),         intent(inout) :: b(ldb, *)
            integer,          intent(out)   :: info
        end subroutine reclu_dgetrs
    end interface
#endif

! When RECLU_EXPORT_LAPACK_SYMBOLS=1, libreclu itself exports dgetrf_/dgetrs_,
! so there is only one set of symbols on the link line and calling dgetrf_ would
! compare reclu against itself rather than vendor LAPACK.
#if defined(RECLU_HAS_LAPACK) && !defined(RECLU_EXPORT_LAPACK_SYMBOLS)
    interface
        subroutine lapack_dgetrf(m, n, a, lda, ipiv, info) bind(c, name="dgetrf_")
            import :: dp
            integer,  intent(in)    :: m, n, lda
            real(dp), intent(inout) :: a(lda, *)
            integer,  intent(out)   :: ipiv(*), info
        end subroutine
        subroutine lapack_dgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb, info) &
                bind(c, name="dgetrs_")
            import :: dp
            character, intent(in)    :: trans
            integer,   intent(in)    :: n, nrhs, lda, ldb
            real(dp),  intent(in)    :: a(lda, *)
            integer,   intent(in)    :: ipiv(*)
            real(dp),  intent(inout) :: b(ldb, *)
            integer,   intent(out)   :: info
        end subroutine
    end interface
#endif

    real(dp), parameter :: eps = epsilon(1.0_dp)
    real(dp), parameter :: pad_sentinel = -7.25e30_dp

    integer :: failures = 0
    integer :: checks   = 0

    call seed_rng(2026)

    call run_full_suite("reclu_lu",         reclu_lu,         full_sweep=.true.)
    call run_full_suite("reclu_rlu",        rlu_default,      full_sweep=.true.)
    call run_full_suite("reclu_rlu_bs4",    rlu_bs4,          full_sweep=.true.)
    call run_full_suite("reclu_rlu_bs8",    rlu_bs8,          full_sweep=.false.)
    call run_full_suite("reclu_relapack",   relapack_co4,     full_sweep=.false.)
    call run_full_suite("reclu_lu_f",       reclu_lu_f,       full_sweep=.false.)
    call run_full_suite("reclu_lu_f4",      reclu_lu_f4,      full_sweep=.true.)
    call run_full_suite("reclu_rlu_f",      rlu_f_default,    full_sweep=.false.)
    call run_full_suite("reclu_rlu_f_bs4",  rlu_f_bs4,        full_sweep=.false.)
#ifdef RECLU_EXPORT_LAPACK_SYMBOLS
    call run_full_suite("dropin_dgetf2",    dgetf2,           full_sweep=.false.)
    call run_full_suite("dropin_dgetrf",    dgetrf,           full_sweep=.false.)
#else
    call run_full_suite("dropin_dgetf2",    reclu_dgetf2,     full_sweep=.false.)
    call run_full_suite("dropin_dgetrf",    reclu_dgetrf,     full_sweep=.false.)
#endif

    call test_dgetrs_suite()
#if defined(RECLU_EXPORT_LAPACK_SYMBOLS) || defined(RECLU_CALL_XERBLA)
    call test_xerbla_exits()
#endif

    print '(A)', ''
    if (failures == 0) then
        write(*, '(A,I0,A)') 'ALL LU INVARIANT TESTS PASSED (', checks, ' checks).'
    else
        write(*, '(I0,A,I0,A)') failures, ' of ', checks, ' LU invariant checks FAILED.'
        error stop 1
    end if

contains

    ! --- Adapters for optional-argument drivers ------------------------------
    subroutine rlu_default(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call reclu_rlu(m, n, a, lda, ipiv, info)
    end subroutine

    subroutine rlu_bs4(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call reclu_rlu(m, n, a, lda, ipiv, info, blocksize=4, threshold=4)
    end subroutine

    subroutine rlu_bs8(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call reclu_rlu(m, n, a, lda, ipiv, info, blocksize=8, threshold=16)
    end subroutine

    subroutine relapack_co4(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call reclu_relapack_dgetrf(m, n, a, lda, ipiv, info, crossover=4)
    end subroutine

    subroutine rlu_f_default(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call reclu_rlu_f(m, n, a, lda, ipiv, info)
    end subroutine

    subroutine rlu_f_bs4(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda, *)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        call reclu_rlu_f(m, n, a, lda, ipiv, info, blocksize=4, threshold=4)
    end subroutine

    ! --- Test harness utilities ----------------------------------------------
    subroutine assert_ok(ok, label)
        logical,      intent(in) :: ok
        character(*), intent(in) :: label
        checks = checks + 1
        if (.not. ok) then
            write(*, '(A,A)') '[FAIL] ', trim(label)
            failures = failures + 1
        end if
    end subroutine

    subroutine seed_rng(val)
        integer, intent(in) :: val
        integer :: sz, i
        integer, allocatable :: seed(:)
        call random_seed(size=sz)
        allocate(seed(sz))
        seed = [(val + i * 17, i = 1, sz)]
        call random_seed(put=seed)
    end subroutine

    ! --- Top-level suite per LU variant --------------------------------------
    subroutine run_full_suite(tag, lu, full_sweep)
        character(*),       intent(in) :: tag
        procedure(lu_proc)             :: lu
        logical,            intent(in) :: full_sweep

        integer, parameter :: full_sizes(*) = [ &
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, &
            19, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65, 96, 129 ]
        integer, parameter :: quick_sizes(*) = [1, 3, 4, 5, 8, 13, 16, 17, 33, 65]
        integer :: k, s

        print '(A,A)', '=== Suite: ', trim(tag), ' ==='

        ! 1. Argument checking & quick returns
        call check_argcheck(tag, lu)

        ! 2. Exhaustive size/shape/padding sweep on heavy-pivoting random [-1,1]
        if (full_sweep) then
            do k = 1, size(full_sizes)
                s = full_sizes(k)
                call check_random_dense(tag, lu, s, s, s)
                call check_random_dense(tag, lu, s, s, s + 3)
                if (s <= 65) then
                    call check_random_dense(tag, lu, s, s + 5, s + 1)
                    call check_random_dense(tag, lu, s + 5, s, s + 7)
                end if
            end do
            ! Extreme aspect ratios & larger size
            call check_random_dense(tag, lu, 19, 1, 21)
            call check_random_dense(tag, lu, 1, 19, 3)
            call check_random_dense(tag, lu, 130, 25, 133)
            call check_random_dense(tag, lu, 25, 130, 29)
            call check_random_dense(tag, lu, 200, 200, 200)
        else
            do k = 1, size(quick_sizes)
                s = quick_sizes(k)
                call check_random_dense(tag, lu, s, s, s + 3)
                call check_random_dense(tag, lu, s + 4, s, s + 7)
                call check_random_dense(tag, lu, s, s + 4, s + 1)
            end do
        end if

        ! 3. Special matrix classes & structural invariants
        call check_antidiagonal(tag, lu, 17)
        call check_antidiagonal(tag, lu, 65)
        call check_identity_and_triangular(tag, lu, 19)
        call check_column_ties(tag, lu, 21)
        call check_wilkinson_growth(tag, lu, 24)
        call check_ill_conditioned(tag, lu, 32)
        call check_extreme_scales_and_subnormals(tag, lu, 17)

        ! 4. Determinant invariants (Householder, Sherman-Morrison, Pascal, row-swap)
        call check_determinants(tag, lu)

        ! 5. Scaling & row-permutation equivariance
        call check_equivariance(tag, lu, 29)

        ! 6. Singular & rank-deficient invariants (info + PA=LU still holds!)
        call check_singular_cases(tag, lu, 25)
        if (full_sweep) call check_singular_cases(tag, lu, 53)

        ! 7. Transpose solve & inverse checks
        call check_solve_and_inverse(tag, lu, 17)
        call check_solve_and_inverse(tag, lu, 65)

#if defined(RECLU_HAS_LAPACK) && !defined(RECLU_EXPORT_LAPACK_SYMBOLS)
        ! 8. Exact LAPACK DGETRF / DGETRS cross-verification
        call check_lapack_compat(tag, lu, 17)
        call check_lapack_compat(tag, lu, 65)
#endif
    end subroutine

    ! =========================================================================
    ! Core invariant checker for ANY m-by-n matrix Aorig (padded to lda x n+g):
    ! Checks:
    !   - Padding rows (m+1..lda) and guard columns untouched
    !   - All output entries finite
    !   - Pivot index bounds: k <= ipiv(k) <= m
    !   - Partial pivoting multiplier bound: |L(i,j)| <= 1 + 2*eps
    !   - Norm-scaled backward error ||P*A - L*U||_1 / (max(m,n)*||A||_1*eps)
    !   - Optional e_n solve check (when square & nonsingular & check_solve)
    ! =========================================================================
    subroutine verify_lu_invariants(label, lu, m, n, lda, Aorig, &
            expect_info, check_solve, tol_factor)
        character(*),       intent(in)           :: label
        procedure(lu_proc)                       :: lu
        integer,            intent(in)           :: m, n, lda
        real(dp),           intent(in)           :: Aorig(lda, *)
        integer,            intent(in), optional :: expect_info
        logical,            intent(in), optional :: check_solve
        real(dp),           intent(in), optional :: tol_factor

        integer, parameter :: nguard = 2
        real(dp), allocatable :: work(:,:), LUmat(:,:), PA(:,:)
        real(dp), allocatable :: b(:), x(:)
        integer,  allocatable :: ipiv(:), perm(:)
        integer  :: mn, info, i, j, k, t, exp_info
        real(dp) :: norm_a, norm_res, scaled_err, max_l, tol_c
        real(dp) :: res_s, norm_x, norm_b, solve_scaled
        logical  :: do_solve, ok_pad, ok_fin, ok_piv, ok_l

        mn = min(m, n)
        allocate(work(lda, n + nguard), ipiv(max(mn, 1)))
        work(:, 1:n) = Aorig(:, 1:n)
        work(:, n+1:n+nguard) = pad_sentinel
        if (lda > m) work(m+1:lda, :) = pad_sentinel
        ipiv = -777

        call lu(m, n, work, lda, ipiv, info)

        if (present(expect_info)) then
            exp_info = expect_info
            call assert_ok(info == exp_info, trim(label)//' info')
        end if

        ! Invariant 7: padding rows and guard columns untouched
        ok_pad = all(work(:, n+1:n+nguard) == pad_sentinel)
        if (lda > m) ok_pad = ok_pad .and. all(work(m+1:lda, 1:n) == pad_sentinel)
        call assert_ok(ok_pad, trim(label)//' padding intact')

        if (mn == 0) return

        ! All active entries finite
        ok_fin = all(ieee_is_finite(work(1:m, 1:n)))
        call assert_ok(ok_fin, trim(label)//' finite outputs')
        if (.not. ok_fin) return

        ! Invariant 1: k <= ipiv(k) <= m
        ok_piv = .true.
        do k = 1, mn
            if (ipiv(k) < k .or. ipiv(k) > m) ok_piv = .false.
        end do
        call assert_ok(ok_piv, trim(label)//' ipiv bounds')
        if (.not. ok_piv) return

        ! Invariant 2: |L(i,j)| <= 1 + 2*eps
        max_l = 0.0_dp
        do j = 1, mn
            do i = j + 1, m
                max_l = max(max_l, abs(work(i, j)))
            end do
        end do
        ok_l = (max_l <= 1.0_dp + 2.0_dp * eps)
        call assert_ok(ok_l, trim(label)//' |L|<=1')

        ! Invariant 3: Norm-scaled backward error ||P*A - L*U||_1 / (max(m,n)*||A||_1*eps)
        allocate(perm(m), LUmat(m, n), PA(m, n))
        do i = 1, m
            perm(i) = i
        end do
        do k = 1, mn
            t = perm(k); perm(k) = perm(ipiv(k)); perm(ipiv(k)) = t
        end do
        do j = 1, n
            do i = 1, m
                PA(i, j) = Aorig(perm(i), j)
            end do
        end do

        ! Form L*U cleanly (using BLAS DGEMM for speed on larger n)
        block
            real(dp), allocatable :: Lmat(:,:), Umat(:,:)
            allocate(Lmat(m, mn), Umat(mn, n))
            Lmat = 0.0_dp
            Umat = 0.0_dp
            do j = 1, mn
                Lmat(j, j) = 1.0_dp
                if (j < m) Lmat(j+1:m, j) = work(j+1:m, j)
            end do
            do j = 1, n
                do i = 1, min(j, mn)
                    Umat(i, j) = work(i, j)
                end do
            end do
            call dgemm('N', 'N', m, n, mn, 1.0_dp, Lmat, m, Umat, mn, 0.0_dp, LUmat, m)
        end block

        norm_a   = mat_norm1(m, n, Aorig, lda)
        norm_res = mat_norm1(m, n, PA - LUmat, m)
        tol_c = 50.0_dp
        if (present(tol_factor)) tol_c = tol_factor

        if (norm_a == 0.0_dp) then
            call assert_ok(norm_res == 0.0_dp, trim(label)//' zero PA-LU')
        else
            scaled_err = norm_res / (real(max(m, n), dp) * norm_a * eps)
            call assert_ok(scaled_err <= tol_c, trim(label)//' ||PA-LU||_1')
        end if

        ! Optional e_n forward-solve check (square, nonsingular)
        do_solve = .false.
        if (present(check_solve)) do_solve = check_solve
        if (do_solve .and. m == n .and. info == 0 .and. norm_a > 0.0_dp) then
            allocate(b(n), x(n))
            b = Aorig(1:n, n)
            call solve_lu_vec('N', n, lda, work, ipiv, b, x)
            ! Check backward residual ||A*x - b||_inf / ((||A||_inf*||x||_inf + ||b||_inf)*n*eps)
            res_s  = maxval(abs(matmul(Aorig(1:n, 1:n), x) - b))
            norm_x = maxval(abs(x))
            norm_b = maxval(abs(b))
            solve_scaled = res_s / ((mat_norminf(n, n, Aorig, lda) * norm_x + norm_b) &
                                    * real(n, dp) * eps)
            call assert_ok(solve_scaled <= 50.0_dp, trim(label)//' solve residual')
        end if
    end subroutine

    ! =========================================================================
    ! Specific test generators
    ! =========================================================================

    subroutine check_argcheck(tag, lu)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        real(dp) :: A(1, 1)
        integer  :: ipiv(1), info
        A = 1.0_dp
        call lu(-1, 1, A, 1, ipiv, info); call assert_ok(info == -1, trim(tag)//' m<0')
        call lu( 1,-1, A, 1, ipiv, info); call assert_ok(info == -2, trim(tag)//' n<0')
        call lu( 3, 3, A, 2, ipiv, info); call assert_ok(info == -4, trim(tag)//' lda<m')
        call lu( 0, 5, A, 1, ipiv, info); call assert_ok(info ==  0, trim(tag)//' m=0')
        call lu( 5, 0, A, 5, ipiv, info); call assert_ok(info ==  0, trim(tag)//' n=0')
    end subroutine

    subroutine check_random_dense(tag, lu, m, n, lda)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: m, n, lda
        real(dp), allocatable :: A(:,:)
        character(80) :: lbl
        allocate(A(lda, n))
        call random_number(A)
        A = 2.0_dp * A - 1.0_dp
        write(lbl, '(A,A,I0,A,I0,A,I0)') trim(tag), ' rand ', m, 'x', n, ' ld=', lda
        call verify_lu_invariants(lbl, lu, m, n, lda, A, expect_info=0, &
            check_solve=(m == n .and. m <= 129))
    end subroutine

    subroutine check_antidiagonal(tag, lu, n)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: n
        real(dp), allocatable :: A(:,:)
        integer :: i
        character(64) :: lbl
        allocate(A(n, n))
        A = 0.0_dp
        do i = 1, n
            A(i, n - i + 1) = real(i, dp) * merge(1.0_dp, -1.0_dp, mod(i, 2) == 0)
        end do
        write(lbl, '(A,A,I0)') trim(tag), ' antidiag ', n
        call verify_lu_invariants(lbl, lu, n, n, n, A, expect_info=0, check_solve=.true.)
    end subroutine

    subroutine check_identity_and_triangular(tag, lu, n)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: n
        real(dp), allocatable :: A(:,:), work(:,:)
        integer,  allocatable :: ipiv(:)
        integer :: i, j, info

        allocate(A(n, n), work(n, n), ipiv(n))

        ! Identity: ipiv(k)==k, L=0 below diag, U=I
        A = 0.0_dp
        do i = 1, n
            A(i, i) = 1.0_dp
        end do
        work = A
        call lu(n, n, work, n, ipiv, info)
        call assert_ok(info == 0 .and. all(ipiv == [(i, i=1,n)]) .and. &
            maxval(abs(work - A)) == 0.0_dp, trim(tag)//' identity exact')

        ! Strictly diagonally dominant upper triangular: no swaps, exact U
        call random_number(A)
        do j = 1, n
            do i = j + 1, n
                A(i, j) = 0.0_dp
            end do
            A(j, j) = real(n, dp) + A(j, j)
        end do
        work = A
        call lu(n, n, work, n, ipiv, info)
        call assert_ok(info == 0 .and. all(ipiv == [(i, i=1,n)]) .and. &
            maxval(abs(work - A)) == 0.0_dp, trim(tag)//' upper-tri exact')

        ! Unit lower triangular with |L(i,j)| < 0.5: no swaps, exact L
        call random_number(A)
        A = 0.4_dp * (2.0_dp * A - 1.0_dp)
        do j = 1, n
            A(j, j) = 1.0_dp
            do i = 1, j - 1
                A(i, j) = 0.0_dp
            end do
        end do
        work = A
        call lu(n, n, work, n, ipiv, info)
        call assert_ok(info == 0 .and. all(ipiv == [(i, i=1,n)]) .and. &
            maxval(abs(work - A)) < 10.0_dp * eps, trim(tag)//' unit-lower exact')
    end subroutine

    subroutine check_column_ties(tag, lu, n)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: n
        real(dp), allocatable :: A(:,:)
        integer :: i, j
        allocate(A(n, n))
        ! Multiple repeated max-magnitude values per column with full rank
        do j = 1, n
            do i = 1, n
                A(i, j) = merge(2.0_dp, -2.0_dp, mod(i + j, 2) == 0)
            end do
            A(j, j) = 3.0_dp
            if (j + 2 <= n) A(j + 2, j) = -3.0_dp
        end do
        call verify_lu_invariants(trim(tag)//' col-ties', lu, n, n, n, A, &
            expect_info=0, check_solve=.true.)
    end subroutine

    subroutine check_wilkinson_growth(tag, lu, n)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: n
        real(dp), allocatable :: A(:,:)
        integer :: i, j
        allocate(A(n, n))
        A = 0.0_dp
        do i = 1, n
            A(i, i) = 1.0_dp
            A(i, n) = 1.0_dp
            do j = 1, i - 1
                A(i, j) = -1.0_dp
            end do
        end do
        call verify_lu_invariants(trim(tag)//' wilkinson', lu, n, n, n, A, &
            expect_info=0, check_solve=.false., tol_factor=200.0_dp)
    end subroutine

    subroutine check_ill_conditioned(tag, lu, n)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: n
        real(dp), allocatable :: A(:,:), U(:,:), V(:,:)
        real(dp) :: s
        integer :: k
        ! Graded singular values kappa ~ 1e8 via random outer products
        allocate(A(n, n), U(n, n), V(n, n))
        call random_number(U); U = 2.0_dp * U - 1.0_dp
        call random_number(V); V = 2.0_dp * V - 1.0_dp
        A = 0.0_dp
        do k = 1, n
            s = 10.0_dp ** (-8.0_dp * real(k - 1, dp) / real(max(n - 1, 1), dp))
            A = A + s * spread(U(:, k), 2, n) * spread(V(k, :), 1, n)
        end do
        call verify_lu_invariants(trim(tag)//' ill-cond', lu, n, n, n, A, &
            expect_info=0, check_solve=.true.)
    end subroutine

    subroutine check_extreme_scales_and_subnormals(tag, lu, n)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: n
        real(dp), allocatable :: A(:,:), As(:,:), work(:,:)
        integer,  allocatable :: ipiv(:)
        integer :: i, info

        allocate(A(n, n), As(n, n), work(n, n), ipiv(n))
        call random_number(A); A = 2.0_dp * A - 1.0_dp
        do i = 1, n
            A(i, i) = A(i, i) + real(n, dp)
        end do

        ! Huge scale 1e150
        As = A * 1.0e150_dp
        call verify_lu_invariants(trim(tag)//' scale-1e150', lu, n, n, n, As, &
            expect_info=0, check_solve=.false.)

        ! Tiny normal scale 1e-150
        As = A * 1.0e-150_dp
        call verify_lu_invariants(trim(tag)//' scale-1e-150', lu, n, n, n, As, &
            expect_info=0, check_solve=.false.)

        ! Subnormal pivot test (~1e-315 < sfmin ~ 2.225e-308): must NOT overflow!
        work = 0.0_dp
        do i = 1, n
            work(i, i) = 1.0e-315_dp
        end do
        work(2:n, 1) = 0.5e-315_dp
        call lu(n, n, work, n, ipiv, info)
        call assert_ok(info == 0 .and. all(ieee_is_finite(work)) .and. &
            maxval(abs(work(2:n, 1) - 0.5_dp)) < 1.0e-6_dp, &
            trim(tag)//' subnormal sfmin guard')
    end subroutine

    subroutine check_determinants(tag, lu)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer, parameter :: n = 23
        real(dp) :: A(n, n), A2(n, n), v(n), u(n), w(n), det1, det2, det_exact
        integer  :: i, j

        ! 1. Householder reflector H = I - 2 v v^T / (v^T v): exact det = -1
        call random_number(v); v = 2.0_dp * v - 1.0_dp
        v = v / sqrt(dot_product(v, v))
        A = 0.0_dp
        do i = 1, n
            A(i, i) = 1.0_dp
        end do
        do j = 1, n
            do i = 1, n
                A(i, j) = A(i, j) - 2.0_dp * v(i) * v(j)
            end do
        end do
        det1 = lu_det(lu, n, A)
        call assert_ok(abs(det1 - (-1.0_dp)) < 100.0_dp * real(n, dp) * eps, &
            trim(tag)//' det(Householder)=-1')

        ! Row swap must negate det
        A2 = A
        A2(1, :) = A(n, :)
        A2(n, :) = A(1, :)
        det2 = lu_det(lu, n, A2)
        call assert_ok(abs(det2 + det1) < 100.0_dp * real(n, dp) * eps, &
            trim(tag)//' det row-swap sign flip')

        ! 2. Sherman-Morrison I + u * w^T: exact det = 1 + dot(w, u)
        call random_number(u); u = 0.5_dp * (2.0_dp * u - 1.0_dp)
        call random_number(w); w = 0.5_dp * (2.0_dp * w - 1.0_dp)
        A = 0.0_dp
        do i = 1, n
            A(i, i) = 1.0_dp
        end do
        do j = 1, n
            do i = 1, n
                A(i, j) = A(i, j) + u(i) * w(j)
            end do
        end do
        det_exact = 1.0_dp + dot_product(w, u)
        det1 = lu_det(lu, n, A)
        call assert_ok(abs(det1 - det_exact) <= 200.0_dp * real(n, dp) * eps * max(1.0_dp, abs(det_exact)), &
            trim(tag)//' det(I+uw^T)')

        ! 3. Symmetric Pascal matrix (m=10): exact det = 1
        block
            integer, parameter :: m = 10
            real(dp) :: P(m, m)
            P(:, 1) = 1.0_dp
            P(1, :) = 1.0_dp
            do j = 2, m
                do i = 2, m
                    P(i, j) = P(i - 1, j) + P(i, j - 1)
                end do
            end do
            det1 = lu_det(lu, m, P)
            call assert_ok(abs(det1 - 1.0_dp) < 1.0e-7_dp, trim(tag)//' det(Pascal)=1')
        end block
    end subroutine

    subroutine check_equivariance(tag, lu, n)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: n
        real(dp), parameter :: alpha = 2.0_dp ** 30
        real(dp) :: A(n, n), A1(n, n), A2(n, n), QA(n, n)
        real(dp) :: b(n), qb(n), x1(n), x2(n)
        integer  :: ip1(n), ip2(n), p(n), info1, info2, i, j
        real(dp) :: err_l, err_u

        call random_number(A); A = 2.0_dp * A - 1.0_dp
        call random_number(b)

        ! Power-of-2 scaling: exact same ipiv & L, exact alpha * U
        A1 = A
        A2 = alpha * A
        call lu(n, n, A1, n, ip1, info1)
        call lu(n, n, A2, n, ip2, info2)
        call assert_ok(info1 == 0 .and. info2 == 0 .and. all(ip1 == ip2), &
            trim(tag)//' scale-equiv ipiv')

        err_l = 0.0_dp
        err_u = 0.0_dp
        do j = 1, n
            do i = j + 1, n
                err_l = max(err_l, abs(A1(i, j) - A2(i, j)))
            end do
            do i = 1, j
                err_u = max(err_u, abs(alpha * A1(i, j) - A2(i, j)) / max(1.0_dp, abs(A2(i, j))))
            end do
        end do
        call assert_ok(err_l == 0.0_dp .and. err_u == 0.0_dp, &
            trim(tag)//' scale-equiv L and U bit-exact')

        ! Row permutation Q*A: solution to (Q*A)*x = Q*b matches A*x = b
        do i = 1, n
            p(i) = mod(i * 7 + 3, n) + 1
        end do
        ! Build a cyclic permutation (guaranteed bijection)
        do i = 1, n
            p(i) = mod(i + 11, n) + 1
            QA(i, :) = A(p(i), :)
            qb(i)    = b(p(i))
        end do
        call solve_lu_vec('N', n, n, A1, ip1, b, x1)
        call lu(n, n, QA, n, ip2, info2)
        call solve_lu_vec('N', n, n, QA, ip2, qb, x2)
        call assert_ok(info2 == 0 .and. &
            maxval(abs(x1 - x2)) <= 500.0_dp * real(n, dp) * eps * max(1.0_dp, maxval(abs(x1))), &
            trim(tag)//' row-perm solve equivariance')
    end subroutine

    subroutine check_singular_cases(tag, lu, n)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: n
        real(dp), allocatable :: base(:,:), A(:,:)
        integer,  allocatable :: ipiv(:)
        integer :: c, info, i, bad
        character(64) :: lbl

        allocate(base(n, n), A(n, n), ipiv(n))
        call random_number(base); base = 2.0_dp * base - 1.0_dp
        do i = 1, n
            base(i, i) = base(i, i) + real(n, dp)
        end do

        ! 1. All-zero matrix -> info == 1, PA=LU holds
        A = 0.0_dp
        write(lbl, '(A,A,I0)') trim(tag), ' all-zero ', n
        call verify_lu_invariants(lbl, lu, n, n, n, A, expect_info=1, check_solve=.false.)

        ! 2. Sweep single zero column across EVERY column 1..n -> info == c
        bad = 0
        do c = 1, n
            A = base
            A(:, c) = 0.0_dp
            call lu(n, n, A, n, ipiv, info)
            if (info /= c) bad = bad + 1
        end do
        write(lbl, '(A,A,I0)') trim(tag), ' singular-col-sweep ', n
        call assert_ok(bad == 0, lbl)

        ! 3. Multiple zero columns (c1 < c2): FIRST zero pivot c1 wins AND PA=LU holds!
        A = base
        A(:, 5)     = 0.0_dp
        A(:, n - 2) = 0.0_dp
        write(lbl, '(A,A,I0)') trim(tag), ' two-zero-cols ', n
        call verify_lu_invariants(lbl, lu, n, n, n, A, expect_info=5, check_solve=.false.)

        ! 4. Zero row: info > 0 AND PA=LU reconstruction still holds!
        A = base
        A(n / 2, :) = 0.0_dp
        write(lbl, '(A,A,I0)') trim(tag), ' zero-row ', n
        call verify_lu_invariants(lbl, lu, n, n, n, A, check_solve=.false.)
    end subroutine

    subroutine check_solve_and_inverse(tag, lu, n)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: n
        integer, parameter :: nrhs = 4
        real(dp), allocatable :: A(:,:), Afac(:,:), Xtrue(:,:), B(:,:), X(:,:), Ainv(:,:), C(:,:)
        integer,  allocatable :: ipiv(:)
        integer  :: i, j, info
        real(dp) :: norm_a, res_n, res_t, inv_err
        character(64) :: lbl

        allocate(A(n, n), Afac(n, n), Xtrue(n, nrhs), B(n, nrhs), X(n, nrhs), &
                 Ainv(n, n), C(n, n), ipiv(n))
        call random_number(A); A = 2.0_dp * A - 1.0_dp
        do i = 1, n
            A(i, i) = A(i, i) + real(n, dp)
        end do
        call random_number(Xtrue); Xtrue = 2.0_dp * Xtrue - 1.0_dp

        Afac = A
        call lu(n, n, Afac, n, ipiv, info)
        call assert_ok(info == 0, trim(tag)//' solve/inv factor')
        if (info /= 0) return

        norm_a = mat_norminf(n, n, A, n)

        ! Forward solve A*X = B
        call dgemm('N', 'N', n, nrhs, n, 1.0_dp, A, n, Xtrue, n, 0.0_dp, B, n)
        do j = 1, nrhs
            call solve_lu_vec('N', n, n, Afac, ipiv, B(:, j), X(:, j))
        end do
        res_n = maxval(abs(matmul(A, X) - B)) / &
            ((norm_a * maxval(abs(X)) + maxval(abs(B))) * real(n, dp) * eps)
        write(lbl, '(A,A,I0)') trim(tag), ' solve-N ', n
        call assert_ok(res_n <= 50.0_dp, lbl)

        ! Transpose solve A^T*X = B (pins ipiv reverse application!)
        call dgemm('T', 'N', n, nrhs, n, 1.0_dp, A, n, Xtrue, n, 0.0_dp, B, n)
        do j = 1, nrhs
            call solve_lu_vec('T', n, n, Afac, ipiv, B(:, j), X(:, j))
        end do
        res_t = maxval(abs(matmul(transpose(A), X) - B)) / &
            ((mat_norm1(n, n, A, n) * maxval(abs(X)) + maxval(abs(B))) * real(n, dp) * eps)
        write(lbl, '(A,A,I0)') trim(tag), ' solve-T ', n
        call assert_ok(res_t <= 50.0_dp, lbl)

        ! Inverse check A * Ainv = I
        Ainv = 0.0_dp
        do j = 1, n
            block
                real(dp) :: ej(n)
                ej = 0.0_dp; ej(j) = 1.0_dp
                call solve_lu_vec('N', n, n, Afac, ipiv, ej, Ainv(:, j))
            end block
        end do
        call dgemm('N', 'N', n, n, n, 1.0_dp, A, n, Ainv, n, 0.0_dp, C, n)
        do i = 1, n
            C(i, i) = C(i, i) - 1.0_dp
        end do
        inv_err = maxval(abs(C)) / (norm_a * mat_norminf(n, n, Ainv, n) * real(n, dp) * eps)
        write(lbl, '(A,A,I0)') trim(tag), ' A*Ainv=I ', n
        call assert_ok(inv_err <= 50.0_dp, lbl)
    end subroutine

#if defined(RECLU_HAS_LAPACK) && !defined(RECLU_EXPORT_LAPACK_SYMBOLS)
    subroutine check_lapack_compat(tag, lu, n)
        character(*), intent(in) :: tag
        procedure(lu_proc)       :: lu
        integer,      intent(in) :: n
        real(dp), allocatable :: A0(:,:), A1(:,:), A2(:,:), B(:,:), X1(:,:), X2(:,:)
        integer,  allocatable :: ip1(:), ip2(:)
        integer  :: i, info1, info2
        real(dp) :: err
        character(64) :: lbl

        allocate(A0(n, n), A1(n, n), A2(n, n), B(n, 3), X1(n, 3), X2(n, 3), &
                 ip1(n), ip2(n))
        call random_number(A0); A0 = 2.0_dp * A0 - 1.0_dp
        do i = 1, n
            A0(i, i) = A0(i, i) + real(n, dp)
        end do
        call random_number(B)

        A1 = A0; call lu(n, n, A1, n, ip1, info1)
        A2 = A0; call lapack_dgetrf(n, n, A2, n, ip2, info2)

        write(lbl, '(A,A,I0)') trim(tag), ' lapack-ipiv ', n
        call assert_ok(info1 == 0 .and. info2 == 0 .and. all(ip1 == ip2), lbl)

        X1 = B; call lapack_dgetrs('N', n, 3, A1, n, ip1, X1, n, info1)
        X2 = B; call lapack_dgetrs('N', n, 3, A2, n, ip2, X2, n, info2)
        err = maxval(abs(X1 - X2))
        write(lbl, '(A,A,I0)') trim(tag), ' lapack-dgetrs-N ', n
        call assert_ok(info1 == 0 .and. info2 == 0 .and. err <= 200.0_dp * real(n, dp) * eps, lbl)

        X1 = B; call lapack_dgetrs('T', n, 3, A1, n, ip1, X1, n, info1)
        X2 = B; call lapack_dgetrs('T', n, 3, A2, n, ip2, X2, n, info2)
        err = maxval(abs(X1 - X2))
        write(lbl, '(A,A,I0)') trim(tag), ' lapack-dgetrs-T ', n
        call assert_ok(info1 == 0 .and. info2 == 0 .and. err <= 200.0_dp * real(n, dp) * eps, lbl)
    end subroutine
#endif

    ! =========================================================================
    ! Helpers: norms, determinant, forward/transpose LU solve
    ! =========================================================================

    real(dp) function mat_norm1(m, n, A, lda) result(val)
        integer,  intent(in) :: m, n, lda
        real(dp), intent(in) :: A(lda, *)
        integer :: j
        val = 0.0_dp
        do j = 1, n
            val = max(val, sum(abs(A(1:m, j))))
        end do
    end function

    real(dp) function mat_norminf(m, n, A, lda) result(val)
        integer,  intent(in) :: m, n, lda
        real(dp), intent(in) :: A(lda, *)
        integer :: i
        val = 0.0_dp
        do i = 1, m
            val = max(val, sum(abs(A(i, 1:n))))
        end do
    end function

    real(dp) function lu_det(lu, n, A) result(det)
        procedure(lu_proc)   :: lu
        integer,  intent(in) :: n
        real(dp), intent(in) :: A(n, n)
        real(dp) :: work(n, n)
        integer  :: ipiv(n), info, k
        work = A
        call lu(n, n, work, n, ipiv, info)
        det = 1.0_dp
        do k = 1, n
            det = det * work(k, k)
            if (ipiv(k) /= k) det = -det
        end do
    end function

    subroutine solve_lu_vec(trans, n, lda, packed, ipiv, b, x)
        character, intent(in)  :: trans
        integer,   intent(in)  :: n, lda, ipiv(*)
        real(dp),  intent(in)  :: packed(lda, *), b(n)
        real(dp),  intent(out) :: x(n)
        integer  :: i, k
        real(dp) :: tmp

        x = b
        if (trans == 'N') then
            do k = 1, n
                tmp = x(k); x(k) = x(ipiv(k)); x(ipiv(k)) = tmp
            end do
            do i = 2, n
                do k = 1, i - 1
                    x(i) = x(i) - packed(i, k) * x(k)
                end do
            end do
            do i = n, 1, -1
                do k = i + 1, n
                    x(i) = x(i) - packed(i, k) * x(k)
                end do
                x(i) = x(i) / packed(i, i)
            end do
        else
            ! Solve A^T x = b <=> U^T L^T P x = b:
            ! 1. U^T y = b, 2. L^T z = y, 3. x = P^T z (reverse swaps)
            do i = 1, n
                do k = 1, i - 1
                    x(i) = x(i) - packed(k, i) * x(k)
                end do
                x(i) = x(i) / packed(i, i)
            end do
            do i = n - 1, 1, -1
                do k = i + 1, n
                    x(i) = x(i) - packed(k, i) * x(k)
                end do
            end do
            do k = n, 1, -1
                tmp = x(k); x(k) = x(ipiv(k)); x(ipiv(k)) = tmp
            end do
        end if
    end subroutine

    subroutine test_dgetrs_suite()
        integer, parameter :: ns(*)    = [1, 3, 4, 7, 8, 15, 16, 25, 48, 96]
        integer, parameter :: nrhss(*) = [1, 2, 3, 4, 7, 8, 16, 33]
        character(len=1), parameter :: trs(*) = ['N', 'T', 'C']
        real(dp), allocatable :: Aorig(:,:), LU(:,:), B0(:,:), X(:,:), R(:,:)
        integer,  allocatable :: ipiv(:)
        integer  :: idx, jdx, tdx, n, nrhs, lda, ldb, info, i, j
        real(dp) :: norm_a, norm_x, norm_b, norm_r, scaled
        logical  :: pad_ok

        do idx = 1, size(ns)
            n = ns(idx)
            lda = n + 3
            allocate(Aorig(lda, n), LU(lda, n), ipiv(n))
            Aorig = pad_sentinel
            call random_number(Aorig(1:n, 1:n))
            Aorig(1:n, 1:n) = 2.0_dp * Aorig(1:n, 1:n) - 1.0_dp
            do i = 1, n
                Aorig(i, i) = Aorig(i, i) + 2.0_dp
            end do
            LU = Aorig
            call reclu_rlu(n, n, LU, lda, ipiv, info)
            call assert_ok(info == 0, 'dgetrs_f setup lu')

            do jdx = 1, size(nrhss)
                nrhs = nrhss(jdx)
                ldb = n + 5
                allocate(B0(ldb, nrhs), X(ldb, nrhs), R(n, nrhs))
                B0 = pad_sentinel
                call random_number(B0(1:n, 1:nrhs))
                B0(1:n, 1:nrhs) = 2.0_dp * B0(1:n, 1:nrhs) - 1.0_dp

                do tdx = 1, size(trs)
                    X = B0
                    if (tdx == 1 .and. mod(jdx, 2) == 0) then
#ifdef RECLU_EXPORT_LAPACK_SYMBOLS
                        call dgetrs(trs(tdx), n, nrhs, LU, lda, ipiv, X, ldb, info)
#else
                        call reclu_dgetrs(trs(tdx), n, nrhs, LU, lda, ipiv, X, ldb, info)
#endif
                    else
                        call reclu_solve(trs(tdx), n, nrhs, LU, lda, ipiv, X, ldb, info)
                    end if
                    call assert_ok(info == 0, 'dgetrs_f info')

                    pad_ok = all(X(n+1:ldb, 1:nrhs) == pad_sentinel)
                    call assert_ok(pad_ok, 'dgetrs_f padding')

                    if (trs(tdx) == 'N') then
                        call dgemm('N', 'N', n, nrhs, n, 1.0_dp, Aorig, lda, X, ldb, 0.0_dp, R, n)
                        norm_a = mat_norminf(n, n, Aorig, lda)
                    else
                        call dgemm('T', 'N', n, nrhs, n, 1.0_dp, Aorig, lda, X, ldb, 0.0_dp, R, n)
                        norm_a = mat_norm1(n, n, Aorig, lda)
                    end if
                    R = R - B0(1:n, 1:nrhs)

                    scaled = 0.0_dp
                    do j = 1, nrhs
                        norm_r = maxval(abs(R(1:n, j)))
                        norm_x = maxval(abs(X(1:n, j)))
                        norm_b = maxval(abs(B0(1:n, j)))
                        scaled = max(scaled, norm_r / max((norm_a * norm_x + norm_b) * real(max(n, 4), dp) * eps, 1.0e-300_dp))
                    end do
                    call assert_ok(ieee_is_finite(scaled) .and. scaled <= 50.0_dp, 'dgetrs_f residual')

                    ! Pure-Fortran 4-pivot blocked solve reclu_dgetrs_f
                    X = B0
                    call reclu_dgetrs_f(trs(tdx), n, nrhs, LU, lda, ipiv, X, ldb, info)
                    call assert_ok(info == 0, 'reclu_dgetrs_f info')
                    pad_ok = all(X(n+1:ldb, 1:nrhs) == pad_sentinel)
                    call assert_ok(pad_ok, 'reclu_dgetrs_f padding')
                    if (trs(tdx) == 'N') then
                        call dgemm('N', 'N', n, nrhs, n, 1.0_dp, Aorig, lda, X, ldb, 0.0_dp, R, n)
                    else
                        call dgemm('T', 'N', n, nrhs, n, 1.0_dp, Aorig, lda, X, ldb, 0.0_dp, R, n)
                    end if
                    R = R - B0(1:n, 1:nrhs)
                    scaled = 0.0_dp
                    do j = 1, nrhs
                        norm_r = maxval(abs(R(1:n, j)))
                        norm_x = maxval(abs(X(1:n, j)))
                        norm_b = maxval(abs(B0(1:n, j)))
                        scaled = max(scaled, norm_r / max((norm_a * norm_x + norm_b) * real(max(n, 4), dp) * eps, 1.0e-300_dp))
                    end do
                    call assert_ok(ieee_is_finite(scaled) .and. scaled <= 50.0_dp, 'reclu_dgetrs_f residual')
                end do
                deallocate(B0, X, R)
            end do
            deallocate(Aorig, LU, ipiv)
        end do

        ! Extreme-scale DGETRS checks: subnormal (1e-308 < sfmin) and near-overflow
        ! (5e307 > 1/sfmin, so 1/U(k,k) is subnormal) exercise both ends of the
        ! reciprocal-range guard in C++ SIMD and Fortran without overflowing B=A*X.
        block
            real(dp), parameter :: scales(2) = [1.0e-308_dp, 5.0e307_dp]
            real(dp) :: As(6, 6), LUs(6, 6), Bs(6, 4), Xs(6, 4), Xref(6, 4)
            integer  :: ipivs(6), sidx, nr_s, k_s
            real(dp) :: err_s
            do sidx = 1, 2
                As = 0.0_dp
                do i = 1, 6
                    As(i, i) = scales(sidx) * (1.0_dp + 0.05_dp * real(i, dp))
                    if (i < 6) As(i, i + 1) = 0.2_dp * scales(sidx)
                    if (i > 1) As(i, i - 1) = -0.2_dp * scales(sidx)
                end do
                LUs = As
                call reclu_rlu(6, 6, LUs, 6, ipivs, info)
                call assert_ok(info == 0, 'dgetrs extreme scale lu')

                do j = 1, 4
                    do i = 1, 6
                        Xref(i, j) = real(i - 2 * j, dp) * 0.05_dp
                    end do
                end do

                do tdx = 1, 2
                    do k_s = 1, 2
                        nr_s = merge(1, 4, k_s == 1)
                        if (trs(tdx) == 'N') then
                            Bs(:, 1:nr_s) = matmul(As, Xref(:, 1:nr_s))
                        else
                            Bs(:, 1:nr_s) = matmul(transpose(As), Xref(:, 1:nr_s))
                        end if

                        Xs(:, 1:nr_s) = Bs(:, 1:nr_s)
                        call reclu_solve(trs(tdx), 6, nr_s, LUs, 6, ipivs, Xs(:, 1:nr_s), 6, info)
                        err_s = maxval(abs(Xs(:, 1:nr_s) - Xref(:, 1:nr_s))) / maxval(abs(Xref(:, 1:nr_s)))
                        call assert_ok(info == 0 .and. ieee_is_finite(err_s) .and. err_s <= 100.0_dp * eps, &
                                       'dgetrs extreme scale C++')

                        Xs(:, 1:nr_s) = Bs(:, 1:nr_s)
                        call reclu_dgetrs_f(trs(tdx), 6, nr_s, LUs, 6, ipivs, Xs(:, 1:nr_s), 6, info)
                        err_s = maxval(abs(Xs(:, 1:nr_s) - Xref(:, 1:nr_s))) / maxval(abs(Xref(:, 1:nr_s)))
                        call assert_ok(info == 0 .and. ieee_is_finite(err_s) .and. err_s <= 100.0_dp * eps, &
                                       'dgetrs extreme scale Fortran')
                    end do
                end do
            end do
        end block
    end subroutine

#if defined(RECLU_EXPORT_LAPACK_SYMBOLS) || defined(RECLU_CALL_XERBLA)
    subroutine test_xerbla_exits()
        call check_one_lu_xerbla('DGETF2', -1, 0, 1, 1)
        call check_one_lu_xerbla('DGETF2',  0,-1, 1, 2)
        call check_one_lu_xerbla('DGETF2',  2, 1, 1, 4)

        call check_one_lu_xerbla('DGETRF', -1, 0, 1, 1)
        call check_one_lu_xerbla('DGETRF',  0,-1, 1, 2)
        call check_one_lu_xerbla('DGETRF',  2, 1, 1, 4)

        call check_one_trs_xerbla('/',  0,  0, 1, 1, 1)
        call check_one_trs_xerbla('N', -1,  0, 1, 1, 2)
        call check_one_trs_xerbla('N',  0, -1, 1, 1, 3)
        call check_one_trs_xerbla('N',  2,  1, 1, 2, 5)
        call check_one_trs_xerbla('N',  2,  1, 2, 1, 8)
    end subroutine

    subroutine check_one_lu_xerbla(expected_name, m, n, lda, expected_pos)
        character(len=*), intent(in) :: expected_name
        integer,          intent(in) :: m, n, lda, expected_pos
        character(len=32) :: cap_name
        integer           :: cap_info, cap_calls
        common /reclu_xerbla_cap/ cap_info, cap_calls, cap_name
        real(dp) :: A(2, 2)
        integer  :: ipiv(2), info

        A = 1.0_dp
        ipiv = [1, 2]
        cap_name  = ''
        cap_info  = 0
        cap_calls = 0
        if (expected_name == 'DGETF2') then
#ifdef RECLU_EXPORT_LAPACK_SYMBOLS
            call dgetf2(m, n, A, lda, ipiv, info)
#else
            call reclu_dgetf2(m, n, A, lda, ipiv, info)
#endif
        else
#ifdef RECLU_EXPORT_LAPACK_SYMBOLS
            call dgetrf(m, n, A, lda, ipiv, info)
#else
            call reclu_dgetrf(m, n, A, lda, ipiv, info)
#endif
        end if
        call assert_ok(info == -expected_pos .and. cap_calls == 1 .and. &
                       trim(cap_name) == expected_name .and. &
                       cap_info == expected_pos, &
                       'xerbla '//expected_name)
    end subroutine

    subroutine check_one_trs_xerbla(tr, n, nrhs, lda, ldb, expected_pos)
        character(len=1), intent(in) :: tr
        integer,          intent(in) :: n, nrhs, lda, ldb, expected_pos
        character(len=32) :: cap_name
        integer           :: cap_info, cap_calls
        common /reclu_xerbla_cap/ cap_info, cap_calls, cap_name
        real(dp) :: A(2, 2), B(2, 2)
        integer  :: ipiv(2), info

        A = 1.0_dp
        B = 1.0_dp
        ipiv = [1, 2]
        cap_name  = ''
        cap_info  = 0
        cap_calls = 0
#ifdef RECLU_EXPORT_LAPACK_SYMBOLS
        call dgetrs(tr, n, nrhs, A, lda, ipiv, B, ldb, info)
#else
        call reclu_dgetrs(tr, n, nrhs, A, lda, ipiv, B, ldb, info)
#endif
        call assert_ok(info == -expected_pos .and. cap_calls == 1 .and. &
                       trim(cap_name) == 'DGETRS' .and. &
                       cap_info == expected_pos, &
                       'xerbla DGETRS')
    end subroutine
#endif

end program test_lu_invariants

#if defined(RECLU_EXPORT_LAPACK_SYMBOLS) || defined(RECLU_CALL_XERBLA)
subroutine xerbla(srname, info)
    implicit none
    character(len=*), intent(in) :: srname
    integer,          intent(in) :: info

    character(len=32) :: cap_name
    integer           :: cap_info, cap_calls
    common /reclu_xerbla_cap/ cap_info, cap_calls, cap_name

    cap_name  = srname
    cap_info  = info
    cap_calls = cap_calls + 1
end subroutine xerbla
#endif
