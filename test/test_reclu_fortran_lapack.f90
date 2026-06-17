! Extended Fortran tests: compare my_dgetrf against LAPACK's dgetrf, then
! verify factorization quality through DGETRS (solve phase).
!
! Three test groups:
!   1. my_dgetrf vs dgetrf  -- same pivots and factored matrix elements.
!   2. Inverse via DGETRS   -- A * A^{-1} ≈ I.
!   3. Known-solution       -- build B = A*X from a known X, recover X.
!
! Requires linking against LAPACK (which pulls in BLAS as well).
program test_reclu_fortran_lapack

    use, intrinsic :: iso_fortran_env, only: dp => real64
    implicit none

    ! Explicit interfaces for the external routines used below.
    ! Host association makes these visible to all internal subprograms.
    interface
        subroutine my_dgetrf(m, n, a, lda, ipiv, info)
            use, intrinsic :: iso_fortran_env, only: dp => real64
            integer,  intent(in)    :: m, n, lda
            real(dp), intent(inout) :: a(lda,*)
            integer,  intent(out)   :: ipiv(*)
            integer,  intent(out)   :: info
        end subroutine

        subroutine dgetrf(m, n, a, lda, ipiv, info)
            use, intrinsic :: iso_fortran_env, only: dp => real64
            integer,  intent(in)    :: m, n, lda
            real(dp), intent(inout) :: a(lda,*)
            integer,  intent(out)   :: ipiv(*)
            integer,  intent(out)   :: info
        end subroutine

        subroutine dgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb, info)
            use, intrinsic :: iso_fortran_env, only: dp => real64
            character, intent(in)    :: trans
            integer,   intent(in)    :: n, nrhs, lda, ldb
            real(dp),  intent(in)    :: a(lda,*)
            integer,   intent(in)    :: ipiv(*)
            real(dp),  intent(inout) :: b(ldb,*)
            integer,   intent(out)   :: info
        end subroutine

        subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
            use, intrinsic :: iso_fortran_env, only: dp => real64
            character, intent(in)    :: transa, transb
            integer,   intent(in)    :: m, n, k, lda, ldb, ldc
            real(dp),  intent(in)    :: alpha, beta
            real(dp),  intent(in)    :: a(lda,*), b(ldb,*)
            real(dp),  intent(inout) :: c(ldc,*)
        end subroutine
    end interface

    integer :: failures = 0

    call seed_rng(42)
    call test_vs_lapack()
    call test_inverse()
    call test_known_solution()

    if (failures == 0) then
        print '(A)', ''
        print '(A)', 'All tests passed.'
    else
        print '(A)', ''
        print '(I0,A)', failures, ' test(s) FAILED.'
        error stop 1
    end if

contains

    subroutine check(ok, name)
        logical,      intent(in) :: ok
        character(*), intent(in) :: name
        if (ok) then
            print '(A,A)', '[PASS] ', name
        else
            print '(A,A)', '[FAIL] ', name
            failures = failures + 1
        end if
    end subroutine

    ! Fix the RNG seed for reproducible matrices across runs.
    subroutine seed_rng(val)
        integer, intent(in) :: val
        integer :: sz, i
        integer, allocatable :: seed(:)
        call random_seed(size=sz)
        allocate(seed(sz))
        seed = [(val + i*7, i = 1, sz)]
        call random_seed(put=seed)
    end subroutine

    ! Uniform [0,1) entries with A(i,i) += min(m,n) added to the diagonal to
    ! guarantee non-singularity and keep the condition number moderate.
    subroutine random_nonsingular(A)
        real(dp), intent(out) :: A(:,:)
        integer :: i, n
        call random_number(A)
        n = min(size(A,1), size(A,2))
        do i = 1, n
            A(i,i) = A(i,i) + n
        end do
    end subroutine

    ! Hilbert matrix H(i,j) = 1/(i+j-1): deterministic, well-known.
    subroutine hilbert(A)
        real(dp), intent(out) :: A(:,:)
        integer :: i, j
        do j = 1, size(A,2)
            do i = 1, size(A,1)
                A(i,j) = 1.0_dp / real(i + j - 1, dp)
            end do
        end do
    end subroutine

    ! ----------------------------------------------------------------------
    ! Core comparison helper.
    ! Factors a0 with both my_dgetrf and LAPACK dgetrf; checks that the
    ! pivot sequences and factored-matrix entries agree to within
    ! 100*epsilon.  Logs a named pass/fail line.
    ! ----------------------------------------------------------------------
    subroutine check_a_vs_b(a0, name)
        real(dp),     intent(in) :: a0(:,:)
        character(*), intent(in) :: name

        real(dp), allocatable :: a1(:,:), a2(:,:)
        integer,  allocatable :: ipiv1(:), ipiv2(:)
        integer :: m, n, lda, info1, info2, i
        logical :: ok

        m = size(a0,1);  n = size(a0,2);  lda = m
        allocate(a1(lda,n), source=a0)
        allocate(a2(lda,n), source=a0)
        allocate(ipiv1(min(m,n)), ipiv2(min(m,n)))

        call my_dgetrf(m, n, a1, lda, ipiv1, info1)
        call dgetrf   (m, n, a2, lda, ipiv2, info2)

        ok = (info1 == info2)
        if (ok) ok = all(ipiv1 == ipiv2)
        if (ok) ok = all(abs(a1 - a2) <= 100*epsilon(1.0_dp))

        call check(ok, name)

        if (.not. ok) then
            if (info1 /= info2) &
                write(*,'(4X,A,I0,A,I0)') &
                    'info: my_dgetrf=', info1, '  dgetrf=', info2
            if (any(ipiv1 /= ipiv2)) then
                write(*,'(4X,A)') 'pivot mismatch:'
                do i = 1, size(ipiv1)
                    if (ipiv1(i) /= ipiv2(i)) &
                        write(*,'(8X,A,I0,A,I0,A,I0)') &
                            'row ', i, ': my=', ipiv1(i), '  ref=', ipiv2(i)
                end do
            end if
            if (any(abs(a1 - a2) > 100*epsilon(1.0_dp))) &
                write(*,'(4X,A,ES10.3)') 'max|my-ref|= ', maxval(abs(a1-a2))
        end if
    end subroutine

    ! ======================================================================
    ! Test 1: my_dgetrf produces the same LU factorization as LAPACK dgetrf.
    ! ======================================================================
    subroutine test_vs_lapack()
        integer, parameter :: sq_sizes(7)  = [1, 2, 5, 10, 20, 50, 100]
        integer, parameter :: hil_sizes(4) = [1, 2, 5, 8]
        real(dp), allocatable :: A(:,:)
        integer :: k, n
        character(len=80) :: label

        print '(A)', ''
        print '(A)', 'Test 1: my_dgetrf vs LAPACK dgetrf'

        ! Square random matrices spanning the requested size range.
        do k = 1, size(sq_sizes)
            n = sq_sizes(k)
            allocate(A(n,n))
            call random_nonsingular(A)
            write(label,'(A,I0,A,I0)') 'random square ', n, 'x', n
            call check_a_vs_b(A, trim(label))
            deallocate(A)
        end do

        ! Hilbert matrices: deterministic, moderate to severe conditioning.
        do k = 1, size(hil_sizes)
            n = hil_sizes(k)
            allocate(A(n,n))
            call hilbert(A)
            write(label,'(A,I0,A,I0)') 'hilbert ', n, 'x', n
            call check_a_vs_b(A, trim(label))
            deallocate(A)
        end do

        ! Rectangular matrices (tall and wide).
        block
            integer, parameter :: nrect = 3
            integer :: ms(nrect), ns(nrect), kr
            ms = [4, 10, 50];  ns = [2, 20, 30]
            do kr = 1, nrect
                allocate(A(ms(kr), ns(kr)))
                call random_nonsingular(A)
                write(label,'(A,I0,A,I0)') 'random rect ', ms(kr), 'x', ns(kr)
                call check_a_vs_b(A, trim(label))
                deallocate(A)
            end do
        end block
    end subroutine

    ! ======================================================================
    ! Test 2: Factor A with my_dgetrf, then use DGETRS to solve A*X = I.
    !         The solution X should satisfy A * X ≈ I (i.e., X ≈ A^{-1}).
    !         Verified by computing C = A0 * X with DGEMM and checking
    !         ||C - I||_inf is small.
    ! ======================================================================
    subroutine test_inverse()
        integer, parameter :: sizes(6) = [1, 2, 5, 10, 20, 50]
        real(dp), allocatable :: A0(:,:), Afac(:,:), Ainv(:,:), C(:,:)
        integer,  allocatable :: ipiv(:)
        integer :: k, n, i, j, info
        real(dp) :: err, tol
        character(len=80) :: label

        print '(A)', ''
        print '(A)', 'Test 2: A * inv(A) = I  (my_dgetrf + DGETRS)'

        do k = 1, size(sizes)
            n = sizes(k)
            allocate(A0(n,n), Afac(n,n), Ainv(n,n), C(n,n), ipiv(n))

            call random_nonsingular(A0)
            Afac = A0

            call my_dgetrf(n, n, Afac, n, ipiv, info)
            if (info /= 0) then
                write(*,'(4X,A,I0)') 'my_dgetrf info=', info
                failures = failures + 1
                deallocate(A0, Afac, Ainv, C, ipiv)
                cycle
            end if

            ! RHS is the n×n identity; dgetrs overwrites it with A^{-1}.
            Ainv = 0.0_dp
            do i = 1, n
                Ainv(i,i) = 1.0_dp
            end do

            call dgetrs('N', n, n, Afac, n, ipiv, Ainv, n, info)
            if (info /= 0) then
                write(*,'(4X,A,I0)') 'dgetrs info=', info
                failures = failures + 1
                deallocate(A0, Afac, Ainv, C, ipiv)
                cycle
            end if

            ! C = A0 * A^{-1}  should equal the identity matrix.
            call dgemm('N', 'N', n, n, n, 1.0_dp, A0, n, Ainv, n, 0.0_dp, C, n)

            err = 0.0_dp
            do j = 1, n
                do i = 1, n
                    err = max(err, abs(C(i,j) - merge(1.0_dp, 0.0_dp, i == j)))
                end do
            end do

            tol = real(n, dp) * 1000.0_dp * epsilon(1.0_dp)
            write(label,'(A,I0,A,I0)') 'inv ', n, 'x', n
            write(*,'(4X,A,A,ES10.3,A,ES10.3)') &
                trim(label), ': err=', err, '  tol=', tol
            call check(err < tol, trim(label))

            deallocate(A0, Afac, Ainv, C, ipiv)
        end do
    end subroutine

    ! ======================================================================
    ! Test 3: Known-solution round-trip.
    !         Choose a random exact solution X, form B = A*X with DGEMM,
    !         factor A with my_dgetrf, solve A*X2 = B with DGETRS, and
    !         verify ||X2 - X||_inf is small relative to machine precision.
    ! ======================================================================
    subroutine test_known_solution()
        integer, parameter :: sizes(6) = [1, 2, 5, 10, 20, 50]
        integer, parameter :: nrhs = 3
        real(dp), allocatable :: A0(:,:), Afac(:,:), X(:,:), B(:,:)
        integer,  allocatable :: ipiv(:)
        integer :: k, n, info
        real(dp) :: err, tol
        character(len=80) :: label

        print '(A)', ''
        print '(A)', 'Test 3: Known-solution round-trip  (my_dgetrf + DGETRS)'

        do k = 1, size(sizes)
            n = sizes(k)
            allocate(A0(n,n), Afac(n,n), X(n,nrhs), B(n,nrhs), ipiv(n))

            call random_nonsingular(A0)
            call random_number(X)

            ! B = A0 * X  (exact right-hand side for the known solution X)
            call dgemm('N', 'N', n, nrhs, n, 1.0_dp, A0, n, X, n, 0.0_dp, B, n)

            Afac = A0
            call my_dgetrf(n, n, Afac, n, ipiv, info)
            if (info /= 0) then
                write(*,'(4X,A,I0)') 'my_dgetrf info=', info
                failures = failures + 1
                deallocate(A0, Afac, X, B, ipiv)
                cycle
            end if

            ! B is overwritten with the computed solution X2.
            call dgetrs('N', n, nrhs, Afac, n, ipiv, B, n, info)
            if (info /= 0) then
                write(*,'(4X,A,I0)') 'dgetrs info=', info
                failures = failures + 1
                deallocate(A0, Afac, X, B, ipiv)
                cycle
            end if

            err = maxval(abs(B - X))
            tol = real(n, dp) * 1000.0_dp * epsilon(1.0_dp)
            write(label,'(A,I0,A,I0)') 'solve ', n, 'x', n
            write(*,'(4X,A,A,ES10.3,A,ES10.3)') &
                trim(label), ': err=', err, '  tol=', tol
            call check(err < tol, trim(label))

            deallocate(A0, Afac, X, B, ipiv)
        end do
    end subroutine

end program test_reclu_fortran_lapack
