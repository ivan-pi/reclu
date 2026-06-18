! Correctness tests for reclu_lu compared against LAPACK's reference dgetrf.
! Three strategies:
!
!   1. Solve comparison  -- factor A with each routine, solve A*x=b with
!      dgetrs, and check that the two solution vectors agree.
!   2. Inverse           -- factor A with reclu_lu, solve A*X=I, verify
!      A*X ≈ I via dgemm.
!   3. Known solution    -- build B=A*X from a random X, factor A, solve
!      A*X2=B, check X2≈X.
!
! Requires linking against LAPACK (and BLAS, pulled in automatically).
!
! The same logic covers both the unblocked panel kernel (reclu_lu) and the
! recursively blocked kernel (reclu_rlu): they share the LAPACK DGETRF calling
! convention, so -DRECLU_TEST_RECURSIVE imports the recursive routine under the
! name reclu_lu. The larger sizes in the sweep exercise the blocked recursion.
program test_reclu_fortran_lapack

    use, intrinsic :: iso_fortran_env, only: dp => real64
#ifdef RECLU_TEST_RECURSIVE
    use reclu_recursive, only: reclu_lu => reclu_rlu
#else
    use reclu, only: reclu_lu
#endif
    implicit none

    external :: dgetrf, dgetrs, dgemm

    integer :: failures = 0

    call seed_rng(42)

    ! ----- Test 1: solve comparison ----------------------------------------
    print '(A)', 'Test 1: reclu_lu + DGETRS vs LAPACK DGETRF + DGETRS'

    call test_solve_fixed()              ! fixed 3x3 from the design sketch
    call test_solve( 1, 'random  1x1')
    call test_solve( 2, 'random  2x2')
    call test_solve( 5, 'random  5x5')
    call test_solve(10, 'random 10x10')
    call test_solve(20, 'random 20x20')
    call test_solve(48, 'random 48x48')
    call test_solve(49, 'random 49x49')
    call test_solve(50, 'random 50x50')
    call test_solve(100,'random 100x100')

    ! ----- Test 2: inverse --------------------------------------------------
    print '(A)', ''
    print '(A)', 'Test 2: A * inv(A) = I  (reclu_lu + DGETRS + DGEMM)'

    call test_inverse( 5, 'inv  5x5')
    call test_inverse(10, 'inv 10x10')
    call test_inverse(20, 'inv 20x20')
    call test_inverse(49, 'inv 49x49')
    call test_inverse(50, 'inv 50x50')

    ! ----- Test 3: known-solution round-trip --------------------------------
    print '(A)', ''
    print '(A)', 'Test 3: Known-solution round-trip  (reclu_lu + DGETRS)'

    call test_known_solution( 5, 'solve  5x5')
    call test_known_solution(10, 'solve 10x10')
    call test_known_solution(20, 'solve 20x20')
    call test_known_solution(49, 'solve 49x49')
    call test_known_solution(50, 'solve 50x50')

    ! ----- Summary ----------------------------------------------------------
    print '(A)', ''
    if (failures == 0) then
        print '(A)', 'All tests passed.'
    else
        write(*,'(I0,A)') failures, ' test(s) FAILED.'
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

    subroutine seed_rng(val)
        integer, intent(in) :: val
        integer :: sz, i
        integer, allocatable :: seed(:)
        call random_seed(size=sz)
        allocate(seed(sz))
        seed = [(val + i*7, i = 1, sz)]
        call random_seed(put=seed)
    end subroutine

    ! Random n×n matrix with A(i,i) += n to ensure non-singularity.
    subroutine random_nonsingular(A)
        real(dp), intent(out) :: A(:,:)
        integer :: i, n
        call random_number(A)
        n = min(size(A,1), size(A,2))
        do i = 1, n
            A(i,i) = A(i,i) + n
        end do
    end subroutine

    ! =========================================================================
    ! Test 1: solve comparison
    !
    ! Factor A with reclu_lu and dgetrf separately, apply dgetrs with the
    ! same right-hand side b, and check that the two solutions agree.
    ! =========================================================================

    subroutine test_solve_fixed()
        ! Fixed 3x3 from the design sketch.
        integer, parameter :: n = 3
        real(dp) :: A(n,n), A0(n,n), b(n), b_ref(n)
        integer  :: ipiv(n), info, i
        real(dp) :: err, tol

        A = reshape( &
            [[1.0_dp, 2.2_dp, 4.0_dp], &
             [3.1_dp, 0.2_dp, 3.0_dp], &
             [4.0_dp, 1.0_dp, 2.0_dp]], &
             shape=[n,n], order=[2,1])
        A0 = A

        call random_number(b)
        b_ref = b

        ipiv = [(i, i=1,n)]
        call reclu_lu(n, n, A, n, ipiv, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'reclu_lu failed, info=', info
            failures = failures + 1
            return
        end if
        call dgetrs('N', n, 1, A, n, ipiv, b, n, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'dgetrs (our) failed, info=', info
            failures = failures + 1
            return
        end if

        A = A0
        call dgetrf(n, n, A, n, ipiv, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'dgetrf failed, info=', info
            failures = failures + 1
            return
        end if
        call dgetrs('N', n, 1, A, n, ipiv, b_ref, n, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'dgetrs (ref) failed, info=', info
            failures = failures + 1
            return
        end if

        err = maxval(abs(b - b_ref))
        tol = n * 100.0_dp * epsilon(1.0_dp)
        write(*,'(4X,A,ES10.3,A,ES10.3)') 'err=', err, '  tol=', tol
        call check(err <= tol, 'fixed 3x3')
    end subroutine

    subroutine test_solve(n, name)
        integer,      intent(in) :: n
        character(*), intent(in) :: name

        real(dp), allocatable :: A(:,:), A0(:,:), b(:), b_ref(:)
        integer,  allocatable :: ipiv(:)
        integer :: info, i
        real(dp) :: err, tol

        allocate(A(n,n), A0(n,n), b(n), b_ref(n), ipiv(n))
        call random_nonsingular(A)
        A0 = A
        call random_number(b)
        b_ref = b

        ipiv = [(i, i=1,n)]
        call reclu_lu(n, n, A, n, ipiv, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'reclu_lu failed, info=', info
            failures = failures + 1
            return
        end if
        call dgetrs('N', n, 1, A, n, ipiv, b, n, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'dgetrs (our) failed, info=', info
            failures = failures + 1
            return
        end if

        A = A0
        call dgetrf(n, n, A, n, ipiv, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'dgetrf failed, info=', info
            failures = failures + 1
            return
        end if
        call dgetrs('N', n, 1, A, n, ipiv, b_ref, n, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'dgetrs (ref) failed, info=', info
            failures = failures + 1
            return
        end if

        err = maxval(abs(b - b_ref))
        tol = real(n, dp) * 100.0_dp * epsilon(1.0_dp)
        write(*,'(4X,A,ES10.3,A,ES10.3)') 'err=', err, '  tol=', tol
        call check(err <= tol, name)
    end subroutine

    ! =========================================================================
    ! Test 2: inverse via DGETRS
    !
    ! Factor A with reclu_lu, solve A*Ainv = I with dgetrs (nrhs = n),
    ! then compute C = A0 * Ainv with dgemm and check ||C - I||_inf.
    ! =========================================================================
    subroutine test_inverse(n, name)
        integer,      intent(in) :: n
        character(*), intent(in) :: name

        real(dp), allocatable :: A0(:,:), Afac(:,:), Ainv(:,:), C(:,:)
        integer,  allocatable :: ipiv(:)
        integer :: i, j, info
        real(dp) :: err, tol

        allocate(A0(n,n), Afac(n,n), Ainv(n,n), C(n,n), ipiv(n))
        call random_nonsingular(A0)
        Afac = A0

        ipiv = [(i, i=1,n)]
        call reclu_lu(n, n, Afac, n, ipiv, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'reclu_lu failed, info=', info
            failures = failures + 1
            return
        end if

        Ainv = 0.0_dp
        do i = 1, n
            Ainv(i,i) = 1.0_dp
        end do
        call dgetrs('N', n, n, Afac, n, ipiv, Ainv, n, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'dgetrs failed, info=', info
            failures = failures + 1
            return
        end if

        ! C = A0 * Ainv  should equal I
        call dgemm('N', 'N', n, n, n, 1.0_dp, A0, n, Ainv, n, 0.0_dp, C, n)

        err = 0.0_dp
        do j = 1, n
            do i = 1, n
                err = max(err, abs(C(i,j) - merge(1.0_dp, 0.0_dp, i == j)))
            end do
        end do

        tol = real(n, dp) * 1000.0_dp * epsilon(1.0_dp)
        write(*,'(4X,A,ES10.3,A,ES10.3)') 'err=', err, '  tol=', tol
        call check(err <= tol, name)
    end subroutine

    ! =========================================================================
    ! Test 3: known-solution round-trip
    !
    ! Choose a random X, compute B = A*X with dgemm, factor A, solve A*X2 = B
    ! with dgetrs, check ||X2 - X||_inf.
    ! =========================================================================
    subroutine test_known_solution(n, name)
        integer,      intent(in) :: n
        character(*), intent(in) :: name

        integer, parameter :: nrhs = 3
        real(dp), allocatable :: A0(:,:), Afac(:,:), X(:,:), B(:,:)
        integer,  allocatable :: ipiv(:)
        integer :: info, i
        real(dp) :: err, tol

        allocate(A0(n,n), Afac(n,n), X(n,nrhs), B(n,nrhs), ipiv(n))
        call random_nonsingular(A0)
        call random_number(X)

        ! B = A0 * X
        call dgemm('N', 'N', n, nrhs, n, 1.0_dp, A0, n, X, n, 0.0_dp, B, n)

        Afac = A0
        ipiv = [(i, i=1,n)]
        call reclu_lu(n, n, Afac, n, ipiv, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'reclu_lu failed, info=', info
            failures = failures + 1
            return
        end if

        ! B is overwritten with the computed solution
        call dgetrs('N', n, nrhs, Afac, n, ipiv, B, n, info)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'dgetrs failed, info=', info
            failures = failures + 1
            return
        end if

        err = maxval(abs(B - X))
        tol = real(n, dp) * 1000.0_dp * epsilon(1.0_dp)
        write(*,'(4X,A,ES10.3,A,ES10.3)') 'err=', err, '  tol=', tol
        call check(err <= tol, name)
    end subroutine

end program test_reclu_fortran_lapack
