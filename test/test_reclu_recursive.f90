! Correctness tests for the recursively blocked reclu_rlu.
!
! The recursive kernel is exercised against LAPACK's reference dgetrf and by
! direct reconstruction of P*A from the computed factors. A small `threshold`
! (and `blocksize`) is passed so that even modest matrices take the blocked
! recursion path rather than falling back to the unblocked kernel.
!
! Requires linking against LAPACK (and BLAS, pulled in automatically).
program test_reclu_recursive

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu_recursive, only: reclu_rlu
    implicit none

    external :: dgetrf, dgetrs, dgemm

    ! Force the blocked path on small matrices.
    integer, parameter :: BS = 4, THR = 4

    integer :: failures = 0

    call seed_rng(2024)

    print '(A)', 'Test 1: reconstruct P*A = L*U  (square / tall / wide)'
    call test_recon( 8,  8, 'recon  8x8')
    call test_recon(16, 16, 'recon 16x16')
    call test_recon(17, 17, 'recon 17x17')
    call test_recon(33, 33, 'recon 33x33')
    call test_recon(64, 64, 'recon 64x64')
    call test_recon(100,100,'recon 100x100')
    call test_recon(40, 17, 'recon 40x17 tall')
    call test_recon(17, 40, 'recon 17x40 wide')
    call test_recon(64, 30, 'recon 64x30 tall')
    call test_recon(30, 64, 'recon 30x64 wide')

    print '(A)', ''
    print '(A)', 'Test 2: reclu_rlu + DGETRS vs LAPACK DGETRF + DGETRS'
    call test_solve( 8, 'solve  8x8')
    call test_solve(17, 'solve 17x17')
    call test_solve(50, 'solve 50x50')
    call test_solve(100,'solve 100x100')
    call test_solve(200,'solve 200x200')

    print '(A)', ''
    print '(A)', 'Test 3: ipiv matches LAPACK DGETRF'
    call test_ipiv( 17, 'ipiv 17x17')
    call test_ipiv( 64, 'ipiv 64x64')
    call test_ipiv(100, 'ipiv 100x100')

    print '(A)', ''
    print '(A)', 'Test 4: singular detection'
    call test_singular()

    print '(A)', ''
    print '(A)', 'Test 5: singular info index matches LAPACK for every column'
    call test_singular_sweep(20, 'singular sweep 20x20')
    call test_singular_sweep(37, 'singular sweep 37x37')
    call test_singular_sweep(64, 'singular sweep 64x64')

    print '(A)', ''
    print '(A)', 'Test 6: reference DGETRS compatibility (N and T, multi-RHS)'
    call test_dgetrs_compat( 17, 4, 'dgetrs 17x17 nrhs=4')
    call test_dgetrs_compat( 64, 3, 'dgetrs 64x64 nrhs=3')
    call test_dgetrs_compat(100, 5, 'dgetrs 100x100 nrhs=5')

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

    ! Random m×n matrix; the leading diagonal is bumped to keep it well
    ! conditioned (and nonsingular when square).
    subroutine random_nice(A)
        real(dp), intent(out) :: A(:,:)
        integer :: i, mn
        call random_number(A)
        mn = min(size(A,1), size(A,2))
        do i = 1, mn
            A(i,i) = A(i,i) + real(mn, dp)
        end do
    end subroutine

    ! Max |P*Aorig - L*U| for the packed m-by-n factorization.
    function recon_err(m, n, Aorig, packed, ipiv) result(e)
        integer,  intent(in) :: m, n, ipiv(:)
        real(dp), intent(in) :: Aorig(:,:), packed(:,:)
        real(dp) :: e
        integer  :: perm(m), i, j, k, mn, t
        real(dp) :: lu, lik, ukj, pa

        mn = min(m,n)
        do i = 1, m
            perm(i) = i
        end do
        do k = 1, mn
            t = perm(k); perm(k) = perm(ipiv(k)); perm(ipiv(k)) = t
        end do

        e = 0.0_dp
        do i = 1, m
            do j = 1, n
                lu = 0.0_dp
                do k = 1, mn
                    if (i == k) then
                        lik = 1.0_dp
                    else if (i > k) then
                        lik = packed(i,k)
                    else
                        lik = 0.0_dp
                    end if
                    if (k <= j) then
                        ukj = packed(k,j)
                    else
                        ukj = 0.0_dp
                    end if
                    lu = lu + lik*ukj
                end do
                pa = Aorig(perm(i),j)
                e = max(e, abs(pa - lu))
            end do
        end do
    end function

    subroutine test_recon(m, n, name)
        integer,      intent(in) :: m, n
        character(*), intent(in) :: name
        real(dp), allocatable :: A(:,:), work(:,:)
        integer,  allocatable :: ipiv(:)
        integer  :: info
        real(dp) :: err, tol

        allocate(A(m,n), work(m,n), ipiv(min(m,n)))
        call random_nice(A)
        work = A
        ipiv = 0
        call reclu_rlu(m, n, work, m, ipiv, info, blocksize=BS, threshold=THR)
        err = recon_err(m, n, A, work, ipiv)
        tol = real(max(m,n), dp) * 100.0_dp * epsilon(1.0_dp)
        write(*,'(4X,A,I0,A,ES10.3,A,ES10.3)') 'info=', info, &
            '  max|P*A-L*U|=', err, '  tol=', tol
        call check(info == 0 .and. err <= tol, name)
    end subroutine

    subroutine test_solve(n, name)
        integer,      intent(in) :: n
        character(*), intent(in) :: name
        real(dp), allocatable :: A(:,:), A0(:,:), b(:), b_ref(:)
        integer,  allocatable :: ipiv(:)
        integer  :: info, i
        real(dp) :: err, tol

        allocate(A(n,n), A0(n,n), b(n), b_ref(n), ipiv(n))
        call random_nice(A)
        A0 = A
        call random_number(b)
        b_ref = b

        ipiv = [(i, i=1,n)]
        call reclu_rlu(n, n, A, n, ipiv, info, blocksize=BS, threshold=THR)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'reclu_rlu failed, info=', info
            failures = failures + 1
            return
        end if
        call dgetrs('N', n, 1, A, n, ipiv, b, n, info)

        A = A0
        call dgetrf(n, n, A, n, ipiv, info)
        call dgetrs('N', n, 1, A, n, ipiv, b_ref, n, info)

        err = maxval(abs(b - b_ref))
        tol = real(n, dp) * 100.0_dp * epsilon(1.0_dp)
        write(*,'(4X,A,ES10.3,A,ES10.3)') 'err=', err, '  tol=', tol
        call check(err <= tol, name)
    end subroutine

    ! End-to-end compatibility with the reference LAPACK DGETRS: factor with our
    ! routine, then solve through DGETRS and check the residual against the
    ! ORIGINAL matrix (ground truth, independent of LAPACK's own factorization).
    ! Both 'N' and 'T' are checked; the 'T' path makes DGETRS apply the pivots in
    ! reverse, so this pins the LAPACK pivot-array convention in both directions.
    subroutine test_dgetrs_compat(n, nrhs, name)
        integer,      intent(in) :: n, nrhs
        character(*), intent(in) :: name
        real(dp), allocatable :: A(:,:), A0(:,:), B(:,:), X(:,:), R(:,:)
        integer,  allocatable :: ipiv(:)
        integer  :: info
        real(dp) :: err, tol

        allocate(A(n,n), A0(n,n), B(n,nrhs), X(n,nrhs), R(n,nrhs), ipiv(n))
        call random_nice(A)
        A0 = A
        call random_number(B)

        ipiv = 0
        call reclu_rlu(n, n, A, n, ipiv, info, blocksize=BS, threshold=THR)
        if (info /= 0) then
            write(*,'(4X,A,I0)') 'reclu_rlu failed, info=', info
            failures = failures + 1
            return
        end if

        tol = real(n, dp) * 1000.0_dp * epsilon(1.0_dp)

        ! 'N': solve A0 * X = B, residual R = A0*X - B.
        X = B
        call dgetrs('N', n, nrhs, A, n, ipiv, X, n, info)
        R = B
        call dgemm('N', 'N', n, nrhs, n, 1.0_dp, A0, n, X, n, -1.0_dp, R, n)
        err = maxval(abs(R))
        write(*,'(4X,A,ES10.3,A,ES10.3)') 'N: max|A*x-b|=', err, '  tol=', tol
        call check(info == 0 .and. err <= tol, name // ' [N]')

        ! 'T': solve A0^T * X = B, residual R = A0^T*X - B.
        X = B
        call dgetrs('T', n, nrhs, A, n, ipiv, X, n, info)
        R = B
        call dgemm('T', 'N', n, nrhs, n, 1.0_dp, A0, n, X, n, -1.0_dp, R, n)
        err = maxval(abs(R))
        write(*,'(4X,A,ES10.3,A,ES10.3)') 'T: max|A^T*x-b|=', err, '  tol=', tol
        call check(info == 0 .and. err <= tol, name // ' [T]')
    end subroutine

    ! The blocked scheme is a drop-in for DGETRF, so the pivot sequence must be
    ! identical for a matrix with unambiguous pivots.
    subroutine test_ipiv(n, name)
        integer,      intent(in) :: n
        character(*), intent(in) :: name
        real(dp), allocatable :: A(:,:), A0(:,:)
        integer,  allocatable :: ipiv(:), ipiv_ref(:)
        integer :: info

        allocate(A(n,n), A0(n,n), ipiv(n), ipiv_ref(n))
        call random_nice(A)
        A0 = A

        ipiv = 0
        call reclu_rlu(n, n, A, n, ipiv, info, blocksize=BS, threshold=THR)
        A = A0
        ipiv_ref = 0
        call dgetrf(n, n, A, n, ipiv_ref, info)

        call check(all(ipiv == ipiv_ref), name)
    end subroutine

    subroutine test_singular()
        ! A 20x20 matrix with a structurally zero column 13. Row pivoting cannot
        ! move columns, so that column stays exactly zero through the trailing
        ! updates and the step-13 pivot is an exact zero regardless of rounding
        ! -- LAPACK reports the same info=13.
        integer, parameter :: n = 20, zcol = 13
        real(dp) :: A(n,n)
        integer  :: ipiv(n), info, i

        call random_number(A)
        do i = 1, n
            A(i,i) = A(i,i) + real(n, dp)
        end do
        A(:,zcol) = 0.0_dp

        ipiv = 0
        call reclu_rlu(n, n, A, n, ipiv, info, blocksize=BS, threshold=THR)
        write(*,'(4X,A,I0)') 'singular info=', info
        call check(info == zcol, 'singular detected (info = 13)')
    end subroutine

    ! Move a structurally zero column through every position 1..n and require
    ! reclu_rlu to report info == that column, matching LAPACK exactly. With the
    ! forced small blocksize the zero pivot lands in left sub-blocks, right
    ! sub-blocks, and deeply nested nodes in turn, so this pins the recursive
    ! `info` accumulation (offset shifts and first-failure bookkeeping) across
    ! the whole recursion tree -- the spot where a clobbered accumulator would
    ! report a wrong, block-offset index (e.g. 14 instead of 13).
    subroutine test_singular_sweep(n, name)
        integer,      intent(in) :: n
        character(*), intent(in) :: name
        real(dp), allocatable :: base(:,:), A(:,:)
        integer,  allocatable :: ipiv(:)
        integer :: c, info, info_ref, bad

        allocate(base(n,n), A(n,n), ipiv(n))
        call random_nice(base)   ! well-conditioned: only column c will be singular

        bad = 0
        do c = 1, n
            ! reclu_rlu on a copy with column c zeroed out.
            A = base
            A(:,c) = 0.0_dp
            ipiv = 0
            call reclu_rlu(n, n, A, n, ipiv, info, blocksize=BS, threshold=THR)

            ! LAPACK reference info for the identical matrix.
            A = base
            A(:,c) = 0.0_dp
            ipiv = 0
            call dgetrf(n, n, A, n, ipiv, info_ref)

            if (info /= c .or. info /= info_ref) then
                if (bad < 5) write(*,'(4X,A,I0,A,I0,A,I0)') &
                    'col=', c, ': reclu info=', info, '  lapack info=', info_ref
                bad = bad + 1
            end if
        end do

        if (bad > 0) write(*,'(4X,A,I0,A,I0)') 'mismatches: ', bad, ' / ', n
        call check(bad == 0, name)
    end subroutine

end program test_reclu_recursive
