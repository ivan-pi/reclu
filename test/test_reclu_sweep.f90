! Systematic size-sweep tests for the Fortran reclu_lu, adapted from the
! upstream Julia RecursiveFactorization.jl test suite (test/runtests.jl).
!
! The Julia test sweeps a range of sizes -- [1:10; 50:80:200; 300] -- in both
! square and rectangular shapes and, for each factorization, verifies two
! independent properties:
!
!   1. Backward error:  ||L*U - P*A||_inf  is at the rounding-error level.
!   2. Forward solve:   taking b = A(:,n) (the last column of A), the solution
!                       of A*x = b must be the unit vector e_n, since A*e_n is
!                       exactly that column. This is a self-checking solve that
!                       needs no reference factorization.
!
! It also checks the singularity flag: zeroing column i of A makes the step-i
! pivot a structural zero (a zero column stays zero under row swaps and the
! rank-1 trailing updates), so reclu_lu must report info == i, matching LAPACK.
!
! Axes of the Julia test that do not map onto this port are intentionally
! dropped: reclu_lu is real64-only (no Float32/complex), always partial-pivots
! (no no-pivot or alternate pivot-ordering variants), and the butterfly
! factorization is out of scope. The rectangular sweep subsumes the Julia
! adjoint/transpose paths.
!
! This test is self-contained (no LAPACK link required). A nonzero exit code
! signals failure.
program test_reclu_sweep

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu, only: reclu_lu
    implicit none

    ! Size set mirroring the Julia sweep [1:10; 50:80:200; 300], extended with a
    ! few odd sizes that sit just past the SIMD lane boundaries (4 doubles for
    ! AVX2, 8 for AVX-512) so the panel and trailing update have to handle a
    ! non-trivial scalar remainder: 17, 23, 31, 65.
    integer, parameter :: sizes(*) = &
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 23, 31, 50, 65, 130, 300]

    integer :: failures = 0
    integer :: is, s

    call seed_rng(12)   ! matches Random.seed!(12) in the Julia suite

    do is = 1, size(sizes)
        s = sizes(is)
        ! Julia uses siz = (s, m) with m in (s, s+2): a square block and a
        ! wide block. We additionally exercise the tall shape (s+2, s), which
        ! the rectangular reclu_lu handles and which the Julia adjoint paths
        ! stand in for.
        !
        ! Each shape is run twice: once contiguous (lda = m) and once with an
        ! odd amount of padding (lda = m + odd), the sub-block layout a blocked
        ! driver or a caller factoring a leading sub-matrix would pass. The
        ! padded run also checks that the rows below the active block (the
        ! lda - m tail) are left untouched -- a kernel that over-writes or
        ! over-reads its leading dimension would corrupt them.
        call run_case(s,     s,     s,     'square    ')
        call run_case(s,     s,     s + 3, 'square pad')
        call run_case(s,     s + 2, s,     'wide      ')
        call run_case(s,     s + 2, s + 5, 'wide pad  ')
        call run_case(s + 2, s,     s + 2, 'tall      ')
        call run_case(s + 2, s,     s + 7, 'tall pad  ')
    end do

    call test_singular_column()

    print '(A)', ''
    if (failures == 0) then
        print '(A)', 'All sweep tests passed.'
    else
        print '(I0,A)', failures, ' sweep test(s) FAILED.'
        error stop 1
    end if

contains

    subroutine check(ok, name)
        logical,      intent(in) :: ok
        character(*), intent(in) :: name
        if (.not. ok) then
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

    ! Factor a random m-by-n matrix held in an lda-by-n array (lda >= m) and
    ! verify reconstruction (and, when square, the e_n solve property). Mirrors
    ! testlu(...) in the Julia suite. When lda > m, the rows m+1..lda are filled
    ! with a sentinel and must survive the factorization untouched.
    subroutine run_case(m, n, lda, shape)
        integer,      intent(in) :: m, n, lda
        character(*), intent(in) :: shape

        real(dp), parameter :: pad = -7.0e30_dp   ! sentinel for the padding rows

        real(dp) :: Aorig(lda,n), work(lda,n)
        integer  :: ipiv(min(m,n)), info
        real(dp) :: err, tol, eps_, solve_err, solve_tol
        real(dp) :: b(m), x(n)
        character(64) :: name

        call random_number(Aorig)
        if (lda > m) Aorig(m+1:lda, :) = pad   ! mark the padding rows

        work = Aorig
        ipiv = 0
        call reclu_lu(m, n, work, lda, ipiv, info)

        write(name, '(A,A,I0,A,I0,A,I0)') shape, ' ', m, 'x', n, ' lda=', lda

        ! A random uniform matrix is non-singular with probability 1.
        call check(info == 0, trim(name)//' info==0')
        if (info /= 0) return

        ! The padding rows below the active block must be untouched: a kernel
        ! that writes past row m of its leading dimension would clobber them.
        if (lda > m) &
            call check(all(work(m+1:lda, :) == pad), trim(name)//' padding intact')

        eps_ = epsilon(1.0_dp)

        ! 1. Backward error: ||L*U - P*A||_inf. Julia's pivoted bound is
        !    20*n*eps; the measured residual for these sizes stays well under
        !    that (a few eps), so we keep the same linear-in-n shape with a
        !    larger constant as headroom for FMA contraction in the trailing
        !    update (see src/reclu.F90) and cross-compiler rounding.
        err = recon_err(m, n, lda, Aorig, work, ipiv)
        tol = 100.0_dp * real(max(m, n), dp) * eps_
        call check(err < tol, trim(name)//' reconstruction')

        ! 2. e_n solve (square only): b = A(:,n) implies A*x = b has x = e_n.
        if (m == n) then
            b = Aorig(1:m, n)
            call solve_lu(n, lda, work, ipiv, b, x)
            solve_err = 0.0_dp
            do info = 1, n
                solve_err = max(solve_err, &
                    abs(x(info) - merge(1.0_dp, 0.0_dp, info == n)))
            end do
            solve_tol = 1.0e3_dp * real(n, dp) * eps_
            call check(solve_err < solve_tol, trim(name)//' e_n solve')
        end if
    end subroutine

    ! Max |P*Aorig - L*U| for the packed m-by-n factorization stored with
    ! leading dimension lda, reproducing the row permutation P from the recorded
    ! swaps in ipiv.
    function recon_err(m, n, lda, Aorig, packed, ipiv) result(e)
        integer,  intent(in) :: m, n, lda, ipiv(:)
        real(dp), intent(in) :: Aorig(lda,n), packed(lda,n)
        real(dp) :: e
        integer  :: perm(m), i, j, k, mn, t
        real(dp) :: lu, lik, ukj

        mn = min(m, n)
        do i = 1, m
            perm(i) = i
        end do
        do k = 1, mn
            t = perm(k); perm(k) = perm(ipiv(k)); perm(ipiv(k)) = t
        end do

        e = 0.0_dp
        do j = 1, n
            do i = 1, m
                lu = 0.0_dp
                do k = 1, mn
                    if (i == k) then
                        lik = 1.0_dp
                    else if (i > k) then
                        lik = packed(i,k)
                    else
                        lik = 0.0_dp
                    end if
                    ukj = merge(packed(k,j), 0.0_dp, k <= j)
                    lu = lu + lik*ukj
                end do
                e = max(e, abs(Aorig(perm(i),j) - lu))
            end do
        end do
    end function

    ! Solve A*x = b given the packed LU factors and pivots (square n-by-n stored
    ! with leading dimension lda): apply the row swaps, forward-substitute the
    ! unit-lower L, then back-substitute U.
    subroutine solve_lu(n, lda, packed, ipiv, b, x)
        integer,  intent(in)  :: n, lda, ipiv(:)
        real(dp), intent(in)  :: packed(lda,n)
        real(dp), intent(in)  :: b(n)
        real(dp), intent(out) :: x(n)
        integer  :: i, k
        real(dp) :: tmp

        x = b
        do k = 1, n          ! P*b
            tmp = x(k); x(k) = x(ipiv(k)); x(ipiv(k)) = tmp
        end do
        do i = 2, n          ! forward solve L*y = P*b (unit lower)
            do k = 1, i - 1
                x(i) = x(i) - packed(i,k)*x(k)
            end do
        end do
        do i = n, 1, -1      ! back solve U*x = y
            do k = i + 1, n
                x(i) = x(i) - packed(i,k)*x(k)
            end do
            x(i) = x(i) / packed(i,i)
        end do
    end subroutine

    ! Zeroing a column makes that pivot a structural zero, so info must equal
    ! the column index -- the deterministic singular case from the Julia suite
    ! (which zeroes a random column and compares info against LAPACK).
    subroutine test_singular_column()
        integer, parameter :: n = 16
        real(dp) :: A(n,n)
        integer  :: ipiv(n), info, icol
        character(48) :: name

        call random_number(A)
        icol = 7                 ! a fixed interior column (Julia picks random)
        A(:, icol) = 0.0_dp

        ipiv = 0
        call reclu_lu(n, n, A, n, ipiv, info)

        write(name, '(A,I0)') 'singular column info==', icol
        call check(info == icol, trim(name))
    end subroutine

end program test_reclu_sweep
