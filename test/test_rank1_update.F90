program test_rank1_update
    !! Correctness tests for the rank-1 trailing-update kernels. Every kernel
    !! computes the subtract-only update
    !!
    !!     a(1:m,1:n) := a(1:m,1:n) - x(1:m) * y(1:1+(n-1)*incy:incy)^T
    !!
    !! in place on a parent matrix of leading dimension lda. The cases below
    !! deliberately use lda > m (a sub-block, as in the LU panel) and incy /= 1
    !! (the pivot row read with stride lda), since a kernel that ignores either
    !! still passes a contiguous incy = 1 check while corrupting the real
    !! factorization.
    use iso_fortran_env, only: dp => real64
    use reclu_rank1_update_kernels, only: rank1_update_kernel, &
        dger_nested, dger_dc, dger_col, dger_forall, dger_blas, dger_c
    implicit none

    real(dp), parameter :: tol = 1.0e-13_dp

#if defined(RECLU_USE_ISPC)
    ! Experimental ISPC kernels: dger_ispc (foreach strip, update_ispc.ispc) and
    ! dger_ispc_tiled (foreach_tiled 2D, update_ispc_tiled.ispc). Both have the
    ! same shape as rank1_update_kernel and are only present when the library is
    ! built with RECLU_USE_ISPC.
    interface
        subroutine dger_ispc(m, n, a, lda, x, y, incy)
            import :: dp
            integer,  intent(in)    :: m, n, lda, incy
            real(dp), intent(in)    :: x(m), y(*)
            real(dp), intent(inout) :: a(lda,*)
        end subroutine
        subroutine dger_ispc_tiled(m, n, a, lda, x, y, incy)
            import :: dp
            integer,  intent(in)    :: m, n, lda, incy
            real(dp), intent(in)    :: x(m), y(*)
            real(dp), intent(inout) :: a(lda,*)
        end subroutine
    end interface
#endif

    call test(dger_nested, "dger_nested")
    call test(dger_dc,     "dger_dc")
    call test(dger_col,    "dger_col")
    call test(dger_forall, "dger_forall")
    call test(dger_blas,   "dger_blas")
    call test(dger_c,      "dger_c")
#if defined(RECLU_USE_ISPC)
    call test(dger_ispc,       "dger_ispc")
    call test(dger_ispc_tiled, "dger_ispc_tiled")
#endif

    print '(A)', "All rank1_update tests passed."

contains

    subroutine test(kernel, name)
        procedure(rank1_update_kernel) :: kernel
        character(len=*), intent(in)   :: name

        print '(A)', "testing "//trim(name)

        ! Contiguous, full matrix (lda = m, incy = 1).
        call check(kernel, name, m=5, n=4, lda=5, incy=1)
        ! Sub-block: lda > m, with the untouched tail rows m+1..lda preserved.
        call check(kernel, name, m=5, n=4, lda=8, incy=1)
        ! Strided pivot row (incy = lda), the LU panel's actual access pattern.
        call check(kernel, name, m=6, n=5, lda=9, incy=9)

        ! Odd row counts that are not multiples of any SIMD lane width, so the
        ! vectorised kernels (AVX2 = 4 doubles, AVX-512 = 8) must run a scalar
        ! remainder. m just past a lane boundary leaves a 1-, 2- or 3-element
        ! tail; combined with odd ldas (the padded leading dimension a future
        ! blocked panel would hand the kernel) and odd column counts.
        call check(kernel, name, m=7,  n=3,  lda=7,  incy=1)   ! 4+3 tail
        call check(kernel, name, m=9,  n=5,  lda=9,  incy=1)   ! 8+1 tail
        call check(kernel, name, m=7,  n=5,  lda=11, incy=1)   ! odd lda > m
        call check(kernel, name, m=11, n=7,  lda=13, incy=1)   ! odd lda > m
        call check(kernel, name, m=13, n=9,  lda=17, incy=17)  ! odd lda, strided
        call check(kernel, name, m=17, n=1,  lda=19, incy=19)  ! single column
        call check(kernel, name, m=1,  n=11, lda=3,  incy=3)   ! single row

        ! Degenerate extents must be no-ops.
        call check(kernel, name, m=4, n=0, lda=6, incy=6)
        call check(kernel, name, m=0, n=3, lda=6, incy=6)
    end subroutine

    subroutine check(kernel, name, m, n, lda, incy)
        procedure(rank1_update_kernel) :: kernel
        character(len=*), intent(in)   :: name
        integer, intent(in) :: m, n, lda, incy

        real(dp), allocatable :: a(:,:), a0(:,:), x(:), y(:)
        integer  :: i, j, yn
        real(dp) :: err

        yn = max(1 + (n-1)*incy, 1)
        allocate(a(lda,max(n,1)), a0(lda,max(n,1)), x(max(m,1)), y(yn))

        ! Reproducible non-trivial data.
        do j = 1, size(a,2)
            do i = 1, lda
                a0(i,j) = real(i, dp) - 0.5_dp*real(j, dp) + 0.25_dp
            end do
        end do
        do i = 1, size(x)
            x(i) = 1.0_dp + 0.3_dp*real(i, dp)
        end do
        do i = 1, yn
            y(i) = 2.0_dp - 0.1_dp*real(i, dp)
        end do

        a = a0
        call kernel(m, n, a, lda, x, y, incy)

        ! Reference: subtract x*y^T over the (1:m,1:n) block; everything else
        ! (tail rows m+1..lda, and all of a when m or n is zero) is untouched.
        err = 0.0_dp
        do j = 1, size(a,2)
            do i = 1, lda
                block
                    real(dp) :: expected
                    expected = a0(i,j)
                    if (i <= m .and. j <= n) &
                        expected = a0(i,j) - x(i)*y(1 + (j-1)*incy)
                    err = max(err, abs(a(i,j) - expected))
                end block
            end do
        end do

        if (err > tol) then
            write(*, '(A,1X,A,4(1X,A,I0),1X,A,ES12.5)') &
                "FAIL:", trim(name), &
                "m=", m, "n=", n, "lda=", lda, "incy=", incy, "err=", err
            error stop 1
        end if

        deallocate(a, a0, x, y)
    end subroutine

end program test_rank1_update
