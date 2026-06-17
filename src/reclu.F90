! Unblocked LU factorization with partial (row) pivoting.
!
! This is the Fortran counterpart of the C++ reclu_lu routine in
! src/generic_lu.cpp: it computes  A = P * L * U  in place, producing the
! same factors, pivots and info as the LAPACK DGETF2 / DGETRF2 reference.
! Outputs follow Fortran (1-based) indexing.
!
! The trailing-submatrix rank-1 update is the hot loop. By default it runs
! through the Fortran kernel `update_trailing`; defining USE_AVX2_KERNELS at
! preprocessing time instead dispatches to hand-written C kernels (declared
! in the interface block below, supplied by the caller's build).
module reclu

    use, intrinsic :: iso_fortran_env, only: dp => real64
    implicit none
    private

    public :: reclu_lu

contains

    subroutine reclu_lu(m, n, A, lda, ipiv, info)
        integer, intent(in) :: m, n, lda
        real(dp), intent(inout) :: A(lda,n)
        integer, intent(inout) :: ipiv(*)
        integer, intent(inout) :: info

#if USE_AVX2_KERNELS
        interface
            subroutine update_naive(m,n,A,lda,k) bind(c)
                use, intrinsic :: iso_c_binding
                integer(c_int), value :: m, n, lda, k
                real(c_double), intent(inout) :: A(lda,n)
            end subroutine
            subroutine update_avx2(m,n,A,lda,k) bind(c)
                use, intrinsic :: iso_c_binding
                integer(c_int), value :: m, n, lda, k
                real(c_double), intent(inout) :: A(lda,n)
            end subroutine
            subroutine update_avx2_blocked(m,n,A,lda,k) bind(c)
                use, intrinsic :: iso_c_binding
                integer(c_int), value :: m, n, lda, k
                real(c_double), intent(inout) :: A(lda,n)
            end subroutine
            subroutine update_simd(m,n,A,lda,k) bind(c)
                use, intrinsic :: iso_c_binding
                integer(c_int), value :: m, n, lda, k
                real(c_double), intent(inout) :: A(lda,n)
            end subroutine
        end interface
#endif

        integer :: minmn, k, kp
        real(dp) :: akkinv

        minmn = min(m,n)

        outer: do k = 1, minmn

            kp = find_pivot(m, n, A, lda, k)
            ipiv(k) = kp

            if (A(kp,k) /= 0.0_dp) then
                if (k /= kp) then
                    ! interchange
                    call rowswp(n, A, lda, k, kp)
                end if
                akkinv = 1.0_dp/A(k,k)
                call dscal(m, n, A, lda, akkinv, k)
            else if (info == 0) then
                info = k
            end if

            if (k == minmn) exit outer

#if USE_AVX2_KERNELS
            ! C and C++ kernels expect 0-based pivot index
            call update_avx2_blocked(m, n, A, lda, k - 1)
#else
            ! Fortran version
            call update_trailing(m, n, A, lda, k)
#endif

        end do outer

    contains

        subroutine rowswp(n, A, lda, k, kp)
            integer, intent(in) :: n, lda, k, kp
            real(dp), intent(inout) :: A(lda,n)
            integer :: i
            real(dp) :: tmp
            do i = 1, n
                tmp = A(k,i)
                A(k,i) = A(kp,i)
                A(kp,i) = tmp
            end do
        end subroutine

        pure function find_pivot(m, n, A, lda, k) result(kp)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(in) :: A(lda,n)
            integer :: kp
            kp = k - 1 + maxloc(abs(A(k:m, k)), dim=1)
        end function

        subroutine dscal(m, n, A, lda, alpha, k)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(inout) :: A(lda,n)
            real(dp), value :: alpha
            integer :: i
            do concurrent(i = k+1:m)
                A(i,k) = A(i,k)*alpha
            end do
        end subroutine

        subroutine update_trailing(m, n, A, lda, k)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(inout) :: A(lda,n)
            ! Use another subroutine to provide aliasing guarantees
            call chunk_daxpy(m, n, A, lda, A(1:m,k), A(k,1:n), k)
        end subroutine

        subroutine chunk_daxpy(m, n, A, lda, b, c, k)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(inout) :: A(lda,n)
            real(dp), intent(in) :: b(m), c(:)
            integer :: i, j
#if defined(__INTEL_COMPILER) || defined(__GFORTRAN__)
            do j = k+1, n
                do i = k+1, m
                    A(i,j) = A(i,j) - A(i,k)*A(k,j)
                end do
            end do
#else
            do concurrent(j = k+1:n, i = k+1:m)
                A(i,j) = A(i,j) - b(i) * c(j)
            end do
#endif
        end subroutine

    end subroutine reclu_lu

end module reclu
