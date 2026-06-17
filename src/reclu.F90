! Unblocked LU factorization with partial (row) pivoting.
!
! This is the Fortran counterpart of the C++ reclu_lu routine in
! src/generic_lu.cpp: it computes  A = P * L * U  in place, producing the
! same factors, pivots and info as the LAPACK DGETF2 / DGETRF reference.
! Outputs follow Fortran (1-based) indexing.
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

            kp = find_pivot_row(m, n, A, lda, k)
            ipiv(k) = kp

            if (A(kp,k) /= 0.0_dp) then
                if (k /= kp) then
                    ! interchange
                    call swap_rows(n, A, lda, k, kp)
                end if
                akkinv = 1.0_dp/A(k,k)
                call scale_column(m, n, A, lda, akkinv, k)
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

        subroutine swap_rows(n, A, lda, k, kp)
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

        pure function find_pivot_row(m, n, A, lda, k) result(kp)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(in) :: A(lda,n)
            integer :: kp
            kp = k - 1 + maxloc(abs(A(k:m, k)), dim=1)
        end function

        subroutine scale_column(m, n, A, lda, alpha, k)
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
            call rank1_update(m, n, A, lda, A(1:m,k), A(k,1:n), k)
        end subroutine

        subroutine rank1_update(m, n, A, lda, b, c, k)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(inout) :: A(lda,n)
            real(dp), intent(in) :: b(m), c(:)
            integer :: i, j
            ! `do concurrent` is used here purely to assert that the iterations
            ! are independent, so the compiler may vectorize the loops without
            ! the aliasing checks a plain loop would require (the b/c copies
            ! supplied by update_trailing back that assertion up). It is NOT a
            ! request for multi-threading or GPU offload.
#if USE_DO_CONCURRENT
            do concurrent(j = k+1:n, i = k+1:m)
                A(i,j) = A(i,j) - b(i) * c(j)
            end do
#else
            do j = k+1, n
                do i = k+1, m
                    A(i,j) = A(i,j) - A(i,k)*A(k,j)
                end do
            end do
#endif
        end subroutine

    end subroutine reclu_lu

end module reclu
