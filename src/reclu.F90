! Unblocked LU factorization with partial (row) pivoting.
!
! This is the Fortran counterpart of the C++ reclu_lu routine in
! src/generic_lu.cpp: it computes  A = P * L * U  in place, mirroring the
! LAPACK DGETF2 / DGETRF reference algorithm. With floating-point contraction
! enabled (e.g. fused multiply-add, the default on many targets) the trailing
! update rounds differently from the non-FMA reference, so results can differ
! by a rounding unit and exact-zero singularity detection is not guaranteed
! for near-singular inputs. Outputs follow Fortran (1-based) indexing.
module reclu

    use, intrinsic :: iso_fortran_env, only: dp => real64
    use, intrinsic :: iso_c_binding,   only: c_int, c_double
    use reclu_pivot_kernels, only: find_pivot_chunk16
    implicit none
    private

    public :: reclu_lu, reclu_lu_cxx, reclu_lu_flops

contains

    subroutine reclu_lu(m, n, A, lda, ipiv, info)
        integer, intent(in) :: m, n, lda
        real(dp), intent(inout) :: A(lda,n)
        integer, intent(inout) :: ipiv(*)
        integer, intent(out)   :: info

        integer :: minmn, k, kp
        real(dp) :: akkinv

        info   = 0
        minmn  = min(m,n)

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
            else
                info = k
            end if

            if (k == minmn) exit outer

            call update_trailing(m, n, A, lda, k)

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
            ! find_pivot_chunk16 keeps maxloc's tie-breaking (first occurrence).
            kp = k - 1 + find_pivot_chunk16(A(k:m, k), m - k + 1)
        end function

        subroutine scale_column(m, n, A, lda, alpha, k)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(inout) :: A(lda,n)
            real(dp), value :: alpha
            integer :: i
#if USE_DO_CONCURRENT
            do concurrent(i = k+1:m)
                A(i,k) = A(i,k)*alpha
            end do
#else
            do i = k+1, m
                A(i,k) = A(i,k)*alpha
            end do
#endif
        end subroutine

        subroutine update_trailing(m, n, A, lda, k)
            integer, intent(in) :: m, n, lda, k
            real(dp), intent(inout) :: A(lda,n)
#if RECLU_USE_DGER_C
            ! Trailing update A(k+1:m,k+1:n) -= A(k+1:m,k) * A(k,k+1:n) via the
            ! C/NEON dger_c kernel. The pivot column A(k+1:m,k) is contiguous
            ! (incx = 1); the pivot row A(k,k+1:n) has stride lda, passed as
            ! incy so the kernel reads it in place. Passing the element
            ! addresses with lda keeps the trailing block in place too, so no
            ! array-section temporaries are created for either operand.
            interface
                subroutine dger_c_kernel(m, n, alpha, x, y, incy, a, lda) &
                        bind(c, name='dger_c')
                    import :: c_int, c_double
                    integer(c_int), value         :: m, n, incy, lda
                    real(c_double), value         :: alpha
                    real(c_double), intent(in)    :: x(*), y(*)
                    real(c_double), intent(inout) :: a(*)
                end subroutine
            end interface
            call dger_c_kernel(m - k, n - k, -1.0_dp, &
                A(k+1,k), A(k,k+1), lda, A(k+1,k+1), lda)
#else
            ! Use another subroutine to provide aliasing guarantees
            call rank1_update(m, n, A, lda, A(1:m,k), A(k,1:n), k)
#endif
        end subroutine

#if ! RECLU_USE_DGER_C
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
#endif

    end subroutine reclu_lu

    ! Wrapper around the C++ reclu_lu (C ABI) matching the same interface.
    subroutine reclu_lu_cxx(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda, n)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info

        interface
            subroutine reclu_lu_impl(m, n, a, lda, ipiv, info) &
                    bind(c, name='reclu_lu')
                import :: c_int, c_double
                integer(c_int), value         :: m, n, lda
                real(c_double), intent(inout) :: a(*)
                integer(c_int), intent(inout) :: ipiv(*)
                integer(c_int), intent(out)   :: info
            end subroutine
        end interface

        call reclu_lu_impl(m, n, a, lda, ipiv, info)
    end subroutine

    ! Estimated flop count for the unblocked LU factorisation implemented here.
    !
    ! The model matches the code above: one reciprocal per panel step, one
    ! multiply for each entry in the scaled column below the pivot, and one
    ! multiply plus one subtraction for each trailing-matrix update entry.
    pure function reclu_lu_flops(m, n) result(flops)
        integer, intent(in) :: m
        integer, intent(in), optional :: n
        real(dp) :: flops
        integer :: cols, minmn, k
        integer :: rows_below, cols_right

        cols = m
        if (present(n)) cols = n

        if (m <= 0 .or. cols <= 0) then
            flops = 0.0_dp
            return
        end if

        minmn = min(m, cols)
        flops = 0.0_dp

        do k = 1, minmn
            rows_below = max(m - k, 0)
            cols_right = max(cols - k, 0)
            flops = flops + 1.0_dp &
                + real(rows_below, dp) &
                + 2.0_dp * real(rows_below, dp) * real(cols_right, dp)
        end do
    end function reclu_lu_flops

end module reclu
