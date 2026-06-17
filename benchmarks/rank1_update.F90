program rank1_update
    use iso_fortran_env, only: dp => real64, int64
    implicit none

    integer, parameter :: sizes(*) = [5, 10, 20, 50, 100, 200, 500]
    real(dp), parameter :: check_tol = 1.0e-12_dp

    real(dp), allocatable :: A(:,:), A_ref(:,:), x(:), y(:)
    real(dp) :: alpha
    integer  :: n, k, i

    ! Set by the timing helpers, read by `report` (host association) so the
    ! iteration count and wall time behind each rate can be printed too.
    integer  :: last_reps
    real(dp) :: last_time

#ifdef RECLU_BENCH_HAS_BLAS
    interface
        subroutine dger(m, n, alpha, x, incx, y, incy, a, lda)
            import :: dp
            integer,  intent(in)    :: m, n, incx, incy, lda
            real(dp), intent(in)    :: alpha, x(*), y(*)
            real(dp), intent(inout) :: a(lda,*)
        end subroutine
    end interface
#endif

#ifdef RECLU_BENCH_HAS_DGER_C
    interface
        subroutine dger_c_ext(m, n, alpha, x, y, a, lda) bind(c, name="dger_c")
            use, intrinsic :: iso_c_binding
            integer(c_int), value :: m, n, lda
            real(c_double), value :: alpha
            real(c_double), intent(in)    :: x(*), y(*)
            real(c_double), intent(inout) :: a(lda,*)
        end subroutine
    end interface
#endif

    abstract interface
        subroutine rank1_update_kernel(alpha, a, x, y)
            import :: dp
            real(dp), intent(in)    :: alpha, x(:), y(:)
            real(dp), intent(inout) :: a(:,:)
        end subroutine
    end interface

    alpha = 1.0_dp

    ! --- Correctness checks ---
    allocate(A(3,4), A_ref(3,4), x(3), y(4))
    x = [1.0_dp, 2.0_dp, 3.0_dp]
    y = [1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp]
    A_ref = 0.0_dp
    call dger_dc(alpha, A_ref, x, y)

#ifdef RECLU_BENCH_HAS_BLAS
    A = 0.0_dp; call dger(3,4,alpha,x,1,y,1,A,3)
    call assert_close("dger",         A, A_ref, check_tol)
#endif
#ifdef RECLU_BENCH_HAS_DGER_C
    A = 0.0_dp; call dger_c(alpha, A, x, y)
    call assert_close("dger_c",       A, A_ref, check_tol)
#endif
    A = 0.0_dp; call dger_nested(alpha,A,x,y);  call assert_close("dger_nested",  A, A_ref, check_tol)
    A = 0.0_dp; call dger_col(alpha,A,x,y);     call assert_close("dger_col",     A, A_ref, check_tol)
    A = 0.0_dp; call dger_dc(alpha,A,x,y);      call assert_close("dger_dc",      A, A_ref, check_tol)
    A = 0.0_dp; call dger_forall(alpha,A,x,y);  call assert_close("dger_forall",  A, A_ref, check_tol)
    A = 0.0_dp; call dger_arr(alpha,A,x,y);     call assert_close("dger_arr",     A, A_ref, check_tol)
    A = 0.0_dp; call dger_elem(alpha,A,x,y);    call assert_close("dger_elem",    A, A_ref, check_tol)
    A = 0.0_dp; call dger_pack(alpha,A,x,y);    call assert_close("dger_pack",    A, A_ref, check_tol)
    A = 0.0_dp; call dger_mm(alpha,A,x,y);      call assert_close("dger_mm",      A, A_ref, check_tol)
    A = 0.0_dp; call dger_reshape(alpha,A,x,y); call assert_close("dger_reshape", A, A_ref, check_tol)
    print '(A)', "All correctness checks passed."
    deallocate(A, A_ref, x, y)
    print '()'

    ! --- Benchmark sweep ---
    ! One result per line: n, kernel name, GFLOP/s, the auto-scaled iteration
    ! count, and the total elapsed time.
    write(*, '(A6, 2X, A, T28, A9, 2X, A12, 2X, A12)') &
        "n", "kernel", "GFLOP/s", "iters", "time(s)"
    write(*, '(A)') repeat('-', 64)

    do k = 1, size(sizes)
        n = sizes(k)
        allocate(A(n,n), x(n), y(n))
        do i = 1, n
            x(i) = real(i, dp)
            y(i) = real(i, dp)
        end do

#ifdef RECLU_BENCH_HAS_BLAS
        call report(n, "dger",         bench_blas(n, n, alpha, A, n, x, 1, y, 1))
#endif
#ifdef RECLU_BENCH_HAS_DGER_C
        call report(n, "dger_c",       bench(dger_c,      alpha, A, x, y))
#endif
        call report(n, "dger_nested",  bench(dger_nested,  alpha, A, x, y))
        call report(n, "dger_col",     bench(dger_col,     alpha, A, x, y))
        call report(n, "dger_dc",      bench(dger_dc,      alpha, A, x, y))
        call report(n, "dger_forall",  bench(dger_forall,  alpha, A, x, y))
        call report(n, "dger_arr",     bench(dger_arr,     alpha, A, x, y))
        call report(n, "dger_elem",    bench(dger_elem,    alpha, A, x, y))
        call report(n, "dger_pack",    bench(dger_pack,    alpha, A, x, y))
        call report(n, "dger_mm",      bench(dger_mm,      alpha, A, x, y))
        call report(n, "dger_reshape", bench(dger_reshape, alpha, A, x, y))
        print '()'

        deallocate(A, x, y)
    end do

contains

    subroutine report(n, name, gflops)
        integer,          intent(in) :: n
        character(len=*), intent(in) :: name
        real(dp),         intent(in) :: gflops
        write(*, '(I6, 2X, A, T28, F9.2, 2X, I12, 2X, ES12.3)') &
            n, name, gflops, last_reps, last_time
    end subroutine

    real(dp) function bench(routine, alpha, a, x, y)
        procedure(rank1_update_kernel) :: routine
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer(int64) :: t0, t1, rate
        integer        :: reps, i
        real(dp)       :: elapsed
        reps = 1
        do
            a = 0.0_dp
            call system_clock(t0, rate)
            do i = 1, reps
                call routine(alpha, a, x, y)
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= 0.5_dp) exit
            reps = reps * 2
        end do
        last_reps = reps
        last_time = elapsed
        bench = 2.0_dp * size(a,1) * size(a,2) * reps / (elapsed * 1.0e9_dp)
    end function

#ifdef RECLU_BENCH_HAS_BLAS
    ! Uses the full BLAS calling convention so non-unit incx/incy need no copy.
    real(dp) function bench_blas(m, n, alpha, a, lda, x, incx, y, incy)
        integer,  intent(in)    :: m, n, incx, incy, lda
        real(dp), intent(in)    :: alpha, x(*), y(*)
        real(dp), intent(inout) :: a(lda,*)
        integer(int64) :: t0, t1, rate
        integer        :: reps, i
        real(dp)       :: elapsed
        reps = 1
        do
            a(1:m, 1:n) = 0.0_dp
            call system_clock(t0, rate)
            do i = 1, reps
                call dger(m, n, alpha, x, incx, y, incy, a, lda)
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= 0.5_dp) exit
            reps = reps * 2
        end do
        last_reps = reps
        last_time = elapsed
        bench_blas = 2.0_dp * m * n * reps / (elapsed * 1.0e9_dp)
    end function
#endif

    subroutine assert_close(name, got, expected, tol)
        character(*), intent(in) :: name
        real(dp), intent(in) :: got(:,:), expected(:,:), tol
        real(dp) :: err
        err = maxval(abs(got - expected))
        if (err > tol) then
            write(*, '(A,1X,A,1X,ES12.5)') "FAIL:", trim(name), err
            error stop 1
        end if
    end subroutine

#ifdef RECLU_BENCH_HAS_DGER_C
    subroutine dger_c(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        call dger_c_ext(size(a,1), size(a,2), alpha, x, y, a, size(a,1))
    end subroutine
#endif

    ! Classic j-i nested loops
    subroutine dger_nested(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: i, j
        do j = 1, size(a,2)
            do i = 1, size(a,1)
                a(i,j) = a(i,j) + alpha * x(i) * y(j)
            end do
        end do
    end subroutine

    ! Column-wise: scale x by alpha*y(j), add to each column
    subroutine dger_col(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: j
        do j = 1, size(a,2)
            a(:,j) = a(:,j) + (alpha * y(j)) * x
        end do
    end subroutine

    ! do concurrent loops
    subroutine dger_dc(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: i, j
        do concurrent (i=1:size(a,1), j=1:size(a,2))
            a(i,j) = a(i,j) + alpha * x(i) * y(j)
        end do
    end subroutine

    ! forall (obsolescent, included for comparison)
    subroutine dger_forall(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: i, j
        forall (i=1:size(a,1), j=1:size(a,2))
            a(i,j) = a(i,j) + alpha * x(i) * y(j)
        end forall
    end subroutine

    ! array syntax with spread
    subroutine dger_arr(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        a = a + alpha * spread(x, 2, size(a,2)) &
                      * spread(y, 1, size(a,1))
    end subroutine

    ! elemental function applied to spread temporaries
    subroutine dger_elem(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        a = rank1_elem(a, alpha, spread(x, 2, size(a,2)), spread(y, 1, size(a,1)))
    end subroutine

    elemental real(dp) function rank1_elem(aij, alpha, xi, yj)
        real(dp), intent(in) :: aij, alpha, xi, yj
        rank1_elem = aij + alpha * xi * yj
    end function

    ! array constructor + reshape
    subroutine dger_pack(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        integer :: i, j, m, n
        m = size(a,1); n = size(a,2)
        a = a + alpha * reshape([((x(i)*y(j), i=1,m), j=1,n)], [m,n])
    end subroutine

    ! Wrapper for procedure-argument compatibility; target attribute on
    ! dummy arguments is not part of the abstract interface.
    subroutine dger_mm(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        call dger_mm_impl(alpha, a, x, y)
    end subroutine

    ! matmul via pointer reshape (avoids temporary allocation)
    subroutine dger_mm_impl(alpha, a, x, y)
        real(dp), intent(in)           :: alpha
        real(dp), intent(in),   target :: x(:), y(:)
        real(dp), intent(inout)        :: a(:,:)
        real(dp), pointer :: x2(:,:), y2T(:,:)
        x2 (1:size(x), 1:1      ) => x
        y2T(1:1,       1:size(y)) => y
        a = a + alpha * matmul(x2, y2T)
    end subroutine

    ! matmul with reshape + transpose
    subroutine dger_reshape(alpha, a, x, y)
        real(dp), intent(in)    :: alpha, x(:), y(:)
        real(dp), intent(inout) :: a(:,:)
        associate(x2 => reshape(x, [size(x), 1]), &
                  y2 => reshape(y, [size(y), 1]))
            a = a + alpha * matmul(x2, transpose(y2))
        end associate
    end subroutine

end program
