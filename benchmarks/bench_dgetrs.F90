!! Micro-benchmark for reclu's LU triangular solver (reclu_solve / reclu_dgetrs).
!!
!! Compares:
!!   * reclu_dgetrs   : C++ SIMD LU solve (vectorized 1/U(k,k), 4-pivot blocking,
!!                      RHS-in-SIMD-lanes, BLAS DTRSM crossover for large n*nrhs)
!!   * reclu_dgetrs_f : pure-Fortran 4-pivot blocked + 4-RHS jammed LU solve
!!   * scalar_dgetrs  : plain scalar Fortran reference solve
!!   * lapack_dgetrs  : vendor LAPACK DGETRS (when RECLU_BENCH_HAS_LAPACK=1)
!!
!! Usage: bench_dgetrs [--min-time SECONDS] [START STOP STRIDE]
program bench_dgetrs
    use iso_fortran_env, only: dp => real64, int64
    use reclu,         only: reclu_lu, reclu_solve
    use reclu_fortran, only: reclu_dgetrs_f
    use reclu_benchmark_utils, only: parse_args, inclusive_range, next_reps, &
        configure_accelerate_threading
    implicit none

    integer, allocatable :: sizes(:), default_sizes(:)
    integer, parameter   :: nrhs_list(*) = [1, 2, 4, 8, 16, 32]
    real(dp) :: min_time

    integer :: i, r, n, nrhs
    real(dp) :: gf_reclu, gf_fortran, gf_scalar, gf_lapack, flops
    real(dp), allocatable :: A(:,:), B0(:,:)
    integer,  allocatable :: ipiv(:)
    integer :: info

#ifdef RECLU_BENCH_HAS_LAPACK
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
#endif

    abstract interface
        subroutine solve_proc(trans, n, nrhs, a, lda, ipiv, b, ldb, info)
            import :: dp
            character(len=*), intent(in)    :: trans
            integer,          intent(in)    :: n, nrhs, lda, ldb
            real(dp),         intent(in)    :: a(lda, *)
            integer,          intent(in)    :: ipiv(*)
            real(dp),         intent(inout) :: b(ldb, *)
            integer,          intent(out)   :: info
        end subroutine solve_proc
    end interface

    default_sizes = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
    call parse_args(default_sizes, sizes, min_time)
    call configure_accelerate_threading()

    write(*, '(A)') "=== TRANS='N' (A * X = B) ==="
    call run_sweep('N')
    write(*, '(A)') ""
    write(*, '(A)') "=== TRANS='T' (A^T * X = B) ==="
    call run_sweep('T')

contains

    subroutine run_sweep(trans)
        character(len=1), intent(in) :: trans

#ifdef RECLU_BENCH_HAS_LAPACK
        write(*, '(A6, 2X, A5, 2X, A12, 2X, A12, 2X, A12, 2X, A12, 2X, A9, 2X, A9)') &
            "n", "nrhs", "reclu(GF/s)", "fort(GF/s)", "scalar(GF/s)", "lapack(GF/s)", "vs_lap", "vs_fort"
        write(*, '(A)') repeat('-', 90)
#else
        write(*, '(A6, 2X, A5, 2X, A12, 2X, A12, 2X, A12, 2X, A9)') &
            "n", "nrhs", "reclu(GF/s)", "fort(GF/s)", "scalar(GF/s)", "vs_fort"
        write(*, '(A)') repeat('-', 66)
#endif

        do r = 1, size(nrhs_list)
            nrhs = nrhs_list(r)
            do i = 1, size(sizes)
                n = sizes(i)
                allocate(A(n, n), B0(n, nrhs), ipiv(n))
                call random_number(A)
                A = 2.0_dp * A - 1.0_dp
                block
                    integer :: d
                    do d = 1, n
                        A(d, d) = A(d, d) + 2.0_dp
                    end do
                end block
                call random_number(B0)
                B0 = 2.0_dp * B0 - 1.0_dp

                call reclu_lu(n, n, A, n, ipiv, info)
                if (info /= 0) error stop 1

                flops = 2.0_dp * real(n, dp) * real(n, dp) * real(nrhs, dp)
                gf_reclu   = bench_one(reclu_solve,    trans, n, nrhs, A, ipiv, B0, flops)
                gf_fortran = bench_one(reclu_dgetrs_f, trans, n, nrhs, A, ipiv, B0, flops)
                gf_scalar  = bench_one(scalar_dgetrs,  trans, n, nrhs, A, ipiv, B0, flops)
#ifdef RECLU_BENCH_HAS_LAPACK
                gf_lapack = bench_one(dgetrs, trans, n, nrhs, A, ipiv, B0, flops)
                write(*, '(I6, 2X, I5, 2X, F12.3, 2X, F12.3, 2X, F12.3, 2X, F12.3, 2X, F8.2, A, 2X, F8.2, A)') &
                    n, nrhs, gf_reclu, gf_fortran, gf_scalar, gf_lapack, &
                    gf_reclu / gf_lapack, "x", gf_reclu / gf_fortran, "x"
#else
                write(*, '(I6, 2X, I5, 2X, F12.3, 2X, F12.3, 2X, F12.3, 2X, F8.2, A)') &
                    n, nrhs, gf_reclu, gf_fortran, gf_scalar, gf_reclu / gf_fortran, "x"
#endif
                deallocate(A, B0, ipiv)
            end do
            write(*, '()')
        end do
    end subroutine run_sweep

    real(dp) function bench_one(routine, trans, n, nrhs, A, ipiv, B0, flops)
        procedure(solve_proc) :: routine
        character(len=1), intent(in) :: trans
        integer,  intent(in) :: n, nrhs
        real(dp), intent(in) :: A(n, n), B0(n, nrhs), flops
        integer,  intent(in) :: ipiv(n)

        real(dp), allocatable :: Bbuf(:,:,:)
        integer(int64) :: t0, t1, rate
        integer :: ring, batches, b, k, inf
        real(dp) :: elapsed, total_s
        integer(int64) :: bytes_per_b

        bytes_per_b = int(n, int64) * int(nrhs, int64) * 8_int64
        ring = int(max(1_int64, min(128_int64, (1024_int64 * 1024_int64) / max(1_int64, bytes_per_b))))
        allocate(Bbuf(n, nrhs, ring))

        do k = 1, ring
            Bbuf(:, :, k) = B0
        end do
        call routine(trans, n, nrhs, A, n, ipiv, Bbuf(:, :, 1), n, inf)
        if (inf /= 0) error stop 2

        batches = 1
        do
            total_s = 0.0_dp
            do b = 1, batches
                do k = 1, ring
                    Bbuf(:, :, k) = B0
                end do
                call system_clock(t0, rate)
                do k = 1, ring
                    call routine(trans, n, nrhs, A, n, ipiv, Bbuf(:, :, k), n, inf)
                end do
                call system_clock(t1)
                total_s = total_s + real(t1 - t0, dp) / real(rate, dp)
            end do
            elapsed = total_s
            if (elapsed >= min_time .or. batches >= 100000) exit
            batches = next_reps(batches, elapsed, min_time)
        end do

        bench_one = flops * real(batches, dp) * real(ring, dp) / (elapsed * 1.0e9_dp)
        deallocate(Bbuf)
    end function bench_one

    subroutine scalar_dgetrs(trans, n, nrhs, A, lda, ipiv, B, ldb, info)
        character(len=*), intent(in)    :: trans
        integer,          intent(in)    :: n, nrhs, lda, ldb
        real(dp),         intent(in)    :: A(lda, *)
        integer,          intent(in)    :: ipiv(*)
        real(dp),         intent(inout) :: B(ldb, *)
        integer,          intent(out)   :: info
        integer :: r, i, k, ip
        real(dp) :: tmp, xk, s

        info = 0
        if (trans(1:1) == 'N' .or. trans(1:1) == 'n') then
            do r = 1, nrhs
                do i = 1, n
                    ip = ipiv(i)
                    if (ip /= i) then
                        tmp = B(i, r); B(i, r) = B(ip, r); B(ip, r) = tmp
                    end if
                end do
                do k = 1, n
                    xk = B(k, r)
                    if (xk /= 0.0_dp) then
                        do i = k + 1, n
                            B(i, r) = B(i, r) - A(i, k) * xk
                        end do
                    end if
                end do
                do k = n, 1, -1
                    xk = B(k, r) / A(k, k)
                    B(k, r) = xk
                    if (xk /= 0.0_dp) then
                        do i = 1, k - 1
                            B(i, r) = B(i, r) - A(i, k) * xk
                        end do
                    end if
                end do
            end do
        else
            do r = 1, nrhs
                do k = 1, n
                    s = B(k, r)
                    do i = 1, k - 1
                        s = s - A(i, k) * B(i, r)
                    end do
                    B(k, r) = s / A(k, k)
                end do
                do k = n, 1, -1
                    s = B(k, r)
                    do i = k + 1, n
                        s = s - A(i, k) * B(i, r)
                    end do
                    B(k, r) = s
                end do
                do i = n, 1, -1
                    ip = ipiv(i)
                    if (ip /= i) then
                        tmp = B(i, r); B(i, r) = B(ip, r); B(ip, r) = tmp
                    end if
                end do
            end do
        end if
    end subroutine scalar_dgetrs

end program bench_dgetrs
