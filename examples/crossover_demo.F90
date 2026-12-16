! Crossover example driver (Fortran API): compares unblocked micro-panel LU
! (`reclu_lu`) against recursively blocked LU (`reclu_rlu` with threshold=0)
! to show the matrix order where recursive blocking overtakes unblocked LU.
program crossover_demo_fortran
    use, intrinsic :: iso_fortran_env, only: dp => real64, int64
    use reclu,           only: reclu_lu, reclu_lu_flops
    use reclu_recursive, only: reclu_rlu
    implicit none

    integer, parameter :: blocksize = 24
    integer  :: n, crossover_n
    real(dp) :: g_unb, g_rec, ratio
    character(len=12) :: winner

    crossover_n = -1
    write(*, '(A6,2X,A12,2X,A12,2X,A10,2X,A)') &
        'n', 'reclu_lu', 'reclu_rlu*', 'speedup', 'winner'
    write(*, '(A)') repeat('-', 60)

    do n = 8, 160, 8
        g_unb = bench_unb(n)
        g_rec = bench_rec(n)
        ratio = g_rec / g_unb
        if (n <= blocksize) then
            winner = 'leaf (same)'
        else if (ratio > 1.0_dp) then
            winner = 'recursive'
            if (crossover_n < 0) crossover_n = n
        else
            winner = 'unblocked'
            crossover_n = -1
        end if
        write(*, '(I6,2X,F9.2,A,2X,F9.2,A,2X,F9.2,A,2X,A)') &
            n, g_unb, ' GF', g_rec, ' GF', ratio, 'x', trim(winner)
    end do

    print '()'
    print '(A)', '* reclu_rlu* uses forced recursion (blocksize=24, threshold=0).'
    if (crossover_n > 0) then
        write(*, '(A,I0,A)') &
            'Empirical crossover point: recursive blocking overtakes unblocked LU near n = ', &
            crossover_n, '.'
    end if

contains

    real(dp) function bench_unb(n) result(gflops)
        integer, intent(in) :: n
        real(dp), allocatable :: A0(:,:), pool(:,:,:)
        integer,  allocatable :: ipiv(:)
        integer(int64) :: t0, t1, rate
        integer  :: reps, r, info
        real(dp) :: elapsed, flops

        allocate(A0(n, n), ipiv(n))
        call random_number(A0); A0 = 2.0_dp * A0 - 1.0_dp
        allocate(pool(n, n, 1))
        pool(:, :, 1) = A0
        call reclu_lu(n, n, pool(:, :, 1), n, ipiv, info)
        flops = reclu_lu_flops(n, n)
        reps = 1
        do
            if (allocated(pool)) deallocate(pool)
            allocate(pool(n, n, reps))
            do r = 1, reps
                pool(:, :, r) = A0
            end do
            call system_clock(t0, rate)
            do r = 1, reps
                call reclu_lu(n, n, pool(:, :, r), n, ipiv, info)
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= 0.08_dp .or. reps >= 262144) exit
            reps = min(262144, max(reps * 2, &
                int(min(262144.0_dp, real(reps, dp) * 0.09_dp / max(elapsed, 1.0e-6_dp)))))
        end do
        gflops = flops * real(reps, dp) / (elapsed * 1.0e9_dp)
    end function

    real(dp) function bench_rec(n) result(gflops)
        integer, intent(in) :: n
        real(dp), allocatable :: A0(:,:), pool(:,:,:)
        integer,  allocatable :: ipiv(:)
        integer(int64) :: t0, t1, rate
        integer  :: reps, r, info
        real(dp) :: elapsed, flops

        allocate(A0(n, n), ipiv(n))
        call random_number(A0); A0 = 2.0_dp * A0 - 1.0_dp
        allocate(pool(n, n, 1))
        pool(:, :, 1) = A0
        call reclu_rlu(n, n, pool(:, :, 1), n, ipiv, info, &
            blocksize=blocksize, threshold=0)
        flops = reclu_lu_flops(n, n)
        reps = 1
        do
            if (allocated(pool)) deallocate(pool)
            allocate(pool(n, n, reps))
            do r = 1, reps
                pool(:, :, r) = A0
            end do
            call system_clock(t0, rate)
            do r = 1, reps
                call reclu_rlu(n, n, pool(:, :, r), n, ipiv, info, &
                    blocksize=blocksize, threshold=0)
            end do
            call system_clock(t1)
            elapsed = real(t1 - t0, dp) / real(rate, dp)
            if (elapsed >= 0.08_dp .or. reps >= 262144) exit
            reps = min(262144, max(reps * 2, &
                int(min(262144.0_dp, real(reps, dp) * 0.09_dp / max(elapsed, 1.0e-6_dp)))))
        end do
        gflops = flops * real(reps, dp) / (elapsed * 1.0e9_dp)
    end function

end program crossover_demo_fortran
