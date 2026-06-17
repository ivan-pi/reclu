module recfac
    use, intrinsic :: iso_fortran_env, only: dp => real64
    use reclu, only: reclu_lu
    implicit none
    private

    public :: reclu

contains

    subroutine apply_permutation(m, n, P, A, lda, thread)
        integer, intent(in) :: m, n, lda
        integer, intent(in) :: P(m)
        real(dp), intent(inout) :: A(lda, n)
        logical, intent(in) :: thread

        if (thread) then
            call apply_par(m, n, P, A, lda)
        else
            call apply_seq(m, n, P, A, lda)
        end if

    contains

        subroutine apply_seq(m, n, P, A, lda)
            integer, intent(in) :: m, n, lda
            integer, intent(in) :: P(m)
            real(dp), intent(inout) :: A(lda, n)
            integer :: i, j, ip
            real(dp) :: tmp

            do i = 1, m
                ip = P(i)
                if (ip == i) cycle
                !$omp simd private(tmp)
                do j = 1, n
                    tmp = A(i,j)
                    A(i,j) = A(ip,j)
                    A(ip,j) = tmp
                end do
            end do
        end subroutine

        subroutine apply_par(m, n, P, A, lda)
            integer, intent(in) :: m, n, lda
            integer, intent(in) :: P(m)
            real(dp), intent(inout) :: A(lda, n)

            integer :: i, j, batchsize, ip
            real(dp) :: tmp

            batchsize = (2000 + m - 1) / m

            !$omp parallel do schedule(static, batchsize)
            do j = 1, n
                do i = 1, m
                    ip = P(i)
                    tmp = A(i,j)
                    A(i,j) = A(ip,j)
                    A(ip,j) = tmp
                end do
            end do
        end subroutine
    end subroutine apply_permutation


    recursive subroutine rkernel(m, n, A, lda, pivot, ipiv, info, blocksize, thread)
        integer, intent(in) :: m, n, lda
        real(dp), intent(inout) :: A(lda, n)
        logical, intent(in) :: pivot
        integer, intent(inout) :: ipiv(n)
        integer, intent(inout) :: info
        integer, intent(in) :: blocksize
        logical, intent(in) :: thread

        integer :: n1, n2, m2, pinfo

        if (n <= max(blocksize, 1)) then
            call reclu_lu(m, n, A, lda, ipiv, info)
            return
        end if

        n1 = nsplit(n, kind(A))
        n2 = n - n1
        m2 = m - n1

        !   [ A11 ]   [ L11 ]
        ! P [     ] = [     ] U11
        !   [ A21 ]   [ L21 ]
        call rkernel(m, n1, A, lda, pivot, ipiv, info, blocksize, thread)

        ! [ A12 ]    [ P1 ] [ A12 ]
        ! [     ] <- [    ] [     ]
        ! [ A22 ]    [ 0  ] [ A22 ]
        if (pivot) call apply_permutation(n1, n2, ipiv, A(1, n1+1), lda, thread)

        ! A12 = L11 U12  =>  U12 = L11 \ A12
        call ldiv(n1, n2, A, lda, A(1, n1+1), lda, thread)

        ! Schur complement:
        ! A'22 = A22 - L21 U12
        call schur_complement(m2, n2, n1, A(n1+1, 1), lda, A(1, n1+1), lda, A(n1+1, n1+1), lda, thread)

        pinfo = info

        ! P2 A22 = L22 U22
        call rkernel(m2, n2, A(n1+1, n1+1), lda, pivot, ipiv(n1+1:n), info, blocksize, thread)

        ! A21 <- P2 A21
        if (pivot) call apply_permutation(n2, n1, ipiv(n1+1:n), A(n1+1, 1), lda, thread)

        if (info /= pinfo) info = info + n1

        if (pivot) ipiv(n1+1:n) = ipiv(n1+1:n) + n1

    end subroutine rkernel

    pure function nsplit(n, sz)
        integer, intent(in) :: n, sz
        integer :: nsplit, k, k2
        k = max(2, 128 / sz )
        k2 = k / 2
        if (n > k) then
            nsplit = (n + k2) / k * k2
        else
            nsplit = n / 2
        end if
    end function nsplit

    subroutine schur_complement(m, n, k, A, lda, B, ldb, C, ldc, thread)
        integer, intent(in) :: m, n, k, lda, ldb, ldc
        real(dp), intent(in) :: A(lda, k), B(ldb, n)
        real(dp), intent(inout) :: C(ldc, n)
        logical, intent(in) :: thread

        real(dp), parameter :: alpha = -1.0_dp
        real(dp), parameter :: beta  = 1.0_dp

        external :: dgemm

        call dgemm('N', 'N', m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)
    end subroutine schur_complement

    ! Back-substitution, Solve A X = B
    ! where A is unit lower-triangular
    subroutine ldiv(m, n, A, lda, B, ldb, thread)
        integer, intent(in) :: m, n, lda, ldb
        real(dp), intent(in) :: A(lda, m)    ! Unit Lower-Triangular
        real(dp), intent(inout) :: B(ldb, n)
        logical, intent(in) :: thread

        real(dp), parameter :: alpha = 1.0_dp

        external :: dtrsm

        call dtrsm('L','L','N','U', m, n, alpha, A, lda, B, ldb)
    end subroutine ldiv

    subroutine recursive_lu(m, n, A, lda, pivot, mnmin, ipiv, info, blocksize, thread)
        integer, intent(in) :: m, n, lda, mnmin
        real(dp), intent(inout) :: A(lda, n)
        logical, intent(in) :: pivot
        integer, intent(inout) :: ipiv(mnmin), info
        integer, intent(in) :: blocksize
        logical, intent(in), optional :: thread

        integer, parameter :: L2_CACHE_SIZE = 262144

        ! We assume that kind(A) matches the size of a real(dp) element in bytes.
        if (present(thread)) then
            if (thread) then
                if (m * n * kind(A) > 0.92 * L2_CACHE_SIZE) then
                    call recurse(m, n, A, lda, pivot, mnmin, ipiv, info, blocksize, .true.)
                    return
                end if
            end if
        end if

        call recurse(m, n, A, lda, pivot, mnmin, ipiv, info, blocksize, .false.)

    contains

        subroutine recurse(m, n, A, lda, pivot, mnmin, ipiv, info, blocksize, thread)
            integer, intent(in) :: m, n, lda, mnmin
            real(dp), intent(inout) :: A(lda, n)
            logical, intent(in) :: pivot
            integer, intent(inout) :: ipiv(mnmin), info
            integer, intent(in) :: blocksize
            logical, intent(in) :: thread

            call rkernel(m, mnmin, A, lda, pivot, ipiv, info, blocksize, thread)

            if (m < n) then ! wide matrix
                if (pivot) call apply_permutation(m, n-m, ipiv, A(1, m+1), lda, thread)
                call ldiv(m, n-m, A, lda, A(1, m+1), lda, thread)
            end if
        end subroutine

    end subroutine recursive_lu

    subroutine reclu(m, n, A, lda, ipiv, info, pivot, thread, check, blocksize, threshold)
        integer, intent(in) :: m, n, lda
        real(dp), intent(inout) :: A(lda, n)
        integer, intent(inout) :: ipiv(min(m,n))
        integer, intent(out) :: info
        logical, intent(in), optional :: pivot, thread, check
        integer, intent(in), optional :: blocksize, threshold

        logical :: pivot_, thread_, check_
        integer :: blocksize_, threshold_
        integer :: i, mnmin

        info = 0
        pivot_ = .true.
        if (present(pivot)) pivot_ = pivot
        thread_ = .false.
        if (present(thread)) thread_ = thread
        check_ = .false.
        if (present(check)) check_ = check

        if (present(blocksize)) then
            blocksize_ = blocksize
        else
            if (m * n > 40000) then
                blocksize_ = 8
            else
                blocksize_ = 16
            end if
        end if

        threshold_ = 48
        if (present(threshold)) threshold_ = threshold

        mnmin = min(m, n)

        do i = 1, mnmin
            ipiv(i) = i
        end do

        if (mnmin > threshold_) then
            call recursive_lu(m, n, A, lda, pivot_, mnmin, ipiv, info, blocksize_, thread_)
        else
            call reclu_lu(m, n, A, lda, ipiv, info)
        end if

        if (check_) then
            error stop "Not implemented."
        end if

    end subroutine reclu

end module recfac
