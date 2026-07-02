! Central home for reclu's BLAS surface.
!
! Every external BLAS routine the library calls is declared here, once, with
! an explicit interface (dgemm, dtrsm, idamax), so the callers -- the
! recursive LU drivers, the pivot kernels -- share a single set of
! declarations instead of each carrying its own interface block. (The LAPACK
! auxiliary DLASWP, used only by the vendor-reliant reclu_relapack driver,
! deliberately stays in that module -- reclu_blas carries no LAPACK dependency.)
!
! The module also hosts reclu's own replacements for BLAS routines whose
! vendor implementations fall short at the sizes the recursion produces.
! Currently that is ltri_solve, the specialized unit-lower triangular solve
! standing in for the one DTRSM case the LU drivers issue. Keeping the
! replacements next to the interfaces they shadow makes the substitution
! explicit: a caller picks `dtrsm` or `ltri_solve` from the same shelf.
!
! The base-case kernel of ltri_solve is selected at compile time via the
! RECLU_LTRI_KERNEL macro (mirroring RECLU_RANK1_UPDATE for the LU panel):
!   ltri_solve_rank1   right-looking rank-1 eliminations   [default]
!   ltri_solve_dot     left-looking dot-product form (TriangularSolve.jl-style
!                      register accumulation, one store per element)
! Both are complete solves in their own right and stay public so the
! micro-benchmark (bench_ltri_solve) and the unit tests can compare them.
#ifndef RECLU_LTRI_KERNEL
#define RECLU_LTRI_KERNEL ltri_solve_rank1
#endif
!
! ltri_solve wins over vendor DTRSM only up to some triangle order; past that
! the vendor's own blocked solve pulls ahead (its packing and register-blocked
! GEMM microkernel start paying off, and the DGEMM dependency reclu already
! links means calling DTRSM costs nothing extra). RECLU_LTRI_XOVER is that
! crossover: at orders >= it, ltri_solve hands the whole triangle to DTRSM
! instead of recursing. Read the crossover straight off bench_ltri_solve (the
! size where the dtrsm row overtakes ltri_solve) and set it here. The default,
! 0, disables delegation -- the recursion runs all the way down, matching the
! machine (an Nvidia Grace with sequential ArmPL) where vendor DTRSM never
! wins at the sizes the LU produces.
#ifndef RECLU_LTRI_XOVER
#define RECLU_LTRI_XOVER 0
#endif
!
! ltri_solve_blk is an alternative to the recursive ltri_solve: an iterative
! *blocked* solve in the libflame mould (FLA_Trsm_lln_blk_var1), sweeping the
! triangle in fixed RECLU_LTRI_BLK-wide block rows, each a single optimized
! DGEMM against the already-solved rows followed by an unblocked kernel on the
! b-by-b diagonal. It exists to be benchmarked against the recursion; the block
! width is this knob.
#ifndef RECLU_LTRI_BLK
#define RECLU_LTRI_BLK 16
#endif
module reclu_blas

    use, intrinsic :: iso_fortran_env, only: dp => real64
    implicit none
    private

    ! External BLAS routines (explicit interfaces below).
    public :: dgemm, dtrsm, idamax
    ! reclu's specialized unit-lower triangular solve (replaces the DTRSM
    ! 'L','L','N','U', alpha = 1 case; see the header comment on the routine),
    ! its two direct kernels, and their common interface (for benchmarks/tests
    ! that take the kernels as procedure arguments).
    public :: ltri_solve
    public :: ltri_solve_blk
    public :: ltri_solve_rank1, ltri_solve_dot
    public :: ltri_solve_proc

    abstract interface
        ! Common shape of ltri_solve and its direct kernels: solve L * X = B in
        ! place, L the t-by-t unit lower triangle stored strictly below the
        ! diagonal of A.
        subroutine ltri_solve_proc(t, r, A, lda, B, ldb)
            import :: dp
            integer, intent(in) :: t, r, lda, ldb
            real(dp), intent(in)    :: A(lda,*)
            real(dp), intent(inout) :: B(ldb,*)
        end subroutine ltri_solve_proc
    end interface

    ! Triangle order at or below which ltri_solve's direct kernel runs. 16
    ! matches the recursion's own splits (nsplit rounds to multiples of 8, so
    ! the drivers request orders 16, 32, 64, ... plus at most one ragged
    ! tail); it is also small enough that the triangle (1 KiB) stays
    ! L1-resident across the column-block sweeps of the kernel.
    integer, parameter :: LTRI_SOLVE_NB = 16

    ! Triangle order at or above which ltri_solve delegates to vendor DTRSM
    ! instead of recursing (see the RECLU_LTRI_XOVER note in the module header).
    ! <= 0 disables delegation; the comparison against it then folds away at
    ! compile time, so the recursion path pays nothing for the knob.
    integer, parameter :: LTRI_SOLVE_XOVER = RECLU_LTRI_XOVER

    ! Block-row width for the iterative blocked solve ltri_solve_blk. (Named
    ! _BSIZE, not _BLK, so it does not collide with the ltri_solve_blk
    ! procedure -- Fortran identifiers are case-insensitive.)
    integer, parameter :: LTRI_SOLVE_BSIZE = RECLU_LTRI_BLK

    interface
        ! General matrix-matrix product: C := alpha*op(A)*op(B) + beta*C.
        subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, &
                beta, c, ldc)
            import :: dp
            character, intent(in)    :: transa, transb
            integer,   intent(in)    :: m, n, k, lda, ldb, ldc
            real(dp),  intent(in)    :: alpha, beta
            real(dp),  intent(in)    :: a(lda, *), b(ldb, *)
            real(dp),  intent(inout) :: c(ldc, *)
        end subroutine dgemm

        ! Triangular solve with multiple RHS: B := alpha * op(A)^{-1} * B.
        subroutine dtrsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
            import :: dp
            character, intent(in)    :: side, uplo, transa, diag
            integer,   intent(in)    :: m, n, lda, ldb
            real(dp),  intent(in)    :: alpha
            real(dp),  intent(in)    :: a(lda, *)
            real(dp),  intent(inout) :: b(ldb, *)
        end subroutine dtrsm

        ! Index of the entry of largest magnitude in dx(1:n) (1-based).
        integer function idamax(n, dx, incx)
            import :: dp
            integer,  intent(in) :: n, incx
            real(dp), intent(in) :: dx(*)
        end function idamax
    end interface

contains

    ! Specialized triangular solve for the recursive LU drivers: the one DTRSM
    ! case they ever issue -- side 'L', uplo 'L', trans 'N', diag 'U',
    ! alpha = 1 -- computed in place, B := L^{-1} * B, with the
    ! unit-lower-triangular L stored in the strictly lower part of A (the
    ! diagonal and upper part are not read).
    !
    ! Motivation: vendor DTRSM is the weakest routine the recursion leans on.
    ! On an Nvidia Grace with sequential ArmPL the measured square DTRSM runs
    ! at 6.6-14 GFLOP/s for orders 16-50 while DGEMM does 20-30 GFLOP/s at the
    ! same sizes -- and the recursion calls DTRSM almost exclusively on such
    ! small triangles (orders 16, 32, 64, ...). So ltri_solve never hands a
    ! small triangle to the BLAS: triangles of order <= LTRI_SOLVE_NB are
    ! solved with one of the direct kernels below (RECLU_LTRI_KERNEL picks
    ! which), and larger ones are split so that all remaining work becomes
    ! one DGEMM per level (B2 := B2 - L21 * X1),
    ! which the BLAS runs at matrix-multiply speed. This mirrors
    ! TriangularSolve.jl (the solve behind RecursiveFactorization.jl) and
    ! ReLAPACK's recursive xTRSM.
    !
    ! At the top, once a triangle is large enough that the vendor's own blocked
    ! DTRSM is faster than this recursion (order >= LTRI_SOLVE_XOVER, machine-
    ! specific and disabled by default), the whole triangle is handed to DTRSM
    ! instead. Checking before the split means the vendor always gets the
    ! largest block -- its throughput rises with size, so delegating the whole
    ! order-t triangle beats recursing one level into two order-t/2 DTRSMs.
    !
    ! No argument checking is done (the callers validate once at their entry
    ! points), there is no alpha, and no division either: the unit diagonal
    ! makes the solve a pure sequence of rank-1 eliminations.
    !
    ! Solves L * X = B in place: B(1:t, 1:r) is overwritten with X, where L is
    ! the t-by-t unit lower triangle stored strictly below the diagonal of A.
    ! Equivalent to DTRSM('L','L','N','U', t, r, 1.0, A, lda, B, ldb).
    recursive subroutine ltri_solve(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer :: t1, t2

        if (t <= 0 .or. r <= 0) return

        if (t <= LTRI_SOLVE_NB) then
            ! Direct kernel, selected at compile time (RECLU_LTRI_KERNEL).
            call RECLU_LTRI_KERNEL(t, r, A, lda, B, ldb)
            return
        end if

        if (LTRI_SOLVE_XOVER > 0 .and. t >= LTRI_SOLVE_XOVER) then
            ! Large triangle: the vendor's blocked DTRSM is faster here. Both
            ! operands are compile-time constants when delegation is disabled
            ! (XOVER <= 0), so this whole branch folds away in that build.
            call dtrsm('L', 'L', 'N', 'U', t, r, 1.0_dp, A, lda, B, ldb)
            return
        end if

        ! Split L = [ L11  0  ; L21 L22 ] with t1 rounded to a multiple of 8
        ! (the same rounding as the LU drivers' nsplit, so their power-of-two
        ! triangle orders split into aligned halves all the way down):
        !   X1 = L11 \ B1, then B2 := B2 - L21*X1, then X2 = L22 \ B2.
        t1 = tsplit(t)
        t2 = t - t1

        call ltri_solve(t1, r, A, lda, B, ldb)
        call dgemm('N', 'N', t2, r, t1, -1.0_dp, &
            A(t1+1, 1), lda, B, ldb, 1.0_dp, B(t1+1, 1), ldb)
        call ltri_solve(t2, r, A(t1+1, t1+1), lda, B(t1+1, 1), ldb)
    end subroutine ltri_solve

    ! Iterative blocked solve, libflame's left-looking FLA_Trsm_lln_blk_var1.
    ! Same result and interface as ltri_solve; a different shape of the same
    ! unblocked+DGEMM combination, kept as a sibling so bench_ltri_solve can
    ! weigh it against the recursion.
    !
    ! The libflame algorithms referenced here (blk/unb var1..var4) are from
    ! https://github.com/flame/libflame/tree/master/src/blas/3/trsm/lln/flamec
    ! We adopt only their matrix *partitioning*, not FLAME's FLA_Obj machinery.
    ! They come in two families, along orthogonal axes:
    !
    !   * var1/var2 partition the triangle L into block rows (and B by rows).
    !     This is the family that turns the solve into GEMM + a small diagonal
    !     solve -- the reason blocked TRSM is fast -- so it is the one worth
    !     porting. var1 is left-looking (GEMM the already-solved rows into the
    !     current block, then solve it; implemented here). var2 is right-looking
    !     (solve the block, then GEMM it out of the rows below); the recursive
    !     ltri_solve above is the divide-and-conquer form of var2.
    !   * var3/var4 partition B by *columns* (the right-hand sides) and solve
    !     each column panel against the whole L. Since TRSM columns are
    !     independent, this decomposes nothing and creates no GEMM; it is only
    !     an outer cache-blocking of the RHS, useful when r is very large. Our
    !     r is modest (a panel width) and DGEMM already blocks the RHS
    !     internally, so var3/var4 are not ported. Their unblocked forms
    !     (unb_var3/var4, one column via TRSV) are just the r = 1 case the
    !     level-2 kernels below already handle in their column-tail loop.
    !
    ! Partition L into LTRI_SOLVE_BSIZE-wide block rows and sweep top to bottom.
    ! For the block at rows [i : i+b-1], with all rows above it (1 : i-1)
    ! already solved:
    !
    !   [ L00  0  ] [ X0 ]   [ B0 ]        X0 known
    !   [ L10 L11 ] [ X1 ] = [ B1 ]   =>   L11 X1 = B1 - L10 X0
    !
    !   B1 := B1 - L10 * X0          one DGEMM, (b x r) -= (b x i-1)(i-1 x r)
    !   X1 := tril(L11) \ B1         one unblocked kernel on the b x b diagonal
    !
    ! "Left-looking": the growing DGEMM gathers every prior contribution into
    ! B1 in one shot before the diagonal solve, so each B block is written once
    ! (unlike the recursion / right-looking form, which revisits trailing rows
    ! at every level). The DGEMM's reduction dimension K = i-1 grows toward t,
    ! so the bulk of the work lands in large, DGEMM-friendly calls; only the
    ! b x b diagonal ever touches the level-2 kernel. To get the right-looking
    ! var2 instead, solve the diagonal first and DGEMM the rows *below*.
    subroutine ltri_solve_blk(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer :: i, bs

        if (t <= 0 .or. r <= 0) return

        do i = 1, t, LTRI_SOLVE_BSIZE
            bs = min(LTRI_SOLVE_BSIZE, t - i + 1)
            if (i > 1) then
                ! B1 := B1 - L10 * X0  (X0 = already-solved rows 1:i-1).
                call dgemm('N', 'N', bs, r, i - 1, -1.0_dp, &
                    A(i, 1), lda, B, ldb, 1.0_dp, B(i, 1), ldb)
            end if
            ! X1 := tril(L11) \ B1 on the bs x bs diagonal block.
            call RECLU_LTRI_KERNEL(bs, r, A(i, i), lda, B(i, 1), ldb)
        end do
    end subroutine ltri_solve_blk

    ! Split point for the recursion: round t down to a multiple of 8, same
    ! formula as reclu_recursive's nsplit. Only reached for t > LTRI_SOLVE_NB.
    pure function tsplit(t) result(t1)
        integer, intent(in) :: t
        integer :: t1
        integer, parameter :: k = 16
        integer, parameter :: k2 = k / 2
        if (t >= k) then
            t1 = ((t + k2) / k) * k2
        else
            t1 = t / 2
        end if
    end function tsplit

    ! Direct forward substitution, right-looking (eager rank-1) form.
    !
    ! Works for any order t but is meant for t <= LTRI_SOLVE_NB. Over JB-wide
    ! blocks of right-hand-side columns: for each pivot row k the block rows
    ! below are updated with a rank-1 elimination,
    ! B(k+1:t, j:j+JB-1) -= A(k+1:t, k) * B(k, j:j+JB-1). The inner loop runs
    ! down a contiguous column (unit stride in both A and B) so it vectorizes,
    ! and the JB pivot-row values are scalars the compiler keeps in registers,
    ! giving JB independent FMA chains per vector of rows and amortizing each
    ! A(i,k) load over JB columns. The cost of the eager form: every B element
    ! is read *and written* back once per pivot above it (~t/2 read-modify-
    ! write sweeps per element); ltri_solve_dot below trades exactly this
    ! away. JB is a tuning knob; this kernel is also the slot where a NEON
    ! micro-kernel (a la dger_c) goes if the compiler's code proves not good
    ! enough.
    subroutine ltri_solve_rank1(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer, parameter :: JB = 4
        integer :: i, j, k, jend
        real(dp) :: b0, b1, b2, b3

        jend = r - mod(r, JB)
        do j = 1, jend, JB
            do k = 1, t - 1
                b0 = B(k, j)
                b1 = B(k, j+1)
                b2 = B(k, j+2)
                b3 = B(k, j+3)
                do i = k + 1, t
                    B(i, j)   = B(i, j)   - A(i, k) * b0
                    B(i, j+1) = B(i, j+1) - A(i, k) * b1
                    B(i, j+2) = B(i, j+2) - A(i, k) * b2
                    B(i, j+3) = B(i, j+3) - A(i, k) * b3
                end do
            end do
        end do

        do j = jend + 1, r
            do k = 1, t - 1
                b0 = B(k, j)
                do i = k + 1, t
                    B(i, j) = B(i, j) - A(i, k) * b0
                end do
            end do
        end do
    end subroutine ltri_solve_rank1

    ! Direct forward substitution, left-looking (lazy, dot-product) form --
    ! the strategy of TriangularSolve.jl's ldiv! kernels, in portable Fortran.
    !
    ! The solution rows are produced in RB-row blocks held in local
    ! accumulators (x0..x3, one RB-vector per RHS column of the JB-wide
    ! sweep). For each block:
    !   1. load the B block into the accumulators (its only full read);
    !   2. dot phase: fold in the updates from ALL previously solved rows,
    !      x -= A(rows, k) * B(k, col) for k < block start -- columns of A are
    !      read contiguously, the solved B row values are scalar broadcasts,
    !      and the accumulators never leave the register file;
    !   3. substitute within the RB x RB diagonal block on the accumulators;
    !   4. store the finished block (its only write).
    ! So each B element makes one load/store round trip instead of the ~t/2
    ! read-modify-write sweeps of the rank-1 form: same flops, about a third
    ! of the memory micro-ops, and the substitution recurrence runs through
    ! registers rather than store-to-load forwarding. RB and JB are tuning
    ! knobs; RB=8 keeps each accumulator at 4 NEON (2 AVX2) vector registers,
    ! 16 (8) in total for the block.
    subroutine ltri_solve_dot(t, r, A, lda, B, ldb)
        integer, intent(in) :: t, r, lda, ldb
        real(dp), intent(in)    :: A(lda,*)
        real(dp), intent(inout) :: B(ldb,*)

        integer, parameter :: RB = 8
        integer, parameter :: JB = 4
        real(dp) :: x0(RB), x1(RB), x2(RB), x3(RB)
        real(dp) :: b0, b1, b2, b3
        integer :: i0, ib, i, j, k, kk, jend

        jend = r - mod(r, JB)
        do j = 1, jend, JB
            do i0 = 1, t, RB
                ib = min(RB, t - i0 + 1)
                do i = 1, ib
                    x0(i) = B(i0+i-1, j)
                    x1(i) = B(i0+i-1, j+1)
                    x2(i) = B(i0+i-1, j+2)
                    x3(i) = B(i0+i-1, j+3)
                end do
                do k = 1, i0 - 1
                    b0 = B(k, j)
                    b1 = B(k, j+1)
                    b2 = B(k, j+2)
                    b3 = B(k, j+3)
                    do i = 1, ib
                        x0(i) = x0(i) - A(i0+i-1, k) * b0
                        x1(i) = x1(i) - A(i0+i-1, k) * b1
                        x2(i) = x2(i) - A(i0+i-1, k) * b2
                        x3(i) = x3(i) - A(i0+i-1, k) * b3
                    end do
                end do
                do kk = 1, ib - 1
                    b0 = x0(kk)
                    b1 = x1(kk)
                    b2 = x2(kk)
                    b3 = x3(kk)
                    do i = kk + 1, ib
                        x0(i) = x0(i) - A(i0+i-1, i0+kk-1) * b0
                        x1(i) = x1(i) - A(i0+i-1, i0+kk-1) * b1
                        x2(i) = x2(i) - A(i0+i-1, i0+kk-1) * b2
                        x3(i) = x3(i) - A(i0+i-1, i0+kk-1) * b3
                    end do
                end do
                do i = 1, ib
                    B(i0+i-1, j)   = x0(i)
                    B(i0+i-1, j+1) = x1(i)
                    B(i0+i-1, j+2) = x2(i)
                    B(i0+i-1, j+3) = x3(i)
                end do
            end do
        end do

        do j = jend + 1, r
            do i0 = 1, t, RB
                ib = min(RB, t - i0 + 1)
                do i = 1, ib
                    x0(i) = B(i0+i-1, j)
                end do
                do k = 1, i0 - 1
                    b0 = B(k, j)
                    do i = 1, ib
                        x0(i) = x0(i) - A(i0+i-1, k) * b0
                    end do
                end do
                do kk = 1, ib - 1
                    b0 = x0(kk)
                    do i = kk + 1, ib
                        x0(i) = x0(i) - A(i0+i-1, i0+kk-1) * b0
                    end do
                end do
                do i = 1, ib
                    B(i0+i-1, j) = x0(i)
                end do
            end do
        end do
    end subroutine ltri_solve_dot

end module reclu_blas
