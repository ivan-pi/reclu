! Explicit interface for the external rank-1 update kernel dger_c, implemented in
! src/dger.cpp directly under the Fortran ABI (by-reference arguments, exported
! as the symbol dger_c_ -- gfortran's default single trailing underscore). It is
! a plain external subroutine, not a bind(c) wrapper, so calling it costs one
! call rather than going through a Fortran adapter. The argument order matches
! the rank1_update_kernel shape (m, n, a, lda, x, y, incy), so dger_c can be
! selected as RECLU_RANK1_UPDATE and passed as a kernel actual argument like the
! other kernels in rank1_update_kernels.inc. The including scope must provide
! `dp` by host association.
    interface
        subroutine dger_c(m, n, a, lda, x, y, incy)
            import :: dp
            integer,  intent(in)    :: m, n, lda, incy
            real(dp), intent(in)    :: x(m), y(*)
            real(dp), intent(inout) :: a(lda,*)
        end subroutine
    end interface
