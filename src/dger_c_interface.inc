! Explicit interface for dger_c, the external C rank-1 update kernel
! (src/dger.cpp, symbol dger_c_) -- a plain external subroutine, no bind(c)
! wrapper. Shape matches rank1_update_kernel. The including scope provides `dp`.
    interface
        subroutine dger_c(m, n, a, lda, x, y, incy)
            import :: dp
            integer,  intent(in)    :: m, n, lda, incy
            real(dp), intent(in)    :: x(m), y(*)
            real(dp), intent(inout) :: a(lda,*)
        end subroutine
    end interface
