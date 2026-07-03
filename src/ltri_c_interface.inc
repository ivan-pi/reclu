! Explicit interface for ltri_solve_c, the external blocked triangular-solve
! kernel (src/ltri.cpp, symbol ltri_solve_c_) -- a plain external subroutine, no
! bind(c) wrapper. Shape matches reclu_recursive:ltri_solve. The including scope
! provides `dp`.
    interface
        subroutine ltri_solve_c(t, r, a, lda, b, ldb)
            import :: dp
            integer,  intent(in)    :: t, r, lda, ldb
            real(dp), intent(in)    :: a(lda,*)
            real(dp), intent(inout) :: b(ldb,*)
        end subroutine
    end interface
