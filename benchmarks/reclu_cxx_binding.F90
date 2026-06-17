! Thin Fortran wrapper around the C ABI exported by the C++ reclu_lu so
! that bench_lu.F90 can time it via the same lu_factor_proc procedure-pointer
! interface used for the Fortran implementation and LAPACK dgetrf.
!
! The C++ function passes m, n, lda by value and ipiv/info by pointer, which
! does not match Fortran's default pass-by-reference convention.  The bind(c)
! interface block below describes those by-value scalars explicitly; the
! public wrapper reclu_lu_cxx then converts from the default-integer arguments
! expected by lu_factor_proc into the c_int temporaries required by bind(c).
!
! Assumption: c_int == kind(0) on the target (true on all common LP64/LLP64
! systems).  ipiv is passed directly without copying because integer and
! integer(c_int) share the same storage layout under that assumption.
module reclu_cxx
    use iso_c_binding,  only: c_int, c_double
    use iso_fortran_env, only: dp => real64
    implicit none
    private
    public :: reclu_lu_cxx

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

contains

    subroutine reclu_lu_cxx(m, n, a, lda, ipiv, info)
        integer,  intent(in)    :: m, n, lda
        real(dp), intent(inout) :: a(lda, n)
        integer,  intent(inout) :: ipiv(*)
        integer,  intent(out)   :: info
        integer(c_int) :: cm, cn, clda, cinfo

        cm   = int(m,   c_int)
        cn   = int(n,   c_int)
        clda = int(lda, c_int)
        call reclu_lu_impl(cm, cn, a, clda, ipiv, cinfo)
        info = int(cinfo)
    end subroutine

end module reclu_cxx
