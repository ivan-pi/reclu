! Apple Accelerate's threading control (thread_api.h). BLASSetThreading sets the
! mode and returns 0 on success (nonzero on failure); BLASGetThreading takes no
! argument and returns the current mode. The enum mirrors BLASThreading_t -- note
! Accelerate offers only a binary choice (single- vs multi-threaded), not an
! explicit thread count.
!
! Each function loads iso_c_binding itself, so this file is self-contained: it
! can be included into any specification part without the host scope first
! providing c_int.
    enum, bind(c)
        enumerator :: BLAS_THREADING_MULTI_THREADED = 0
        enumerator :: BLAS_THREADING_SINGLE_THREADED
        enumerator :: BLAS_THREADING_MAX_OPTIONS
    end enum

    interface
        function BLASSetThreading(threading) result(status) &
                bind(c, name="BLASSetThreading")
            use, intrinsic :: iso_c_binding, only: c_int
            integer(c_int), value :: threading
            integer(c_int) :: status
        end function
        function BLASGetThreading() result(threading) &
                bind(c, name="BLASGetThreading")
            use, intrinsic :: iso_c_binding, only: c_int
            integer(c_int) :: threading
        end function
    end interface
