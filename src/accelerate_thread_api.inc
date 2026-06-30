! Apple Accelerate's threading control (thread_api.h). BLASSetThreading sets the
! mode and returns 0 on success (nonzero on failure); BLASGetThreading takes no
! argument and returns the current mode. The enumerators mirror Accelerate's
! "enum BLAS_THREADING : unsigned int"; the values (0, 1, 2) are small and fit a
! c_int, so the signed bind(c) enum interoperates fine. Note Accelerate offers
! only a binary choice (single- vs multi-threaded), not an explicit thread count.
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
