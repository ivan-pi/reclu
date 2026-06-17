! Body of the chunked pivot search, shared by find_pivot_chunk8/16/32. The
! including function must define, before the include line:
!
!     integer, parameter :: clen = <block length>   ! 8, 16, 32, ...
!
! and have the signature `integer function ...(a, n) result(ip)`. Keeping clen a
! compile-time constant lets each block reduction fully unroll/vectorize, so the
! chunk lengths can be compared on equal footing.
        integer,  intent(in) :: n
        real(dp), intent(in) :: a(n)
        integer  :: i, k, rem, offset
        real(dp) :: aa, best, val

        ip = 0
        if (n < 1) return

        rem  = n - 1
        best = abs(a(1))
        ip   = 1

        if (n >= clen) then
            do i = 1, n - (clen - 1), clen
                val = chunk_amax(a(i:i+clen-1))
                if (val > best) then
                    best = val
                    ip   = i
                end if
            end do
            rem = n - i + 1

            ! chunk_find always succeeds for a well-formed (finite) input: best
            ! is exactly one of this block's magnitudes -- max selects an element
            ! and abs is recomputed identically, so the == match is exact. We
            ! assume finite input and skip the not-found guard.
            offset = chunk_find(a(ip:ip+clen-1), best)
            ip = offset + (ip - 1)
        end if

        ! Tail loop over the remaining < clen elements.
        !GCC$ unroll 0
        do k = n - rem, n
            aa = abs(a(k))
            if (aa > best) then
                ip   = k
                best = aa
            end if
        end do

    contains

        ! Largest magnitude in a clen-element block, as a max-reduction the
        ! compiler can vectorize.
        pure function chunk_amax(a) result(best)
            real(dp), intent(in) :: a(clen)
            real(dp) :: best
            integer  :: i
            best = 0.0_dp
            !$omp simd reduction(max: best)
            do i = 1, clen
                best = max(abs(a(i)), best)
            end do
        end function

        ! Index (1..clen) of the first block entry whose magnitude equals val, or
        ! 0 if none. val comes from chunk_amax over this same block, so the
        ! equality is exact.
        pure function chunk_find(a, val) result(idx)
            real(dp), intent(in) :: a(clen)
            real(dp), intent(in) :: val
            integer :: i, idx
            !GCC$ unroll 0
            do i = 1, clen
                if (abs(a(i)) == val) then
                    idx = i
                    return
                end if
            end do
            idx = 0
        end function
