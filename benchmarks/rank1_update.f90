program rank1_update
    implicit none
    real :: A(3,4)
    real :: x(3), y(4)
    real :: alpha
    integer :: i

    alpha = 1.0
    x = [1,2,3]
    y = [1,2,3,4]

    A = 0
    call sger_dc(alpha,A,x,y)
    print '(4(F8.3))', (A(i,:), i=1,3)
    print '()'

    A = 0
    call sger_arr(alpha,A,x,y)
    print '(4(F8.3))', (A(i,:), i=1,3)
    print '()'

    A = 0
    call sger_mm(alpha,A,x,y)
    print '(4(F8.3))', (A(i,:), i=1,3)
    print '()'

    A = 0
    call sger_reshape(alpha,A,x,y)
    print '(4(F8.3))', (A(i,:), i=1,3)

contains

    ! do concurrent loops
    subroutine sger_dc(alpha,a,x,y)
        real, intent(in) :: alpha, x(:), y(:)
        real, intent(inout) :: a(:,:)
        integer :: i, j
        do concurrent(i=1:size(a,1),j=1:size(a,2))
            a(i,j) = a(i,j) + alpha * x(i) * y(j)
        end do
    end subroutine

    ! array syntax with spread
    subroutine sger_arr(alpha,a,x,y)
        real, intent(in) :: alpha, x(:), y(:)
        real, intent(inout) :: a(:,:)
        a = a + alpha * spread(x,2,size(a,2)) &
                      * spread(y,1,size(a,1))
    end subroutine

    ! matmul with pointer reshape
    subroutine sger_mm(alpha,a,x,y)
        real, intent(in) :: alpha
        real, intent(in), target :: x(:), y(:)
        real, intent(inout) :: a(:,:)
        real, pointer :: x2(:,:), y2T(:,:)
        x2(1:size(x),1:1) => x
        y2T(1:1,1:size(y)) => y
        a = a + alpha * matmul(x2,y2T)
    end subroutine

    ! matmul with reshape + transpose
    subroutine sger_reshape(alpha,a,x,y)
        real, intent(in) :: alpha
        real, intent(in) :: x(:), y(:)
        real, intent(inout) :: a(:,:)
        associate(x2 => reshape(x,shape=[size(x),1]), &
                  y2 => reshape(y,shape=[size(y),1]))
            a = a + alpha * matmul(x2,transpose(y2))
        end associate
    end subroutine

end program
