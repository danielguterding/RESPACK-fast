! SPDX-License-Identifier: GPL-3.0-only
! Small, uneven slabs exercise transfers and reductions without large data.
program check_screening_mpi
  use iso_fortran_env, only: real32, real64, int64
  use mpi
  use m_screening_mpi
  implicit none
  integer, parameter :: block = 8
  integer :: comm, rank, ranks, ierr, src, dest, i
  complex(real32), target :: c(7,5,3)
  complex(real32), contiguous, pointer :: p(:,:,:)
  complex(real64) :: z(7,5,3), reference(7,5,3), out(7,5,3,3)
  integer(int64), parameter :: n = 7_int64*5*3
  call MPI_Init(ierr)
  comm = MPI_COMM_WORLD
  call MPI_Comm_rank(comm, rank, ierr)
  call MPI_Comm_size(comm, ranks, ierr)
  if (ranks < 2) error stop 'use at least two MPI ranks'
  if (pair_capacity(1950,311) /= 606450) error stop 'incorrect pair capacity'
  if (pair_capacity(0,122) /= 1) error stop 'empty pair list'
  reference = reshape([(cmplx(i,-2*i,kind=real64), i=1,int(n))],shape(z))
  p => c
  z = (rank+1)*reference
  p = cmplx(z,kind=real32)
  src = modulo(rank-1,ranks)
  dest = modulo(rank+1,ranks)
  call states_sp(p,n,comm,dest,src,block)
  call states_dp(z,n,comm,dest,src,block)
  call check((src+1)*reference)
  call states_sp(p,n,comm,limit=block)
  call states_dp(z,n,comm,limit=block)
  call check(ranks*reference)
  z = (rank+1)*reference
  p = cmplx(z,kind=real32)
  if (rank == 0) then
    do i=1,ranks-1
      call states_sp(p(:,:,2),n/3,comm,dest=i,limit=block)
      call states_dp(z(:,:,2),n/3,comm,dest=i,limit=block)
    end do
  else
    call states_sp(p(:,:,2),n/3,comm,source=0,limit=block)
    call states_dp(z(:,:,2),n/3,comm,source=0,limit=block)
  end if
  out(:,:,:,1) = (rank+1)*reference
  out(:,:,2,1) = reference(:,:,2)
  call check(out(:,:,:,1))
  do i = 1,3
    out(:,:,:,i) = i*(rank+1)*reference
  end do
  call sum_response(out,size(out,kind=int64),comm,rank,limit=block)
  if (rank == 0) then
    do i=1,3
      if (any(out(:,:,:,i) /= (i*ranks*(ranks+1)/2)*reference)) error stop 'bad in-place reduction'
    end do
    call gamma_test(0.d0, 0.d0)
    call gamma_test(.7d0, .35d0)
    write(*,'(a,i0,a)') 'Passed screening MPI and Gamma checks with ',ranks,' ranks'
  end if
  call MPI_Finalize(ierr)
contains
  subroutine check(ref)
    complex(real64), intent(in) :: ref(:,:,:)
    if (any(z /= ref) .or. any(p /= ref)) error stop 'bad complex state transfer'
  end subroutine

  subroutine gamma_test(freq,wd)
    ! G=0 is in the middle. Construct a general complex response including
    ! unequal wings and compare via A X - I. Use LAPACK for this host test.
    real(real64), intent(in) :: freq,wd
    integer, parameter :: l=5, head=3
    integer :: g(3,l), u, j, k
    real(real64), parameter :: twopi=2*acos(-1.d0), eta=.05d0
    real(real64) :: b(3,3), q(l), w, err
    complex(real64) :: a(l,l), x(l,l), e(l,l), omega
    g = reshape([0,2,1, -1,0,1, 0,0,0, 2,0,0, 0,0,-1],[3,l])
    b = reshape([1.d0,.1d0,.2d0, 0.d0,2.d0,.1d0, 0.d0,0.d0,3.d0],[3,3])
    q = sqrt(sum(matmul(b,real(g,real64))**2,dim=1))
    q(head) = 1.d0
    e = 0.d0
    do j=1,l
      e(j,j) = 1.d0
      do k=1,l
        x(k,j) = cmplx(k-3*j, 2*k+j,kind=real64)/1000.d0
        a(k,j) = e(k,j)-4.d0*twopi*x(k,j)/(q(k)*q(j))
      end do
    end do
    w = max(1.d-5,freq)
    a(head,head) = a(head,head) + cmplx(-wd**2/(w**2+eta**2),eta*wd**2/(w**3+w*eta**2))
    omega = cmplx(freq,0.d0,kind=real64)
    open(newunit=u,status='scratch',action='write')
    call calc_eps_rpa_q_0_inplace(l,l,g,0.d0,0.d0,0.d0,b(:,1),b(:,2),b(:,3),x,twopi,head,wd,eta,omega,0,u)
    close(u)
    err = maxval(abs(matmul(a,x)-e))
    write(*,'(a,es12.4)') 'Gamma inverse error ', err
    if (.not.(err < 1.d-12)) error stop 'wrong in-place Gamma inverse'
  end subroutine
end program
