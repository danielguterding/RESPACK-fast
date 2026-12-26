! SPDX-License-Identifier: GPL-3.0-only
! The legacy MPI interfaces take a default-integer count. Use 64-bit
! addressing and bounded, identically ordered slabs on every rank.
module m_screening_mpi
  use iso_fortran_env, only: real32, real64, int64
  use mpi
  implicit none
  private
  public :: states_sp, states_dp, sum_response, pair_capacity
  integer(int64), parameter :: slab = 2_int64**23
contains
  integer function pair_capacity(nv, no) result(total)
    integer, intent(in) :: nv, no
    if (min(nv, no) < 0 .or. int(nv,int64)*no > huge(0)) error stop 'chiqw: pair list too large'
    total = max(1, nv*no)
  end function

  integer(int64) function width(n, limit) result(step)
    integer(int64), intent(in) :: n
    integer, optional, intent(in) :: limit
    step = slab
    if (present(limit)) step = min(step, int(limit,int64))
    if (step < 1 .or. n < 0) error stop 'chiqw: invalid MPI slab'
  end function

  ! Supply both endpoints for a ring shift, one for point-to-point
  ! distribution, neither for a broadcast from rank zero. Arrays must be
  ! contiguous. A small optional limit tests the very same slab loop.
  subroutine states_sp(a, n, comm, dest, source, limit)
    complex(real32), intent(inout) :: a(*)
    integer(int64), intent(in) :: n
    integer, intent(in) :: comm
    integer, optional, intent(in) :: dest, source, limit
    integer :: m, ierr, status(MPI_STATUS_SIZE)
    integer(int64) :: step, i
    integer, parameter :: dtype = MPI_COMPLEX
    step = width(n, limit)
    do i = 1_int64, n, step
      m = int(min(step, n-i+1))
      if (present(dest) .and. present(source)) then
        call MPI_Sendrecv_replace(a(i:i+m-1), m, dtype, dest, 0, source, 0, comm, status, ierr)
      else if (present(dest)) then
        call MPI_Send(a(i:i+m-1), m, dtype, dest, 0, comm, ierr)
      else if (present(source)) then
        call MPI_Recv(a(i:i+m-1), m, dtype, source, 0, comm, status, ierr)
      else
        call MPI_Bcast(a(i:i+m-1), m, dtype, 0, comm, ierr)
      end if
      if (ierr /= MPI_SUCCESS) error stop 'chiqw: sp wave function transfer failed'
    end do
  end subroutine

  subroutine states_dp(a, n, comm, dest, source, limit)
    complex(real64), intent(inout) :: a(*)
    integer(int64), intent(in) :: n
    integer, intent(in) :: comm
    integer, optional, intent(in) :: dest, source, limit
    integer :: m, ierr, status(MPI_STATUS_SIZE)
    integer(int64) :: step, i
    integer, parameter :: dtype = MPI_DOUBLE_COMPLEX
    step = width(n, limit)
    do i = 1_int64, n, step
      m = int(min(step, n-i+1))
      if (present(dest) .and. present(source)) then
        call MPI_Sendrecv_replace(a(i:i+m-1), m, dtype, dest, 0, source, 0, comm, status, ierr)
      else if (present(dest)) then
        call MPI_Send(a(i:i+m-1), m, dtype, dest, 0, comm, ierr)
      else if (present(source)) then
        call MPI_Recv(a(i:i+m-1), m, dtype, source, 0, comm, status, ierr)
      else
        call MPI_Bcast(a(i:i+m-1), m, dtype, 0, comm, ierr)
      end if
      if (ierr /= MPI_SUCCESS) error stop 'chiqw: dp wave function transfer failed'
    end do
  end subroutine

  subroutine sum_response(a, n, comm, rank, limit)
    complex(real64), intent(inout) :: a(*)
    integer(int64), intent(in) :: n
    integer, intent(in) :: comm, rank
    integer, optional, intent(in) :: limit
    complex(real64) :: ignored(1)
    integer :: m, ierr
    integer(int64) :: step, i
    step = width(n, limit)
    do i = 1_int64, n, step
      m = int(min(step, n-i+1))
      if (rank == 0) then
        call MPI_Reduce(MPI_IN_PLACE, a(i:i+m-1), m, MPI_DOUBLE_COMPLEX, MPI_SUM, 0, comm, ierr)
      else
        call MPI_Reduce(a(i:i+m-1), ignored, m, MPI_DOUBLE_COMPLEX, MPI_SUM, 0, comm, ierr)
      end if
      if (ierr /= MPI_SUCCESS) error stop 'chiqw: response reduction failed'
    end do
  end subroutine
end module
