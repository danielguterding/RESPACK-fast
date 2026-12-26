! SPDX-License-Identifier: GPL-3.0-only
! Optional externally computed derivative of a nonlocal potential.
! The file contains kinetic and correction vectors on the irreducible
! mesh. Check the kinetic member in the actual wave-function gauge.
module m_external_velocity
  use iso_fortran_env, only: real64, int32, int64
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: velocity_begin, velocity_read, velocity_add, velocity_release
  logical, protected, public :: velocity_active = .false.
  integer, save :: bands, occupied, points
  integer(int64), save :: start
  character(4096), save :: path
  integer(int32), allocatable, save :: stars(:,:)
  real(real64), allocatable, save :: rot(:,:,:)
  complex(real64), allocatable, save :: table(:,:,:,:,:)
contains
  subroutine velocity_begin(comm, rank, fast, crpa, ncalc, nocc, nir, numirr, trs)
    use mpi, only: MPI_Bcast, MPI_CHARACTER, MPI_SUCCESS
    integer, intent(in) :: comm, rank, fast, crpa, ncalc, nocc, nir, numirr(:), trs(:)
    integer(int32) :: header(5)
    integer :: u, stat, nt, k, j
    integer(int64) :: bytes
    real(real64) :: gram(3,3)

    path = ''
    if (rank == 0) then
      call get_environment_variable('RESPACK_VELOCITY_FILE', path, status=stat)
      if (stat /= 0 .and. stat /= 1) error stop 'velocity: invalid RESPACK_VELOCITY_FILE'
    end if
    call MPI_Bcast(path, len(path), MPI_CHARACTER, 0, comm, stat)
    if (stat /= MPI_SUCCESS) error stop 'velocity: MPI_Bcast failed'
    velocity_active = len_trim(path) /= 0
    if (.not. velocity_active) return
    if (path(1:1) /= '/') error stop 'velocity: use an absolute path'
    if (fast /= 1 .or. crpa /= 1) error stop 'velocity: require flg_fast=1 and band-cRPA'

    nt = size(numirr)
    open(newunit=u, file=trim(path), form='unformatted', access='stream', action='read', status='old')
    read(u) header
    bands = header(2)
    occupied = header(3)
    points = header(4)
    if (header(1) /= 1 .or. bands < ncalc .or. occupied < nocc .or. bands < occupied .or. &
        nir /= points .or. nt /= header(5) .or. min(bands, occupied, points, nt) < 1) &
      error stop 'velocity: incompatible header'
    inquire(unit=u, size=bytes)
    start = 21_int64+80_int64*nt ! First record, Fortran positions start at 1.
    if (bands > (huge(bytes)-start)/96_int64/occupied/points) error stop 'velocity: file too large'
    if (bytes /= start-1+96_int64*bands*occupied*points) error stop 'velocity: wrong file length'
    allocate(stars(2,nt), rot(3,3,nt))
    read(u) stars, rot
    close(u)
    if (any(stars(1,:) /= numirr) .or. any(stars(2,:) /= trs) .or. any(abs(trs) /= 1)) &
      error stop 'velocity: different k stars'
    if (.not. all(ieee_is_finite(rot)) .or. any(abs(rot) > 2.0_real64)) error stop 'velocity: invalid rotation'
    do k = 1, nt
      gram = matmul(transpose(rot(:,:,k)), rot(:,:,k))
      do j = 1, 3
        gram(j,j) = gram(j,j) - 1
      end do
      if (maxval(abs(gram)) > 1.e-9_real64) error stop 'velocity: nonorthogonal rotation'
    end do
    if (rank == 0) write(*,'(a,4(1x,i0))') 'velocity: bands occupied irreducible full', header(2:5)
  end subroutine

  subroutine velocity_read(lo, hi, first, last)
    ! One rectangle per MPI band block, reused by all its FFT tiles.
    integer, intent(in) :: lo, hi, first, last
    integer :: u, k, d, j
    integer(int64) :: offset
    if (lo < 1 .or. hi > bands .or. first < 1 .or. last > occupied) error stop 'velocity: invalid band block'
    allocate(table(3,lo:hi,first:last,2,points))
    open(newunit=u, file=trim(path), form='unformatted', access='stream', action='read', status='old')
    do k = 1, points
      do d = 1, 2
        do j = first, last
          offset = ((k-1)*2_int64+d-1)*occupied+j-1
          read(u, pos=start+48_int64*(offset*bands+lo-1)) table(:,:,j,d,k)
        end do
      end do
    end do
    close(u)
  end subroutine

  subroutine velocity_add(ik, i, j, single, value)
    integer, intent(in) :: ik, i, j
    logical, intent(in) :: single
    complex(real64), intent(inout) :: value(3)
    complex(real64) :: v(3,2)
    real(real64) :: err
    v = table(:,i,j,:,stars(1,ik))
    if (stars(2,ik) == -1) v = conjg(v)
    v = matmul(rot(:,:,ik), v)
    if (.not. all(ieee_is_finite(abs(v))) .or. .not. all(ieee_is_finite(abs(value)))) &
      error stop 'velocity: nonfinite matrix element'
    err = maxval(abs(value-v(:,1)))
    if (err > merge(3.e-6_real64, 1.e-10_real64, single)) then
      write(*,'(a,3(1x,i0),1x,es12.4)') 'velocity: k final initial kinetic error', ik, i, j, err
      error stop 'velocity: kinetic check failed'
    end if
    value = value+v(:,2)
  end subroutine

  subroutine velocity_release()
    if (allocated(table)) deallocate(table)
  end subroutine
end module
