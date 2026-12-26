! SPDX-License-Identifier: GPL-3.0-only
! Optional checkpoints of the MPI-reduced susceptibility for static band-cRPA.
! util/scan_bands.py verifies the common inputs and all parent response files.
module m_band_sum
  use iso_fortran_env, only: real64, int32, int64
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: band_sum_begin, band_sum_collect, band_sum_enabled
  logical, protected :: band_sum_enabled = .false.
  logical, protected, public :: band_sum_shift = .false.
  real(real64), protected, public :: parent_fermi = 0.0_real64
  integer, save :: base = 0, last = 0
contains
  subroutine band_sum_begin(comm, rank, groups, mode, nf, crpa, npoints, ncalc, &
                            nband, nocc, skip, nvir, inside, offset, width, async_eps, &
                            fast, fermi, bmin, bmax, centers, delta_ex)
    use mpi, only: MPI_Bcast, MPI_INTEGER, MPI_SUCCESS, MPI_DOUBLE_PRECISION
    integer, intent(in) :: fast
    real(real64), intent(in) :: fermi, bmin(:), bmax(:), centers(:), delta_ex
    integer, intent(in) :: comm, rank, groups, mode, nf, crpa, npoints, ncalc, nband, nocc
    integer, intent(in) :: inside(:)
    integer, allocatable, intent(in) :: offset(:), width(:)
    integer, intent(inout) :: skip, nvir, async_eps
    integer :: request(2), stat, u, i, j, dropped, empty
    integer(int64) :: discarded
    real(real64) :: span, gap
    character(8) :: flag

    ! Only rank zero reads the request. All ranks must traverse the same bands.
    request = [-1, 0]
    if (rank == 0) then
      call get_environment_variable('RESPACK_BAND_SUM', flag, status=stat)
      if (stat == 0) then
        select case (flag)
        case ('1')
          open(newunit=u, file='band-plan', action='read', status='old')
          read(u,*) request
          close(u)
          if (any(request < 0)) error stop 'band_sum: negative band count'
        case ('0', '')
          continue
        case default
          error stop 'band_sum: RESPACK_BAND_SUM must be 0 or 1'
        end select
      else if (stat /= 1) then
        error stop 'band_sum: invalid RESPACK_BAND_SUM'
      end if
    end if
    call MPI_Bcast(request, 2, MPI_INTEGER, 0, comm, stat)
    if (stat /= MPI_SUCCESS) error stop 'band_sum: MPI_Bcast failed'
    band_sum_enabled = request(1) >= 0
    if (.not. band_sum_enabled) return

    base = request(1)
    last = request(2)
    if (groups /= 1 .or. mode /= 0 .or. ncalc /= npoints .or. npoints > 999) &
      error stop 'band_sum: use one group and all q in a clean run directory'
    if (nf /= 1 .or. crpa /= 1) error stop 'band_sum: require static band-cRPA'
    if (last /= nband .or. last > size(inside) .or. skip+nvir /= last .or. nocc < 1 .or. nocc >= last) &
      error stop 'band_sum: inconsistent or empty band ranges'
    if (any(inside(:skip) /= 0) .or. any(inside(skip+1:nocc) /= 1) .or. any(inside(nocc+1:) /= 2)) &
      error stop 'band_sum: require ordered bands and an empty tail'
    if (.not. allocated(offset) .or. .not. allocated(width)) error stop 'band_sum: missing projection'
    if (any(offset < 0) .or. any(width < 0) .or. any(offset+width > last)) &
      error stop 'band_sum: projected bands exceed the cutoff'
    if (.not. ieee_is_finite(fermi)) error stop 'band_sum: nonfinite Fermi energy'
    ! Count the entire response through last, including any inherited
    ! prefix. Use the same midpoint energies and >= test as the pair loop.
    if (rank == 0) then
      if (.not. ieee_is_finite(delta_ex) .or. delta_ex <= 0 .or. &
          .not. all(ieee_is_finite(centers(:last)))) error stop 'band_sum: invalid excitation window'
      discarded = 0
      empty = 0
      span = 0
      do i = skip+1,last
        dropped = 0
        do j = 1,nocc
          gap = abs(centers(i)-centers(j))
          span = max(gap,span)
          if (gap >= delta_ex) dropped = dropped+1
        end do
        discarded = discarded+dropped
        if (dropped == nocc) empty = empty+1
      end do
      write(*,'(a,4(1x,i0),2(1x,es26.17e3))') 'band_sum excitation window', &
        last-skip,int(last-skip,int64)*nocc,discarded,empty,delta_ex,span
    end if
    if (base > 0) then
      if (rank == 0) then
        open(newunit=u, file='parent-sum/fermi', status='old', action='read')
        read(u,*) parent_fermi
        close(u)
      end if
      call MPI_Bcast(parent_fermi, 1, MPI_DOUBLE_PRECISION, 0, comm, stat)
      if (stat /= MPI_SUCCESS .or. .not. ieee_is_finite(parent_fermi)) error stop 'band_sum: invalid parent Fermi energy'
    end if
    ! A repeated cutoff requests a replacement of the partial-band weights.
    ! WindowInside has already been checked at the new level. Recover its
    ! values at the old one using the same inequalities as judge_FermiInside.
    band_sum_shift = base == last
    if (band_sum_shift) then
      if (fast /= 1 .or. skip >= nocc .or. parent_fermi == fermi) &
        error stop 'band_sum: require flg_fast=1, partial occupation and a changed Fermi level'
      if (any(bmax(:skip) >= parent_fermi) .or. any(bmin(skip+1:nocc) > parent_fermi) .or. &
          any(bmax(skip+1:nocc) < parent_fermi) .or. any(bmin(nocc+1:) <= parent_fermi)) &
        error stop 'band_sum: Fermi shift changes occupation classes'
      if (rank == 0) write(*,'(a,2(1x,es26.17e3))') 'band_sum old new Fermi (Ha)', parent_fermi, fermi
    else if (base > 0) then
      if (fermi /= parent_fermi) error stop 'band_sum: Fermi level changed in a band extension'
      if (base <= nocc .or. base > last .or. any(offset+width > base)) &
        error stop 'band_sum: parent must contain the occupied and projected bands'
      ! Keep the original N_occ. The virtual reads and global indices use
      ! N_docc as the number of records to skip in the wave function file.
      skip = base
      nvir = last-base
    end if
    if (rank == 0) then
      open(newunit=u, file='dir-sum/fermi', status='new', action='write')
      write(u,'(es26.17e3)') fermi
      close(u)
    end if
    async_eps = 0
    if (rank == 0) write(*,'(a,4(1x,i0))') 'band_sum occupied skip count base', nocc, skip, nvir, base
  end subroutine

  subroutine band_sum_collect(iq, ng, axes, chi)
    integer, intent(in) :: iq, ng, axes
    complex(real64), intent(inout) :: chi(ng,ng*axes)
    integer(int32), parameter :: version = 1
    integer(int32) :: header(5)
    integer :: old, out, i, j, m
    integer(int64) :: bytes
    complex(real64), allocatable :: prior(:,:)
    character(16) :: name

    ! Before volume normalization, Coulomb factors or inversion.
    if (.not. band_sum_enabled) error stop 'band_sum: inactive collector'
    if (iq < 1 .or. iq > 999 .or. ng < 1 .or. (axes /= 1 .and. axes /= 3)) &
      error stop 'band_sum: invalid response dimensions'
    write(name,'("/q",i3.3,".bin")') iq
    if (base > 0) then
      open(newunit=old, file='parent-sum'//name, access='stream', form='unformatted', status='old', action='read')
      inquire(unit=old, size=bytes)
      if (bytes /= 20_int64+16_int64*ng*ng*axes) error stop 'band_sum: parent response size'
      read(old) header
      if (any(header /= [version,iq,ng,axes,base])) error stop 'band_sum: incompatible response header'
      allocate(prior(ng,128))
    end if
    open(newunit=out, file='dir-sum'//name, access='stream', form='unformatted', status='new', action='write')
    header = [version,iq,ng,axes,last]
    write(out) header
    do i = 1, ng*axes, 128
      j = min(ng*axes,i+127)
      m = j-i+1
      if (base > 0) then
        read(old) prior(:,:m)
        chi(:,i:j) = chi(:,i:j) + prior(:,:m)
      end if
      if (.not. all(ieee_is_finite(real(chi(:,i:j)))) .or. .not. all(ieee_is_finite(aimag(chi(:,i:j))))) &
        error stop 'band_sum: nonfinite susceptibility'
      write(out) chi(:,i:j)
    end do
    close(out)
    if (base > 0) close(old)
    if (allocated(prior)) deallocate(prior)
  end subroutine
end module
