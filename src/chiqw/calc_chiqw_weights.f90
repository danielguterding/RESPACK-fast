! SPDX-License-Identifier: GPL-3.0-only
! Private stream interface for probe_eps_gpu.py. Share calc_chiqw's fast
! static kernel, including its two Fermi cuts and optional series rule.
program calc_chiqw_weights
  use iso_fortran_env, only: real64, int32, int64
  use ieee_arithmetic, only: ieee_is_finite
  use m_static_gap, only: frozen_gap
  use m_tetrahedron_fast, only: ttrhdrn_chi0_pm, ttrhdrn_mkidx
  implicit none
  integer, parameter :: dp = real64
  integer(int32) :: header(9), mesh(3), frozen(2)
  integer :: src, dst, nt, n, occ, skip, i, j, k, stat, length
  integer(int64) :: bytes
  integer(int32), allocatable :: pos(:), final(:), tet(:,:)
  logical, allocatable :: seen(:)
  logical :: gamma, series, moments
  real(dp) :: b(3,3), delta, dmna, dmnr, mu, cutoff, gap
  real(dp), allocatable :: energy(:,:), centers(:)
  complex(dp), allocatable :: left(:,:), right(:,:), result(:,:,:), value(:,:)
  complex(dp) :: omega(1), work(4)
  character(4096) :: path

  if (command_argument_count() /= 2) error stop 'calc_chiqw_weights: use probe_eps_gpu.py'
  call get_command_argument(1,path,length,stat)
  if (stat /= 0 .or. length < 1) error stop 'weights: invalid input path'
  open(newunit=src,file=trim(path),form='unformatted',access='stream',action='read',status='old')
  read(src) header
  mesh = header(2:4)
  n = header(5)
  occ = header(6)
  skip = header(7)
  if ((header(1) /= 1 .and. header(1) /= 2) .or. minval(mesh) < 1 .or. maxval(mesh) > 65536 .or. &
      minval(header(8:)) < 0 .or. header(8) > 1 .or. header(9) > 2 .or. &
      skip < 0 .or. skip > occ .or. occ < 1 .or. occ >= n) error stop 'weights: bad header'
  if (product(int(mesh,int64)) > huge(nt)/24) error stop 'weights: tetrahedron array too large'
  nt = product(mesh)
  if (int(n,int64)*nt > huge(bytes)/16/occ) error stop 'weights: table too large'
  gamma = header(8) == 1
  ! Rule 0 is the original tetrahedron method, 1 the static series,
  ! and 2 uses the two-node rule on eligible pieces with series fallback.
  series = header(9) >= 1
  moments = header(9) == 2
  inquire(unit=src,size=bytes)
  ! Version 2 appends the checked, inclusive frozen band interval.
  if (bytes /= 36+8*(13+header(1)+int(nt,int64)*(n+1_int64))) error stop 'weights: incorrect request size'
  frozen = 0
  if (header(1) == 2) then
    if (.not. series) error stop 'weights: frozen bands require static series'
    read(src) frozen
  end if
  allocate(pos(nt),final(nt),seen(nt),energy(nt,n),centers(n))
  read(src) delta,dmna,dmnr,mu,cutoff,b,pos,final,energy
  close(src)
  if (.not. all(ieee_is_finite([delta,dmna,dmnr,mu,cutoff])) .or. min(dmna,dmnr,cutoff) <= 0 .or. &
      .not. all(ieee_is_finite(b)) .or. .not. all(ieee_is_finite(energy))) error stop 'weights: invalid parameters'
  if (header(1) == 2) then
    call frozen_gap(frozen(1),frozen(2),occ,skip,minval(energy,dim=1),maxval(energy,dim=1),mu,delta,gap)
  else if (delta <= 0) then
    error stop 'weights: nonpositive broadening requires frozen bands'
  end if
  if (minval(pos) < 1 .or. maxval(pos) > nt .or. minval(final) < 1 .or. maxval(final) > nt) &
    error stop 'weights: bad grid'
  seen = .false.
  do k=1,nt
    seen(pos(k)) = .true.
  end do
  if (.not. all(seen)) error stop 'weights: incomplete initial grid'
  seen = .false.
  do k=1,nt
    seen(final(k)) = .true.
  end do
  if (.not. all(seen) .or. (gamma .neqv. all(final == [(k,k=1,nt)]))) error stop 'weights: bad translated grid'

  allocate(tet(4,6*nt),left(nt,occ),right(nt,skip+1:n),result(nt,occ,skip+1:n))
  do k=1,nt
    left(pos(k),:) = energy(k,:occ)
    right(pos(k),:) = energy(final(k),skip+1:n)
  end do
  centers = (minval(energy,dim=1)+maxval(energy,dim=1))/2
  deallocate(energy)
  call ttrhdrn_mkidx(mesh(1),mesh(2),mesh(3),tet,b(:,1),b(:,2),b(:,3))
  omega = 0
  !$omp parallel default(shared) private(i,j,work,value)
  allocate(value(1,nt))
  !$omp do collapse(2) schedule(dynamic,32)
  do j=skip+1,n
    do i=1,occ
      value = 0
      if (.not. (gamma .and. i == j) .and. abs(centers(i)-centers(j)) < cutoff .and. &
          (min(i,j) < frozen(1) .or. max(i,j) > frozen(2))) then
        call ttrhdrn_chi0_pm(dmna,dmnr,mesh(1),mesh(2),mesh(3),tet,left(:,i),right(:,j), &
                             mu,mu,delta,1,omega,work,value,series,moments)
      end if
      result(:,i,j) = value(1,pos)/real(nt,dp)
    end do
  end do
  !$omp end do
  deallocate(value)
  !$omp end parallel
  if (.not. all(ieee_is_finite(abs(result)))) error stop 'weights: nonfinite transition weight'
  call get_command_argument(2,path,length,stat)
  if (stat /= 0 .or. length < 1) error stop 'weights: invalid output path'
  open(newunit=dst,file=trim(path),form='unformatted',access='stream',action='write',status='new')
  write(dst) header
  if (header(1) == 2) write(dst) frozen
  write(dst) result
  close(dst)
end program calc_chiqw_weights
