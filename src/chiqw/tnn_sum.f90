! Incremental static band-cRPA susceptibility. The parent ends above the
! highest partially occupied band. Leave all occupied states untouched.
subroutine tnn_begin(nband, nocc, skip, nvir, nf, crpa, groups, inside)
  implicit none
  integer, intent(in) :: nband, nocc, nf, crpa, groups, inside(*)
  integer, intent(inout) :: skip, nvir
  integer :: base
  character(32) :: s
  call get_environment_variable('TNN_BASE_BANDS', s)
  read(s,*) base
  if (groups /= 1 .or. nf /= 1 .or. crpa /= 1) error stop 'require one group and static band-cRPA'
  if (skip+nvir /= nband .or. nocc > nband .or. nocc < 1) error stop 'inconsistent band ranges'
  if (base/=0.or.skip/=290.or.nocc/=292) error stop 'different Fermi surface'
  if (base /= 0) then
    if (base < nocc .or. base >= nband .or. any(inside(base+1:nband) /= 2)) error stop 'require pure empty tail'
    skip = base
    nvir = nband-base
  end if
  write(*,'(a,4i10)') 'tnn_sum occupied, skip, count, base =', nocc, skip, nvir, base
end subroutine

! Rank zero after MPI reduction, before volume normalization, Coulomb
! factors or inversion. Gamma has three independent polarization axes.
subroutine tnn_collect(iq, ng, axes, nband, chi)
  use iso_fortran_env, only: real64, int32, int64
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
  integer, intent(in) :: iq, ng, axes, nband
  complex(real64), intent(inout) :: chi(ng,ng*axes)
  integer(int32), parameter :: version=1
  integer(int32) :: header(5)
  integer :: old, out, base, i, j, m, stat
  integer(int64) :: bytes
  complex(real64), allocatable :: prior(:,:)
  character(2048) :: parent, child
  character(32) :: name, s
  call get_environment_variable('TNN_BASE_BANDS', s)
  read(s,*) base
  if(base/=0) error stop 'do not skip occupied or unoccupied bands'
  base=nband
  call get_environment_variable('TNN_SUM_OUT', child, status=stat)
  if (stat /= 0 .or. child(1:1) /= '/') error stop 'missing output path'
  write(name,'("/q",i3.3,".bin")') iq
  if (base > 0) then
    call get_environment_variable('TNN_SUM_IN', parent, status=stat)
    if (stat /= 0 .or. parent(1:1) /= '/') error stop 'missing input path'
    open(newunit=old,file=trim(parent)//name,access='stream',form='unformatted',status='old',action='read')
    inquire(unit=old,size=bytes)
    if (bytes /= 20_int64+16_int64*ng*ng*axes) error stop 'parent response size'
    read(old) header
    if (any(header /= [version,iq,ng,axes,base])) error stop 'incompatible response header'
    allocate(prior(ng,128))
  end if
  open(newunit=out,file=trim(child)//name,access='stream',form='unformatted',status='new',action='write')
  write(out) [version,iq,ng,axes,nband]
  do i = 1, ng*axes, 128
    j = min(ng*axes,i+127)
    m = j-i+1
    if (base > 0) then
      read(old) prior(:,:m)
      chi(:,i:j) = chi(:,i:j) + prior(:,:m)
    end if
    if (.not.all(ieee_is_finite(real(chi(:,i:j)))) .or. .not.all(ieee_is_finite(aimag(chi(:,i:j))))) &
      error stop 'nonfinite susceptibility'
    write(out) chi(:,i:j)
  end do
  close(out)
  if (base > 0) close(old)
  write(*,'(a,5i10)') 'tnn_collect q, ng, axes, base, end =', iq, ng, axes, base, nband
end subroutine
