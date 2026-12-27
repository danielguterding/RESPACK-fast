! Modify q=0 velocities only in the isolated GPU build. Rotate the vector
! and apply time reversal at each full-zone point. Check the same maps on
! the independent kinetic matrix elements before accepting any tile.
subroutine tnn_velocity(ik,ir,sign,ni,nj,ti,tj,vo,oo,v,verbose,single)
  use iso_fortran_env, only: real64, int64
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
  integer, intent(in) :: ik,ir,sign,ni,nj,ti(ni),tj(nj),vo,oo
  complex(real64), intent(inout) :: v(ni,nj,3)
  logical, intent(in) :: verbose,single
  integer, save :: n,occ,nk,nt
  integer, allocatable, save :: map(:,:)
  real(real64), allocatable, save :: rot(:,:,:)
  complex(real64), allocatable, save :: table(:,:,:,:,:)
  integer :: file,version,i,j,iv,jo,stat
  integer(int64) :: bytes
  real(real64) :: err,delta,limit
  complex(real64) :: z(3,2)
  character(2048) :: path
  if (.not.allocated(table)) then
     call get_environment_variable('TNN_VELOCITY',path,status=stat)
     if (stat/=0.or.path(1:1)/='/') error stop 'missing TNN velocity file'
     open(newunit=file,file=trim(path),form='unformatted',access='stream',action='read',status='old')
     read(file) version,n,occ,nk,nt
     inquire(unit=file,size=bytes)
     if (version/=1.or.n<440.or.occ/=292.or..not.((nk==6.and.nt==27).or.(nk==19.and.nt==125))) &
        error stop 'invalid TNN velocity header'
     if (bytes/=20_int64+80_int64*nt+96_int64*n*occ*nk) error stop 'wrong velocity file size'
     allocate(map(2,nt),rot(3,3,nt),table(3,n,occ,2,nk))
     read(file) map,rot,table
     close(file)
  endif
  if (ik<1.or.ik>nt.or.ir<1.or.ir>nk) error stop 'invalid velocity k point'
  if (map(1,ik)/=ir.or.map(2,ik)/=sign.or.abs(sign)/=1) error stop 'incompatible velocity star'
  err=0.d0
  delta=0.d0
  do j=1,nj
     jo=tj(j)+oo
     if (jo<1.or.jo>occ) error stop 'velocity occupation'
     do i=1,ni
        iv=ti(i)+vo
        if (iv<1.or.iv>n) error stop 'velocity band'
        z=table(:,iv,jo,:,ir)
        if (sign==-1) z=conjg(z)
        z=matmul(rot(:,:,ik),z)
        if (.not.all(ieee_is_finite(abs(z)))) error stop 'nonfinite velocity'
        err=max(err,maxval(abs(v(i,j,:)-z(:,1))))
        delta=max(delta,maxval(abs(z(:,2))))
        v(i,j,:)=v(i,j,:)+z(:,2)
     enddo
  enddo
  limit=merge(3.d-6,1.d-10,single)
  if (verbose.or.err>limit) write(*,'(a,i5,a,2es18.9)') 'tnn_velocity k=',ik,' kinetic error, correction ',err,delta
  if (.not.(err<=limit)) error stop 'velocity does not match kinetic term'
end subroutine
