! SPDX-License-Identifier: GPL-2.0-or-later
! Small-cell test only. Compare against finite differences of the complete
! QE Hamiltonian. This code never reads the exported atomic projectors.
program check_nc_beta
  use kinds,       only: dp
  use io_files,    only: tmp_dir, prefix
  use mp_global,   only: mp_startup
  use mp_world,    only: nproc
  use environment, only: environment_start, environment_end
  use klist,       only: nks, xk, ngk, igk_k
  use cell_base,   only: at, tpiba
  use lsda_mod,    only: nspin, current_spin
  use fft_base,    only: dfftp
  use scf,         only: vrs, vltot, v, kedtau
  use gvecs,       only: doublegrid
  use becmod,      only: becp, allocate_bec_type, deallocate_bec_type
  use gvect,       only: mill
  use uspp,        only: nkb, vkb
  use uspp_init,   only: init_us_2
  use wvfct,       only: npwx, nbnd, current_k
  use control_flags, only: gamma_only
  implicit none
  real(dp), parameter :: h=7.5e-5_dp
  integer :: k, ik, i, j, l, ng, axis, n, kg, ks, wf, vel, header(5), g(3)
  real(dp) :: point(3), center(3), delta, defect, peak
  complex(dp), allocatable :: x(:,:), y(:,:), row(:), z(:,:,:,:), gram(:,:), a(:,:), b(:,:), diff(:,:)
  logical, allocatable :: seen(:)
  logical :: need
  call mp_startup()
  call environment_start('CHECK_NC')
  prefix='silicon'
  tmp_dir='./scratch/'
  need=.true.
  call read_file_new(need)
  if (nproc/=1 .or. nspin/=1 .or. gamma_only .or. nbnd/=8 .or. nks/=4) error stop 'use si_velocity.in'
  call set_vrs(vrs,vltot,v%of_r,kedtau,v%kin_r,dfftp%nnr,nspin,doublegrid)
  current_spin=1
  n=nbnd
  call allocate_bec_type(nkb,n,becp)
  allocate(x(npwx,n),y(npwx,n),z(3,n,n,2),gram(n,n),a(n,n),b(n,n),diff(n,n))
  open(newunit=ks,file='dir-wfn/dat.sample-k',status='old',action='read')
  open(newunit=kg,file='dir-wfn/dat.kg',status='old',action='read')
  open(newunit=wf,file='dir-wfn/dat.wfn',form='unformatted',status='old',action='read')
  open(newunit=vel,file='vel/velocity.bin',form='unformatted',access='stream',status='old',action='read')
  read(vel) header
  read(ks,*) i
  read(wf) j
  if (any(header/=[1,n,n,nks,27]) .or. i/=nks .or. j/=1) error stop 'wrong table'
  defect=0._dp
  peak=0._dp
  do k=1,nks
     read(ks,*) point
     do ik=1,nks
        if (maxval(abs(matmul(transpose(at),xk(:,ik))-point))<1.e-10_dp) exit
     enddo
     if (ik>nks) error stop 'missing point'
     current_k=ik
     read(kg,*) ng
     if (ng/=ngk(ik)) error stop 'wrong size'
     allocate(row(ng),seen(ng))
     seen=.false.
     x=(0._dp,0._dp)
     do i=1,n
        read(wf) row
        x(1:ng,i)=row
     enddo
     y=x
     do i=1,ng
        read(kg,*) g
        do j=1,ng
           if (all(g==mill(:,igk_k(j,ik)))) exit
        enddo
        if (j>ng) error stop 'wrong G'
        if (seen(j)) error stop 'repeated G'
        seen(j)=.true.
        x(j,:)=y(i,:)
     enddo
     deallocate(row,seen)
     gram=matmul(conjg(transpose(x)),x)
     read(vel,pos=21+80*header(5)+96*n*n*(k-1)) z
     center=xk(:,ik)
     do axis=1,3
        diff=(0._dp,0._dp)
        do l=1,2
           delta=l*h
           call shifted(delta,a)
           call shifted(-delta,b)
           ! QE returns Rydberg. Use a five-point stencil on H, with
           ! the original complex Bloch vectors at all displacements.
           diff=diff+merge(4._dp,-1._dp,l==1)*(a-b)/(12._dp*delta)
        enddo
        diff=diff-center(axis)*tpiba*gram
        defect=max(defect,maxval(abs(diff-z(axis,:,:,1)-z(axis,:,:,2))))
        peak=max(peak,maxval(abs(z(axis,:,:,2))))
     enddo
     xk(:,ik)=center
  enddo
  write(*,'(a,i6,2es20.10)') 'QE_DIRECT ',3*n*n*nks,defect,peak
  if (.not.(defect<1.e-8_dp .and. peak>1.e-3_dp)) error stop 'wrong velocity'
  call deallocate_bec_type(becp)
  call environment_end('CHECK_NC')
  call stop_pp()
contains
  subroutine shifted(d,hx)
    real(dp), intent(in) :: d
    complex(dp), intent(out) :: hx(n,n)
    xk(:,ik)=center
    xk(axis,ik)=center(axis)+d/tpiba
    call init_us_2(ng,igk_k(1,ik),xk(1,ik),vkb)
    call g2_kin(ik)
    call h_psi(npwx,ng,n,x,y)
    hx=matmul(conjg(transpose(x)),y)
  end subroutine
end program
