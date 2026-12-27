! SPDX-License-Identifier: GPL-2.0-or-later
! Separate helper linked against Quantum ESPRESSO, never against RESPACK.
! Evaluate phase-stripped NC projectors on the exact RESPACK G lists.
program qe_nc_beta
  use kinds,           only: dp
  use io_files,        only: tmp_dir, prefix
  use mp_global,       only: mp_startup
  use mp_world,        only: nproc
  use environment,     only: environment_start, environment_end
  use klist,           only: xk, nks, nkstot, igk_k, ngk
  use lsda_mod,        only: nspin, current_spin
  use noncollin_module,only: noncolin, lspinorb
  use gvect,           only: mill
  use cell_base,       only: at, bg, tpiba, alat
  use uspp,            only: nkb, vkb, deeq, ofsbeta
  use uspp_param,      only: nh, upf
  use ions_base,       only: ityp, nat, ntyp => nsp, tau
  use uspp_init,       only: init_us_2
  use wvfct,           only: current_k
  use control_flags,   only: gamma_only
  use becmod,          only: becp, allocate_bec_type, deallocate_bec_type
  use fft_base,        only: dfftp, dffts
  use scf,             only: vrs, vltot, v, kedtau
  use gvecs,           only: doublegrid
  use wvfct,           only: npwx, g2kin
  use xc_lib,          only: xclib_dft_is
  use ldaU,            only: lda_plus_u
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  real(dp), parameter :: step=5.e-5_dp, twopi=8._dp*atan(1._dp)
  real(dp) :: dk(3), frac(3), cell(3,3), h, err, defect, scale
  real(dp), allocatable :: positions(:,:)
  integer :: ik, k, i, j, m, ng, na, kg, ks, ns, u, t, axis, spacing, nc, status, lim(3)
  integer, allocatable :: perm(:), loc(:,:,:), g(:,:), first(:)
  complex(dp), allocatable :: phase(:,:), z(:,:), dz(:,:), fine(:,:)
  logical :: need, export_h
  integer, parameter :: ncheck=4
  character(64) :: path

  if (command_argument_count()<2 .or. command_argument_count()>3) &
       error stop 'usage: qe_nc_beta PREFIX OUTDIR [--hamiltonian]'
  export_h=command_argument_count()==3
  if (export_h) then
     call get_command_argument(3,path,status=status)
     if (status/=0 .or. path/='--hamiltonian') error stop 'expected --hamiltonian'
  endif
  call get_command_argument(1,prefix,status=status)
  if (status/=0 .or. len_trim(prefix)==0) error stop 'invalid QE prefix'
  call get_command_argument(2,tmp_dir,status=status)
  if (status/=0 .or. len_trim(tmp_dir)==0 .or. len_trim(tmp_dir)>=len(tmp_dir)) error stop 'invalid QE outdir'
  if (tmp_dir(len_trim(tmp_dir):len_trim(tmp_dir))/='/') tmp_dir=trim(tmp_dir)//'/'
  if (storage_size(0)/=32 .or. storage_size(step)/=64) error stop 'need int32 and float64'
  call mp_startup()
  if (nproc/=1) error stop 'run qe_nc_beta with a single MPI rank'
  call environment_start('QE_NC_BETA')
  need=.true.
  call read_file_new(need)
  if (nspin/=1 .or. noncolin .or. lspinorb .or. gamma_only) &
       error stop 'need scalar nonmagnetic QE states with complex orbitals'
  if (lda_plus_u .or. xclib_dft_is('meta') .or. xclib_dft_is('hybrid')) &
       error stop 'additional nonlocal Hamiltonian terms are unsupported'
  if (nks/=nkstot .or. nkb<=0) error stop 'need NC projectors at all k points'
  if (any(upf(1:ntyp)%tvanp) .or. any(upf(1:ntyp)%tpawp)) error stop 'USPP and PAW are unsupported'
  if (abs(alat*tpiba-twopi)>1.e-10_dp) error stop 'inconsistent QE units'
  current_spin=1

  open(newunit=u,file='dir-wfn/dat.lattice',status='old',action='read')
  read(u,*) cell
  close(u)
  if (.not.(maxval(abs(cell-at*alat))<1.e-8_dp)) error stop 'wrong real-space cell'
  open(newunit=ks,file='dir-wfn/dat.sample-k',status='old',action='read')
  open(newunit=kg,file='dir-wfn/dat.kg',status='old',action='read')
  read(ks,*) ns
  if (ns<1 .or. ns>nks) error stop 'wrong point count'

  if (export_h) call local_potential
  nc=sum(nh(1:ntyp))
  allocate(first(ntyp),positions(3,nat))
  first=0
  do na=1,nat
     t=ityp(na)
     if (first(t)==0) first(t)=na
     positions(:,na)=matmul(transpose(bg),tau(:,na))
  enddo
  if (minval(first)<1 .or. sum(nh(ityp(1:nat)))/=nkb) error stop 'wrong projector inventory'
  open(newunit=u,file='atoms.bin',form='unformatted',access='stream',status='new')
  write(u) 'QENC',1,ns,nat,ntyp,nkb,nc,step,cell,nh(1:ntyp),ityp(1:nat),ofsbeta(1:nat),positions
  do na=1,nat
     m=nh(ityp(na))
     if (m==0) cycle
     if (.not.all(ieee_is_finite(deeq(1:m,1:m,na,1))) .or. &
          maxval(abs(deeq(1:m,1:m,na,1)-transpose(deeq(1:m,1:m,na,1))))>1.e-12_dp) &
          error stop 'invalid NC coupling block'
     write(u) deeq(1:m,1:m,na,1)
  enddo
  close(u)

  do k=1,ns
     read(ks,*) frac
     do ik=1,nks
        if (maxval(abs(matmul(transpose(at),xk(:,ik))-frac))<1.e-8_dp) exit
     enddo
     if (ik>nks) error stop 'missing irreducible point in QE'
     current_k=ik
     ng=ngk(ik)
     read(kg,*) m
     if (m/=ng .or. ng<1) error stop 'wrong plane wave count'
     allocate(perm(ng),g(3,ng))
     lim=maxval(abs(mill(:,igk_k(1:ng,ik))),dim=2)
     allocate(loc(-lim(1):lim(1),-lim(2):lim(2),-lim(3):lim(3)))
     loc=0
     do i=1,ng
        j=igk_k(i,ik)
        loc(mill(1,j),mill(2,j),mill(3,j))=i
     enddo
     do i=1,ng
        read(kg,*) g(:,i)
        if (any(abs(g(:,i))>lim)) error stop 'G outside QE basis'
        j=loc(g(1,i),g(2,i),g(3,i))
        if (j<1) error stop 'wrong or duplicate G'
        perm(i)=j
        loc(g(1,i),g(2,i),g(3,i))=0
     enddo
     if (any(loc/=0)) error stop 'missing G'
     deallocate(loc)
     allocate(phase(ng,ntyp),z(ng,nc),dz(ng,nc),fine(ng,nc))
     do t=1,ntyp
        call unphase(first(t),phase(:,t))
     enddo
     write(path,'("beta",i0,".bin")') k
     open(newunit=u,file=trim(path),form='unformatted',access='stream',status='new')
     dk=0._dp
     call stripped(dk,z)
     call check_atoms(z)
     if (export_h) call operator_check
     write(u) k,ng,nc,frac,g,defect,z
     do axis=1,3
        do spacing=1,2
           h=spacing*step
           dk=0._dp
           dk(axis)=h
           call stripped(dk,z)
           call stripped(-dk,dz)
           dz=(z-dz)/(2._dp*h)
           if (spacing==1) fine=dz
           write(u) dz
        enddo
        err=maxval(abs(fine-dz))
        scale=max(1._dp,maxval(abs(fine)))
        write(*,'(a,2i6,3es18.8)') 'QE_NC ',k,axis,defect,err,scale
        if (.not.(err<1.e-4_dp*scale)) error stop 'inconsistent projector derivatives'
     enddo
     close(u)
     deallocate(phase,z,dz,fine,perm,g)
     flush(6)
  enddo
  close(ks)
  close(kg)
  if (export_h) call deallocate_bec_type(becp)
  call environment_end('QE_NC_BETA')
  call stop_pp()

contains
  subroutine local_potential
    ! Write the actual unpadded scalar FFT grid, with x changing fastest.
    integer :: dim(3), iy, iz, offset, f
    dim=[dffts%nr1,dffts%nr2,dffts%nr3]
    if (doublegrid .or. dfftp%nnr/=dffts%nnr) error stop 'need a common charge and wave FFT grid'
    if (dffts%nr1x*dffts%nr2x*dffts%nr3x>dffts%nnr) error stop 'unsupported distributed FFT layout'
    call set_vrs(vrs,vltot,v%of_r,kedtau,v%kin_r,dfftp%nnr,nspin,doublegrid)
    call allocate_bec_type(nkb,ncheck,becp)
    open(newunit=f,file='potential.bin',form='unformatted',access='stream',status='new')
    write(f) 'QEHL',1,dim,ns,cell
    do iz=0,dim(3)-1
       do iy=0,dim(2)-1
          offset=dffts%nr1x*(iy+dffts%nr2x*iz)
          write(f) vrs(offset+1:offset+dim(1),1)
       enddo
    enddo
    close(f)
  end subroutine

  subroutine operator_check
    ! vkb still holds the unshifted QE projectors. Check full actions,
    ! including the FFT grid convention, independently of dat.wfn.
    integer :: l, b, f
    real(dp) :: angle
    complex(dp), allocatable :: x(:,:), y(:,:)
    character(64) :: filename
    xk(:,ik)=matmul(bg,frac)
    call g2_kin(ik)
    allocate(x(npwx,ncheck),y(npwx,ncheck))
    x=(0._dp,0._dp)
    x(minloc(g2kin(1:ng),dim=1),1)=1._dp
    x(maxloc(g2kin(1:ng),dim=1),2)=1._dp
    do b=3,ncheck
       do l=1,ng
          angle=modulo(real(l,dp)*sqrt(real(2*b+1,dp)),twopi)
          x(l,b)=cmplx(cos(angle),sin(angle),dp)/(1._dp+g2kin(l))**(b-3)
       enddo
       x(1:ng,b)=x(1:ng,b)/sqrt(sum(abs(x(1:ng,b))**2))
    enddo
    call h_psi(npwx,ng,ncheck,x,y)
    write(filename,'("action",i0,".bin")') k
    open(newunit=f,file=trim(filename),form='unformatted',access='stream',status='new')
    write(f) k,ng,ncheck,frac,g,g2kin(perm),x(perm,:),y(perm,:)
    close(f)
  end subroutine

  subroutine unphase(atom,p)
    integer, intent(in) :: atom
    complex(dp), intent(out) :: p(ng)
    integer :: l
    real(dp) :: angle
    do l=1,ng
       angle=twopi*dot_product(frac+real(g(:,l),dp),positions(:,atom))
       p(l)=cmplx(cos(angle),sin(angle),dp)
    enddo
  end subroutine

  subroutine stripped(delta,y)
    ! delta is a Cartesian displacement in inverse bohr. Keep igk fixed.
    real(dp), intent(in) :: delta(3)
    complex(dp), intent(out) :: y(ng,nc)
    complex(dp) :: factor
    integer :: it,ib,offset,known,atom
    real(dp) :: arg,x(3)
    x=matmul(bg,frac)+delta/tpiba
    call init_us_2(ng,igk_k(1,ik),x,vkb)
    offset=0
    do it=1,ntyp
       atom=first(it)
       known=ofsbeta(atom)
       arg=alat*dot_product(delta,tau(:,atom))
       factor=cmplx(cos(arg),sin(arg),dp)
       do ib=1,nh(it)
          y(:,offset+ib)=phase(:,it)*factor*vkb(perm,known+ib)
       enddo
       offset=offset+nh(it)
    enddo
    if (offset/=nc .or. .not.all(ieee_is_finite(abs(y)))) error stop 'invalid NC factors'
  end subroutine

  subroutine check_atoms(y)
    ! For every atom and G compare the compact representation with QE.
    complex(dp), intent(in) :: y(ng,nc)
    complex(dp), allocatable :: p(:)
    integer :: it,atom,ib,base
    allocate(p(ng))
    defect=0._dp
    do atom=1,nat
       it=ityp(atom)
       base=sum(nh(1:it-1))
       call unphase(atom,p)
       do ib=1,nh(it)
          defect=max(defect,maxval(abs(conjg(p)*y(:,base+ib)-vkb(perm,ofsbeta(atom)+ib))))
       enddo
    enddo
    if (.not.(defect<1.e-10_dp)) error stop 'wrong projector phase, order or potential'
  end subroutine
end program
