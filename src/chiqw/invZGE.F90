subroutine invZGE(nm,mat)
  use m_chi_fast, only: gpu_inverse, chi_gpu_inverse
  implicit none 
  integer,intent(in)::nm
  complex(8),intent(inout)::mat(nm,nm)
  integer::ipiv(nm)
  integer::Lwork 
  complex(8),ALLOCATABLE::work(:)
  integer::info
  real(8) :: defect
  if (gpu_inverse) then
    info = chi_gpu_inverse(nm, mat, defect)
    if (info /= 0) then
      write(6,*) 'chi_gpu_inverse: failed, n, status', nm, info
      error stop 'GPU dielectric inversion failed'
    end if
    write(6,'(a,i0,a,es18.11)') ' chi_gpu_inverse: n=', nm, ' Frobenius defect=', defect
    return
  end if
  Lwork=10*nm
  allocate(work(Lwork))
  info=0
  call zgetrf(nm,nm,mat,nm,ipiv,info)
!  write(6,*)'finish zgetrf'
  call zgetri(nm,mat,nm,ipiv,work,Lwork,info)
!  write(6,*)'finish zgetri'
  if(info/=0) then
    write(6,*)'info (subrouitine inv):',info
    stop
  end if 
  deallocate(work)
  return 
end subroutine

