! This file is part of the zen-opt fork of RESPACK, a modified version of RESPACK 20240804
! (original: https://sites.google.com/view/kazuma7k6r, Copyright (c) 2017 Kazuma Nakamura et al.).
! Copyright (C) 2026 Daniel Guterding
!
! This program is free software: you can redistribute it and/or modify it under the terms of the
! GNU General Public License as published by the Free Software Foundation, version 3 of the License.
! This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without
! even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
! General Public License (GPL/GPLv3.txt) for more details.
!
!
! m_chi_fast -- restructured band-pair loop of calc_chiqw (RESPACK fork, branch zen-opt)
!
! Computes exactly the same quantity as the original OpenMP band-pair loops in chiqw.F
! (q/=0: pc0d -> pchiqw ; q=0: pc0dgm -> pchiqwgm), i.e. for every frequency w
!
!   chi(G,G',w) += sum_{pairs p} sum_k conj(M_pk(G)) * x_pk(w)/NTK * (1-P_occ*P_vir) * M_pk(G')
!
! with M_pk(G) the pair density of (occupied band j at k, virtual band i at k+q) and x_pk(w) the
! generalized-tetrahedron weights.  Only the organisation of the work differs:
!
!  1. Pairs are processed in tiles (block of occupied x block of virtual bands).  For every k the
!     symmetry-rotated wave functions of all bands of a tile are FFT'ed to real space once (the
!     original code did this twice per band pair and k).
!  2. FFTW (planned once) replaces the built-in FFT.  Conventions are identical: backward FFT
!     unnormalised with exp(+i2pi G.r/N), forward FFT with exp(-i2pi G.r/N) and 1/N.
!  3. The umklapp phase exp(-i2pi dG.r/N) applied to u_{k+q}(r) in the original is applied
!     exactly by placing the coefficient C(G) at grid index G-dG before the FFT.
!  4. Sum over k and pairs is one ZGEMM per frequency with K = NTK*npairs rows, parallelised over
!     frequencies into a single shared accumulator (no per-thread copies of chi(G,G',w)).
!  5. q=0: the three head/wing variants differ only in the G=0 row/column of the pair density,
!     so one ZGEMM plus three ZGEMV-based row/column corrections replace three ZGEMMs.
!
! Rounding-level differences to the original arise from the different summation order and FFT.
!
module m_chi_fast
  use, intrinsic :: iso_c_binding
  use omp_lib
  use m_tetrahedron_fast, only: ttrhdrn_chi0_pm
  use m_band_sum, only: band_sum_shift, parent_fermi
  use m_external_velocity, only: velocity_active, velocity_read, velocity_add, velocity_release
  implicit none
  include 'fftw3.f03'
  private
  public :: chi_fast_init, chi_fast_pairs, chi_gpu_inverse
  logical, protected, public, save :: gpu_inverse = .false.
  logical, save :: gpu_head = .false., static_series = .false., static_moments = .false.
  integer, save :: frozen(2) = 0
  public :: chi_fast_series

  integer, save :: n1 = 0, n2 = 0, n3 = 0, ngrid = 0, ldg = 0
  type(c_ptr), save :: plan_bw = c_null_ptr, plan_fw = c_null_ptr
  type(c_ptr), save :: plan_bw4 = c_null_ptr, plan_fw4 = c_null_ptr   ! fast_fft_sp=1 (fftwf)
  logical, save :: fft_sp = .false.
  type(c_ptr), save :: plan_x = c_null_ptr   ! pruned forward FFT: x pass over all (y, z) lines of the grid
  type(c_ptr), save :: plan_x4 = c_null_ptr  ! the same in single precision (fast_fft_sp=1)
  real(8), save :: mem_budget_mb = 4096d0
  logical, save :: verbose = .false.
  logical, save :: gemm_sp = .false.   ! fast_gemm_sp=1: single-precision CGEMM blocks, double-precision accumulation
  logical, save :: use_gpu = .false.   ! flg_gpu=1: CUDA path (chi_gpu.cu)
  ! GPU path with single-precision FFTs: rotated coefficients in single precision, in pinned host memory (kept and
  ! grown as needed; pageable fallback), for the band uploads
  type(c_ptr), save :: pin_ptr = c_null_ptr
  integer(8), save :: pin_cap = 0
  complex(4), allocatable, target, save :: pin_fallback(:)

  interface
    integer(c_int) function chi_gpu_available() bind(C, name='chi_gpu_available')
      import :: c_int
    end function chi_gpu_available
    subroutine chi_gpu_modes(head, inverse) bind(C)
      import :: c_int
      integer(c_int), intent(out) :: head, inverse
    end subroutine chi_gpu_modes
    integer(c_int) function chi_gpu_head(ng, ni, nj, gv, prod) bind(C)
      import :: c_int, c_double, c_double_complex
      integer(c_int), value :: ng, ni, nj
      real(c_double), intent(in) :: gv(ng, 3)
      complex(c_double_complex), intent(out) :: prod(ni, nj, 3)
    end function chi_gpu_head
    integer(c_int) function chi_gpu_inverse(n, a, defect) bind(C)
      import :: c_int, c_double, c_double_complex
      integer(c_int), value :: n
      complex(c_double_complex), intent(inout) :: a(n, n)
      real(c_double), intent(out) :: defect
    end function chi_gpu_inverse
    integer(c_int) function chi_gpu_overlap() bind(C, name='chi_gpu_overlap')
      import :: c_int
    end function chi_gpu_overlap
    integer(c_int) function c_usleep(us) bind(C, name='usleep')
      import :: c_int
      integer(c_int), value :: us
    end function c_usleep
    real(c_double) function chi_gpu_mem_total_mb() bind(C, name='chi_gpu_mem_total_mb')
      import :: c_double
    end function chi_gpu_mem_total_mb
    integer(c_int) function chi_gpu_bands_sp(nb, ldc, coef, ncoef, idx, ubase) bind(C, name='chi_gpu_bands_sp')
      import :: c_int, c_float_complex
      integer(c_int), value :: nb, ldc, ncoef, ubase
      complex(c_float_complex), intent(in) :: coef(*)
      integer(c_int), intent(in) :: idx(*)
    end function chi_gpu_bands_sp
    type(c_ptr) function chi_gpu_host_alloc(nbytes) bind(C, name='chi_gpu_host_alloc')
      import :: c_ptr, c_size_t
      integer(c_size_t), value :: nbytes
    end function chi_gpu_host_alloc
    subroutine chi_gpu_host_free(p) bind(C, name='chi_gpu_host_free')
      import :: c_ptr
      type(c_ptr), value :: p
    end subroutine chi_gpu_host_free
    integer(c_int) function chi_gpu_wcache_begin(nb, nk, ntg) bind(C, name='chi_gpu_wcache_begin')
      import :: c_int
      integer(c_int), value :: nb, nk, ntg
    end function chi_gpu_wcache_begin
    integer(c_int) function chi_gpu_wcache_put(slot0, nrun, ikr, src) bind(C, name='chi_gpu_wcache_put')
      import :: c_int, c_float_complex
      integer(c_int), value :: slot0, nrun, ikr
      complex(c_float_complex), intent(in) :: src(*)
    end function chi_gpu_wcache_put
    integer(c_int) function chi_gpu_bands_rot(nb, slot0, ikr, ncoef, jmap, pmap, trs, idx, ubase) &
         bind(C, name='chi_gpu_bands_rot')
      import :: c_int, c_double_complex
      integer(c_int), value :: nb, slot0, ikr, ncoef, trs, ubase
      integer(c_int), intent(in) :: jmap(*), idx(*)
      complex(c_double_complex), intent(in) :: pmap(*)
    end function chi_gpu_bands_rot
    integer(c_int) function chi_gpu_init(n1, n2, n3, fbatch, verbose, fft_sp) bind(C, name='chi_gpu_init')
      import :: c_int
      integer(c_int), value :: n1, n2, n3, fbatch, verbose, fft_sp
    end function chi_gpu_init
    integer(c_int) function chi_gpu_q_begin(NG, nen, lq0, ext) bind(C, name='chi_gpu_q_begin')
      import :: c_int
      integer(c_int), value :: NG, nen, lq0
      integer(c_int), intent(in) :: ext(*)
    end function chi_gpu_q_begin
    integer(c_int) function chi_gpu_tile_begin(rows, nu, np, pj, pi) bind(C, name='chi_gpu_tile_begin')
      import :: c_int
      integer(c_int), value :: rows, nu, np
      integer(c_int), intent(in) :: pj(*), pi(*)
    end function chi_gpu_tile_begin
    integer(c_int) function chi_gpu_bands(nb, ldc, coef, ncoef, idx, ubase) bind(C, name='chi_gpu_bands')
      import :: c_int, c_double_complex
      integer(c_int), value :: nb, ldc, ncoef, ubase
      complex(c_double_complex), intent(in) :: coef(*)
      integer(c_int), intent(in) :: idx(*)
    end function chi_gpu_bands
    integer(c_int) function chi_gpu_pairs(ik0, NTK, ubJ, ubI, scl) bind(C, name='chi_gpu_pairs')
      import :: c_int, c_double
      integer(c_int), value :: ik0, NTK, ubJ, ubI
      real(c_double), value :: scl
    end function chi_gpu_pairs
    integer(c_int) function chi_gpu_gemm(W, V, kc, ldw, row0, nrw) bind(C, name='chi_gpu_gemm')
      import :: c_int, c_double_complex
      complex(c_double_complex), intent(in) :: W(*), V(*)
      integer(c_int), value :: kc, ldw, row0, nrw
    end function chi_gpu_gemm
    integer(c_int) function chi_gpu_q_end(chi, Y, Z) bind(C, name='chi_gpu_q_end')
      import :: c_int, c_double_complex
      complex(c_double_complex) :: chi(*), Y(*), Z(*)
    end function chi_gpu_q_end
  end interface

  complex(8), parameter :: zone = (1d0, 0d0), zzero = (0d0, 0d0), zimag = (0d0, 1d0)

contains

  !---------------------------------------------------------------------------------------------
  logical function static_switch(name)
    character(*), intent(in) :: name
    character(8) :: flag
    integer :: stat
    call get_environment_variable(name, flag, status=stat)
    if (stat /= 0 .and. stat /= 1) error stop 'chi_fast: cannot read static integration setting'
    select case (flag)
    case ('1')
      static_switch = .true.
    case ('', '0')
      static_switch = .false.
    case default
      write(*,'(3a)') ' chi_fast: ', name, ' must be 0 or 1'
      error stop 'chi_fast: invalid static integration setting'
    end select
  end function

  subroutine read_frozen()
    character(32) :: value
    integer :: stat, k, n
    frozen = 0
    call get_environment_variable('RESPACK_STATIC_FROZEN_BANDS', value, status=stat)
    if (stat == 1) return
    if (stat /= 0) error stop 'chi_fast: cannot read RESPACK_STATIC_FROZEN_BANDS'
    n = len_trim(value)
    k = index(value,':')
    if (k <= 1 .or. k >= n) error stop 'frozen: expected first:last'
    if (verify(value(:k-1)//value(k+1:n),'0123456789') /= 0 .or. &
        value(:1) == '0' .or. value(k+1:k+1) == '0') error stop 'frozen: expected first:last'
    read(value(:k-1),*,iostat=stat) frozen(1)
    if (stat /= 0) error stop 'frozen: invalid first band'
    read(value(k+1:n),*,iostat=stat) frozen(2)
    if (stat /= 0) error stop 'frozen: invalid last band'
  end subroutine

  pure logical function frozen_pair(i, j)
    integer, intent(in) :: i, j
    frozen_pair = i >= frozen(1) .and. i <= frozen(2) .and. j >= frozen(1) .and. j <= frozen(2)
  end function

  subroutine chi_fast_series(comm, rank, fast, nf, eta, crpa, n, occ, skip, energy, mu, prob)
    use mpi, only: MPI_Bcast, MPI_LOGICAL, MPI_INTEGER, MPI_SUCCESS
    use ieee_arithmetic, only: ieee_is_finite
    use m_static_gap, only: frozen_gap
    integer, intent(in) :: comm, rank, fast, nf, crpa, n, occ, skip
    real(8), intent(in) :: eta, energy(:,:), mu
    complex(8), intent(inout) :: prob(:,:)
    real(8), parameter :: tol = 1.d-10
    real(8) :: gap, defect
    integer :: stat
    logical :: rule(2)
    if (rank == 0) then
      rule(1) = static_switch('RESPACK_STATIC_SERIES')
      rule(2) = static_switch('RESPACK_STATIC_MOMENTS')
      call read_frozen()
    end if
    call MPI_Bcast(rule, 2, MPI_LOGICAL, 0, comm, stat)
    if (stat /= MPI_SUCCESS) error stop 'chi_fast: MPI_Bcast failed'
    call MPI_Bcast(frozen, 2, MPI_INTEGER, 0, comm, stat)
    if (stat /= MPI_SUCCESS) error stop 'chi_fast: frozen band broadcast failed'
    static_series = rule(1)
    static_moments = rule(2)
    if (static_moments .and. .not. static_series) &
      error stop 'chi_fast: RESPACK_STATIC_MOMENTS requires RESPACK_STATIC_SERIES=1'
    if (frozen(1) /= 0) then
      if (.not. static_series .or. crpa /= 1 .or. fast /= 1 .or. nf /= 1) &
        error stop 'frozen: requires fast static band-cRPA with RESPACK_STATIC_SERIES=1'
      if (n < 2 .or. n > size(energy,1) .or. n > size(prob,1)) error stop 'frozen: wrong spectrum length'
      if (.not. all(ieee_is_finite(energy(:n,:)))) error stop 'frozen: nonfinite energy'
      call frozen_gap(frozen(1),frozen(2),occ,skip,minval(energy(:n,:),dim=2),maxval(energy(:n,:),dim=2),mu,eta,gap)
      if (.not. all(ieee_is_finite(abs(prob(:n,:)))) .or. any(abs(aimag(prob(:n,:))) > tol) .or. &
          any(real(prob(:n,:)) < 0.d0) .or. any(real(prob(:n,:)) > 1.d0+tol)) error stop 'frozen: invalid probability'
      defect = maxval(abs(prob(frozen(1):frozen(2),:)-zone))
      if (defect > tol) error stop 'frozen: declared bands are not completely projected'
      prob(:n,:) = min(real(prob(:n,:)),1.d0)
      prob(frozen(1):frozen(2),:) = zone
      if (rank == 0) then
        write(*,'(a,i0,a,i0)') ' chi_fast: static frozen bands ',frozen(1),':',frozen(2)
        write(*,'(a,3es24.15)') ' chi_fast: gap, eta (Ha), projector defect ',gap,eta,defect
      end if
    else if (eta == 0.d0) then
      error stop 'chi_fast: zero broadening requires RESPACK_STATIC_FROZEN_BANDS'
    end if
    if (static_series) then
      if (fast /= 1 .or. nf /= 1 .or. .not. ieee_is_finite(eta) .or. eta < 0.d0) &
        error stop 'chi_fast: static series requires flg_fast=1, one frequency and nonnegative broadening'
      if (rank == 0) write(*,'(a)') ' chi_fast: static tetrahedron series enabled'
      if (rank == 0 .and. static_moments) write(*,'(a)') ' chi_fast: static tetrahedron moments enabled'
    end if
  end subroutine

  subroutine chi_fast_init(nx, ny, nz, mem_mb, lverbose, lgemm_sp, lgpu, lfft_sp)
    integer, intent(in) :: nx, ny, nz
    real(8), intent(in) :: mem_mb
    logical, intent(in) :: lverbose, lgemm_sp, lgpu, lfft_sp
    integer(c_int) :: rc, head_mode, inv_mode
    complex(c_float_complex), pointer :: buf4(:)
    type(c_ptr) :: p
    complex(c_double_complex), pointer :: buf(:)

    n1 = nx; n2 = ny; n3 = nz
    ngrid = nx*ny*nz
    ldg = ((ngrid + 7)/8)*8        ! column stride: multiple of 128 bytes -> all columns keep the planning alignment
    if (mem_mb > 0d0) mem_budget_mb = mem_mb
    verbose = lverbose
    gemm_sp = lgemm_sp
    p = fftw_alloc_complex(int(ldg, c_size_t))
    call c_f_pointer(p, buf, [ldg])
    ! Fortran array u(n1,n2,n3) <-> FFTW row-major (n3,n2,n1)
    plan_bw = fftw_plan_dft_3d(n3, n2, n1, buf, buf, FFTW_BACKWARD, FFTW_MEASURE)
    plan_fw = fftw_plan_dft_3d(n3, n2, n1, buf, buf, FFTW_FORWARD, FFTW_MEASURE)
    plan_x = fftw_plan_many_dft(1, [n1], n2*n3, buf, [n1], 1, n1, buf, [n1], 1, n1, FFTW_FORWARD, FFTW_MEASURE)
    call fftw_free(p)
    fft_sp = lfft_sp
    if (fft_sp .and. .not. lgpu) then
      p = fftwf_alloc_complex(int(ldg, c_size_t))
      call c_f_pointer(p, buf4, [ldg])
      plan_bw4 = fftwf_plan_dft_3d(n3, n2, n1, buf4, buf4, FFTW_BACKWARD, FFTW_MEASURE)
      plan_fw4 = fftwf_plan_dft_3d(n3, n2, n1, buf4, buf4, FFTW_FORWARD, FFTW_MEASURE)
      plan_x4 = fftwf_plan_many_dft(1, [n1], n2*n3, buf4, [n1], 1, n1, buf4, [n1], 1, n1, FFTW_FORWARD, FFTW_MEASURE)
      call fftwf_free(p)
      if (.not. c_associated(plan_bw4) .or. .not. c_associated(plan_fw4)) then
        write(6,*) 'chi_fast_init: FFTW (single precision) planning failed'; stop
      end if
    end if
    if (.not. c_associated(plan_bw) .or. .not. c_associated(plan_fw)) then
      write(6,*) 'chi_fast_init: FFTW planning failed'; stop
    end if
    if (verbose) write(6,'(a,3i5,a,f10.1,a,l2,a,l2)') ' chi_fast: FFTW grid ', n1, n2, n3, ' ; memory budget (MB) ', &
         mem_budget_mb, ' ; single-precision GEMM:', gemm_sp, ' ; single-precision FFT:', fft_sp
    use_gpu = lgpu
    gpu_head = .false.
    gpu_inverse = .false.
    if (use_gpu) then
      if (chi_gpu_available() /= 1) then
        write(6,*) 'flg_gpu=1, but calc_chiqw was built without CUDA (cmake -DRESPACK_CUDA=ON)'; stop
      end if
      rc = chi_gpu_init(nx, ny, nz, 0, merge(1, 0, lverbose), merge(1, 0, lfft_sp))   ! 0: batch size automatic
      if (rc /= 0) then
        write(6,*) 'chi_gpu_init failed, code ', rc; error stop
      end if
      call chi_gpu_modes(head_mode, inv_mode)
      gpu_head = head_mode == 1
      gpu_inverse = inv_mode == 1
      if (verbose) write(6,'(a)') ' chi_fast: GPU path (pair densities and chi0 on the GPU)'
    end if
  end subroutine chi_fast_init

  !---------------------------------------------------------------------------------------------
  pure integer function gidx(i, j, k)
    integer, intent(in) :: i, j, k
    gidx = modulo(i, n1) + 1 + modulo(j, n2)*n1 + modulo(k, n3)*n1*n2
  end function gidx

  !---------------------------------------------------------------------------------------------
  subroutine chi_fast_pairs(lq0, NTK, NTG, Nk_irr, nbufo, nbufv, NTB, N_PAIR, ipair, jpair, &
       OCC, VIR, d8, OCC4, VIR4, d4, wf_sp, E_OCC, E_VIR, P_OCC, P_VIR, &
       SK0, q, numirr, numrot, trs, NG0, KG0, RW, rginv, pg, nsymq, nnp, L1, L2, L3, packing, &
       LG0, NGeps, No_G_0, b1, b2, b3, MAT_NL, off_v, off_o, &
       dmna, dmnr, nkb1, nkb2, nkb3, imt1, index_kpt, Ef, delt, nen, em, &
       pchi, pchigm)
    logical, intent(in) :: lq0
    integer, intent(in) :: NTK, NTG, Nk_irr, nbufo, nbufv, NTB, N_PAIR
    integer, intent(in) :: ipair(N_PAIR), jpair(N_PAIR)
    ! wave functions in double (OCC, VIR) or, with wf_sp, in single precision (OCC4, VIR4); the unused pair is a
    ! placeholder. d8, d4: (NTG, nbufo, nbufv, Nk_irr) of the arrays as passed
    integer, intent(in) :: d8(4), d4(4)
    complex(8), intent(in) :: OCC(d8(1), d8(2), d8(4)), VIR(d8(1), d8(3), d8(4))
    complex(4), intent(in) :: OCC4(d4(1), d4(2), d4(4)), VIR4(d4(1), d4(3), d4(4))
    logical, intent(in) :: wf_sp
    real(8), intent(in) :: E_OCC(nbufo, Nk_irr), E_VIR(nbufv, Nk_irr)
    complex(8), intent(in) :: P_OCC(nbufo, NTK), P_VIR(nbufv, NTK)
    real(8), intent(in) :: SK0(3, NTK), q(3)
    integer, intent(in) :: numirr(NTK), numrot(NTK), trs(NTK), NG0(NTK), KG0(3, NTG, NTK), RW(3, NTK)
    integer, intent(in) :: nsymq, nnp, L1, L2, L3
    real(8), intent(in) :: rginv(3, 3, nsymq)
    integer, intent(in) :: pg(3, nsymq)
    integer, intent(in) :: packing(-L1:L1, -L2:L2, -L3:L3, Nk_irr)
    integer, intent(in) :: NGeps, No_G_0
    integer, intent(in) :: LG0(3, NTG)
    real(8), intent(in) :: b1(3), b2(3), b3(3)
    complex(8), intent(in) :: MAT_NL(:, :, :, :)
    integer, intent(in) :: off_v, off_o
    real(8), intent(in) :: dmna, dmnr, Ef, delt
    integer, intent(in) :: nkb1, nkb2, nkb3, nen
    integer, intent(in) :: imt1(*), index_kpt(nkb1, nkb2, nkb3)
    complex(8), intent(in) :: em(nen)
    complex(8), intent(inout), optional, contiguous :: pchi(:, :, :)        ! (NGeps,NGeps,nen)   q/=0
    complex(8), intent(inout), optional, contiguous :: pchigm(:, :, :, :)   ! (NGeps,NGeps,nen,3) q=0

    external :: search_kq, make_C0

    integer, allocatable :: kpq(:), shG(:, :), ext(:), k3d(:)
    integer, allocatable :: jlist(:), ilist(:), posj(:), posi(:)
    integer, allocatable :: tcount(:), tstart(:), tpairs(:), fill(:)
    integer :: nJ, nI, bj, bi, nbj, nbi, ntile, it, ip, ik, ikb1, ikb2, ikb3, t
    integer :: np, rows, nthr
    real(8) :: bytes_pair, bytes_thrA, budget, scl
    integer(8) :: npmax
    complex(8), allocatable :: A(:, :), W(:, :), V(:, :), Wn(:, :)
    complex(4), allocatable :: A4(:, :)
    complex(8), allocatable :: chiT(:, :, :), Yh(:, :, :), Zh(:, :, :), Dacc(:, :)
    integer, allocatable :: ext0(:)
    integer(c_int) :: rcg
    integer, allocatable :: tj(:), ti(:), pjl(:), pil(:)
    integer :: ntj, nti
    real(8) :: t0, t1, tA, tB, tC, tArot, tAbnd, tApair   ! phase A (GPU): rotation / bands / pairs (host wall)
    integer :: itn, lev0, spl, nsub, isub, lpa, lpb
    ! overlap mode (chi_gpu_overlap, integrated GPUs): weight sub-blocks done for the current / next tile, shared by
    ! the two threads of a tile (written by the weights thread only); cdone: the GPU thread is through the tile
    logical :: ovl
    integer :: nwc, nwn, cdone
    logical :: gpu_rot                         ! wave-function rotation on the GPU (tile cache of irreducible bands)
    real(8) :: bytes_band, tsq
    ! pruned forward FFT (the NGeps components of the eps sphere only): x pass over all lines, gather of the needed x
    ! columns (y contiguous), y pass, gather of the needed (x, y) pairs (z contiguous), z pass
    logical :: prune
    integer :: nsx, npxy
    integer, allocatable :: sxl(:), pxs(:), pxy(:), gp(:), gz(:)
    type(c_ptr) :: plan_y, plan_z

    if (ngrid == 0) then
      write(6,*) 'chi_fast_pairs: chi_fast_init not called'; stop
    end if
    if (N_PAIR <= 0) return
    if (size(MAT_NL, 2) > 0) then
      if (any(shape(MAT_NL) /= [3, NTB, NTB, Nk_irr])) error stop 'chi_fast: wrong nonlocal array size'
      if (velocity_active) error stop 'chi_fast: duplicate nonlocal term'
    end if
    if (lq0 .and. velocity_active) call velocity_read(off_v + minval(ipair), off_v + maxval(ipair), &
                                                     off_o + minval(jpair), off_o + maxval(jpair))
    nthr = omp_get_max_threads()
    scl = 1d0/dble(ngrid)

    !--- k+q mapping and umklapp shifts
    allocate(kpq(NTK), shG(3, NTK))
    do ik = 1, NTK
      shG(:, ik) = 0
      if (lq0) then
        kpq(ik) = ik
      else
        call search_kq(NTK, SK0, q(1), q(2), q(3), ik, kpq(ik), shG(1, ik))
      end if
    end do
    !--- extraction indices (-G_L on the compact grid), k -> position in the 3D tetrahedron mesh
    allocate(ext(NGeps))
    do t = 1, NGeps
      ext(t) = gidx(-LG0(1, t), -LG0(2, t), -LG0(3, t))
    end do
    block
      integer, allocatable :: xm(:), pm(:)
      integer :: e0, x, y, k
      real(8) :: rel
      character(len=8) :: ev
      integer :: lev, st
      type(c_ptr) :: pb
      complex(c_double_complex), pointer :: bb(:)
      complex(c_float_complex), pointer :: bb4(:)
      allocate(xm(0:n1 - 1), sxl(n1), gp(NGeps), gz(NGeps))
      xm = -1
      nsx = 0
      do t = 1, NGeps
        x = mod(ext(t) - 1, n1)
        if (xm(x) < 0) xm(x) = 1
      end do
      do x = 0, n1 - 1
        if (xm(x) > 0) then
          xm(x) = nsx; nsx = nsx + 1; sxl(nsx) = x
        end if
      end do
      allocate(pm(0:nsx*n2 - 1), pxs(nsx*n2), pxy(nsx*n2))
      pm = -1
      npxy = 0
      do t = 1, NGeps
        e0 = ext(t) - 1
        x = mod(e0, n1); y = mod(e0/n1, n2)
        k = xm(x) + nsx*y
        if (pm(k) < 0) then
          pm(k) = npxy; npxy = npxy + 1; pxs(npxy) = xm(x); pxy(npxy) = y
        end if
        gp(t) = pm(k); gz(t) = e0/(n1*n2)
      end do
      ! y and z passes relative to a full pass; as on the GPU: worthwhile below ~1.6 (RESPACK_CPU_PRUNE=0/1 forces)
      rel = (dble(nsx)*n2*n3 + dble(npxy)*n3)/dble(ngrid)
      prune = rel < 1.6d0
      call get_environment_variable('RESPACK_CPU_PRUNE', ev, lev, st)
      if (st == 0 .and. lev > 0) prune = ev(1:1) == '1'
      if (use_gpu) prune = .false.     ! the GPU path prunes on the GPU (chi_gpu.cu)
      plan_y = c_null_ptr; plan_z = c_null_ptr
      if (prune .and. fft_sp) then    ! y and z plans in single precision for phase_a_sp
        pb = fftwf_alloc_complex(int(max(nsx*n2*n3, npxy*n3), c_size_t))
        call c_f_pointer(pb, bb4, [max(nsx*n2*n3, npxy*n3)])
        plan_y = fftwf_plan_many_dft(1, [n2], nsx*n3, bb4, [n2], 1, n2, bb4, [n2], 1, n2, FFTW_FORWARD, FFTW_MEASURE)
        plan_z = fftwf_plan_many_dft(1, [n3], npxy, bb4, [n3], 1, n3, bb4, [n3], 1, n3, FFTW_FORWARD, FFTW_MEASURE)
        call fftwf_free(pb)
        if (.not. c_associated(plan_y) .or. .not. c_associated(plan_z) .or. .not. c_associated(plan_x4)) prune = .false.
      else if (prune) then
        pb = fftw_alloc_complex(int(max(nsx*n2*n3, npxy*n3), c_size_t))
        call c_f_pointer(pb, bb, [max(nsx*n2*n3, npxy*n3)])
        plan_y = fftw_plan_many_dft(1, [n2], nsx*n3, bb, [n2], 1, n2, bb, [n2], 1, n2, FFTW_FORWARD, FFTW_MEASURE)
        plan_z = fftw_plan_many_dft(1, [n3], npxy, bb, [n3], 1, n3, bb, [n3], 1, n3, FFTW_FORWARD, FFTW_MEASURE)
        call fftw_free(pb)
        if (.not. c_associated(plan_y) .or. .not. c_associated(plan_z) .or. .not. c_associated(plan_x)) prune = .false.
      end if
      if (verbose .and. .not. use_gpu) write(6,'(a,i6,a,a,a,i4,a,i4,a,i6,a,i6,a,f5.2,a)') ' chi_fast: NG', NGeps, ', pruned forward FFTs ', &
           merge('on ', 'off', prune), ' (x columns', nsx, ' of', n1, ', (x,y) pairs', npxy, ' of', n1*n2, &
           '; y+z passes', rel, ' of a full pass)'
      deallocate(xm, pm)
    end block
    allocate(k3d(NTK))
    do ikb3 = 1, nkb3
      do ikb2 = 1, nkb2
        do ikb1 = 1, nkb1
          k3d(index_kpt(ikb1, ikb2, ikb3)) = ikb1 + (ikb2 - 1)*nkb1 + (ikb3 - 1)*nkb1*nkb2
        end do
      end do
    end do

    !--- distinct occupied / virtual bands occurring in the pair list
    allocate(posj(nbufo), posi(nbufv))
    posj = 0; posi = 0
    do ip = 1, N_PAIR
      posj(jpair(ip)) = 1; posi(ipair(ip)) = 1
    end do
    nJ = count(posj > 0); nI = count(posi > 0)
    allocate(jlist(nJ), ilist(nI))
    nJ = 0
    do t = 1, nbufo
      if (posj(t) > 0) then; nJ = nJ + 1; jlist(nJ) = t; posj(t) = nJ; end if
    end do
    nI = 0
    do t = 1, nbufv
      if (posi(t) > 0) then; nI = nI + 1; ilist(nI) = t; posi(t) = nI; end if
    end do

    !--- tile size from the memory budget
    bytes_pair = 16d0*dble(NTK)*dble(NGeps + nen + merge(3, 0, lq0))     ! A, W, V rows of one pair
    if (use_gpu) then
      ! GPU path: A, W, V of a tile live on the GPU (W also on the host, twice with the overlap of phase B), the
      ! real-space work of phase A as well. Budget: 60 % of the device memory left after chi(NG, NG, nen) and 2 GB
      ! for the FFT and GEMM buffers (RESPACK_GPU_TILE_MB overrides). Larger tiles mean fewer rotations, uploads and
      ! band FFTs: each band is handled once per tile containing it (fast_mem_mb applies to the CPU path).
      budget = 0.6d0*(chi_gpu_mem_total_mb() - 16d0*dble(NGeps)**2*dble(nen)/1048576d0 - 2048d0)*1048576d0
      block
        character(len=32) :: ev
        integer :: lev, st
        call get_environment_variable('RESPACK_GPU_TILE_MB', ev, lev, st)
        if (st == 0 .and. lev > 0) then
          read(ev, *, iostat=st) budget
          if (st == 0) budget = budget*1048576d0
        end if
      end block
      budget = max(budget, 64d0*1048576d0)
    else
      budget = 0.7d0*mem_budget_mb*1048576d0
    end if
    npmax = max(1_8, int(budget/bytes_pair, 8))
    bj = int(min(dble(nJ), max(1d0, sqrt(dble(npmax)))))
    bi = int(min(dble(nI), max(1d0, dble(npmax)/dble(bj))))
    if (bi == nI) bj = int(min(dble(nJ), max(1d0, dble(npmax)/dble(nI))))
    ! GPU rotation: per band of the tile also its irreducible coefficients (all k_irr, single precision) and its
    ! real-space grid on the GPU. Square tile t x t with t^2 bytes_pair + 2 t bytes_band <= budget; kept if the tile
    ! has at least min(256, all) pairs, else the CPU rotation (RESPACK_GPU_ROT=0 forces it).
    gpu_rot = use_gpu .and. fft_sp .and. wf_sp .and. .not. lq0
    block
      character(len=8) :: ev
      integer :: lev, st
      call get_environment_variable('RESPACK_GPU_ROT', ev, lev, st)
      if (st == 0 .and. lev > 0) then
        if (ev(1:1) == '0') gpu_rot = .false.
      end if
    end block
    if (gpu_rot) then
      bytes_band = 8d0*(dble(Nk_irr)*dble(NTG) + dble(ngrid))
      tsq = (-bytes_band + sqrt(bytes_band**2 + budget*bytes_pair))/bytes_pair
      bj = int(min(dble(nJ), max(1d0, tsq)))
      bi = int(min(dble(nI), max(1d0, tsq)))
      if (bi == nI) bj = int(min(dble(nJ), max(1d0, (budget - nI*bytes_band)/(nI*bytes_pair + bytes_band))))
      if (bj == nJ) bi = int(min(dble(nI), max(1d0, (budget - nJ*bytes_band)/(nJ*bytes_pair + bytes_band))))
      if (int(bj, 8)*int(bi, 8) < min(256_8, int(nJ, 8)*int(nI, 8)) .or. &
          dble(bj)*dble(bi)*bytes_pair + dble(bj + bi)*bytes_band > budget) then
        gpu_rot = .false.
        bj = int(min(dble(nJ), max(1d0, sqrt(dble(npmax)))))
        bi = int(min(dble(nI), max(1d0, dble(npmax)/dble(bj))))
        if (bi == nI) bj = int(min(dble(nJ), max(1d0, dble(npmax)/dble(nI))))
      end if
    end if
    ! CPU path: per-thread real-space buffers of phase A must also fit (into the remaining 30 %)
    do
      if (use_gpu) exit
      bytes_thrA = 16d0*dble(ldg)*dble(bj + bi + 1)*dble(nthr)
      if (bytes_thrA <= 0.3d0*mem_budget_mb*1048576d0 .or. (bj == 1 .and. bi == 1)) exit
      if (bj >= bi) then; bj = max(1, bj/2); else; bi = max(1, bi/2); end if
    end do
    nbj = (nJ + bj - 1)/bj
    nbi = (nI + bi - 1)/bi
    ntile = nbj*nbi

    !--- bucket the pairs into tiles (original order kept inside a tile)
    allocate(tcount(ntile), tstart(ntile + 1), tpairs(N_PAIR), fill(ntile))
    tcount = 0
    do ip = 1, N_PAIR
      t = ((posj(jpair(ip)) - 1)/bj)*nbi + (posi(ipair(ip)) - 1)/bi + 1
      tcount(t) = tcount(t) + 1
    end do
    tstart(1) = 1
    do t = 1, ntile
      tstart(t + 1) = tstart(t) + tcount(t)
    end do
    fill = 0
    do ip = 1, N_PAIR
      t = ((posj(jpair(ip)) - 1)/bj)*nbi + (posi(ipair(ip)) - 1)/bi + 1
      tpairs(tstart(t) + fill(t)) = ip
      fill(t) = fill(t) + 1
    end do
    if (verbose) write(6,'(a,l2,a,i8,a,2i6,a,2i6,a,i6)') ' chi_fast: q0=', lq0, ' pairs=', N_PAIR, &
         ' bands(occ,vir)=', nJ, nI, ' tile=', bj, bi, ' ntile=', ntile
    if (verbose .and. gpu_rot) write(6,'(a,f8.2,a)') " chi_fast: wave-function rotation on the GPU, cache of the" &
         //" irreducible bands per tile ", 8d0*dble(Nk_irr)*dble(NTG)*dble(bj + bi)/1073741824d0, " GB"

    tA = 0d0; tB = 0d0; tC = 0d0; tArot = 0d0; tAbnd = 0d0; tApair = 0d0
    allocate(tj(bj), ti(bi))
    if (use_gpu) then
      allocate(ext0(NGeps))
      ext0 = ext - 1
      rcg = chi_gpu_q_begin(NGeps, nen, merge(1, 0, lq0), ext0)
      call gpu_check(rcg, 'chi_gpu_q_begin')
      if (lq0) then
        allocate(Dacc(nen, 3))
        Dacc = zzero
      end if
    end if
    ! With the GPU, phases B and C run in sub-blocks of spl pairs (about 4 x 8192 rows): while the main thread
    ! drives the chi products of sub-block s on the GPU, a second thread computes the tetrahedron weights of
    ! sub-block s+1, or of the first sub-block of the next tile (all GPU calls stay on the main thread). The
    ! weights start after phase A, whose CPU part (rotation, short parallel loops) would otherwise compete for the
    ! cores; during phase C the main thread mostly waits for the GPU. Only the first sub-block of the first tile
    ! runs alone.
    if (use_gpu) then
      lev0 = omp_get_max_active_levels()
      if (lev0 < 2) call omp_set_max_active_levels(2)
      spl = max(1, 32768/NTK)
      ovl = chi_gpu_overlap() == 1
      nwn = 0
      itn = next_tile(0)
      if (itn > 0) then
        allocate(Wn(NTK*tcount(itn), nen))
        if (.not. ovl) then   ! overlap mode: computed during the pair densities of the first tile
          t0 = omp_get_wtime()
          call phase_b(itn, 1, min(spl, tcount(itn)), Wn)
          tB = tB + omp_get_wtime() - t0
        end if
      end if
    end if
    do it = 1, ntile
      np = tcount(it)
      if (np == 0) cycle
      rows = NTK*np
      ! bands of this tile and local pair -> (jl, il)
      ntj = 0; nti = 0
      allocate(pjl(np), pil(np))
      block
        integer :: ljpos(nbufo), lipos(nbufv), jb, ib
        ljpos = 0; lipos = 0
        do t = 1, np
          ip = tpairs(tstart(it) + t - 1)
          jb = jpair(ip); ib = ipair(ip)
          if (ljpos(jb) == 0) then; ntj = ntj + 1; tj(ntj) = jb; ljpos(jb) = ntj; end if
          if (lipos(ib) == 0) then; nti = nti + 1; ti(nti) = ib; lipos(ib) = nti; end if
          pjl(t) = ljpos(jb); pil(t) = lipos(ib)
        end do
      end block

      if (use_gpu) then
        allocate(A(1, 1))                       ! pair densities live on the GPU
        call move_alloc(Wn, W)                  ! weights of this tile, computed during the previous tile
        nwc = nwn; nwn = 0                      ! (overlap mode: nwc of its sub-blocks are done)
        itn = next_tile(it)
        if (itn > 0) allocate(Wn(NTK*tcount(itn), nen))
      else
        allocate(A(rows, NGeps), W(rows, nen))
      end if
      if (lq0) then
        allocate(V(rows, 3))
      else
        allocate(V(1, 1))
      end if

      if (use_gpu .and. ovl) then
        ! Overlap mode (integrated GPUs, where the pair densities are mostly GPU time and the CPU would wait): the
        ! main thread drives the pair densities and then the chi products of each sub-block as soon as its weights
        ! are there; a second thread computes the weight sub-blocks of this tile in order, then those of the next
        ! tile until the main thread is through. All GPU calls stay on the main thread.
        nsub = (np + spl - 1)/spl
        cdone = 0
        !$omp parallel num_threads(2) default(shared)
        if (omp_get_thread_num() == 0) then
          block
            integer :: is, ka, kb, kd, ierr
            real(8) :: s0
            s0 = omp_get_wtime()
            call phase_a_gpu()
            tA = tA + omp_get_wtime() - s0
            do is = 1, nsub
              do
                !$omp atomic read
                kd = nwc
                if (kd >= is) exit
                ierr = c_usleep(200_c_int)
              end do
              !$omp flush
              ka = (is - 1)*spl + 1
              kb = min(np, is*spl)
              s0 = omp_get_wtime()
              call phase_c_gpu(ka, kb)
              tC = tC + omp_get_wtime() - s0
            end do
            !$omp atomic write
            cdone = 1
          end block
        else
          block
            integer :: kd, nsubn, kn
            real(8) :: s1
            nsubn = 0
            if (itn > 0) nsubn = (tcount(itn) + spl - 1)/spl
            do
              if (nwc < nsub) then
                s1 = omp_get_wtime()
                call phase_b(it, nwc*spl + 1, min(np, (nwc + 1)*spl), W)
                tB = tB + omp_get_wtime() - s1
                kn = nwc + 1
                !$omp flush
                !$omp atomic write
                nwc = kn
              else if (itn > 0 .and. nwn < nsubn) then
                !$omp atomic read
                kd = cdone
                if (kd == 1) exit
                s1 = omp_get_wtime()
                call phase_b(itn, nwn*spl + 1, min(tcount(itn), (nwn + 1)*spl), Wn)
                tB = tB + omp_get_wtime() - s1
                nwn = nwn + 1
              else
                exit
              end if
            end do
          end block
        end if
        !$omp end parallel
      else if (use_gpu) then
        t0 = omp_get_wtime()
        call phase_a_gpu()
        tA = tA + omp_get_wtime() - t0
        nsub = (np + spl - 1)/spl
        do isub = 1, nsub
          lpa = (isub - 1)*spl + 1
          lpb = min(np, isub*spl)
          !$omp parallel num_threads(2) default(shared)
          if (omp_get_thread_num() == 0) then
            t0 = omp_get_wtime()
            call phase_c_gpu(lpa, lpb)
            tC = tC + omp_get_wtime() - t0
          else
            t1 = omp_get_wtime()
            if (isub < nsub) then
              call phase_b(it, lpb + 1, min(np, lpb + spl), W)
            else if (itn > 0) then
              call phase_b(itn, 1, min(spl, tcount(itn)), Wn)
            end if
            tB = tB + omp_get_wtime() - t1
          end if
          !$omp end parallel
        end do
      else
        t0 = omp_get_wtime()
        if (fft_sp) then
          call phase_a_sp()
        else
          call phase_a()
        end if
        tA = tA + omp_get_wtime() - t0
        t0 = omp_get_wtime()
        call phase_b(it, 1, np, W)
        tB = tB + omp_get_wtime() - t0
        t0 = omp_get_wtime()
        call phase_c()
        tC = tC + omp_get_wtime() - t0
      end if

      deallocate(A, W, V, pjl, pil)
    end do
    if (use_gpu) then
      if (lq0) then
        allocate(chiT(NGeps, NGeps, nen), Yh(NGeps, 3, nen), Zh(NGeps, 3, nen))
        rcg = chi_gpu_q_end(chiT, Yh, Zh)
        call gpu_check(rcg, 'chi_gpu_q_end')
        ! same assembly as the CPU path, with chi, y, z, d summed over all tiles
        block
          integer :: ie, ix, G0
          G0 = No_G_0
          do ie = 1, nen
            do ix = 1, 3
              pchigm(:, :, ie, ix) = pchigm(:, :, ie, ix) + chiT(:, :, ie)
              pchigm(:, G0, ie, ix) = pchigm(:, G0, ie, ix) + Yh(:, ix, ie) - chiT(:, G0, ie)
              pchigm(G0, :, ie, ix) = pchigm(G0, :, ie, ix) + Zh(:, ix, ie) - chiT(G0, :, ie)
              pchigm(G0, G0, ie, ix) = pchigm(G0, G0, ie, ix) + Dacc(ie, ix) - Yh(G0, ix, ie) - Zh(G0, ix, ie) &
                   + chiT(G0, G0, ie)
            end do
          end do
        end block
        deallocate(chiT, Yh, Zh, Dacc)
      else
        block
          complex(8) :: dmy(1)
          rcg = chi_gpu_q_end(pchi, dmy, dmy)
        end block
        call gpu_check(rcg, 'chi_gpu_q_end')
      end if
      deallocate(ext0)
      if (lev0 < 2) call omp_set_max_active_levels(lev0)
    end if
    if (lq0 .and. velocity_active) call velocity_release()
    ! with the GPU, the tetrahedron time runs concurrently (except for the first tile): the sum is not the wall time
    if (verbose) write(6,'(a,3f10.2)') ' chi_fast: time (s) pair densities / tetrahedron / zgemm ', tA, tB, tC
    if (verbose .and. use_gpu) write(6,'(a,3f10.2)') ' chi_fast: pair densities (s) CPU rotation / bands (upload, FFT) /' &
         //' pairs (products, FFT, gather) ', tArot, tAbnd, tApair
    if (fft_sp) then
      if (c_associated(plan_y)) call fftwf_destroy_plan(plan_y)
      if (c_associated(plan_z)) call fftwf_destroy_plan(plan_z)
    else
      if (c_associated(plan_y)) call fftw_destroy_plan(plan_y)
      if (c_associated(plan_z)) call fftw_destroy_plan(plan_z)
    end if

  contains

    !------------------------------------------------------------------------------------------
    ! phase A: pair densities M_pk(G) -> A(ik+NTK*(p-1), G); q=0 also the k.p G=0 elements -> V
    subroutine phase_a()
      !$omp parallel default(shared)
      block
        type(c_ptr) :: pbuf, pbc
        complex(c_double_complex), pointer :: ubuf(:, :), bx(:), cz(:)
        complex(8), allocatable :: cbuf(:), cJ(:, :), cI(:, :), pmap(:)
        integer, allocatable :: jmap(:), gpos(:)
        integer :: ik, ikq, ikir, iop, ikirq, iopq, jl, il, ig, lp, row, jb, ib, ix, g
        complex(8) :: sumv(3), vm(3), nlvm(3)
        real(8) :: gv(3), del

        pbuf = fftw_alloc_complex(int(ldg, c_size_t)*int(bj + bi + 1, c_size_t))
        call c_f_pointer(pbuf, ubuf, [ldg, bj + bi + 1])     ! columns 1..ntj: occ, bj+1..bj+nti: vir, last: product
        allocate(cbuf(NTG), pmap(NTG), jmap(NTG), gpos(NTG))
        if (prune) then   ! per-thread buffers of the y and z passes (FFTW alignment)
          pbc = fftw_alloc_complex(int(nsx*n2*n3 + npxy*n3 + 8, c_size_t))
          call c_f_pointer(pbc, bx, [nsx*n2*n3 + npxy*n3 + 8])
          cz => bx(((nsx*n2*n3 + 7)/8)*8 + 1:)
        end if
        if (lq0) then
          allocate(cJ(NTG, bj), cI(NTG, bi))
        end if

        !$omp do schedule(dynamic,1)
        do ik = 1, NTK
          ikq = kpq(ik)
          ikir = numirr(ik); iop = numrot(ik)
          ! rotation map, phase factors and grid positions once per k point (make_C0 per band before)
          call make_C0_map(NTG, trs(ik), NG0(ik), KG0(1, 1, ik), RW(1, ik), rginv(1, 1, iop), pg(1, iop), &
               nnp, L1, L2, L3, packing(-L1, -L2, -L3, ikir), jmap, pmap)
          do ig = 1, NG0(ik)
            gpos(ig) = gidx(KG0(1, ig, ik), KG0(2, ig, ik), KG0(3, ig, ik))
          end do
          do jl = 1, ntj
            jb = tj(jl)
            if (wf_sp) then
              call c0_apply_s8(NG0(ik), trs(ik), jmap, pmap, OCC4(1, jb, ikir), cbuf)
            else
              call c0_apply(NG0(ik), trs(ik), jmap, pmap, OCC(1, jb, ikir), cbuf)
            end if
            ubuf(:, jl) = zzero
            do ig = 1, NG0(ik)
              ubuf(gpos(ig), jl) = cbuf(ig)
            end do
            call fftw_execute_dft(plan_bw, ubuf(:, jl), ubuf(:, jl))
            if (lq0) cJ(1:NG0(ik), jl) = cbuf(1:NG0(ik))
          end do
          ikirq = numirr(ikq); iopq = numrot(ikq)
          call make_C0_map(NTG, trs(ikq), NG0(ikq), KG0(1, 1, ikq), RW(1, ikq), rginv(1, 1, iopq), pg(1, iopq), &
               nnp, L1, L2, L3, packing(-L1, -L2, -L3, ikirq), jmap, pmap)
          do ig = 1, NG0(ikq)
            gpos(ig) = gidx(KG0(1, ig, ikq) - shG(1, ik), KG0(2, ig, ikq) - shG(2, ik), KG0(3, ig, ikq) - shG(3, ik))
          end do
          do il = 1, nti
            ib = ti(il)
            if (wf_sp) then
              call c0_apply_s8(NG0(ikq), trs(ikq), jmap, pmap, VIR4(1, ib, ikirq), cbuf)
            else
              call c0_apply(NG0(ikq), trs(ikq), jmap, pmap, VIR(1, ib, ikirq), cbuf)
            end if
            ubuf(:, bj + il) = zzero
            do ig = 1, NG0(ikq)
              ubuf(gpos(ig), bj + il) = cbuf(ig)
            end do
            call fftw_execute_dft(plan_bw, ubuf(:, bj + il), ubuf(:, bj + il))
            if (lq0) cI(1:NG0(ikq), il) = cbuf(1:NG0(ikq))
          end do
          do lp = 1, np
            jl = pjl(lp); il = pil(lp)
            row = ik + NTK*(lp - 1)
            ubuf(1:ngrid, bj + bi + 1) = conjg(ubuf(1:ngrid, bj + il))*ubuf(1:ngrid, jl)
            if (prune) then
              call prune_fw(ubuf(:, bj + bi + 1), bx, cz)
              do g = 1, NGeps
                A(row, g) = cz(gz(g) + 1 + n3*gp(g))*scl
              end do
            else
              call fftw_execute_dft(plan_fw, ubuf(:, bj + bi + 1), ubuf(:, bj + bi + 1))
              do g = 1, NGeps
                A(row, g) = ubuf(ext(g), bj + bi + 1)*scl
              end do
            end if
            if (lq0) then
              ! calc_VMab (ikq=ik at q=0) + non-local correction + energy denominator, as in chiqw.F
              jb = tj(jl); ib = ti(il)
              sumv = zzero
              do ig = 1, NG0(ik)
                gv(:) = dble(KG0(1, ig, ik))*b1(:) + dble(KG0(2, ig, ik))*b2(:) + dble(KG0(3, ig, ik))*b3(:)
                sumv(:) = sumv(:) + gv(:)*conjg(cI(ig, il))*cJ(ig, jl)
              end do
              if (velocity_active) call velocity_add(ik, ib + off_v, jb + off_o, wf_sp, sumv)
              vm(:) = sumv(:)*zimag
              del = E_VIR(ib, numirr(ikq)) - E_OCC(jb, numirr(ik))
              nlvm = zzero
              if (size(MAT_NL, 2) > 0) nlvm(:) = MAT_NL(:, ib + off_v, jb + off_o, numirr(ik))
              if (abs(del) <= delt .or. frozen_pair(ib+off_v,jb+off_o)) then
                V(row, :) = zzero
              else
                V(row, :) = -zimag*(vm(:) - nlvm(:))/del
              end if
            end if
          end do
        end do
        !$omp end do

        deallocate(cbuf, pmap, jmap, gpos)
        if (lq0) deallocate(cJ, cI)
        call fftw_free(pbuf)
        if (prune) call fftw_free(pbc)
      end block
      !$omp end parallel
    end subroutine phase_a

    subroutine phase_a_sp()   ! as phase_a, grid functions/FFTs in single precision (fast_fft_sp=1)
      !$omp parallel default(shared)
      block
        type(c_ptr) :: pbuf, pbc
        complex(c_float_complex), pointer :: ubuf(:, :), bx(:), cz(:)
        complex(8), allocatable :: cbuf(:), cJ(:, :), cI(:, :), pmap(:)
        integer, allocatable :: jmap(:), gpos(:)
        integer :: ik, ikq, ikir, iop, ikirq, iopq, jl, il, ig, lp, row, jb, ib, ix, g
        complex(8) :: sumv(3), vm(3), nlvm(3)
        real(8) :: gv(3), del

        pbuf = fftwf_alloc_complex(int(ldg, c_size_t)*int(bj + bi + 1, c_size_t))
        call c_f_pointer(pbuf, ubuf, [ldg, bj + bi + 1])     ! columns 1..ntj: occ, bj+1..bj+nti: vir, last: product
        allocate(cbuf(NTG), pmap(NTG), jmap(NTG), gpos(NTG))
        if (prune) then   ! per-thread buffers of the y and z passes (FFTW alignment)
          pbc = fftwf_alloc_complex(int(nsx*n2*n3 + npxy*n3 + 16, c_size_t))
          call c_f_pointer(pbc, bx, [nsx*n2*n3 + npxy*n3 + 16])
          cz => bx(((nsx*n2*n3 + 15)/16)*16 + 1:)
        end if
        if (lq0) then
          allocate(cJ(NTG, bj), cI(NTG, bi))
        end if

        !$omp do schedule(dynamic,1)
        do ik = 1, NTK
          ikq = kpq(ik)
          ikir = numirr(ik); iop = numrot(ik)
          call make_C0_map(NTG, trs(ik), NG0(ik), KG0(1, 1, ik), RW(1, ik), rginv(1, 1, iop), pg(1, iop), &
               nnp, L1, L2, L3, packing(-L1, -L2, -L3, ikir), jmap, pmap)
          do ig = 1, NG0(ik)
            gpos(ig) = gidx(KG0(1, ig, ik), KG0(2, ig, ik), KG0(3, ig, ik))
          end do
          do jl = 1, ntj
            jb = tj(jl)
            if (wf_sp) then
              call c0_apply_s8(NG0(ik), trs(ik), jmap, pmap, OCC4(1, jb, ikir), cbuf)
            else
              call c0_apply(NG0(ik), trs(ik), jmap, pmap, OCC(1, jb, ikir), cbuf)
            end if
            ubuf(:, jl) = (0.0, 0.0)
            do ig = 1, NG0(ik)
              ubuf(gpos(ig), jl) = cmplx(cbuf(ig), kind=4)
            end do
            call fftwf_execute_dft(plan_bw4, ubuf(:, jl), ubuf(:, jl))
            if (lq0) cJ(1:NG0(ik), jl) = cbuf(1:NG0(ik))
          end do
          ikirq = numirr(ikq); iopq = numrot(ikq)
          call make_C0_map(NTG, trs(ikq), NG0(ikq), KG0(1, 1, ikq), RW(1, ikq), rginv(1, 1, iopq), pg(1, iopq), &
               nnp, L1, L2, L3, packing(-L1, -L2, -L3, ikirq), jmap, pmap)
          do ig = 1, NG0(ikq)
            gpos(ig) = gidx(KG0(1, ig, ikq) - shG(1, ik), KG0(2, ig, ikq) - shG(2, ik), KG0(3, ig, ikq) - shG(3, ik))
          end do
          do il = 1, nti
            ib = ti(il)
            if (wf_sp) then
              call c0_apply_s8(NG0(ikq), trs(ikq), jmap, pmap, VIR4(1, ib, ikirq), cbuf)
            else
              call c0_apply(NG0(ikq), trs(ikq), jmap, pmap, VIR(1, ib, ikirq), cbuf)
            end if
            ubuf(:, bj + il) = (0.0, 0.0)
            do ig = 1, NG0(ikq)
              ubuf(gpos(ig), bj + il) = cmplx(cbuf(ig), kind=4)
            end do
            call fftwf_execute_dft(plan_bw4, ubuf(:, bj + il), ubuf(:, bj + il))
            if (lq0) cI(1:NG0(ikq), il) = cbuf(1:NG0(ikq))
          end do
          do lp = 1, np
            jl = pjl(lp); il = pil(lp)
            row = ik + NTK*(lp - 1)
            ubuf(1:ngrid, bj + bi + 1) = conjg(ubuf(1:ngrid, bj + il))*ubuf(1:ngrid, jl)
            if (prune) then
              call prune_fw4(ubuf(:, bj + bi + 1), bx, cz)
              do g = 1, NGeps
                A(row, g) = cmplx(cz(gz(g) + 1 + n3*gp(g)), kind=8)*scl
              end do
            else
              call fftwf_execute_dft(plan_fw4, ubuf(:, bj + bi + 1), ubuf(:, bj + bi + 1))
              do g = 1, NGeps
                A(row, g) = cmplx(ubuf(ext(g), bj + bi + 1), kind=8)*scl
              end do
            end if
            if (lq0) then
              ! calc_VMab (ikq=ik at q=0) + non-local correction + energy denominator, as in chiqw.F
              jb = tj(jl); ib = ti(il)
              sumv = zzero
              do ig = 1, NG0(ik)
                gv(:) = dble(KG0(1, ig, ik))*b1(:) + dble(KG0(2, ig, ik))*b2(:) + dble(KG0(3, ig, ik))*b3(:)
                sumv(:) = sumv(:) + gv(:)*conjg(cI(ig, il))*cJ(ig, jl)
              end do
              if (velocity_active) call velocity_add(ik, ib + off_v, jb + off_o, wf_sp, sumv)
              vm(:) = sumv(:)*zimag
              del = E_VIR(ib, numirr(ikq)) - E_OCC(jb, numirr(ik))
              nlvm = zzero
              if (size(MAT_NL, 2) > 0) nlvm(:) = MAT_NL(:, ib + off_v, jb + off_o, numirr(ik))
              if (abs(del) <= delt .or. frozen_pair(ib+off_v,jb+off_o)) then
                V(row, :) = zzero
              else
                V(row, :) = -zimag*(vm(:) - nlvm(:))/del
              end if
            end if
          end do
        end do
        !$omp end do

        deallocate(cbuf, pmap, jmap, gpos)
        if (lq0) deallocate(cJ, cI)
        call fftwf_free(pbuf)
        if (prune) call fftwf_free(pbc)
      end block
      !$omp end parallel
    end subroutine phase_a_sp

    ! pruned forward FFT of one grid f (x pass in place) -> cz(z + n3 (p - 1)), p over the needed (x, y) pairs
    subroutine prune_fw(f, bx, cz)
      complex(c_double_complex), intent(inout), contiguous :: f(:), bx(:), cz(:)
      integer :: x, y, z, sx, pp
      call fftw_execute_dft(plan_x, f, f)
      do z = 0, n3 - 1
        do sx = 1, nsx
          x = sxl(sx)
          do y = 0, n2 - 1
            bx(1 + y + n2*(sx - 1 + nsx*z)) = f(1 + x + n1*(y + n2*z))
          end do
        end do
      end do
      call fftw_execute_dft(plan_y, bx, bx)
      do pp = 1, npxy
        do z = 0, n3 - 1
          cz(1 + z + n3*(pp - 1)) = bx(1 + pxy(pp) + n2*(pxs(pp) + nsx*z))
        end do
      end do
      call fftw_execute_dft(plan_z, cz, cz)
    end subroutine prune_fw

    ! as prune_fw in single precision (phase_a_sp)
    subroutine prune_fw4(f, bx, cz)
      complex(c_float_complex), intent(inout), contiguous :: f(:), bx(:), cz(:)
      integer :: x, y, z, sx, pp
      call fftwf_execute_dft(plan_x4, f, f)
      do z = 0, n3 - 1
        do sx = 1, nsx
          x = sxl(sx)
          do y = 0, n2 - 1
            bx(1 + y + n2*(sx - 1 + nsx*z)) = f(1 + x + n1*(y + n2*z))
          end do
        end do
      end do
      call fftwf_execute_dft(plan_y, bx, bx)
      do pp = 1, npxy
        do z = 0, n3 - 1
          cz(1 + z + n3*(pp - 1)) = bx(1 + pxy(pp) + n2*(pxs(pp) + nsx*z))
        end do
      end do
      call fftwf_execute_dft(plan_z, cz, cz)
    end subroutine prune_fw4

    !------------------------------------------------------------------------------------------
    ! GPU phase A: wave-function rotation on the CPU, grid/FFT/pair-density work on the GPU
    subroutine phase_a_gpu()
      use, intrinsic :: ieee_arithmetic
      complex(8), allocatable :: cJ(:, :), cI(:, :), pmapJ(:), pmapI(:)
      complex(8), allocatable :: head_sum(:, :, :)
      complex(4), pointer, contiguous :: c4(:, :)
      logical :: sp_up
      integer(c_int), allocatable :: idxJ(:), idxI(:), pj0(:), pi0(:)
      integer, allocatable :: jmapJ(:), jmapI(:)
      integer :: ik, ikq, ikir, iop, ikirq, iopq, jl, il, ig, lp, ikr, l0
      real(8) :: ta0
      ! single-precision uploads with single-precision FFTs; q = 0 keeps double precision (k.p terms from cJ, cI)
      sp_up = fft_sp .and. .not. lq0
      if (gpu_rot) then
        ! irreducible coefficients of the tile's bands to the GPU, consecutive bands in one copy
        ta0 = omp_get_wtime()
        rcg = chi_gpu_wcache_begin(ntj + nti, Nk_irr, NTG)
        call gpu_check(rcg, 'chi_gpu_wcache_begin')
        do ikr = 1, Nk_irr
          l0 = 1
          do jl = 1, ntj
            if (jl == ntj) then
              rcg = chi_gpu_wcache_put(l0 - 1, jl - l0 + 1, ikr - 1, OCC4(1, tj(l0), ikr))
            else if (tj(jl + 1) /= tj(jl) + 1) then
              rcg = chi_gpu_wcache_put(l0 - 1, jl - l0 + 1, ikr - 1, OCC4(1, tj(l0), ikr))
              l0 = jl + 1
            end if
          end do
          l0 = 1
          do il = 1, nti
            if (il == nti) then
              rcg = chi_gpu_wcache_put(ntj + l0 - 1, il - l0 + 1, ikr - 1, VIR4(1, ti(l0), ikr))
            else if (ti(il + 1) /= ti(il) + 1) then
              rcg = chi_gpu_wcache_put(ntj + l0 - 1, il - l0 + 1, ikr - 1, VIR4(1, ti(l0), ikr))
              l0 = il + 1
            end if
          end do
        end do
        call gpu_check(rcg, 'chi_gpu_wcache_put')
        tAbnd = tAbnd + omp_get_wtime() - ta0
        allocate(cJ(1, 1), cI(1, 1))
      else if (sp_up) then
        call pinned_c4(int(NTG, 8)*int(ntj + nti, 8))
        if (c_associated(pin_ptr)) then
          call c_f_pointer(pin_ptr, c4, [NTG, ntj + nti])
        else
          c4(1:NTG, 1:ntj + nti) => pin_fallback(1:int(NTG, 8)*int(ntj + nti, 8))
        end if
        allocate(cJ(1, 1), cI(1, 1))
      else
        allocate(cJ(NTG, ntj), cI(NTG, nti))
        if (lq0 .and. gpu_head) allocate(head_sum(nti, ntj, 3))
      end if
      allocate(idxJ(NTG), idxI(NTG), pj0(np), pi0(np))
      allocate(pmapJ(NTG), pmapI(NTG), jmapJ(NTG), jmapI(NTG))
      pj0 = pjl(1:np) - 1
      pi0 = pil(1:np) - 1
      rcg = chi_gpu_tile_begin(rows, ntj + nti, np, pj0, pi0)
      call gpu_check(rcg, 'chi_gpu_tile_begin')
      do ik = 1, NTK
        ikq = kpq(ik)
        ikir = numirr(ik); iop = numrot(ik)
        ikirq = numirr(ikq); iopq = numrot(ikq)
        ! rotation maps and phase factors once per k point, then per band only gather and multiply
        ta0 = omp_get_wtime()
        call make_C0_map(NTG, trs(ik), NG0(ik), KG0(1, 1, ik), RW(1, ik), rginv(1, 1, iop), pg(1, iop), &
             nnp, L1, L2, L3, packing(-L1, -L2, -L3, ikir), jmapJ, pmapJ)
        call make_C0_map(NTG, trs(ikq), NG0(ikq), KG0(1, 1, ikq), RW(1, ikq), rginv(1, 1, iopq), pg(1, iopq), &
             nnp, L1, L2, L3, packing(-L1, -L2, -L3, ikirq), jmapI, pmapI)
        if (gpu_rot) then
          continue                     ! rotation on the GPU (chi_gpu_bands_rot)
        else if (sp_up) then
          !$omp parallel do schedule(static)
          do jl = 1, ntj
            if (wf_sp) then
              call c0_apply_s(NG0(ik), trs(ik), jmapJ, pmapJ, OCC4(1, tj(jl), ikir), c4(:, jl))
            else
              call c0_apply_sp(NG0(ik), trs(ik), jmapJ, pmapJ, OCC(1, tj(jl), ikir), c4(:, jl))
            end if
          end do
          !$omp end parallel do
          !$omp parallel do schedule(static)
          do il = 1, nti
            if (wf_sp) then
              call c0_apply_s(NG0(ikq), trs(ikq), jmapI, pmapI, VIR4(1, ti(il), ikirq), c4(:, ntj + il))
            else
              call c0_apply_sp(NG0(ikq), trs(ikq), jmapI, pmapI, VIR(1, ti(il), ikirq), c4(:, ntj + il))
            end if
          end do
          !$omp end parallel do
        else
          !$omp parallel do schedule(static)
          do jl = 1, ntj
            if (wf_sp) then
              call c0_apply_s8(NG0(ik), trs(ik), jmapJ, pmapJ, OCC4(1, tj(jl), ikir), cJ(1, jl))
            else
              call c0_apply(NG0(ik), trs(ik), jmapJ, pmapJ, OCC(1, tj(jl), ikir), cJ(1, jl))
            end if
          end do
          !$omp end parallel do
          !$omp parallel do schedule(static)
          do il = 1, nti
            if (wf_sp) then
              call c0_apply_s8(NG0(ikq), trs(ikq), jmapI, pmapI, VIR4(1, ti(il), ikirq), cI(1, il))
            else
              call c0_apply(NG0(ikq), trs(ikq), jmapI, pmapI, VIR(1, ti(il), ikirq), cI(1, il))
            end if
          end do
          !$omp end parallel do
        end if
        do ig = 1, NG0(ik)
          idxJ(ig) = gidx(KG0(1, ig, ik), KG0(2, ig, ik), KG0(3, ig, ik)) - 1
        end do
        do ig = 1, NG0(ikq)
          idxI(ig) = gidx(KG0(1, ig, ikq) - shG(1, ik), KG0(2, ig, ikq) - shG(2, ik), KG0(3, ig, ikq) - shG(3, ik)) - 1
        end do
        tArot = tArot + omp_get_wtime() - ta0
        ta0 = omp_get_wtime()
        if (gpu_rot) then
          rcg = chi_gpu_bands_rot(ntj, 0, ikir - 1, NG0(ik), jmapJ, pmapJ, trs(ik), idxJ, 0)
          call gpu_check(rcg, 'chi_gpu_bands_rot (occ)')
          rcg = chi_gpu_bands_rot(nti, ntj, ikirq - 1, NG0(ikq), jmapI, pmapI, trs(ikq), idxI, ntj)
          call gpu_check(rcg, 'chi_gpu_bands_rot (vir)')
        else if (sp_up) then
          rcg = chi_gpu_bands_sp(ntj, NTG, c4(:, 1:ntj), NG0(ik), idxJ, 0)
          call gpu_check(rcg, 'chi_gpu_bands_sp (occ)')
          rcg = chi_gpu_bands_sp(nti, NTG, c4(:, ntj + 1:ntj + nti), NG0(ikq), idxI, ntj)
          call gpu_check(rcg, 'chi_gpu_bands_sp (vir)')
        else
          rcg = chi_gpu_bands(ntj, NTG, cJ, NG0(ik), idxJ, 0)
          call gpu_check(rcg, 'chi_gpu_bands (occ)')
          rcg = chi_gpu_bands(nti, NTG, cI, NG0(ikq), idxI, ntj)
          call gpu_check(rcg, 'chi_gpu_bands (vir)')
        end if
        tAbnd = tAbnd + omp_get_wtime() - ta0
        if (lq0) then
          ! Replace only the kinetic G sum. Check first, middle and last
          ! requested pairs before including the nonlocal term or dividing.
          if (gpu_head) then
            block
              real(8), allocatable :: gv(:, :)
              complex(8) :: direct(3)
              real(8) :: err
              integer :: k, ng, probe, slot
              ng = NG0(ik)
              if (ikq /= ik .or. ng /= NG0(ikq)) error stop 'chi_gpu_head: inconsistent Gamma map'
              allocate(gv(ng, 3))
              do k = 1, ng
                gv(k, :) = dble(KG0(1, k, ik))*b1(:) + dble(KG0(2, k, ik))*b2(:) + dble(KG0(3, k, ik))*b3(:)
              end do
              rcg = chi_gpu_head(ng, nti, ntj, gv, head_sum)
              call gpu_check(rcg, 'chi_gpu_head')
              if (.not. all(ieee_is_finite(abs(head_sum)))) error stop 'chi_gpu_head: nonfinite G sum'
              err = 0.d0
              do probe = 1, 3
                slot = 1 + (np - 1)*(probe - 1)/2
                direct = zzero
                do k = 1, ng
                  direct = direct + gv(k, :)*conjg(cI(k, pil(slot)))*cJ(k, pjl(slot))
                end do
                if (.not. all(ieee_is_finite(abs(direct)))) error stop 'chi_gpu_head: nonfinite reference'
                err = max(err, maxval(abs(direct - head_sum(pil(slot), pjl(slot), :))))
              end do
              if (err > 1.d-10) then
                write(6,*) 'chi_gpu_head: k, max absolute sample error', ik, err
                error stop 'chi_gpu_head: scalar comparison failed'
              end if
              if (verbose) write(6,'(a,i5,a,es12.4)') ' chi_gpu_head: k=', ik, ' sample error=', err
            end block
          end if
          !$omp parallel do schedule(dynamic,16)
          do lp = 1, np
            block
              integer :: jb, ib, ix, row, igg
              complex(8) :: sumv(3), vm(3), nlvm(3)
              real(8) :: gv(3), del
              jb = tj(pjl(lp)); ib = ti(pil(lp))
              row = ik + NTK*(lp - 1)
              if (gpu_head) then
                sumv = head_sum(pil(lp), pjl(lp), :)
              else
                sumv = zzero
                do igg = 1, NG0(ik)
                  gv(:) = dble(KG0(1, igg, ik))*b1(:) + dble(KG0(2, igg, ik))*b2(:) + dble(KG0(3, igg, ik))*b3(:)
                  sumv(:) = sumv(:) + gv(:)*conjg(cI(igg, pil(lp)))*cJ(igg, pjl(lp))
                end do
              end if
              if (velocity_active) call velocity_add(ik, ib + off_v, jb + off_o, wf_sp, sumv)
              vm(:) = sumv(:)*zimag
              del = E_VIR(ib, numirr(ikq)) - E_OCC(jb, numirr(ik))
              nlvm = zzero
              if (size(MAT_NL, 2) > 0) nlvm(:) = MAT_NL(:, ib + off_v, jb + off_o, numirr(ik))
              if (abs(del) <= delt .or. frozen_pair(ib+off_v,jb+off_o)) then
                V(row, :) = zzero
              else
                V(row, :) = -zimag*(vm(:) - nlvm(:))/del
              end if
            end block
          end do
          !$omp end parallel do
        end if
        ta0 = omp_get_wtime()
        rcg = chi_gpu_pairs(ik - 1, NTK, 0, ntj, scl)
        call gpu_check(rcg, 'chi_gpu_pairs')
        tApair = tApair + omp_get_wtime() - ta0
      end do
      deallocate(cJ, cI, idxJ, idxI, pj0, pi0, pmapJ, pmapI, jmapJ, jmapI)
    end subroutine phase_a_gpu

    !------------------------------------------------------------------------------------------
    ! GPU phase C: accumulate products into the double-precision chi on the device
    subroutine phase_c_gpu(lpa, lpb)   ! pairs lpa .. lpb of the tile (rows NTK*(lpa-1)+1 .. NTK*lpb)
      integer, intent(in) :: lpa, lpb
      integer :: kc, ie, ix, r0, nrw
      kc = 2048                ! rows per single-precision CGEMM block (accuracy: SrVO3 eps^-1 4.7e-7 vs 6.9e-6 at 8192)
      r0 = NTK*(lpa - 1)
      nrw = NTK*(lpb - lpa + 1)
      if (lq0) then
        rcg = chi_gpu_gemm(W, V, kc, rows, r0, nrw)
        call gpu_check(rcg, 'chi_gpu_gemm')
        do ie = 1, nen
          do ix = 1, 3
            Dacc(ie, ix) = Dacc(ie, ix) + sum(conjg(V(r0+1:r0+nrw, ix))*W(r0+1:r0+nrw, ie)*V(r0+1:r0+nrw, ix))
          end do
        end do
      else
        rcg = chi_gpu_gemm(W, W, kc, rows, r0, nrw)
        call gpu_check(rcg, 'chi_gpu_gemm')
      end if
    end subroutine phase_c_gpu

    subroutine gpu_check(rc, where)
      integer(c_int), intent(in) :: rc
      character(*), intent(in) :: where
      if (rc /= 0) then
        write(6,*) 'chi_fast: GPU error in ', where, ', code ', rc
        error stop
      end if
    end subroutine gpu_check

    !------------------------------------------------------------------------------------------
    ! pinned single-precision buffer of at least n elements (module-level, kept; pageable fallback)
    subroutine pinned_c4(n)
      integer(8), intent(in) :: n
      if (n <= pin_cap) return
      if (c_associated(pin_ptr)) call chi_gpu_host_free(pin_ptr)
      pin_ptr = c_null_ptr
      pin_cap = 0
      if (allocated(pin_fallback)) deallocate(pin_fallback)
      pin_ptr = chi_gpu_host_alloc(int(8*n, c_size_t))
      if (.not. c_associated(pin_ptr)) then
        if (verbose) write(6,*) 'chi_fast: pinned host memory not available, pageable buffer for the uploads'
        allocate(pin_fallback(n))
      end if
      pin_cap = n
    end subroutine pinned_c4

    ! first non-empty tile after tile i (0: none)
    integer function next_tile(i)
      integer, intent(in) :: i
      integer :: j
      next_tile = 0
      do j = i + 1, ntile
        if (tcount(j) > 0) then
          next_tile = j
          return
        end if
      end do
    end function next_tile

    !------------------------------------------------------------------------------------------
    ! phase B: tetrahedron weights x_pk(w) (same formulas, log ratios via vectorised log/atan2), times cRPA factor
    ! and 1/NTK -> Wo(ik+NTK*(p-1), w) for the pairs p = lpa .. lpb of tile itl (other rows of Wo untouched)
    subroutine phase_b(itl, lpa, lpb, Wo)
      integer, intent(in) :: itl, lpa, lpb
      complex(8), intent(inout) :: Wo(:, :)
      !$omp parallel default(shared)
      block
        complex(8), allocatable :: e1(:), e2(:), xow(:, :), ca1(:), prior(:, :)
        complex(8) :: fac
        integer :: lp, ip, jb, ib, ik, ikq, row
        allocate(e1(NTK), e2(NTK), xow(nen, NTK), ca1(4*nen))
        if (band_sum_shift) allocate(prior(nen, NTK))
        !$omp do schedule(dynamic,1)
        do lp = lpa, lpb
          ip = tpairs(tstart(itl) + lp - 1)
          jb = jpair(ip); ib = ipair(ip)
          if (frozen_pair(ib+off_v,jb+off_o)) then
            Wo(NTK*(lp-1)+1:NTK*lp, :) = zzero
            cycle
          end if
          do ik = 1, NTK
            e1(k3d(ik)) = cmplx(E_OCC(jb, numirr(ik)), 0d0, 8)
            e2(k3d(ik)) = cmplx(E_VIR(ib, numirr(kpq(ik))), 0d0, 8)
          end do
          ! both signs (dsgn=+1,-1) in one pass, vectorised log ratios (m_tetrahedron_fast)
          xow = zzero
          ca1 = zzero
          call ttrhdrn_chi0_pm(dmna, dmnr, nkb1, nkb2, nkb3, imt1, e1, e2, &
                                Ef, Ef, delt, nen, em, ca1, xow, static_series, static_moments)
          if (band_sum_shift) then
            ! Reuse the density products. Only the Fermi cuts differ.
            prior = zzero
            ca1 = zzero
            call ttrhdrn_chi0_pm(dmna, dmnr, nkb1, nkb2, nkb3, imt1, e1, e2, &
                                  parent_fermi, parent_fermi, delt, nen, em, ca1, prior, static_series, static_moments)
            xow = xow - prior
          end if
          do ik = 1, NTK
            ikq = kpq(ik)
            row = ik + NTK*(lp - 1)
            fac = (1d0 - P_OCC(jb, ik)*P_VIR(ib, ikq))/dble(NTK)
            Wo(row, :) = xow(:, k3d(ik))*fac
          end do
        end do
        !$omp end do
        deallocate(e1, e2, xow, ca1)
        if (allocated(prior)) deallocate(prior)
      end block
      !$omp end parallel
    end subroutine phase_b

    !------------------------------------------------------------------------------------------
    ! phase C: chi(:,:,w) += A^H diag(W(:,w)) A, parallel over w (each thread owns whole w slices)
    subroutine phase_c()
      integer :: chunk
      chunk = max(1, min(np, 4096/NTK))          ! pairs per GEMM block (K = NTK*chunk rows)
      if (gemm_sp) then
        allocate(A4(rows, NGeps))
        A4 = cmplx(A, kind=4)
      end if
      !$omp parallel default(shared)
      block
        complex(8), allocatable :: Bc(:, :), T(:, :), wv(:), wcv(:), y(:), z(:)
        complex(4), allocatable :: Bc4(:, :), T4(:, :)
        complex(8) :: d
        integer :: ie, p0, p1, r0, nr, g, ix, G0
        if (gemm_sp) then
          allocate(Bc4(NTK*chunk, NGeps), T4(NGeps, NGeps))
        else
          allocate(Bc(NTK*chunk, NGeps))
        end if
        if (lq0) allocate(T(NGeps, NGeps), wv(rows), wcv(rows), y(NGeps), z(NGeps))
        G0 = No_G_0
        !$omp do schedule(dynamic,1)
        do ie = 1, nen
          if (lq0) T = zzero
          do p0 = 1, np, chunk
            p1 = min(np, p0 + chunk - 1)
            r0 = NTK*(p0 - 1) + 1
            nr = NTK*(p1 - p0 + 1)
            if (gemm_sp) then
              ! single-precision block product, accumulated in double precision
              do g = 1, NGeps
                Bc4(1:nr, g) = A4(r0:r0 + nr - 1, g)*cmplx(W(r0:r0 + nr - 1, ie), kind=4)
              end do
              call cgemm('C', 'N', NGeps, NGeps, nr, (1.0, 0.0), A4(r0, 1), rows, Bc4, NTK*chunk, (0.0, 0.0), &
                   T4, NGeps)
              if (lq0) then
                T = T + cmplx(T4, kind=8)
              else
                pchi(:, :, ie) = pchi(:, :, ie) + cmplx(T4, kind=8)
              end if
            else
              do g = 1, NGeps
                Bc(1:nr, g) = A(r0:r0 + nr - 1, g)*W(r0:r0 + nr - 1, ie)
              end do
              if (lq0) then
                call zgemm('C', 'N', NGeps, NGeps, nr, zone, A(r0, 1), rows, Bc, NTK*chunk, zone, T, NGeps)
              else
                call zgemm('C', 'N', NGeps, NGeps, nr, zone, A(r0, 1), rows, Bc, NTK*chunk, zone, &
                     pchi(:, :, ie), NGeps)
              end if
            end if
          end do
          if (lq0) then
            do ix = 1, 3
              wv(:) = W(:, ie)*V(:, ix)
              wcv(:) = W(:, ie)*conjg(V(:, ix))
              call zgemv('C', rows, NGeps, zone, A, rows, wv, 1, zzero, y, 1)    ! sum conj(A) w v
              call zgemv('T', rows, NGeps, zone, A, rows, wcv, 1, zzero, z, 1)   ! sum conj(v) w A
              d = sum(conjg(V(:, ix))*W(:, ie)*V(:, ix))
              pchigm(:, :, ie, ix) = pchigm(:, :, ie, ix) + T
              pchigm(:, G0, ie, ix) = pchigm(:, G0, ie, ix) + y - T(:, G0)
              pchigm(G0, :, ie, ix) = pchigm(G0, :, ie, ix) + z - T(G0, :)
              ! (G0,G0) now holds old + y0 + z0 - T00; it must be old + d
              pchigm(G0, G0, ie, ix) = pchigm(G0, G0, ie, ix) + d - y(G0) - z(G0) + T(G0, G0)
            end do
          end if
        end do
        !$omp end do
        if (gemm_sp) then
          deallocate(Bc4, T4)
        else
          deallocate(Bc)
        end if
        if (lq0) deallocate(T, wv, wcv, y, z)
      end block
      !$omp end parallel
      if (gemm_sp) deallocate(A4)
    end subroutine phase_c

  end subroutine chi_fast_pairs

  ! one band of make_C0 from the per-k map of make_C0_map: dst = src(jmap)*pmap, conjugated for itrs = -1
  subroutine c0_apply(n, itrs, jmap, pmap, src, dst)
    integer, intent(in) :: n, itrs, jmap(n)
    complex(8), intent(in) :: pmap(n), src(*)
    complex(8), intent(inout) :: dst(*)
    integer :: ig
    if (itrs == 1) then
      do ig = 1, n
        dst(ig) = src(jmap(ig))*pmap(ig)
      end do
    else if (itrs == -1) then
      do ig = 1, n
        dst(ig) = conjg(src(jmap(ig))*pmap(ig))
      end do
    else
      dst(1:n) = (0.0d0, 0.0d0)
    end if
  end subroutine c0_apply

  ! as c0_apply, source and result in single precision (wf_sp)
  subroutine c0_apply_s(n, itrs, jmap, pmap, src, dst)
    integer, intent(in) :: n, itrs, jmap(n)
    complex(8), intent(in) :: pmap(n)
    complex(4), intent(in) :: src(*)
    complex(4), intent(inout) :: dst(*)
    integer :: ig
    if (itrs == 1) then
      do ig = 1, n
        dst(ig) = cmplx(cmplx(src(jmap(ig)), kind=8)*pmap(ig), kind=4)
      end do
    else if (itrs == -1) then
      do ig = 1, n
        dst(ig) = cmplx(conjg(cmplx(src(jmap(ig)), kind=8)*pmap(ig)), kind=4)
      end do
    else
      dst(1:n) = (0.0, 0.0)
    end if
  end subroutine c0_apply_s

  ! as c0_apply, single-precision source, double-precision result (wf_sp, q = 0 k.p terms)
  subroutine c0_apply_s8(n, itrs, jmap, pmap, src, dst)
    integer, intent(in) :: n, itrs, jmap(n)
    complex(8), intent(in) :: pmap(n)
    complex(4), intent(in) :: src(*)
    complex(8), intent(inout) :: dst(*)
    integer :: ig
    if (itrs == 1) then
      do ig = 1, n
        dst(ig) = cmplx(src(jmap(ig)), kind=8)*pmap(ig)
      end do
    else if (itrs == -1) then
      do ig = 1, n
        dst(ig) = conjg(cmplx(src(jmap(ig)), kind=8)*pmap(ig))
      end do
    else
      dst(1:n) = (0.0d0, 0.0d0)
    end if
  end subroutine c0_apply_s8

  ! as c0_apply, result in single precision (GPU uploads with single-precision FFTs)
  subroutine c0_apply_sp(n, itrs, jmap, pmap, src, dst)
    integer, intent(in) :: n, itrs, jmap(n)
    complex(8), intent(in) :: pmap(n), src(*)
    complex(4), intent(inout) :: dst(*)
    integer :: ig
    if (itrs == 1) then
      do ig = 1, n
        dst(ig) = cmplx(src(jmap(ig))*pmap(ig), kind=4)
      end do
    else if (itrs == -1) then
      do ig = 1, n
        dst(ig) = cmplx(conjg(src(jmap(ig))*pmap(ig)), kind=4)
      end do
    else
      dst(1:n) = (0.0, 0.0)
    end if
  end subroutine c0_apply_sp

end module m_chi_fast
