! SPDX-License-Identifier: GPL-3.0-only
! Sufficient integer test for all matrix elements of the pair FFT.
module m_transition_grid
  use iso_fortran_env, only: int64, real64
  implicit none
  private
  public :: transition_grid
  ! The first three directions are the coordinate axes. The other
  ! thirteen distinguish the shortest index shifts up to an overall sign.
  integer, parameter :: nd = 16
  integer, parameter :: shifts(3,4:nd) = reshape([ &
    0,0,1, 0,1,-1, 0,1,0, 0,1,1, 1,-1,-1, 1,-1,0, 1,-1,1, &
    1,0,-1, 1,0,0, 1,0,1, 1,1,-1, 1,1,0, 1,1,1 ], [3,nd-3])
contains
  subroutine read_grid(request)
    integer, intent(out) :: request(3)
    character(32) :: text
    integer :: stat, k, i, start
    request = 0
    call get_environment_variable('RESPACK_FFT_GRID', text, status=stat)
    if (stat == 1) return
    if (stat /= 0) error stop 'Invalid RESPACK_FFT_GRID'
    select case (text)
    case ('', 'legacy')
      return
    case ('padded')
      request = -1
    case default
      k = 1
      start = 1
      do i = 1, len_trim(text)+1
        if (i <= len_trim(text)) then
          if (text(i:i) /= 'x') cycle
        end if
        if (k > 3 .or. i <= start .or. i-start > 5) error stop 'Expected RESPACK_FFT_GRID=NxNxN or padded'
        if (verify(text(start:i-1),'0123456789') /= 0) error stop 'Expected positive integers in RESPACK_FFT_GRID'
        read(text(start:i-1),*) request(k)
        k = k+1
        start = i+1
      end do
      if (k /= 4 .or. any(request < 1)) error stop 'Expected three positive dimensions in RESPACK_FFT_GRID'
    end select
  end subroutine read_grid

  subroutine directions(b, guess, u)
    use ieee_arithmetic, only: ieee_is_finite
    real(real64), intent(in) :: b(3,3)
    integer, intent(in) :: guess(3)
    integer, intent(out) :: u(3,nd)
    real(real64) :: v(3), metric(3,3)
    integer :: j
    ! Floating point only proposes separating directions. Rounding can
    ! increase the grid size, but the acceptance test below is integer.
    u = 0
    do j = 1, 3
      u(j,j) = 1
    end do
    metric = matmul(transpose(b), b)
    do j = 4, nd
      v = matmul(metric, real(guess*shifts(:,j),real64))
      if (.not.all(ieee_is_finite(v)) .or. maxval(abs(v)) <= 0) error stop 'Invalid FFT reciprocal metric'
      u(:,j) = nint(4096*(v/maxval(abs(v))))
    end do
  end subroutine directions

  subroutine project(g, n, u, lo, hi)
    integer, intent(in) :: g(:,:), n, u(3,nd)
    integer, intent(out) :: lo(nd), hi(nd)
    integer :: j, i, v
    if (n < 1 .or. n > size(g,2)) error stop 'Invalid reciprocal support count'
    ! make_KG0 uses much smaller indices. Keep each projection and its
    ! three-term bound well within signed 32-bit arithmetic.
    if (minval(g(:,:n)) < -1000 .or. maxval(g(:,:n)) > 1000) error stop 'FFT support index out of range'
    lo = huge(1)
    hi = -huge(1)
    do j = 1, nd
      do i = 1, n
        v = dot_product(u(:,j),g(:,i))
        lo(j) = min(lo(j),v)
        hi(j) = max(hi(j),v)
      end do
    end do
  end subroutine project

  subroutine bounds(sk, kg, ng, sq, lg, ngq, nq, u, base, span)
    real(real64), contiguous, intent(in) :: sk(:,:), sq(:,:)
    integer, contiguous, intent(in) :: kg(:,:,:), ng(:), lg(:,:,:), ngq(:)
    integer, intent(in) :: nq, u(3,nd)
    integer, intent(out) :: base(3), span(nd)
    integer :: nk, ik, iq, ikq, shift(3), lo(nd), hi(nd), h(nd)
    integer, allocatable :: gmin(:,:), gmax(:,:)
    external search_kq
    nk = size(ng)
    allocate(gmin(nd,nk), gmax(nd,nk))
    base = 1
    span = 0
    do ik = 1, nk
      call project(kg(:,:,ik), ng(ik), u, lo, hi)
      gmin(:,ik) = lo
      gmax(:,ik) = hi
      base = max(base, -lo(:3), hi(:3), hi(:3)-lo(:3))
    end do
    do iq = 1, nq
      call project(lg(:,:,iq), ngq(iq), u, lo, hi)
      base = max(base, -lo(:3), hi(:3), hi(:3)-lo(:3))
      do ik = 1, nk
        shift = 0
        if (all(sq(:,iq) == 0.0_real64)) then
          ikq = ik
        else
          ikq = 0
          call search_kq(nk, sk, sq(1,iq), sq(2,iq), sq(3,iq), ik, ikq, shift)
          if (ikq < 1 .or. ikq > nk) error stop 'Cannot map k+q for the FFT grid'
        end if
        ! Product is conj(I)*J, with I at G_i-shift and J at G_j.
        ! Extract at -G_L. Bound both ends of G_j-G_i+shift+G_L.
        h = matmul(shift,u)
        span = max(span, gmax(:,ik)-gmin(:,ikq)+h+hi, &
                         gmax(:,ikq)-gmin(:,ik)-h-lo)
      end do
    end do
    base = base+1
  end subroutine bounds

  logical function safe(grid, u, base, span)
    integer, intent(in) :: grid(3), u(3,nd), base(3), span(nd)
    integer :: j, alias(3)
    safe = .false.
    if (any(grid < base) .or. any(2*grid <= span(:3))) return
    ! Only multiples -1, 0 and 1 of each dimension can still occur.
    do j = 4, nd
      alias = grid*shifts(:,j)
      if (any(abs(alias) > span(:3))) cycle
      if (abs(dot_product(int(u(:,j),int64),int(alias,int64))) <= span(j)) return
    end do
    safe = .true.
  end function safe

  subroutine transition_grid(comm, rank, subrank, sk, kg, ng, sq, lg, ngq, nq, b, nx, ny, nz)
    use mpi, only: MPI_Bcast, MPI_Allreduce, MPI_INTEGER, MPI_MAX, MPI_SUCCESS
    integer, intent(in) :: comm, rank, subrank, nq
    real(real64), contiguous, intent(in) :: sk(:,:), sq(:,:)
    real(real64), intent(in) :: b(3,3)
    integer, contiguous, intent(in) :: kg(:,:,:), ng(:), lg(:,:,:), ngq(:)
    integer, intent(inout) :: nx, ny, nz
    integer :: request(3), local(3+nd), total(3+nd), grid(3), stat, i, u(3,nd), base(3), span(nd)
    integer, external :: algn235
    if (rank == 0) call read_grid(request)
    call MPI_Bcast(request, 3, MPI_INTEGER, 0, comm, stat)
    if (stat /= MPI_SUCCESS) error stop 'FFT grid broadcast failed'
    if (all(request == 0)) return

    grid = [nx, ny, nz]
    if (rank == 0) call directions(b, merge(grid,request,request < 0), u)
    call MPI_Bcast(u, size(u), MPI_INTEGER, 0, comm, stat)
    if (stat /= MPI_SUCCESS) error stop 'FFT direction broadcast failed'
    local = 0
    if (subrank == 0) call bounds(sk, kg, ng, sq, lg, ngq, nq, u, local(:3), local(4:))
    call MPI_Allreduce(local, total, size(total), MPI_INTEGER, MPI_MAX, comm, stat)
    if (stat /= MPI_SUCCESS) error stop 'FFT grid size reduction failed'
    base = total(:3)
    span = total(4:)
    if (rank == 0) then
      write(*,'(a,6(1x,i0))') 'transition_grid legacy base', grid, base
      write(*,'(a,3(1x,i0))') 'transition_grid box spans', span(:3)
      do i = 4, nd
        write(*,'(a,7(1x,i0))') 'transition_grid projection', shifts(:,i), u(:,i), span(i)
      end do
    end if
    if (all(request == -1)) then
      do i = 1, 3
        grid(i) = algn235(max(base(i),grid(i)))
      end do
      do while (.not.safe(grid,u,base,span))
        do i = 1, 3
          if (grid(i) <= span(i)) grid(i) = algn235(grid(i)+1)
        end do
      end do
    else
      grid = request
      do i = 1, 3
        if (grid(i) /= algn235(grid(i))) error stop 'RESPACK_FFT_GRID supports only factors 2, 3 and 5'
      end do
      if (.not.safe(grid,u,base,span)) error stop 'RESPACK_FFT_GRID too small to exclude transition aliasing'
    end if
    if (2_int64*product(int(grid,int64)+1_int64) > huge(1)) error stop 'FFT work array exceeds integer indexing'
    nx = grid(1)
    ny = grid(2)
    nz = grid(3)
    if (rank == 0) write(*,'(a,3(1x,i0))') 'transition_grid selected', grid
  end subroutine transition_grid
end module m_transition_grid
