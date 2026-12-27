! SPDX-License-Identifier: GPL-3.0-only
! Static spectral weights on a clipped tetrahedron. Integrate the four
! barycentric coordinates divided by (linear gap - i * eta). The unit
! tetrahedron has volume 1/6. Both frequency signs and the volume
! fraction from clipping are applied by the caller.
module m_static_gap
  use iso_fortran_env, only: real64
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: static_gap, frozen_gap
contains
  ! Extremal band energies on the whole k mesh give a gap for every
  ! tetrahedron, translated final mesh and pair outside the frozen square.
  ! No sorting assumption within a band class. Energies are in Hartree.
  subroutine frozen_gap(first, last, occ, skip, bottom, top, mu, eta, gap)
    integer, intent(in) :: first, last, occ, skip
    real(real64), intent(in) :: bottom(:), top(:), mu, eta
    real(real64), intent(out) :: gap
    integer :: n, i
    real(real64) :: low, high
    n = size(bottom)
    if (size(top) /= n .or. skip < 0 .or. skip > occ .or. occ < 1 .or. occ >= n .or. &
        first < 1 .or. first > last .or. last > n) error stop 'frozen: invalid band range'
    if (.not. all(ieee_is_finite(bottom)) .or. .not. all(ieee_is_finite(top)) .or. &
        .not. all(ieee_is_finite([mu,eta])) .or. eta < 0 .or. any(bottom > top)) error stop 'frozen: bad spectrum'
    if (any(top(:skip) >= mu) .or. any(bottom(occ+1:) <= mu) .or. &
        any(bottom(skip+1:occ) > mu) .or. any(top(skip+1:occ) < mu)) error stop 'frozen: invalid band classes'
    low = minval(bottom(skip+1:))
    high = maxval(top(:occ))
    gap = huge(gap)
    do i=1,occ
      if (i < first .or. i > last) gap = min(gap,low-top(i))
    end do
    do i=skip+1,n
      if (i < first .or. i > last) gap = min(gap,bottom(i)-high)
    end do
    if (.not. ieee_is_finite(gap) .or. gap == huge(gap) .or. gap <= max(eta, tiny(gap))) &
      error stop 'frozen: retained transition gap must exceed broadening'
  end subroutine

  ! A two-node Gauss rule for each repeated-vertex (five-knot) measure.
  ! The caller has checked that the gaps are positive and narrowly spaced.
  pure subroutine gauss_two(gap, eta, lo, value)
    real(real64), intent(in) :: gap(4), eta, lo
    complex(real64), intent(out) :: value(4)
    real(real64) :: r(4), mid, s2, s3, m(4), a(4), b(4), c(4), t(4), x(4), y(4)
    ! Center the four gaps before inserting the second copy of each
    ! vertex. This avoids subtracting two nearly equal raw moments.
    r = gap-lo
    mid = 0.25_real64*sum(r)
    r = r-mid
    s2 = sum(r*r)
    s3 = sum(r*r*r)
    m = lo+(mid+0.2_real64*r)
    if (s2 == 0) then
      value = cmplx(lo, eta, real64)/((24*lo)*lo+24*eta*eta)
      return
    end if
    ! Central power sums after insertion. The Jacobi matrix has diagonal
    ! m, c and squared off-diagonal a/30. Take the 11 resolvent entry.
    a = s2+0.8_real64*r*r
    b = s3+r*(0.48_real64*r*r-0.6_real64*s2)
    c = m+(2.0_real64/7)*b/a
    t = a/(30*(c*c+eta*eta))
    x = m-t*c
    y = eta*(1+t)
    value = cmplx(x, y, real64)/(24*(x*x+y*y))
  end subroutine

  subroutine static_gap(gap, eta, value, moments)
    real(real64), intent(in) :: gap(4), eta
    complex(real64), intent(out) :: value(4)
    logical, intent(in), optional :: moments
    integer :: visits
    real(real64) :: lo, hi

    if (.not. all(ieee_is_finite(gap)) .or. .not. ieee_is_finite(eta) .or. &
        minval(gap) < -1.e-12_real64 .or. eta < 0 .or. max(eta,minval(gap)) <= tiny(eta)) &
      error stop 'static_gap: invalid energies'
    if (present(moments)) then
      if (moments) then
        lo = minval(gap)
        hi = maxval(gap)
        ! Keep powers, squares and divisions well scaled in binary64.
        if (lo >= max(eta, 1.e-70_real64) .and. hi <= 1.e70_real64) then
          if (64*(hi-lo) <= lo) then
            call gauss_two(gap, eta, lo, value)
            return
          end if
        end if
      end if
    end if
    visits = 0
    call integrate(gap, eta, 0, visits, value)
    if (.not. all(ieee_is_finite(abs(value)))) error stop 'static_gap: nonfinite integral'
  end subroutine

  recursive subroutine integrate(gap, eta, depth, visits, value)
    real(real64), intent(in) :: gap(4), eta
    integer, intent(in) :: depth
    integer, intent(inout) :: visits
    complex(real64), intent(out) :: value(4)
    real(real64) :: center, radius, mag, lo, hi, r(4), h(0:25), p(4)
    complex(real64) :: a(4), b(4), z, phase, coeff
    integer :: j, k, n, imin, imax

    visits = visits+1
    if (depth > 72 .or. visits > 1000000) error stop 'static_gap: subdivision limit, check broadening'
    lo = minval(gap)
    hi = maxval(gap)
    center = lo+0.5_real64*(hi-lo)
    mag = hypot(center, eta)
    radius = 0.5_real64*(hi-lo)/mag
    if (radius > 0.25_real64) then
      ! Bisect the edge with greatest energy separation. Map barycentric
      ! coordinates from the two half-volumes back to the original vertices.
      imin = minloc(gap, dim=1)
      imax = maxloc(gap, dim=1)
      r = gap
      r(imin) = center
      call integrate(r, eta, depth+1, visits, a)
      r = gap
      r(imax) = center
      call integrate(r, eta, depth+1, visits, b)
      value = 0.5_real64*(a+b)
      value(imin) = 0.5_real64*b(imin)+0.25_real64*(a(imin)+b(imax))
      value(imax) = 0.5_real64*a(imax)+0.25_real64*(a(imin)+b(imax))
      return
    end if

    z = cmplx(center, -eta, real64)
    coeff = (1.0_real64/24)/z
    value = coeff
    if (hi == lo) return
    ! Choose a degree such that radius**(n+1) <= 2**(-52).
    if (radius <= 2.0_real64**(-9)) then
      n = 5
    else if (radius <= 2.0_real64**(-7)) then
      n = 7
    else if (radius <= 2.0_real64**(-5)) then
      n = 10
    else if (radius <= 2.0_real64**(-4)) then
      n = 12
    else if (radius <= 2.0_real64**(-3)) then
      n = 17
    else
      n = 25
    end if
    r = (center-gap)/mag
    phase = mag/z
    ! Four generating functions (1-r_j x)^(-1).
    h(0) = 1.0_real64
    h(1:n) = 0.0_real64
    do j = 1, 4
      do k = 1, n
        h(k) = h(k)+r(j)*h(k-1)
      end do
    end do
    ! Repeating vertex j once supplies the factor alpha_j+1.
    p = 1.0_real64
    do k = 1, n
      p = h(k)+r*p
      coeff = coeff*phase*(real(k, real64)/(k+4))
      value = value+p*coeff
    end do
  end subroutine
end module
