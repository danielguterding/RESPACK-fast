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
  public :: static_gap
contains
  subroutine static_gap(gap, eta, value)
    real(real64), intent(in) :: gap(4), eta
    complex(real64), intent(out) :: value(4)
    integer :: visits

    if (.not. all(ieee_is_finite(gap)) .or. .not. ieee_is_finite(eta) .or. &
        minval(gap) < -1.e-12_real64 .or. eta <= tiny(eta)) error stop 'static_gap: invalid energies'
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
