#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the narrow-gap Gauss rule with Hermite integrals and a high-precision Jacobi matrix."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import mpmath as mp
import numpy as np

from test_static_gap import exact as hermite


DRIVER = """
program integrate
  use m_static_gap, only: static_gap
  use m_tetrahedron_fast, only: ttrhdrn_chi0_pm
  implicit none
  real(8) :: e(4), f(4), eta
  complex(8) :: value(4), ref(4), x(1,4), work(4), freq(1)
  integer :: table(4,24), map(4)
  freq = 0.d0
  do
    read(*,*,end=10) e, f, eta, map
    table = spread(map, 2, 24)
    call static_gap(f-e, eta, value, .true.)
    call static_gap(f-e, eta, ref, .false.)
    x = 0.d0
    call ttrhdrn_chi0_pm(1.d-6,1.d-5,4,1,1,table,cmplx(e,0.d0,8),cmplx(f,0.d0,8), &
                          0.d0,0.d0,eta,1,freq,work,x,.true.,.true.)
    write(*,'(24es27.17e3)') value, ref, x/(-48.d0)
  end do
10 continue
end program
"""

TIMING = """
program measure
  use m_tetrahedron_fast, only: ttrhdrn_chi0_pm
  implicit none
  integer, parameter :: nk = 27, reps=4000
  integer :: table(4,6*nk), i, j, m
  real(8) :: start, finish, ck
  complex(8) :: e(nk), f(nk), x(1,nk), work(4), freq(1)
  freq = 0
  do j=1,6*nk
    table(:,j) = 1+modulo([j,j+1,j+4,j+13]-1,nk)
  end do
  do i=1,nk
    e(i) = -0.5d0+0.0015d0*sin(dble(i))
    f(i) = 0.3d0+0.0035d0*cos(dble(i))
  end do
  do m=1,2
    ck = 0
    call cpu_time(start)
    do i=1,reps
      x = 0
      call ttrhdrn_chi0_pm(1.d-6,1.d-5,nk,1,1,table,e,f+i*0.0001d0, &
                            0.d0,0.d0,0.001d0,1,freq,work,x,.true.,m==2)
      ck = ck+real(sum(x))
    end do
    call cpu_time(finish)
    print *, m, finish-start, ck
  end do
end program
"""


def fourth_order_bound():
    """Check all degree-six coefficients after sorting the five knots.

    A, B and C denote sums of squares, cubes and fourth powers of five
    times the centered knots. See README-static-series.md for the scaling.
    """
    from collections import Counter
    from itertools import product
    from math import prod
    # Four columns of the centered, scaled cumulative sum map.
    z = [[5*int(i > j)-(4-j) for j in range(4)] for i in range(5)]

    def moment(*cols):
        return sum(prod(row[c] for c in cols) for row in z)

    coeff = Counter()
    for a, b, c, d, e, f in product(range(4), repeat=6):
        # 225000*A*width**4 - 119*A**3 - 630*A*C + 480*B**2
        term = moment(a, b)*(225000-119*moment(c, d)*moment(e, f)-630*moment(c, d, e, f))
        term += 480*moment(a, b, c)*moment(d, e, f)
        coeff[tuple(sorted((a, b, c, d, e, f)))] += term
    if (len(coeff) != 84 or min(coeff.values()) < 0 or
            {k for k, v in coeff.items() if not v} != {(1,)*6, (2,)*6}):
        raise AssertionError('The fourth-order inequality failed')


def exact(gaps, eta):
    # Keep repeated-node numerical differentiation near unit scale.
    length = 2.**int(np.frexp(max(eta, max(gaps)))[1])
    return hermite(gaps/length, eta/length)/length


def gauss(gaps, eta):
    """High precision formula from centered moments of the five knots."""
    result = []
    with mp.workdps(90):
        for v in gaps:
            knots = list(map(mp.mpf, [*gaps, v]))
            mu = sum(knots)/5
            v2 = sum((x-mu)**2 for x in knots)/30
            v3 = sum((x-mu)**3 for x in knots)/105
            c = mu+v3/v2 if v2 else mu
            z = mp.mpc(0, -eta)
            result.append(complex(1/(24*(mu+z-v2/(c+z)))))
    return np.array(result)


def eligible(g, eta):
    return min(g) >= max(eta, 1.e-70) and max(g) <= 1.e70 and 64*np.ptp(g) <= min(g)


def examples():
    rng = np.random.default_rng(550)
    regular = np.arange(4)
    for i, g in enumerate([[1., 1., 1., 1.], [1., 1., 1., 1.+2.**-52],
                           [1., 1., 65/64, 65/64], [1., 1., 1., np.nextafter(65/64, 2.)],
                           [0.]*4, [.9, .92, .8, .81], [1., 1., 1., 1.01]]):
        gap = np.array(g)
        yield -gap/2, gap/2, (2. if i == 6 else .01), regular, None
    for s in np.geomspace(1.e-74, 1.e74, 39):
        r = rng.random(4)
        g = s*(1+(r-r.min())/np.ptp(r)/65)
        eta = s*rng.uniform(.0001, .95)
        yield -g/2, g/2, eta, regular, None
    yield -g/2, g/2, eta, np.array([3, 0, 0, 3]), None
    g = np.array([1., 1.014, 1.0001, 1.012])
    yield -g/2, g/2, .0001, np.array([1, 2, 2, 0]), None
    # Keep one corner after either Fermi cut. The surviving tetrahedron
    # has endpoints at known barycentric coordinates on the three edges.
    a = .001*np.array([-.5, .25, .75, .5])
    b = a+g
    t = -a[0]/(a[1:]-a[0])
    mat = np.diag(np.r_[1., t])
    mat[0, 1:] = 1.-t
    for left, right in ((a, b), (-b, -a)):
        yield left, right, .002, regular, (mat, t.prod())


def check(work, files):
    (work/'check.f90').write_text(DRIVER)
    subprocess.run(['gfortran', '-O3', '-fcheck=all', '-ffpe-trap=zero,invalid,overflow',
                    *files, 'check.f90', '-o', 'check'], check=True, cwd=work)
    cases = list(examples())
    request = '\n'.join(' '.join([*(str(float(t)) for t in (*e, *f, w)), *map(str, idx+1)])
                        for e, f, w, idx, _ in cases)
    run = subprocess.run(['./check'], cwd=work, input=request+'\n', check=True, timeout=30,
                         text=True, stdout=subprocess.PIPE)
    data = np.fromstring(run.stdout, sep=' ').view(np.complex128).reshape(len(cases), 3, 4)
    worst = exact_error = 0.
    active = 0
    for i, (e, f, eta, idx, clip) in enumerate(cases):
        value, ref, result = data[i]
        g = f-e
        integral = exact(g, eta)
        if eligible(g, eta):
            active += 1
            expected = gauss(g, eta)
            error = float(np.max(abs(value-integral)/np.sqrt(value.real*integral.real)))
            if not 0 <= error <= (np.ptp(g)/min(g))**4/490+3.e-15:
                raise AssertionError(f'Integral bound failed, case {i}')
            exact_error = max(exact_error, error)
        else:
            if not np.array_equal(ref, value):
                raise AssertionError(f'Fallback changed, case {i}')
            expected = integral
        local = g[idx]
        if not np.any(g):
            if np.any(result):
                raise AssertionError('The Fermi cuts should reject the zero-volume transition')
            if not np.allclose(value, expected, rtol=2.e-14, atol=0.):
                raise AssertionError('The zero-gap integral changed')
            continue
        elif clip is not None:
            mat, volume = clip
            local = local@mat
            target = volume*(mat@gauss(local, eta))
        else:
            target = gauss(local, eta) if eligible(local, eta) else exact(local, eta)
            scattered = np.zeros(4, complex)
            np.add.at(scattered, idx, target)
            target = scattered
        err = max(float(abs(value/expected-1).max()), float(abs(result-target).max()/abs(target).max()))
        if not 0 <= err < 2.e-14:
            raise AssertionError(f'Formula failed, case {i}, relative error {err}')
        worst = max(worst, err)
    if active < 35 or not exact_error > 1.e-12:
        raise AssertionError('The test did not activate a distinguishable approximate rule')
    print(f'{len(cases)} cases, {active} eligible, maximum formula error {worst:.6g}, '
          f'maximum error scaled by real parts {exact_error:.6g}')


def benchmark(work, files):
    (work/'time.f90').write_text(TIMING)
    subprocess.run(['gfortran', '-O3', '-flto', '-march=native', '-fstack-arrays',
                    *files, 'time.f90', '-o', 'time'], check=True, cwd=work)
    results = []
    for _ in range(5):
        out = subprocess.check_output(['./time'], cwd=work, text=True)
        a, b = np.fromstring(out, sep=' ').reshape(2, 3)
        if not (a[0] == 1 and b[0] == 2 and min(a[1], b[1]) > 0 and abs(a[2]/b[2]-1) < 1.e-9):
            raise AssertionError('Bad timing or checksum')
        results.append([a[1], b[1]])
    x, y = np.median(results, axis=0)
    print(f'648000 uncut tetrahedra, median CPU seconds for series {x:.6g}, '
          f'two nodes {y:.6g}, ratio {x/y:.3g}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--benchmark', action='store_true')
    source = Path(__file__).resolve().parents[1]/'src/chiqw'
    files = [source/f for f in ('static_gap.f90', 'm_tetrahedron_soa.f90', 'm_tetrahedron_fast.F')]
    with tempfile.TemporaryDirectory() as work:
        fourth_order_bound()
        check(Path(work), files)
        if cli.parse_args().benchmark:
            benchmark(Path(work), files)
