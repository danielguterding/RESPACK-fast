#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test static tetrahedron weights against 105-digit Hermite differences."""
from pathlib import Path
import subprocess
import tempfile

import mpmath as mp
import numpy as np


DRIVER = """
program integrate
  use m_static_gap, only: static_gap
  use m_tetrahedron_fast, only: ttrhdrn_chi0_pm
  implicit none
  real(8) :: e(4), f(4), eta
  complex(8) :: value(4), x(1,4), work(4), freq(1)
  integer :: table(4,24)
  table = spread([1,2,3,4], 2, 24)
  freq = 0.d0
  do
    read(*,*,end=10) e, f, eta
    if (all(f >= e)) then
      call static_gap(f-e, eta, value)
    else
      value = 0.d0
    end if
    x = 0.d0
    call ttrhdrn_chi0_pm(1.d-6,1.d-5,4,1,1,table,cmplx(e,0.d0,8),cmplx(f,0.d0,8), &
                          0.d0,0.d0,eta,1,freq,work,x,.true.)
    write(*,'(16es27.17e3)') value, x/(-48.d0)
  end do
10 continue
end program
"""


def exact(gap, eta):
    """The fourth derivative of z^3 log(z)/6 is 1/z. Repeat each vertex once."""
    with mp.workdps(105):
        z = [mp.mpc(x, -eta) for x in sorted(gap)]

        def f(t):
            return t**3*mp.log(t)/6

        def hermite(points):
            if points[-1] == points[0]:
                d = len(points)-1
                return mp.diff(f, points[0], d)/mp.factorial(d)
            return (hermite(points[1:])-hermite(points[:-1]))/(points[-1]-points[0])

        result = []
        for g in gap:
            p = mp.mpc(g, -eta)
            i = z.index(p)
            result.append(complex(hermite(z[:i]+[p]+z[i:])))
        return np.array(result)


def main():
    rng = np.random.default_rng(591)
    gaps = [[1.]*4, [1., 1., 1., 1.+1.e-12], [1., 1., 1.02, 1.02],
            [0.]*4, [0., 0., 0., .003], [.001, 0., .002, .003],
            [.003, .003, 0., 0.], [1., 1.000009, 1.000011, 1.000032],
            [.001, .01, .1, .2], [1., .3, .3, .1]]
    gaps.extend(1.+r*rng.uniform(-1., 1., 4) for r in np.geomspace(.00001, .4, 25))
    eta = .0036749155045052626
    cases = [(-g/2, g/2, eta if i != 5 else eta/10) for i, g in enumerate(np.array(gaps))]
    cases.extend((-g/2, g/2, 0.) for g in np.array(gaps) if g.min() > 0)
    full_count = len(cases)
    # Clip to the tetrahedron touching vertex one, once for each Fermi cut.
    a = np.array([-.5, .25, .75, .5])
    b = np.array([.31, .12, .39, .24])
    cases.extend([(a, b, eta), (-b, -a, eta), (a, b, 0.), (-b, -a, 0.)])
    source = Path(__file__).resolve().parents[1]/'src/chiqw'
    files = [source/f for f in ('static_gap.f90', 'm_tetrahedron_soa.f90', 'm_tetrahedron_fast.F')]
    with tempfile.TemporaryDirectory() as work:
        (Path(work)/'check.f90').write_text(DRIVER)
        subprocess.run(['gfortran', '-ffixed-line-length-none', '-O3', '-fcheck=all',
                        *files, 'check.f90', '-o', 'check'], check=True, cwd=work)
        request = '\n'.join(' '.join(str(float(t)) for t in (*e, *f, w)) for e, f, w in cases)
        out = subprocess.run(['./check'], cwd=work, input=request+'\n', check=True, timeout=30,
                             text=True, capture_output=True)
    data = np.fromstring(out.stdout, sep=' ').view(np.complex128).reshape(len(cases), 2, 4)
    worst = 0.
    for i, (e, f, w) in enumerate(cases):
        if i < full_count:
            expected = exact(f-e, w)
            values = [data[i, 0]]
            if min(f) > 0.:
                values.append(data[i, 1])
        else:
            t = -a[0]/(a[1:]-a[0])
            change = np.diag(np.r_[1., t])
            change[0, 1:] = 1.-t
            expected = t.prod()*(change@exact((f-e)@change, w))
            values = [data[i, 1]]
        for x in values:
            err = float(abs(x/expected-1).max())
            if not 0 <= err < 2.e-14:
                raise AssertionError(f'Integral failed in case {i}, relative error {err}')
            worst = max(worst, err)
    print(f'Static integral passed {len(cases)} cases, maximum relative error {worst:.6g}')


if __name__ == '__main__':
    main()
