# SPDX-License-Identifier: GPL-3.0-only
"""An upper bound on the real interaction after any passive dielectric addition.

For nonzero t require (1-t^2) Re B + 2t Im B >= 0 in place of Re B >= 0.
Treat the inverse matrices, fields and positive weights as input data.
The residual checks assume classical binary64 arithmetic. See README-w4-gpu.md.
"""
from contextlib import nullcontext
from math import hypot, sqrt

import numpy as np


U = 2.**-53
GUARD = 1.0001
TINY = 1.e-130
TILE = 512


def check(ok, message):
    if not ok:
        raise ValueError(message)


def upper(a):
    check(0 <= a < 1.e100, 'Norm or residual outside passivity check range')
    return GUARD*a + TINY


def fro(a, xp):
    """Tile to stay below signed 32-bit BLAS vector counts."""
    s = 0.
    for j in range(0, len(a), TILE):
        s = hypot(s, float(xp.linalg.norm(a[j:j+TILE])))
    return upper(s)


def factor(x, xp, tilt=0.):
    """Lower factor and positive margin for (1-t^2) Re X - 2t Im X."""
    tilt = float(tilt)
    check(0. <= tilt < 1., 'Passivity tilt must be in [0,1)')
    n = len(x)
    check(x.shape == (n, n) and 0 < n <= 65536 and x.dtype == xp.complex128,
          'Expected a square complex128 inverse up to order 65536')
    size = fro(x, xp)
    gamma = (128 if tilt else 32)*n*U
    shift = 4*gamma*(1+sqrt(n)*size)
    h = xp.empty_like(x)
    for j in range(0, n, TILE):
        k = slice(j, j+TILE)
        adj = x[:, k].conj().T
        h[k] = .5*(x[k]+adj)
        if tilt:
            h[k] *= 1.-tilt*tilt
            h[k] += (1j*tilt)*(x[k]-adj)
        del adj
    i = xp.arange(n)
    h[i, i] -= shift
    context = nullcontext()
    if xp is not np:
        from cupyx import errstate
        context = errstate(linalg='raise')
    with context:
        l = xp.linalg.cholesky(h)
    norm = fro(l, xp)
    error = 0.
    lt = l.conj().T
    for j in range(0, n, TILE):
        k = slice(j, j+TILE)
        error = hypot(error, fro(h[k]-l[k]@lt, xp))
    error = upper(error + gamma*(norm**2+size+sqrt(n)*shift))
    margin = (shift-error)/GUARD
    check(margin > 0, 'Cannot verify a positive Hermitian part for this inverse and tilt')
    return l, size, norm, margin, shift, tilt


def response(x, chol, c, xp):
    """Bound the increase on all linear combinations of the columns of C."""
    l, size, norm, margin, _, tilt = chol
    check(c.ndim == 2 and len(c) == len(x) and 0 < c.shape[1] <= 65536
          and c.dtype == xp.complex128, 'Invalid product fields')
    gamma = 32*len(x)*U
    b = fro(c, xp)
    xc = x@c
    center = c.conj().T@(xc-c)
    center_error = upper(gamma*(size+1)*b*b)
    adj = (x.T@c.conj()).conj()
    z = (-.5j)*(xc-adj)
    if tilt:
        z += (.5*tilt)*(xc+adj)
    del xc, adj
    if xp is np:
        s = np.linalg.solve(l, z)
    else:
        from cupyx.scipy.linalg import solve_triangular
        s = solve_triangular(l, z, lower=True)
    t = fro(s, xp)
    residual = upper(fro(z-l@s, xp)+gamma*((4 if tilt else 1)*size*b+norm*t))
    gram = s.conj().T@s
    increase = .5*(gram+gram.conj().T)
    error = upper(gamma*t*t+residual**2/margin)
    return center, increase, center_error, error


class PassiveLimit:
    """Sum the density products of each reciprocal star, with separate Gamma axes."""
    def __init__(self, n, xp=np):
        check(isinstance(n, int) and 1 <= n <= 256, 'Passivity check supports 1 to 256 orbitals')
        self.n, self.xp = n, xp
        self.center = xp.zeros((n*n, n*n), dtype=xp.complex128)
        self.gain = xp.zeros_like(self.center)
        self.head = self.head_gain = 0.
        self.error = np.zeros(2)
        self.size = np.zeros(2)
        self.blocks = []
        self.count = 0

    def add(self, x, fields, weight, *, head=None, tilt=0.):
        """One inverse, (phase-corrected product rows, sign) for each member."""
        xp, n = self.xp, self.n
        check(np.isfinite(weight) and weight > 0., 'Invalid star weight')
        chol = factor(x, xp, tilt)
        self.blocks.append(chol[-3:])

        def accumulate(c, scale, sign, optical):
            center, gain, ec, eg = response(x, chol, c, xp)
            if optical:
                self.head += scale*float(center[0, 0].real)
                self.head_gain += scale*float(gain[0, 0].real)
                # The spherical head multiplies |trace(C)|^2.
                d = xp.arange(n)*(n+1)
                self.center[d[:, None], d] += scale*center[0, 0].real
                self.gain[d[:, None], d] += scale*gain[0, 0].real
            else:
                self.center += scale*(center if sign == 1 else center.T)
                self.gain += scale*(gain if sign == 1 else gain.T)
            factor = scale*(n if optical else 1)
            self.error += factor*np.array([ec, eg])
            self.size += factor*np.array([fro(center, xp), fro(gain, xp)])
            self.count += 1

        if head is not None:
            zero, coefficient = head
            check(0 <= zero < len(x) and np.isfinite(coefficient) and coefficient > 0.,
                  'Invalid optical head')
            e = xp.zeros((len(x), 1), dtype=xp.complex128)
            e[zero] = 1.
            accumulate(e, coefficient, 1, True)
        count = self.count
        for rows, sign in fields:
            check(rows.shape == (n*n, len(x)) and sign in (1, -1), 'Invalid dielectric star')
            accumulate(rows.conj().T if sign == 1 else rows.T, weight, sign, False)
        check(self.count > count, 'Empty dielectric star')

    def result(self):
        check(0 < self.count <= 1000000, 'Invalid count of dielectric terms')
        ec, eg = (upper(t) for t in self.error+32*(self.count+1)*U*self.size)
        blocks = np.asarray(self.blocks)
        n = self.n

        def tensor(a):
            b = a if self.xp is np else self.xp.asnumpy(a)
            check(np.isfinite(b).all(), 'Nonfinite passivity result')
            return b.reshape((n,)*4).swapaxes(2, 3).copy()

        return dict(passive_correction=tensor(self.center), passive_increase=tensor(self.gain),
                    passive_center_error_eV=ec, passive_increase_error_eV=eg,
                    passive_head_correction_eV=self.head, passive_head_increase_eV=self.head_gain,
                    passive_margin=blocks[:, 0], passive_shift=blocks[:, 1], passive_tilt=blocks[:, 2])
