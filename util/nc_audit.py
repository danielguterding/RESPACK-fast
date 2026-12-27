# SPDX-License-Identifier: GPL-3.0-only
"""Separate FP64 audit of the NC operator. No FFT library error model needed."""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial, prod

import numpy as np

from calc_w4_gpu import host, require
from nc_counts import MAX_BANDS, radius


def atan_inverse(q):
    """Rational enclosure of arctan(1/q) by adjacent partial sums."""
    s = sum(F((-1)**j, (2*j+1)*q**(2*j+1)) for j in range(24))
    return s, s+F(1, 49*q**49)


@lru_cache(maxsize=256)
def roots(n):
    """Negative sign convention. Check the coefficient before using it."""
    require(1 <= n <= 256, 'Count transform axis outside [1,256]')
    a, b = atan_inverse(5)
    c, d = atan_inverse(239)
    tau = F(628318530717958647692, 10**20)
    require(tau <= 32*a-8*d < 32*b-8*c <= tau+F(2, 10**20)
            and F(7**61, factorial(61)) < F(1, 10**25), 'Invalid DFT constants')
    result = []
    for k in range(n):
        x = -tau*k/n
        re, im, term = F(0), F(0), F(1)
        for j in range(61):
            if j % 2:
                im += term
                term *= -x/(j+1)
            else:
                re += term
                term *= x/(j+1)
        z = complex(float(re), float(im))
        require(abs(F(z.real)-re)+abs(F(z.imag)-im) < F(1, 1 << 51), 'Twiddle rounding error')
        result.append(z)
    return np.array(result, dtype=np.complex128)


class Fourier:
    """Three small dense DFTs, for arbitrary grid axes up to 256.

    Use the same device GEMM model as for the checked residual products.
    Forward has negative exponent. Inverse includes the volume factor.
    """

    def __init__(self, shape, xp):
        self.xp = xp
        self.shape = tuple(shape)
        self.w = {}
        require(len(self.shape) == 3, 'Expected a three-dimensional grid')
        for n in self.shape:
            if n not in self.w:
                i = np.arange(n)
                self.w[n] = xp.asarray(roots(n)[(i[:, None]*i) % n])

    def apply(self, x, inverse=False):
        xp = self.xp
        require(x.ndim == 4 and x.shape[1:] == self.shape and x.dtype == xp.complex128,
                'Invalid transform panel')
        for n in self.shape[::-1]:
            w = self.w[n]
            y = xp.ascontiguousarray(x).reshape(-1, n)@(w.conj() if inverse else w)
            x = xp.moveaxis(y.reshape(x.shape), -1, 1)
        if inverse:
            x /= prod(self.shape)
        return x

    def action(self, rows, ix, h):
        """Apply the compressed local operator to a thin panel of kets as rows."""
        buf = self.xp.zeros((len(rows), *self.shape), dtype=self.xp.complex128)
        buf.reshape(len(rows), -1)[:, ix] = rows
        x = self.apply(buf, True)
        del buf
        x *= h
        return self.xp.ascontiguousarray(self.apply(x).reshape(len(x), -1)[:, ix])


def projector_check(op):
    """Bound sum |D_ij| ||b_i|| ||b_j|| and get a diagonal minorant of D."""
    xp, beta = op.xp, op.beta
    require(1 <= len(beta) <= 2048, 'Too many atomic projectors')
    norms = host(xp, xp.linalg.norm(beta, axis=1))
    lower = [None]*len(beta)
    total = 0.
    for index, matrices in op.groups:
        ids = host(xp, index)
        blocks = host(xp, matrices)
        require(ids.shape[1] <= 256 and np.all(blocks.imag == 0.)
                and np.array_equal(blocks, blocks.transpose(0, 2, 1)), 'Need real symmetric coupling')
        mass = norms[ids]
        total += float(np.sum(abs(blocks.real)*mass[:, :, None]*mass[:, None, :]))
        for ix, d in zip(ids, blocks.real):
            for j, i in enumerate(ix):
                # Exact row bound. Discarding a small positive entry and
                # making a small negative weight larger are both conservative.
                require(lower[i] is None, 'Repeated projector row')
                value = F(float(d[j, j]))-sum(F(abs(float(x))) for l, x in enumerate(d[j]) if l != j)
                require(abs(value) <= 512, 'Projector bound outside supported range')
                tick = (value*(1 << 30))//1
                lower[i] = tick/(1 << 30)
    require(all(v is not None for v in lower) and 0 <= total <= 16000, 'Invalid projector weights')
    return total, np.array(lower)


def atomic(op, x):
    """Split long beta products, accumulate in FP64, apply all nonlocal blocks."""
    xp, b = op.xp, op.beta
    p = xp.zeros((len(x), len(b)), dtype=xp.complex128)
    for i in range(0, b.shape[1], 4096):
        s = slice(i, i+4096)
        p += x[:, s].conj()@b[:, s].T
    p = p.conj()
    for ids, d in op.groups:
        y = p[:, ids].transpose(1, 0, 2)
        p[:, ids] = (y@d.transpose(0, 2, 1)).transpose(1, 0, 2)
    return p@b


def observed(row):
    """Replay the measured bounds without an eigensolve."""
    require(2 <= row['bands'] <= MAX_BANDS and row['bands'] < row['waves'] <= 2**17
            and 1 <= row['projectors'] <= 2048 and 0 <= row['gram_entry'] <= 2.**-32
            and 0 <= row['max_T'] <= 128 and 0 <= row['max_abs_V'] <= 64
            and 0 <= row['max_abs_E'] <= 64 and len(row['grid']) == 3
            and all(1 <= n <= 256 for n in row['grid']), 'Frame bounds exceeded')
    return radius(row['max_residual_Ry'], row['projector_mass'])


def frame(op, x, energy, fft, mass, batch):
    xp = op.xp
    require(x.shape == (len(energy), len(op.t)) and x.dtype == xp.complex128
            and energy.dtype == np.float64 and len(x) <= MAX_BANDS and len(op.t) <= 2**17
            and 1 <= batch <= 128, 'Invalid audit size or precision')
    gram, error = 0., 0.
    for j in range(0, len(x), 256):
        require(bool(xp.isfinite(x[j:j+256]).all()), 'Nonfinite wave coefficients')
        block = x[j:j+256].conj()@x.T
        a = xp.arange(len(block))
        block[a, j+a] -= 1.
        v = float(xp.max(xp.abs(block)))
        require(np.isfinite(v), 'Nonfinite Gram defect')
        gram = max(gram, v)
        del block
    for j in range(0, len(x), batch):
        s = slice(j, j+batch)
        y = atomic(op, x[s])
        y += fft.action(x[s], op.indices, op.local)
        y += op.t*x[s]
        y -= xp.asarray(energy[s])[:, None]*x[s]
        v = float(xp.max(xp.linalg.norm(y, axis=1)))
        require(np.isfinite(v), 'Nonfinite residual')
        error = max(error, v)
        del y
    row = dict(bands=len(x), waves=len(op.t), projectors=len(op.beta), grid=list(fft.shape),
               max_T=float(op.t.max()), max_abs_V=float(abs(op.local).max()),
               max_abs_E=float(abs(energy).max()), gram_entry=gram, max_residual_Ry=error,
               projector_mass=mass)
    row['radius_ticks'] = observed(row)
    return row
