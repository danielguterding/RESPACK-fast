# SPDX-License-Identifier: GPL-3.0-only
"""Compressed positive matrix on the complement of the actual band span.

All energies are in Ry. The only dense solve proposes trial vectors.
The full quadratic form and the residual of a shifted Cholesky factor
are evaluated afresh. See README-qe-count.md for the guard terms.
"""
from math import ceil, log2

import numpy as np

from calc_w4_gpu import require
from nc_audit import roots
from qe_extend_bands import clear

U = 2.**-53
MARGIN = 2.**-14


def fro(m, xp):
    require(m.size <= 2**31, 'Reduction too large')
    value = float(xp.linalg.norm(m))
    require(0 <= value <= 1.e6, 'Unusable norm')
    return 1.00001*value+1.e-100


def setup(t, local, d, n, floor, clip, lift):
    """Lower the kinetic operator and optionally lift deep real-space sites."""
    if clip is None:
        clip = max(1, ceil(floor-float(local.min())+2))
    require(t.ndim == d.ndim == 1 and t.dtype == d.dtype == local.dtype == np.float64
            and all(np.isfinite(a).all() for a in (t, local, d))
            and 0 <= t.min() <= t.max() <= 128 and abs(local).max() <= 64
            and 1 <= clip <= 128 and -64 <= floor < clip
            and (1024.*clip).is_integer() and (1024.*floor).is_integer(),
            'Need a supported operator and shifts in multiples of 1/1024 Ry')
    a = clip-floor+local
    centers = np.empty(0, dtype=np.int64)
    weights = np.empty(0, dtype=np.int64)
    if lift is not None:
        require(1.125 <= lift <= 12 and (1024.*lift).is_integer(), 'Invalid grid lift')
        centers = np.flatnonzero(a.ravel() < lift)
        weights = np.ceil(lift+.125-a.ravel()[centers]).astype(np.int64)
        require(np.all((weights > 0) & (weights <= 256)), 'Invalid lifting weights')
        a = a.copy(order='C')
        a.ravel()[centers] += weights
    require(a.min() > 1.0001, 'Increase --clip or use --lift')
    low = np.flatnonzero(t < clip)
    neg, pos = np.flatnonzero(d < 0), np.flatnonzero(d >= 1./128)
    # Smaller positive terms may be dropped. Rounding up a negative
    # weight (in magnitude) only weakens the lower bound.
    scale = 1 << ((int(a.size).bit_length()-1)//2)
    s = np.r_[1./np.maximum(1./128, np.r_[clip-t[low], -d[neg]]), a.size/(weights*scale**2)]
    plus = 1./d[pos]
    extra, nu = len(neg)+len(centers), n+len(pos)
    row = dict(floor_Ry=floor, clip_Ry=clip, lift_Ry=lift, minimum=float(a.min()),
               waves=len(t), low=len(low), negative=len(neg), positive=len(pos),
               sites=len(centers), bands=n, n=len(s), nu=nu)
    require(1 <= len(low) <= len(s) <= 40000 and 1 < nu <= 18432 and extra+nu <= 40000
            and (extra+nu)*len(t) <= 2**31, 'Compression too large or empty, change --clip')
    return row, (1./a, low, neg, pos, s, plus, centers, scale)


def spikes(out, shape, idx, centers, scale, xp):
    """Conjugate reciprocal kets of real-space site projectors, with dyadic scaling."""
    g = xp.asarray(np.stack(np.unravel_index(idx, shape)), dtype=xp.int32)
    sites = xp.asarray(np.stack(np.unravel_index(centers, shape)), dtype=xp.int32)
    for i in range(0, len(centers), 32):
        s = slice(i, i+32)
        out[s] = 1./scale
        for axis, n in enumerate(shape):
            phase = xp.asarray(roots(n).conj())
            out[s] *= phase[(sites[axis, s, None]*g[axis]) % n]


def symmetric(a, xp, batch=384):
    """Hermitian part with bounded temporary storage."""
    for i in range(0, len(a), batch):
        j = min(i+batch, len(a))
        if i:
            z = .5*(a[i:j, :i]+a[:i, i:j].conj().T)
            a[i:j, :i] = z
            a[:i, i:j] = z.conj().T
        a[i:j, i:j] = .5*(a[i:j, i:j]+a[i:j, i:j].conj().T)


def compress(op, x, fft, idx, row, params, batch):
    """Only the projectors, lifted sites and retained bands need transforms."""
    h, low, neg, pos, s, plus, centers, scale = params
    xp = op.xp
    extra = len(s)-len(low)
    m = extra+row['nu']
    z = xp.empty((m, len(idx)), dtype=xp.complex128)
    if len(centers):
        spikes(z[len(neg):extra], h.shape, idx, centers, scale, xp)
    for start, ix in ((0, neg), (extra, pos)):
        for i in range(0, len(ix), 64):
            j = min(i+64, len(ix))
            z[start+i:start+j] = op.beta[xp.asarray(ix[i:j])].conj()
    for i in range(0, len(x), 64):
        z[extra+len(pos)+i:extra+len(pos)+i+64] = x[i:i+64].conj()
    row['norm_columns'] = fro(z, xp)
    h = xp.asarray(h)
    below = xp.asarray(low)
    data = xp.empty((len(low), m), dtype=xp.complex128)
    small = xp.empty((m, m), dtype=xp.complex128)
    for i in range(0, m, batch):
        j = min(i+batch, m)
        y = fft.action(z[i:j].conj(), op.indices, h)
        data[:, i:j] = y[:, below].T
        small[:, i:j] = z@y.T
        del y
    del z
    symmetric(small, xp)
    coeff = fft.apply(h[None].astype(xp.complex128))[0]/h.size
    return coeff, np.asarray(idx[low]), data, small, s, plus


def gram_error(row):
    """Bound perturbations of all blocks before the Schur elimination."""
    p, l, z = (row[k] for k in ('waves', 'low', 'norm_columns'))
    require(1 < p <= 2**17 and 0 < l <= p and 0 < z <= 500, 'Invalid Gram size')
    return (32*p*U+2.**-33)*z**2+2.**-34*(l+4*z+4)


def assemble(coeff, idx, data, small, s, plus, guard, xp, panel=64):
    """Build the kinetic block from difference indices, never from a full grid matrix."""
    n, m = len(s), len(idx)
    extra = n-m
    base = xp.empty((n, n), dtype=xp.complex128)
    xyz = [xp.asarray(t, dtype=xp.int32) for t in np.unravel_index(idx, coeff.shape)]
    for i in range(0, m, panel):
        ix = tuple((v[i:i+panel, None]-v) % p for v, p in zip(xyz, coeff.shape))
        base[i:min(m, i+panel), :m] = coeff[ix]
    base[:m, m:] = data[:, :extra]
    base[m:, :m] = data[:, :extra].conj().T
    base[m:, m:] = small[:extra, :extra]
    base *= -1.
    symmetric(base, xp)
    i = xp.arange(n)
    base[i, i] += xp.asarray(s)-guard
    cross = xp.vstack((data[:, extra:], small[:extra, extra:]))
    penalty = xp.array(small[extra:, extra:], order='C', copy=True)
    i = xp.arange(len(plus))
    penalty[i, i] += xp.asarray(plus)
    i = xp.arange(len(penalty))
    penalty[i, i] += guard
    return base, cross, penalty


def trial(base, cross, penalty, xp, batch=384):
    """Propose Y, then charge its complete quadratic form including the solve error."""
    norms = [fro(a, xp) for a in (base, cross, penalty)]
    y = xp.linalg.solve(penalty, -cross.conj().T)
    norms.append(fro(y, xp))
    correction = (penalty@y).conj().T+2.*cross
    for i in range(0, len(base), batch):
        base[i:i+batch] -= correction[i:i+batch]@y
    symmetric(base, xp, batch)
    i = xp.arange(len(base))
    base[i, i] -= MARGIN
    return norms


def cholesky(a, xp, batch=384):
    """Check all panels of A-L L^H. Reflect only verified Hermitian blocks."""
    n = len(a)
    shift = fro(a, xp)
    if xp is np:
        l = xp.linalg.cholesky(a)
    else:
        import cupyx
        with cupyx.errstate(linalg='raise'):
            l = xp.linalg.cholesky(a)
    norm = fro(l, xp)
    for i in range(batch, n, batch):
        require(not int(xp.count_nonzero(l[:i, i:i+batch])), 'Nontriangular Cholesky witness')
    for i in range(0, n, batch):
        j = min(n, i+batch)
        require(bool(xp.array_equal(a[i:j, :j], a[:j, i:j].conj().T)), 'Non-Hermitian trial')
        left = l[i:j, :j].conj()
        for start in range(0, j, 4096):
            stop = min(start+4096, j)
            a[i:j, start:stop] -= (left@l[start:stop, :j].T).conj()
        del left
        if i:
            a[:i, i:j] = a[i:j, :i].conj().T
    return [shift, norm, fro(a, xp)]


def margin(row):
    """Replay the norm inequalities on a small record."""
    n, m = row['n'], row['nu']
    require(0 < n <= 40000 and 0 < m <= 18432 and row['minimum'] > 1.0001
            and 1 <= row['clip_Ry'] <= 128 and -64 <= row['floor_Ry'] < row['clip_Ry']
            and min(row['negative'], row['positive'], row['sites']) >= 0
            and n == row['low']+row['negative']+row['sites']
            and m == row['positive']+row['bands'] and row['waves'] > row['bands'] > 1
            and all(0 <= z < 1.e6 for z in row['trial']+row['factor']),
            'Invalid certificate dimensions or norms')
    base, cross, penalty, y = row['trial']
    shift, l, residual = row['factor']
    q = 128*U*(m+8)*(1+base+(2*cross+penalty*y)*y)
    f = residual+64*U*(n+4)*(1+shift+l*l)
    require(1.001*gram_error(row) < row['guard'] and q+f < .999*MARGIN,
            'Insufficient numerical margin')
    return MARGIN-q-f


def finish(row, blocks, xp):
    """Release projected blocks before allocating the factor."""
    row['guard'] = 2.**ceil(log2(1.1*gram_error(row)))
    base, cross, penalty = assemble(*blocks.pop(), row['guard'], xp)
    clear(xp)
    row['trial'] = trial(base, cross, penalty, xp)
    del cross, penalty
    clear(xp)
    row['factor'] = cholesky(base, xp)
    row['margin'] = margin(row)
