# SPDX-License-Identifier: GPL-3.0-only
"""Integer inertia test for a computed low-energy subspace, in Ry.

The count needs a floor on the final orthogonal complement as well as a
Gram bound and a uniform bound on the norm of every column residual.
See README-qe-count.md for the two Hermitian homotopies.
"""
from fractions import Fraction as F

import numpy as np

from calc_w4_gpu import require

SCALE = 1 << 32
UNIT = 1 << 24
LIMIT = 7*UNIT//8
GRAM = F(1, 1 << 16)
MAX_BANDS = 1 << 14


def radius(measured, mass):
    """Select a residual bound in ticks from the observed norms and rounding budget."""
    require(0 <= measured <= 1.e-4 and 0 <= mass <= 16000, 'Invalid residual or projector weight')
    bound = F(100001, 100000)*(F(measured)+F(1, 1 << 25)+F(1, 1 << 20))
    for k in range(13, 19):
        if F(1 << k, SCALE) >= bound:
            return 1 << k
    raise ValueError('Residuals too large for the count, tighten the band solve')


def parameters(energy, floor, r):
    # The transfer to the shorter prefix uses the larger of the two bounds.
    require(type(r) is int and 1 << 13 <= r <= 1 << 18 and MAX_BANDS == 128**2
            and 1+128*GRAM/(1-GRAM) < F(257, 256) and 128/(1-GRAM) < 129
            and (1+GRAM+F(129, 2048))**2*F(257, 256)**2*F(LIMIT, UNIT) < (1-GRAM)**2,
            'Invalid residual or homotopy constants')
    e = np.asarray(energy)
    require(e.ndim == 1 and e.dtype == np.float64 and 1 < len(e) <= MAX_BANDS
            and np.isfinite(e).all() and abs(e).max() <= 64
            and abs(floor) <= 128, 'Invalid spectrum or complement floor')
    # Power-of-two scaling. Preserve input order when numerically tied.
    a = np.floor(e*SCALE).astype(np.int64)
    b = np.ceil(e*SCALE).astype(np.int64)
    return (np.minimum.accumulate(a[::-1])[::-1], np.maximum.accumulate(b),
            F(floor)*SCALE//1-2048*r)


def charges(distance, r):
    # Wrong side or too close costs one full unit, above the allowed total.
    # Shortening large distances only increases the cost. No int64 overflow.
    d = np.clip(distance, r, 1 << 30)
    return 1+(UNIT*r*r-1)//(d*d)


def score(lo, hi, r, n, t):
    """Bound the nearest terms separately and each remaining tail as a group."""
    require(n.dtype == t.dtype == np.int64 and n.shape == t.shape and n.ndim == 1
            and n.min() > 0 and n.max() < len(lo) and t.min() >= -256*SCALE
            and t.max() <= 256*SCALE, 'Invalid trial cut')
    i = n[:, None]+np.arange(-12, 12)
    j = np.clip(i, 0, len(lo)-1)
    gap = np.where(i < n[:, None], t[:, None]-hi[j], lo[j]-t[:, None])
    near = (charges(gap, r)*((i >= 0) & (i < len(lo)))).sum(axis=1)
    a, b = np.maximum(0, n-12), np.minimum(len(lo), n+12)
    return near+a*charges(t-hi[a], r)+(len(lo)-b)*charges(lo[b-1]-t, r)


def cuts(energy, floor, r):
    """Find a nonempty interval of thresholds at each successful index."""
    lo, hi, cap = parameters(energy, floor, r)
    n = np.arange(1, len(lo), dtype=np.int64)
    left, right = hi[:-1], np.minimum(lo[1:], cap+1)
    center = (left+right)//2
    for p, q in ((1, 3), (2, 3), (1, 4), (3, 4)):
        missing = (score(lo, hi, r, n, center) > LIMIT) & (right-left > 2*r)
        if not missing.any():
            break
        center[missing] = ((q-p)*left[missing]+p*right[missing])//q
    valid = (score(lo, hi, r, n, center) <= LIMIT) & (center <= cap)
    if not valid.any():
        return {}
    a, b = left[valid], right[valid]
    x, y = center[valid].copy(), center[valid].copy()
    n = n[valid]
    while np.max(np.maximum(x-a, b-y)) > 1:
        t, u = (a+x)//2, (b+y+1)//2
        ok = score(lo, hi, r, n, t) <= LIMIT
        yes = (u <= cap) & (score(lo, hi, r, n, u) <= LIMIT)
        a, x = np.where(ok, a, t), np.where(ok, t, x)
        y, b = np.where(yes, u, y), np.where(yes, b, u)
    # Search only proposes endpoints. Test both freshly.
    z = np.maximum(score(lo, hi, r, n, x), score(lo, hi, r, n, y))
    require(z.max() <= LIMIT and y.max() <= cap and (x <= y).all(), 'Invalid count witness')
    return {int(i): (int(p), int(q), int(w)) for i, p, q, w in zip(n, x, y, z) if p < q}


def replay(energy, floor, r, n, tick):
    """Independent exact rational check of an endpoint, without grouping."""
    _, _, cap = parameters(energy, floor, r)
    require(type(n) is int and 1 <= n < len(energy) and type(tick) is int
            and tick <= cap, 'Wrong index or insufficient final floor')
    total = 0
    for i, e in enumerate(energy):
        a, b = float(e).as_integer_ratio()
        dist = (tick*b-a*SCALE)*(1 if i < n else -1)
        require(dist > 0, 'State on wrong side of threshold')
        total += 1+(UNIT*(r*b)**2-1)//(dist*dist)
        require(total <= LIMIT, 'Insufficient spectral separation')
    return total
