# SPDX-License-Identifier: GPL-3.0-only
"""Integer coverage of all products in a fixed scalar plane-wave basis."""
from copy import copy
from dataclasses import replace
from itertools import product
from math import lcm, prod

import numpy as np

from calc_w4_gpu import EV, indices, require


def smooth(n):
    while True:
        rest = n
        for p in (2, 3, 5, 7):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            return n
        n += 1


def inverse(r):
    """Integer inverse of a unimodular 3 by 3 rotation."""
    a, b, c = np.asarray(r, dtype=object)

    def cross(x, y):
        return [x[j]*y[k]-x[k]*y[j] for j, k in ((1, 2), (2, 0), (0, 1))]

    adj = np.array([cross(b, c), cross(c, a), cross(a, b)], dtype=object).T
    det = a@adj[:, 0]
    require(abs(det) == 1, 'Non-unimodular reciprocal operation')
    return det*adj


def squared(x, metric):
    return ((x@metric)*x).sum(axis=1)


def ellipsoid(rec, limit):
    """Choose a positive integer form to omit empty corners of the box."""
    unit = min(10**8, (2**62-1)//(9*max(1, 2*limit)**2))
    if unit == 0:
        return None
    metric = rec@rec.T
    b = np.rint(unit*metric/np.max(abs(metric))).astype(np.int64)
    x, y, z = b.astype(object)
    a, f, g = x
    _, c, h = y
    _, _, d = z
    det = a*(c*d-h*h)+f*(g*h-f*d)+g*(f*h-c*g)
    if not np.array_equal(b, b.T) or not (a > 0 and a*c > f*f and det > 0):
        return None
    require(9*int(abs(b).max())*(2*limit)**2 < 2**63, 'Unsafe integer metric')
    return b


def period(extent, unit, metric, radius):
    """Exclude any nonzero period connecting two points of the product support."""
    grid = [smooth(2*int(v)//unit+1) for v in extent]
    while True:
        grow = set()
        for step in product((-1, 0, 1), repeat=3):
            if not any(step):
                continue
            delta = np.array([s*g*unit for s, g in zip(step, grid)], dtype=object)
            if any(abs(x) > 4*int(m) for x, m in zip(delta, extent)):
                continue
            if metric is None or delta@metric.astype(object)@delta <= 16*radius:
                grow.update(i for i, s in enumerate(step) if s)
        if not grow:
            return tuple(grid)
        for i in grow:
            grid[i] = smooth(grid[i]+1)


class Support:
    """Bound the physical wave indices in each representative's frame.

    An external Wannier product is a difference of two full-zone waves,
    pulled back through a possibly different star operation. Include all
    such compositions, even if the wave lists break a point symmetry.
    """

    def __init__(self, model):
        mesh = model.mesh
        unit = self.unit = lcm(*map(int, mesh))
        self.factor = unit//mesh
        self.offset = []
        rotations = set()
        largest = 0
        for star in model.stars:
            q = np.rint(star.q*mesh).astype(np.int64)*self.factor
            self.offset.append(q)
            largest = max(largest, abs(int(star.g.min())), abs(int(star.g.max())))
            for m in star.members:
                r = m.rotation.astype(object)
                require(np.array_equal(m.k.astype(object)*self.factor,
                                       m.reversal*(r@q.astype(object)+unit*m.rewind.astype(object))),
                        'Star rotation disagrees with the integer mesh')
                rotations.add(tuple(map(int, r.flat)))
        identity = tuple(map(int, np.eye(3, dtype=int).flat))
        require(identity in rotations, 'Missing identity in star maps')
        rr = [np.array(x, dtype=object).reshape(3, 3) for x in rotations]
        maps = {tuple(map(int, (inverse(a)@b).flat)) for a in rr for b in rr}
        # Bound both all wave transforms and the subsequent transformation
        # of every candidate product to a physical star member.
        bound = 3*(largest+1)*unit*max(abs(v) for m in maps for v in m)
        require(6*bound*max(abs(v) for r in rotations for v in r) < 2**62,
                'Plane-wave indices too large for exact int64 products')
        self.metric = ellipsoid(model.rec, bound)
        self.nmaps = len(maps)
        extent = np.zeros(3, dtype=np.int64)
        radius = 0
        transforms = [np.array(m, dtype=np.int64).reshape(3, 3) for m in maps]
        for star, q in zip(model.stars, self.offset):
            raw = star.g*unit+q
            for transform in transforms:
                x = raw@transform.T
                extent = np.maximum(extent, np.max(abs(x), axis=0))
                if self.metric is not None:
                    radius = max(radius, int(squared(x, self.metric).max()))
        self.maximum = extent
        self.radius = radius
        self.grid = period(extent, unit, self.metric, radius)
        self.shape = tuple(g*int(k) for g, k in zip(self.grid, mesh))
        require(prod(self.shape)*16 <= np.iinfo(np.intp).max, 'Full product grid exceeds address range')

    def report(self):
        return dict(scale=self.unit, transforms=self.nmaps, wave_extent=self.maximum.tolist(),
                    integer_metric=None if self.metric is None else self.metric.tolist(),
                    wave_radius_squared=self.radius if self.metric is not None else None,
                    grid=list(self.grid))

    def additional(self, star, iq):
        """Keep the original order as a prefix and append the extra products."""
        shift = self.offset[iq]
        lo = -((2*self.maximum+shift)//self.unit)
        hi = (2*self.maximum-shift)//self.unit
        shape = hi-lo+1
        require(np.all(star.g >= lo) and np.all(star.g <= hi),
                'Unexpected wave or product extent')
        seen = np.zeros(tuple(shape), dtype=bool)
        seen[tuple((star.g-lo).T)] = True
        require(int(seen.sum()) == len(star.g), 'Repeated initial row')
        extra = []
        for i in range(len(seen)):
            y, z = np.nonzero(~seen[i])
            g = np.column_stack((np.full(len(y), i, dtype=np.int64), y, z))+lo
            if self.metric is not None:
                keep = squared(g*self.unit+shift, self.metric) <= 4*self.radius
                g = g[keep]
            extra.append(g)
        return np.vstack(extra)

    def extend(self, model, iq):
        """A view for Response. Leave the wave functions and old inverse untouched."""
        star = model.stars[iq]
        extra = self.additional(star, iq)
        energy = np.sum(((extra+star.q)@model.rec)**2, axis=1)
        require(np.isfinite(energy).all() and np.all(energy > model.source_cutoff),
                'A product row below the source cutoff is absent from the source basis')
        out = copy(model)
        out.stars = model.stars.copy()
        out.stars[iq] = replace(star, g=np.vstack((star.g, extra)),
                                norm2=np.concatenate((star.norm2, energy)))
        return out

    def samples(self, star, iq, member, original):
        """Map representative rows to a member. Suppress unsupported wrapped samples."""
        scaled = star.g*self.unit+self.offset[iq]
        h = member.reversal*(scaled@member.rotation.T)
        valid = np.all(abs(h) <= 2*self.maximum, axis=1)
        if self.metric is not None:
            valid[valid] = squared(h[valid], self.metric) <= 4*self.radius
        require(valid[:original].all() and not np.any(h % self.factor), 'Invalid product member map')
        return valid, indices(-(h[valid]//self.factor), self.shape)

    def layout(self, model, ids):
        """Sampling plan for extended external densities on just the selected stars."""
        index, scale, start = [], [], {}
        pos = 0
        for iq in ids:
            start[iq] = pos
            star = self.extend(model, iq).stars[iq]
            orig = len(model.stars[iq].g)
            inv = np.divide(1., np.sqrt(star.norm2), out=np.zeros_like(star.norm2), where=star.norm2 != 0.)
            for m in star.members:
                valid, idx = self.samples(star, iq, m, orig)
                order = np.zeros(len(valid), dtype=np.int64)
                order[valid] = idx
                index.append(order)
                scale.append(inv*valid)
                pos += len(valid)
        return (np.concatenate(index), np.concatenate(scale)), start

    def fields(self, op, rho, charge, original, extend_density):
        """At each member, zero any sample outside the exact physical product box."""
        model = op.model
        star = model.stars[op.iq]
        pref = EV*4*np.pi/(model.volume*len(model.zone))
        require(np.array_equal(op.keep, np.arange(len(star.g))), 'Incomplete product response')
        bare = added = 0.
        columns, factors = [], []
        for m in star.members:
            valid, idx = self.samples(star, op.iq, m, original)
            f = np.zeros(len(star.g), dtype=np.complex128)
            f[valid] = rho[idx]*op.invg[valid]
            bare += pref*float(np.vdot(f[:original], f[:original]).real)
            added += pref*float(np.vdot(f[original:], f[original:]).real)
            if not extend_density:
                f[original:] = 0.
            f *= m.phase(star.g, model.den)
            columns.append(f.conj() if m.reversal == 1 else f)
            factors.append(pref)
        if op.gamma and charge:
            head = charge**2*EV*(2/np.pi)*(6*np.pi**2/(model.volume*len(model.zone)))**(1/3)
            v = np.zeros(len(op.keep), complex)
            v[op.zero] = 1.
            bare += head
            columns.append(v)
            factors.append(head)
        return bare, np.column_stack(columns), np.array(factors)/len(star.blocks), added
