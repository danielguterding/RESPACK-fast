# SPDX-License-Identifier: GPL-3.0-only
"""Tetrahedron geometry for omitted-state screening, in the full-zone order.

Keep the shortest periodic body diagonal, including all near ties.
Energies for the rational clipping step are the binary values in the
response operator.
"""
from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np

from band_moment import coefficients, integrate
from calc_w4_gpu import require
from tetra_shift import DIAGONALS, tetrahedra


@lru_cache(maxsize=16384)
def fraction(energy, neighbors, mu):
    """Vertex mass. Duplicating the selected vertex weights a tetrahedron by 4*s."""
    x = sorted((energy, energy, *neighbors))
    if x[-1] <= mu:
        # Keep a whole tetrahedron flat at the threshold for an upper bound.
        return Fraction(1)
    if x[0] >= mu:
        return Fraction(0)
    y = [max(mu-e, 0)**4 for e in x]
    for k in range(1, 5):
        y = [(y[j+1]-y[j])/(x[j+k]-x[j]) if x[j+k] != x[j]
             else (-1)**k*comb(4, k)*(mu-x[j])**(4-k) if x[j] < mu else 0
             for j in range(5-k)]
    require(0 <= y[0] <= 1, 'Invalid clipped vertex weight')
    return Fraction(y[0])


@lru_cache(maxsize=8192)
def limit(mass):
    """Round the solution of 6*x^2 - 8*x^3 + 3*x^4 = mass upwards."""
    require(isinstance(mass, Fraction) and 0 <= mass <= 1, 'Invalid occupation mass')
    scale = 1 << 40
    a, b = 0, scale
    while a < b:
        j = (a+b)//2
        value = j*j*(6*scale*scale-8*j*scale+3*j*j)
        if value*mass.denominator < mass.numerator*scale**4:
            a = j+1
        else:
            b = j
    return Fraction(a, scale)


def candidates(rec, mesh):
    """Shortest body diagonal as in ttrhdrn_mkidx. Include all close ties."""
    require(rec.shape == (3, 3) and np.isfinite(rec).all(), 'Bad reciprocal basis')
    b = [[Fraction(float(x))/int(m) for x in v] for v, m in zip(rec, mesh)]
    lengths = [sum(sum(int(s)*y for s, y in zip(diag, row))**2 for row in zip(*b))
               for diag in DIAGONALS]
    require(min(lengths) > 0, 'Degenerate microcell')
    return [j for j, t in enumerate(lengths) if (t-min(lengths))*10**12 <= max(lengths)]


def neighbors(index, choices=range(4)):
    """Return all 24 incident tetrahedra per vertex, with periodic multiplicities."""
    require(np.array_equal(np.sort(index, axis=None), np.arange(index.size)), 'Invalid full-zone index')
    result = []
    for j in choices:
        cells = tetrahedra(index, DIAGONALS[j])
        vertices = cells.T.ravel()
        other = np.vstack([np.delete(cells, j, axis=1) for j in range(4)])
        require(np.array_equal(np.bincount(vertices), np.full(index.size, 24)), 'Invalid connectivity')
        result.append(other[np.argsort(vertices)].reshape(index.size, 24, 3))
    return np.stack(result, axis=1)


def masses(rows, column, threshold):
    """Maximum over the candidate triangulations of the mean clipped vertex mass."""
    e = tuple(Fraction(float(x)) for x in column)
    mu = Fraction(float(threshold))
    return [max(sum(fraction(e[k], tuple(sorted(e[i] for i in triple)), mu)
                    for triple in pieces)/24 for pieces in tables)
            for k, tables in enumerate(rows)]


class Geometry:
    def __init__(self, model):
        index = np.argsort(model.index).reshape(tuple(model.mesh), order='F')
        require(np.array_equal(np.sort(model.index), np.arange(index.size)), 'Invalid mesh ordering')
        self.choices = candidates(model.rec, model.mesh)
        self.rows = neighbors(index, self.choices)
        self.energy = model.energy[model.ids, :model.occ]
        self.stop = {}
        self.summary = {}
        for j in range(model.skip, model.occ):
            weight = masses(self.rows, self.energy[:, j], model.mu)
            self.stop[j] = tuple(map(limit, weight))
            self.summary[str(j+1)] = dict(min_mass=float(min(weight)), max_mass=float(max(weight)),
                                           mean_mass=float(sum(weight)/len(weight)))

    def rule(self, k, ratio):
        a, t = coefficients()
        left = np.full(self.energy.shape[1], a)
        table = np.repeat(t[:, :, None], len(left), axis=2)
        for j, values in self.stop.items():
            stop = values[k]
            if stop == 0:
                left[j] = 0.
                table[1, :, j] = 0.
            else:
                left[j], table[:, :, j] = coefficients(stop)
        # For a higher harmonic floor h, replace the integration variable
        # by t=s/(s+(1-s)*h/f). The Jacobian below includes both the
        # vertex density and the change in the inverse denominator.
        left *= ratio
        table[1] *= ratio/(1+.5*(ratio-1)*table[0])**4
        return left, table

    def bounds(self, k, gaps, xp):
        """Use harmonic means for full vertex weights, minima for clipped weights."""
        f = gaps[k]
        other = gaps[self.rows[k].reshape(-1, 72)]
        h = 1./np.max(np.mean(1./other, axis=1), axis=0)
        d = np.minimum(f, h)
        ratio = np.clip(h/f, 1., 8.)
        for j, values in self.stop.items():
            if values[k] < 1:
                d[j] = min(f[j], other[:, :, j].min())
                ratio[j] = 1.
        table = self.rule(k, ratio) if self.stop or np.any(ratio > 1.) else None
        # The same rule at the lowest possible gap bounds every transition.
        diameter = integrate(np.ones_like(d), 1./(f+d), d, np, table)
        require(np.isfinite(diameter).all() and (diameter >= 0).all(), 'Invalid geometric diameter')
        rule = None if table is None else tuple(xp.asarray(t) for t in table)
        return d, xp.asarray(diameter), rule
