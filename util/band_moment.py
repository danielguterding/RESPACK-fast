# SPDX-License-Identifier: GPL-3.0-only
"""A shifted inverse moment on the orthogonal complement of a checked QE frame."""
from fractions import Fraction
from functools import lru_cache

import numpy as np

from calc_w4_gpu import require
from nc_counts import GRAM, SCALE
from nc_operator import Hamiltonian, point, potential
from static_response import device_rows


@lru_cache(maxsize=2)
def upper_rule(stop=Fraction(1)):
    """Positive left Radau rules for 12*x*(1-x)^2 on [0,stop], exact to degree two."""
    require(isinstance(stop, Fraction) and 0 < stop <= 1, 'Invalid integration edge')
    step = stop/16
    nodes = []
    for j in range(16):
        a = j*step
        p = [a*(1-a)**2, (1-a)*(1-3*a), 3*a-2, 1]
        m, s, q = (12*sum(c*step**(k+t+1)/(k+t+1) for t, c in enumerate(p)) for k in range(3))
        require(0 < q/s < step and s*s < m*q, 'Nonpositive Radau data')
        nodes.extend([(a, m-s*s/q), (a+q/s, s*s/q)])
    for p in range(3):
        exact = 12*sum(b*stop**(j+p)/(j+p) for j, b in [(2, 1), (3, -2), (4, 1)])
        require(sum(w*x**p for x, w in nodes) == exact, 'Wrong tetrahedron quadrature')
    return tuple(nodes)


@lru_cache(maxsize=1024)
def coefficients(stop=Fraction(1)):
    nodes = upper_rule(stop)
    return float(nodes[0][1]), np.array([(float(2*x), float(w)) for x, w in nodes[1:]]).T


def nodes_for(y, xp, rule):
    """Broadcast the common upper rule or a clipped rule per initial band."""
    if rule is None:
        a, q = coefficients()
        c, w = xp.asarray(q.reshape((2, -1)+y.ndim*(1,)))
    else:
        a, q = rule
        require(a.shape == y.shape[-1:] and q.shape == (2, 31, len(a)), 'Wrong vertex rule')
        c, w = q.reshape((2, 31)+(y.ndim-1)*(1,)+(len(a),))
    return a, c, w


def rule_arrays(y, xp, rule=None):
    """Broadcast all positive nodes, evaluating the whole rule in a few kernels."""
    a, c, w = nodes_for(y, xp, rule)
    return a, c, w, c+(1-c)*y


def integrate(mass, inverse, d, xp=np, rule=None):
    """Integrate the concave majorant using only mass and (G+d)^-1."""
    y = xp.minimum(1., 2*d*inverse/xp.where(mass > 0., mass, 1.))
    a, _, w, den = rule_arrays(y, xp, rule)
    return (mass/d)*(a+xp.sum(w*y/den, axis=0))


def balances(cross, norm2, energy, f, d, xp=np, rule=None):
    """Integrate the four coefficients with one real scale per positive node.

    Use scalar forms or *traces* of matrix forms. Every finite nonnegative
    scale works, even if a denominator is too small to optimize.
    """
    left, twice, w = nodes_for(cross, xp, rule)
    s = .5*twice
    low = d+s*(f-d)
    den = s*norm2+low*energy
    t = xp.where(den > 0., xp.maximum(cross, 0.)/xp.where(den > 0., den, 1.), 0.)
    t = xp.minimum(t, 1.e10)
    wt = w/low
    return (left/d+xp.sum(wt, axis=0), xp.sum(2*wt*s*t, axis=0),
            xp.sum(wt*(s*t)**2, axis=0), xp.sum(w*s*t**2, axis=0))


def variance_data(source, trial, residual, leak, coupling, lower, xp=np):
    """Three scalar forms for D=G-f, from the existing shifted residual."""
    h = source-residual-lower[:, None]*trial
    hn = norm(h, xp)
    error = coupling*leak
    cross = inner(source, h, xp)-error*norm(source, xp)
    norm2 = (hn+error)**2
    energy = inner(trial, h, xp)+leak*(hn+coupling*norm(trial, xp))
    return cross, norm2, xp.maximum(energy, 0.)


def variance_estimate(mass, data, f, d, xp=np, rule=None):
    """A variational upper bound valid for the measured trial, including its leak."""
    cross, norm2, energy = data
    a, b, c, e = balances(cross, norm2, energy, f, d, xp, rule)
    return xp.maximum(0., a*mass-b*cross+c*norm2+e*energy)


def inner(a, b, xp):
    return xp.sum(a.conj()*b, axis=1).real


def norm(a, xp):
    return xp.sqrt(inner(a, a, xp))


def proposal(source, action, inverse_diagonal, steps, xp):
    """Independent preconditioned CG proposals, without any large occupied projection."""
    y = xp.zeros_like(source)
    r = source.copy()
    inverse_diagonal = inverse_diagonal.astype(source.real.dtype, copy=False)
    p = r*inverse_diagonal
    w = inner(p, r, xp)
    active = w > 0.
    threshold = w*1.e-24
    for _ in range(steps):
        h = action(p)
        den = inner(p, h, xp)
        active &= (den > 1.e-10*w) & (w > threshold)
        alpha = (xp.where(active, w, 0.)/xp.where(active, den, 1.)).astype(w.dtype, copy=False)
        y += alpha[:, None]*p
        r -= alpha[:, None]*h
        new = r*inverse_diagonal
        fresh = inner(new, r, xp)
        beta = (xp.where(active, fresh, 0.)/xp.where(active, w, 1.)).astype(w.dtype, copy=False)
        # Keep the recurrence in the requested precision even on backends
        # where a scalar fallback in where() promotes the result.
        p = xp.where(active[:, None], new+beta[:, None]*p, 0.).astype(source.dtype, copy=False)
        w = fresh
    return y


def bound(source, trial, residual, leak, coupling, lower, xp=np):
    """Return an upper quadratic form and a distance to the true compressed solution."""
    defect = norm(residual, xp)+coupling*leak
    form = inner(trial, source+residual, xp)
    cost = leak*(norm(source+residual, xp)+coupling*norm(trial, xp))
    top = form+cost+defect**2/lower
    require(bool(xp.isfinite(top).all()) and float(top.min()) >= -1.e-13,
            'Invalid shifted residual bound')
    return xp.maximum(0., top), defect/lower


class Shifted:
    """One representative QE operator for many incoming states and charge fields."""

    def __init__(self, tail, model, j, xp, batch):
        from qe_band_count import projector_hash
        rec = tail.records[j]
        cell = np.loadtxt(model.path/'dir-wfn/dat.lattice')
        local = potential(tail.folder, len(tail.q), cell)
        g, self.states = model.states[j]
        data = point(tail.folder, j+1, tail.q[j], g, cell, local.shape, len(tail.q))
        self.op = Hamiltonian(data, local, xp, batch)
        require(projector_hash(self.op) == rec['projector_sha256'],
                'QE projector bytes differ from the point audit, use the same backend')
        self.op.validate(data)
        self.xp = xp
        # The nonlocal projector GEMMs may use wider panels than the FFTs.
        # Keep the audited operator unchanged even for single precision trials.
        self.batch = tail.batch or batch
        self.single = tail.single
        self.trial_op = Hamiltonian(data, local, xp, batch, single=True) if tail.single else self.op
        self.steps = tail.steps
        self.variance = tail.variance
        self.gram = float(GRAM)
        self.coupling = .5*rec['radius_ticks']/SCALE*np.sqrt(model.n/(1-self.gram))

    def propose_tile(self, source, e, lower, sign):
        """Generate trial columns. Never return single-precision input to the audit."""
        xp, op = self.xp, self.trial_op
        if self.single:
            # Normalize each right hand side before rounding to complex64.
            # A zero column stays zero without a division by zero.
            scales = norm(source, xp)
            scales = xp.where(scales > 0., scales, 1.)[:, None]
            source = (source/scales).astype(xp.complex64)
            e = e.astype(xp.float32)
            lower = lower.astype(xp.float32)
        diag = 1./(.5*op.t[None, :]+xp.maximum(.125, .5*lower[:, None]))

        def action(x):
            out = op(x if sign == 1 else x.conj())
            if sign == -1:
                out = out.conj()
            return .5*out-e[:, None]*x

        trial = proposal(source, action, diag, self.steps, xp)
        if self.single:
            require(trial.dtype == xp.complex64, 'Expected single precision trial')
            trial = trial.astype(xp.complex128)*scales
        return trial

    def solve(self, src, e, lower, sign, step, resident, *, matrix=False, variance=False):
        """Apply a proposal filter and remeasure the equation in complex128.

        Each source row may already have arbitrary retained components
        removed. Both source and proposal are represented in the final
        star member's frame before applying its phases.
        """
        xp = self.xp
        m = len(src)
        require(lower.shape == e.shape == (m,) and bool((lower > 0).all()) and sign in (-1, 1)
                and src.dtype == xp.complex128 and lower.dtype == e.dtype == xp.float64,
                'Bad shifted edge or residual precision')
        y = xp.empty_like(src)
        leak = xp.empty(m, dtype=xp.float64)
        upper, delta = xp.empty_like(leak), xp.empty_like(leak)
        if variance:
            data = xp.empty((3, m), dtype=xp.float64)

        def action(x, sl):
            out = self.op(x if sign == 1 else x.conj())
            if sign == -1:
                out = out.conj()
            return .5*out-e[sl, None]*x

        # Use the Hamiltonian on the full basis during the proposals.
        # Positive curvature is not needed for validity of the final test.
        for start in range(0, m, self.batch):
            sl = slice(start, min(m, start+self.batch))
            y[sl] = self.propose_tile(src[sl], e[sl], lower[sl], sign)
            leak[sl] = self.gram*norm(y[sl], xp)
        # One application of I-ZZ*. All panels use the *original* proposal.
        # This gives the leak bound even for a nonorthogonal stored frame.
        raw = y.copy() if step < len(self.states) else y
        for start in range(0, len(self.states), step):
            z = resident if resident is not None else device_rows(self.states[start:start+step], sign, xp)
            y -= (raw.conj()@z.T).conj()@z
            del z
        del raw
        if matrix:
            residual = xp.empty_like(y)
            for start in range(0, m, self.batch):
                sl = slice(start, min(m, start+self.batch))
                residual[sl] = src[sl]-action(y[sl], sl)
            return y, residual, leak
        for start in range(0, m, self.batch):
            sl = slice(start, min(m, start+self.batch))
            r = src[sl]-action(y[sl], sl)
            upper[sl], delta[sl] = bound(src[sl], y[sl], r, leak[sl], self.coupling, lower[sl], xp)
            if variance:
                data[:, sl] = xp.stack(variance_data(src[sl], y[sl], r, leak[sl],
                                                     self.coupling, lower[sl], xp))
        if variance:
            return data, upper, delta
        return y, upper, delta

    def optical(self, velocity, e, local, sign, step, resident):
        xp = self.xp
        y, _, delta = self.solve(velocity, xp.asarray(e), xp.asarray(local), sign, step, resident)
        return y, delta

    def estimate(self, body, head, optical, e, local, d, diameter, sign, step, resident, rule=None):
        xp = self.xp
        fields, n, ng = body.shape
        rows = (fields*n, ng)
        levels = xp.tile(xp.asarray(e-d), fields)
        lower = xp.tile(xp.asarray(local+d), fields)
        penalty = 0.
        if optical is not None:
            v, delta = optical
            body += head[:, None, None]*v[None]
            penalty = xp.abs(head[:, None])*delta[None]*xp.sqrt(diameter)
        src = body.reshape(rows)
        data, upper, _ = self.solve(src, levels, lower, sign, step, resident, variance=self.variance)
        if not self.variance:
            del data
        mass = inner(src, src, xp).reshape(fields, n)
        best = integrate(mass, upper.reshape(fields, n), xp.asarray(d), xp, rule)
        if self.variance:
            extra = variance_estimate(mass, data.reshape(3, fields, n), xp.asarray(local), xp.asarray(d), xp, rule)
            best = xp.minimum(best, extra)
        return (xp.sqrt(best)+penalty)**2
