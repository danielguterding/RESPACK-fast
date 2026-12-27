# SPDX-License-Identifier: GPL-3.0-only
"""Joint dielectric and band intervals on every real mixture of a charge basis."""
from pathlib import Path

import numpy as np

from band_tail import BandTail
from calc_w4_gpu import host, require
from scan_bands import digest
from static_response import normalized_fft


def gram(a, b, xp):
    """One real symmetric cross form per occupied state, on real field mixtures."""
    out = (a.transpose(1, 0, 2).conj()@b.transpose(1, 2, 0)).real
    return .5*(out+out.transpose(0, 2, 1))


def trace(a, xp):
    return xp.trace(a, axis1=-2, axis2=-1)


def add_norms(a, b, xp):
    """Young bound for a squared norm of a sum, with trace-optimal balance."""
    m, n = xp.maximum(0., trace(a, xp)), xp.maximum(0., trace(b, xp))
    use = (m > 0) & (n > 0)
    t = xp.sqrt(xp.where(use, n, 1.)/xp.where(use, m, 1.))
    t = xp.clip(t, 1.e-12, 1.e12)[:, None, None]
    # A zero Gram has no cross term. Do not double the other matrix.
    return xp.where(use[:, None, None], (1+t)*a+(1+1/t)*b, a+b)


def coherent_form(body, v, xp):
    """Uniform optical bound retaining the relative phase of the two sources."""
    if v is None:
        return gram(body, body, xp)
    other = body+v
    dot = xp.sum(body.conj()*other, axis=(0, 2))
    phase = xp.where(xp.abs(dot) > 0., dot.conj()/xp.where(xp.abs(dot) > 0., xp.abs(dot), 1.), 1.)
    other *= phase[None, :, None]
    plus, minus = .5*(body+other), .5*(body-other)
    return add_norms(gram(plus, plus, xp), gram(minus, minus, xp), xp)


def moment_form(src, y, residual, leak, coupling, lower, xp):
    """Residual upper matrix for all mixtures, without assuming linear CG proposals."""
    dim = len(src)
    norm = lambda a: xp.sqrt(xp.sum(xp.abs(a)**2, axis=(0, 2)))
    eps = xp.sqrt(xp.sum(leak**2, axis=0))
    c = src+residual
    cost = eps*(norm(c)+coupling*norm(y))
    cost += (2*norm(residual)+coupling*eps)*(coupling*eps)/lower
    return (gram(y, c, xp)+gram(residual, residual, xp)/lower[:, None, None]
            +cost[:, None, None]*xp.eye(dim))


def variance_form(src, mass, y, residual, leak, coupling, f, d, xp=np, rule=None):
    """Use one real scale per state and node, chosen by the sum over basis columns."""
    from band_moment import balances
    h = src-residual-(f+d)[None, :, None]*y
    hh = gram(h, h, xp)
    hn = xp.sqrt(xp.maximum(0., trace(hh, xp)))
    eps = xp.sqrt(xp.sum(leak**2, axis=0))
    err = coupling*eps
    unit = xp.eye(len(src))
    sn = xp.sqrt(xp.maximum(0., trace(mass, xp)))
    yn = xp.sqrt(xp.sum(xp.abs(y)**2, axis=(0, 2)))
    cross = gram(src, h, xp)-(err*sn)[:, None, None]*unit
    norm2 = hh+(err*(2*hn+err))[:, None, None]*unit
    energy = gram(y, h, xp)+(eps*(hn+coupling*yn))[:, None, None]*unit
    a, b, c, e = balances(trace(cross, xp), trace(norm2, xp), trace(energy, xp), f, d, xp, rule)
    return (a[:, None, None]*mass-b[:, None, None]*cross
            +c[:, None, None]*norm2+e[:, None, None]*energy)


def tangent(mass, inverse, d, xp, rule=None):
    """A positive affine majorant for the shifted vertex rule, shared by every mixture."""
    from band_moment import rule_arrays
    m, r = trace(mass, xp), trace(inverse, xp)
    y = xp.clip(2*d*r/xp.where(m > 0., m, 1.), 0., 1.)
    a, c, w, den = rule_arrays(y, xp, rule)
    h = w/den**2
    intercept = a+xp.sum(h*(1-c), axis=0)*y*y
    slope = xp.sum(h*c, axis=0)
    # Cancellation may give a tiny negative intercept. Raising it is safe.
    return (xp.maximum(intercept, 0.)/d)[:, None, None]*mass+2*slope[:, None, None]*inverse


def weighted(vertex, body, amps, sl):
    """Shifted calculation for one sign, arm and occupied tile."""
    xp, solver = vertex.op.xp, vertex.solver
    dim, n, ng = body.shape
    d = xp.asarray(vertex.gap[sl])
    rule = None if vertex.rule is None else tuple(t[..., sl] for t in vertex.rule)
    lower = xp.asarray(vertex.local[sl])+d
    energy = xp.asarray(vertex.initial[sl])-d
    if vertex.optical is not None:
        trial, delta = vertex.optical
        body += amps[:, None, None]*trial[None, sl]
    y, r, leak = solver.solve(body.reshape(-1, ng), xp.tile(energy, dim), xp.tile(lower, dim),
                              vertex.sign, vertex.step, vertex.resident, matrix=True)
    y, r, leak = y.reshape(body.shape), r.reshape(body.shape), leak.reshape(dim, n)
    inverse = moment_form(body, y, r, leak, solver.coupling, lower, xp)
    mass = gram(body, body, xp)
    estimate = tangent(mass, inverse, d, xp, rule)
    if solver.variance:
        other = variance_form(body, mass, y, r, leak, solver.coupling, xp.asarray(vertex.local[sl]), d, xp, rule)
        use = trace(other, xp) < trace(estimate, xp)
        estimate = xp.where(use[:, None, None], other, estimate)
    if vertex.optical is not None:
        head = (amps.conj()[:, None]*amps[None, :]).real
        cost = (vertex.diameter[sl]*delta[sl]**2)[:, None, None]*head
        estimate = add_norms(estimate, cost, xp)
    return estimate


def symmetric(a):
    return .5*(a+a.T)


def optimize(linear, quad):
    """Choose real d by d trial coefficients for 2*c.T*linear*t - t.T*quad*t.

    Start at t=c. Improve on the well-resolved positive eigenspace
    and evaluate the proposed coefficients in the original quadratic.
    """
    value, basis = np.linalg.eigh(quad)
    use = value > max(1.e-240, 1.e-12*np.max(abs(value)))
    basis = basis[:, use]
    t = np.eye(len(value))+(basis/value[use])@(basis.T@(linear.T-quad))
    result = linear@t
    return symmetric(result+result.T-t.T@quad@t), t


def endpoints(x, yz, av, d, floor, strength, xp=np):
    """One pair of Loewner bounds, with independent primal and dual trial choices."""
    count = x.shape[1]
    require(d > 0 and count % d == 0 and yz.shape == av.shape == (len(x), 2*count)
            and strength.shape == (2, d, d) and np.isfinite(strength).all() and 0 < floor <= 1.,
            'Invalid matrix tail data')

    def cross(a, b):
        return host(xp, a.reshape(-1, d).conj().T@b.reshape(-1, d)).real

    y, z = yz[:, :count], yz[:, count:]
    u, v = av[:, :count], av[:, count:]
    xx = symmetric(cross(x, x))
    lin = .5*cross(x, y+z)
    term = symmetric(cross(z, u))
    p = term+symmetric(cross(u-v, u-v))/(4*floor)+strength[0]
    q = -term+symmetric(cross(u+v, u+v))/(4*floor)+strength[1]
    lo, a = optimize(lin, p)
    negative, b = optimize(.5*cross(x, u+v)/floor-lin, q)
    hi = xx/floor-negative
    require(np.isfinite([lo, hi, a, b]).all()
            and np.linalg.eigvalsh(hi-lo)[0] >= -1.e-10*max(1., np.linalg.norm(xx)),
            'Inconsistent joint screening bounds')
    return lo-xx, hi-xx, a, b


class MatrixTail(BandTail):
    """Screen the entire input span with the same unknown added states."""

    def evaluate(self, op, axis, x, yz, ayaz, floor, d):
        xp, m = op.xp, op.model
        n = x.shape[1]
        fields = .5*xp.hstack((yz[:, :n]+yz[:, n:], yz[:, :n]-yz[:, n:]))
        pot = normalized_fft(fields.T*xp.asarray(op.invg), op.idx, op.shape, xp)
        total = xp.zeros((2, d, d), dtype=xp.float64)
        # Always keep a complete density basis for every initial state.
        tile = max(1, self.batch//d) if self.batch else op.batch
        for v in self.vertices(op, axis):
            for col in range(0, 2*n, d):
                take = slice(col, col+d)
                amps = None if v.velocity is None else fields[op.zero, take]
                for start in range(0, m.occ, tile):
                    size = min(tile, m.occ-start)
                    sl = slice(start, start+size)
                    body = v.body(pot[take], start, size)
                    head = None if amps is None else amps[:, None, None]*v.velocity[None, sl]
                    mass = coherent_form(body, head, xp)*v.diameter[sl, None, None]
                    del head
                    if v.solver is not None:
                        other = weighted(v, body, amps, sl)
                        # Select one whole inequality per initial state.
                        # Taking minima element by element would be unsound.
                        choose = trace(other, xp) < trace(mass, xp)
                        mass = xp.where(choose[:, None, None], other, mass)
                    total[col//n] += mass.sum(axis=0)
                    del body
            del v
        strength = (16*np.pi/(m.volume*len(m.zone)))*host(xp, total)
        lo, hi, a, b = endpoints(x, yz, ayaz, d, floor, strength, xp)
        return dict(field_strength_eV=strength.tolist(), lower_scale=a.tolist(), upper_scale=b.tolist(),
                    lower_correction_eV=lo.tolist(), upper_correction_eV=hi.tolist())

    def summary(self, blocks, bare, source_center, err, interval):
        lo, hi = bare.copy(), bare.copy()
        for block in blocks:
            for row in block['directions']:
                item = row['target']['band_tail']
                lo += item['lower_correction_eV']
                hi += item['upper_correction_eV']
        mid, rad = (lo+hi)/2, (hi-lo)/2
        return dict(**self.metadata(), matrix_sha256=digest(Path(__file__)),
                    target=interval(mid, rad), change=interval(mid-source_center, rad+err))
