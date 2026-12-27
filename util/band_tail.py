# SPDX-License-Identifier: GPL-3.0-only
"""Joint static dielectric and empty-band tests for probe_eps_gpu.

The retained operator and its adjoint are applied to trial fields. A
projection on the *same* grid bounds any number of additional orthonormal
final states with the specified energy floors. All norms are numerical.
"""
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path

import numpy as np

from calc_w4_gpu import host, require
from scan_bands import digest, points
from static_response import device_rows, normalized_fft, physical


def checked_floors(model, folder, parts):
    """Match point reports, including the actual columns and QE export."""
    from nc_counts import SCALE, replay
    from qe_band_count import Source, validate
    src = Source(model.path, folder)
    n = model.n
    require(src.n == model.available and len(parts) == src.nk and n <= src.n,
            'Need a QE audit of the full input at every representative')
    rows = {}
    for part in parts:
        path = part/'point.json'
        sha = digest(path)
        require(sha == (part/'point.sha256').read_text().strip(), 'Changed point record')
        doc = json.loads(path.read_text())
        k = doc['point']
        require(type(k) is int and 1 <= k <= src.nk and k not in rows, 'Wrong or repeated point')
        table = validate(src, doc, src.fingerprint(k))
        edge = doc['edge']['floor_Ry']
        if n < src.n:
            require(n in table, f'No checked lower edge after {n} bands at point {k}')
            _, upper, cost = table[n]
            require(replay(2*src.energy[k-1], edge, doc['frame']['radius_ticks'], n, upper) <= cost,
                    'Failed complement threshold')
            edge = upper/SCALE
        rows[k] = dict(point=k, point_sha256=sha, edge_Ry=edge, audit_bands=src.n,
                       projector_sha256=doc['projector_sha256'], radius_ticks=doc['frame']['radius_ticks'])
    return [rows[k] for k in range(1, src.nk+1)]


def deflate(src, states, step, sign, xp, resident=None):
    """Remove combinations of the actual retained states, panel by panel.

    No Gram assumption. Even an inexact combination gives an upper bound
    when measured against an exactly orthogonal extension.
    """
    for start in range(0, len(states), step):
        cols = resident if resident is not None else device_rows(states[start:start+step], sign, xp)
        p = (src.conj()@cols.T).conj()
        src -= p@cols
        del cols, p


def coherent(body, velocity, xp):
    """Maximum of ||body + P velocity||^2 for 0 <= P <= I.

    A convex quadratic attains its maximum at a projector. Keep the
    positive eigenvalue of (b+v)(b+v)* - bb* in the span of b,v.
    """
    a = xp.sum(xp.abs(body)**2, axis=-1)
    if velocity is None:
        return a
    b = xp.sum(xp.abs(velocity)**2, axis=-1)
    c = xp.sum(body.conj()*velocity, axis=-1)
    trace = b+2*c.real
    det = xp.maximum(0., a*b-xp.abs(c)**2)
    return a+.5*(trace+xp.sqrt(trace**2+4*det))


def nonlocal_action(x, g, frac, axis, data, atoms, xp, panel=64):
    """Act on irreducible occupied rows with the same derivative as qe_velocity."""
    from qe_velocity import couple, overlaps
    shifted = xp.asarray(g+frac)
    projs = overlaps(x, shifted, data, atoms, panel, xp)
    # Richardson derivative along the rotated axis. Couplings are in Ry.
    w = xp.asarray(np.kron(axis, [2./3., -1./6.]))
    d = couple(projs[0], atoms.groups, xp)
    dd = couple(xp.einsum('i,ijk->jk', w, projs[1:]), atoms.groups, xp)
    del projs
    value = xp.zeros_like(x)
    for start in range(0, len(atoms.site), panel):
        s = slice(start, start+panel)
        sites, rows = np.unique(atoms.site[s], return_inverse=True)
        phase = xp.exp((-2j*np.pi)*(xp.asarray(atoms.position[sites])@shifted.T))[xp.asarray(rows)]
        idx = xp.asarray(atoms.orbital[s])
        derivative = xp.zeros_like(phase)
        for t in range(6):
            derivative += w[t]*xp.asarray(data[t+1])[idx]
        value += d[:, s]@(phase*derivative)+dd[:, s]@(phase*xp.asarray(data[0])[idx])
        del phase, derivative
    return value


def extrema(x, yz, action, floor, strength, xp=np):
    """Optimize a common real multiplier of both trials for each endpoint."""
    n = x.shape[1]
    require(yz.shape == action.shape == (len(x), 2*n) and strength.shape == (2, n)
            and np.isfinite(strength).all() and strength.min() >= 0 and 0 < floor <= 1,
            'Invalid residual data')
    y, z = yz[:, :n], yz[:, n:]
    r, s = x-action[:, :n], x-action[:, n:]

    def dot(u, v):
        return host(xp, xp.sum(u.conj()*v, axis=0).real)

    xx = dot(x, x)
    lin = dot(x, y+z)
    center = dot(x, y)+dot(z, r)
    lo = center-dot(r-s, r-s)/(4*floor)-strength[0]
    hi = center+dot(r+s, r+s)/(4*floor)+strength[1]
    # Minimize -lower and upper. Always retain both t=0 and t=1.
    const = np.stack([np.zeros(n), xx/floor])
    slope = np.stack([-lin, lin+(dot(x, r+s)-2*xx)/floor])
    base = np.stack([-lo, hi])
    quad = base-slope-const
    t = np.divide(-.5*slope, quad, out=np.ones_like(quad), where=quad > 0)
    t = np.clip(t, 0., 2.)
    trial = const+t*(slope+t*quad)
    better = trial < base
    best = np.where(better, trial, base)
    multiplier = np.where(better, t, 1.)
    multiplier = np.where(best > const, 0., multiplier)
    best = np.minimum(best, const)
    span = best*np.array([[-1.], [1.]])-xx
    require(np.isfinite(span).all() and np.all(span[0] <= span[1]+1.e-11*np.maximum(1., xx)),
            'Inconsistent empty-band estimates')
    # A degenerate interval can invert by a few ulps. Keep both values.
    return np.sort(span, axis=0), multiplier


@dataclass
class Vertex:
    """One initial point in the final frame, with its retained projection."""
    op: object
    occ: object
    ia: object
    ib: object
    pa: object
    pb: object
    states: object
    sign: int
    step: int
    resident: object
    initial: np.ndarray
    local: np.ndarray
    diameter: object
    gap: np.ndarray
    rule: object
    velocity: object
    solver: object
    optical: object

    def body(self, pot, start, size):
        """Assemble a field tile before uploading its final-state panel."""
        xp, count, ng = self.op.xp, len(pot), len(self.ib)
        src = xp.empty((count, size, ng), dtype=xp.complex128)
        for s in range(0, size, self.op.batch):
            sl = slice(s, min(s+self.op.batch, size))
            selected = self.occ[start+sl.start:start+sl.stop]*self.pa
            left = normalized_fft(selected, self.ia, self.op.shape, xp)
            for i in range(0, count, self.op.field_batch):
                take = slice(i, min(i+self.op.field_batch, count))
                n = len(pot[take])
                rows = len(left)*n
                source = (left[None]*pot[take, None]).reshape((rows, *self.op.shape))
                rhs = xp.fft.fftn(source, axes=(1, 2, 3)).reshape(rows, -1)
                del source
                product = rhs[:, self.ib]*self.pb.conj()/prod(self.op.shape)
                src[take, sl] = product.reshape(n, len(left), -1)
                del rhs, product
            del left, selected
        deflate(src.reshape(-1, ng), self.states, self.step, self.sign, xp, self.resident)
        return src


class BandTail:
    """Conditional upper and lower bounds for the larger-sphere contraction."""

    def __init__(self, model, ids, edge, audit, projectors, steps=0, variance=False, geometry=False, *,
                 batch=0, single=False):
        require(type(steps) is int and steps >= 0 and (not steps or audit is not None),
                'Shifted solves require positive --tail-steps and --tail-audit')
        require(isinstance(variance, bool) and (not variance or steps > 0),
                'Use --tail-variance with positive --tail-steps')
        require(type(batch) is int and batch >= 0 and isinstance(single, bool)
                and (steps or not (single or batch)),
                'Use --tail-batch or --tail-single with positive --tail-steps')
        self.batch = batch
        self.single = single
        self.variance = variance
        self.steps = steps
        require((edge is None) != (audit is None), 'Use a single source of complement energies')
        gamma = any(len(model.stars[i].blocks) == 3 for i in ids)
        need_velocity = bool(gamma and model.velocity)
        require(not (audit is not None or need_velocity) or projectors is not None,
                'Supply --tail-qe for a QE audit or external optical velocity')
        self.folder = projectors
        self.projectors = None
        self.velocity_error = 0.
        self.fingerprints = {}
        if need_velocity or steps:
            from qe_velocity import atoms
            self.q = points(model.path)
            self.projectors = atoms(projectors/'atoms.bin', len(self.q),
                                    np.loadtxt(model.path/'dir-wfn/dat.lattice'))
            names = ['atoms.bin']+[f'beta{k}.bin' for k in range(1, len(self.q)+1)]
            if steps:
                names += ['potential.bin']+[f'action{k}.bin' for k in range(1, len(self.q)+1)]
            self.fingerprints = {name: digest(projectors/name) for name in names}
        if audit is not None:
            self.records = checked_floors(model, projectors, audit)
            self.source = 'QE point reports'
        else:
            require(np.isscalar(edge) and np.isfinite(edge), 'Supply a finite lower edge in Ry')
            self.records = [dict(point=k+1, edge_Ry=float(edge)) for k in range(len(model.stars))]
            self.source = 'assumed'
        self.edges = np.array([a['edge_Ry'] for a in self.records])*.5
        self.gaps = self.edges.min()-model.energy[:, :model.occ].max(axis=0)
        require(np.isfinite(self.edges).all() and self.edges.min() > model.mu and self.gaps.min() > 0,
                'Need empty final states separated from every occupied band')
        self.velocity = 'nonlocal' if need_velocity else 'kinetic' if gamma else None
        self.geometry = None
        if geometry:
            from band_geometry import Geometry
            self.geometry = Geometry(model)

    def optical(self, op, k, axis, a, initial, resident):
        """Velocity in the final frame. Verify its retained nonlocal matrix elements."""
        xp, m = op.xp, op.model
        i = m.ids[k]
        g, states = m.states[i]
        sign = m.members[k].reversal
        kinetic = initial*xp.asarray(a@m.rec[:, axis])
        if not m.velocity:
            return kinetic
        from qe_velocity import factors
        data, _ = factors(self.folder/f'beta{i+1}.bin', i+1, self.q[i], g, self.projectors.compact)
        nl = nonlocal_action(initial if sign == 1 else initial.conj(), g, self.q[i],
                             m.rot[k, axis], data, self.projectors, xp)
        if sign == -1:
            nl = nl.conj()
        step = op.final_batch or m.n
        for start in range(m.skip, m.n, step):
            panel = (resident[start:start+step] if resident is not None
                     else device_rows(states[start:start+step], sign, xp))
            kin = host(xp, (kinetic.conj()@panel.T).conj())
            expected = m.correction(k, axis, kin, start)
            got = host(xp, (nl.conj()@panel.T).conj())
            err = float(np.max(abs(expected-got)))
            require(err < 1.e-9, f'Nonlocal velocity mismatch {err:g}')
            self.velocity_error = max(self.velocity_error, err)
            del panel
        return kinetic+nl

    def vertices(self, op, axis):
        xp, m = op.xp, op.model
        solver, last_j = None, None
        step = op.final_batch or m.n
        if self.geometry is not None:
            gaps = self.edges[m.ids[op.dest], None]-self.geometry.energy
        for group in op.groups:
            target = op.dest[group[0]]
            j = m.ids[target]
            gv, states = m.states[j]
            if self.steps and j != last_j:
                from band_moment import Shifted
                del solver
                solver = Shifted(self, m, j, xp, op.batch)
                last_j = j
            sign = m.members[target].reversal
            resident = device_rows(states, sign, xp) if step >= m.n else None
            for k in group:
                i, l = m.ids[k], op.dest[k]
                member, last = m.members[k], m.members[l]
                require(m.ids[l] == j and last.reversal == sign, 'Inconsistent final frame')
                g, coeff = m.states[i]
                occ = device_rows(coeff[:m.occ], member.reversal, xp)
                a, pa = physical(member, g, m.den)
                b, pb = physical(last, gv, m.den)
                ia, ib = op.index(a), op.index(b-op.shift[k])
                pa, pb = xp.asarray(pa), xp.asarray(pb)
                local = self.edges[j]-m.energy[i, :m.occ]
                if self.geometry is None:
                    # Use convexity and a common gap at the three other vertices.
                    gap, rule = self.gaps, None
                    diameter = xp.asarray(.4/local+.6/gap)
                else:
                    gap, diameter, rule = self.geometry.bounds(k, gaps, xp)
                velocity, optical = None, None
                initial = m.energy[i, :m.occ]
                if op.gamma:
                    require(k == l, 'Wrong optical vertex')
                    velocity = self.optical(op, k, axis, a, occ, resident)
                    deflate(velocity, states, step, sign, xp, resident)
                    if solver is not None:
                        optical = solver.optical(velocity, initial, local, sign, step, resident)
                    velocity /= xp.asarray(local[:, None])
                yield Vertex(op, occ, ia, ib, pa, pb, states, sign, step, resident,
                             initial, local, diameter, gap, rule, velocity, solver, optical)
                del occ, velocity, optical
            del resident

    def measure(self, op, axis, yz):
        """Measure the symmetric and antisymmetric fields, including all skipped bands."""
        xp, m = op.xp, op.model
        n = yz.shape[1]//2
        fields = .5*xp.hstack((yz[:, :n]+yz[:, n:], yz[:, :n]-yz[:, n:]))
        pot = normalized_fft(fields.T*xp.asarray(op.invg), op.idx, op.shape, xp)
        total = xp.zeros((2, 2*n), dtype=xp.float64)
        for v in self.vertices(op, axis):
            for col in range(0, 2*n, op.field_batch):
                take = slice(col, min(col+op.field_batch, 2*n))
                src = v.body(pot[take], 0, m.occ)
                amps = None if v.velocity is None else fields[op.zero, take]
                head = None if v.velocity is None else amps[:, None, None]*v.velocity[None]
                mass = coherent(src, head, xp)*v.diameter
                del head
                total[0, take] += mass.sum(axis=1)
                if v.solver is not None:
                    weighted = v.solver.estimate(src, amps, v.optical, v.initial, v.local, v.gap,
                                                 v.diameter, v.sign, v.step, v.resident, v.rule)
                    mass = xp.minimum(mass, weighted)
                total[1, take] += mass.sum(axis=1)
                del src
            del v
        return (16*np.pi/(m.volume*len(m.zone)))*host(xp, total).reshape(2, 2, n)

    def evaluate(self, op, axis, x, yz, action, floor, factors):
        projection, strength = self.measure(op, axis, yz)
        span, t = extrema(x, yz, action, floor, strength, op.xp)
        return dict(field_strength=strength.tolist(), projection_strength=projection.tolist(), scales=t.tolist(),
                    contributions_eV=(span*factors).tolist(), interval_correction_eV=(span@factors).tolist())

    def metadata(self):
        for name, sha in self.fingerprints.items():
            require(sha == digest(self.folder/name), 'QE projectors changed during probe')
        extra = {}
        scope = 'Numerical, fixed frames and response. Orthonormal additions with exact static weights.'
        if self.geometry is not None:
            extra['tail_geometry'] = dict(diagonals=[i+1 for i in self.geometry.choices],
                                          vertex_caps=self.geometry.summary,
                                          code_sha256=digest(Path(__file__).with_name('band_geometry.py')),
                                          mesh_sha256=digest(Path(__file__).with_name('tetra_shift.py')))
        if self.steps or self.geometry is not None:
            extra['moment_sha256'] = digest(Path(__file__).with_name('band_moment.py'))
        if self.steps:
            scope = 'Numerical, fixed frames and response. Eigenstates of compressed QE with exact static weights.'
            if self.batch:
                extra['tail_batch'] = self.batch
            if self.single:
                extra['tail_single'] = True
            if self.variance:
                extra['tail_variance'] = True
        return dict(**extra, scope=scope, tail_steps=self.steps,
                    code_sha256=digest(Path(__file__)), evidence=self.source, points=self.records,
                    optical_velocity=self.velocity, projector_sha256=self.fingerprints,
                    max_nonlocal_error=self.velocity_error, min_gap_Ha=float(self.gaps.min()))

    def report(self, blocks, bare, source_lo, source_hi):
        bounds = np.full(2, bare, dtype=float)
        for b in blocks:
            for d in b['directions']:
                bounds += d['band_tail']['interval_correction_eV']
        return dict(**self.metadata(), interval_eV=bounds.tolist(),
                    change_eV=(bounds-[source_hi, source_lo]).tolist())
