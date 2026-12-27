# SPDX-License-Identifier: GPL-3.0-only
"""Matrix-free action of a scalar, static RESPACK band-cRPA dielectric."""
from itertools import groupby
from math import prod
from pathlib import Path
import hashlib
import json
import struct
import subprocess
import tempfile

import numpy as np

from calc_w4_gpu import geometry, host, indices, numbers, require, space
from scan_bands import digest, frozen_bands, threshold, velocity_hash, wave_hash


def probabilities(path, count, n, nw):
    """Band weights of the full exclusion space in dat.umat, for every k."""
    window = numbers(path/'dat.ns-nb', np.int64).reshape(-1, 2)
    require(len(window) == count and window.min() >= 0 and np.all(window[:, 1] >= nw)
            and max(int(start)+int(width) for start, width in window) <= n, 'Invalid Wannier windows')
    text = (path/'dat.umat').read_text().translate(str.maketrans('(),dD', '   eE'))
    table = np.array(text.split(), dtype=np.float64)
    require(nw > 0 and table[0] == nw and table.size == 1+2*nw*int(window[:, 1].sum())
            and np.isfinite(table).all(), 'Inconsistent dat.umat')
    coeff = table[1:].view(np.complex128).reshape(-1, nw)
    out = np.zeros((count, n))
    pos = 0
    for k, (offset, width) in enumerate(window):
        u = coeff[pos:pos+width]
        require(np.linalg.norm(u.conj().T@u-np.eye(nw), np.inf) < 1.e-7, 'Nonorthonormal dat.umat')
        out[k, offset:offset+width] = (abs(u)**2).sum(axis=1)
        pos += width
    return out


def wave_rows(path, sizes, extent, used):
    """Memory map band records in the original unsorted basis, not dat.wan order."""
    raw = numbers(path/'dat.kg', np.int64)
    src = path/'dat.wfn'
    p, offset = 0, 12
    for length in sizes:
        length = int(length)
        require(raw[p] == length, 'Inconsistent wave basis')
        g = raw[p+1:p+1+3*length].reshape(-1, 3)
        rec = np.dtype([('a', '<i4'), ('data', '<c16', (length,)), ('b', '<i4')])
        buf = np.memmap(src, mode='r', dtype=rec, shape=(used,), offset=offset)
        require(np.all(buf['a'] == 16*length) and np.all(buf['b'] == 16*length),
                'Expected one complex record per band')
        yield g, buf['data']
        offset += extent*rec.itemsize
        p += 1+3*length
    require(p == len(raw) and offset == src.stat().st_size, 'Unexpected wave-function records')


def translated(zone, mesh, point):
    """Destination indices and G shift satisfying k+q=k_final+shift."""
    raw = zone+point
    final = mesh//2-(mesh//2-raw) % mesh
    ids = {tuple(x): i for i, x in enumerate(zone)}
    require(len(ids) == len(zone) == prod(map(int, mesh)), 'Incomplete k grid')
    return np.array([ids[tuple(x)] for x in final]), (raw-final)//mesh


def operator_settings(path, velocity):
    """Read an explicit target operator. A saved inverse supplies trials only."""
    def unique(pairs):
        spec = dict(pairs)
        require(len(spec) == len(pairs), 'Repeated operator field')
        return spec

    data = path.read_bytes()
    spec = json.loads(data, object_pairs_hook=unique)
    require(type(spec) is dict and set(spec)-{'frozen_bands'} ==
            {'bands', 'fermi_Ha', 'max_excitation_Ha', 'integration', 'velocity'}, 'Invalid operator fields')
    require(type(spec['bands']) is int and 1 < spec['bands'] < 2**31
            and all(type(spec[k]) in (int, float) and abs(spec[k]) < np.inf
                    for k in ('fermi_Ha', 'max_excitation_Ha'))
            and spec['max_excitation_Ha'] > 0 and spec['integration'] in ('standard', 'series', 'moments'),
            'Invalid operator parameters')
    if 'frozen_bands' in spec:
        frozen_bands(spec['frozen_bands'], spec['bands'])
        require(spec['integration'] != 'standard', 'Frozen bands require the static series')
    require(spec['velocity'] == ('external' if velocity is not None else 'kinetic'),
            'Choose --velocity exactly for external velocity')
    return spec, hashlib.sha256(data).hexdigest()


class Model:
    """Reconstruct a static scan or evaluate a specified operator with saved trials."""

    def __init__(self, path, mesh, velocity=None, *, operator_spec=None):
        self.path = path
        self.mesh = mesh = np.asarray(mesh)
        require(mesh.shape == (3,) and mesh.min() > 0 and np.issubdtype(mesh.dtype, np.integer)
                and mesh.max() <= 65536 and prod(map(int, mesh)) <= (2**31-1)//24, 'Invalid k mesh')
        self.stars, self.den, self.volume = geometry(path, mesh)
        self.members = [m for s in self.stars for m in s.members]
        self.ids = np.array([j for j, s in enumerate(self.stars) for _ in s.members])
        self.zone = np.stack([m.k for m in self.members])
        self.index = np.ravel_multi_index((self.zone+(mesh-1)//2).T, tuple(mesh), order='F')
        wave = path/'dir-wfn'
        a, b, c = np.loadtxt(wave/'dat.lattice')
        cross = np.array([np.cross(b, c), np.cross(c, a), np.cross(a, b)])
        self.rec = cross*(2*np.pi)/np.dot(a, cross[0])
        self.parameters = numbers(path/'dir-eps/dat.ttrhdrn')
        self.source_cutoff, = numbers(path/'dir-eps/dat.chi_cutoff')
        self.maximum = numbers(wave/'dat.bandcalc')[0]
        self.sizes = numbers(wave/'dat.nkm', np.int64)
        require(len(self.sizes) == len(self.stars) and self.sizes.min() > 0, 'Invalid plane-wave counts')
        raw = numbers(wave/'dat.eigenvalue')
        self.available = int(raw[0])
        require(raw[0] == self.available and self.available > 0, 'Invalid spectrum size')
        energy = raw[1:].reshape(len(self.stars), self.available)
        self.spec_path = Path(operator_spec) if operator_spec is not None else None
        self.manifest = self.spec = None
        if self.spec_path is None:
            self.manifest = manifest = json.loads((path/'band-sum.json').read_text())
            self.occ, self.n = manifest['occupied'], manifest['end']
            window = manifest['excitation_window']
            self.skip = self.n-window['final_bands']
            self.excitation = float(window['cutoff_Ha'])
            self.mu = manifest['fermi']['hartree']
            rule = [manifest['signature']['settings'].get('RESPACK_STATIC_'+s, '').rstrip()
                    for s in ('SERIES', 'MOMENTS')]
            require(all(v in ('', '0', '1') for v in rule) and (rule[1] != '1' or rule[0] == '1'),
                    'Invalid static integration rule')
            self.series, self.moments = (v == '1' for v in rule)
            settings = manifest['signature']['settings']
            self.frozen = (frozen_bands(settings['RESPACK_STATIC_FROZEN_BANDS'], self.n)
                           if 'RESPACK_STATIC_FROZEN_BANDS' in settings else ())
            table = manifest.get('velocity_file')
            require(not velocity or table, 'No external velocity in the source calculation')
            self.velocity = Path(velocity or table) if table else None
        else:
            self.spec, self.spec_hash = operator_settings(self.spec_path, velocity)
            self.n = self.spec['bands']
            self.mu = float(self.spec['fermi_Ha'])
            self.excitation = float(self.spec['max_excitation_Ha'])
            self.series = self.spec['integration'] != 'standard'
            self.moments = self.spec['integration'] == 'moments'
            self.frozen = (frozen_bands(self.spec['frozen_bands'], self.n) if 'frozen_bands' in self.spec else ())
            self.velocity = Path(velocity) if velocity is not None else None
            self.skip = int(np.sum(energy[:, :self.n].max(axis=0) < self.mu))
            self.occ = int(np.sum(energy[:, :self.n].min(axis=0) <= self.mu))
        require(all(type(i) is int for i in [self.skip, self.occ, self.n]) and
                0 <= self.skip <= self.occ < self.n and self.occ > 0 and self.excitation > 0
                and self.parameters.shape == (3,) and np.isfinite(self.parameters).all()
                and self.parameters[1:].min() > 0 and self.parameters[0] >= 0
                and (self.parameters[0] > 0 or self.frozen) and (not self.frozen or self.series)
                and np.isfinite([self.mu, self.excitation]).all(), 'Invalid integration parameters')
        require(self.n <= self.available, 'Not enough bands')
        self.energy = energy[:, :self.n]
        require(np.all(self.energy[:, :self.skip] < self.mu) and np.all(self.energy[:, self.occ:] > self.mu)
                and np.all(self.energy[:, self.skip:self.occ].min(axis=0) <= self.mu)
                and np.all(self.energy[:, self.skip:self.occ].max(axis=0) >= self.mu),
                'Band classes differ from the expected prefix')
        self.fingerprints = self.verify()
        self.states = list(wave_rows(wave, self.sizes, self.available, self.n))
        if self.velocity:
            self.read_rotations()
        with (path/'dir-wan/dat.wan').open('rb') as f:
            size, self.nw, tail = struct.unpack('<3i', f.read(12))
        require(size == tail == 4 and self.nw > 0, 'Invalid Wannier header')
        self.prob = probabilities(path/'dir-wan', len(self.ids), self.n, self.nw)

        if self.frozen:
            self.check_frozen()

    def check_frozen(self):
        first, last = self.frozen
        inside = np.arange(1, self.n+1)
        inside = (inside >= first) & (inside <= last)
        left = self.energy[:, :self.occ]
        right = self.energy[:, self.skip:]
        lower = min(right.min()-left[:, ~inside[:self.occ]].max(initial=-np.inf),
                    right[:, ~inside[self.skip:]].min(initial=np.inf)-left.max())
        require(np.isfinite(lower) and lower > max(self.parameters[0], np.finfo(float).tiny),
                'Retained transition gap must exceed broadening')
        require(np.isfinite(self.prob).all() and self.prob.min() >= 0. and self.prob.max() <= 1.+1.e-10
                and abs(self.prob[:, inside]-1.).max() <= 1.e-10, 'Incomplete frozen projection')
        np.minimum(self.prob, 1., out=self.prob)
        self.prob[:, inside] = 1.

    def optical_keep(self, gap, start):
        keep = abs(gap) > self.parameters[0]
        if self.frozen:
            first, last = self.frozen
            lo, hi = max(first-1-start, 0), min(last-start, gap.shape[1])
            if lo < hi:
                keep[first-1:last, lo:hi] = False
        return keep

    def operator_report(self):
        if self.spec is None:
            return {}
        center = .5*(self.energy.min(axis=0)+self.energy.max(axis=0))
        pairs, empty = 0, 0
        for start in range(self.skip, self.n, 256):
            diff = abs(center[start:start+256, None]-center[None, :self.occ])
            excluded = diff >= self.excitation
            pairs += int(excluded.sum())
            empty += int(excluded.all(axis=1).sum())
        return dict(trial_operator=dict(specification=self.spec, first_final_band=self.skip+1,
                                        tetrahedron=self.parameters.tolist(), excluded_pairs=pairs,
                                        excluded_final_bands=empty, saved_inverse='trial only'))

    def verify(self):
        path = self.path
        files = ['dir-wfn/dat.'+s for s in ('lattice', 'symmetry', 'nkm', 'kg', 'sample-k', 'bandcalc')]
        files += ['dir-wan/dat.umat', 'dir-wan/dat.ns-nb']
        inputs = {k:digest(path/k) for k in files}
        data = ('dir-wan/dat.wan', 'dir-eps/dat.ttrhdrn', 'dir-eps/dat.wgrid', 'dir-eps/dat.chi_cutoff')
        if self.spec is not None:
            require(digest(self.spec_path) == self.spec_hash, 'Changed operator specification')
            inputs.update({k:digest(path/k) for k in (*data, 'dir-wfn/dat.eigenvalue')})
            inputs['operator_spec'] = self.spec_hash
            inputs['wave_prefix'] = wave_hash(path/'dir-wfn/dat.wfn', self.sizes, self.available, self.n)
            if self.velocity is not None:
                inputs['velocity_prefix'] = velocity_hash(self.velocity, len(self.stars), self.n)
            return inputs
        sig = self.manifest['signature']
        require(sig['files'] == inputs and digest(path/'input.in') == sig['input']
                and self.manifest['fermi'] == threshold(path), 'Changed checkpoint inputs')
        raw = numbers(path/'dir-wfn/dat.eigenvalue')
        require(raw[0] == self.available and
                hashlib.sha256(raw[1:].reshape(len(self.stars), self.available)[:, :self.n]
                               .astype('<f8').tobytes()).hexdigest() == sig['eigenvalues'],
                'Changed energy prefix')
        require(wave_hash(path/'dir-wfn/dat.wfn', self.sizes, self.available, self.n) == sig['wavefunctions'],
                'Changed scalar wave functions')
        v = sig['settings'].get('velocity_prefix_sha256')
        require((velocity_hash(self.velocity, len(self.stars), self.n) if self.velocity else None) == v,
                'Changed velocity prefix')
        return {k:digest(path/k) for k in (*data, 'band-sum.json')}

    def read_rotations(self):
        nt = len(self.ids)
        with self.velocity.open('rb') as f:
            _, self.nvel, self.mvel, _, count = struct.unpack('<5i', f.read(20))
            require(count == nt and self.mvel >= self.occ, 'Wrong velocity extent')
            stars = np.fromfile(f, dtype='<i4', count=2*nt).reshape(-1, 2)
            self.rot = np.fromfile(f, dtype='<f8', count=9*nt).reshape(-1, 3, 3).transpose(0, 2, 1)
        require(np.array_equal(stars[:, 0], self.ids+1)
                and np.array_equal(stars[:, 1], [m.reversal for m in self.members])
                and np.max(abs(self.rot@self.rot.transpose(0, 2, 1)-np.eye(3))) < 1.e-9,
                'Inconsistent velocity star map')

    def correction(self, k, axis, kinetic, first):
        j = self.ids[k]
        data = np.memmap(self.velocity, mode='r', dtype='<c16', shape=(2, self.mvel, self.nvel, 3),
                         offset=20+80*len(self.ids)+96*self.mvel*self.nvel*int(j))
        last = first+kinetic.shape[1]
        require(self.skip <= first < last <= self.n, 'Invalid velocity tile')
        v = data[:, :self.occ, first:last]@self.rot[k, axis]
        if self.members[k].reversal < 0:
            v = v.conj()
        # The omitted intraband pairs have zero weight at Gamma.
        i = np.arange(first, min(last, self.occ))
        mask = np.ones(kinetic.shape, bool)
        mask[i, i-first] = False
        require(np.isfinite(v).all() and np.all(abs(kinetic[mask]-v[0][mask]) < 1.e-9),
                'Velocity file and wave functions have different gauges')
        return v[1]

    def weights(self, program, target, gamma, scratch):
        """Integrate both static signs. Keep the two partially occupied energy tables distinct."""
        header = np.array([2 if self.frozen else 1, *self.mesh, self.n, self.occ,
                           self.skip, gamma, self.series+self.moments, *self.frozen], dtype='<i4')
        nt = len(self.ids)
        size = nt*self.occ*(self.n-self.skip)
        space(scratch, 16*size+8*nt*(1+self.n)+256)
        with tempfile.TemporaryDirectory(dir=scratch) as work:
            req, out = Path(work)/'input', Path(work)/'output'
            with req.open('xb') as f:
                header.tofile(f)
                np.r_[self.parameters, self.mu, self.excitation].astype('<f8').tofile(f)
                self.rec.astype('<f8').tofile(f)
                (self.index+1).astype('<i4').tofile(f)
                (target+1).astype('<i4').tofile(f)
                self.energy[self.ids].T.astype('<f8').tofile(f)
            subprocess.run([str(program), str(req), str(out)], check=True)
            require(out.stat().st_size == header.nbytes+16*size, 'Incomplete response weights')
            with out.open('rb') as f:
                require(np.array_equal(np.fromfile(f, dtype='<i4', count=header.size), header), 'Wrong grid')
                return np.fromfile(f, dtype='<c16').reshape(self.n-self.skip, self.occ, nt)


def physical(member, g, den):
    """Full-zone reciprocal wave and multiplier of each irreducible coefficient."""
    v = member.phase(g, den)
    if member.reversal < 0:
        v = v.conj()
    return member.reversal*member.positive(g), v


def normalized_fft(rows, index, shape, xp):
    """Real-space periodic parts whose squared spatial means are the original norms."""
    out = xp.zeros((len(rows), prod(shape)), dtype=xp.complex128)
    out[:, index] = rows
    return xp.fft.ifftn(out.reshape((len(rows), *shape)), axes=(1, 2, 3))*prod(shape)


def device_rows(x, sign, xp, *, single=False):
    """Upload a large Fortran record table in pieces, conjugating in place for reversal."""
    dtype = np.complex64 if single else np.complex128
    a = xp.empty(x.shape, dtype=dtype)
    for start in range(0, len(x), 256):
        a[start:start+256] = xp.asarray(np.ascontiguousarray(x[start:start+256], dtype=dtype))
    if sign == -1:
        a.imag *= -1
    return a


def negative_cost(weight, invg, optical, initial, final, xp):
    """Trace bound on the loss of positivity from negative real weights."""
    i, j = np.nonzero(weight.real < 0.)
    if not len(i):
        return 0.
    # Only negative rows can reduce the lower bound. Restrict each
    # temporary to a few states even for several thousand final bands.
    def max_square(x, rows):
        selected = np.unique(rows)
        return max(float(xp.sum(abs(x[xp.asarray(selected[p:p+32])])**2, axis=1).max())
                   for p in range(0, len(selected), 32))

    cost = max_square(initial, i)*max_square(final, j)*np.sum(invg**2)
    if optical is not None:
        cost += host(xp, abs(optical[xp.asarray(i), xp.asarray(j)])**2)
    return float(np.sum(-weight.real[i, j]*cost))


class StateCache:
    """One bounded set of full-precision wave panels for a single response.

    The current streamed panel can also serve the opposite time direction
    without a second upload. Occupied and virtual slots are always distinct.
    The storage limit applies to retained panels, not FFT or GEMM workspace.
    """

    def __init__(self, model, step, mib, xp):
        require(type(mib) is int and mib >= 0, 'Invalid state cache size')
        self.xp = xp
        self.limit = mib << 20
        self.fixed = {}
        self.used = self.uploads = self.transferred = self.reads = self.baseline = self.flips = 0
        self.calls = self.mixed = 0
        # The occupied panels are needed for every destination panel.
        # Prefer representatives visited most often. Fill any spare room
        # with final panels. Never evict a retained panel during a solve.
        reserve = self.limit
        self.keep = set()
        if reserve:
            def plan(role, j, lo, hi):
                nonlocal reserve
                size = (hi-lo)*len(model.states[j][0])*16
                if size <= reserve:
                    self.keep.add((role, j, lo, hi))
                    reserve -= size
            counts = np.bincount(model.ids, minlength=len(model.states))
            for j in np.argsort(-counts, kind='stable'):
                plan('initial', int(j), 0, model.occ)
            for j in range(len(model.states)):
                for first in range(model.skip, model.n, step):
                    plan('final', j, first, min(first+step, model.n))

    def panel(self, key, rows, sign, single=False, previous=None):
        """Keep a private array and its current sign together, including on a cache hit."""
        self.reads += 1
        self.baseline += rows.size*(8 if single else 16)
        panel = previous if previous is not None else self.fixed.get(key)
        if panel is None:
            data = device_rows(rows, sign, self.xp, single=single and key not in self.keep)
            self.transferred += data.nbytes
            self.uploads += 1
            panel = [sign, data]
            if key in self.keep:
                self.fixed[key] = panel
                self.used += data.nbytes
                require(self.used <= self.limit, 'Wave panel cache exceeded its budget')
        if sign != panel[0]:
            # device_rows always makes a private copy. No other consumer
            # of this slot can still be active on the current stream.
            panel[1].imag *= -1
            panel[0] = sign
            self.flips += 1
        return panel

    def report(self):
        return dict(limit_bytes=self.limit, retained_bytes=self.used, retained_panels=len(self.fixed),
                    actions=self.calls, trial_images=self.mixed, panel_requests=self.reads,
                    uploads=self.uploads, conjugations=self.flips, uploaded_bytes=self.transferred,
                    unshared_bytes=self.baseline)


class Response:
    """Apply the dielectric and its adjoint in a single pass over occupied states."""

    def __init__(self, model, iq, cutoff, shape, batch, program, scratch, xp, *, field_batch=1, final_batch=0,
                 gemm_batch=0, state_cache_mib=None):
        self.model, self.iq, self.xp = model, iq, xp
        require(state_cache_mib is None or (type(state_cache_mib) is int and state_cache_mib >= 0),
                'Invalid state cache size')
        self.shape = tuple(map(int, shape))
        self.batch = batch
        require(type(field_batch) is int and field_batch > 0, 'Invalid field batch')
        self.field_batch = field_batch
        require(type(final_batch) is int and final_batch >= 0, 'Invalid final-band batch')
        self.final_batch = final_batch
        require(type(gemm_batch) is int and gemm_batch >= 0, 'Invalid GEMM batch')
        self.gemm_batch = gemm_batch or batch
        require(0 <= iq < len(model.stars) and batch > 0 and len(self.shape) == 3 and min(self.shape) > 0,
                'Invalid momentum or grid')
        star = model.stars[iq]
        self.gamma = len(star.blocks) == 3
        self.keep = np.flatnonzero(star.norm2 <= cutoff)
        self.low = np.flatnonzero(star.norm2[self.keep] <= model.source_cutoff)
        require(np.array_equal(self.keep[self.low], star.keep), 'Target omits some original rows')
        norm = np.sqrt(star.norm2[self.keep])
        self.invg = np.divide(1., norm, out=np.zeros_like(norm), where=norm != 0.)
        self.idx = self.index(star.g[self.keep])
        self.zero = None
        if self.gamma:
            self.zero, = np.flatnonzero(norm == 0.)
        q = np.rint(star.q*model.mesh).astype(np.int64)
        self.dest, self.shift = translated(model.zone, model.mesh, q)
        self.weights = model.weights(program, self.dest, self.gamma, scratch)
        require(np.isfinite(self.weights).all(), 'Nonfinite integration weights')
        self.scale = -8*np.pi/model.volume

        def frame(k):
            l = self.dest[k]
            return model.ids[l], model.members[l].reversal

        order = sorted(range(len(model.zone)), key=frame)
        self.groups = [list(points) for _, points in groupby(order, key=frame)]

        self.cache = None
        if state_cache_mib is not None:
            self.cache = StateCache(model, self.final_batch or model.n, state_cache_mib, xp)
            # Keep groups, including the sign, unchanged for the tail audit.
            self.shared = [list(points) for _, points in groupby(order, key=lambda k: frame(k)[0])]

    def batches(self):
        """Visit the full star before evicting each final-band panel."""
        step = self.final_batch or self.model.n
        for points in (self.shared if self.cache is not None else self.groups):
            for first in range(self.model.skip, self.model.n, step):
                last = min(self.model.n, first+step)
                for k in points:
                    yield k, first, last

    def index(self, g):
        idx = indices(g, self.shape)
        require(len(np.unique(idx)) == len(idx), 'Aliased plane waves')
        return self.xp.asarray(idx)

    def optical(self, axis, k, g, initial, final, first):
        xp, m = self.xp, self.model
        kinetic = ((initial*xp.asarray(g@m.rec[:, axis])).conj()@final.T).conj()
        if m.velocity:
            kinetic += xp.asarray(m.correction(k, axis, host(xp, kinetic), first))
        e = m.energy[m.ids[k]]
        gap = xp.asarray(e[None, first:first+len(final)]-e[:m.occ, None])
        keep = m.optical_keep(gap, first)
        return xp.where(keep, kinetic/xp.where(keep, gap, 1.), 0.)

    def initial(self, rows, phase, index):
        """Cache one GEMM tile of initial states. FFT plans stay at --batch."""
        if len(rows) <= self.batch:
            return normalized_fft(rows*phase, index, self.shape, self.xp)
        tile = self.xp.empty((len(rows), *self.shape), dtype=self.xp.complex128)
        for start in range(0, len(rows), self.batch):
            sl = slice(start, start+self.batch)
            tile[sl] = normalized_fft(rows[sl]*phase, index, self.shape, self.xp)
        return tile

    def sources(self, left, pot, ib, pb, *, single=False):
        """Gather FFT products in field-major order, conjugated for the first GEMM."""
        xp = self.xp
        dtype = xp.complex64 if single else xp.complex128
        tile = None
        if len(left) > self.batch:
            tile = xp.empty((len(pot), len(left), len(pb)), dtype=dtype)
        for start in range(0, len(left), self.batch):
            sl = slice(start, start+self.batch)
            count = len(pot)*len(left[sl])
            source = (left[None, sl]*pot[:, None]).reshape((count, *self.shape))
            rhs = xp.fft.fftn(source, axes=(1, 2, 3)).reshape(count, -1)
            del source
            data = rhs[:, ib]*pb.conj()/prod(self.shape)
            del rhs
            data.imag *= -1.
            if tile is None:
                return data.astype(dtype, copy=False)
            tile[:, sl] = data.reshape(len(pot), -1, len(pb))
            del data
        return tile.reshape(-1, len(pb))

    def accumulate(self, total, output, left, ib, pb):
        """Keep the back projection packed until its inverse FFT tile is needed."""
        for start in range(0, len(left), self.batch):
            sl = slice(start, start+self.batch)
            data = (output[:, sl]*pb).reshape(-1, len(pb))
            right = normalized_fft(data, ib, self.shape, self.xp)
            del data
            right = right.reshape((len(total), *left[sl].shape))
            right *= left[sl].conj()
            total += right.sum(axis=1, dtype=self.xp.complex128)
            del right

    def apply(self, yz, axis):
        """Apply A and A* in double precision and check a floor on Re A."""
        return self._action(yz, axis, False)

    def trial_image(self, yz, axis):
        """Approximate GCR search images only. No floor or interval is returned."""
        xp = self.xp
        require(yz.ndim == 2 and yz.shape[0] == len(self.keep) and yz.shape[1] > 0
                and yz.dtype == xp.complex128, 'Bad GCR direction')
        # Preserve the scale of even tiny residuals through the two
        # complex64 products. A zero direction remains zero.
        magnitude = xp.max(xp.abs(yz), axis=0)
        scale = xp.where(magnitude > 0., magnitude, 1.)
        out = self._action(yz/scale, axis, True)*scale
        require(bool(xp.isfinite(out).all()), 'Nonfinite GCR trial image')
        return out

    def _action(self, yz, axis, mixed):
        """Columns 0:t use A and t:2t use A*. Only apply() checks positivity."""
        xp, m = self.xp, self.model
        require(yz.ndim == 2 and yz.shape[0] == len(self.keep) and yz.shape[1] > 0
                and yz.shape[1] % 2 == 0 and 0 <= axis < (3 if self.gamma else 1)
                and yz.dtype == xp.complex128 and bool(xp.isfinite(yz).all()), 'Bad trial columns or axis')
        nc = yz.shape[1]
        inv = xp.asarray(self.invg)
        pot = normalized_fft(yz.T*inv, self.idx, self.shape, xp)
        total = xp.zeros_like(pot)
        head = xp.zeros(nc, dtype=xp.complex128)
        loss = 0.
        previous, virtual, optical_frame = None, None, None
        cache = self.cache
        panel = previous_slot = None
        if cache is not None:
            cache.calls += 1
            cache.mixed += int(mixed)
        for k, first, last in self.batches():
            l = self.dest[k]
            i, j = m.ids[k], m.ids[l]
            member, target = m.members[k], m.members[l]
            key = (j, target.reversal, first)
            g, coeff = m.states[i]
            gv, other = m.states[j]
            if key != previous:
                del virtual, optical_frame
                # The optical operator and its velocity checks always use
                # the original coefficients, even for an approximate image.
                if cache is not None:
                    # In the shared traversal both signs of a virtual
                    # panel are consecutive. Drop the old one before
                    # allocating a different panel, even with no cache.
                    slot = ('final', j, first, last)
                    if slot != previous_slot:
                        panel = None
                    panel = cache.panel(slot, other[first:last], target.reversal,
                                        single=mixed and not self.gamma, previous=panel)
                    previous_slot = slot
                    optical_frame = panel[1] if mixed and self.gamma else None
                    virtual = panel[1].astype(xp.complex64, copy=False) if mixed else panel[1]
                elif mixed and self.gamma:
                    optical_frame = device_rows(other[first:last], target.reversal, xp)
                    virtual = optical_frame.astype(xp.complex64)
                else:
                    optical_frame = None
                    virtual = device_rows(other[first:last], target.reversal, xp, single=mixed)
                previous = key
            if cache is None:
                occ = device_rows(coeff[:m.occ], member.reversal, xp)
            else:
                occ = cache.panel(('initial', i, 0, m.occ), coeff[:m.occ], member.reversal)[1]
            a, pa = physical(member, g, m.den)
            b, pb = physical(target, gv, m.den)
            ia, ib = self.index(a), self.index(b-self.shift[k])
            pa, pb = xp.asarray(pa), xp.asarray(pb)
            w = self.scale*self.weights[first-m.skip:last-m.skip, :, k].T
            w *= 1.-m.prob[k, :m.occ, None]*m.prob[l, None, first:last]
            opt = None
            if self.gamma:
                opt = self.optical(axis, k, a, occ, optical_frame if mixed else virtual, first)
            if not mixed:
                loss += negative_cost(w, self.invg, opt, occ, virtual, xp)
            weight = xp.asarray(w)
            for start in range(0, m.occ, self.gemm_batch):
                sl = slice(start, min(start+self.gemm_batch, m.occ))
                left = self.initial(occ[sl], pa, ia)
                for col in range(0, nc, self.field_batch):
                    # Group fields before both large virtual-band GEMMs. An
                    # arbitrary tile can cross the primal/adjoint boundary.
                    stop = min(col+self.field_batch, nc)
                    group = slice(col, stop)
                    size = stop-col
                    rows = size*len(left)
                    src = self.sources(left, pot[group], ib, pb, single=mixed)
                    amp = (src@virtual.T).conj().reshape(size, len(left), -1)
                    del src
                    if mixed:
                        amp = amp.astype(xp.complex128)
                    if self.gamma:
                        amp += yz[self.zero, group, None, None]*opt[sl]
                    split = max(0, min(stop, nc//2)-col)
                    if split:
                        amp[:split] *= weight[sl]
                    if split < size:
                        amp[split:] *= weight[sl].conj()
                    if self.gamma:
                        head[group] += xp.sum(opt[sl].conj()*amp, axis=(1, 2), dtype=xp.complex128)
                    if mixed:
                        amp = amp.astype(xp.complex64)
                    projected = (amp.reshape(rows, -1)@virtual).reshape(size, len(left), -1)
                    del amp
                    self.accumulate(total[group], projected, left, ib, pb)
                    del projected
                del left
            del occ, opt, weight
        del virtual, optical_frame, panel, pot
        output = yz.copy()
        for col in range(nc):
            output[:, col] += xp.fft.fftn(total[col]).ravel()[self.idx]*inv/prod(self.shape)
        if self.gamma:
            output[self.zero, :] += head
        if mixed:
            return output
        require(0 <= loss < 1 and bool(xp.isfinite(output).all()),
                'Lost positivity or nonfinite dielectric action')
        return output, 1.-loss
