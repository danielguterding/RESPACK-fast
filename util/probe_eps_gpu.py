#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test a larger static dielectric sphere for a Wannier charge or neutral contrast.

Use one completed scan_bands.py checkpoint. Apply the larger dielectric
and its adjoint on one GPU or with NumPy. No inverse at the larger
cutoff is assembled. Report numerical residual intervals in eV.
"""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from math import fsum, prod
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

import calc_w4_gpu as w4
from calc_w4_gpu import clear, host, indices, require
from scan_bands import digest
from static_response import Model, Response


def read_density(path, count):
    """Load a single NumPy array in the full Wannier order. No implicit symmetrization."""
    with path.open('rb') as f:
        require(f.read(6) == b'\x93NUMPY', 'Need a single .npy density matrix')
        f.seek(0)
        data = np.load(f, allow_pickle=False)
        require(not f.read(1) and data.shape == (count, count) and data.dtype.kind in 'fiuc',
                'Wrong density size or type')
    c = np.array(data, dtype=np.complex128)
    require(np.isfinite(c).all() and np.array_equal(c, c.conj().T) and np.any(c != 0.),
            'Expected a finite nonzero Hermitian density matrix')
    return c


def mixture(f, c, size, xp):
    """Evaluate f(r)^* C f(r) and the overlap in contiguous grid tiles."""
    n = len(c)
    gram = xp.zeros((n, n), dtype=xp.complex128)
    real = xp.empty(size, dtype=xp.float64)
    coeff = xp.asarray(c)
    tile = max(1, (1 << 21)//n)
    for begin in range(0, size, tile):
        sl = slice(begin, min(size, begin+tile))
        y = f[:, sl]
        if isinstance(f, np.memmap):
            y = xp.asarray(np.ascontiguousarray(y))
        gram += y@y.conj().T
        real[sl] = xp.sum(y.conj()*(coeff@y), axis=0).real
        del y
    err = float(xp.max(abs(gram/size-xp.eye(n))))
    return real, err


def density(model, shape, orbital, contrast, xp, *, matrix=None, stream=False, scratch=None):
    """Fourier coefficients of one real diagonal, contrast or Hermitian product density."""
    if matrix is None:
        use = [orbital] if contrast is None else [orbital, contrast]
        require(all(type(i) is int and 1 <= i <= model.nw for i in use)
                and len(set(use)) == len(use), 'Supply distinct, one-based orbital numbers')
        c = np.ones((1, 1)) if contrast is None else np.diag([1., -1.])/np.sqrt(2.)
    else:
        active = np.flatnonzero(np.any(matrix != 0., axis=1))
        use = active+1
        c = matrix[np.ix_(active, active)]
    charge = fsum(float(a) for a in c.diagonal().real)
    norm = float(np.sum(abs(c)))
    require(0 < norm < np.inf and np.isfinite(charge*charge), 'Invalid coefficient scale')
    with ExitStack() as stack:
        disk = stack.enter_context(tempfile.TemporaryFile(dir=scratch)) if stream else None
        f, _ = w4.orbitals(model.path/'dir-wan/dat.wan', model.stars, model.mesh, shape,
                           ','.join(map(str, use)), xp, stream=disk, scratch=scratch)
        if matrix is not None or stream:
            real, err = mixture(f, c, prod(shape), xp)
        else:
            err = float(xp.max(abs((f@f.conj().T)/prod(shape)-xp.eye(len(use)))))
            real = xp.abs(f[0])**2
            if contrast is not None:
                real -= xp.abs(f[1])**2
                real /= np.sqrt(2.)
        del f
    require(err < 1.e-7, 'Bad external orbital normalization')
    rho = xp.fft.fftn(real.reshape(shape)).ravel()/prod(shape)
    require(abs(complex(rho[0].item())-charge) < 2.e-7*norm, 'Wrong charge')
    return host(xp, rho), err, charge


def fields(model, iq, op, rho, shape, charge):
    """External column per star arm. The spherical head is a separate measurement."""
    star = model.stars[iq]
    pref = w4.EV*4*np.pi/(model.volume*len(model.zone))
    scale = np.divide(1., np.sqrt(star.norm2), out=np.zeros_like(star.norm2), where=star.norm2 != 0.)
    bare, columns, factors = 0., [], []
    for m in star.members:
        h = m.k+model.mesh*m.reversal*m.positive(star.g)
        f = rho[indices(-h, shape)]*scale
        bare += pref*float(np.vdot(f, f).real)
        v = (f[op.keep]*m.phase(star.g[op.keep], model.den))
        columns.append(v.conj() if m.reversal == 1 else v)
        factors.append(pref)
    if op.gamma and charge:
        head = charge**2*w4.EV*(2/np.pi)*(6*np.pi**2/(model.volume*len(model.zone)))**(1/3)
        v = np.zeros(len(op.keep), complex)
        v[op.zero] = 1.
        bare += head
        columns.append(v)
        factors.append(head)
    return bare, np.column_stack(columns), np.array(factors)/len(star.blocks)


def apply_inverse(rhs, low, matrix, parts, xp):
    """Block diagonal trial correction. Use the adjoint on the second half."""
    t = rhs.shape[1]//2
    out = rhs.copy()
    src = rhs[low]
    if matrix is None:
        out[low, :t] = 0.
        for first, a in parts():
            stop = first+a.shape[1]
            out[low, :t] += a@src[first:stop, :t]
            out[low[first:stop], t:] = (a.T@src[:, t:].conj()).conj()
    else:
        out[low, :t] = matrix@src[:, :t]
        out[low, t:] = (matrix.T@src[:, t:].conj()).conj()
    return out


def forms(x, yz, ayaz, floor, xp):
    """Real part of x*(A^-1-I)x, with radius for any trial and Re A >= floor I."""
    t = x.shape[1]
    require(0 < floor <= 1 and yz.shape == ayaz.shape == (len(x), 2*t), 'Bad columns')
    y, z = yz[:, :t], yz[:, t:]
    residual = xp.hstack((x, x))-ayaz
    r, s = residual[:, :t], residual[:, t:]
    center = xp.sum(x.conj()*(y-x)+z.conj()*r+s.conj()*r/(2*floor), axis=0)
    rn, sn = (xp.linalg.norm(a, axis=0) for a in (r, s))
    stats = host(xp, xp.stack((center.real, rn*sn/(2*floor), rn, sn)))
    require(np.isfinite(stats).all(), 'Nonfinite contraction or residual')
    return stats, residual


def dot(x, y, xp):
    return xp.sum(x.conj()*y, axis=0)


def gcr_update(yz, residual, history, raw, apply, precondition, xp):
    """One GCR correction per column, with independent primal and adjoint coefficients.

    The stored pairs are (p, A p) with orthonormal images for the
    corresponding operator. If the preceding step reduced the norm by
    less than a factor of two, include the raw residual this time.
    """
    before = xp.linalg.norm(residual, axis=0)
    if bool(raw.any()):
        # Restart before a fallback. In exact arithmetic a nonzero raw
        # image now survives even the relative dependence test below.
        history.clear()
        if bool(raw.all()):
            direction = residual.copy()
        else:
            direction = xp.where(raw[None, :], residual, precondition(residual))
    else:
        direction = precondition(residual)
    image = apply(direction)
    scale = xp.linalg.norm(image, axis=0)
    for _ in range(2):
        for d, v in history:
            c = dot(v, image, xp)
            image -= v*c
            direction -= d*c
    size = xp.linalg.norm(image, axis=0)
    # A nearly dependent column is set aside. The fresh residual at a
    # restart or an unpreconditioned next step can recover that column.
    usable = size > (64*np.finfo(float).eps)*scale
    factor = usable/xp.where(usable, size, 1.)
    image *= factor
    direction *= factor
    c = dot(image, residual, xp)
    yz += direction*c
    residual -= image*c
    history.append((direction, image))
    after = xp.linalg.norm(residual, axis=0)
    require(bool((xp.isfinite(scale) & xp.isfinite(size) & xp.isfinite(after)).all()),
            'Nonfinite GCR update')
    return after > .5*before


class GCRImages:
    """Optional approximate inner images, guarded by exact outer refreshes."""

    def __init__(self, action, trial, xp):
        self.action, self.trial, self.xp = action, trial, xp
        self.requested = trial is not None
        self.count, self.previous, self.fallback = 0, None, None

    def begin(self, residual):
        """Start a block. Switch permanently to the ordinary method on slow progress."""
        if self.trial is None:
            return
        size = float(self.xp.linalg.norm(residual))
        require(np.isfinite(size), 'Invalid fresh residual')
        if self.previous is not None and size > .5*self.previous:
            self.trial = None
            self.fallback = self.count
        self.previous = size

    def __call__(self, direction):
        if self.trial is None:
            return self.action(direction)[0]
        self.count += 1
        return self.trial(direction)

    def report(self):
        if self.requested:
            return dict(gcr_single_images=self.count, gcr_double_after=self.fallback)
        return {}


def gcr_block(yz, residual, raw, apply, precondition, count, factors, floor, goal, xp):
    """A bounded history, terminated early only to request a fresh evaluation."""
    history, counts = [], []
    t = yz.shape[1]//2
    for _ in range(count):
        counts.append(int(raw.sum()))
        raw = gcr_update(yz, residual, history, raw, apply, precondition, xp)
        rn = host(xp, xp.linalg.norm(residual, axis=0))
        if float(factors@(rn[:t]*rn[t:]))/(2*floor) <= goal:
            break
    return raw, counts


def refine(x, yz, action, update, initial, factors, steps, goal, gcr, xp, label, observe=None, *, trial_image=None):
    """Refine a pair of trial solutions. The initial action is shared by the two spheres."""
    t = x.shape[1]
    mid, best = np.zeros(t), np.full(t, np.inf)
    trace, raw_counts = [], []
    images = GCRImages(action, trial_image, xp)
    raw = xp.zeros(2*t, dtype=bool)
    step = 0
    while True:
        # Only a new application to the actual trials enters an interval.
        # Neither an extrapolated nor a recursively updated residual suffices.
        ayaz, floor = initial if step == 0 else action(yz)
        stats, residual = forms(x, yz, ayaz, floor, xp)
        center, radius, rn, sn = stats
        # Keep the best disk for each field separately. Avoid intersecting
        # nearly coincident numerical intervals of sub-roundoff width.
        improve = radius < best
        mid[improve], best[improve] = center[improve], radius[improve]
        trace.append(dict(step=step, floor=floor, center=center.tolist(), radius=radius.tolist(),
                          primal_norm=rn.tolist(), adjoint_norm=sn.tolist()))
        # Accumulate radii independently of their centers to avoid cancellation.
        half = float(factors@best)
        if label:
            print(f'{label} step={step} half-width={1000*half:.6g} meV', flush=True)
        if step == steps or half <= goal:
            if observe is not None:
                observe(yz, ayaz, floor)
            break
        if gcr:
            images.begin(residual)
            raw, counts = gcr_block(yz, residual, raw, images, update,
                                    min(gcr, steps-step), factors, floor, goal, xp)
            raw_counts.extend(counts)
            step += len(counts)
        else:
            yz += update(residual)
            step += 1
    return dict(**images.report(), trace=trace, gcr_raw_columns=raw_counts, best_half_width_eV=half,
                interval_correction_eV=[float(factors@mid)-half, float(factors@mid)+half])


def sweep_points(source, target, interior):
    """Include both endpoints and require strictly ordered intermediate cutoffs."""
    cuts = np.asarray([source, *interior, target], dtype=float)
    require(cuts.ndim == 1 and np.isfinite(cuts).all() and cuts[0] > 0. and np.all(np.diff(cuts) > 0.),
            'Sweep cutoffs must lie strictly between the source and target in increasing order')
    return cuts


def sweep_block(cuts, energy, x, yz, ayaz, floor, factors, xp):
    """Restrict the first products to every intermediate sphere.

    Accumulate the three sufficient statistics for each column. Keep
    only a single column's worth of high-frequency data on the host.
    """
    t = x.shape[1]
    require(0 < floor <= 1 and yz.shape == ayaz.shape == (len(x), 2*t)
            and factors.shape == (t,) and np.all(factors > 0.) and np.isfinite(factors).all()
            and energy.shape == (len(x),) and np.all((energy >= 0.) & (energy <= cuts[-1])),
            'Bad sweep inputs')
    low = np.flatnonzero(energy <= cuts[0])
    high = np.flatnonzero(energy > cuts[0])
    require(len(low) > 0 and not bool(xp.any(yz[xp.asarray(high)] != 0.)),
            'Cutoff sweep needs trials supported in the source sphere')
    high = high[np.argsort(energy[high], kind='stable')]
    # Include an entire group of equal squared momenta at once.
    stops = np.r_[0, np.flatnonzero(np.diff(energy[high]) > 0.)+1, len(high)] if len(high) else np.array([0])
    levels = np.r_[cuts[0], energy[high[stops[1:]-1]]]
    steps = np.searchsorted(levels, cuts, side='right')-1
    ends = np.zeros((len(levels), 2))
    for j in range(t):
        v = x[:, j]
        r, s = v-ayaz[:, j], v-ayaz[:, j+t]
        c = v.conj()*(yz[:, j]-v)+yz[:, j+t].conj()*r+s.conj()*r/(2*floor)
        terms = host(xp, xp.stack((c.real, xp.abs(r)**2, xp.abs(s)**2)))
        total = np.empty((3, len(high)+1))
        total[:, 0] = 0.
        np.cumsum(terms[:, high], axis=1, out=total[:, 1:])
        center, rr, ss = total[:, stops]+np.sum(terms[:, low], axis=1)[:, None]
        radius = np.sqrt(rr)*np.sqrt(ss)/(2*floor)
        ends[:, 0] += factors[j]*(center-radius)
        ends[:, 1] += factors[j]*(center+radius)
    require(np.isfinite(ends).all() and np.all(ends[:, 0] <= ends[:, 1]), 'Invalid sweep limits')
    ranges, locations = [], []
    for i, (start, stop) in enumerate(zip(steps, steps[1:])):
        block = ends[start:stop+1]
        a, b = block[:, 0].argmin(), block[:, 1].argmax()
        ranges.append([float(block[a, 0]), float(block[b, 1])])
        locations.append(np.maximum(cuts[i], levels[start+np.array([a, b])]).tolist())
    return dict(orders=(len(low)+stops[steps]).tolist(), distinct_orders=len(levels),
                point_correction_eV=ends[steps].tolist(), range_correction_eV=ranges,
                range_extrema_Ry=locations)


def combine_sweeps(cuts, blocks, bare, source_lo, source_hi):
    """Sum point intervals and bounds valid throughout each closed range."""
    points = np.full((len(cuts), 2), float(bare))
    ranges = np.full((len(cuts)-1, 2), float(bare))
    for b in blocks:
        for row in b['directions']:
            data = row['sweep']
            points += data['point_correction_eV']
            ranges += data['range_correction_eV']
    require(np.isfinite(points).all() and np.isfinite(ranges).all(), 'Nonfinite cutoff sweep')
    old = np.array([source_hi, source_lo])
    return dict(cutoffs_Ry=cuts.tolist(), point_eV=points.tolist(), range_eV=ranges.tolist(),
                point_change_eV=(points-old).tolist(), range_change_eV=(ranges-old).tolist())


def solve(op, axis, x, factors, steps, goal, check, columns, xp, gcr=0, cuts=None, tail=None, *, gcr_single=False):
    star = op.model.stars[op.iq]
    src = replace(star, blocks=[star.blocks[axis]])
    source_hash = digest(src.blocks[0])
    low = xp.asarray(op.low)
    compact = xp.arange(len(low))
    matrix = None if columns else w4.inverse(src, xp)

    def update(rhs, indices=low):
        return apply_inverse(rhs, indices, matrix, lambda: w4.inverse_panels(src, columns, xp), xp)

    def restricted(p, mixed=False):
        full = xp.zeros((len(x), p.shape[1]), dtype=xp.complex128)
        full[low] = p
        if mixed:
            return op.trial_image(full, axis)[low]
        out, a = op.apply(full, axis)
        return out[low], a

    t = x.shape[1]
    x = xp.asarray(x)
    rhs = xp.zeros((len(x), 2*t), dtype=xp.complex128)
    rhs[low] = xp.hstack((x[low], x[low]))
    yz = update(rhs)
    ayaz, floor = op.apply(yz, axis)
    norm = xp.linalg.norm(rhs[low], axis=0)
    rel = xp.linalg.norm(rhs[low]-ayaz[low], axis=0)/xp.maximum(norm, 1.e-14)
    error = float(rel.max())
    require(error <= check, f'Small-sphere reconstruction error {error:.6g} exceeds {check:.6g}')
    del rhs
    base = host(xp, dot(x[low], yz[low, :t]-x[low], xp)).real

    extra = {}
    if cuts is not None:
        extra['sweep'] = sweep_block(cuts, star.norm2[op.keep], x, yz, ayaz, floor, factors, xp)

    # At step zero the trials vanish outside the original sphere.
    # Restriction recovers the small-sphere operator on these columns.
    label = f'q={op.iq+1} direction={axis+1}'
    def measure(v, av, a):
        extra['band_tail'] = tail.evaluate(op, axis, x, v, av, a, factors)

    shared = op.model.spec is not None and np.array_equal(op.low, np.arange(len(x)))
    if shared:
        # Same source and target operator. One refinement supplies both intervals.
        remaining = .5*goal
    else:
        small = refine(x[low], yz[low], restricted, lambda p: update(p, compact), (ayaz[low], floor),
                       factors, steps if gcr else 0, .5*goal, gcr, xp, label+' source' if gcr else '',
                       trial_image=(lambda p: restricted(p, True)) if gcr_single else None)
        remaining = max(0., goal-small['best_half_width_eV'])
    large = refine(x, yz, lambda p: op.apply(p, axis), update, (ayaz, floor), factors, steps,
                   remaining, gcr, xp, label+' target', observe=measure if tail is not None else None,
                   trial_image=(lambda p: op.trial_image(p, axis)) if gcr_single else None)
    if shared:
        small = large
        passes = len(large['trace'])+len(large['gcr_raw_columns'])
        extra['shared_refinement'] = True
    else:
        passes = sum(len(d['trace'])+len(d['gcr_raw_columns']) for d in (small, large))-1
    if gcr_single:
        extra.update(source_gcr_single_images=small['gcr_single_images'],
                     source_gcr_double_after=small['gcr_double_after'])
    require(source_hash == digest(src.blocks[0]), 'Small inverse changed during iteration')
    return dict(direction=axis+1, inverse_sha256=source_hash, initial_relative_residual=error,
                scale_eV=factors.tolist(), operator_passes=passes, **extra, **large,
                source_correction_eV=float(factors@base), source_trace=small['trace'],
                source_gcr_raw_columns=small['gcr_raw_columns'],
                source_half_width_eV=small['best_half_width_eV'],
                source_interval_correction_eV=small['interval_correction_eV'])


def run(root, mesh, cutoff, program, *, orbital=None, contrast=None, q=None, iterations=3,
        density_matrix=None, stream_orbitals=False,
        goal_meV=.01, source_tolerance=1.e-5, batch=16, field_batch=1, final_batch=0, gemm_batch=0, scratch=None, velocity=None,
        dielectric_columns=0, gcr=0, sweep=None, all_products=False, extend_density=False, xp=np,
        tail_edge_ry=None, tail_audit=None, tail_qe=None, tail_steps=0, tail_variance=False,
        operator_spec=None, tail_geometry=False, tail_batch=0, tail_single=False, gcr_single=False,
        state_cache_mib=None):
    tic = time.perf_counter()
    require(density_matrix is None or (orbital is None and contrast is None),
            'Choose orbital labels or a density matrix')
    model = Model(root, mesh, velocity, operator_spec=operator_spec)
    support = None
    if all_products:
        from product_support import Support
        require(cutoff is None and sweep is None, 'All products cannot be combined with a cutoff or sweep')
        support = Support(model)
    else:
        require(not extend_density and cutoff is not None and model.source_cutoff <= cutoff <= model.maximum,
                'Invalid target cutoff or density extension without --all-products')
    require(type(iterations) is int and 0 <= iterations
            and 0 <= goal_meV < np.inf and 0 <= source_tolerance < np.inf
            and type(batch) is int and batch > 0 and type(field_batch) is int and field_batch > 0
            and type(gemm_batch) is int and gemm_batch >= 0
            and type(final_batch) is int and final_batch >= 0
            and dielectric_columns >= 0 and type(gcr) is int and gcr >= 0,
            'Invalid cutoff, iteration or memory parameters')
    require(isinstance(gcr_single, bool) and (not gcr_single or (iterations > 0 and gcr > 0)),
            'Use --gcr-single with positive --gcr and --iterations')
    cuts = None if sweep is None else sweep_points(model.source_cutoff, cutoff, sweep)
    ids = list(range(len(model.stars))) if q is None else [q-1]
    require(0 <= ids[0] < len(model.stars), 'Invalid one-based irreducible point')
    tail = None
    if tail_edge_ry is not None or tail_audit is not None:
        from band_tail import BandTail
        tail = BandTail(model, ids, tail_edge_ry, tail_audit, tail_qe, tail_steps, tail_variance, tail_geometry,
                        batch=tail_batch, single=tail_single)
    else:
        require(tail_qe is None and not tail_steps and not tail_variance and not tail_geometry
                and not tail_batch and not tail_single,
                'Use tail options with --tail-edge-ry or --tail-audit')
    target = goal_meV*.001/sum(len(model.stars[i].blocks) for i in ids)
    if support is None:
        shape, _ = w4.fft_layout(model.stars, model.mesh)
        grid = tuple(int(a//b) for a, b in zip(shape, model.mesh))
    else:
        shape, grid = support.shape, support.grid
    command = Path(program).resolve(strict=True)
    identity = digest(command)
    print(f'Product grid {shape}, transition grid {grid}, {model.n} bands', flush=True)
    matrix = matrix_hash = None
    if density_matrix is not None:
        density_matrix = Path(density_matrix)
        matrix_hash = digest(density_matrix)
        matrix = read_density(density_matrix, model.nw)
    elif orbital is None:
        orbital = 1
    rho, error, charge = density(model, shape, orbital, contrast, xp, matrix=matrix,
                                 stream=stream_orbitals, scratch=scratch)
    clear(xp)
    blocks = []
    total = np.zeros(6)
    source_half_meV = half_meV = 0.
    for iq in ids:
        star = model.stars[iq]
        view = model if support is None else support.extend(model, iq)
        op = Response(view, iq, cutoff if support is None else np.inf, grid, batch, command, scratch, xp,
                      field_batch=field_batch, final_batch=final_batch, gemm_batch=gemm_batch,
                      state_cache_mib=state_cache_mib)
        meta = {}
        if support is None:
            bare, x, scales = fields(model, iq, op, rho, shape, charge)
        else:
            bare, x, scales, added = support.fields(op, rho, charge, len(star.g), extend_density)
            meta = dict(wave_order=len(star.g), additional_bare_eV=added)
            if extend_density:
                total[-2:] += added
        directions = []
        total += bare
        for axis in range(len(star.blocks)):
            row = solve(op, axis, x, scales, iterations, target, source_tolerance, dielectric_columns,
                        xp, gcr, cuts, tail, gcr_single=gcr_single)
            directions.append(row)
            half_meV += 1000*row['best_half_width_eV']
            source_half_meV += 1000*row['source_half_width_eV']
            total[1:] += [row['source_correction_eV'], *row['source_interval_correction_eV'],
                          *row['interval_correction_eV']]
            clear(xp)
        if op.cache is not None:
            meta['state_cache'] = op.cache.report()
        blocks.append(dict(q=iq+1, members=len(star.members), source_order=len(op.low),
                           order=len(op.keep), bare_eV=bare, directions=directions, **meta))
        del op, x, view
    if density_matrix is not None:
        require(matrix_hash == digest(density_matrix), 'Density matrix changed during probe')
    require(model.verify() == model.fingerprints and digest(command) == identity, 'Inputs changed during probe')
    bare, old, old_lo, old_hi, lo, hi = map(float, total)
    require(np.isfinite(total).all() and old_lo <= old_hi and lo <= hi, 'Invalid total')
    change_half_meV = source_half_meV+half_meV
    extra = {}
    if gcr_single:
        extra['gcr_single'] = True
    if cuts is not None:
        extra['sweep'] = combine_sweeps(cuts, blocks, bare, old_lo, old_hi)
    if support is not None:
        added = fsum(b['additional_bare_eV'] for b in blocks)
        extra.update(product_support=support.report(), extend_density=extend_density,
                     product_support_sha256=digest(Path(__file__).with_name('product_support.py')),
                     additional_bare_eV=added, target_bare_eV=bare+(added if extend_density else 0.))
    if tail is not None:
        extra['band_tail'] = tail.report(blocks, bare+(added if extend_density else 0.), old_lo, old_hi)
    return dict(**model.operator_report(), **extra, scope='Numerical residual estimate for the larger static band-cRPA dielectric at fixed spectrum',
                complete=q is None, mesh=model.mesh.tolist(), grid=list(grid), backend=xp.__name__,
                source_sha256=model.fingerprints, weights_sha256=identity,
                probe_sha256=digest(Path(__file__)), action_sha256=digest(Path(__file__).with_name('static_response.py')),
                batch=batch, field_batch=field_batch, final_batch=final_batch, gemm_batch=gemm_batch,
                gcr_restart=gcr, max_updates=iterations, dielectric_columns=dielectric_columns,
                bands=model.n, occupied=model.occ, source_Ry=model.source_cutoff,
                target_Ry=float(cutoff) if support is None else None,
                density_matrix_sha256=matrix_hash, charge=charge, streamed_orbitals=stream_orbitals,
                orbital=orbital, contrast=contrast, external_overlap_error=error, blocks=blocks,
                bare_eV=bare, source_eV=old, source_interval_eV=[old_lo, old_hi], interval_eV=[lo, hi],
                change_eV=[lo-old_hi, hi-old_lo], change_vs_saved_eV=[lo-old, hi-old],
                source_half_width_meV=source_half_meV, half_width_meV=half_meV,
                change_half_width_meV=change_half_meV, goal_meV=goal_meV,
                goal_reached=bool(change_half_meV <= goal_meV), seconds=time.perf_counter()-tic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Completed scan or trial directory with --operator-spec')
    parser.add_argument('output', type=Path, help='New JSON report')
    parser.add_argument('--operator-spec', type=Path,
                        help='Specify the target operator in JSON and use dir-eps for trial inverses')
    parser.add_argument('--mesh', nargs=3, type=int, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--cutoff', type=float, help='Larger dielectric cutoff in Ry')
    target.add_argument('--all-products', action='store_true', help='Include all transition product components')
    parser.add_argument('--extend-density', action='store_true',
                        help='Also include all external charge components at the all-product endpoint')
    parser.add_argument('--sweep', nargs='*', type=float, metavar='RY',
                        help='Also bound every intermediate cutoff. Optionally split the range at given points')
    parser.add_argument('--orbital', type=int, help='One-based Wannier orbital (default 1)')
    parser.add_argument('--density-matrix', type=Path, help='Hermitian coefficients in full Wannier order (.npy)')
    parser.add_argument('--stream-orbitals', action='store_true', help='Keep supercell orbitals on scratch')
    parser.add_argument('--contrast', type=int, help='Subtract this orbital density and divide by sqrt(2)')
    parser.add_argument('--q', type=int, help='One irreducible point only, numbered from one')
    parser.add_argument('--iterations', type=int, default=3, help='Maximum updates after the initial probe')
    parser.add_argument('--gcr', type=int, default=0, metavar='N',
                        help='Use generalized conjugate residual with restart after N updates')
    parser.add_argument('--gcr-single', action='store_true',
                        help='Use complex64 projections for GCR proposals and double-precision residuals')
    parser.add_argument('--goal-mev', type=float, default=.01, help='Numerical half-width target for the change in meV')
    parser.add_argument('--source-tolerance', type=float, default=1.e-5, help='Small inverse residual test')
    parser.add_argument('--batch', type=int, default=16, help='Initial bands per FFT batch')
    parser.add_argument('--field-batch', type=int, default=1, help='Fields per transition projection and FFT tile')
    parser.add_argument('--state-cache-mib', type=int,
                        help='Reuse virtual panels for time reversal and retain up to this many MiB across actions')
    parser.add_argument('--gemm-batch', type=int, default=0,
                        help='Initial bands per pair of matrix products, 0 to use --batch')
    parser.add_argument('--final-batch', type=int, default=0, help='Maximum final bands on device, 0 for all')
    parser.add_argument('--dielectric-columns', type=int, default=0, help='Stream the small inverse in panels')
    parser.add_argument('--weights', default='calc_chiqw_weights', help='Path or program name of the weight helper')
    tail = parser.add_mutually_exclusive_group()
    tail.add_argument('--tail-edge-ry', type=float, help='Assumed absolute lower energy for all omitted bands in Ry')
    tail.add_argument('--tail-audit', type=Path, nargs='+', metavar='POINT',
                      help='Use qe_band_count.py point folders to verify energy floors')
    parser.add_argument('--tail-steps', type=int, default=0,
                        help='Use N trial steps for a shifted QE inverse moment, requires --tail-audit')
    parser.add_argument('--tail-batch', type=int, default=0,
                        help='Source rows per shifted solve or residual, 0 uses --batch. FFTs stay tiled.')
    parser.add_argument('--tail-single', action='store_true',
                        help='Use complex64 for the CG proposals only, recheck every residual in complex128')
    parser.add_argument('--tail-variance', action='store_true',
                        help='Reuse shifted residuals at each quadrature node, requires --tail-steps')
    parser.add_argument('--tail-geometry', action='store_true',
                        help='Use tetrahedron neighbors and clipped occupations in the omitted-band bounds')
    parser.add_argument('--tail-qe', type=Path, help='qe_nc_beta export for a tail audit or nonlocal velocity')
    parser.add_argument('--velocity', type=Path, help='External velocity table for the specified or saved operator')
    parser.add_argument('--scratch', type=Path, help='Temporary weight and orbital storage')
    parser.add_argument('--numpy', action='store_true', help='Use the NumPy reference backend')
    args = parser.parse_args()
    require(not args.output.exists(), 'Choose a new report path')
    program = shutil.which(args.weights)
    require(program, 'Build calc_chiqw_weights and use --weights or put it on PATH')
    if args.numpy:
        xp = np
    else:
        import cupy as xp
    doc = run(args.source, args.mesh, args.cutoff, program, orbital=args.orbital, contrast=args.contrast,
              density_matrix=args.density_matrix, stream_orbitals=args.stream_orbitals,
              q=args.q, iterations=args.iterations, goal_meV=args.goal_mev, source_tolerance=args.source_tolerance,
              batch=args.batch, field_batch=args.field_batch, final_batch=args.final_batch,
              gemm_batch=args.gemm_batch, state_cache_mib=args.state_cache_mib,
              scratch=args.scratch, velocity=args.velocity, operator_spec=args.operator_spec,
              dielectric_columns=args.dielectric_columns, gcr=args.gcr, sweep=args.sweep,
              all_products=args.all_products, extend_density=args.extend_density, xp=xp,
              tail_edge_ry=args.tail_edge_ry, tail_audit=args.tail_audit, tail_qe=args.tail_qe,
              tail_steps=args.tail_steps, tail_variance=args.tail_variance, tail_geometry=args.tail_geometry,
              tail_batch=args.tail_batch, tail_single=args.tail_single, gcr_single=args.gcr_single)
    text = json.dumps(doc, indent=2, allow_nan=False)
    with args.output.open('x') as out:
        out.write(text+'\n')
    label = 'All stars' if doc['complete'] else 'Partial star contribution'
    print(label, 'saved trial' if args.operator_spec else 'saved source', doc['source_eV'], 'eV, residual interval', doc['interval_eV'], 'eV')
    print('Change between cutoffs', doc['change_eV'], 'eV')
    if 'band_tail' in doc:
        data = doc['band_tail']
        print(label, 'including empty-band tail', data['interval_eV'], 'eV, edge', data['evidence'])
    if args.sweep is not None:
        data = doc['sweep']
        for left, right, span in zip(data['cutoffs_Ry'], data['cutoffs_Ry'][1:], data['range_change_eV']):
            print(f'Every cutoff from {left:g} to {right:g} Ry, change from source {span} eV')
    if not doc['goal_reached']:
        print('Numerical width target missed. Report retained.', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
