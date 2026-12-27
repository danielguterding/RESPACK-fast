#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare matrix-free charge intervals to independent dense calc_chiqw calculations."""
import argparse
from dataclasses import replace
from itertools import permutations
import os
from pathlib import Path
import shlex
import struct
import tempfile

import numpy as np

from test_chiqw_bands import fixture, record, scan, w4
from test_chiqw_velocity import write_table
from test_screening_chain import wannier
import probe_eps_gpu as probe
from static_response import Model, Response, negative_cost, translated


def fractional(path, denominator=3):
    """Replace identity-only stars by permutations about a displaced origin."""
    wave = path/'dir-wfn'
    points = np.rint(3*np.loadtxt(wave/'dat.sample-k', skiprows=1)).astype(int)
    # Choose one representative for each orbit under permutations and reversal.
    ops = []
    center = np.array([0, 1, 2])
    for p in permutations(range(3)):
        rot = np.eye(3, dtype=int)[list(p)]
        ops.append(np.r_[rot.T.ravel(), (center-rot@center) % denominator])
    seen, keep = set(), []
    for i, point in enumerate(points):
        key = min(tuple(sorted(sign*point)) for sign in (-1, 1))
        if key not in seen:
            seen.add(key)
            keep.append(i)
    assert len(keep) == 6 and keep[0] == 0
    data = []
    with (wave/'dat.wfn').open('rb') as f, (wave/'dat.kg').open() as indices:
        assert f.read(12) == struct.pack('<iii', 4, 1, 4)
        for i in range(len(points)):
            n = int(indices.readline())
            g = np.loadtxt(indices, dtype=int, max_rows=n)
            x = np.stack([np.concatenate(list(w4.chunks(f, n))) for _ in range(10)])
            if i in keep:
                data.append((g, x))
    np.savetxt(wave/'dat.sample-k', points[keep]/3., header=str(len(keep)), comments='')
    e = np.loadtxt(wave/'dat.eigenvalue', skiprows=1).reshape(-1, 10)
    np.savetxt(wave/'dat.eigenvalue', e[keep].ravel(), header='10', comments='')
    np.savetxt(wave/'dat.nkm', [len(g) for g, _ in data], fmt='%d')
    with (wave/'dat.symmetry').open('w') as f:
        f.write(f'{len(ops)}\n{denominator}\n')
        for op in ops:
            f.write(' '.join(map(str, op[:9]))+'\n'+' '.join(map(str, op[9:]))+'\n')
    groups = w4.expand(points[keep]/3., np.array([3]*3), np.array(ops), np.eye(3))
    with (wave/'dat.wfn').open('wb') as f, (wave/'dat.kg').open('w') as indices, \
            (path/'dir-wan/dat.wan').open('wb') as wan:
        record(f, struct.pack('<i', 1))
        record(wan, struct.pack('<i', 3))
        for (g, x), group in zip(data, groups):
            # Also check a non-sorted dat.wfn / dat.kg order.
            indices.write(str(len(g))+'\n')
            np.savetxt(indices, g[::-1], fmt='%d')
            for band in x:
                record(f, band[::-1].astype('<c16').tobytes())
            orbitals = np.stack([x[2], .6*x[3]+.8*x[4], x[5]])
            for member in group:
                y = orbitals*member.phase(g, denominator)
                if member.reversal == -1:
                    y = y.conj()
                record(wan, y[:, w4.sorted_rows(member.positive(g))].astype('<c16').tobytes())


def check_forms():
    rng = np.random.default_rng(433)

    def z(*size):
        return rng.normal(size=size)+1j*rng.normal(size=size)

    for _ in range(20):
        u, v = z(14, 14), z(14, 14)
        a = .45*np.eye(14)+u@u.conj().T+(v-v.conj().T)
        x, y = z(14, 4), z(14, 8)
        out = np.hstack((a@y[:, :4], a.conj().T@y[:, 4:]))
        values, _ = probe.forms(x, y, out, .45, np)
        exact = np.sum(x.conj()*(np.linalg.solve(a, x)-x), axis=0).real
        assert np.all(abs(exact-values[0]) <= values[1]+1.e-12)
    loss = negative_cost(np.array([[.2, -.1j], [-.03, .4]]), np.array([0., .5]),
                         np.eye(2)[::-1], np.eye(2), np.eye(2), np)
    assert abs(loss-.03*1.25) < 1.e-14
    mesh = np.array([4, 3, 5])
    zone = np.indices(mesh).reshape(3, -1).T-(mesh-1)//2
    for q in zone:
        j, shift = translated(zone, mesh, q)
        assert np.array_equal(zone+q, zone[j]+shift*mesh)
    print('Rectangular wrap, nonnormal residuals and negative weights passed')


def check_sweep(xp):
    """Check all intermediate principal compressions of nonnormal matrices."""
    rng = np.random.default_rng(625)

    def z(*size):
        return rng.normal(size=size)+1j*rng.normal(size=size)

    for _ in range(18):
        t = 3
        energy = rng.permutation(np.array([0., .1, .2, .5, .5, .9, 1., 1., 1., 1.6, 2., 2.]))
        cuts = probe.sweep_points(.2, 2., [.5, .7, .8, 1., 1.9])
        n = len(energy)
        u, v = z(n, n), z(n, n)
        a = .45*np.eye(n)+u@u.conj().T+(v-v.conj().T)
        x, y = z(n, t), z(n, 2*t)
        y[energy > cuts[0]] = 0.
        f = rng.uniform(.25, 2., t)
        out = np.hstack((a@y[:, :t], a.conj().T@y[:, t:]))
        m = probe.sweep_block(cuts, energy, xp.asarray(x), xp.asarray(y), xp.asarray(out), .45, f, xp)
        assert m['orders'] == [3, 5, 5, 5, 9, 10, 12] and m['distinct_orders'] == 6

        def trial(cut):
            sel = energy <= cut
            stats, _ = probe.forms(x[sel], y[sel], out[sel], .45, np)
            ends = (stats[0]@f)+np.array([-1., 1.])*(stats[1]@f)
            delta = np.linalg.solve(a[sel][:, sel], x[sel])-x[sel]
            exact = np.sum(x[sel].conj()*delta, axis=0).real@f
            assert ends[0]-1.e-11 <= exact <= ends[1]+1.e-11
            return ends

        np.testing.assert_allclose([trial(c) for c in cuts], m['point_correction_eV'], rtol=2.e-13, atol=1.e-11)
        for i, (left, right) in enumerate(zip(cuts, cuts[1:])):
            values = np.stack([trial(c) for c in np.r_[left, energy[(energy > left) & (energy <= right)]]])
            lo, hi = m['range_correction_eV'][i]
            np.testing.assert_allclose([lo, hi], [values[:, 0].min(), values[:, 1].max()], atol=1.e-11)
            c, d = m['range_extrema_Ry'][i]
            assert left <= c <= right and left <= d <= right
            np.testing.assert_allclose([trial(c)[0], trial(d)[1]], [lo, hi], atol=1.e-11)

    # Real positive dielectric, identical endpoint corrections, a large change in between.
    x = np.array([[1.], [1.], [np.sqrt(2.)]])
    v = np.array([1., -1., 1.])
    a = np.eye(3)+np.outer(v, v)
    y = np.array([[.5, .5], [0., 0.], [0., 0.]])
    m = probe.sweep_block(probe.sweep_points(1., 3., []), np.arange(1., 4.),
                          xp.asarray(x), xp.asarray(y), xp.asarray(a@y), 1., np.ones(1), xp)
    values = [float((x[:i].T@(np.linalg.solve(a[:i, :i], x[:i])-x[:i])).item()) for i in (1, 2, 3)]
    np.testing.assert_allclose(values, [-.5, 0., -.5], atol=1.e-15)
    assert m['range_extrema_Ry'][0][1] == 2. and m['range_correction_eV'][0][1] >= 0.
    fixed = probe.sweep_block(probe.sweep_points(1., 2., []), np.array([1.]), xp.asarray(x[:1]),
                              xp.asarray(y[:1]), xp.asarray((a@y)[:1]), 1., np.ones(1), xp)
    assert fixed['orders'] == [1, 1] and fixed['range_correction_eV'] == [[-.5, -.5]]
    for args in [(1., 1., []), (1., 2., [1.]), (1., 2., [1.8, 1.2]), (1., 2., [np.nan])]:
        try:
            probe.sweep_points(*args)
        except ValueError:
            continue
        raise AssertionError('Accepted malformed sweep')
    try:
        probe.sweep_block(np.array([1., 3.]), np.arange(1., 4.), xp.asarray(x),
                          xp.asarray(y+.01), xp.asarray(a@y), 1., np.ones(1), xp)
    except ValueError:
        pass
    else:
        raise AssertionError('Accepted trials outside the source sphere')
    print('All intermediate cutoff intervals passed, including equal endpoints and an interior maximum')


def check_gcr(xp):
    """Deliberately divergent unit steps and a singular preconditioner."""
    rng = np.random.default_rng(72638)
    n = 23

    def z(*shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)

    a = z(n, n)
    a = np.diag(np.linspace(2.2, 6., n))+(a-a.conj().T)*.1
    # A and its adjoint have a positive real part even though A is
    # nonnormal. The unscaled Richardson steps grow by at least 1.2.
    bound = np.sqrt(1.-(2.2/np.linalg.norm(a, 2))**2)
    a = xp.asarray(a)
    x = xp.asarray(z(n, 3))
    x[:, 2] = 0.
    rhs = xp.hstack((x, x))

    def apply(t):
        return xp.hstack((a@t[:, :3], a.conj().T@t[:, 3:]))

    def poor(t):
        out = t.copy()
        out[:, 1::3] = 0.
        return out

    def norms(t):
        return w4.host(xp, xp.linalg.norm(t, axis=0))

    trial = xp.zeros_like(rhs)
    for _ in range(10):
        trial += rhs-apply(trial)
    growth = np.linalg.norm(norms(rhs-apply(trial)))/np.linalg.norm(norms(rhs))
    assert growth > 6.
    trial.fill(0.)
    raw = xp.zeros(6, dtype=bool)
    calls = 0
    for step in range(64):
        if step % 5 == 0:
            history = []
            residual = rhs-apply(trial)
        before = norms(residual)
        previous = w4.host(xp, raw)
        raw = probe.gcr_update(trial, residual, history, raw, apply, poor, xp)
        fresh = norms(rhs-apply(trial))
        np.testing.assert_allclose(fresh, norms(residual), atol=2.e-13, rtol=1.e-12)
        assert np.all(fresh <= np.where(previous, bound, 1.)*before+2.e-13)
        calls += int(previous.sum())
        if fresh.max() < 1.e-11:
            break
    assert calls and fresh.max() < 1.e-11
    print(f'GCR: {step+1} updates, maximum residual {fresh.max():.6g}, '
          f'{calls} raw corrections, unit step growth {growth:.6g}', flush=True)
    # A fictitious identity image makes the approximate residual zero.
    # The fresh action sees this failed step and forces full precision
    # for the rest of the solve. The estimate must contain the true answer.
    columns = np.ones(3)
    trial = xp.zeros_like(rhs)
    checked = []

    def exact(t):
        checked.append(1)
        return apply(t), 1.

    record = probe.refine(x, trial, exact, lambda t: t.copy(), exact(trial), columns, 100,
                          1.e-14, 3, xp, '', trial_image=lambda t: t.copy())
    assert record['gcr_single_images'] == record['gcr_double_after'] == 1
    assert len(checked)+1 == len(record['trace'])+len(record['gcr_raw_columns'])
    assert record['trace'][1]['step'] == 1 and sum(record['trace'][1]['primal_norm']) > 1.
    assert record['best_half_width_eV'] <= 1.e-14
    exact_form = float(xp.sum(x.conj()*(xp.linalg.solve(a, x)-x)).real)
    lo, hi = record['interval_correction_eV']
    assert lo-1.e-12 <= exact_form <= hi+1.e-12
    print('Rejected spurious convergence of an inexact GCR image', xp.__name__)


def dense_check(small, large, interior, program, xp, panels):
    mesh = [3]*3
    a, b = [w4.run(root, mesh, selection='1-2', xp=np) for root in (small, large)]
    m = w4.run(interior, mesh, selection='1-2', xp=np)
    for contrast, restart, mixed in ((None, 0, False), (2, 0, False), (2, 3, False), (2, 3, True)):
        def form(y):
            if contrast is None:
                return y[0, 0, 0, 0].real
            return .5*(y[0, 0, 0, 0]+y[1, 1, 1, 1]-y[0, 0, 1, 1]-y[1, 1, 0, 0]).real

        cols = panels if contrast else 0
        doc = probe.run(small, mesh, 2.71, program, contrast=contrast, iterations=3, goal_meV=1.e-7,
                        source_tolerance=1.e-8, dielectric_columns=cols, batch=3, field_batch=3 if restart else 1,
                        gcr=restart, final_batch=3 if restart else 0, gemm_batch=7 if restart else 0,
                        sweep=[2.19], xp=xp, gcr_single=mixed, state_cache_mib=1 if mixed else None)
        assert all(('state_cache' in block) == mixed for block in doc['blocks'])
        assert doc.get('gcr_single', False) is mixed
        images = 0
        assert doc['gemm_batch'] == (7 if restart else 0)
        for block in doc['blocks']:
            for row in block['directions']:
                steps = [v['step'] for v in row['trace']]
                assert steps[0] == 0 and steps[-1] <= 3 and steps == sorted(set(steps))
                assert len(row['gcr_raw_columns']) == (steps[-1] if restart else 0)
                if mixed:
                    assert 0 <= row['gcr_single_images'] <= steps[-1]
                    images += row['gcr_single_images']
        if mixed:
            assert images > 0
            print('Mixed GCR search images', images)
        old, target = form(a['W']), form(b['W'])
        mid = form(m['W'])
        sweep = doc['sweep']
        assert sweep['cutoffs_Ry'] == [1.64, 2.19, 2.71]
        for j, value in enumerate([old, mid, target]):
            left, right = sweep['point_eV'][j]
            assert left-1.e-11 <= value <= right+1.e-11
            for k in {max(0, j-1), min(j, 1)}:
                left, right = sweep['range_change_eV'][k]
                assert left-1.e-11 <= value-old <= right+1.e-11
            if j == 1:
                assert right-left > 0.
        old_lo, old_hi = doc['source_interval_eV']
        d_lo, d_hi = doc['change_eV']
        assert old_lo-1.e-12 <= old <= old_hi+1.e-12
        assert d_lo-1.e-12 <= target-old <= d_hi+1.e-12
        assert abs(doc['change_half_width_meV']-500*(d_hi-d_lo)) < 1.e-11
        lo, hi = doc['interval_eV']
        assert doc['complete'] and doc['goal_reached'] and len(doc['blocks']) == 14
        assert abs(doc['bare_eV']-form(a['V'])) <= 1.e-12 and abs(doc['source_eV']-form(a['W'])) <= 1.e-11
        assert lo-1.e-12 <= target <= hi+1.e-12 and abs(doc['source_eV']-target) > 1.e-6
        print(f'Contrast {contrast}: direct {target:.14g} eV in [{lo:.14g}, {hi:.14g}] eV', flush=True)


def check_density(small, large, helper, folder, xp):
    """Use non-real orbitals to distinguish C from its transpose."""
    path = folder/'density.npy'
    matrices = [np.array([[.25, .25j, .125], [-.25j, -.125, .5], [.125, .5, .75]]),
                np.array([[0., 0., .5], [0., 0., 0.], [.5, 0., 0.]])]
    for bad in (np.eye(4), np.zeros((3, 3)), np.full((3, 3), np.nan), np.tril(np.ones((3, 3)))):
        np.save(path, bad)
        try:
            probe.read_density(path, 3)
        except ValueError:
            continue
        raise AssertionError('Accepted malformed density matrix')
    # Both checkpoints link to the same external basis. Rephase that
    # basis only in the private synthetic folder. The projector is unchanged.
    wan = small/'dir-wan/dat.wan'
    assert wan.samefile(large/'dir-wan/dat.wan')
    original = wan.read_bytes()
    data = bytearray(original)
    off = 12
    while off < len(data):
        size, = struct.unpack_from('<i', data, off)
        assert size > 0 and size % 48 == 0
        item = np.frombuffer(data, dtype='<c16', offset=off+4, count=size//16).reshape(3, -1)
        item *= np.array([1., 1j, .6+.8j])[:, None]
        off += size+8
    try:
        wan.write_bytes(data)
        a, b = [w4.run(root, [3]*3, xp=np) for root in (small, large)]
        for stream, c in zip((True, False), matrices):
            np.save(path, c)
            doc = probe.run(small, [3]*3, 2.71, helper, density_matrix=path, stream_orbitals=stream,
                            iterations=4, goal_meV=1.e-7, dielectric_columns=3, gcr=2, batch=3,
                            field_batch=3, final_batch=1, xp=xp)

            def form(t, z=c):
                return np.einsum('ij,ijkl,kl', z, t, z).real

            old, target = form(a['W']), form(b['W'])
            if stream:
                assert abs(old-form(a['W'], c.conj())) > 1.e-5
            assert doc['charge'] == c.trace().real and doc['goal_reached']
            assert abs(doc['bare_eV']-form(a['V'])) <= 1.e-12
            assert abs(doc['source_eV']-old) <= 1.e-12
            lo, hi = doc['change_eV']
            assert lo-1.e-12 <= target-old <= hi+1.e-12
            print(f'Matrix with charge {doc["charge"]}: dense change {target-old:.14g} eV '
                  f'in [{lo:.14g}, {hi:.14g}] eV', flush=True)
    finally:
        wan.write_bytes(original)


def check_refinement(low, helper, xp):
    """A degraded saved inverse must not set the precision of the difference."""
    f = low/'dir-eps/q002/dat.epsqw.600'
    data = f.read_bytes()
    try:
        # One ordinary Fortran complex record on this small grid.
        payload = np.frombuffer(data[4:-4], dtype='<c16')
        f.write_bytes(data[:4]+(payload*(1+5.e-6)).tobytes()+data[-4:])
        doc = probe.run(low, [3]*3, 1.64, helper, q=2, iterations=4, goal_meV=1.e-12,
                        dielectric_columns=3, gcr=2, batch=3, xp=xp, gcr_single=True)
        row = doc['blocks'][0]['directions'][0]
        assert not doc['complete'] and doc['goal_reached']
        assert 4.9e-6 < row['initial_relative_residual'] < 5.1e-6
        assert doc['change_eV'][0] <= 0. <= doc['change_eV'][1]
        assert abs(doc['change_vs_saved_eV'][0]) > 1.e-10
        assert len(row['source_trace']) >= 2 and row['source_gcr_raw_columns']
        assert row['source_gcr_single_images'] >= 1 and row['gcr_single_images'] >= 1
        assert row['operator_passes'] == sum(len(row[p+s]) for p in ('', 'source_')
                                             for s in ('trace', 'gcr_raw_columns'))-1
    finally:
        f.write_bytes(data)
    print('GCR refined both endpoints of a perturbed equal-cutoff comparison', flush=True)


def partial_cache(xp):
    """Use a strict subset of the available occupied and virtual panels."""
    from types import SimpleNamespace
    from static_response import StateCache
    gen = np.random.default_rng(413)
    # A 256 KiB panel and a 384 KiB panel. An initial band belongs
    # to both index ranges but must have independent storage.
    frames = []
    for ng in (8192, 12288):
        x = gen.normal(size=(6, ng))+1j*gen.normal(size=(6, ng))
        x.flags.writeable = False
        frames.append((range(ng), x))
    model = SimpleNamespace(n=6, skip=1, occ=2, ids=np.array([0, 1, 1]), states=frames)
    cache = StateCache(model, 2, 1, xp)
    assert len(cache.keep) == 4
    for use_single in (True, False):
        for j, (_, x) in enumerate(frames):
            initial = cache.panel(('initial', j, 0, 2), x[:2], 1)
            for start in range(1, 6, 2):
                block = x[start:start+2]
                key = ('final', j, start, start+len(block))
                slot = cache.panel(key, block, -1, single=use_single)
                dtype = np.complex64 if use_single and key not in cache.keep else np.complex128
                assert slot[1].dtype == dtype
                assert np.array_equal(w4.host(xp, slot[1]), block.conj().astype(dtype))
                assert np.array_equal(w4.host(xp, initial[1]), x[:2])
    report = cache.report()
    assert report['retained_bytes'] == 1 << 20 and report['uploads'] == 12


def check_cache(model, index, program, xp, yz, action, floor):
    """Compare every cached product with independent streamed actions."""
    # Several final panels per representative and one incomplete panel.
    for mib in (0, 1):
        op = Response(model, index, 1.64, (10, 10, 10), 2, program, None, xp,
                      final_batch=3, field_batch=3, gemm_batch=4, state_cache_mib=mib)
        before = [x.copy() for _, x in model.states]
        for mixed in (True, False, True, False):
            if mixed:
                other = op.trial_image(yz, 0)
            else:
                other, a = op.apply(yz, 0)
                assert abs(a-floor) <= 1.e-13
            assert float(xp.max(abs(action-other))) < (1.e-5 if mixed else 1.e-12)
        for (_, data), old in zip(model.states, before):
            assert np.array_equal(data, old)
        stats = op.cache.report()
        step = op.final_batch
        panels = (model.n-model.skip+step-1)//step
        assert stats['actions'] == 4 and stats['trial_images'] == 2 and stats['conjugations'] > 0
        assert stats['uploaded_bytes'] < stats['unshared_bytes']
        assert stats['retained_bytes'] <= stats['limit_bytes'] == mib << 20
        assert stats['panel_requests'] == 4*panels*(len(model.zone)+len(op.groups))
        if mib:
            assert stats['uploads'] == stats['retained_panels'] == len(model.states)*(panels+1)
            assert stats['uploaded_bytes'] == stats['retained_bytes']
        else:
            assert stats['uploads'] == 4*panels*(len(model.zone)+len(model.states))
            assert stats['retained_bytes'] == stats['retained_panels'] == 0


def check_matrices(root, program, xp):
    """Use every column of each independently computed inverse and its adjoint."""
    model = Model(root, [3]*3)
    worst = 0.
    for i, star in enumerate(model.stars):
        op = Response(model, i, 1.64, (10, 10, 10), 3, program, None, xp)
        if i == 0:
            for bad in (dict(field_batch=0), dict(gemm_batch=-1), dict(gemm_batch=2.5),
                        dict(state_cache_mib=-1), dict(state_cache_mib=True), dict(state_cache_mib=.5)):
                try:
                    Response(model, i, 1.64, (10, 10, 10), 3, program, None, xp, **bad)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Accepted invalid tile size')
            from benchmark_response import measure
            op.field_batch = 3
            rows = measure(op, 0, [3, 5], 2, gcr_single=True)
            assert all(0. < r['trial']['relative_change'] < 1.e-4 for r in rows)
            assert op.gemm_batch == 3 and [r['gemm_batch'] for r in rows] == [3, 5]
            assert rows[0]['projection_pairs'] == 2*rows[1]['projection_pairs']
            op.field_batch = 1
        for axis, f in enumerate(star.blocks):
            inv = w4.inverse(replace(star, blocks=[f]), xp)
            yz = xp.hstack((inv, inv.conj().T))
            action, floor = op.apply(yz, axis)
            if axis == 0 and i in (0, 1):
                check_cache(model, i, program, xp, yz, action, floor)
            for batch, count, fft, gemm in ((3, 0, 3, 3), (3, 4, 2, 3), (len(inv)+1, 4, 2, 7)):
                op.field_batch, op.final_batch, op.batch, op.gemm_batch = batch, count, fft, gemm
                other, a = op.apply(yz, axis)
                diff = float(xp.max(abs(action-other)))
                if a < floor-1.e-13 or diff > 1.e-12:
                    raise ArithmeticError(f'Projection batch {batch} changed an action by {diff}')
            # Keep zero and very small columns in the same batch.
            scaled = yz.copy()
            scaled[:, 0] = 0.
            scaled[:, -1] *= 1.e-50
            approx = op.trial_image(scaled, axis)
            assert approx.dtype == xp.complex128 and not bool(approx[:, 0].any())
            approx[:, -1] *= 1.e50
            assert float(xp.max(abs(approx[:, 1:]-action[:, 1:]))) < 1.e-5
            op.field_batch, op.final_batch, op.batch, op.gemm_batch = 1, 0, 3, 3
            error = float(xp.max(abs(action-xp.hstack([xp.eye(len(inv))]*2))))
            worst = max(worst, error)
            if error > 1.e-9:
                raise ArithmeticError(f'Matrix-free action differs at q={i+1}, axis={axis+1}: {error}')
    print(f'Checked all {len(model.stars)+2} blocks and adjoints, largest error {worst:.6g}', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--program', type=Path, default=Path('build/cpu/src/chiqw/calc_chiqw'))
    cli.add_argument('--weights', type=Path)
    cli.add_argument('--launcher', default='mpiexec -np 2 --bind-to none')
    cli.add_argument('--cupy', action='store_true')
    args = cli.parse_args()
    helper = (args.weights or args.program.with_name('calc_chiqw_weights')).resolve(strict=True)
    if args.cupy:
        import cupy as xp
    else:
        xp = np
    check_forms()
    partial_cache(xp)
    check_sweep(xp)
    check_gcr(xp)
    for key in list(os.environ):
        if key.startswith('RESPACK_'):
            del os.environ[key]
    with tempfile.TemporaryDirectory() as work:
        base = Path(work)
        sym = base/'symmetry'
        fixture(sym)
        wannier(sym)
        fractional(sym)
        scan.run(sym, (sym/'input.in').read_text().replace('2.71', '1.64'), args.program,
                 shlex.split(args.launcher), base/'rotated', [10])
        check_matrices(base/'rotated/b10', helper, xp)
        states = base/'states'
        fixture(states)
        wannier(states)
        table = base/'velocity.bin'
        write_table(states, table)
        os.environ['RESPACK_VELOCITY_FILE'] = str(table.resolve())
        os.environ['RESPACK_STATIC_SERIES'] = '1'
        inp = (states/'input.in').read_text()
        scan.run(states, inp.replace('2.71', '1.64'), args.program,
                 shlex.split(args.launcher), base/'low', [8, 10])
        scan.run(states, inp, args.program, shlex.split(args.launcher), base/'high', [10])
        low = base/'low/b10'
        scan.run(states, inp.replace('2.71', '2.19'), args.program,
                 shlex.split(args.launcher), base/'interior', [10])
        dense_check(low, base/'high/b10', base/'interior/b10', helper, xp, 3)
        check_refinement(low, helper, xp)
        check_density(low, base/'high/b10', helper, base, xp)
        # Expected refusals. The source files are private to this temporary directory.
        for file in (table, states/'dir-wan/dat.umat', states/'dir-wfn/dat.wfn'):
            original = file.read_bytes()
            try:
                file.write_bytes(original[:-17])
                try:
                    Model(low, [3]*3)
                except (ValueError, RuntimeError):
                    continue
                raise AssertionError(f'Accepted damaged {file.name}')
            finally:
                file.write_bytes(original)
    print('Matrix-free screening checks passed', xp.__name__)


if __name__ == '__main__':
    main()
