#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Counts against dense spectra, plus an exact eigenframe with a skipped ground state."""
import argparse
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import numpy as np

from test_qe_extend_bands import fixture, record, rejected
from calc_w4_gpu import host
from nc_audit import Fourier, frame, projector_check, roots
from nc_complement import margin
from nc_counts import SCALE, cuts, replay
from nc_operator import Hamiltonian, point, potential
from qe_band_count import check, combine, Source, upload


def verify_intervals(folder, src, matrices):
    with np.load(folder/'intervals.npz', allow_pickle=False) as data:
        counts, result = data['counts'], data['witness']
    assert result.shape == (len(counts), src.nk, 3)
    for k, h in enumerate(matrices, 1):
        e = np.linalg.eigvalsh(h)
        _, x = src.states(k)
        for n, (a, b, _) in zip(counts, result[:, k-1]):
            assert e[n-1] < a/SCALE < b/SCALE < e[n]
            # Test the restriction of H to the complement of the actual prefix.
            w = np.linalg.qr(x[:n].T, mode='complete')[0][:, n:]
            assert np.linalg.eigvalsh(w.conj().T@h@w)[0] > b/SCALE
    return counts.tolist()


def extrema():
    """Exercise ties, uneven level counts, empty windows and long common tails."""
    from qe_excitation import UNIT, joint_bounds
    rng = np.random.default_rng(9607)
    for k in (1, 2, 6):
        for center in (-UNIT, 0, UNIT):
            n, m = 7, 250
            levels = np.sort(rng.integers(-100, 101, size=(k, m)), axis=1)+center
            sums = levels.min(0)+levels.max(0)

            def counts(x, upper):
                values = (levels <= x) if upper else (levels < x)
                return (n+values.sum(axis=1)).tolist()

            for low, common, high in ((-72, 10, 65), (18, 12, 21), (-100, 0, 0),
                                      (-120, 115, 115), (125, 122, 129), (-200, -133, -128)):
                limits = dict(start=center+low, common=center+common, end=center+high)
                r = joint_bounds(n, n+m, limits, counts)
                start = r['first']-n-1
                assert (sums[start:] > 2*limits['start']).all()
                assert (sums[r['last_possible']-n:] > 2*limits['end']).all()
                if r['guaranteed_pass']:
                    left, right = r['guaranteed_pass']
                    assert left == r['first'] and left <= right
                    assert (sums[start:right-n] < 2*limits['common']).all()
                admit = r['admitted_minimum_at_most_Ry']
                if admit is not None:
                    assert (sums[levels.min(0) <= UNIT*admit] < 2*limits['common']).all()
                reject = r['rejected_maximum_at_least_Ry']
                if reject is not None:
                    assert (sums[levels.max(0) >= UNIT*reject] > 2*limits['end']).all()


def verify_window(src, matrices, parts, xp, initial=3):
    """Compare to explicitly ordered eigenvalues of each compressed Hamiltonian."""
    from qe_excitation import window
    eigen = []
    for k, h in enumerate(matrices, 1):
        _, x = src.states(k)
        w = np.linalg.qr(x.T, mode='complete')[0][:, src.n:]
        eigen.append(np.linalg.eigvalsh(w.conj().T@h@w))
    e = np.array([a[:min(map(len, eigen))] for a in eigen])
    lo = src.energy[:, :initial].min(0)+src.energy[:, :initial].max(0)
    hi = .5*(e.min(0)+e.max(0))
    gaps = abs(hi[:, None]-lo)
    for cutoff in (8., 30., 50., 80., 120., 200.):
        a = window(src, initial, cutoff)
        b = window(src, initial, cutoff, parts)
        c = window(src, initial, cutoff, parts, fourier=True, xp=xp)
        passed = gaps < 2*cutoff/27.21151
        assert c['last_possible'] <= b['last_possible'] <= a['last_possible']
        variants = [a, b, c]
        if cutoff in (8., 80., 200.):
            for audit in (None, parts):
                both = window(src, initial, cutoff, audit, midpoint=True)
                variants.append(both)
                assert both['last_possible'] <= (a if audit is None else b)['last_possible']
        if cutoff == 80:
            both = window(src, initial, cutoff, parts, fourier=True, xp=xp, midpoint=True)
            variants.append(both)
            assert both['last_possible'] <= c['last_possible']
            print('MIDPOINT', src.n, both['guaranteed_pass'], both['last_possible'],
                  both['midpoint']['admitted_minimum_at_most_Ry'],
                  both['midpoint']['rejected_maximum_at_least_Ry'])
        for info in variants:
            assert not passed[info['last_possible']-src.n:].any()
            if info['guaranteed_pass']:
                i, j = info['guaranteed_pass']
                assert src.n < i <= j <= info['common_dimension'] and passed[i-src.n-1:j-src.n].all()
            if 'midpoint' in info:
                extra = info['midpoint']
                first = extra['first']-src.n-1
                safe = extra['admitted_minimum_at_most_Ry']
                if safe is not None:
                    assert passed[first:][e.min(0)[first:] <= safe].all()
                reject = extra['rejected_maximum_at_least_Ry']
                if reject is not None:
                    assert not passed[e.max(0) >= reject].any()
        if cutoff == 80:
            assert b['guaranteed_pass'] and b['proves_stop_before_dimension']
            print('WINDOW', src.n, b['guaranteed_pass'], b['last_possible'],
                  c['guaranteed_pass'], c['last_possible'], src.n+int(np.sum(passed.all(axis=1))),
                  src.n+int(np.sum(passed.any(axis=1))))
    rejected(lambda: window(src, src.n+1, 200.), 'initial bands')
    rejected(lambda: window(src, initial, 0.), 'Invalid cutoff')
    rejected(lambda: window(src, initial, 80., parts[:-1]), 'QE audit')


def trace_counts(xp):
    """Signed spectral counts with rectangular wave sets, nonuniform potential, and arbitrary frames."""
    from qe_excitation import UNIT, Correlation, count, point_bounds, statistics, ticks
    rng = np.random.default_rng(945173)
    for shape in ((3, 5, 6), (7, 4, 3), (4, 4, 4)):
        n = int(np.prod(shape))
        inds = rng.choice(n, 47, replace=False)
        basis = np.fft.ifftn(np.eye(n)[inds].reshape(len(inds), *shape), axes=(1, 2, 3))
        f = basis.reshape(len(inds), n).T*np.sqrt(n)
        t = rng.uniform(0., 10., len(inds))
        table = ticks(t)
        h = rng.normal(size=(len(t), 8))+1j*rng.normal(size=(len(t), 8))
        y = np.linalg.qr(h, mode='complete')[0][:, 8:]
        for v in (rng.normal(size=shape), np.ones(shape), np.zeros(shape)):
            v.ravel()[1] -= 18.
            stats = statistics(v)
            field = Correlation(v, stats, xp), inds
            ac = np.diag(t)+(f.conj().T*v.ravel())@f
            e = np.linalg.eigvalsh(ac)
            for limit in (-4, -1, 1, 3, 6, 9, 15):
                upper = count(table, stats, (0, 0), limit*UNIT, True, field)
                lower = count(table, stats, (0, 0), limit*UNIT, False, field)
                assert lower <= int(np.sum(e < limit)) <= upper
            record = point_bounds(table, stats, (0, 0), dict(start=-UNIT, common=5*UNIT, end=6*UNIT),
                                  8, correlation=field)
            compressed = np.linalg.eigvalsh(y.conj().T@ac@y)
            assert record['end'] >= 8+int(np.sum(compressed <= 6))
            assert record['common'] <= 8+int(np.sum(compressed < 5))
            assert record['start'] > 8+int(np.sum(compressed <= -1))


def variance_counts():
    from fractions import Fraction as F
    from qe_excitation import UNIT, count, excess, ranks, statistics, thresholds, ticks
    rng = np.random.default_rng(133)
    for n in (1, 5, 33, 99, 121):
        t = rng.uniform(0., 25., n)
        table = ticks(t)
        v = rng.uniform(-5., 8., 2*n)
        stats = statistics(v)
        m = sum(map(F, v))/len(v)
        assert stats['lower'] <= UNIT*m <= stats['upper']
        assert stats['variance'] >= sum((UNIT*(F(a)-m))**2 for a in v)/len(v)
        f = np.fft.fft(np.eye(2*n)[:, :n], axis=0)/np.sqrt(2*n)
        b = rng.normal(size=(n, 3))+1j*rng.normal(size=(n, 3))
        d = np.array([[-1., .17, .03], [.17, 1.5, 0.], [.03, 0., 0.]])
        signs = ranks([(None, d[None])])
        assert signs == (2, 2)
        h = np.diag(t)+(f.conj().T*v)@f+b@d@b.conj().T
        e = np.linalg.eigvalsh(h)
        for level in range(-10, 31):
            assert count(table, stats, signs, level*UNIT, False) <= np.sum(e < level)
            assert count(table, stats, signs, level*UNIT, True) >= np.sum(e <= level)
    constant = statistics(np.full(2, 1.5))
    a = ticks(np.array([0., .5, 1.]))
    assert count(a, constant, (0, 0), 2*UNIT, False) == 1
    assert count(a, constant, (0, 0), 2*UNIT, True) == 2
    assert statistics(np.full(65537, -256.))['variance'] == 0
    for v in (1, 2**38, 2**50):
        dist = np.array([-1, 0, 1, 71, 2**27, 2**30], dtype=np.int64)
        exact = sum(F(v, v+max(0, int(x))**2) for x in dist)
        assert excess(dist, v) >= exact//1
    edge = thresholds(np.array([[0., .5], [0., .5]]), 27.21151)
    assert edge['start'] > -UNIT and edge['common'] < 2*UNIT and edge['end'] > 3*UNIT
    rejected(lambda: statistics(np.full(2, float('nan'))), 'Invalid grid')
    rejected(lambda: ticks(np.array([np.inf])), 'Invalid kinetic')
    rejected(lambda: ranks([(None, np.triu(np.ones((2, 2)))[None])]), 'symmetric')


def small(root, xp):
    f, ref, matrices, _ = fixture(root)
    src = Source(root, f)
    local = potential(f, 2, src.cell)
    fft = Fourier(local.shape, xp)
    rng = np.random.default_rng(3587)
    for n in (1, 3, 10, 128, 255, 256):
        np.testing.assert_allclose(roots(n), np.exp(-2j*np.pi*np.arange(n)/n), rtol=0., atol=2.e-15)
    panel = rng.normal(size=(5, *local.shape))+1j*rng.normal(size=(5, *local.shape))
    t = fft.apply(xp.asarray(panel))
    np.testing.assert_allclose(host(xp, t), np.fft.fftn(panel, axes=(1, 2, 3)), rtol=0., atol=2.e-13)
    np.testing.assert_allclose(host(xp, fft.apply(t, True)), panel, rtol=0., atol=2.e-14)
    parts = [root/f'k{k}' for k in (1, 2)]
    for k, output in enumerate(parts, 1):
        plan = check(src, output, k, 2., clip=5., lift=2.625, plan=True, xp=xp, log=False)
        assert not output.exists() and plan['sites'] == 9
        data = check(src, output, k, 2., clip=5., lift=2.625, batch=3, xp=xp, log=False)
        assert data['edge']['margin'] > 0 and data['frame']['max_residual_Ry'] < 1.e-12
        bad = dict(data['edge'], factor=[1., 1., 1.e-3])
        rejected(lambda: margin(bad), 'Insufficient')
    out = root/'out'
    rejected(lambda: combine(src, out, [parts[0]]*2), 'Duplicate')
    rejected(lambda: combine(src, out, parts, require_cut=[6]), 'No common')
    path = parts[0]/'point.json'
    raw = path.read_bytes()
    path.write_bytes(raw+b' ')
    rejected(lambda: combine(src, out, parts), 'Changed')
    path.write_bytes(raw)
    doc = combine(src, out, parts[::-1], require_cut=[1, 5])
    counts = verify_intervals(out, src, matrices)
    verify_window(src, matrices, parts, xp)
    assert counts == [1, 2, 3, 4, 5] and doc['count'] == 5

    # Every residual can be excellent even when the first eigenvector is missing.
    vals, z = np.linalg.eigh(matrices[0])
    wrong = z[:, 1:8].T
    values = ref[:, :7].copy()
    values[0] = vals[1:8]
    _, old = src.states(2)
    old = old.copy()
    with (src.wave/'dat.wfn').open('wb') as states:
        record(states, struct.pack('<i', 1))
        for x in np.vstack((wrong, old)):
            record(states, x.astype('<c16').tobytes())
    np.savetxt(src.wave/'dat.eigenvalue', np.r_[7, values.ravel()/2])
    badsrc = Source(root, f)
    rejected(lambda: combine(badsrc, root/'bad-result', parts), 'Different inputs')
    g, bad = badsrc.states(1)
    p = point(f, 1, src.q[0], g, src.cell, local.shape, src.nk)
    op = Hamiltonian(p, local, xp, 3)
    mass, _ = projector_check(op)
    obs = frame(op, upload(bad, xp, xp.complex128), values[0], fft, mass, 3)
    assert obs['max_residual_Ry'] < 1.e-12 and obs['gram_entry'] < 1.e-12
    try:
        check(badsrc, root/'skipped', 1, 2., clip=5., batch=3, xp=xp, log=False)
    except np.linalg.LinAlgError:
        pass
    else:
        raise AssertionError('Expected the missing state to prevent Cholesky')
    assert not (root/'skipped').exists()
    print('NC_COUNTS', counts, 'rejected skipped ground state, residual', obs['max_residual_Ry'])


def integers():
    rng = np.random.default_rng(31)
    for size in (2, 22, 400):
        e = np.sort(rng.uniform(-3., 12., size))
        if size > 22:
            e[16:19] = e[16]+np.array([1.e-14, -1.e-14, 0.])
        for r in (8192, 65536, 262144):
            table = cuts(e, 8., r)
            if size > 22:
                assert not set(table) & {17, 18}
            for n, (a, b, cost) in table.items():
                for tick in (a, b):
                    assert replay(e, 8., r, n, tick) <= cost
    e = np.array([-.5, .15, .16, 1., 1., 1.00000001, 7.])
    assert sorted(cuts(e, 5., 8192)) == [1, 2, 3, 6]
    rejected(lambda: replay(e, 5., 8192, 3, 2*SCALE), 'wrong side')
    rejected(lambda: replay(e, 5., 8192, 3, SCALE-1), 'Insufficient')
    rejected(lambda: replay(e, 5., 8192, 3, 5*SCALE), 'insufficient')


def silicon(root, args, xp):
    from test_si_velocity import extension, process
    here = Path(__file__).resolve().parent
    shutil.copyfile(args.pseudo, root/'Si.UPF')
    process(root, 'pw.x', [args.pw.resolve(), '-in', here/'si_velocity.in'])
    process(root, 'converter', [sys.executable, here.parent/'util/qe2respack/qe2respack.py',
                                'scratch/silicon.save'])
    process(root, 'qe_nc_beta', [args.exporter.resolve(), 'silicon', 'scratch', '--hamiltonian'])
    extension(root, None, [], xp)
    src = Source(root/'extended-20', root)
    local = potential(root, src.nk, src.cell)
    parts, matrices = [], []
    for k in range(1, src.nk+1):
        parts.append(root/f'k{k}')
        check(src, parts[-1], k, 2., batch=4, xp=xp, log=False)
        g, _ = src.states(k)
        p = point(root, k, src.q[k-1], g, src.cell, local.shape, src.nk)
        op = Hamiltonian(p, local, np, 8)
        matrices.append(op(np.eye(len(g), dtype=complex)).T)
    out = root/'out'
    combine(src, out, parts, require_cut=[4, 14])
    counts = verify_intervals(out, src, matrices)
    assert counts == [1, 4, 8, 11, 14], counts
    verify_window(src, matrices, parts, xp, 4)
    print('SI_COUNTS', counts)
    print((out/'cuts.tsv').read_text(), end='')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cupy', action='store_true')
    for key in ('pw', 'pseudo', 'exporter'):
        cli.add_argument('--'+key, type=Path)
    opt = cli.parse_args()
    args = [opt.pw, opt.pseudo, opt.exporter]
    if any(args) and not all(args):
        cli.error('Use --pw, --pseudo and --exporter together')
    if opt.cupy:
        import cupy as xp
    else:
        xp = np
    integers()
    extrema()
    variance_counts()
    trace_counts(xp)
    with tempfile.TemporaryDirectory() as tmp:
        small(Path(tmp).resolve(), xp)
    if all(args):
        with tempfile.TemporaryDirectory() as tmp:
            silicon(Path(tmp).resolve(), opt, xp)
