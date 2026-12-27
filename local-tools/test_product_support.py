#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the complete product action with zero-padded dense RESPACK runs."""
import argparse
from itertools import product
import os
from pathlib import Path
import shlex
import shutil
import struct
import tempfile
from types import SimpleNamespace

import numpy as np

from test_chiqw_bands import fixture, record, scan, w4
from test_probe_eps_gpu import fractional
from test_screening_chain import wannier
from product_support import Support, inverse
import probe_eps_gpu as probe


def integer_test():
    """Enumerate all products with oblique rotations and nonzero reciprocal shifts."""
    mesh = np.array([5, 5, 1])
    r = np.array([[0, -1, 0], [1, 1, 0], [0, 0, 1]])
    ops = np.stack([np.r_[np.linalg.matrix_power(r, j).T.ravel(), [0]*3] for j in range(6)])
    metric = np.array([[1., .5, 0.], [.5, 1., 0.], [0., 0., 1.]])
    reps, seen = [], set()
    for i, j in product(range(-2, 3), repeat=2):
        v = np.array([i, j, 0])
        if tuple(v % mesh) not in seen:
            reps.append(v/mesh)
            for k in range(6):
                seen.add(tuple(np.linalg.matrix_power(r, k)@v % mesh))
    points = np.array(reps)
    members = w4.expand(points, mesh, ops, metric)
    g = np.array([[0, 0, 0], [1, 2, 0], [0, -2, 0], [-4, 1, 1], [1, 1, 1]])
    stars = [w4.Star(q, m, g, np.ones(len(g)), None, []) for m, q in zip(members, points)]
    model = SimpleNamespace(stars=stars, mesh=mesh, rec=np.linalg.cholesky(metric))
    sup = Support(model)
    assert any((m.rewind != 0).any() for star in stars for m in star.members)
    all_waves = np.vstack([m.k+mesh*m.reversal*m.positive(g) for star in stars for m in star.members])
    pairs = (all_waves[:, None, :]-all_waves[None, :, :]).reshape(-1, 3)
    present = set()
    for iq, star in enumerate(stars):
        rows = np.vstack((star.g, sup.additional(star, iq)))
        assert len(np.unique(w4.indices(rows, sup.grid))) == len(rows)
        for m in star.members:
            h = m.k+mesh*m.reversal*m.positive(rows)
            present.update(map(tuple, h))
    assert all(tuple(x) in present for x in pairs)
    assert len(np.unique(w4.indices(np.unique(pairs, axis=0), sup.shape))) == len(set(map(tuple, pairs)))
    for bad in (r*2, np.zeros_like(r)):
        try:
            inverse(bad)
        except ValueError:
            continue
        raise AssertionError('Accepted non-unimodular operation')
    print('Covered all', len(pairs), 'signed products on the oblique test mesh', flush=True)


def pad(low, high):
    """Enlarge only the wave-function basis. All new wave coefficients vanish."""
    shutil.copytree(low, high)
    src, dst = low/'dir-wfn', high/'dir-wfn'
    points = np.loadtxt(src/'dat.sample-k', skiprows=1)
    pool = np.array(list(product(range(-5, 6), repeat=3)))
    sizes = []
    with (src/'dat.kg').open() as indices, (src/'dat.wfn').open('rb') as f, \
            (dst/'dat.wfn').open('wb') as out, (dst/'dat.kg').open('w') as basis:
        assert f.read(12) == struct.pack('<iii', 4, 1, 4)
        record(out, struct.pack('<i', 1))
        for q in points:
            n = int(indices.readline())
            g = np.loadtxt(indices, dtype=int, max_rows=n)
            full = pool[np.sum((pool+q)**2, axis=1) < 11.15]
            lookup = {tuple(x): j for j, x in enumerate(full)}
            keep = [lookup[tuple(x)] for x in g]
            sizes.append(len(full))
            basis.write(str(len(full))+'\n')
            np.savetxt(basis, full, fmt='%d')
            for _ in range(10):
                v = np.zeros(len(full), dtype='<c16')
                v[keep] = np.concatenate(list(w4.chunks(f, n)))
                record(out, v.tobytes())
        assert not f.read(1)
    np.savetxt(dst/'dat.nkm', sizes, fmt='%d')
    (dst/'dat.bandcalc').write_text('11.15\n0.0\n0.0\n')


def restricted(low, high, dest):
    """Use the principal block of the *large inverse* on the original density support."""
    dest.mkdir()
    for folder in ('dir-wfn', 'dir-wan'):
        (dest/folder).symlink_to((low/folder).resolve(), target_is_directory=True)
    shutil.copytree(low/'dir-eps', dest/'dir-eps')
    (dest/'dir-eps/dat.chi_cutoff').write_text('2.73\n')
    a, b = [w4.geometry(p, np.array([3]*3))[0] for p in (dest, high)]
    for small, big in zip(a, b):
        lookup = {tuple(x): j for j, x in enumerate(big.g[big.keep])}
        idx = [lookup[tuple(x)] for x in small.g[small.keep]]
        for out, src in zip(small.blocks, big.blocks):
            size = len(big.keep)
            with src.open('rb') as f:
                v = np.concatenate(list(w4.chunks(f, size*size))).reshape(size, size)
            with out.open('wb') as f:
                record(f, v[np.ix_(idx, idx)].astype('<c16').tobytes())


def matrix_test(base, small, high, fixed, helper, xp):
    """Compare two complete support matrices including charged and neutral mixtures."""
    from test_probe_subspace import verify
    import probe_subspace as sub
    basis = base/'densities.npy'
    c = np.zeros((3, 3, 3), complex)
    c[0, 0, 0] = c[1, 1, 1] = 1.
    c[2, 0, 1], c[2, 1, 0] = .4+.2j, .4-.2j
    np.save(basis, c)

    def form(t):
        m = np.einsum('aij,ijkl,bkl->ab', c, t, c).real
        return (m+m.T)*.5

    source = w4.run(small, [3]*3, xp=np)
    value = form(source['W'])
    for extend, reference in ((False, fixed), (True, high)):
        data = sub.run(small, [3]*3, None, helper, basis, all_products=True, extend_density=extend,
                       iterations=6, gcr=3, goal_meV=1.e-6, field_batch=4, batch=3, gemm_batch=5,
                       tail_edge_ry=2.3, stream_orbitals=extend, xp=xp)
        target = w4.run(reference, [3]*3, xp=np)
        actual = form(target['W'])
        np.testing.assert_allclose(data['bare_eV'], form(source['V']), rtol=0., atol=1.e-11)
        np.testing.assert_allclose(data['target_bare_eV'], form(target['V']), rtol=0., atol=1.e-11)
        np.testing.assert_allclose(data['added_bare_eV'], form(target['V']-source['V']), rtol=0., atol=1.e-11)
        assert data['complete'] and data['target_Ry'] is None and data['product_support']['transforms'] == 6
        verify(data['source'], value)
        for item in (data, data['band_tail']):
            verify(item['target'], actual)
            verify(item['change'], actual-value)
        print('Matrix extend charge', extend, 'half-width (meV)', data['change']['half_width_meV'], flush=True)
    part = sub.run(small, [3]*3, None, helper, basis, all_products=True, extend_density=True, q=3,
                   iterations=0, field_batch=2, xp=xp)
    assert not part['complete'] and len(part['blocks']) == 1 and part['blocks'][0]['q'] == 3


def check(base, program, helper, launcher, xp):
    low, high = base/'input', base/'padded'
    fixture(low, wave_cutoff=2.73)
    pad(low, high)
    for folder, name, energy in ((low, 'small', '1.64'), (high, 'big', '11.02')):
        wannier(folder)
        fractional(folder)
        template = (folder/'input.in').read_text().replace('2.71', energy)
        scan.run(folder, template, program, launcher, base/name, [10])
    a, b, c = base/'small/b10', base/'big/b10', base/'fixed'
    restricted(a, b, c)
    small, large, fixed = [w4.run(p, [3]*3, selection='1', xp=np) for p in (a, b, c)]
    old = small['W'].item().real
    assert abs(small['V'].item()-fixed['V'].item()) < 2.e-12
    for extra, reference in [(False, fixed), (True, large)]:
        data = probe.run(a, [3]*3, None, helper, all_products=True, extend_density=extra,
                         iterations=9, gcr=3, goal_meV=1.e-7, dielectric_columns=4,
                         batch=3, field_batch=4, xp=xp)
        target = reference['W'].item().real
        assert data['complete'] and data['goal_reached'] and data['target_Ry'] is None
        assert data['product_support']['transforms'] == 6
        assert all(block['order'] > block['wave_order'] > block['source_order'] for block in data['blocks'])
        assert abs(data['bare_eV']-small['V'].item()) < 1.e-11
        assert abs(data['target_bare_eV']-reference['V'].item()) < 1.e-11
        assert abs(data['bare_eV']+data['additional_bare_eV']-large['V'].item()) < 1.e-11
        assert data['additional_bare_eV'] > 1.e-4 and abs(data['source_eV']-old) < 1.e-11
        left, right = data['change_eV']
        print('Extend charge', extra, 'dense change', target-old, 'estimate', left, right, flush=True)
        assert left-2.e-11 <= target-old <= right+2.e-11
    matrix_test(base, a, b, c, helper, xp)
    for cutoff, options in [(1.8, dict(extend_density=True)), (1.8, dict(all_products=True)),
                            (None, dict(all_products=True, sweep=[2.5]))]:
        try:
            probe.run(a, [3]*3, cutoff, helper, xp=xp, **options)
        except ValueError:
            continue
        raise AssertionError('Accepted inconsistent product target')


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
    integer_test()
    for key in list(os.environ):
        if key.startswith('RESPACK_'):
            del os.environ[key]
    os.environ['RESPACK_FFT_GRID'] = 'padded'
    with tempfile.TemporaryDirectory() as work:
        check(Path(work), args.program, helper, shlex.split(args.launcher), xp)
    print('Complete Fourier product tests passed', xp.__name__)


if __name__ == '__main__':
    main()
