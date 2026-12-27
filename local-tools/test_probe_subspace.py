#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test simultaneous subspace bounds against dense solves and fresh RESPACK runs."""
import argparse
import os
from pathlib import Path
import shlex
import struct
import tempfile

import numpy as np

from test_chiqw_bands import fixture, scan, w4
from test_probe_eps_gpu import fractional
from test_screening_chain import wannier
import probe_subspace as sub


def check_limits(xp):
    rng = np.random.default_rng(7053)
    worst = np.inf
    for i in range(60):
        n = 7+i % 11
        d, count = 2+i % 4, 1+i % 5

        def z(m):
            return rng.normal(size=(n, m))+1j*rng.normal(size=(n, m))

        floor = rng.uniform(.25, 1.)
        w, k = z(3), z(n)
        a = floor*np.eye(n)+w@w.conj().T/n+.5*(k-k.conj().T)
        x = z(d*count)
        u = np.linalg.solve(a, x)
        v = np.linalg.solve(a.conj().T, x)
        # Compare unequal residual scales and deliberately dependent fields.
        if i % 2:
            for t in (x, u, v):
                t[:, d-1::d] = t[:, ::d]
        y = u+10.**(i % 6-4)*z(x.shape[1])
        q = v+10.**(-(i % 7))*z(x.shape[1])
        yz, ayaz = np.hstack((y, q)), np.hstack((a@y, a.conj().T@q))
        mid, err, p, s, t, _ = sub.measure(xp.asarray(x), xp.asarray(yz), xp.asarray(ayaz), d, floor, xp)
        exact = np.zeros((d, d), complex)
        for j in range(count):
            sl = slice(j*d, (j+1)*d)
            exact += x[:, sl].conj().T@(u[:, sl]-x[:, sl])
        exact = .5*(exact.real+exact.real.T)
        np.testing.assert_allclose(err, (t*p+s/t)/(4*floor), rtol=2.e-15)
        assert np.trace(err) <= np.trace(p+s)/(4*floor)+1.e-11
        for sign in (-1, 1):
            worst = min(worst, np.linalg.eigvalsh(err+sign*(mid-exact))[0])
    assert worst > -2.e-11
    print('60 complex nonnormal subspaces passed, minimum margin', worst, flush=True)


def rephase(path):
    data = bytearray(path.read_bytes())
    off = 12
    while off < len(data):
        size, = struct.unpack_from('<i', data, off)
        assert size > 0 and size % 48 == 0
        item = np.frombuffer(data, dtype='<c16', offset=off+4, count=size//16).reshape(3, -1)
        item *= np.array([1., .6+.8j, 1j])[:, None]
        off += size+8
    path.write_bytes(data)


def verify(row, value):
    c = np.array(row['center_eV'])
    e = np.array(row['radius_eV'])
    lo, hi = row['unit_mixture_range_eV']
    for sign in (-1, 1):
        assert np.linalg.eigvalsh(e+sign*(c-value))[0] >= -2.e-11
    spec = np.linalg.eigvalsh(value)
    assert lo-2.e-11 <= spec[0] <= spec[-1] <= hi+2.e-11
    assert abs(row['half_width_meV']-1000*np.linalg.norm(e, 2)) < 1.e-10


def comparison(low, high, helper, folder, xp):
    basis = folder/'basis.npy'
    c = np.zeros((4, 3, 3), complex)
    c[0, 0, 0] = c[1, 1, 1] = 1.
    c[2, 0, 1] = c[2, 1, 0] = .5
    c[3, 0, 1], c[3, 1, 0] = -.5j, .5j
    for bad in (c[0], c[:0], c[:2, :2, :2], np.zeros_like(c), c*1j, c*np.nan):
        np.save(basis, bad)
        try:
            sub.coefficients(basis, 3)
        except ValueError:
            continue
        raise AssertionError('Accepted malformed density basis')
    np.save(basis, c)

    def form(t):
        m = np.einsum('aij,ijkl,bkl->ab', c, t, c).real
        return (m+m.T)*.5

    a, b = [w4.run(p, [3]*3, xp=np) for p in (low, high)]
    v, x, y = form(a['V']), form(a['W']), form(b['W'])
    assert abs(x[0, 3]) > 1.e-6 and np.max(abs(y-x)) > 1.e-5
    for iterations, mixed in ((0, False), (3, False), (3, True)):
        data = sub.run(low, [3]*3, 2.71, helper, basis, iterations=iterations, goal_meV=1.e-7,
                       field_batch=5, batch=2, gemm_batch=3, stream_orbitals=bool(iterations),
                       dielectric_columns=4 if iterations else 0, gcr=iterations, xp=xp, gcr_single=mixed,
                       state_cache_mib=0 if mixed else None)
        assert all(('state_cache' in block) == mixed for block in data['blocks'])
        assert data.get('gcr_single', False) is mixed
        if mixed:
            images = sum(v['target']['gcr_single_images'] for b in data['blocks'] for v in b['directions'])
            assert images > 0
            print('Mixed basis GCR search images', images)
        np.testing.assert_allclose(data['bare_eV'], v, atol=1.e-11, rtol=0.)
        np.testing.assert_allclose(data['saved_eV'], x, atol=1.e-11, rtol=0.)
        verify(data['source'], x)
        verify(data['target'], y)
        verify(data['change'], y-x)
        assert data['complete'] and len(data['blocks']) == 6 and data['goal_reached'] == bool(iterations)
        print('Unit mixtures', iterations, data['change']['unit_mixture_range_eV'],
              'half-width (meV)', data['change']['half_width_meV'], flush=True)
    # A single density and the equal-cutoff case exercise the compact
    # source with a zero-charge basis. This subrun only covers Gamma.
    np.save(basis, c[3:])
    part = sub.run(low, [3]*3, 1.64, helper, basis, q=1, field_batch=3, final_batch=2,
                   batch=1, gemm_batch=7, xp=xp)
    assert part['gemm_batch'] == 7
    assert not part['complete'] and part['charges'] == [0.]
    verify(part['change'], np.zeros((1, 1)))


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
    check_limits(xp)
    for key in list(os.environ):
        if key.startswith('RESPACK_'):
            del os.environ[key]
    with tempfile.TemporaryDirectory() as work:
        base = Path(work)
        sym = base/'symmetry'
        fixture(sym)
        wannier(sym)
        fractional(sym)
        rephase(sym/'dir-wan/dat.wan')
        inp = (sym/'input.in').read_text()
        for name, value in [('low', '1.64'), ('high', '2.71')]:
            scan.run(sym, inp.replace('2.71', value), args.program, shlex.split(args.launcher),
                     base/name, [10])
        comparison(base/'low/b10', base/'high/b10', helper, base, xp)
    print('Matrix-free subspace checks passed', xp.__name__)


if __name__ == '__main__':
    main()
