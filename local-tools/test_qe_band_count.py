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
    with tempfile.TemporaryDirectory() as tmp:
        small(Path(tmp).resolve(), xp)
    if all(args):
        with tempfile.TemporaryDirectory() as tmp:
            silicon(Path(tmp).resolve(), opt, xp)
