#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test the solver against an independent Fourier matrix and complete eigensystem."""
import argparse
from itertools import product
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

from test_chiqw_bands import record, scan
from test_qe_velocity import rejected
from nc_operator import Hamiltonian, point, potential
from qe_extend_bands import assemble, solve, Source
import qe_velocity


def fixture(root):
    """Two off-center atoms with dense nonlocal couplings in a skew cell."""
    w, f = root/'dir-wfn', root/'nc'
    w.mkdir()
    f.mkdir()
    mesh = [3, 1, 1]
    cell = np.array([[6., .3, -.4], [0., 4.3, .7], [.8, -.5, 5.]])
    rec = 2*np.pi*np.linalg.inv(cell.T)
    q = np.array([[0., 0., 0.], [1/3, 0., 0.]])
    positions = np.array([[.15, .27, .32], [.43, -.2, .08]])
    d = np.array([[1., .17], [.17, -.8]], dtype='<f8')
    rng = np.random.default_rng(2781)
    np.savetxt(w/'dat.lattice', cell)
    np.savetxt(w/'dat.sample-k', np.r_[len(q), q.ravel()])
    (w/'dat.symmetry').write_text('1\n1\n1 0 0 0 1 0 0 0 1\n0 0 0\n')
    (w/'dat.bandcalc').write_text('50\n0\n0\n')
    g = np.array(list(product(range(-2, 3), repeat=3)))
    np.savetxt(w/'dat.nkm', [len(g)]*2, fmt='%d')
    local = rng.normal(size=(6, 7, 8))*.2
    with (f/'potential.bin').open('wb') as b:
        b.write(struct.pack('<4s5i', b'QEHL', 1, *local.shape[::-1], 2))
        cell.astype('<f8').tofile(b)
        local.astype('<f8').tofile(b)
    with (f/'atoms.bin').open('wb') as b:
        b.write(struct.pack('<4s6id', b'QENC', 1, 2, 2, 1, 4, 2, 5.e-5))
        cell.astype('<f8').tofile(b)
        np.array([2, 1, 1, 2, 0], '<i4').tofile(b)
        positions.astype('<f8').tofile(b)
        d.tofile(b)
        d.tofile(b)
    r = np.indices(local.shape).reshape(3, -1)[::-1].T/np.array(local.shape[::-1])
    exact, dense, n = [], [], 7
    with (w/'dat.wfn').open('wb') as states, (w/'dat.kg').open('w') as basis:
        record(states, struct.pack('<i', 1))
        for k, frac in enumerate(q, 1):
            rng.shuffle(g)
            print(len(g), file=basis)
            np.savetxt(basis, g, fmt='%d')
            t = ((g+frac)@rec)**2
            t = t.sum(axis=1)
            fourier = np.exp(2j*np.pi*(r@g.T))/np.sqrt(len(r))
            h = np.diag(t)+(fourier.conj().T*local.ravel())@fourier
            def random(m):
                return rng.normal(size=(m, len(g)))+1j*rng.normal(size=(m, len(g)))
            beta = random(2)*.08
            for site in positions:
                b = beta.T*np.exp(-2j*np.pi*((g+frac)@site))[:, None]
                h += b@d@b.conj().T
            dense.append(h)
            with (f/f'beta{k}.bin').open('wb') as b:
                b.write(struct.pack('<3i3d', k, len(g), 2, *frac))
                g.astype('<i4').tofile(b)
                b.write(struct.pack('<d', 1.e-15))
                beta.astype('<c16').tofile(b)
                for _ in range(3):
                    derivative = random(2).astype('<c16')
                    derivative.tofile(b)
                    derivative.tofile(b)
            with (f/f'action{k}.bin').open('wb') as b:
                b.write(struct.pack('<3i3d', k, len(g), 4, *frac))
                g.astype('<i4').tofile(b)
                t.astype('<f8').tofile(b)
                x = random(4)
                x /= np.linalg.norm(x, axis=1)[:, None]
                x.astype('<c16').tofile(b)
                (x@h.T).astype('<c16').tofile(b)
            e, states_k = np.linalg.eigh(h)
            exact.append(e)
            for x in states_k[:, :n].T:
                record(states, x.astype('<c16').tobytes())
    exact = np.array(exact)
    np.savetxt(w/'dat.eigenvalue', np.r_[n, exact[:, :n].ravel()/2])
    return f, exact, dense, mesh

def test(root, xp):
    f, ref, matrices, mesh = fixture(root)
    src = Source(root, f)
    local = potential(f, 2, src.cell)
    parts = [root/'first', root/'second']
    n = 12
    h_error = 0.
    for k, part in enumerate(parts, 1):
        g, x = src.states(k)
        p = point(f, k, src.q[k-1], g, src.cell, local.shape, src.nk)
        op = Hamiltonian(p, local, xp, 5)
        h_error = max(h_error, max(op.validate(p)))
        value = op(xp.asarray(x))
        np.testing.assert_allclose(value if xp is np else xp.asnumpy(value), x@matrices[k-1].T,
                                   atol=1.e-12, rtol=0.)
        solve(root, f, part, k, n, keep=7, guard=14, batch=4, warm=12 if k == 1 else 0,
              tolerance=1.e-8, refine=90, log=False, xp=xp)
    folder = root/'extended'
    rejected(lambda: assemble(root, f, folder, parts[:1]), 'Missing')
    rejected(lambda: assemble(root, f, folder, [parts[0]]*2), 'Missing')
    rejected(lambda: assemble(root, f, folder, parts, min_gap=100.), 'separated edge')
    for path in (f/'beta2.bin', parts[0]/'states.bin', src.wave/'dat.wfn'):
        raw = path.read_bytes()
        path.write_bytes(raw[:-1]+bytes([raw[-1] ^ 1]))
        rejected(lambda: assemble(root, f, folder, parts), 'Mismatched')
        path.write_bytes(raw)
    path = parts[0]/'point.json'
    raw = path.read_bytes()
    obj = json.loads(raw)
    obj['new']['residual_Ry'][-1] = 1.
    path.write_text(json.dumps(obj))
    rejected(lambda: assemble(root, f, folder, parts), 'direct residual')
    obj = json.loads(raw)
    obj['energy_Ry'][1] += 1.e-10
    path.write_text(json.dumps(obj))
    rejected(lambda: assemble(root, f, folder, parts), 'Changed point manifest')
    path.write_bytes(raw)
    if folder.exists():
        raise AssertionError('Early publication after failed check')
    info = assemble(root, f, folder, parts[::-1])
    other = Source(folder, f)
    error = np.max(abs(ref[:, :n]-2*other.energy))
    assert error < 1.e-11 and info['prefix_sha256'] == scan.digest(src.wave/'dat.wfn')
    for k in (1, 2):
        _, old = src.states(k)
        _, x = other.states(k)
        np.testing.assert_array_equal(x[:len(old)], old)
        assert np.max(np.linalg.norm(x@matrices[k-1].T-x*ref[k-1, :n, None], axis=1)) < 1.e-8

    prev, new, fresh = (root/name for name in ('v7', 'v12', 'direct'))
    qe_velocity.run(root, f, prev, mesh, 3, xp=xp)
    qe_velocity.run(folder, f, new, mesh, 3, xp=xp, extend=prev, final_batch=4)
    qe_velocity.run(folder, f, fresh, mesh, 3, xp=xp)
    def table(d):
        return np.fromfile(d/'velocity.bin', '<c16', offset=20+80*3)
    v_error = np.max(abs(table(new)-table(fresh)))
    assert v_error < 1.e-11 and scan.velocity_hash(new/'velocity.bin', 2, 7) == scan.digest(prev/'velocity.bin')
    for path, msg in [(prev/'velocity.bin', 'Changed parent table'),
                      (other.wave/'dat.wfn', 'Changed orbitals'), (f/'atoms.bin', 'Changed orbitals')]:
        raw = path.read_bytes()
        j = 300 if path.parent == prev else 128
        path.write_bytes(raw[:j]+bytes([raw[j] ^ 1])+raw[j+1:])
        rejected(lambda: qe_velocity.run(folder, f, root/'bad', mesh, 3, extend=prev), msg)
        path.write_bytes(raw)
    print(f'{xp.__name__} maximum errors in operator {h_error:.5g}, spectrum {error:.5g}, velocities {v_error:.5g}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cupy', action='store_true')
    if parser.parse_args().cupy:
        import cupy as xp
    else:
        xp = np
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp), xp)
