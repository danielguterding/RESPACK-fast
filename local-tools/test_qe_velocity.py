#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Complex NC test with two species, three atoms and nontrivial stars."""
import argparse
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'util'))
from qe_velocity import run
from scan_bands import digest, velocity_hash


def fixture(root):
    rng = np.random.default_rng(42)
    wave, tables = root/'dir-wfn', root/'nc'
    wave.mkdir()
    tables.mkdir()
    cell = np.array([[5., 0., 0.], [0., 3., 4.], [0., -5.6, 4.2]])
    rec = 2*np.pi*np.linalg.inv(cell.T)
    pos = np.array([[.2, .5, .8], [.1, -.4, .5], [1.1, .7, .125]])
    op = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rot = rec.T@op@np.linalg.inv(rec.T)
    q = np.array([[0., 0., 0.], [1/3, 0., 0.], [1/3, 1/3, 0.]])
    sizes = [11, 12, 13]
    n = 8
    step = 5.e-5
    ds = [[[.4]], [[1., -.3], [-.3, .7]], [[.6, .2], [.2, -.8]]]
    with (tables/'atoms.bin').open('wb') as f:
        f.write(struct.pack('<4s6id', b'QENC', 1, len(q), 3, 2, 5, 3, step))
        cell.astype('<f8').tofile(f)
        np.array([2, 1, 2, 1, 1, 4, 2, 0], '<i4').tofile(f)
        pos.astype('<f8').tofile(f)
        for d in ds:
            np.asarray(d, '<f8').tofile(f)
    np.savetxt(wave/'dat.lattice', cell)
    np.savetxt(wave/'dat.sample-k', np.r_[len(q), q.ravel()])
    np.savetxt(wave/'dat.nkm', sizes, fmt='%d')
    np.savetxt(wave/'dat.symmetry', np.r_[2, 1, np.eye(3).ravel(), 0, 0, 0,
                                         op.T.ravel(), 0, 0, 0], fmt='%d')
    np.savetxt(wave/'dat.eigenvalue', np.r_[n, np.tile(np.arange(n), len(q))])
    targets = np.empty((len(q), 2, n, n, 3), complex)

    def random(*shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)

    with (wave/'dat.wfn').open('wb') as f, (wave/'dat.kg').open('w') as gf:
        f.write(struct.pack('<iii', 4, 1, 4))
        for k, (frac, size) in enumerate(zip(q, sizes), 1):
            g = np.column_stack([rng.permutation(size)-size//2, rng.integers(-2, 3, (size, 2))])
            print(size, file=gf)
            np.savetxt(gf, g, fmt='%d')
            x = np.linalg.qr(random(size, n))[0]
            for state in x.T:
                f.write(struct.pack('<i', size*16)+state.astype('<c16').tobytes()+struct.pack('<i', size*16))
            base, slopes, cubic = random(3, size)*.1, random(3, 3, size)*.2, random(3, 3, size)*.4
            with (tables/f'beta{k}.bin').open('wb') as b:
                b.write(struct.pack('<3i3d', k, size, 3, *frac))
                g.astype('<i4').tofile(b)
                b.write(struct.pack('<d', 1.e-15))
                base.astype('<c16').tofile(b)
                for axis in range(3):
                    for h in (step, 2*step):
                        (slopes[axis]+h**2*cubic[axis]).astype('<c16').tofile(b)
            for axis in range(3):
                # Full dense nonlocal operator. Include displacements of the
                # atomic phases and differentiate the product, not the factors.
                def potential(t):
                    vec = base+slopes[axis]*t+cubic[axis]*t**3
                    kshift = t*np.linalg.inv(rec)[axis]
                    v = np.zeros((size, size), complex)
                    for r, d, raw in zip(pos, ds, (vec[2:], vec[:2], vec[:2])):
                        beta = np.exp(-2j*np.pi*((g+frac+kshift)@r))[:, None]*raw.T
                        v += beta@d@beta.conj().T
                    return x.conj().T@v@x/2
                h = 2.e-4
                fd = (potential(-2*h)-8*potential(-h)+8*potential(h)-potential(2*h))/(12*h)
                targets[k-1, 0, :, :, axis] = (x.conj().T@np.diag(g@rec[:, axis])@x).T
                targets[k-1, 1, :, :, axis] = fd.T
    return rot, targets

def rejected(call, fragment):
    try:
        call()
    except ValueError as exc:
        if fragment in str(exc):
            return
        raise
    raise AssertionError(f'Expected rejection: {fragment}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cupy', action='store_true')
    if parser.parse_args().cupy:
        import cupy as xp
    else:
        xp = np
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        rot, target = fixture(root)
        mesh = [3, 3, 1]
        tables = root/'nc'
        worst = 0.
        for n, m, bands, panel in [(8, 8, 8, 5), (7, 3, 3, 1), (6, 2, 4, 3)]:
            out = root/f'case-{n}'
            report = run(root, tables, out, mesh, m, bands=n, final_batch=bands, projector_batch=panel, xp=xp)
            path = out/'velocity.bin'
            assert velocity_hash(path, 3, n) == report['velocity_sha256'] == digest(path)
            with path.open('rb') as f:
                assert struct.unpack('<5i', f.read(20)) == (1, n, m, 3, 9)
                order = np.fromfile(f, '<i4', 18).reshape(-1, 2)
                r = np.fromfile(f, '<f8', 81).reshape(-1, 3, 3).transpose(0, 2, 1)
                values = np.fromfile(f, '<c16').reshape(3, 2, m, n, 3)
            np.testing.assert_array_equal(order[:, 0], np.repeat([1, 2, 3], [1, 4, 4]))
            np.testing.assert_array_equal(order[:, 1], [1]+[1, -1]*4)
            np.testing.assert_allclose(r, [np.eye(3)]+[np.eye(3), -np.eye(3), rot, -rot]*2,
                                       atol=1.e-14, rtol=0.)
            err = np.max(abs(values-target[:, :, :m, :n]))
            assert err < 2.e-11, err
            worst = max(worst, err)

        def attempt(folder, **kwargs):
            return run(root, tables, root/folder, mesh, 3, xp=xp, **kwargs)
        rejected(lambda: attempt('batch', final_batch=2), 'final-batch')
        rejected(lambda: attempt('bands', bands=9), 'bands')
        mods = [
            ('atoms.bin', 108+4*5, '<i', 0, 'Overlapping'),
            ('atoms.bin', 108+4*8+9*8+2*8, '<d', .88, 'Nonsymmetric'),
            ('beta1.bin', 36, '<i', 200, 'plane-wave'),
            ('beta1.bin', 36+3*11*4, '<d', .01, 'projector check'),
            ('beta2.bin', 44+3*12*4+16*12*3, '<d', 2., 'step changes'),
            ('beta3.bin', 12, '<d', np.nan, 'nonfinite'),
        ]
        for i, (name, offset, fmt, value, msg) in enumerate(mods):
            path = tables/name
            original = path.read_bytes()
            new = bytearray(original)
            struct.pack_into(fmt, new, offset, value)
            path.write_bytes(new)
            folder = f'bad-{i}'
            rejected(lambda: attempt(folder), msg)
            assert not (root/folder/'velocity.bin').exists()
            path.write_bytes(original)
        print(f'{xp.__name__} NC velocities, maximum matrix error {worst:.3g}, rejected 8 invalid inputs')


if __name__ == '__main__':
    main()
