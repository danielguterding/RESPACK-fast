#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test external Gamma velocities including time reversal and a band extension."""
import argparse
import os
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile

import numpy as np

from test_chiqw_bands import direct, fixture, scan, w4


CHANGE = np.array([-.65, .05, .28])


def write_table(source, path, wrong=False, bands=10):
    """Kinetic reference in the synthetic basis and a known anisotropic change."""
    root = source/'dir-wfn'
    stars = [(1, 1)]+[(k, sign) for k in range(2, 15) for sign in (1, -1)]
    with path.open('wb') as out, (root/'dat.wfn').open('rb') as f, (root/'dat.kg').open() as indices:
        if f.read(12) != struct.pack('<iii', 4, 1, 4):
            raise ValueError('Unexpected fixture header')
        out.write(struct.pack('<5i', 1, bands, 4, 14, len(stars)))
        np.array(stars, dtype='<i4').tofile(out)
        np.array([sign*np.eye(3) for _, sign in stars], dtype='<f8').tofile(out)
        for _ in range(14):
            count = int(indices.readline())
            g = np.loadtxt(indices, max_rows=count)
            w = np.stack([np.concatenate(list(w4.chunks(f, count))) for _ in range(10)])
            # Lattice 2 pi I gives reciprocal vectors in integer units.
            p = np.einsum('jg,gd,ig->jid', w[:4], g, w.conj())
            p = p[:, :bands]
            np.stack([p+int(wrong), p*CHANGE]).astype('<c16').tofile(out)


def check(original, shifted, limit):
    def matrix(path, n):
        with path.open('rb') as f:
            return np.concatenate(list(w4.chunks(f, n*n))).reshape((n, n), order='F')
    err, count = 0., 0
    stars = w4.geometry(original, np.array([3]*3))[0]
    for star in stars:
        n = len(star.keep)
        for axis, path in enumerate(star.blocks):
            expected = matrix(path, n)
            if len(star.blocks) == 3:
                # The correction scales the head amplitude by 1+CHANGE.
                # Apply D(A-I)D to the dielectric *before* inversion.
                k = np.flatnonzero(star.norm2[star.keep] == 0).item()
                scale = np.ones(n)
                scale[k] += CHANGE[axis]
                eye = np.eye(n)
                a = np.linalg.inv(expected)
                moved = np.linalg.inv(eye+(a-eye)*np.outer(scale, scale))
                if not np.max(abs(moved-expected)) > 1.e-5:
                    raise AssertionError('No signal in Gamma test')
                expected = moved
            actual = matrix(shifted/path.relative_to(original), n)
            delta = np.max(abs(actual-expected))
            if not 0 <= delta < limit:
                raise AssertionError(f'Velocity mismatch in {path}, max error {delta}')
            err, count = max(err, delta), count+1
    if count != 16:
        raise AssertionError('Missing dielectric outputs')
    print(f'External velocity vs scaled reference, maximum over {count} blocks {err:.6g}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program', type=Path)
    parser.add_argument('--launcher', default='')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    program, launcher = args.program.resolve(strict=True), shlex.split(args.launcher)
    os.environ.pop('RESPACK_VELOCITY_FILE', None)
    if args.gpu:
        os.environ.update(RESPACK_GPU_HEAD='1', RESPACK_GPU_GEMM='fp64')
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        states = base/'states'
        fixture(states, 10, args.gpu)
        template = (states/'input.in').read_text()
        reference = base/'original'
        direct(states, reference, program, launcher, template)
        path, small = base/'velocity.bin', base/'prefix.bin'
        write_table(states, small, bands=6)
        os.environ['RESPACK_VELOCITY_FILE'] = str(small.resolve())
        scan.run(states, template, program, launcher, base/'lower', [6])
        parent = base/'lower/b6'
        write_table(states, path)
        os.environ['RESPACK_VELOCITY_FILE'] = str(path.resolve())
        prefix = scan.velocity_hash(small, 14, 6)
        if scan.velocity_hash(path, 14, 6) != prefix:
            raise AssertionError('Changed prefix under a pure band extension')
        original = path.read_bytes()
        # Perturb one byte of the star table, a rotation, the first velocity,
        # and the last shared component of band six at the last k.
        for index in (20, 20+8*27, 20+80*27, len(original)-48*4-1):
            changed = bytearray(original)
            changed[index] ^= 1
            path.write_bytes(changed)
            if scan.velocity_hash(path, 14, 6) == prefix:
                raise AssertionError(f'Ignored a shared byte at {index}')
        changed = bytearray(original)
        changed[-1] ^= 1
        path.write_bytes(changed)
        if scan.velocity_hash(path, 14, 6) != prefix:
            raise AssertionError('Compared data outside the prefix')
        path.write_bytes(original[:-1])
        try:
            scan.velocity_hash(path, 14, 6)
        except ValueError:
            pass
        else:
            raise AssertionError('Accepted a short velocity table')
        path.write_bytes(original)
        scan.run(states, template, program, launcher, base/'shifted', [10], parent=parent)
        check(reference, base/'shifted/b10', 1.e-10)
        write_table(states, path, wrong=True)
        try:
            scan.previous(parent, states, template, program, 10)
        except ValueError as exc:
            if 'Common states' not in str(exc):
                raise
        else:
            raise AssertionError('Reused a different velocity file')
        try:
            direct(states, base/'bad', program, launcher, template)
        except subprocess.CalledProcessError:
            if 'velocity: kinetic check failed' not in (base/'bad/log').read_text():
                raise
        else:
            raise AssertionError('Accepted kinetic elements in the wrong gauge')
    print('Velocity checks passed')


if __name__ == '__main__':
    main()
