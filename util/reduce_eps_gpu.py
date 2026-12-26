#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Recover smaller static RESPACK dielectric cutoffs from a completed inverse.

Apply a Schur complement on one GPU per invocation. Keep the three Gamma
directions separate. NumPy provides a small-system reference backend.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import struct

import numpy as np

from calc_w4_gpu import Z, clear, geometry, host, inverse, numbers, require


def reduce_block(matrix, keep, xp=np):
    """Given X=A^-1, compute (A_LL)^-1 without assuming Hermitian symmetry."""
    keep = np.asarray(keep)
    n = len(matrix)
    require(matrix.shape == (n, n) and matrix.dtype == xp.complex128 and
            keep.dtype == bool and keep.shape == (n,) and keep.any(),
            'Need a complex128 square inverse and a nonempty boolean mask')
    require(bool(xp.isfinite(matrix).all()), 'Nonfinite inverse')
    if keep.all():
        return matrix, dict(before=n, after=n, rhs_F=0., residual_F=0.)
    lo, hi = xp.asarray(np.flatnonzero(keep)), xp.asarray(np.flatnonzero(~keep))
    d = matrix[hi[:, None], hi]
    c = matrix[hi[:, None], lo]
    if xp is np:
        y = xp.linalg.solve(d, c)
    else:
        import cupyx
        with cupyx.errstate(linalg='raise'):
            y = xp.linalg.solve(d, c)
    size = float(xp.linalg.norm(c))
    residual = float(xp.linalg.norm(d @ y - c))
    require(np.isfinite(size) and 0 <= residual <= 1.e-10*max(1., size),
            'Unreliable Schur solve')
    del d, c
    result = matrix[lo[:, None], lo] - matrix[lo[:, None], hi] @ y
    require(bool(xp.isfinite(result).all()), 'Nonfinite reduced inverse')
    return result, dict(before=n, after=len(lo), rhs_F=size, residual_F=residual)


def write_matrix(path, matrix, xp=np, limit=2147483639):
    """Write one column-major gfortran record, including split complex values."""
    require(0 < limit <= 2147483639 and matrix.ndim == 2 and
            matrix.shape[0] == matrix.shape[1] > 0 and matrix.dtype == xp.complex128,
            'Invalid record or subrecord size')
    total = int(matrix.size)*Z.itemsize
    chunk = max(1, (8 << 20)//(len(matrix)*Z.itemsize))
    sha = hashlib.sha256()
    with path.open('xb') as f:
        def emit(data):
            f.write(data)
            sha.update(data)

        written = 0
        left = 0
        for start in range(0, len(matrix), chunk):
            strip = xp.ascontiguousarray(matrix[:, start:start+chunk].T)
            data = memoryview(np.asarray(host(xp, strip), dtype=Z)).cast('B')
            while data:
                if not left:
                    size = left = min(total-written, limit)
                    emit(struct.pack('<i', -size if written+size < total else size))
                count = min(left, len(data))
                emit(data[:count])
                data = data[count:]
                written += count
                left -= count
                if not left:
                    emit(struct.pack('<i', size if written == size else -size))
        require(written == total and left == 0, 'Incomplete matrix output')
    return sha.hexdigest()


def run(root, output, mesh, cutoffs, xp=np):
    root = root.resolve(strict=True)
    mesh = np.asarray(mesh, dtype=np.int64)
    require(mesh.shape == (3,) and mesh.min() > 0, 'Invalid mesh')
    source = root/'dir-eps'
    upper, = numbers(source/'dat.chi_cutoff')
    cuts = list(map(float, cutoffs))
    require(cuts and all(np.isfinite(cuts)) and 0 < cuts[-1] <= cuts[0] < upper and
            sorted(set(cuts), reverse=True) == cuts,
            'Use strictly decreasing positive cutoffs below the source cutoff')
    stars, _, _ = geometry(root, mesh)
    # A threshold on a shell could change the accepted set under rounding
    # between the Fortran and NumPy reciprocal metric evaluations.
    for star in stars:
        for cut in cuts:
            values = star.norm2[star.keep]
            require(values.min() <= cut, 'A cutoff would remove a whole star')
            require(np.min(abs(values-cut)) > 1.e-11*max(1., cut),
                    'Cutoff too close to a reciprocal shell, shift it slightly')

    output.mkdir()
    dirs = []
    for cut in cuts:
        folder = output/('e'+str(cut).removesuffix('.0'))
        eps = folder/'dir-eps'
        eps.mkdir(parents=True)
        for name in ('dir-wfn', 'dir-wan'):
            if (root/name).is_dir():
                (folder/name).symlink_to((root/name).resolve(strict=True), target_is_directory=True)
        for name in ('dat.wgrid', 'dat.ttrhdrn'):
            if (source/name).is_file():
                shutil.copyfile(source/name, eps/name)
        (eps/'dat.chi_cutoff').write_text(str(cut)+'\n')
        dirs.append(eps)
    report = dict(source=str(root), source_Ry=float(upper), cutoffs_Ry=cuts,
                  mesh=mesh.tolist(), backend=xp.__name__, blocks=[])
    for iq, star in enumerate(stars, 1):
        for eps in dirs:
            dest = eps/f'q{iq:03d}'
            dest.mkdir()
            shutil.copyfile(source/dest.name/'dat.sq', dest/'dat.sq')
        for path in star.blocks:
            name = path.relative_to(source)
            block = dict(path=str(name), steps=[])
            # Reducing an average inverse is in general incorrect at Gamma.
            matrix = inverse(replace(star, blocks=[path]), xp)
            shell = star.norm2[star.keep]
            for cut, eps in zip(cuts, dirs):
                mask = shell <= cut
                matrix, info = reduce_block(matrix, mask, xp)
                shell = shell[mask]
                sha = write_matrix(eps/name, matrix, xp)
                block['steps'].append(dict(**info, cutoff_Ry=cut, sha256=sha))
            report['blocks'].append(block)
            del matrix
            clear(xp)
        print(f'Processed star {iq} of {len(stars)}', flush=True)
    # Completion marker. A failed operation leaves its new directory for inspection.
    with (output/'reduction.json').open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Existing static run with dir-wfn and dir-eps')
    parser.add_argument('output', type=Path, help='New directory for all cutoff subdirectories')
    parser.add_argument('--mesh', nargs=3, type=int, required=True, help='Full Gamma-centered mesh')
    parser.add_argument('--cutoffs', nargs='+', type=float, required=True, help='Descending values in Ry')
    parser.add_argument('--cpu', action='store_true', help='Use NumPy for small reference tests')
    args = parser.parse_args()
    xp = np
    if not args.cpu:
        import cupy as xp
    report = run(args.run, args.output, args.mesh, args.cutoffs, xp)
    print('Maximum solve residual', max(s['residual_F'] for b in report['blocks'] for s in b['steps']))


if __name__ == '__main__':
    main()
