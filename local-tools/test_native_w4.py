#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the native calc_w4 tensor with a supercell FFT on the same grid."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from test_chiqw_bands import fixture, record, w4
from test_probe_eps_gpu import fractional


def sample(root, denominator):
    fixture(root)
    fractional(root, denominator)
    (root/'dir-wan/dat.wan-center').write_text('centers\nxyz\n'+'0 0 0\n'*3)
    eps = root/'dir-eps'
    eps.mkdir()
    (eps/'dat.chi_cutoff').write_text('2.71\n')
    (eps/'dat.wgrid').write_text('1\n'+f'{0.:15.10f}{0.:15.10f}\n')
    points = np.loadtxt(root/'dir-wfn/dat.sample-k', skiprows=1)
    for i, q in enumerate(points, 1):
        folder = eps/f'q{i:03d}'
        folder.mkdir()
        (folder/'dat.log.400').touch()
        np.savetxt(folder/'dat.sq', q[None])
        for j in range(3 if i == 1 else 1):
            (folder/f'dat.epsqw.{600+j}').touch()
    stars, _, _ = w4.geometry(root, np.array([3]*3))
    rng = np.random.default_rng(451)
    for star in stars:
        n = len(star.keep)
        for path in star.blocks:
            x = rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))
            # Deliberately nonsymmetric to distinguish transpose from adjoint.
            a = .5*np.eye(n)+.06*x
            with path.open('wb') as out:
                record(out, a.astype('<c16').tobytes(order='F'))


def tensor(output, label):
    a = np.full((3,)*4, np.nan)
    block = output.split(f'- {label} 4-center at R=0')[1].split('-----\n', 1)[1]
    for line in block.splitlines()[:a.size]:
        *indices, value = line.split()
        assert len(indices) == 4 and all(1 <= int(i) <= 3 for i in indices)
        a[tuple(int(i)-1 for i in indices)] = float(value)
    assert np.isfinite(a).all()
    return a


def native(program, root):
    return subprocess.run([program], input='&param_calc_int\n calc_ifreq=1\n/\n',
                          cwd=root, text=True, capture_output=True)


def compare(program, root, denominator):
    sample(root, denominator)
    job = native(program, root)
    if job.returncode or '- Screened 4-center at R=0' not in job.stdout:
        raise RuntimeError(job.stdout[-1000:]+job.stderr)
    grid = [int(re.search(rf'nw{d}2=\s*(\d+)', job.stdout)[1]) for d in 'xyz']
    other = w4.run(root, [3]*3, grid=grid, allow_alias=True)
    err = [np.max(abs(tensor(job.stdout, title)-other[key].real))
           for title, key in [('Bare', 'V'), ('Screened', 'W')]]
    print(f'nnp={denominator}, grid={grid}, max V error {err[0]:.6g}, W error {err[1]:.6g} eV')
    return err


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program', type=Path)
    program = parser.parse_args().program.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        errors = [compare(program, Path(tmp)/str(d), d) for d in (1, 2, 3)]
        root = Path(tmp)/'3'
        sym = root/'dir-wfn/dat.symmetry'
        lines = sym.read_text().splitlines()
        for bad in (0, -3):
            lines[1] = str(bad)
            sym.write_text('\n'.join(lines)+'\n')
            if not native(program, root).returncode:
                raise AssertionError('Accepted invalid symmetry denominator')
    np.testing.assert_array_less(errors, np.tile([1.e-9, 2.e-7], (3, 1)))


if __name__ == '__main__':
    main()
