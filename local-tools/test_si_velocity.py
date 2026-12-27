#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Optional end-to-end NC regression using an installed QE and a local Si UPF."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

from test_chiqw_bands import record, scan, w4
import qe_velocity
import update_velocity


def process(root, label, cmd):
    p = subprocess.run(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode or (label != 'converter' and 'JOB DONE.' not in p.stdout):
        raise RuntimeError(f'{label} failed\n{p.stdout[-3000:]}')
    return p.stdout


def screen(root, program, launcher, xp):
    # Artificial exclusion for a numerical test. No Wannierization or W4
    # calculation is needed here. The update only reads the orbital count.
    wan = root/'dir-wan'
    wan.mkdir()
    (wan/'dat.ns-nb').write_text('3 2\n'*27)
    (wan/'dat.umat').write_text('1\n'+'(0.6,0.0)\n(0.8,0.0)\n'*27)
    with (wan/'dat.wan').open('wb') as f:
        record(f, struct.pack('<i', 1))
    gpu = xp is not np
    if gpu:
        os.environ.update(RESPACK_GPU_HEAD='1', RESPACK_GPU_GEMM='fp64')
    template = ('&param_chiqw\n flg_cRPA=1\n Ecut_for_eps=2.71\n Num_freq_grid=1\n'
                ' shift_ef=0.25\n flg_fast=1\n fast_mem_mb=32.0\n fast_gemm_sp=0\n'
                f' fast_fft_sp=0\n fast_wfn_sp=0\n flg_gpu={int(gpu)}\n/\n')
    scan.run(root, template, program, launcher, root/'kinetic', [8])
    vel = root/'vel/velocity.bin'
    os.environ['RESPACK_VELOCITY_FILE'] = str(vel)
    scan.run(root, template, program, launcher, root/'fresh', [8])
    kinetic, fresh, updated = root/'kinetic/b8', root/'fresh/b8', root/'updated'
    grid = np.array([3]*3)
    update_velocity.run(kinetic, vel, updated, grid, program.with_name('calc_chiqw_weights'),
                        xp=xp, batch=3, field_batch=4, final_batch=2, dielectric_columns=4)
    worst, signal, blocks = 0., 0., 0
    for star in w4.geometry(kinetic, grid)[0]:
        for path in star.blocks:
            def read(folder):
                p = folder/path.relative_to(kinetic)
                with p.open('rb') as f:
                    data = np.concatenate(list(w4.chunks(f, len(star.keep)**2)))
                    if f.read(1) or not np.isfinite(data).all():
                        raise AssertionError('Invalid dielectric record')
                    return data
            x, y, z = read(fresh), read(updated), read(kinetic)
            worst = max(worst, max(abs(x-y)))
            if len(star.blocks) == 3:
                signal = max(signal, max(abs(x-z)))
            else:
                np.testing.assert_allclose(x, z, atol=1.e-10, rtol=0.)
            blocks += 1
    print(f'{blocks} dielectric blocks, maximum error {worst:.4g}, signal {signal:.4g}')
    if blocks != 6 or not worst < 1.e-10 or not signal > 1.e-5:
        raise AssertionError('Inconsistent velocity update')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('pw', 'pseudo', 'exporter', 'check'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--program', type=Path, help='Also test fresh and updated calc_chiqw')
    parser.add_argument('--launcher', default='', help='MPI launcher for calc_chiqw only')
    parser.add_argument('--cupy', action='store_true')
    args = parser.parse_args()
    for key in list(os.environ):
        if key.startswith('RESPACK_'):
            del os.environ[key]
    if args.cupy:
        import cupy as xp
    else:
        xp = np
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        shutil.copyfile(args.pseudo, root/'Si.UPF')
        process(root, 'pw.x', [args.pw.resolve(), '-in', here/'si_velocity.in'])
        converter = here.parent/'util/qe2respack/qe2respack.py'
        process(root, 'converter', [sys.executable, converter, 'scratch/silicon.save'])
        process(root, 'qe_nc_beta', [args.exporter.resolve(), 'silicon', 'scratch'])
        qe_velocity.run(root, root, root/'vel', [3]*3, 8, xp=xp, projector_batch=1)
        result = process(root, 'check', [args.check.resolve()])
        row, = [line.split() for line in result.splitlines() if line.startswith('QE_DIRECT ')]
        if int(row[1]) != 768 or not float(row[2]) < 1.e-8 or not float(row[3]) > 1.e-3:
            raise AssertionError('Direct QE velocity check failed')
        print(' '.join(row), flush=True)
        if args.program:
            screen(root, args.program.resolve(strict=True), shlex.split(args.launcher), xp)


if __name__ == '__main__':
    main()
