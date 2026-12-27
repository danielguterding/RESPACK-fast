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


def extension(root, program, launcher, xp):
    """Check all levels and continue a velocity-enabled band scan."""
    from qe_extend_bands import Source, assemble, solve
    from nc_operator import Hamiltonian, point, potential
    from nc_ritz import residuals

    sample = root/'initial'
    sample.mkdir()
    (sample/'dir-wfn').symlink_to(root/'dir-wfn')
    wan = sample/'dir-wan'
    wan.mkdir()
    (wan/'dat.ns-nb').write_text('2 2\n'*27)
    (wan/'dat.umat').write_text('1\n'+'(0.6,0.0)\n(0.8,0.0)\n'*27)
    if xp is not np:
        os.environ.update(RESPACK_GPU_HEAD='1', RESPACK_GPU_GEMM='fp64')
    template = ('&param_chiqw\n flg_cRPA=1\n Ecut_for_eps=2.71\n Num_freq_grid=1\n'
                ' shift_ef=0.25\n flg_fast=1\n fast_mem_mb=32.0\n fast_gemm_sp=0\n'
                f' fast_fft_sp=0\n fast_wfn_sp=0\n flg_gpu={int(xp is not np)}\n/\n')
    parent = previous = None
    local = potential(root, 4, Source(sample, root).cell)
    for end, keep, n in [(16, 4, 14), (20, 14, 20)]:
        parts = [root/f'point-{end}-{i}' for i in range(1, 5)]
        for k, part in enumerate(parts, 1):
            solve(sample, root, part, k, end, keep=keep, guard=12, batch=4, log=False, xp=xp)
        final = root/f'extended-{n}'
        if end == 16:
            try:
                assemble(sample, root, final, parts, lookback=1)
            except ValueError as exc:
                if 'No common separated edge' not in str(exc):
                    raise
            else:
                raise AssertionError('Expected degenerate cuts at 16 and 15')
        report = assemble(sample, root, final, list(reversed(parts)), lookback=end-n)
        if report['bands'] != n or not min(report['residual_margin_Ry']) > .01:
            raise AssertionError('Wrong common band count')
        src = Source(final, root)
        worst = error = hcheck = 0.
        for k in range(1, 5):
            g, x = src.states(k)
            p = point(root, k, src.q[k-1], g, src.cell, local.shape, src.nk)
            op = Hamiltonian(p, local, np, 16)
            hcheck = max(hcheck, max(op.validate(p)))
            # The CPU reference diagonalizes the complete 169-194 dimensional
            # plane-wave Hamiltonian without a truncated search space.
            mat = op(np.eye(len(g), dtype=complex))
            np.testing.assert_allclose(mat, mat.conj().T, atol=1.e-13, rtol=0.)
            spectrum = np.linalg.eigvalsh(mat)
            err = max(abs(spectrum[4:n]-2*src.energy[k-1, 4:]))
            error = max(error, err)
            check = residuals(op, x, 2*src.energy[k-1])
            worst = max(worst, check['max_Ry'])
            if check['gram'] > 1.e-9 or worst > 4.e-6 or error > 2.e-8:
                raise AssertionError('Incorrect states in assembled basis')
        print(f'QE_BANDS {n} {hcheck:.8e} {error:.8e} {worst:.8e}', flush=True)
        vel = root/f'velocity-{n}'
        qe_velocity.run(final, root, vel, [3]*3, 4, final_batch=7, projector_batch=1,
                        xp=xp, extend=previous)
        if previous is not None:
            direct = root/'velocity-direct'
            qe_velocity.run(final, root, direct, [3]*3, 4, xp=xp)
            def data(path):
                return np.fromfile(path/'velocity.bin', '<c16', offset=20+80*27)
            delta = max(abs(data(direct)-data(vel)))
            if (not delta < 1.e-10 or scan.velocity_hash(vel/'velocity.bin', 4, keep)
                    != scan.digest(previous/'velocity.bin')):
                raise AssertionError('Changed or inaccurate velocity extension')
            print(f'QE_VELOCITY_EXTENSION {delta:.8e}', flush=True)
        if program:
            os.environ['RESPACK_VELOCITY_FILE'] = str(vel/'velocity.bin')
            dest = root/f'scan-{n}'
            scan.run(final, template, program, launcher, dest, [n], parent=parent)
            parent = dest/f'b{n}'
        sample, previous = final, vel

    if program:
        os.environ['RESPACK_VELOCITY_FILE'] = str(direct/'velocity.bin')
        scan.run(final, template, program, launcher, root/'scan-full', [20])
        err = 0.
        blocks = sorted((parent/'dir-eps').glob('q*/dat.epsqw.60?'))
        for p in blocks:
            path = root/'scan-full/b20'/p.relative_to(parent)
            def read(f):
                with f.open('rb') as s:
                    x = np.concatenate(list(w4.chunks(s, (f.stat().st_size-8)//16)))
                    if s.read(1) or not np.isfinite(x).all():
                        raise AssertionError('Invalid dielectric output')
                    return x
            err = max(err, max(abs(read(p)-read(path))))
        if len(blocks) != 6 or not err < 1.e-10:
            raise AssertionError('Different screening after extending the band basis')
        print(f'QE_SCREEN_EXTENSION {len(blocks)} {err:.8e}')
        del os.environ['RESPACK_VELOCITY_FILE']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('pw', 'pseudo', 'exporter', 'check'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--program', type=Path, help='Also test fresh and updated calc_chiqw')
    parser.add_argument('--launcher', default='', help='MPI launcher for calc_chiqw only')
    parser.add_argument('--cupy', action='store_true')
    parser.add_argument('--extend', action='store_true', help='Exercise the empty-state solver and reuse')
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
        process(root, 'qe_nc_beta', [args.exporter.resolve(), 'silicon', 'scratch']+
                (['--hamiltonian'] if args.extend else []))
        qe_velocity.run(root, root, root/'vel', [3]*3, 8, xp=xp, projector_batch=1)
        result = process(root, 'check', [args.check.resolve()])
        row, = [line.split() for line in result.splitlines() if line.startswith('QE_DIRECT ')]
        if int(row[1]) != 768 or not float(row[2]) < 1.e-8 or not float(row[3]) > 1.e-3:
            raise AssertionError('Direct QE velocity check failed')
        print(' '.join(row), flush=True)
        program = args.program.resolve(strict=True) if args.program else None
        if args.extend:
            extension(root, program, shlex.split(args.launcher), xp)
        if program:
            screen(root, program, shlex.split(args.launcher), xp)


if __name__ == '__main__':
    main()
