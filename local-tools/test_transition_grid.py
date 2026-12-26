#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Trigger a real wraparound, then check every inverse column with unaliased FFTs."""
from argparse import ArgumentParser
from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np

from test_chiqw_bands import compare, direct, fixture, scan, w4
from test_screening_chain import wannier
from static_response import Model, Response


def check_products(old, new, helper):
    """The independent 12^3 response checks the two native grids on all 16 blocks."""
    model = Model(new, [3]*3)
    worst = np.zeros(2)
    for i, star in enumerate(model.stars):
        op = Response(model, i, 4.5, (12, 12, 12), 3, helper, None, np)
        for axis, f in enumerate(star.blocks):
            files = [old/f.relative_to(new), f]
            a, b = [w4.inverse(replace(star, blocks=[p]), np) for p in files]
            actions, _ = op.apply(np.hstack((a, b, a.conj().T, b.conj().T)), axis)
            for j, part in enumerate(np.hsplit(actions, 4)):
                err = np.max(abs(part-np.eye(len(a))))
                if not np.isfinite(err):
                    raise AssertionError('Nonfinite inverse test')
                worst[j % 2] = max(worst[j % 2], err)
    print('Maximum residuals over 16 inverses and adjoints, legacy and padded:', *worst)
    if not (worst[0] > 1.e-6 and worst[1] < 1.e-9):
        raise AssertionError('Expected aliasing on the old grid only')


def check_skew(base, program, launcher, gpu):
    """All three box bounds reach 9, but integer projections certify the 8^3 grid."""
    states = base/'skew'
    fixture(states, gpu=gpu, skew=True)
    text = (states/'input.in').read_text()
    os.environ['RESPACK_FFT_GRID'] = 'padded'
    scan.run(states, text, program, launcher, base/'reduced', [10])
    narrow = base/'reduced/b10'
    proof = json.loads((narrow/'band-sum.json').read_text())['transition_grid']
    if proof['selected'] != [8]*3 or proof['box_spans'] != [9]*3:
        raise AssertionError(f'Projection test on skew lattice failed {proof}')
    # Equality at a projection boundary must fail closed.
    lines = [line.split('transition_grid ', 1)[1] for line in (narrow/'log.chiqw').read_text().splitlines()
             if 'transition_grid ' in line]
    for i, line in enumerate(lines):
        if line.startswith('projection 1 0 0 '):
            lines[i] = line.rsplit(' ', 1)[0]+' 32768'
            break
    try:
        scan.transition_grid('padded', lines)
    except ValueError as exc:
        if 'Unsafe transition' not in str(exc):
            raise
    else:
        raise AssertionError('Accepted insufficient support separation')
    os.environ['RESPACK_FFT_GRID'] = '10x10x10'
    direct(states, base/'wide', program, launcher, text)
    compare(base/'wide', narrow, 1.e-9)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('program', type=Path)
    cli.add_argument('--weights', type=Path)
    cli.add_argument('--launcher', default='')
    cli.add_argument('--backend', choices=['cpu', 'cuda', 'hip'], default='cpu')
    cli.add_argument('--two-groups', action='store_true', help='Use with an even number of ranks')
    args = cli.parse_args()
    program = args.program.resolve(strict=True)
    helper = (args.weights or program.with_name('calc_chiqw_weights')).resolve(strict=True)
    launcher = shlex.split(args.launcher)
    gpu = args.backend != 'cpu'
    for k in list(os.environ):
        if k.startswith('RESPACK_'):
            del os.environ[k]
    os.environ.update(RESPACK_GPU_HEAD=str(int(gpu)), RESPACK_GPU_GEMM='fp64',
                      RESPACK_GPU_INVERSE=str(int(args.backend == 'cuda')))
    with tempfile.TemporaryDirectory() as work:
        base = Path(work)
        states = base/'states'
        fixture(states, gpu=gpu)
        wannier(states)
        # G_j=+3, G_i=-3, G_L=+2 at Gamma give 8 along an axis.
        # They belong to the wave and response spheres at these cutoffs.
        text = (states/'input.in').read_text().replace('2.71', '4.5')
        result = []
        for tag, grid in [('legacy', None), ('padded', [9]*3), ('10x12x15', [10, 12, 15])]:
            os.environ['RESPACK_FFT_GRID'] = tag
            scan.run(states, text, program, launcher, base/tag, [10])
            folder = base/tag/'b10'
            report = json.loads((folder/'band-sum.json').read_text())
            proof = report['transition_grid']
            if grid is not None and len(proof.pop('projections')) != 13:
                raise AssertionError('Wrong number of projection tests')
            expected = None if grid is None else dict(legacy=[8]*3, base=[7]*3, box_spans=[8]*3, selected=grid)
            if proof != expected:
                raise AssertionError(f'Wrong FFT grid {proof}')
            result.append(folder)
        old, padded, large = result
        compare(large, padded, 1.e-9)
        check_products(old, padded, helper)
        try:
            scan.previous(padded, states, text, program, 11)
        except ValueError as exc:
            if 'environment changed' not in str(exc):
                raise
        else:
            raise AssertionError('Accepted changed grid for a band extension')
        if args.two_groups:
            os.environ['RESPACK_FFT_GRID'] = 'padded'
            other = text.replace('&param_chiqw', '&param_chiqw\n MPI_num_qcomm=2')
            direct(states, base/'groups', program, launcher, other)
            compare(padded, base/'groups', 1.e-9)
        if not gpu:
            os.environ['RESPACK_FFT_GRID'] = 'padded'
            other = text.replace('flg_fast=1', 'flg_fast=0')
            direct(states, base/'reference', program, launcher, other)
            # Original Fortran FFT path converts products to default complex.
            compare(padded, base/'reference', 1.e-6)
        check_skew(base, program, launcher, gpu)
        for key, message in [('8x9x9', 'too small'), ('11x12x15', 'supports only factors'),
                             ('paddedd', 'Expected RESPACK_FFT_GRID'), ('0x9x9', 'three positive'),
                             ('4096x4096x4096', 'work array')]:
            os.environ['RESPACK_FFT_GRID'] = key
            try:
                direct(states, base/key, program, launcher, text)
            except subprocess.CalledProcessError:
                log = (base/key/'log').read_text()
                if message not in log:
                    raise AssertionError(f'Unexpected failure with {key}: {log[-1500:]}')
                print(f'Rejected {key}: {message}')
            else:
                raise AssertionError('Accepted unsafe grid '+key)
        print('Transition FFT tests passed', args.backend)


if __name__ == '__main__':
    main()
