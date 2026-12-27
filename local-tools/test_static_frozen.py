#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check the frozen band contract and the static limit with a partially occupied band."""
from argparse import ArgumentParser
from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np

from test_chiqw_bands import fixture, compare, direct, scan, w4
from test_screening_chain import wannier
from static_response import Model, Response


def matrices(path, helper, xp):
    """Use every column of the inverse, including the three optical directions."""
    model = Model(path, [3]*3)
    assert model.parameters[0] == 0 and model.frozen == (4, 4)
    assert np.all(model.prob[:, 3] == 1.)
    worst = 0.
    for i, star in enumerate(model.stars):
        op = Response(model, i, 1.64, (10, 10, 10), 3, helper, None, xp)
        assert not op.weights[0, 3].any() and not op.weights.imag.any()
        for axis, f in enumerate(star.blocks):
            inv = w4.inverse(replace(star, blocks=[f]), xp)
            assert float(xp.max(abs(inv-inv.conj().T))) < 1.e-10
            yz = xp.hstack((inv, inv.conj().T))
            action, _ = op.apply(yz, axis)
            error = float(xp.max(abs(action-xp.hstack([xp.eye(len(inv))]*2))))
            assert 0. <= error < 1.e-9, error
            worst = max(worst, error)
    print(f'Frozen static inverse and adjoint, all {len(model.stars)+2} blocks, maximum error {worst:.6g}')
    spec = path.parent/'operator.json'
    values = dict(bands=10, fermi_Ha=model.mu, max_excitation_Ha=model.excitation,
                  integration='moments' if model.moments else 'series', velocity='kinetic', frozen_bands='4:4')
    spec.write_text(json.dumps(values))
    trial = Model(path, [3]*3, operator_spec=spec)
    assert np.array_equal(trial.prob, model.prob)
    for value in (None, '', '4', '4:3', '4:11', '3:3', '4:5', '04:4'):
        spec.write_text(json.dumps({**values, 'frozen_bands': value}))
        try:
            Model(path, [3]*3, operator_spec=spec)
        except ValueError:
            continue
        raise AssertionError(f'Accepted invalid frozen bands {value!r}')


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--program', type=Path, required=True)
    cli.add_argument('--launcher', default='mpiexec -np 2')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--cupy', action='store_true')
    args = cli.parse_args()
    program = args.program.resolve(strict=True)
    helper = program.with_name('calc_chiqw_weights')
    launcher = shlex.split(args.launcher)
    if args.cupy:
        import cupy as xp
    else:
        xp = np
    for name in list(os.environ):
        if name.startswith('RESPACK_'):
            del os.environ[name]
    if args.gpu:
        # Direct and incremental GEMMs use different reduction trees.
        # The double-precision tolerance requires the GPU backend itself
        # to use FP64 in addition to the CPU input precision flags.
        os.environ.update(RESPACK_GPU_HEAD='1', RESPACK_GPU_GEMM='fp64')
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        origin = root/'states'
        fixture(origin, gpu=args.gpu)
        wannier(origin, frozen=True)
        template = (origin/'input.in').read_text().replace('2.71', '1.64')
        zero = template.replace('flg_cRPA=1', 'Green_func_delt=0.d0\n flg_cRPA=1')
        os.environ['RESPACK_STATIC_SERIES'] = '1'
        flag = 'RESPACK_STATIC_FROZEN_BANDS'
        direct(origin, root/'regular', program, launcher, template)
        os.environ[flag] = '4:4'
        direct(origin, root/'positive', program, launcher, template)
        compare(root/'regular', root/'positive', 1.e-10)
        scan.run(origin, zero, program, launcher, root/'scan', [8, 10])
        direct(origin, root/'zero', program, launcher, zero)
        path = root/'scan/b10'
        if args.gpu:
            for log in (root/'zero/log', root/'scan/b8/log.chiqw', path/'log.chiqw'):
                if 'RESPACK_GPU_GEMM=fp64' not in log.read_text(errors='replace'):
                    raise AssertionError(f'No FP64 screening in {log}')
        compare(root/'zero', path, 1.e-10)
        matrices(path, helper, xp)
        os.environ['RESPACK_STATIC_MOMENTS'] = '1'
        scan.run(origin, zero, program, launcher, root/'moments', [10])
        compare(path, root/'moments/b10', 1.e-8)
        matrices(root/'moments/b10', helper, xp)
        del os.environ['RESPACK_STATIC_MOMENTS']
        direct(origin, root/'small', program, launcher, zero.replace('0.d0', '1.d-8'))
        compare(path, root/'small', 1.e-7)
        # Reuse the partial-band weights with a changed Fermi level.
        scan.run(origin, zero, program, launcher, root/'shift', [10], parent=path, shift_ef=.01)
        direct(origin, root/'shifted', program, launcher, scan.shift_input(zero, .01))
        compare(root/'shifted', root/'shift/b10', 1.e-10)
        for i, (value, reason) in enumerate([(None, 'zero broadening requires'), ('4', 'first:last'),
                                             ('4:5', 'not completely projected'), ('3:3', 'retained transition gap'),
                                             ('4:4', 'requires fast static band-cRPA')]):
            output = root/f'bad{i}'
            if value is None:
                del os.environ[flag]
            else:
                os.environ[flag] = value
            if value == '4:4':
                del os.environ['RESPACK_STATIC_SERIES']
            try:
                direct(origin, output, program, launcher, zero)
            except subprocess.CalledProcessError:
                assert reason in (output/'log').read_text(), (value, (output/'log').read_text()[-900:])
                continue
            raise AssertionError(f'Accepted invalid zero broadening request {value!r}')


if __name__ == '__main__':
    main()
