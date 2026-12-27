#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Regression tests for the two-inverse band interval."""
import argparse
from fractions import Fraction
import os
from pathlib import Path
import shlex
import tempfile
from unittest.mock import patch

import numpy as np

from test_chiqw_bands import fixture, scan
from test_screening_chain import wannier, write_table, direct_sum
import band_envelope as env


def herm(x):
    return .5*(x+x.conj().T)


def gain(x):
    k = (x-x.conj().T)*(-.5j)
    return k@np.linalg.solve(herm(x), k)


def bracket(a, changes, ratio, phase, xp):
    x = np.linalg.inv(a)
    y = np.linalg.inv(a+sum(changes))
    checked = env.compare(xp.asarray(x), xp.asarray(y), ratio, xp)
    alpha = env.multiplier(ratio, phase)
    beta = env.multiplier(ratio, phase, forward=True)
    t = Fraction(ratio)-1
    s = Fraction(phase)**2
    if checked['margin'] <= 0 or Fraction(alpha) < t*(1+s)/(1-t*s):
        raise AssertionError('Unchecked constants')
    if not t*(1+s)/(1+t*(1+s)) <= Fraction(beta) < 1:
        raise AssertionError('Unchecked forward coefficient')
    return herm(y)-alpha*gain(y), herm(x)+beta*gain(x)


def matrices(xp):
    rng = np.random.default_rng(42)
    pairs = count = 0
    for n in (1, 4, 9, 17):
        def draw(k):
            return (rng.normal(size=(k, n))+1j*rng.normal(size=(k, n)))/np.sqrt(2*n)
        for phase in (0., .0625, .25, .5):
            f, g = draw(n), draw(n)
            a = np.eye(n)+.1*f.conj().T@f+.15j*g.conj().T@g
            shells = [.03*(1+1j*phase*(-1)**j)*v[:, None].conj()*v for j, v in enumerate(draw(5))]
            # Use a near-limiting ratio. This also probes the improved upper side.
            e0 = np.linalg.inv(herm(np.linalg.inv(a)))
            l = np.linalg.cholesky(herm(np.linalg.inv(a+sum(shells))))
            f = np.linalg.inv(l)
            ratio = float(np.linalg.eigvalsh(f@e0@f.conj().T)[-1]+1.e-6)
            lo, hi = bracket(a, shells, ratio, phase, xp)
            pairs += 1
            for mask in range(32):
                y = herm(np.linalg.inv(a+sum(b for j, b in enumerate(shells) if (mask >> j) & 1)))
                if min(np.linalg.eigvalsh(y-lo)[0], np.linalg.eigvalsh(hi-y)[0]) < -1.e-12:
                    raise AssertionError('Missed an intermediate inverse')
                count += 1
    print(f'Checked {count} subsets using {pairs} inverse pairs')
    for start, slope, ratio, mode in ((1+2j, [1., 2.], 8., 'max'),
                                       (1+1.1j, [.05+.01j, .05], 2.5, 'min')):
        phase = env.phase_bound(np.asarray(slope, complex))
        lo, hi = bracket(np.array([[start]]), [np.array([[v]]) for v in slope], ratio, phase, xp)
        data = (1./np.cumsum([start, *slope])).real
        if not (lo.item().real <= data[1] <= hi.item().real and
                (data[1] > max(data[0], data[2]) if mode == 'max' else data[1] < min(data[0], data[2]))):
            raise AssertionError('Missing interior extremum')
        print(mode, 'at the intermediate band count', data)
    # Force partial row tiles and test the residual check independently
    # of the accuracy of the Cholesky implementation.
    one = xp.eye(13, dtype=xp.complex128)
    with patch.object(env, 'TILE', 5):
        row = env.compare(one, .9*one, 1.25, xp)
        if row['order'] != 13 or row['margin'] <= 0.:
            raise AssertionError('Failed a tiled, strictly positive pair')
        original = env.cholesky

        def damaged(h, xp):
            r = original(h, xp)
            r[-1, 0] += .001j
            return r

        with patch.object(env, 'cholesky', damaged):
            try:
                env.compare(one, .9*one, 1.25, xp)
            except ValueError as exc:
                if 'Unverified ratio' not in str(exc):
                    raise
            else:
                raise AssertionError('Accepted a corrupted triangular factor')
    for check in (lambda: env.compare(one, .5*one, 1.99, xp),
                  lambda: env.compare(one*(1.+.5j), one, 1.24, xp),
                  lambda: env.compare(one, one*float('nan'), 2., xp),
                  lambda: env.multiplier(1., .01), lambda: env.multiplier(2., 1.),
                  lambda: env.phase_bound(np.array([1.j])),
                  lambda: env.phase_bound(np.array([-.001+.0001j])),
                  lambda: env.phase_bound(np.array([np.nan+1j]))):
        try:
            check()
        except (ValueError, np.linalg.LinAlgError):
            continue
        raise AssertionError('Expected refusal')
    if env.phase_bound(np.zeros(4, complex)) != 0.:
        raise AssertionError('Zero added coefficients')


def integration(program, launcher, gpu, xp):
    for name in list(os.environ):
        if name.startswith('RESPACK_'):
            del os.environ[name]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        d = root/'states'
        fixture(d, gpu=gpu)
        data, labels = wannier(d)
        table = root/'velocity.bin'
        write_table(d, table)
        os.environ.update(RESPACK_FFT_GRID='padded', RESPACK_STATIC_SERIES='1',
                          RESPACK_VELOCITY_FILE=str(table))
        if gpu:
            os.environ.update(RESPACK_GPU_HEAD='1', RESPACK_GPU_GEMM='fp64',
                              RESPACK_GPU_INVERSE='1', RESPACK_GPU_COLUMNS='3')
        template = (d/'input.in').read_text()
        scan.run(d, template, program, launcher, root/'scan', [7, 10])
        helper = program.with_name('calc_chiqw_weights')
        first, last = root/'scan/b7', root/'scan/b10'
        doc = env.run(first, last, [3]*3, helper, stream=True, batch=2, xp=xp)
        if (len(doc['block_q']) != 16 or min(doc['block_margin']) <= 0
                or sum(doc['block_transitions']) != 16*27*4*3 or not 0 < max(doc['block_phase']) < .01
                or not .2 < doc['forward_multiplier'] < .2001
                or not 0 < max(doc['lower_error_eV'], doc['upper_error_eV']) < 1.e-8):
            raise AssertionError('Incomplete block checks')
        for n in range(7, 11):
            path = root/'scan'/f'b{n}'
            if n in (8, 9):
                scan.run(d, template, program, launcher, root/f'fresh{n}', [n])
                path = root/f'fresh{n}'/f'b{n}'
            ref = direct_sum(path, data, labels, 2.71)
            np.testing.assert_allclose(doc['V'], ref['V'], rtol=0., atol=1.e-11)
            if n in (7, 10):
                np.testing.assert_allclose(doc['W_first' if n == 7 else 'W_last'], ref['W'],
                                           rtol=0., atol=1.e-11)
            a = herm((ref['W']-ref['V']).swapaxes(2, 3).reshape((9, 9)))
            slacks = [np.linalg.eigvalsh(a-doc['lower'])[0], np.linalg.eigvalsh(doc['upper']-a)[0]]
            print('Bands', n, 'self-interaction', ref['W'][0, 0, 0, 0].real, 'minimum slacks', slacks)
            if min(slacks) < -1.e-11:
                raise AssertionError('Missed a product direction')
        # A fresh point is not a recorded child of the specified first one.
        try:
            env.run(root/'fresh8/b8', last, [3]*3, helper, xp=xp)
        except ValueError as exc:
            if 'direct band extension' not in str(exc):
                raise
        else:
            raise AssertionError('Accepted unrelated endpoints')
    print('Band interval test passed', xp.__name__)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--program', type=Path, help='Also exercise a real two-point scan and two direct interior solves')
    cli.add_argument('--launcher', default='mpiexec -np 2 --bind-to none')
    cli.add_argument('--cuda', action='store_true', help='Use CUDA screening and CuPy for the checks')
    args = cli.parse_args()
    if args.cuda:
        import cupy as xp
    else:
        xp = np
    matrices(xp)
    if args.program:
        integration(args.program.resolve(strict=True), shlex.split(args.launcher), args.cuda, xp)


if __name__ == '__main__':
    main()
