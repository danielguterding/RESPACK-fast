#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Test a static band extension, Fermi shift and cutoff reduction through W4."""
from argparse import ArgumentParser
import os
from pathlib import Path
import shlex
import struct
import tempfile

import numpy as np

from test_chiqw_bands import compare, direct, fixture, record, scan, schur, w4
from test_chiqw_velocity import write_table


def wannier(root, frozen=False):
    """External orbitals and cRPA weights from the same three columns."""
    wave, wan = root/'dir-wfn', root/'dir-wan'
    points = np.rint(3*np.loadtxt(wave/'dat.sample-k', skiprows=1)).astype(int)
    u = np.array([[1., 0., 0.], [0., .6, 0.], [0., .8, 0.], [0., 0., 1.]])
    if frozen:
        # Completely projected bands 3 and 4, with roundoff on band 4.
        u[1:] = [[0., 1.-1.e-15, 0.], [0., 0., .6], [0., 0., .8]]
    us = ''.join(' '.join(f'({x},0.)' for x in row)+'\n' for row in u)
    (wan/'dat.ns-nb').write_text('2 4\n'*27)
    (wan/'dat.umat').write_text('3\n'+27*us)
    states, labels = [], []
    with (wave/'dat.wfn').open('rb') as f, (wave/'dat.kg').open() as indices, \
            (wan/'dat.wan').open('wb') as out:
        if f.read(12) != struct.pack('<iii', 4, 1, 4):
            raise ValueError('Different synthetic wave function header')
        record(out, struct.pack('<i', 3))
        for q in points:
            count = int(indices.readline())
            g = np.loadtxt(indices, dtype=int, max_rows=count)
            if sorted(map(tuple, g)) != list(map(tuple, g)):
                raise AssertionError('Expected consecutive sorted basis')
            block = np.stack([np.concatenate(list(w4.chunks(f, count))) for _ in range(10)])
            a = u.T @ block[2:6]
            for sign in ((1, -1) if q.any() else (1,)):
                x = a if sign == 1 else a.conj()
                record(out, x.astype('<c16').tobytes())
                states.append((sign*(3*g+q), x.T))
            labels.append(3*g+q)
    return states, labels


def direct_sum(root, states, labels, cutoff, *, tilt=None):
    """Independent reciprocal convolution without an FFT, folding or W4 code."""
    # The fixture has cell 2 pi I, only identity and time reversal,
    # and a symmetric cubic 3^3 sampling grid. Store a zero halo so
    # looking up H-Q never aliases a physical plane wave.
    momenta = np.concatenate([h for h, _ in states])
    coeff = np.vstack([v for _, v in states])
    radius = 2*np.max(abs(momenta))
    dense = np.zeros((2*radius+1,)*3+(3,), dtype=complex)
    dense[tuple((momenta+radius).T)] = coeff
    np.testing.assert_allclose(coeff.conj().T@coeff/27, np.eye(3), atol=1.e-14, rtol=0.)
    v = np.zeros((3,)*4, complex)
    delta = np.zeros_like(v)
    volume = (2*np.pi)**3
    scale = 27.21151*4*np.pi/(volume*27)
    head = 27.21151*(2/np.pi)*(6*np.pi**2/(volume*27))**(1/3)
    unit = np.einsum('ij,kl->ijkl', np.eye(3), np.eye(3))
    v += head*unit
    for iq, h in enumerate(labels, 1):
        sq = (h*h).sum(axis=1)/9
        kept = sq <= cutoff
        n = int(kept.sum())
        kernel = np.zeros((n, n), complex)
        for axis in range(3 if iq == 1 else 1):
            path = root/f'dir-eps/q{iq:03d}/dat.epsqw.{600+axis}'
            data = path.read_bytes()
            tag = struct.pack('<i', 16*n*n)
            if data[:4] != tag or data[-4:] != tag:
                raise ValueError('Different matrix format')
            block = np.frombuffer(data[4:-4], dtype='<c16').reshape(n, n, order='F')
            if tilt is not None:
                dielectric = np.linalg.inv(block)
                rotated = (1-1j*tilt)**2*dielectric
                block = (1-1j*tilt)*np.linalg.inv(.5*(rotated+rotated.conj().T))
            kernel += block
        if iq == 1:
            kernel /= 3
            j, = np.flatnonzero(sq[kept] == 0)
            delta += head*(kernel[j, j].real-1)*unit
        kernel -= np.eye(n)
        for sign in ((1,) if iq == 1 else (1, -1)):
            rho = np.zeros((3, 3, len(h)), complex)
            for k, transfer in enumerate(h):
                if sq[k] > 0.:
                    idx = momenta+radius-sign*transfer
                    rho[:, :, k] = coeff.conj().T @ dense[tuple(idx.T)] / (27*np.sqrt(sq[k]))
            v += scale*np.einsum('ijp,lkp->ijkl', rho, rho.conj())
            d = rho[:, :, kept]
            matrix = kernel if sign == 1 else kernel.T
            delta += scale*np.einsum('ijp,pq,lkq->ijkl', d, matrix, d.conj())
    return dict(V=v, W=v+delta)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('program', type=Path, help='Built calc_chiqw')
    parser.add_argument('--launcher', default='', help='MPI command line')
    parser.add_argument('--backend', choices=['cpu', 'cuda', 'hip'], default='cpu')
    parser.add_argument('--cupy', action='store_true', help='Also run reduction and W4 on the GPU')
    parser.add_argument('--schur-columns', type=int, default=0,
                        help='Also stream the cutoff reduction in panels (requires SciPy for CPU)')
    args = parser.parse_args()
    program = args.program.resolve(strict=True)
    launcher = shlex.split(args.launcher)
    gpu = args.backend != 'cpu'
    xp = np
    if args.cupy:
        import cupy as xp
    os.environ.update(RESPACK_GPU_HEAD=str(int(gpu)), RESPACK_GPU_GEMM='fp64',
                      RESPACK_GPU_INVERSE=str(int(args.backend == 'cuda')),
                      RESPACK_STATIC_SERIES='1', RESPACK_GPU_COLUMNS='3')
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        states = base/'states'
        fixture(states, 10, gpu)
        data, labels = wannier(states)
        table = base/'velocity.bin'
        write_table(states, table)
        os.environ['RESPACK_VELOCITY_FILE'] = str(table.resolve())
        template = (states/'input.in').read_text()
        # Integrate through band 8, change both partial-band cuts,
        # add bands 9 and 10 and finally reduce the dielectric sphere.
        scan.run(states, template, program, launcher, base/'start', [8])
        scan.run(states, template, program, launcher, base/'shift', [8, 10],
                 parent=base/'start/b8', shift_ef=.45)
        schur.run(base/'shift/b10', base/'cuts', [3]*3, [1.64], xp=xp, columns=args.schur_columns)
        run = base/'cuts/e1.64'
        ref = base/'direct'
        cpu = template.replace('2.71', '1.64').replace('flg_gpu=1', 'flg_gpu=0')
        direct(states, ref, program, launcher, scan.shift_input(cpu, .45))
        compare(ref, run, 1.e-10)
        expected = direct_sum(ref, data, labels, 1.64)
        actual = w4.run(run, [3]*3, selection='3,1-2', batch=2, scratch=base,
                        xp=xp, stream=True, dielectric_columns=3)
        idx = np.ix_(*([[2, 0, 1]]*4))
        for name in ('V', 'W'):
            err = float(abs(expected[name][idx]-actual[name]).max())
            if not 0 <= err < 1.e-10:
                raise AssertionError(f'Four-index mismatch in {name}, {err} eV')
            print(f'{name} vs direct convolution, maximum over 81 entries {err:.6g} eV')
        if np.max(abs(actual['W']-actual['V'])) <= 1.e-4:
            raise AssertionError('No screening change')
        def herm(tensor):
            a = tensor.swapaxes(2, 3).reshape((9, 9))
            return .5*(a+a.conj().T)
        for t in (0., 1/128):
            passive = w4.run(run, [3]*3, selection='3,1-2', batch=2, scratch=base,
                             xp=xp, stream=True, passivity=True, tilt=t)
            np.testing.assert_allclose(passive['W'], actual['W'], atol=1.e-11, rtol=0.)
            # Realize the exact upper limit in each dielectric block.
            optimum = direct_sum(run, data, labels, 1.64, tilt=t)['W'][idx]
            slack = herm(passive['passive_increase']+passive['W']-optimum)
            eigen = np.linalg.eigvalsh(slack)
            if not -1.e-11 <= eigen[0] <= eigen[-1] < 1.e-9 or len(passive['passive_margin']) != 16:
                raise AssertionError('Passivity limit inconsistent with independent inverse')
            print('Passive limit vs direct optimum, tilt', t, 'eigenvalue range', eigen[0], eigen[-1])
        print('Screening chain passed', args.backend, xp.__name__)


if __name__ == '__main__':
    main()
