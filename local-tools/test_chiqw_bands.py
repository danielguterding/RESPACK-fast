#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Integration test for calc_chiqw and its optional static band checkpoints."""
import argparse
from itertools import product
import json
from pathlib import Path
import os
import shlex
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'util'))
import calc_w4_gpu as w4
import scan_bands as scan
import reduce_eps_gpu as schur
import tetra_shift


def record(f, data):
    tag = struct.pack('<i', len(data))
    f.write(tag + data + tag)


def fixture(root, bands=10, gpu=False, skew=False, wave_cutoff=9.11, flat=False):
    """Make an artificial 3 x 3 x 3 cut with a partially occupied fourth band."""
    wave, wan = root/'dir-wfn', root/'dir-wan'
    wave.mkdir(parents=True)
    wan.mkdir()
    points = [p for p in product((-1, 0, 1), repeat=3) if p >= tuple(-v for v in p)]
    q = np.array(points)/3.
    # Rows of the real-space lattice, with reciprocal columns in b.
    b = np.linalg.cholesky(.5*(np.eye(3)+1.)).T if skew else np.eye(3)
    np.savetxt(wave/'dat.lattice', 2*np.pi*np.linalg.inv(b))
    (wave/'dat.bandcalc').write_text(f'{wave_cutoff}\n0.0\n0.0\n')
    (wave/'dat.symmetry').write_text('1\n1\n1 0 0 0 1 0 0 0 1\n0 0 0\n')
    np.savetxt(wave/'dat.sample-k', q, header=str(len(q)), comments='')
    g = np.array(list(product(range(-4, 5), repeat=3)))
    counts, levels = [], []
    with (wave/'dat.wfn').open('wb') as f, (wave/'dat.kg').open('w') as out:
        record(f, struct.pack('<i', 1))
        for index, k in enumerate(q):
            rng = np.random.default_rng(index+1)
            shell = g[np.sum(((g+k)@b.T)**2, axis=1) < wave_cutoff]
            out.write(str(len(shell))+'\n')
            np.savetxt(out, shell, fmt='%d')
            counts.append(len(shell))
            # The first columns stay bitwise identical when more states are requested.
            energy = .18*(np.arange(12)-3) + .05*rng.uniform(-1., 1., 12)
            if flat:
                # Two narrow dispersions present in both parts of the scan.
                energy[[0, 5, 9]] = [-.54, .36, 1.08]+np.array([.00031, -.00044, -.00062])*index
            levels.extend(energy[:bands])
            x = rng.normal(size=(len(shell), 12)) + 1j*rng.normal(size=(len(shell), 12))
            if index == 0:
                x = x + x[::-1].conj()
            coef, _ = np.linalg.qr(x)
            for column in coef.T[:bands]:
                record(f, column.astype('<c16').tobytes())
    np.savetxt(wave/'dat.nkm', counts, fmt='%d')
    np.savetxt(wave/'dat.eigenvalue', levels, header=str(bands), comments='')
    (wan/'dat.ns-nb').write_text('3 2\n'*27)
    (wan/'dat.umat').write_text('1\n'+('(0.6,0.0)\n(0.8,0.0)\n'*27))
    (root/'input.in').write_text('&param_chiqw\n flg_cRPA=1\n Ecut_for_eps=2.71\n'
                                 ' Num_freq_grid=1\n flg_fast=1\n fast_mem_mb=32.0\n'
                                 ' fast_gemm_sp=0\n fast_fft_sp=0\n fast_wfn_sp=0\n'
                                 f' flg_gpu={int(gpu)}\n/\n')


def compare(reference, split, limit):
    largest = 0.
    paths = sorted((reference/'dir-eps').glob('q*/dat.epsqw.60?'))
    if len(paths) != 16:
        raise AssertionError('Expected 13 ordinary and three Gamma blocks')

    def matrix(path):
        size = (path.stat().st_size-8)//16
        with path.open('rb') as f:
            values = np.concatenate(list(w4.chunks(f, size)))
            if f.read(1):
                raise AssertionError('Unexpected extra frequency')
        return values

    for ref in paths:
        x = matrix(ref)
        y = matrix(split/ref.relative_to(reference))
        if x.shape != y.shape:
            raise AssertionError('Incompatible block size')
        delta = float(abs(x-y).max())
        if not np.isfinite(delta):
            raise AssertionError(f'Nonfinite dielectric comparison in {ref}')
        largest = max(largest, delta)
    print(f'{split.name} vs direct, maximum over {len(paths)} blocks {largest:.6g}', flush=True)
    if not 0 <= largest < limit:
        raise AssertionError('Band sum does not reproduce the direct calculation')


def direct(source, output, program, launcher, template):
    output.mkdir()
    for name in ('dir-wfn', 'dir-wan'):
        (output/name).symlink_to((source/name).resolve(strict=True), target_is_directory=True)
    with (output/'log').open('xb') as f:
        subprocess.run([*launcher, str(program)], cwd=output, input=template.encode(),
                       stdout=f, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, RESPACK_BAND_SUM='0'))
    if '#TOTAL TIME=' not in (output/'log').read_text() or (output/'dir-sum').exists():
        raise AssertionError('Unexpected direct calculation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program', type=Path, help='Path to built calc_chiqw')
    parser.add_argument('--launcher', default='', help='MPI command line')
    parser.add_argument('--gpu', action='store_true', help='Use GPU screening with FP64 GEMMs')
    parser.add_argument('--gpu-reduction', action='store_true', help='Use CuPy for cutoff reduction')
    args = parser.parse_args()
    program, launcher = args.program.resolve(strict=True), shlex.split(args.launcher)
    if args.gpu:
        os.environ.update(RESPACK_GPU_HEAD='1', RESPACK_GPU_GEMM='fp64')
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        short, full = base/'short', base/'full'
        moments = os.environ.get('RESPACK_STATIC_MOMENTS', '').rstrip() == '1'
        fixture(short, 8, args.gpu, flat=moments)
        fixture(full, 10, args.gpu, flat=moments)
        template = (short/'input.in').read_text()
        # First use two cutoffs on one spectrum. Then add two new states
        # at every k without changing any of the previous eigenpairs.
        scan.run(short, template, program, launcher, base/'first', [6, 8])
        parent = base/'first/b8'
        scan.run(full, template, program, launcher, base/'next', [10], parent)
        for source, folder in [(short, parent), (full, base/'next/b10')]:
            direct(source, source/'direct', program, launcher, template)
            compare(source/'direct', folder, 1.e-10)

        if json.loads((parent/'band-sum.json').read_text())['excitation_window']['excluded_pairs']:
            raise AssertionError('The default energy window should contain this spectrum')
        # A narrow window can make a band extension look converged. The
        # last two bands are entirely excluded from the synthetic response.
        narrow = template.replace('&param_chiqw', '&param_chiqw\n Max_excitation_energy=20.0')
        limited = base/'limited'
        scan.run(full, narrow, program, launcher, limited, [8, 10])
        window = json.loads((limited/'b10/band-sum.json').read_text())['excitation_window']
        if window['excluded_final_bands'] < 2 or window['excluded_pairs'] < 8:
            raise AssertionError('Missed truncation of the virtual spectrum')
        compare(limited/'b8', limited/'b10', 1.e-10)

        # Shift the Fermi level at fixed band cutoff, then extend that sum.
        # The template can be taken from the previous run verbatim.
        shifted = base/'shift'
        old_input = (parent/'input.in').read_text()
        scan.run(full, old_input, program, launcher, shifted, [8, 10], parent, shift_ef=.45)
        for end in (8, 10):
            ref = base/f'direct-shift{end}'
            direct(full, ref, program, launcher, scan.band_input(scan.shift_input(template, .45), end))
            compare(ref, shifted/f'b{end}', 1.e-10)
        # A shift derived from the exact linear occupation count. Keep the
        # same partial band, verify the level used by the executable, then
        # compare all inverses with a fresh calculation at that level.
        counts = tetra_shift.run(full, [3, 3, 3], 7)
        offset = counts['shift_ef_eV']
        adjusted = base/'balanced'
        scan.run(full, old_input, program, launcher, adjusted, [8], parent, shift_ef=offset)
        if abs(scan.threshold(adjusted/'b8')['hartree']-counts['balanced']['mu_Ha']) > 1.e-15:
            raise AssertionError('The balanced threshold was not used')
        direct(short, base/'direct-count', program, launcher, scan.shift_input(template, offset))
        compare(base/'direct-count', adjusted/'b8', 1.e-10)
        # Reuse the shifted checkpoint for a second shift in the opposite direction.
        last = shifted/'b10'
        scan.run(full, (last/'input.in').read_text(), program, launcher, base/'back',
                 [10], last, shift_ef=0.)
        compare(full/'direct', base/'back/b10', 1.e-10)
        if abs(scan.threshold(last)['hartree'] - .45/27.21151) > 1.e-13:
            raise AssertionError('Fermi shift must be in eV')

        # Reject both a gap and a different partial band. Merely checking
        # the number of partial bands would miss the second change.
        for value, expected in [(3., 'require flg_fast=1, partial occupation'),
                                (.18*27.21151, 'Fermi shift changes occupation classes')]:
            bad = base/f'bad{value}'
            try:
                scan.run(full, old_input, program, launcher, bad, [8], parent, shift_ef=value)
            except subprocess.CalledProcessError:
                if 'band_sum: '+expected not in (bad/'b8/log.chiqw').read_text():
                    raise
            else:
                raise AssertionError('Accepted a change in occupation class')

        if os.environ.get('RESPACK_STATIC_SERIES') == '1':
            if 'static tetrahedron series enabled' not in (parent/'log.chiqw').read_text():
                raise AssertionError('Series mode inactive')
            try:
                direct(full, base/'dynamic', program, launcher, template.replace('Num_freq_grid=1', 'Num_freq_grid=2'))
            except subprocess.CalledProcessError:
                if 'static series requires' not in (base/'dynamic/log').read_text():
                    raise
            else:
                raise AssertionError('Accepted dynamic frequencies for static integration')

        # Rebuild a second pair of smaller spheres independently. Compare
        # against all three Gamma files and every nonzero momentum.
        xp = np
        if args.gpu_reduction:
            import cupy as xp
        smaller = [1.64, .86]
        cuts = base/'cuts'
        schur.run(base/'next/b10', cuts, [3]*3, smaller, xp=xp)
        cpu = template.replace('flg_gpu=1', 'flg_gpu=0')
        for cut in smaller:
            ref = base/f'ref{cut}'
            direct(full, ref, program, launcher, cpu.replace('2.71', str(cut)))
            compare(ref, cuts/f'e{cut}', 1.e-10)

        def reject(message):
            try:
                scan.previous(parent, full, template, program, 10)
            except ValueError as exc:
                if message in str(exc):
                    return
            raise AssertionError('Did not reject '+message)

        if moments:
            if 'static tetrahedron moments enabled' not in (parent/'log.chiqw').read_text():
                raise AssertionError('Two-node mode inactive')
            prev = os.environ.pop('RESPACK_STATIC_MOMENTS')
            reject('Common states')
            os.environ['RESPACK_STATIC_MOMENTS'] = prev
            prev = os.environ.pop('RESPACK_STATIC_SERIES')
            try:
                direct(full, base/'incompatible', program, launcher, template)
            except subprocess.CalledProcessError:
                if 'RESPACK_STATIC_MOMENTS requires' not in (base/'incompatible/log').read_text():
                    raise
            else:
                raise AssertionError('Accepted moments without fallback')
            finally:
                os.environ['RESPACK_STATIC_SERIES'] = prev
        # A change in the last k point must be seen, even across a longer spectrum.
        wave = full/'dir-wfn/dat.wfn'
        original = wave.read_bytes()
        modified = bytearray(original)
        last = int(w4.numbers(full/'dir-wfn/dat.nkm', np.int64)[-1])
        modified[-10*(8+16*last)+5] ^= 1
        wave.write_bytes(modified)
        reject('Common states')
        wave.write_bytes(original)
        level = parent/'dir-sum/fermi'
        initial = level.read_bytes()
        level.write_text('0.001\n')
        reject('Parent Fermi energy')
        level.write_bytes(initial)
        response = parent/'dir-sum/q002.bin'
        data = bytearray(response.read_bytes())
        data[-1] ^= 1
        response.write_bytes(data)
        reject('Parent response')
        print('Band scan tests passed')


if __name__ == '__main__':
    main()
