#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Scan static band-cRPA cutoffs without recomputing the lower transitions.

Each step runs calc_chiqw in a new directory. Check all common states and
the parent susceptibility before use. Save a manifest only on success.
"""
import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess

import numpy as np

from calc_w4_gpu import numbers, require


def frozen_bands(value, n):
    """Parse an explicit one-based range just as in chi_fast."""
    require(isinstance(value, str) and len(value) <= 32 and
            re.fullmatch(r'[1-9][0-9]*:[1-9][0-9]*', value.rstrip(' ')), 'Expected frozen bands first:last')
    first, last = map(int, value.split(':'))
    require(1 <= first <= last <= n, 'Invalid frozen band range')
    return first, last


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(8 << 20), b''):
            value.update(buf)
    return value.hexdigest()


def replace_value(template, key, value, number):
    """Edit one conventional, line-oriented namelist assignment."""
    clean = re.sub(r'!.*', '', template)
    require(len(re.findall(r'(?i)&param_chiqw\b', clean)) == 1, 'Expected one &param_chiqw')
    count = len(re.findall(rf'(?i)\b{key}\b', clean))
    require(count <= 1, f'Duplicate {key}')
    if count:
        pattern = rf'(?im)^[ \t]*{key}[ \t]*=[ \t]*{number}[ \t]*,?[ \t]*(?:!.*)?(?:\n|\Z)'
        template, removed = re.subn(pattern, '', template)
        require(removed == 1, f'Put {key} on its own line')
    pattern = r'(?im)^[ \t]*&param_chiqw[ \t]*(?:!.*)?$'
    result, edits = re.subn(pattern, lambda m: m[0]+f'\n {key} = {value}', template)
    require(edits == 1, 'Put &param_chiqw on its own line')
    return result


def band_input(template, end):
    return replace_value(template, 'N_calc_band', end, r'\d+')


def shift_input(template, shift):
    require(np.isfinite(shift), 'Nonfinite shift_ef')
    return replace_value(template, 'shift_ef', format(shift, '.17e'),
                         r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[de][+-]?\d+)?')


def points(root):
    data = numbers(root/'dir-wfn/dat.sample-k')
    q = data[1:].reshape(-1, 3)
    require(data[0] == len(q) and 1 <= len(q) <= 999, 'Unsupported irreducible point count')
    return q


def wave_hash(path, counts, n, prefix):
    """Hash the first prefix records at every k for scalar gfortran files."""
    value = hashlib.sha256()
    require(path.stat().st_size == 12+n*sum(8+16*int(g) for g in counts),
            'Wrong scalar wave function record sizes')
    with path.open('rb') as f:
        record = f.read(12)
        require(record == struct.pack('<iii', 4, 1, 4), 'Expected scalar states')
        value.update(record)
        for g in counts:
            size = 8+16*int(g)
            remain = prefix*size
            while remain:
                buf = f.read(min(remain, 8 << 20))
                require(buf, 'Truncated wave function')
                value.update(buf)
                remain -= len(buf)
            f.seek((n-prefix)*size, 1)
    return value.hexdigest()


def velocity_hash(path, irreducible, prefix):
    """Fingerprint exactly the prefix of a version 1 velocity table at every k.

    Normalize the final-band extent, leaving the full star map, all rotations,
    both operators and the entire initial-band extent in the comparison.
    """
    value = hashlib.sha256()
    with path.open('rb') as f:
        header = f.read(20)
        require(len(header) == 20, 'Short velocity header')
        version, n, m, k, total = struct.unpack('<5i', header)
        require(version == 1 and 0 < prefix <= n and 0 < m <= n and
                0 < k == irreducible <= total and
                os.fstat(f.fileno()).st_size == 20+80*total+96*n*m*k,
                'Invalid velocity dimensions or size')
        value.update(struct.pack('<5i', version, prefix, m, k, total))

        def include(size):
            while size:
                buf = f.read(min(size, 8 << 20))
                require(buf, 'Truncated velocity data')
                value.update(buf)
                size -= len(buf)

        include(80*total)
        if n == prefix:
            include(96*n*m*k)
        else:
            for _ in range(2*m*k):
                include(48*prefix)
                f.seek(48*(n-prefix), 1)
    return value.hexdigest()


def signature(root, template, program, prefix):
    wave, wan = root/'dir-wfn', root/'dir-wan'
    counts = numbers(wave/'dat.nkm', np.int64)
    require(len(counts) == len(points(root)) and counts.min() > 0, 'Invalid plane-wave counts')
    energies = numbers(wave/'dat.eigenvalue')
    n = int(energies[0])
    require(n == energies[0] and 0 < prefix <= n, 'Invalid band range')
    eigen = energies[1:].reshape(len(counts), n)
    files = [wave/('dat.'+name) for name in ('lattice', 'symmetry', 'nkm', 'kg', 'sample-k', 'bandcalc')]
    files.extend([wan/'dat.umat', wan/'dat.ns-nb'])
    settings = {k: v for k, v in os.environ.items()
                if k.startswith('RESPACK_') or k == 'NVIDIA_TF32_OVERRIDE'}
    settings['RESPACK_BAND_SUM'] = '1'
    if settings.get('RESPACK_VELOCITY_FILE'):
        name = settings.pop('RESPACK_VELOCITY_FILE')
        velocity = Path(name)
        require(velocity.is_absolute() and not name.endswith(' '), 'Use an absolute velocity path')
        settings['velocity_prefix_sha256'] = velocity_hash(velocity, len(counts), prefix)
    return dict(driver=digest(Path(__file__)), program=digest(program),
                input=hashlib.sha256(band_input(template, prefix).encode()).hexdigest(),
                settings=settings, files={str(f.relative_to(root)): digest(f) for f in files},
                eigenvalues=hashlib.sha256(eigen[:, :prefix].astype('<f8').tobytes()).hexdigest(),
                wavefunctions=wave_hash(wave/'dat.wfn', counts, n, prefix))


def blocks(folder, end):
    rows = []
    for iq, q in enumerate(points(folder), 1):
        path = folder/'dir-sum'/f'q{iq:03d}.bin'
        with path.open('rb') as f:
            version, index, ng, axes, band = struct.unpack('<iiiii', f.read(20))
        require((version, index, band) == (1, iq, end) and ng > 0 and
                axes == (3 if np.max(abs(q)) < 1.e-8 else 1) and
                path.stat().st_size == 20+16*axes*ng*ng,
                f'Invalid response header or size in {path}')
        rows.append(dict(q=iq, ng=ng, axes=axes, sha256=digest(path)))
    return rows


def excitation_window(root, end, occ, fields):
    """Independently count pairs outside Max_excitation_energy before exclusions."""
    require(len(fields) == 6, 'Missing excitation window counts')
    final, total, skipped, empty = map(int, fields[:4])
    cutoff, span = map(float, fields[4:])
    require(0 < cutoff < np.inf and 0 <= span < np.inf and end-occ <= final <= end
            and final*occ == total, 'Invalid excitation window')
    data = numbers(root/'dir-wfn/dat.eigenvalue')
    energy = data[1:].reshape(-1, int(data[0]))[:, :end]
    center = (energy.max(axis=0)+energy.min(axis=0))*.5
    skipped_check = empty_check = 0
    maximum = 0.
    for i in range(end-final, end, 256):
        delta = np.abs(center[i:i+256, None]-center[None, :occ])
        maximum = max(maximum, float(delta.max()))
        outside = delta >= cutoff
        skipped_check += int(outside.sum())
        empty_check += int(outside.all(axis=1).sum())
    require(skipped == skipped_check and empty == empty_check and
            abs(maximum-span) <= 1.e-13*max(1., span), 'Inconsistent excitation window counts')
    if skipped:
        print(f'Warning: Max_excitation_energy removes {skipped} of {total} candidate pairs '
              f'and all transitions into {empty} of {final} final bands.', flush=True)
    return dict(cutoff_Ha=cutoff, maximum_midpoint_gap_Ha=span, pairs=total,
                excluded_pairs=skipped, final_bands=final, excluded_final_bands=empty)


def transition_grid(request, records):
    """Replay the native integer inequalities and the automatic grid choice."""
    mode = request.rstrip()
    if mode in ('', 'legacy'):
        require(not records, 'Unexpected transition FFT padding')
        return None

    def rows(name, n, length):
        data = [list(map(int, x[len(name):].split())) for x in records if x.startswith(name+' ')]
        require(len(data) == n and all(len(r) == length for r in data),
                f'Missing or duplicate transition FFT record {name}')
        return data

    require(len(records) == 16, 'Incomplete transition FFT check')
    dimensions, = rows('legacy base', 1, 6)
    legacy, base = dimensions[:3], dimensions[3:]
    span, = rows('box spans', 1, 3)
    fft, = rows('selected', 1, 3)
    projections = rows('projection', 13, 7)
    shifts = sorted(list(x) for x in product((-1, 0, 1), repeat=3) if x > (0, 0, 0))
    require(sorted(r[:3] for r in projections) == shifts and
            all(max(map(abs, r[3:6])) == 4096 and r[6] >= 0 for r in projections),
            'Invalid transition FFT projections')
    require(min(legacy+base+fft) > 0 and min(span) >= 0 and max(legacy+base+span+fft) <= 99999
            and 2*(fft[0]+1)*(fft[1]+1)*(fft[2]+1) < 2**31, 'Invalid transition FFT dimensions')

    def smooth(n):
        for p in (2, 3, 5):
            while n % p == 0:
                n //= p
        return n == 1

    def aligned(n):
        while not smooth(n):
            n += 1
        return n

    def safe(grid):
        if any(n < b or 2*n <= d for n, b, d in zip(grid, base, span)):
            return False
        for row in projections:
            alias = [n*m for n, m in zip(grid, row[:3])]
            if any(abs(x) > d for x, d in zip(alias, span)):
                continue
            if abs(sum(x*y for x, y in zip(alias, row[3:6]))) <= row[-1]:
                return False
        return True

    require(all(smooth(n) for n in fft) and safe(fft), 'Unsafe transition FFT dimensions')
    if mode == 'padded':
        grid = [aligned(max(m, b)) for m, b in zip(legacy, base)]
        while not safe(grid):
            grid = [aligned(n+1) if n <= d else n for n, d in zip(grid, span)]
        require(fft == grid, 'Unexpected padded grid')
    else:
        require(re.fullmatch(r'\d{1,5}x\d{1,5}x\d{1,5}', mode)
                and list(map(int, mode.split('x'))) == fft, 'MPI launch changed RESPACK_FFT_GRID')
    return dict(legacy=legacy, base=base, box_spans=span, projections=projections, selected=fft)


def threshold(folder):
    path = folder/'dir-sum/fermi'
    value = float(path.read_text())
    require(np.isfinite(value), 'Invalid checkpoint Fermi energy')
    return dict(hartree=value, sha256=digest(path))


def previous(folder, root, template, program, end, reweight=False):
    manifest = folder/'band-sum.json'
    data = json.loads(manifest.read_text())
    base = data['end']
    if reweight:
        require(type(base) is int and base == end, 'Reweight at the parent band limit')
    else:
        require(type(base) is int and 0 < base < end, 'Parent must have fewer bands')
    require(data['signature'] == signature(root, template, program, base),
            'Common states, input, executable or environment changed')
    require(data.get('fermi') == threshold(folder), 'Parent Fermi energy changed')
    require(data['blocks'] == blocks(folder, base), 'Parent response changed')
    return base, digest(manifest)


def step(root, template, program, launcher, parent, folder, end, shift_ef=None):
    original = template
    reweight = shift_ef is not None
    base, parent_hash = 0, None
    if reweight:
        require(parent is not None, 'Reweighting requires a parent')
        template = shift_input(template, shift_ef)
    if parent is not None:
        base, parent_hash = previous(parent, root, original, program, end, reweight)
    before = signature(root, template, program, end)
    folder.mkdir()
    for name in ('dir-wfn', 'dir-wan'):
        (folder/name).symlink_to((root/name).resolve(strict=True), target_is_directory=True)
    (folder/'dir-sum').mkdir()
    if parent is not None:
        (folder/'parent-sum').symlink_to((parent/'dir-sum').resolve(strict=True), target_is_directory=True)
    plan = folder/'band-plan'
    plan.write_text(f'{base} {end}\n')
    inp = folder/'input.in'
    inp.write_text(band_input(template, end))
    log = folder/'log.chiqw'
    command = [*launcher, str(program)]
    print(f'Starting {folder} with parent cutoff {base}', flush=True)
    with inp.open('rb') as src, log.open('xb') as out:
        subprocess.run(command, cwd=folder, env=dict(os.environ, RESPACK_BAND_SUM='1'),
                       stdin=src, stdout=out, stderr=subprocess.STDOUT, check=True)
    # Stream verbose production logs rather than loading the pair list into RAM.
    finished = False
    velocity = series = moments = False
    output, windows, records, frozen = [], [], [], []
    expected = before['settings'].get('RESPACK_STATIC_FROZEN_BANDS')
    if expected is not None:
        frozen_bands(expected, end)
    with log.open(errors='replace') as f:
        for line in f:
            if '#TOTAL TIME=' in line:
                finished = True
            if 'velocity: bands occupied irreducible full' in line:
                velocity = True
            if 'chi_fast: static tetrahedron series enabled' in line:
                series = True
            if 'chi_fast: static tetrahedron moments enabled' in line:
                moments = True
            if 'chi_fast: static frozen bands ' in line:
                frozen.append(line.split()[-1])
            if 'transition_grid ' in line:
                records.append(line.split('transition_grid ', 1)[1].strip())
            if 'band_sum excitation window' in line:
                windows.append(line.split()[-6:])
            if 'band_sum occupied skip count base' in line:
                output.append(list(map(int, line.split()[-4:])))
    require(finished and len(output) == 1, f'No verified band sum in {log}')
    require(frozen == ([] if expected is None else [expected.rstrip(' ')]),
            'MPI launch changed the requested frozen bands')
    require(velocity == ('velocity_prefix_sha256' in before['settings']) and
            series == (before['settings'].get('RESPACK_STATIC_SERIES', '').rstrip() == '1') and
            moments == (before['settings'].get('RESPACK_STATIC_MOMENTS', '').rstrip() == '1'),
            'MPI launch changed the requested velocity or tetrahedron settings')
    occ, skip, count, old = output[0]
    require(old == base and skip+count == end and 0 < occ < end, 'Unexpected band range')
    require(len(windows) == 1, 'Expected one excitation window record')
    window = excitation_window(root, end, occ, windows[0])
    grid = transition_grid(before['settings'].get('RESPACK_FFT_GRID', ''), records)
    if reweight:
        require(0 <= skip < occ and threshold(folder) != threshold(parent),
                'Expected a changed threshold and partial occupation')
    elif base:
        require(occ < skip == base and threshold(folder) == threshold(parent),
                'Expected only new empty states at fixed Fermi level')
    else:
        require(0 <= skip <= occ, 'Unexpected virtual band offset')
    require(np.array_equal(numbers(folder/'dir-eps/dat.wgrid'), [1., 0., 0.]),
            'Expected one static dielectric frequency')
    require(before == signature(root, template, program, end) and digest(inp) == before['input'],
            'Inputs changed during the calculation')
    if parent is not None:
        require((base, parent_hash) == previous(parent, root, original, program, end, reweight),
                'Parent changed during the calculation')
    result = dict(base=base, end=end, occupied=occ, skip=skip, count=count,
                  excitation_window=window, transition_grid=grid,
                  parent=str(parent) if parent else None, parent_sha256=parent_hash,
                  fermi=threshold(folder), reweight=reweight,
                  velocity_file=os.environ.get('RESPACK_VELOCITY_FILE'),
                  signature=before, command=command, blocks=blocks(folder, end))
    with (folder/'band-sum.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    return result


def run(root, template, program, launcher, output, bands, parent=None, shift_ef=None):
    require(bands and sorted(set(bands)) == bands and bands[0] > 0, 'Use increasing band limits')
    root = root.resolve(strict=True)
    program = program.resolve(strict=True)
    output.mkdir()
    for end in bands:
        folder = output/f'b{end}'
        step(root, template, program, launcher, parent, folder, end, shift_ef)
        if shift_ef is not None:
            template = shift_input(template, shift_ef)
            shift_ef = None
        print(f'Completed {folder}', flush=True)
        parent = folder.resolve(strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory with dir-wfn and dir-wan')
    parser.add_argument('input', type=Path, help='Template RESPACK input')
    parser.add_argument('output', type=Path, help='New directory for all steps')
    parser.add_argument('--bands', nargs='+', type=int, required=True, help='Increasing band limits')
    parser.add_argument('--parent', type=Path, help='Completed, compatible scan directory, e.g. prior/b500')
    parser.add_argument('--shift-ef', type=float,
                        help='New absolute shift_ef in eV. Repeat the parent band limit first.')
    parser.add_argument('--program', default='calc_chiqw', help='Executable, absolute path or on PATH')
    parser.add_argument('--launcher', default='', help='MPI command, e.g. "mpirun -np 2"')
    args = parser.parse_args()
    program = shutil.which(args.program)
    if not program:
        parser.error('Cannot find calc_chiqw, supply --program')
    parent = args.parent.resolve(strict=True) if args.parent else None
    if args.shift_ef is not None and not parent:
        parser.error('--shift-ef requires --parent')
    run(args.source, args.input.read_text(), Path(program), shlex.split(args.launcher),
        args.output, args.bands, parent, args.shift_ef)


if __name__ == '__main__':
    main()
