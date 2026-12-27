#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Extend scalar NC states at fixed potential, leaving the screening prefix intact."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
from time import perf_counter

import numpy as np

from calc_w4_gpu import host, numbers, require, space
from nc_operator import Hamiltonian, point, potential
from nc_ritz import finish, iterate, residuals, trial
from scan_bands import digest, points, wave_hash
from static_response import wave_rows


def prefix_hash(path, pos, size):
    h = hashlib.sha256()
    with path.open('rb') as f:
        f.seek(pos)
        while size:
            block = f.read(min(size, 8 << 20))
            require(block, 'Truncated wave prefix')
            h.update(block)
            size -= len(block)
    return h.hexdigest()


class Source:
    """Common inputs of the individual point jobs and the final assembly."""

    def __init__(self, root, folder):
        self.wave = w = root/'dir-wfn'
        self.folder = folder
        self.q = points(root)
        self.nk = len(self.q)
        self.sizes = numbers(w/'dat.nkm', np.int64)
        self.cell = np.loadtxt(w/'dat.lattice')
        require(self.cell.shape == (3, 3) and np.isfinite(self.cell).all()
                and np.linalg.det(self.cell) > 0 and len(self.sizes) == self.nk
                and self.sizes.min() > 0, 'Invalid cell or wave sizes')
        energies = numbers(w/'dat.eigenvalue')
        self.n = int(energies[0])
        require(0 < self.n == energies[0] and len(energies) == 1+self.n*self.nk,
                'Invalid eigenvalue count')
        self.energy = energies[1:].reshape(self.nk, self.n)
        require(np.min(np.diff(self.energy), initial=0.) >= -1.e-10, 'Unsorted input states')
        self.stride = [8+16*int(n) for n in self.sizes]
        with (w/'dat.wfn').open('rb') as f:
            require(f.read(12) == struct.pack('<iii', 4, 1, 4)
                    and f.seek(0, 2) == 12+self.n*sum(self.stride), 'Expected scalar wave functions')
        self.fields = ['dat.'+name for name in ('lattice', 'sample-k', 'symmetry', 'nkm', 'kg', 'bandcalc')]
        if (w/'dat.atom_position').is_file():
            self.fields.append('dat.atom_position')
        self.wan = root/'dir-wan'
        self.common = {name: digest(w/name) for name in self.fields+['dat.eigenvalue']}
        self.common.update({name: digest(folder/name) for name in ('atoms.bin', 'potential.bin')})
        self.minimum = 0
        if self.wan.exists() or self.wan.is_symlink():
            for name in ('dat.ns-nb', 'dat.umat'):
                self.common[name] = digest(self.wan/name)
            windows = numbers(self.wan/'dat.ns-nb', np.int64).reshape(-1, 2)
            require(windows.min() >= 0 and windows[:, 1].min() > 0, 'Invalid projection window')
            self.minimum = int(np.max(windows.sum(axis=1)))
            header = numbers(w/'dat.bandcalc')
            require(header.shape == (3,) and header[0] > 0, 'Invalid bandcalc header')
            ef = header[1]
            self.minimum = max(self.minimum, int((self.energy <= ef).sum(axis=1).max()))
            require(0 < self.minimum <= self.n, 'Projection outside the input basis')

    def fingerprint(self, k):
        require(1 <= k <= self.nk, 'Invalid point index')
        offset = 12+self.n*sum(self.stride[:k-1])
        return dict(self.common, waves=prefix_hash(self.wave/'dat.wfn', offset, self.n*self.stride[k-1]),
                    action=digest(self.folder/f'action{k}.bin'), beta=digest(self.folder/f'beta{k}.bin'))

    def states(self, k):
        for i, pair in enumerate(wave_rows(self.wave, self.sizes, self.n, self.n), 1):
            if k == i:
                return pair
        raise ValueError('Missing wave functions')


def clear(xp):
    if xp is not np:
        xp.cuda.Stream.null.synchronize()
        xp.fft.config.get_plan_cache().clear()
        xp.get_default_memory_pool().free_all_blocks()


def upload(x, xp, dtype):
    out = xp.empty(x.shape, dtype=dtype)
    for i in range(0, len(x), 64):
        out[i:i+64] = xp.asarray(np.ascontiguousarray(x[i:i+64], dtype=dtype))
    return out


def accepted(report, src):
    """Check all direct residuals without relying on the iteration history."""
    keep, n, k = report['keep'], report['end'], report['point']
    tol = report['tolerance_Ry']
    require(1 <= k <= src.nk and src.minimum <= keep <= src.n < n <= src.sizes[k-1]
            and 0 < tol <= 1.e-4 and report['plane_waves'] == src.sizes[k-1]
            and 0 < report['guard'] and report['input_bands'] == src.n, 'Incompatible extension')
    for key, count in (('locked', keep), ('new', n-keep)):
        row = report[key]
        r = row['residual_Ry']
        require(len(r) == count and all(0 <= v <= tol for v in r) and row['max_Ry'] == max(r, default=0.)
                and 0 <= row['gram'] < 1.e-9 and 0 <= row['prefix_overlap'] < 1.e-10,
                f'{key} direct residual or overlap test failed')
    probe = report['action_error_Ry']
    require(len(probe) == 4 and all(0 <= v < 1.e-10 for v in probe), 'Invalid h_psi check')
    high = report['new']
    e = np.r_[2*src.energy[k-1, :keep], report['energy_Ry'], high['guard_Ry']]
    require(len(e) == n+1 and np.isfinite(e).all() and np.min(np.diff(e)) >= -1.e-9 and
            np.isfinite(high['guard_residual_Ry']) and high['guard_residual_Ry'] >= 0,
            'Invalid energies or overlap with the frozen prefix')
    require(high['gap_Ry'] == float(e[-1]-e[-2]) and high['separated_from_guard'] ==
            (high['gap_Ry'] > high['guard_residual_Ry']+high['residual_Ry'][-1]),
            'Inconsistent guard diagnostics')
    return e


def solve(root, folder, output, k, bands, *, keep=None, guard=48, batch=16, seed=70837,
          warm=48, refine=72, tolerance=4.e-6, xp=np, log=True):
    """Solve one representative, keeping the low-state bytes exactly fixed."""
    t0 = perf_counter()
    src = Source(root, folder)
    if keep is None:
        keep = src.n
    require(not output.exists() and output.parent.is_dir(), 'Choose a new point directory')
    require(1 <= k <= src.nk and src.minimum <= keep <= src.n < bands and 0 < guard and
            0 < tolerance <= 1.e-4 and refine > 0 and warm >= 0 and batch > 0, 'Invalid extension range')
    count = bands-keep
    require(keep+3*(count+guard) <= src.sizes[k-1], 'Insufficient basis for requested subspace')
    space(output.parent, 16*int(src.sizes[k-1])*count+65536)
    inputs = src.fingerprint(k)
    g, old = src.states(k)
    v = potential(folder, src.nk, src.cell)
    p = point(folder, k, src.q[k-1], g, src.cell, v.shape, src.nk)
    info = dict(point=k, keep=keep, end=bands, input_bands=src.n, plane_waves=len(g), guard=guard,
                tolerance_Ry=tolerance, seed=seed, backend=xp.__name__, fft_batch=batch,
                inputs=inputs, code={s: digest(Path(__file__).with_name(s)) for s in
                                     ('qe_extend_bands.py', 'nc_operator.py', 'nc_ritz.py', 'qe_velocity.py')})
    op = Hamiltonian(p, v, xp, batch)
    info['action_error_Ry'] = op.validate(p)
    low = upload(old[:keep], xp, op.dtype)
    locked = residuals(op, low, 2*src.energy[k-1, :keep])
    info['locked'] = locked
    require(locked['max_Ry'] <= tolerance and locked['gram'] < 1.e-9,
            f"Frozen states failed, maximum residual {locked['max_Ry']} Ry and Gram error {locked['gram']}")

    def initialize(operator):
        z = trial(operator.t, count+guard, seed, xp, operator.dtype, keep)
        if keep < src.n:
            z[:src.n-keep] = upload(old[keep:], xp, operator.dtype)
        return z

    if warm:
        del op, low
        clear(xp)
        single = Hamiltonian(p, v, xp, 2*batch, single=True)
        info['warm_action_error_Ry'] = single.validate(p)
        init, info['warm'] = iterate(single, upload(old[:keep], xp, single.dtype), initialize(single),
                                     count, 1.e-4, warm, restart=12, log=log)
        host_seed = host(xp, init)
        del init, single
        clear(xp)
        op = Hamiltonian(p, v, xp, batch)
        low = upload(old[:keep], xp, op.dtype)
        init = upload(host_seed, xp, op.dtype)
        del host_seed
    else:
        init = initialize(op)
    z, info['refine'] = iterate(op, low, init, count, tolerance, refine, log=log)
    del init
    clear(xp)
    energy, x, info['new'] = finish(op, z, low, count)
    info['energy_Ry'] = energy.tolist()
    accepted(info, src)
    require(inputs == Source(root, folder).fingerprint(k), 'Changed extension input')
    output.mkdir()
    with (output/'states.bin').open('xb') as f:
        for i in range(0, count, 64):
            host(xp, x[i:i+64]).astype('<c16', copy=False).tofile(f)
    info['vectors_sha256'] = digest(output/'states.bin')
    info['elapsed_s'] = perf_counter()-t0
    (output/'point.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    (output/'point.sha256').write_text(digest(output/'point.json')+'  point.json\n')
    print(f"Point {k} through band {bands}, residual {info['new']['max_Ry']:.4g} Ry, "
          f"guard gap {info['new']['gap_Ry']:.5g} Ry, separated {info['new']['separated_from_guard']}",
          flush=True)
    return info


def cutoff(src, rows, lookback, min_gap):
    """Find a common edge where the last two residual intervals are disjoint.

    These are diagnostics for the computed vectors. They cannot certify
    that the iterative subspace contains every lower eigenstate.
    """
    require(len(rows) == src.nk and [d['point'] for d in rows] == list(range(1, src.nk+1))
            and len({(d['keep'], d['end'], d['tolerance_Ry']) for d in rows}) == 1
            and lookback >= 0 and np.isfinite(min_gap) and min_gap >= 0,
            'Missing or inconsistent point data')
    end = rows[0]['end']
    e = np.array([accepted(d, src) for d in rows])
    r = np.array([np.r_[d['locked']['residual_Ry'], d['new']['residual_Ry'],
                        d['new']['guard_residual_Ry']] for d in rows])
    for n in range(end, max(end-lookback, src.n+1)-1, -1):
        gap = e[:, n]-e[:, n-1]
        margin = gap-r[:, n]-r[:, n-1]
        if np.min(margin) > min_gap:
            return n, e[:, :n]/2, gap.tolist(), margin.tolist()
    raise ValueError('No common separated edge. Increase the search range or improve the residuals.')


def transfer(f, out, length):
    while length:
        data = f.read(min(length, 8 << 20))
        require(data, 'Short wave input')
        out.write(data)
        length -= len(data)


def assemble(root, folder, output, parts, *, lookback=0, min_gap=0.):
    """Assemble a new RESPACK input only after all point jobs pass."""
    src = Source(root, folder)
    require(not output.exists() and output.parent.is_dir(), 'Choose a new assembly directory')
    entries = [(json.loads((d/'point.json').read_text()), d) for d in parts]
    entries.sort(key=lambda t: t[0]['point'])
    rows = [r for r, _ in entries]
    n, e, gaps, margins = cutoff(src, rows, lookback, min_gap)
    keep = rows[0]['keep']
    manifests = []
    for k, (info, d) in enumerate(entries, 1):
        p = d/'states.bin'
        require(info['inputs'] == src.fingerprint(k) and info['code'] == rows[0]['code']
                and p.stat().st_size == 16*int(src.sizes[k-1])*(info['end']-keep)
                and digest(p) == info['vectors_sha256'], f'Mismatched point {k} source or vectors')
        sha = digest(d/'point.json')
        require((d/'point.sha256').read_text() == sha+'  point.json\n', 'Changed point manifest')
        manifests.append(sha)
    space(output.parent, 12+n*sum(src.stride)+sum((src.wave/name).stat().st_size for name in src.fields)
          +32*(n+1)*src.nk+65536)
    output.mkdir()
    target = output/'dir-wfn.partial'
    target.mkdir()
    for name in src.fields:
        shutil.copyfile(src.wave/name, target/name)
        require(digest(target/name) == src.common[name], f'Changed {name}')
    with (target/'dat.eigenvalue').open('x') as out:
        print(n, file=out)
        np.savetxt(out, e.ravel(), fmt='%.17g')
    actual = numbers(target/'dat.eigenvalue')
    require(np.array_equal(actual, np.r_[n, e.ravel()]), 'Lossy eigenvalue conversion')
    with (src.wave/'dat.wfn').open('rb') as f, (target/'dat.wfn').open('xb') as out:
        transfer(f, out, 12)
        for k, (info, d) in enumerate(entries):
            transfer(f, out, keep*src.stride[k])
            f.seek((src.n-keep)*src.stride[k], 1)
            ng = int(src.sizes[k])
            tag = struct.pack('<i', 16*ng)
            with (d/'states.bin').open('rb') as high:
                value = hashlib.sha256()
                for j in range(keep, info['end']):
                    block = high.read(16*ng)
                    require(len(block) == 16*ng, 'Truncated new vector')
                    value.update(block)
                    if j < n:
                        out.write(tag)
                        out.write(block)
                        out.write(tag)
                require(not high.read(1) and value.hexdigest() == info['vectors_sha256'],
                        'Changed vectors during assembly')
        require(not f.read(1), 'Extra wave records')
    before = wave_hash(src.wave/'dat.wfn', src.sizes, src.n, keep)
    require(before == wave_hash(target/'dat.wfn', src.sizes, n, keep), 'Changed locked prefix')
    repeat = Source(root, folder)
    require(all(repeat.fingerprint(i) == d['inputs'] for i, d in enumerate(rows, 1)),
            'Changed inputs during assembly')
    report = dict(input_bands=src.n, input_sha256=src.common, keep=keep, prefix_sha256=before,
                  requested=rows[0]['end'], bands=n, points=src.nk, tolerance_Ry=rows[0]['tolerance_Ry'],
                  point_sha256=manifests, code=rows[0]['code'], gap_Ry=gaps,
                  residual_margin_Ry=margins, min_gap_Ry=min_gap, lookback=lookback,
                  max_residual_Ry=max(d[s]['max_Ry'] for d in rows for s in ('locked', 'new')),
                  states_sha256=wave_hash(target/'dat.wfn', src.sizes, n, n),
                  energies_sha256=digest(target/'dat.eigenvalue'))
    if src.wan.exists():
        (output/'dir-wan').symlink_to(src.wan.resolve(strict=True), target_is_directory=True)
    (output/'extension.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    target.rename(output/'dir-wfn')
    print(f'Assembled {n} bands, preserved {keep}, smallest edge margin {min(margins):.5g} Ry')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='operation', required=True)
    p = cmd.add_parser('solve', help='Solve one irreducible point')
    a = cmd.add_parser('assemble', help='Check all points and write a new dir-wfn')
    for s in (p, a):
        s.add_argument('root', type=Path, help='source directory containing dir-wfn')
        s.add_argument('folder', type=Path, help='output of qe_nc_beta --hamiltonian')
        s.add_argument('output', type=Path, help='new directory')
    p.add_argument('--k', required=True, type=int, help='one-based point in dat.sample-k')
    p.add_argument('--bands', required=True, type=int)
    p.add_argument('--keep', type=int, help='frozen states, default all input states')
    p.add_argument('--guard', type=int, default=48, help='additional search states')
    p.add_argument('--batch', type=int, default=16, help='FFTs per application panel')
    p.add_argument('--warm', type=int, default=48, help='FP32 iterations, 0 to disable')
    p.add_argument('--refine', type=int, default=72, help='FP64 iterations')
    p.add_argument('--seed', type=int, default=70837)
    p.add_argument('--tolerance', type=float, default=4.e-6, help='full residual in Ry')
    p.add_argument('--cupy', action='store_true')
    a.add_argument('parts', nargs='+', type=Path)
    a.add_argument('--lookback', type=int, default=0, help='try up to this many fewer final bands')
    a.add_argument('--min-gap', type=float, default=0., help='required margin beyond both residuals in Ry')
    args = vars(parser.parse_args())
    if args.pop('operation') == 'assemble':
        assemble(**args)
    else:
        if args.pop('cupy'):
            import cupy
            args['xp'] = cupy
        solve(**args)


if __name__ == '__main__':
    main()
