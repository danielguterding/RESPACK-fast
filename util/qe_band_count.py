#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check for missing levels below a computed QE band cutoff at fixed potential."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from calc_w4_gpu import host, require
from nc_audit import Fourier, frame, observed, projector_check
from nc_complement import compress, finish, margin, setup
from nc_counts import LIMIT, SCALE, cuts, replay
from nc_operator import Hamiltonian, point, potential
from qe_extend_bands import Source, clear, upload
from scan_bands import digest


def code():
    return {f: digest(Path(__file__).with_name(f)) for f in (
        'qe_band_count.py', 'nc_audit.py', 'nc_counts.py', 'nc_complement.py',
        'qe_extend_bands.py', 'nc_operator.py', 'qe_velocity.py', 'scan_bands.py',
        'calc_w4_gpu.py', 'static_response.py')}


def projector_hash(op):
    """Include the actual phase-expanded binary64 columns in the audit trail."""
    h = hashlib.sha256()
    for i in range(0, len(op.beta), 64):
        h.update(host(op.xp, op.beta[i:i+64]).astype('<c16', copy=False).tobytes())
    return h.hexdigest()


def summary(row, batch, shape, p):
    """Report working sizes. Excludes solver workspace and allocator caching."""
    l, n, nu, w = (row[k] for k in ('low', 'n', 'nu', 'waves'))
    b, z = row['bands'], n-l+nu
    fixed = (b+p)*w
    test = fixed+3*batch*int(np.prod(shape))+256*b
    panels = fixed+z*(w+l+z)+4*batch*int(np.prod(shape))
    trial = n*n+4*n*nu+nu*nu
    factor = 2*n*n+2*n*384
    gib = 16./2**30
    return dict(**row, frame_GiB=test*gib, panels_GiB=panels*gib, trial_GiB=trial*gib,
                factor_GiB=factor*gib, largest_possible_threshold_Ry=row['floor_Ry']-1./256)


def check(src, output, k, floor, *, clip=None, lift=None, batch=16, plan=False, xp=np, log=True):
    """Check one representative. A failing factorization is inconclusive."""
    t0 = perf_counter()
    require(1 <= k <= src.nk and 1 <= batch <= 128 and 1 < src.n < src.sizes[k-1] <= 131072
            and src.n <= 16384, 'Invalid index, panel size or basis')
    require(plan or not output.exists(), 'Choose a new point directory')
    inputs = None if plan else src.fingerprint(k)
    g, states = src.states(k)
    local = potential(src.folder, src.nk, src.cell)
    require(max(local.shape) <= 256, 'Audit supports axes of at most 256')
    p = point(src.folder, k, src.q[k-1], g, src.cell, local.shape, src.nk)
    op = Hamiltonian(p, local, xp, batch)
    mass, lower = projector_check(op)
    edge, parameters = setup(p.kinetic, local, lower, src.n, floor, clip, lift)
    sizes = summary(edge, batch, local.shape, len(op.beta))
    if log:
        print('sizes', sizes, flush=True)
    if plan:
        return sizes
    actions = op.validate(p)
    sha = projector_hash(op)
    clear(xp)
    fft = Fourier(local.shape, xp)
    x = upload(states, xp, xp.complex128)
    labels = 2*src.energy[k-1]
    measured = frame(op, x, labels, fft, mass, batch)
    if log:
        print('frame', measured, perf_counter()-t0, flush=True)
    clear(xp)
    blocks = [compress(op, x, fft, p.fft, edge, parameters, batch)]
    del op, x, p, fft, parameters
    clear(xp)
    if log:
        print('compressed', edge, perf_counter()-t0, flush=True)
    finish(edge, blocks, xp)
    clear(xp)
    require(src.fingerprint(k) == inputs, 'Changed input during audit')
    data = dict(point=k, input_bands=src.n, points=src.nk, backend=xp.__name__,
                inputs=inputs, projector_sha256=sha, code=code(), action_error_Ry=actions,
                frame=measured, edge=edge, elapsed_s=perf_counter()-t0)
    verified = validate(src, data, inputs)
    if log:
        print('point', k, 'margin', edge['margin'], 'successful cuts', len(verified), flush=True)
    output.mkdir()
    f = output/'point.json'
    f.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
    (output/'point.sha256').write_text(digest(f)+'\n')
    return data


def validate(src, data, inputs):
    k, a, b = data['point'], data['frame'], data['edge']
    require(1 <= k <= src.nk and data['points'] == src.nk and data['inputs'] == inputs
            and data['code'] == code() and len(data['projector_sha256']) == 64
            and len(data['action_error_Ry']) == 4 and all(0 <= z < 1.e-10 for z in data['action_error_Ry'])
            and data['input_bands'] == a['bands'] == b['bands'] == src.n
            and a['waves'] == b['waves'] == src.sizes[k-1]
            and a['projectors'] >= b['positive']+b['negative']
            and observed(a) == a['radius_ticks'] and margin(b) == b['margin'],
            'Different inputs, code, dimensions or guard record')
    return cuts(2*src.energy[k-1], b['floor_Ry'], a['radius_ticks'])


def combine(src, output, parts, *, require_cut=()):
    """Recheck every report and retain only simultaneous successes."""
    require(not output.exists() and len(parts) == src.nk, 'Need a new folder and one report per point')
    tables, record = {}, {}
    for part in parts:
        f = part/'point.json'
        sha = digest(f)
        require(sha == (part/'point.sha256').read_text().strip(), 'Changed point record')
        row = json.loads(f.read_text())
        k = row['point']
        require(k not in tables, 'Duplicate point report')
        tables[k] = validate(src, row, src.fingerprint(k))
        record[k] = dict(sha256=sha, point=k, floor_Ry=row['edge']['floor_Ry'],
                         radius_ticks=row['frame']['radius_ticks'], count=len(tables[k]))
    keys = list(range(1, src.nk+1))
    require(sorted(tables) == keys, 'Missing points')
    common = sorted(set.intersection(*map(set, tables.values())))
    require(common and set(require_cut) <= set(common), 'No common result at the requested cuts')
    for n in sorted(set(require_cut) | {common[-1]}):
        for k in keys:
            a, b, cost = tables[k][n]
            r = record[k]
            for t in (a, b):
                value = replay(2*src.energy[k-1], r['floor_Ry'], r['radius_ticks'], n, t)
                require(value <= cost <= LIMIT, 'Failed exact replay')
    array = np.array([[tables[k][n] for k in keys] for n in common], dtype='<i8')
    gaps = (array[:, :, 1]-array[:, :, 0]).min(axis=1)
    floors = array[:, :, 1].min(axis=1)
    output.mkdir()
    path = output/'intervals.npz'
    np.savez_compressed(path, counts=np.array(common, dtype='<i8'), witness=array)
    txt = output/'cuts.tsv'
    with txt.open('w') as f:
        print('bands\tminimum_gap_Ry\tminimum_complement_Ry', file=f)
        for n, g, low in zip(common, gaps, floors):
            print(n, repr(float(g)/SCALE), repr(float(low)/SCALE), sep='\t', file=f)
    report = dict(input_bands=src.n, points=[record[k] for k in keys], ticks_per_Ry=SCALE,
                  limit=LIMIT, count=len(common), highest=common[-1], code=code(),
                  intervals_sha256=digest(path), cuts_sha256=digest(txt))
    (output/'counts.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest='operation', required=True)
    a = cmd.add_parser('check', help='Check one representative and the final complement')
    b = cmd.add_parser('combine', help='Intersect accepted cuts and check required counts')
    for p in (a, b):
        p.add_argument('root', type=Path, help='calculation directory containing dir-wfn')
        p.add_argument('folder', type=Path, help='qe_nc_beta --hamiltonian directory')
        p.add_argument('output', type=Path, help='new result directory')
    a.add_argument('--k', required=True, type=int, help='one-based index in dat.sample-k')
    a.add_argument('--floor', required=True, type=float, help='trial floor for omitted states (Ry)')
    a.add_argument('--clip', type=float, help='kinetic clipping energy (Ry)')
    a.add_argument('--lift', type=float, help='lift deep shifted grid points to at least this value (Ry)')
    a.add_argument('--batch', type=int, default=16, help='DFT panel size')
    a.add_argument('--cupy', action='store_true', help='use one GPU')
    a.add_argument('--plan', action='store_true', help='report dimensions and memory estimates only')
    b.add_argument('parts', nargs='+', type=Path)
    b.add_argument('--require-cut', nargs='+', type=int, default=[], help='fail unless all listed cuts pass')
    args = vars(cli.parse_args())
    src = Source(args.pop('root'), args.pop('folder'))
    if args.pop('operation') == 'combine':
        doc = combine(src, **args)
        print(doc['count'], 'common cuts, highest', doc['highest'])
    else:
        if args.pop('cupy'):
            import cupy
            args['xp'] = cupy
        check(src, **args)


if __name__ == '__main__':
    main()
