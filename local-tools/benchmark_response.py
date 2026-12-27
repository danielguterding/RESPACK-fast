#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Time the dielectric action on fixed complex fields with different GEMM tiles."""
import argparse
import json
from math import ceil
from pathlib import Path
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'util'))
from calc_w4_gpu import clear, fft_layout, host, require
from scan_bands import digest
from static_response import Model, Response


def measure(op, axis, widths, columns, rounds=1, *, gcr_single=False):
    """Compare every column and independently check the adjoint bilinear identity."""
    require(rounds >= 1 and columns >= 1 and len(widths) and min(widths) >= 1,
            'Choose positive sizes and at least one measured round')
    xp = op.xp
    rng = np.random.default_rng(10807)
    shape = (len(op.keep), 2*columns)
    fields = (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2*len(op.keep))
    yz = xp.asarray(fields)
    y, z = np.hsplit(fields, 2)
    ref, lower = None, None
    original = op.gemm_batch
    rows = []
    norm = np.linalg.norm

    def sync():
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()

    def compare(other):
        u, v = np.hsplit(other-fields, 2)
        denom = max(norm(z)*norm(u), norm(y)*norm(v), 1.e-14)
        error = float(norm(z.conj().T@u-v.conj().T@y)/denom)
        diff = float(norm(other-ref)/max(norm(ref-fields), 1.e-14))
        require(np.isfinite([error, diff]).all(), 'Nonfinite comparison')
        return error, diff

    def timed(width, mixed):
        nonlocal ref, lower
        clear(xp)
        times, adj, delta = [], 0., 0.
        for _ in range(rounds+1):
            sync()
            tic = time.perf_counter()
            if mixed:
                out = op.trial_image(yz, axis)
            else:
                out, floor = op.apply(yz, axis)
            sync()
            times.append(time.perf_counter()-tic)
            other = host(xp, out)
            if ref is None:
                ref, lower = other, floor
            if not mixed:
                require(abs(floor-lower) <= 1.e-12, 'Inconsistent positivity check')
            error, diff = compare(other)
            adj, delta = max(adj, error), max(delta, diff)
            require(max(adj, delta) < (1.e-4 if mixed else 1.e-9),
                    f'Inconsistent action at width {width}, adjoint {adj:g}, relative change {delta:g}')
            del out
        result = dict(warmup_s=times[0], seconds=times[1:], median_s=float(np.median(times[1:])),
                      relative_change=delta, adjoint=adj)
        print(f'width={width} pairs={pairs} mixed={mixed} median={result["median_s"]:.6g}s '
              f'delta={delta:.6g} adjoint={adj:.6g}', flush=True)
        return result

    if op.cache is not None:
        # Keep a streamed, double-precision reference independent of
        # the reuse schedule and exclude this call from the counters.
        cache, op.cache = op.cache, None
        try:
            baseline, lower = op.apply(yz, axis)
            ref = host(xp, baseline)
            del baseline
        finally:
            op.cache = cache
    try:
        for width in dict.fromkeys((op.batch, *widths)):
            op.gemm_batch = width
            pairs = sum(1 for _ in op.batches())*ceil(op.model.occ/width)*ceil(2*columns/op.field_batch)
            row = dict(gemm_batch=width, projection_pairs=pairs, **timed(width, False))
            if gcr_single:
                row['trial'] = timed(width, True)
            rows.append(row)
    finally:
        op.gemm_batch = original
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--mesh', nargs=3, type=int, required=True)
    cli.add_argument('--q', type=int, required=True)
    cli.add_argument('--axis', type=int, default=1)
    cli.add_argument('--cutoff', type=float)
    cli.add_argument('--operator-spec', type=Path)
    cli.add_argument('--velocity', type=Path)
    cli.add_argument('--scratch', type=Path)
    cli.add_argument('--weights', default='calc_chiqw_weights')
    cli.add_argument('--batch', type=int, default=8)
    cli.add_argument('--gemm-batch', type=int, nargs='+', required=True)
    cli.add_argument('--field-batch', type=int, default=3)
    cli.add_argument('--final-batch', type=int, default=0)
    cli.add_argument('--rounds', type=int, default=1)
    cli.add_argument('--columns', type=int, help='Fields per sign, default is the size of the star')
    cli.add_argument('--state-cache-mib', type=int,
                     help='Reuse reversed virtual panels and retain at most this many MiB of states')
    cli.add_argument('--gcr-single', action='store_true',
                     help='Also time approximate search images against the same full action')
    cli.add_argument('--numpy', action='store_true')
    arg = cli.parse_args()
    require(not arg.output.exists(), 'Choose a new report file')
    program = shutil.which(arg.weights)
    require(program, 'Use --weights or place calc_chiqw_weights on PATH')
    if arg.numpy:
        xp = np
    else:
        import cupy as xp
    command = Path(program).resolve(strict=True)
    sha = digest(command)
    model = Model(arg.source, arg.mesh, arg.velocity, operator_spec=arg.operator_spec)
    cutoff = model.source_cutoff if arg.cutoff is None else arg.cutoff
    require(1 <= arg.q <= len(model.stars) and model.source_cutoff <= cutoff <= model.maximum,
            'Bad q or cutoff')
    star = model.stars[arg.q-1]
    require(1 <= arg.axis <= len(star.blocks), 'Bad direction')
    columns = len(star.members) if arg.columns is None else arg.columns
    shape, _ = fft_layout(model.stars, model.mesh)
    grid = tuple(int(a//b) for a, b in zip(shape, model.mesh))
    op = Response(model, arg.q-1, cutoff, grid, arg.batch, command, arg.scratch, xp,
                  field_batch=arg.field_batch, final_batch=arg.final_batch, state_cache_mib=arg.state_cache_mib)
    results = measure(op, arg.axis-1, arg.gemm_batch, columns, arg.rounds, gcr_single=arg.gcr_single)
    require(digest(command) == sha and model.fingerprints == model.verify(), 'Changed inputs')
    doc = dict(source_sha256=model.fingerprints, weights_sha256=sha, backend=xp.__name__,
               backend_version=xp.__version__,
               action_sha256=digest(Path(__file__).resolve().parents[1]/'util/static_response.py'),
               benchmark_sha256=digest(Path(__file__)), mesh=arg.mesh, grid=grid, bands=model.n,
               occupied=model.occ, cutoff_Ry=float(cutoff), q=arg.q, axis=arg.axis, columns=columns,
               batch=op.batch, field_batch=op.field_batch, final_batch=op.final_batch, results=results)
    if op.cache is not None:
        doc['state_cache'] = op.cache.report()
    with arg.output.open('x') as out:
        json.dump(doc, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
