#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Update static Gamma inverses from a saved kinetic band scan and a velocity table."""
import argparse
from copy import copy
from dataclasses import replace
import hashlib
import json
from math import prod
from pathlib import Path
import re
import shutil
import struct

import numpy as np

from calc_w4_gpu import EV, clear, host, inverse_panels, require, space
from reduce_eps_gpu import write_panels
from scan_bands import digest, transition_grid, velocity_hash
from static_response import Model, Response, device_rows, normalized_fft, physical


def native_grid(model):
    """Match the actual transition grid, including any aliasing of the source."""
    sizes, plans, records = {}, [], []
    with (model.path/'log.chiqw').open(errors='replace') as f:
        for line in f:
            match = re.fullmatch(r'\s*nw([xyz])2=\s*(\d+)\s*', line)
            if match:
                key = match[1]
                require(key not in sizes, 'Duplicate FFT size')
                sizes[key] = int(match[2])
            if 'transition_grid ' in line:
                records.append(line.split('transition_grid ', 1)[1].strip())
            if 'chi_fast: FFTW grid ' in line:
                plans.append(list(map(int, line.split('FFTW grid ', 1)[1].split(';')[0].split())))
    manifest = model.manifest
    plan = transition_grid(manifest['signature']['settings'].get('RESPACK_FFT_GRID', ''), records)
    grid = [sizes.get(key, 0) for key in 'xyz']
    require(min(grid) > 0 and prod(grid) < 2**31 and plan == manifest.get('transition_grid')
            and (plan is None or grid == plan['selected']) and plans and all(p == grid for p in plans),
            'Missing or inconsistent native FFT grid')
    return grid


def changes(op, target):
    """Compute three heads and six wings without forming all pair densities."""
    xp, m = op.xp, op.model
    require(op.gamma and np.array_equal(op.dest, np.arange(len(m.ids))) and not op.shift.any()
            and np.array_equal(op.keep, m.stars[op.iq].keep), 'Expected the original Gamma sphere')
    head = xp.zeros(3, dtype=xp.complex128)
    total = xp.zeros((6, *op.shape), dtype=xp.complex128)
    previous, virtual = None, None
    for k, first, last in op.batches():
        j, member = m.ids[k], m.members[k]
        g, coeff = m.states[j]
        key = (j, member.reversal, first)
        if key != previous:
            del virtual
            virtual = device_rows(coeff[first:last], member.reversal, xp)
            previous = key
        occ = device_rows(coeff[:m.occ], member.reversal, xp)
        a, pa = physical(member, g, m.den)
        ia, pa = op.index(a), xp.asarray(pa)
        w = op.scale*op.weights[first-m.skip:last-m.skip, :, k].T
        w *= 1.-m.prob[k, :m.occ, None]*m.prob[k, None, first:last]
        weight = xp.asarray(w)
        e = m.energy[j]
        gap = xp.asarray(e[None, first:last]-e[:m.occ, None])
        keep = m.optical_keep(gap, first)
        reciprocal = xp.where(keep, 1./xp.where(keep, gap, 1.), 0.)
        amp = xp.empty((6, *weight.shape), dtype=xp.complex128)
        for axis in range(3):
            p = ((occ*xp.asarray(a@m.rec[:, axis])).conj()@virtual.T).conj()
            d = xp.asarray(target.correction(k, axis, host(xp, p), first))
            p *= reciprocal
            d *= reciprocal
            head[axis] += xp.sum(weight*(2.*(p.conj()*d).real + abs(d)**2))
            # Conjugate only the weights for the adjoint. The full row is
            # recovered by conjugating the resulting field after its FFT.
            amp[axis] = weight*d
            amp[axis+3] = weight.conj()*d
            del p, d
        for start in range(0, m.occ, op.batch):
            sl = slice(start, min(start+op.batch, m.occ))
            left = normalized_fft(occ[sl]*pa, ia, op.shape, xp)
            for col in range(0, 6, op.field_batch):
                size = min(op.field_batch, 6-col)
                group = slice(col, col+size)
                t = (amp[group, sl].reshape(size*len(left), -1)@virtual)*pa
                right = normalized_fft(t, ia, op.shape, xp).reshape((size, *left.shape))
                del t
                right *= left.conj()
                total[group] += right.sum(axis=1, dtype=xp.complex128)
                del right
            del left
        del occ, amp, weight, reciprocal
    inv = xp.asarray(op.invg)
    wings = xp.stack([xp.fft.fftn(field).ravel()[op.idx]*inv/prod(op.shape) for field in total])
    head, wings = host(xp, head), host(xp, wings)
    require(np.isfinite(head).all() and np.isfinite(wings).all() and not wings[:, op.zero].any(),
            'Invalid Gamma change')
    return head, wings[:3], wings[3:].conj()


def factors(zero, head, col, row):
    """UV uses ordinary matrix multiplication. The two wings are independent."""
    e = np.zeros_like(col)
    e[zero] = 1.
    return np.column_stack((e, col)), np.stack((row+head*e, e))


def relative(actual, expected):
    scales = np.maximum(1., np.linalg.norm(expected, axis=0))
    return float(np.max(np.linalg.norm(actual-expected, axis=0)/scales))


def solve_core(u, v, xu, vx):
    """Return left and right Woodbury factors, checking both small systems."""
    core = np.eye(2)+v@xu
    require(np.isfinite(core).all(), 'Nonfinite Woodbury matrix')
    largest, smallest = np.linalg.svd(core, compute_uv=False)
    require(smallest > 1.e-10*max(1., largest), 'Singular or ill-conditioned Woodbury matrix')
    left = np.linalg.solve(core.T, xu.T).T
    right = np.linalg.solve(core, vx)
    checks = [relative(np.eye(2)+vx@u, core),
              relative(left@core, xu), relative((core@right).T, vx.T)]
    require(all(x < 1.e-9 for x in checks), 'Inconsistent Woodbury solve')
    return left, right, dict(core_condition=float(largest/smallest), core_residual=max(checks))


def check_source(f, sha, op, z, w, xz, wx, width):
    """Test AXZ=Z and WXA=W against the independent, pre-inversion band sum."""
    xp = op.xp
    n = len(z)
    scale = op.invg.copy()
    scale[op.zero] = 1.
    scale = xp.asarray(scale)
    a, b = xp.asarray(xz), xp.asarray(wx)
    left, right = a.copy(), b.copy()
    for first in range(0, n, width):
        sz = min(width, n-first)
        sl = slice(first, first+sz)
        data = np.fromfile(f, dtype='<c16', count=n*sz)
        require(len(data) == n*sz, 'Short Gamma band sum')
        sha.update(memoryview(data).cast('B'))
        chi = xp.asarray(data.reshape(sz, n).T)
        chi *= scale[:, None]
        chi *= op.scale*scale[sl]
        left += chi@a[sl]
        right[:, sl] += b@chi
        del chi, data
    checks = [relative(host(xp, left), z), relative(host(xp, right).T, w.T)]
    require(all(x < 1.e-8 for x in checks), 'Gamma inverse inconsistent with band sum')
    return max(checks)


def update(star, output, op, u, v, f, sha, width, *, limit=2147483639):
    """Read one inverse and its band sum. Read the inverse again only for dense output."""
    n, xp = len(u), op.xp
    # Include two dense probes even if the requested correction is zero.
    rng = np.random.default_rng(20261227)
    a, b = (rng.normal(size=(2, n))+1j*rng.normal(size=(2, n)))/np.sqrt(2*n)
    z, w = np.column_stack((u, a)), np.vstack((v, b))
    xz, wx = xp.zeros(z.shape, dtype=xp.complex128), xp.empty(w.shape, dtype=xp.complex128)
    zd, wd = xp.asarray(z), xp.asarray(w)
    initial = hashlib.sha256()
    for first, block in inverse_panels(star, width, np):
        initial.update(memoryview(block.T).cast('B'))
        sl = slice(first, first+block.shape[1])
        x = xp.asarray(block)
        xz += x@zd[sl]
        wx[:, sl] = wd@x
        del x, block
    xz, wx = host(xp, xz), host(xp, wx)
    source = check_source(f, sha, op, z, w, xz, wx, width)
    vx = wx[:2]
    left, right, info = solve_core(u, v, xz[:, :2], vx)
    # X' - X = -left @ vx. Also test the two actions without ever
    # constructing the product. This suffices for factor-only output.
    tests = [relative(xz[:, :2]-left@(vx@u), left),
             relative((vx-(v@left)@vx).T, right.T)]
    require(all(x < 1.e-9 for x in tests), 'Woodbury factor check failed')
    info.update(source_residual=source, factor_residual=max(tests),
                inverse_payload_sha256=initial.hexdigest())
    if output is None:
        return info, -left, vx
    final = hashlib.sha256()
    yu, vy = xp.zeros_like(zd[:, :2]), xp.empty_like(wd[:2])
    l, r = xp.asarray(left), xp.asarray(vx)

    def panels():
        for first, block in inverse_panels(star, width, np):
            final.update(memoryview(block.T).cast('B'))
            sl = slice(first, first+block.shape[1])
            y = xp.asarray(block)
            y -= l@r[:, sl]
            yu[:] += y@zd[sl, :2]
            vy[:, sl] = wd[:2]@y
            yield host(xp, y)
            del y, block

    new = write_panels(output, n, panels(), limit)
    require(initial.digest() == final.digest(), 'Gamma inverse changed during update')
    checks = [relative(host(xp, yu), left), relative(host(xp, vy).T, right.T)]
    require(all(x < 1.e-9 for x in checks), 'Woodbury action check failed')
    return dict(**info, update_residual=max(checks), output_sha256=new), -left, vx


def run(root, velocity, output, mesh, program, *, batch=16, field_batch=3, final_batch=0,
        dielectric_columns=1024, scratch=None, compact=False, xp=np):
    """Use a new folder for the corrected static response. Never modify the checkpoint."""
    root, velocity = Path(root).resolve(strict=True), Path(velocity).resolve(strict=True)
    output = Path(output)
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir(),
            'Choose a new output directory with an existing parent')
    require(type(dielectric_columns) is int and dielectric_columns > 0, 'Invalid dielectric panel width')
    program = Path(program).resolve(strict=True)
    command_hash = digest(program)
    model = Model(root, mesh)
    require(model.velocity is None, 'Expected a kinetic-only checkpoint')
    target = copy(model)
    target.velocity = velocity
    prefix = velocity_hash(velocity, len(model.stars), model.n)
    target.read_rotations()
    log_hash = digest(root/'log.chiqw')
    grid = native_grid(model)
    iq, = [j for j, star in enumerate(model.stars) if len(star.blocks) == 3]
    star = model.stars[iq]
    n = len(star.keep)
    space(output.parent, (0 if compact else 3*16*n*n)+320*n+16384)
    block = model.manifest['blocks'][iq]
    require((block['q'], block['ng'], block['axes']) == (iq+1, n, 3), 'Wrong Gamma block')
    print(f'Evaluating all Gamma changes on grid {grid} for {model.n} bands', flush=True)
    op = Response(model, iq, model.source_cutoff, grid, batch, program, scratch, xp,
                  field_batch=field_batch, final_batch=final_batch)
    head, col, row = changes(op, target)
    del op.weights
    clear(xp)
    output.mkdir()
    eps = output/'dir-eps'
    dest = eps/f'q{iq+1:03d}'
    if not compact:
        eps.mkdir()
        for name in ('dir-wfn', 'dir-wan'):
            (output/name).symlink_to((root/name).resolve(strict=True), target_is_directory=True)
        for name in ('dat.wgrid', 'dat.ttrhdrn', 'dat.chi_cutoff'):
            shutil.copyfile(root/'dir-eps'/name, eps/name)
        for j in range(len(model.stars)):
            if j != iq:
                finite = eps/f'q{j+1:03d}'
                finite.symlink_to((root/'dir-eps'/finite.name).resolve(strict=True), target_is_directory=True)
        dest.mkdir()
        shutil.copyfile(root/'dir-eps'/dest.name/'dat.sq', dest/'dat.sq')
    np.savez(output/'velocity-change.npz', head=head, column=col, row=row, zero=op.zero)
    report = dict(compact=compact, source=str(root), velocity=str(velocity), bands=model.n, occupied=model.occ,
                  mesh=model.mesh.tolist(), backend=xp.__name__, transition_grid=grid,
                  q=iq+1, ng=n, cutoff_Ry=float(model.source_cutoff), series=model.series, moments=model.moments,
                  dielectric_columns=dielectric_columns, batch=batch, field_batch=field_batch,
                  final_batch=final_batch, velocity_prefix_sha256=prefix, source_sha256=model.fingerprints,
                  helper_sha256=command_hash, log_sha256=log_hash, gamma_sum_sha256=block['sha256'],
                  change_sha256=digest(output/'velocity-change.npz'), directions=[])
    lhs = np.empty((3, n, 2), dtype=np.complex128)
    rhs = np.empty((3, 2, n), dtype=np.complex128)
    sha = hashlib.sha256()
    with (root/'dir-sum'/f'{dest.name}.bin').open('rb') as f:
        header = f.read(20)
        require(header == struct.pack('<5i', 1, iq+1, n, 3, model.n), 'Wrong Gamma band-sum header')
        sha.update(header)
        for axis, path in enumerate(star.blocks):
            u, v = factors(op.zero, head[axis], col[axis], row[axis])
            out = None if compact else dest/path.name
            stats, lhs[axis], rhs[axis] = update(replace(star, blocks=[path]), out, op, u, v, f,
                                                 sha, dielectric_columns)
            clear(xp)
            report['directions'].append(dict(axis=axis+1, file=path.name, **stats))
            print(f'Factored {path.name}, source residual {stats["source_residual"]:.4g}, '
                  f'factor residual {stats["factor_residual"]:.4g}', flush=True)
        require(not f.read(1) and sha.hexdigest() == block['sha256'], 'Changed Gamma band sum')
    heads = np.sum(lhs[:, op.zero, :]*rhs[:, :, op.zero], axis=1)
    bare = EV*(2/np.pi)*(6*np.pi**2/(model.volume*len(model.members)))**(1/3)
    report['uniform_change_eV'] = float(bare*heads.real.mean())
    np.savez(output/'velocity-factors.npz', left=lhs, right=rhs, zero=op.zero)
    report['factors_sha256'] = digest(output/'velocity-factors.npz')
    print(f'Uniform part of W change {report["uniform_change_eV"]:.12g} eV', flush=True)
    require(model.verify() == model.fingerprints and digest(program) == command_hash and
            digest(root/'log.chiqw') == log_hash and velocity_hash(velocity, len(model.stars), model.n) == prefix,
            'Inputs changed during velocity update')
    with (output/'velocity-update.json').open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Kinetic-only scan_bands.py checkpoint')
    parser.add_argument('velocity', type=Path, help='Version 1 kinetic and nonlocal velocity table')
    parser.add_argument('output', type=Path, help='New folder for post-processing')
    parser.add_argument('--mesh', nargs=3, type=int, required=True)
    parser.add_argument('--weights', default='calc_chiqw_weights', help='Path or program name of the weight helper')
    parser.add_argument('--scratch', type=Path, help='Temporary storage for integration weights')
    parser.add_argument('--batch', type=int, default=16, help='Initial bands per FFT batch')
    parser.add_argument('--field-batch', type=int, default=3, help='Wings per projection and FFT tile')
    parser.add_argument('--final-batch', type=int, default=0, help='Maximum final bands on device, 0 for all')
    parser.add_argument('--dielectric-columns', type=int, default=1024, help='Inverse and susceptibility panel width')
    parser.add_argument('--compact', action='store_true', help='Save the inverse change factors only, omit dir-eps')
    parser.add_argument('--numpy', '--cpu', action='store_true', help='Use the NumPy reference backend')
    args = parser.parse_args()
    program = shutil.which(args.weights)
    require(program, 'Build calc_chiqw_weights and use --weights or put it on PATH')
    if args.numpy:
        xp = np
    else:
        import cupy as xp
    run(args.source, args.velocity, args.output, args.mesh, program, batch=args.batch,
        field_batch=args.field_batch, final_batch=args.final_batch, dielectric_columns=args.dielectric_columns,
        scratch=args.scratch, compact=args.compact, xp=xp)


if __name__ == '__main__':
    main()
