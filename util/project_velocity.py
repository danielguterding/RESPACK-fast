#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Project an inverse velocity change onto Wannier pairs on a single primitive cell."""
import argparse
import json
from math import prod
from pathlib import Path

import numpy as np

from calc_w4_gpu import EV, fft_layout, geometry, host, indices, marker, packets, require, select
from scan_bands import digest
from static_response import normalized_fft


def load(update, root, xp):
    """Match the compact inverse factors to the kinetic scan and its Wannier gauge."""
    meta = json.loads((update/'velocity-update.json').read_text())
    root = Path(root or meta['source']).resolve(strict=True)
    mesh = np.asarray(meta['mesh'])
    require(mesh.shape == (3,) and np.issubdtype(mesh.dtype, np.integer)
            and 0 < mesh.min() <= mesh.max() <= 65536, 'Invalid mesh')
    manifest = root/'band-sum.json'
    require(digest(manifest) == meta['source_sha256']['band-sum.json'], 'Different kinetic scan')
    scan = json.loads(manifest.read_text())
    files = scan['signature']['files']
    for name in ['dir-wfn/dat.'+s for s in ('lattice', 'symmetry', 'nkm', 'kg', 'sample-k', 'bandcalc')]:
        require(digest(root/name) == files[name], 'Different '+name)
    for name in ('dir-eps/dat.chi_cutoff', 'dir-eps/dat.wgrid', 'dir-wan/dat.wan'):
        require(digest(root/name) == meta['source_sha256'][name], 'Different '+name)
    stars, den, volume = geometry(root, mesh)
    star, = [s for s in stars if len(s.blocks) == 3]
    member, = star.members
    require(not member.k.any() and member.reversal == 1 and not member.rewind.any()
            and np.array_equal(member.rotation, np.eye(3)) and not (member.translation % den).any(),
            'Expected the identity action at Gamma')
    n = len(star.keep)
    path = update/'velocity-factors.npz'
    require(n == meta['ng'] and digest(path) == meta['factors_sha256']
            and meta['q'] == 1+next(i for i, s in enumerate(stars) if s is star)
            and scan['blocks'][meta['q']-1]['sha256'] == meta['gamma_sum_sha256']
            and scan['end'] == meta['bands'] and not scan.get('velocity_file'),
            'Wrong factors or source')
    with np.load(path, allow_pickle=False) as data:
        left, right, zero = data['left'], data['right'], int(data['zero'])
    require(left.shape == (3, n, 2) and right.shape == (3, 2, n)
            and left.dtype == right.dtype == np.complex128
            and np.isfinite(left).all() and np.isfinite(right).all()
            and 0 <= zero < n and star.norm2[star.keep[zero]] == 0., 'Invalid factorization')
    heads = np.sum(left[:, zero]*right[:, :, zero], axis=1)
    bare = EV*(2/np.pi)*(6*np.pi**2/(volume*prod(mesh.tolist())))**(1/3)
    uniform = float(bare*heads.real.mean())
    require(abs(uniform-meta['uniform_change_eV']) < 1.e-12, 'Different uniform change')
    # The right matrix is applied to F^H. Evaluate its adjoint in
    # precisely the same way as the left columns, then conjugate.
    factors = np.vstack((left.transpose(0, 2, 1).reshape(6, n), right.conj().reshape(6, n)))
    return root, meta, stars, star, mesh, volume, xp.asarray(factors), uniform


def project(stream, fields, batch, xp):
    """Sum the k-diagonal products. Each packet has its own common plane-wave shift."""
    shape = fields.shape[1:]
    count, size = 0, prod(shape)
    result = gram = None
    for order, states in stream:
        require(len(np.unique(order)) == len(order), 'Aliased wave-function rows')
        n = len(states)
        if count == 0:
            gram = xp.zeros((n, n), dtype=xp.complex128)
            result = xp.zeros((len(fields), n, n), dtype=xp.complex128)
        psi = normalized_fft(xp.asarray(states), xp.asarray(order), shape, xp).reshape(n, size)
        left = psi.conj().T
        gram += (psi@left).T
        for start in range(0, len(fields), batch):
            tile = fields[start:start+batch]
            work = tile.reshape(len(tile), 1, size)*psi
            value = (work.reshape(-1, size)@left).reshape(len(tile), n, n)
            result[start:start+batch] += value.transpose(0, 2, 1)
            del work, value
        del psi, left
        count += 1
    require(count > 0, 'No Wannier records')
    error = float(xp.max(abs(gram/(count*size)-xp.eye(n))))
    require(0 <= error < 1.e-6 and bool(xp.isfinite(result).all()), 'Invalid overlap or velocity fields')
    return host(xp, result)/(count*size), error, count


def tensor(left, right, uniform):
    """Expand six products with W4 ordering (i,j,k,l), in eV."""
    n = left.shape[1]
    require(left.shape == right.shape == (6, n, n) and n > 0 and np.isfinite(uniform),
            'Wrong projected factor dimensions')
    result = np.einsum('tij,tlk->ijkl', left, right)
    i = np.arange(n)
    result[i[:, None], i[:, None], i, i] += uniform
    require(np.isfinite(result).all(), 'Nonfinite tensor change')
    return result


def run(update, *, root=None, selection=None, grid=None, allow_alias=False, field_batch=2, expand=False, xp=np):
    require(type(field_batch) is int and field_batch > 0, 'Use a positive field batch')
    if grid is not None:
        grid = np.asarray(grid)
        require(grid.shape == (3,) and np.issubdtype(grid.dtype, np.integer) and grid.min() > 0,
                'Invalid primitive grid')
    update = Path(update)
    root, meta, stars, star, mesh, volume, factors, uniform = load(update, root, xp)
    full, safe = fft_layout(stars, mesh, grid, allow_alias)
    shape = tuple(int(d//m) for d, m in zip(full, mesh))
    g = star.g[star.keep]
    length = np.sqrt(star.norm2[star.keep])
    invg = np.divide(1., length, out=np.zeros_like(length), where=length > 0.)
    # F_ij(G) samples FFT[conj(w_i) w_j] at -G. Thus expand the
    # potential with positive phase and a vanishing G=0 component.
    idx = indices(g, shape)
    require(len(np.unique(idx)) == len(g), 'Aliased Gamma factors')
    fields = normalized_fft(factors*xp.asarray(invg), xp.asarray(idx), shape, xp)
    path = root/'dir-wan/dat.wan'
    with path.open('rb') as src:
        require(marker(src) == 4, 'Invalid Wannier header')
        nw = marker(src)
        require(nw > 0 and marker(src) == 4, 'Invalid Wannier count')
        chosen = select(selection, nw)
        # With stride one packets returns g+k_index instead of g. This
        # adds a common integer shift at each k which cancels in every
        # orbital product, including on an intentionally coarse grid.
        stream = packets(src, stars, np.ones(3, dtype=np.int64), shape, nw, chosen)
        values, error, count = project(stream, fields, field_batch, xp)
    require(count == prod(map(int, mesh)) and digest(path) == meta['source_sha256']['dir-wan/dat.wan'],
            'Wrong k count or changed Wannier orbitals')
    pref = EV*4*np.pi/(volume*count*3)
    left, right = pref*values[:6], values[6:].conj()
    report = dict(left=left, right=right, uniform_eV=uniform, orbitals=chosen+1,
                  mesh=mesh, grid=np.asarray(shape), overlap_error=error, unit='eV',
                  sufficient_fft_grid=safe, factors_sha256=meta['factors_sha256'],
                  scan_sha256=meta['source_sha256']['band-sum.json'],
                  wannier_sha256=meta['source_sha256']['dir-wan/dat.wan'])
    if expand:
        report['delta_W'] = tensor(left, right, uniform)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('update', type=Path, help='Completed update_velocity.py output, including compact runs')
    parser.add_argument('output', type=Path, help='New NPZ file for projected changes')
    parser.add_argument('--source', type=Path, help='Relocated kinetic scan')
    parser.add_argument('--orbitals', help='One-based Wannier labels and ranges, e.g. 1-3,6')
    parser.add_argument('--field-batch', type=int, default=2, help='Potentials per matrix product')
    parser.add_argument('--grid', nargs=3, type=int, help='Primitive grid of the kinetic interaction')
    parser.add_argument('--allow-aliasing', action='store_true', help='Match an intentionally coarse grid')
    parser.add_argument('--expand', action='store_true', help='Also store the full change delta_W in eV')
    parser.add_argument('--cpu', '--numpy', action='store_true', help='Use the NumPy reference backend')
    args = parser.parse_args()
    require(not args.output.exists(), 'Choose a new NPZ file')
    if args.cpu:
        xp = np
    else:
        import cupy as xp
    doc = run(args.update, root=args.source, selection=args.orbitals, grid=args.grid, allow_alias=args.allow_aliasing,
              field_batch=args.field_batch, expand=args.expand, xp=xp)
    with args.output.open('xb') as out:
        np.savez(out, **doc)
    print('Uniform change in eV', doc['uniform_eV'], 'maximum overlap error', doc['overlap_error'])


if __name__ == '__main__':
    main()
