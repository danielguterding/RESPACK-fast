#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build a scalar velocity table from QE norm-conserving projectors."""
import argparse
import hashlib
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import struct
from time import perf_counter

import numpy as np

from calc_w4_gpu import expand, host, numbers, require, space
from scan_bands import digest, points, velocity_hash, wave_hash
from static_response import wave_rows


@dataclass
class Atoms:
    step: float
    compact: int
    position: np.ndarray
    orbital: np.ndarray
    site: np.ndarray
    groups: list


def read_vector(f, dtype, size):
    a = np.fromfile(f, dtype, size)
    require(a.size == size and np.isfinite(a).all(), 'Short or nonfinite projector record')
    return a


def atoms(path, nk, cell):
    with path.open('rb') as f:
        require(f.read(4) == b'QENC', 'Invalid qe_nc_beta header')
        version, ns, na, nt, nb, nc = map(int, read_vector(f, '<i4', 6))
        step, = read_vector(f, '<f8', 1)
        require(version == 1 and ns == nk and 1 <= nt <= na and 1 <= nc <= nb
                and 0 < step < .01 and 108+4*nt+32*na+8*nb <= path.stat().st_size,
                'Invalid projector dimensions or step')
        require(np.max(abs(read_vector(f, '<f8', 9).reshape(3, 3)-cell)) < 1.e-10,
                'Different QE and wave cells')
        count = read_vector(f, '<i4', nt).astype(np.int64)
        species = read_vector(f, '<i4', na).astype(np.int64)-1
        starts = read_vector(f, '<i4', na).astype(np.int64)
        position = read_vector(f, '<f8', 3*na).reshape(na, 3)
        require(np.array_equal(np.unique(species), np.arange(nt)) and min(count) >= 0
                and count.sum() == nc and count[species].sum() == nb, 'Wrong QE projector counts')
        begin = np.r_[0, count.cumsum()]
        orbital = np.full(nb, -1, dtype=np.int64)
        site = np.full(nb, -1, dtype=np.int64)
        blocks = {}
        for atom, (start, t) in enumerate(zip(starts, species)):
            width = int(count[t])
            if not width:
                continue
            require(0 <= start <= nb-width, 'Invalid QE projector offset')
            s = slice(start, start+width)
            require((site[s] == -1).all(), 'Overlapping atom projectors')
            orbital[s] = np.arange(begin[t], begin[t+1])
            site[s] = atom
            d = read_vector(f, '<f8', width*width).reshape(width, width).T
            require(np.max(abs(d-d.T)) < 1.e-12, 'Nonsymmetric QE coupling')
            cols, matrices = blocks.setdefault(width, ([], []))
            cols.append(np.arange(start, start+width))
            matrices.append(d)
        require(not f.read(1) and min(site) >= 0, 'Unexpected or missing projector data')
    groups = [(np.stack(cols), np.stack(d)) for cols, d in blocks.values()]
    return Atoms(float(step), nc, position, orbital, site, groups)


def factors(path, k, frac, g, nc):
    ng = len(g)
    with path.open('rb') as f:
        require(tuple(read_vector(f, '<i4', 3)) == (k, ng, nc)
                and np.max(abs(read_vector(f, '<f8', 3)-frac)) < 1.e-12
                and np.array_equal(read_vector(f, '<i4', 3*ng).reshape(ng, 3), g),
                'Different k or ordered plane-wave basis')
        defect, = read_vector(f, '<f8', 1)
        offset = f.tell()
        require(0 <= defect < 1.e-10 and path.stat().st_size == offset+16*ng*nc*7,
                'Failed projector check or invalid file size')
    data = np.memmap(path, mode='r', dtype='<c16', offset=offset, shape=(7, nc, ng))
    return data, float(defect)


def star_data(wave, mesh, cell):
    q = points(wave.parent)
    require(np.max(abs(q)) <= .500001, 'Expected first-zone reciprocal coordinates')
    sym = numbers(wave/'dat.symmetry', np.int64)
    ops = sym[2:].reshape(-1, 12)
    require(len(ops) == sym[0] and sym[0] > 0 and sym[1] > 0 and
            not (ops[0, 9:] % sym[1]).any(), 'Invalid symmetry header or first translation')
    rec = 2*np.pi*np.linalg.inv(cell.T)
    groups = expand(q, mesh, ops, rec@rec.T)
    order, matrices = [], []
    for j, group in enumerate(groups, 1):
        for m in group:
            order.append((j, m.reversal))
            matrices.append(m.reversal*rec.T@m.rotation@np.linalg.inv(rec.T))
    rot = np.array(matrices, dtype='<f8')
    require(np.max(abs(rot@rot.transpose(0, 2, 1)-np.eye(3))) < 1.e-10,
            'Nonorthogonal Cartesian star map')
    return rec, q, np.array(order, dtype='<i4'), np.ascontiguousarray(rot.transpose(0, 2, 1))

def overlaps(x, shifted, data, a, panel, xp):
    """Project all seven operators with bounded plane-wave workspace."""
    out = xp.empty((7, len(x), len(a.site)), dtype=xp.complex128)
    for start in range(0, len(a.site), panel):
        s = slice(start, start+panel)
        sites, rows = np.unique(a.site[s], return_inverse=True)
        orbitals = xp.asarray(a.orbital[s])
        # The atomic phase cancels within beta D beta^H. Restore the
        # undifferentiated phase for both beta and each derivative.
        phase = xp.exp((2j*np.pi)*(xp.asarray(a.position[sites])@shifted.T))[xp.asarray(rows)]
        for t in range(7):
            beta = xp.asarray(data[t])[orbitals].conj()
            beta *= phase
            out[t, :, s] = x@beta.T
            del beta
        del phase
    return out


def couple(u, groups, xp):
    """Apply the real Ry-valued potential in independent atomic blocks."""
    result = xp.empty_like(u)
    for indices, matrices in groups:
        ids = xp.asarray(indices)
        stacked = u[:, ids].transpose(1, 0, 2)
        scaled = stacked@xp.asarray(matrices, dtype=xp.complex128)
        result[:, ids] = scaled.transpose(1, 0, 2)
    return result


def elements(x, g, frac, rec, data, a, initial, final_batch, projector_batch, xp, old=None):
    n = len(x)
    out = np.empty((2, initial, n, 3), dtype='<c16')
    delta = xp.zeros(3)
    shifted = xp.asarray(g+frac)
    axes = xp.asarray(g@rec)
    prev = 0 if old is None else old.shape[2]
    # The initial states are needed on both legs. Skip all intermediate
    # final states covered by a previous table.
    panels = [slice(0, initial)] if prev else []
    panels.extend(slice(i, min(i+final_batch, n)) for i in range(prev, n, final_batch))
    for s in panels:
        block = xp.asarray(np.ascontiguousarray(x[s]))
        norm = xp.sum(xp.abs(block)**2, axis=1)
        require(float(xp.max(xp.abs(norm-1))) < 1.e-7, 'Expected normalized scalar NC wave functions')
        b = overlaps(block, shifted, data, a, projector_batch, xp)
        du = couple(b[0], a.groups, xp)
        if not s.start:
            occ = block[:initial].copy()
            init_d = du[:initial].copy()
            init_v = b[1:, :initial].copy()
        # Output [m, n] = <n|operator|m>. Use one factor 1/2 for Ry -> Ha.
        for axis in range(3):
            p = (occ*axes[:, axis])@block.conj().T
            out[0, :, s, axis] = host(xp, p)
            v = b[1+2*axis:3+2*axis]
            initial_v = init_v[2*axis:2+2*axis]
            result = .5*(init_d@v.conj().transpose(0, 2, 1)+initial_v@du.conj().T)
            delta[axis] = xp.maximum(delta[axis], xp.max(xp.abs(result[0]-result[1])))
            out[1, :, s, axis] = host(xp, (4*result[0]-result[1])/3)
            del v, p, result
        del du, b, block
    overlap = 0.
    if old is not None:
        overlap = float(np.max(abs(old[:, :, :initial]-out[:, :, :initial])))
        require(overlap < 1.e-10, 'Changed initial block of velocity table')
        out[:, :, :prev] = old
    occ_block = out[:, :, :initial]
    err = np.max(abs(occ_block-occ_block.swapaxes(1, 2).conj()))
    step = host(xp, delta)
    require(np.isfinite(out).all() and err < 1.e-10 and np.max(step) < 1.e-4,
            f'Invalid velocities, Hermiticity defect {err}, step changes {step}')
    return out, dict(parent_overlap_error=overlap, max_antihermitian=float(err), step_doubling_error=step.tolist(),
                     max_abs=[float(np.max(abs(y))) for y in out])


def existing(folder, source, wave, sizes, extent, levels, initial, n, order, rot):
    """Reuse only a byte-verified prefix made from the same atomic factors and states."""
    meta, table = folder/'velocity.json', folder/'velocity.bin'
    info = json.loads(meta.read_text())
    prev = info['bands']
    nk = len(sizes)
    require(0 < initial == info['initial'] <= prev < n and info['points'] == nk and
            info['full'] == len(order) and info['script_sha256'] == digest(Path(__file__)),
            'Incompatible parent velocity table')
    old = info['input_sha256']
    sig = source['states'].copy()
    sig['wave_prefix'] = wave_hash(wave/'dat.wfn', sizes, extent, prev)
    sig['dat.eigenvalue'] = old['states']['dat.eigenvalue']
    require(sig == old['states'] and old['projectors'] == source['projectors']
            and energy_hash(levels, nk, prev) == info['energy_prefix_sha256'],
            'Changed orbitals, eigenvalues or projector input')
    with table.open('rb') as f:
        require(f.read(20) == struct.pack('<5i', 1, prev, initial, nk, len(order))
                and f.read(order.nbytes) == order.tobytes() and f.read(rot.nbytes) == rot.tobytes(),
                'Inconsistent previous star map')
    sha = velocity_hash(table, nk, prev)
    require(sha == info['velocity_sha256'], 'Changed parent table')
    array = np.memmap(table, '<c16', 'r', offset=20+80*len(order), shape=(nk, 2, initial, prev, 3))
    return array, info['checks'], dict(bands=prev, velocity_sha256=sha, metadata_sha256=digest(meta))


def energy_hash(levels, nk, n):
    energy = levels[1:].reshape(nk, -1)[:, :n]
    return hashlib.sha256(energy.astype('<f8', copy=False).tobytes()).hexdigest()


def run(root, projectors, output, mesh, initial, *, bands=None, final_batch=1024, projector_batch=128,
        extend=None, xp=np):
    tic = perf_counter()
    mesh = np.asarray(mesh)
    require(mesh.shape == (3,) and np.issubdtype(mesh.dtype, np.integer) and mesh.min() > 0
            and mesh.max() <= 65536 and prod(map(int, mesh)) <= (2**31-1)//24, 'Invalid k mesh')
    wave = root/'dir-wfn'
    cell = np.loadtxt(wave/'dat.lattice')
    require(cell.shape == (3, 3) and np.isfinite(cell).all() and np.linalg.det(cell) > 0,
            'Invalid lattice')
    rec, q, order, rot = star_data(wave, mesh, cell)
    sizes = numbers(wave/'dat.nkm', np.int64)
    levels = numbers(wave/'dat.eigenvalue')
    extent = int(levels[0])
    require(len(sizes) == len(q) and sizes.min() > 0 and extent == levels[0]
            and 0 < extent < 2**31 and len(levels) == 1+extent*len(q), 'Invalid band data')
    n = extent if bands is None else bands
    require(0 < initial <= n <= extent and final_batch >= initial and projector_batch > 0,
            'Expected 0 < initial <= bands <= states and final-batch >= initial')

    def inputs():
        paths = ('dat.lattice', 'dat.sample-k', 'dat.symmetry', 'dat.nkm', 'dat.kg', 'dat.eigenvalue')
        state = {name: digest(wave/name) for name in paths}
        state['wave_prefix'] = wave_hash(wave/'dat.wfn', sizes, extent, n)
        names = ['atoms.bin']+[f'beta{k}.bin' for k in range(1, len(q)+1)]
        return dict(states=state, projectors={name: digest(projectors/name) for name in names})

    require(not output.exists() and not output.is_symlink() and output.parent.is_dir(),
            'Choose a new directory under an existing parent')
    space(output.parent, 20+80*len(order)+96*n*initial*len(q)+1024*(1+len(q)))
    source = inputs()
    a = atoms(projectors/'atoms.bin', len(q), cell)
    info = dict(mesh=mesh.tolist(), bands=n, initial=initial, points=len(q), full=len(order),
                backend=xp.__name__, precision='complex128', step_inverse_bohr=a.step,
                final_batch=final_batch, projector_batch=projector_batch, input_sha256=source,
                script_sha256=digest(Path(__file__)), checks=[])
    info['energy_prefix_sha256'] = energy_hash(levels, len(q), n)
    if extend is not None:
        prior, history, parent = existing(extend, source, wave, sizes, extent, levels, initial, n, order, rot)
        info['parent'] = parent
    output.mkdir()
    temp = output/'velocity.bin.partial'
    with temp.open('xb') as f:
        f.write(struct.pack('<5i', 1, n, initial, len(q), len(order)))
        order.tofile(f)
        rot.tofile(f)
        for k, (g, c) in enumerate(wave_rows(wave, sizes, extent, n), 1):
            frac = q[k-1]
            data, defect = factors(projectors/f'beta{k}.bin', k, frac, g, a.compact)
            previous = None if extend is None else prior[k-1]
            out, checks = elements(c, g, frac, rec, data, a, initial, final_batch, projector_batch, xp, previous)
            if extend is not None:
                key = 'step_doubling_error'
                merged = np.maximum(checks[key], history[k-1][key])
                require(merged.shape == (3,) and np.max(merged) < 1.e-4, 'Invalid parent step check')
                checks[key] = merged.tolist()
            info['checks'].append(dict(k=k, projector_error=defect, **checks))
            out.tofile(f)
            del data, out
    require(source == inputs(), 'Inputs changed while computing velocities')
    info['velocity_sha256'] = velocity_hash(temp, len(q), n)
    if extend is not None:
        require(velocity_hash(temp, len(q), parent['bands']) == parent['velocity_sha256'] and
                digest(extend/'velocity.json') == parent['metadata_sha256'], 'Changed velocity prefix')
    info['elapsed_s'] = perf_counter()-tic
    (output/'velocity.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    temp.rename(output/'velocity.bin')
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='calculation containing dir-wfn')
    parser.add_argument('projectors', type=Path, help='directory with qe_nc_beta output')
    parser.add_argument('output', type=Path, help='new directory for velocity.bin and velocity.json')
    parser.add_argument('--mesh', type=int, nargs=3, required=True)
    parser.add_argument('--initial', type=int, required=True, help='include all partially occupied bands')
    parser.add_argument('--bands', type=int, help='final band prefix, default all')
    parser.add_argument('--final-batch', type=int, default=1024, help='at least --initial')
    parser.add_argument('--projector-batch', type=int, default=128)
    parser.add_argument('--extend', type=Path, help='reuse final bands from an earlier velocity directory')
    parser.add_argument('--cupy', action='store_true', help='use GPU arrays')
    args = vars(parser.parse_args())
    if args.pop('cupy'):
        import cupy
        args['xp'] = cupy
    report = run(**args)
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
