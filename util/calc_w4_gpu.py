#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Static, origin-cell Wannier interaction tensor from a completed RESPACK run.

Build supercell Wannier products on one GPU. Stream each irreducible
dielectric block once. NumPy provides a small-system reference backend.
All four orbital indices are explicit. The cRPA exclusion space in the
input dielectric files is unchanged by selecting external orbitals.
"""
import argparse
from dataclasses import dataclass
from math import prod
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np


EV = 27.21151  # src/calc_w4/config.h
Z = np.dtype('<c16')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def marker(stream):
    data = stream.read(4)
    require(len(data) == 4, 'Truncated Fortran record')
    return struct.unpack('<i', data)[0]


def chunks(stream, count):
    """Read exactly one gfortran complex record, including >2 GiB continuations."""
    first = True
    remaining = count * Z.itemsize
    carry = b''
    while True:
        tag = marker(stream)
        size = abs(tag)
        require(0 < size <= remaining, 'Wrong record length or byte order')
        remaining -= size
        todo = size
        while todo:
            take = min(todo, 8 << 20)
            data = stream.read(take)
            require(len(data) == take, 'Truncated complex record')
            todo -= take
            data = carry + data
            end = len(data) // Z.itemsize * Z.itemsize
            if end:
                values = np.frombuffer(data[:end], dtype=Z)
                require(np.isfinite(values).all(), 'Nonfinite complex input')
                yield values
            carry = data[end:]
        require(marker(stream) == (size if first else -size), 'Invalid continuation marker')
        if tag > 0:
            break
        first = False
    require(not carry and not remaining, 'Incomplete complex record')


def numbers(path, dtype=float):
    # Several converter versions arrange text values differently by line.
    with path.open('rb') as f:
        values = np.fromfile(f, sep=' ', dtype=dtype)
        require(not f.read().strip(), f'Malformed numerical field in {path}')
    require(values.size and np.isfinite(values).all(), f'Invalid values in {path}')
    return values


def sorted_rows(g):
    order = np.lexsort(g.T[::-1])
    require(not (np.diff(g[order], axis=0) == 0).all(axis=1).any(), 'Duplicate G')
    return order


@dataclass
class Member:
    k: np.ndarray       # integer mesh index in (-1/2,1/2] in fractional units
    rotation: np.ndarray
    reversal: int
    rewind: np.ndarray  # reciprocal shift made before applying the sign
    translation: np.ndarray

    def positive(self, g):
        return g @ self.rotation.T - self.rewind

    def phase(self, g, denominator):
        # make_eps uses -G on a reversed star, and transposes the matrix.
        # The common reciprocal shift cancels between the two legs.
        numer = (self.positive(g) @ self.translation) % denominator
        if denominator in (1, 2):
            return 1 - 2 * numer
        return np.exp((-2j*np.pi / denominator) * numer)


@dataclass
class Star:
    q: np.ndarray
    members: list
    g: np.ndarray
    norm2: np.ndarray
    keep: np.ndarray
    blocks: list


def expand(points, mesh, operations, metric):
    """Reproduce the point, rotation, time-reversal order used by dat.wan."""
    rotations = operations[:, :9].reshape(-1, 3, 3).transpose(0, 2, 1)
    require(np.array_equal(rotations[0], np.eye(3)), 'Expected identity first')
    for rot in rotations:
        require(abs(round(np.linalg.det(rot))) == 1 and
                np.allclose(rot.T @ metric @ rot, metric, atol=1.e-7, rtol=2.e-6),
                'Rotation is inconsistent with reciprocal lattice')
    seen = {}
    groups = []
    for iq, q in enumerate(points):
        group = []
        for op, rot in zip(operations, rotations):
            positive = rot @ q
            for sign in (1, -1):
                scaled = sign * positive * mesh
                raw = np.rint(scaled).astype(np.int64)
                require(np.max(np.abs(raw-scaled)) < 1.e-5, 'Incommensurate mesh or shifted input')
                k = mesh//2 - (mesh//2 - raw) % mesh
                key = tuple(k)
                if key in seen:
                    require(seen[key] == iq, 'Overlapping irreducible stars')
                    continue
                seen[key] = iq
                shift = sign * ((k - raw) // mesh)
                group.append(Member(k, rot, sign, shift, op[9:]))
        groups.append(group)
    require(len(seen) == prod(map(int, mesh)), 'Incomplete reciprocal mesh')
    return groups


def geometry(root, mesh):
    wave, eps = root/'dir-wfn', root/'dir-eps'
    cell = np.loadtxt(wave/'dat.lattice')
    require(cell.shape == (3, 3) and np.isfinite(cell).all() and np.linalg.det(cell) > 0,
            'Invalid lattice')
    volume = float(np.linalg.det(cell))
    reciprocal = 2*np.pi*np.linalg.inv(cell.T)
    settings = numbers(wave/'dat.bandcalc')
    # Third entry is the total energy. Some converters write a zero placeholder.
    require(len(settings) == 3 and settings[0] > 0, 'Invalid dat.bandcalc')
    grid = numbers(eps/'dat.wgrid')
    require(grid.shape == (3,) and grid[0] == 1 and np.all(grid[1:] == 0),
            'Expected one static dielectric frequency')
    cutoff, = numbers(eps/'dat.chi_cutoff')
    require(0 < cutoff <= settings[0] + 1.e-6, 'Dielectric sphere exceeds wave basis')
    raw = numbers(wave/'dat.sample-k')
    points = raw[1:].reshape(-1, 3)
    require(raw[0] == len(points) and np.max(np.abs(points)) <= .500001, 'Invalid sample-k')
    sym = numbers(wave/'dat.symmetry', np.int64)
    operations = sym[2:].reshape(-1, 12)
    require(len(operations) == sym[0] and sym[0] > 0 and sym[1] > 0 and
            not (operations[0, 9:] % sym[1]).any(), 'Invalid symmetry header or first translation')
    groups = expand(points, mesh, operations, reciprocal @ reciprocal.T)
    sizes = numbers(wave/'dat.nkm', np.int64)
    kg = numbers(wave/'dat.kg', np.int64)
    require(len(sizes) == len(points) and sizes.min() > 0, 'Invalid plane-wave counts')
    first = 0
    stars = []
    for i, (q, group, size) in enumerate(zip(points, groups, sizes), 1):
        require(first < len(kg) and kg[first] == size, 'Mismatch between dat.kg and dat.nkm')
        stop = first + 1 + 3*int(size)
        g = kg[first+1:stop].reshape(int(size), 3)
        g = g[sorted_rows(g)]
        first = stop
        norm2 = np.sum(((g + q) @ reciprocal)**2, axis=1)
        require(norm2.max() <= settings[0] + 1.e-5, 'Plane-wave cutoff mismatch')
        keep = np.flatnonzero(norm2 <= cutoff)
        folder = eps/f'q{i:03d}'
        sq = numbers(folder/'dat.sq')
        require(sq.shape == (3,) and np.allclose(sq, q, atol=1.e-6, rtol=0),
                f'Inconsistent momenta at {folder}')
        gamma = np.max(np.abs(q)) < 1.e-8
        files = [folder/f'dat.epsqw.{600+j}' for j in range(3 if gamma else 1)]
        require(len(keep) and all(f.is_file() for f in files), f'Missing dielectric data at {folder}')
        if gamma:
            require(len(group) == 1 and np.count_nonzero(norm2 == 0) == 1,
                    'Inconsistent origin of the reciprocal grid')
        stars.append(Star(q, group, g, norm2, keep, files))
    require(first == len(kg) and sum(len(s.blocks) == 3 for s in stars) == 1,
            'Inconsistent basis or missing Gamma')
    return stars, int(sym[1]), volume


def fft_layout(stars, mesh, grid=None, allow_alias=False):
    """A sufficient no-wrap test for the *product*, including the bare sphere."""
    maximum = np.zeros(3, dtype=np.int64)
    for star in stars:
        for member in star.members:
            h = member.k + mesh * member.reversal * member.positive(star.g)
            maximum = np.maximum(maximum, np.max(np.abs(h), axis=0))
    # A sampled Fourier component can receive a spurious contribution only
    # if h_i - h_j + h_field is a nonzero multiple of the supercell grid.
    minimum = 3*maximum // mesh + 1
    if grid is None:
        grid = minimum.copy()
        for d in range(3):
            while True:
                k = int(grid[d])
                for p in (2, 3, 5, 7):
                    while k % p == 0:
                        k //= p
                if k == 1:
                    break
                grid[d] += 1
    shape = mesh * grid
    require(np.all(2*maximum < shape), 'The specified FFT grid aliases the wavefunctions')
    safe = bool(np.all(grid >= minimum))
    require(safe or allow_alias, f'Use at least {minimum.tolist()} for the product FFT '
            'or --allow-aliasing for a deliberate grid comparison')
    return tuple(map(int, shape)), safe


def indices(h, shape):
    return np.ravel_multi_index(h.T, shape, mode='wrap')


def select(text, count):
    if text is None:
        return np.arange(count)
    result = []
    for part in text.split(','):
        bounds = [int(x) for x in part.split('-')]
        require(1 <= len(bounds) <= 2 and 1 <= bounds[0] <= bounds[-1] <= count,
                'Invalid 1-based orbital number or range')
        result.extend(range(bounds[0]-1, bounds[-1]))
    require(result and len(set(result)) == len(result), 'Repeated or empty set of orbitals')
    return np.array(result)

def orbitals(path, stars, mesh, shape, selection, xp):
    """The dat.wan records already include the full-zone Bloch phases."""
    size = prod(shape)
    with path.open('rb') as f:
        require(marker(f) == 4, 'Expected 4-byte little-endian Fortran record markers')
        nw = marker(f)
        require(nw > 0 and marker(f) == 4, 'Invalid Wannier header')
        chosen = select(selection, nw)
        result = xp.zeros((len(chosen), size), dtype=xp.complex128)
        for star in stars:
            length = nw*len(star.g)
            buf = np.empty(length, dtype=Z)
            for member in star.members:
                pos = 0
                for data in chunks(f, length):
                    buf[pos:pos+len(data)] = data
                    pos += len(data)
                positive = member.positive(star.g)
                # Reversal negates the sorted list, without re-sorting it.
                g = positive[sorted_rows(positive)] * member.reversal
                order = indices(mesh*g + member.k, shape)
                result[:, xp.asarray(order)] = xp.asarray(buf.reshape(nw, -1)[chosen])
        require(not f.read(1), 'Extra dat.wan records')
    # One transform at a time limits peak storage on the GPU.
    for j in range(len(chosen)):
        result[j] = xp.fft.ifftn(result[j].reshape(shape)).reshape(-1) * (size/np.sqrt(prod(mesh)))
    return result, chosen + 1


def layout(stars, mesh, shape):
    positions, scale = [], []
    for star in stars:
        inv = np.zeros_like(star.norm2)
        np.divide(1., np.sqrt(star.norm2), out=inv, where=star.norm2 > 0)
        for member in star.members:
            h = member.k + mesh * member.reversal * member.positive(star.g)
            positions.append(indices(-h, shape))
            scale.append(inv)
    order = np.concatenate(positions)
    factors = np.concatenate(scale)
    require(np.count_nonzero(factors == 0) == 1 and len(np.unique(order)) == len(order),
            'Missing origin or repeated reciprocal index')
    return order, factors


def clear(xp):
    if xp is not np:
        xp.fft.config.get_plan_cache().clear()
        xp.get_default_memory_pool().free_all_blocks()


def host(xp, a):
    return a if xp is np else xp.asnumpy(a)


def charge_products(rho, f, shape, order, scale, batch, xp):
    """Sample FFT[conj(w_i) w_j] at -(q+G). Check overlap before scaling."""
    n = len(f)
    gram = np.empty(n*n, dtype=Z)
    zero, = np.flatnonzero(scale == 0)
    idx, factor = xp.asarray(order), xp.asarray(scale)
    for j in range(0, n*n, batch):
        stop = min(j+batch, n*n)
        pair = xp.arange(j, stop)
        data = f[pair//n].conj() * f[pair % n]
        fourier = xp.fft.fftn(data.reshape((-1,) + shape), axes=(1, 2, 3))
        del data
        sample = fourier.reshape(stop-j, -1)[:, idx] / prod(shape)
        del fourier
        gram[j:stop] = host(xp, sample[:, zero])
        sample *= factor
        if xp is np:
            rho[j:stop] = sample
        else:
            xp.ascontiguousarray(sample).get(out=rho[j:stop])
        del sample
    error = float(abs(gram.reshape(n, n) - np.eye(n)).max())
    require(0 <= error < 1.e-6, f'Wannier overlap check failed, maximum error {error:.6g}')
    return error


def inverse(star, xp):
    size = len(star.keep)
    total = xp.zeros(size*size, dtype=xp.complex128)
    for file in star.blocks:
        offset = 0
        with file.open('rb') as f:
            for data in chunks(f, size*size):
                total[offset:offset+len(data)] += xp.asarray(data)
                offset += len(data)
            require(not f.read(1), f'Extra dielectric record in {file}')
    if len(star.blocks) > 1:
        total /= len(star.blocks)
    return total.reshape(size, size).T


def contract(stars, denominator, volume, rho, n, xp):
    """Apply the two-leg translation phase before the two matrix products."""
    nq = sum(len(s.members) for s in stars)
    pref = EV * 4*np.pi / (volume*nq)
    bare_head = EV * (2/np.pi) * (6*np.pi**2/(volume*nq))**(1/3)
    head = None
    bare = xp.zeros((n*n, n*n), dtype=xp.complex128)
    correction = xp.zeros_like(bare)
    offset = 0
    for iq, star in enumerate(stars, 1):
        a = inverse(star, xp)
        if len(star.blocks) == 3:
            zero, = np.flatnonzero(star.norm2[star.keep] == 0)
            head = bare_head*float(a[zero, zero].real)
        diag = xp.arange(len(a))
        a[diag, diag] -= 1.
        for member in star.members:
            end = offset + len(star.g)
            b = xp.asarray(np.ascontiguousarray(rho[:, offset:end]))
            offset = end
            bare += b @ b.conj().T
            low = xp.ascontiguousarray(b[:, xp.asarray(star.keep)])
            del b
            if (member.translation % denominator).any():
                low *= xp.asarray(member.phase(star.g[star.keep], denominator))
            kernel = a if member.reversal == 1 else a.T
            correction += (low @ kernel) @ low.conj().T
            del low, kernel
        del a
        print(f'Processed dielectric star {iq} of {len(stars)}', flush=True)
    require(offset == rho.shape[1] and head is not None, 'Incomplete density sum')

    def tensor(matrix):
        # Matrix row (i,j), column (l,k), output (i,j,k,l).
        return host(xp, matrix).reshape((n,)*4).swapaxes(2, 3)

    unit = np.einsum('ij,kl->ijkl', np.eye(n), np.eye(n))
    v = pref*tensor(bare) + bare_head*unit
    w = v + pref*tensor(correction) + (head-bare_head)*unit
    require(np.isfinite(v).all() and np.isfinite(w).all(), 'Nonfinite interaction tensor')
    return dict(V=v, W=w, bare_head_eV=bare_head, screened_head_eV=head)


def run(root, mesh, *, grid=None, selection=None, batch=1, scratch=None, allow_alias=False, xp=np):
    mesh = np.asarray(mesh, dtype=np.int64)
    require(mesh.shape == (3,) and np.all(mesh >= 1) and batch >= 1, 'Invalid mesh or batch')
    stars, denominator, volume = geometry(root, mesh)
    shape, safe = fft_layout(stars, mesh, grid, allow_alias)
    print(f'Supercell grid {shape}, sufficient no-alias test {safe}', flush=True)
    order, scale = layout(stars, mesh, shape)
    f, chosen = orbitals(root/'dir-wan'/'dat.wan', stars, mesh, shape, selection, xp)
    clear(xp)
    n = len(chosen)
    needed = n*n*len(order)*Z.itemsize
    print(f'{n} orbitals, {needed/(1<<30):.2f} GiB density scratch', flush=True)
    require(shutil.disk_usage(scratch or tempfile.gettempdir()).free >= needed,
            'Insufficient space for density scratch, select a larger --scratch directory')
    with tempfile.TemporaryFile(dir=scratch) as tmp:
        rho = np.memmap(tmp, dtype=Z, mode='w+', shape=(n*n, len(order)))
        error = charge_products(rho, f, shape, order, scale, batch, xp)
        print(f'Maximum overlap error {error:.6g}', flush=True)
        del f, order, scale
        clear(xp)
        values = contract(stars, denominator, volume, rho, n, xp)
        del rho
    return dict(**values, orbitals=chosen, mesh=mesh, grid=np.array(shape)//mesh,
                sufficient_fft_grid=safe, overlap_error=error, unit='eV')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Directory containing dir-wfn, dir-wan and dir-eps')
    parser.add_argument('output', type=Path, help='New NPZ file, tensors in eV')
    parser.add_argument('--mesh', nargs=3, type=int, required=True, help='Full, Gamma-centered mesh')
    parser.add_argument('--grid', nargs=3, type=int, help='Primitive-cell FFT dimensions')
    parser.add_argument('--allow-aliasing', action='store_true', help='Permit an underresolved product grid')
    parser.add_argument('--orbitals', help='1-based indices or ranges, e.g. 1-4,9 (default all)')
    parser.add_argument('--scratch', type=Path, help='Directory for temporary density storage')
    parser.add_argument('--batch', type=int, default=1, help='Orbital pairs per FFT batch')
    parser.add_argument('--cpu', action='store_true', help='Use NumPy for small reference tests')
    args = parser.parse_args()
    require(not args.output.exists(), 'Choose a new output file')
    xp = np
    if not args.cpu:
        import cupy as xp
    values = run(args.run, args.mesh, grid=args.grid, selection=args.orbitals, batch=args.batch,
                 scratch=args.scratch, allow_alias=args.allow_aliasing, xp=xp)
    with args.output.open('xb') as f:
        np.savez(f, **values)
    print('W[0,0,0,0] in eV', values['W'][0, 0, 0, 0])


if __name__ == '__main__':
    main()
