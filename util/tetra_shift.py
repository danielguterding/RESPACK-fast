#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure scalar occupations in RESPACK's linear tetrahedra and find shift_ef.

Read dir-wfn only. A Fermi level from smeared occupations can change the
particle count when the integration rule changes. No input is modified.
"""
import argparse
from itertools import permutations
import json
from pathlib import Path
import struct
import sys

import numpy as np

from calc_w4_gpu import expand, numbers, require
from scan_bands import digest, points


AU = 27.21151  # src/chiqw/config.h, eV per Hartree
DIAGONALS = np.ones((4, 3), dtype=np.int64)
DIAGONALS[np.arange(3), np.arange(3)] = -1


def occupied(bounds, mu):
    """Fraction strictly below mu for sorted vertices of each tetrahedron."""
    require(bounds.ndim == 2 and bounds.shape[1] == 4 and len(bounds) and
            np.isfinite(bounds).all() and np.isfinite(mu) and
            (np.diff(bounds, axis=1) >= 0).all(), 'Expected four ordered finite energies')
    a, b, c, d = bounds.T
    result = ((mu >= d) & (mu > a)).astype(float)
    one = (mu >= a) & (mu < b)
    two = (mu >= b) & (mu < c)
    three = (mu >= c) & (mu < d)
    # No division between vertices on the same side of the plane.
    i, j, k, l = bounds[one].T
    result[one] = (mu-i)/(j-i)*((mu-i)/(k-i))*((mu-i)/(l-i))
    i, j, k, l = bounds[two].T
    ac, ad, bc, bd = (mu-i)/(k-i), (mu-i)/(l-i), (mu-j)/(k-j), (mu-j)/(l-j)
    result[two] = ac*ad+(1-ad)*ac*bd+(1-ac)*bc*bd
    i, j, k, l = bounds[three].T
    result[three] = 1.-(l-mu)/(l-i)*((l-mu)/(l-j))*((l-mu)/(l-k))
    require(np.isfinite(result).all() and 0 <= result.min() and result.max() <= 1.+1.e-14,
            'Invalid occupied volume')
    return result


def tetrahedra(index, diag):
    """Six tetrahedra per periodic grid box, split along one body diagonal."""
    require(index.ndim == 3 and min(index.shape) > 0 and
            np.issubdtype(index.dtype, np.integer) and
            any(np.array_equal(diag, d) for d in DIAGONALS), 'Invalid grid or diagonal')
    mesh = np.array(index.shape)
    base = np.indices(index.shape).reshape(3, -1).T+(diag < 0)
    blocks = []
    for order in permutations(range(3)):
        step = np.vstack([np.zeros((1, 3), dtype=int), np.diag(diag)[list(order)]])
        vertices = (base[:, None, :]+np.cumsum(step, axis=0)) % mesh
        blocks.append(index[tuple(np.moveaxis(vertices, 2, 0))])
    return np.concatenate(blocks)


class Integrator:
    def __init__(self, energies, index, diagonal):
        require(energies.ndim == 2 and min(energies.shape) > 0 and np.isfinite(energies).all()
                and np.all(np.diff(energies, axis=1) >= -1.e-10) and
                np.array_equal(np.unique(index), np.arange(len(energies))),
                'Unordered bands or incomplete grid')
        self.e = energies
        self.low = energies.min(axis=0)
        self.high = energies.max(axis=0)
        self.vertices = tetrahedra(index, diagonal)

    def evaluate(self, mu):
        require(np.isfinite(mu), 'Nonfinite threshold')
        filled = (mu >= self.high) & (mu > self.low)
        partial = (mu < self.high) & (mu > self.low)
        occupations = {}
        for j in np.flatnonzero(partial):
            t = np.sort(self.e[:, j][self.vertices], axis=1)
            occupations[int(j)+1] = float(2*occupied(t, mu).mean())
        full = int(filled.sum())
        return dict(mu_Ha=float(mu), count=float(2*full+sum(occupations.values())),
                    full_bands=full, partial_bands={str(j): value for j, value in occupations.items()})

    def solve(self, number, supplied):
        """Keep an in-gap threshold. Otherwise choose a midgap point or bisect."""
        require(0 < number < 2*len(self.low) and np.isfinite(supplied), 'Invalid electron count or threshold')
        m = int(number/2)
        if number == 2*m:
            a, b = self.high[:m].max(), self.low[m:].min()
            if a < b:
                return supplied if a < supplied < b else (a+b)/2, 'gap'
        if self.evaluate(supplied)['count'] == number:
            return supplied, 'crossing'
        a, b = float(self.low.min()), float(self.high.max())
        require(a < b and self.evaluate(b)['count'] >= number, 'Need more bands or a fractional flat level')
        for _ in range(120):
            mu = a+(b-a)*.5
            if not a < mu < b:
                break
            value = self.evaluate(mu)['count']
            if value == number:
                return mu, 'crossing'
            if value < number:
                a = mu
            else:
                b = mu
        mu = min((a, b), key=lambda x: abs(self.evaluate(x)['count']-number))
        require(abs(self.evaluate(mu)['count']-number) < 1.e-9,
                'No continuous tetrahedron root. Check for a flat band at the requested filling')
        return mu, 'crossing'


def solve(energies, index, rec, supplied, electrons):
    """Use the shortest reciprocal microcell diagonal, as in ttrhdrn_mkidx."""
    require(rec.shape == (3, 3) and np.isfinite(rec).all() and np.linalg.det(rec) > 0 and
            index.ndim == 3 and min(index.shape) > 0, 'Invalid reciprocal basis or mesh')
    a, b, c = rec/np.array(index.shape)[:, None]
    vectors = np.array([-a+b+c, a-b+c, a+b-c, a+b+c])
    lengths = (vectors*vectors).sum(axis=1)
    diag = int(lengths.argmin())
    tied = np.flatnonzero(lengths-lengths[diag] <= 1.e-12*lengths.max())
    calc = Integrator(energies, index, DIAGONALS[diag])
    root, method = calc.solve(electrons, supplied)
    # Compare at the exact binary64 value restored from the requested shift.
    shift = float((root-supplied)*AU)
    restored = supplied+shift/AU
    before, after = calc.evaluate(supplied), calc.evaluate(restored)
    require(max(supplied, restored) < calc.low[-1], 'Include a completely empty band above both thresholds')
    require(abs(after['count']-electrons) < 1.e-9, 'Insufficient numerical resolution at this filling')
    alternate = {}
    for d in tied:
        if d != diag:
            other = Integrator(energies, index, DIAGONALS[d])
            alternate[str(d+1)] = other.evaluate(restored)['count']
    return dict(mesh=list(map(int, index.shape)), bands=energies.shape[1],
                electrons=float(electrons), integration='linear tetrahedra, spin degeneracy 2',
                diagonal=DIAGONALS[diag].tolist(), diagonal_index=diag+1,
                n_tetra=len(calc.vertices), other_near_tie_counts=alternate, method=method,
                supplied=before, balanced=after, eV_per_Ha=AU, shift_ef_eV=shift)


def run(root, mesh, electrons):
    wave = root/'dir-wfn'
    mesh = np.asarray(mesh)
    require(mesh.shape == (3,) and np.issubdtype(mesh.dtype, np.integer) and mesh.min() > 0,
            'Invalid mesh')
    files = [wave/('dat.'+name) for name in ('lattice', 'symmetry', 'sample-k', 'bandcalc', 'eigenvalue')]
    hashes = {f.name: digest(f) for f in files}
    if (wave/'dat.wfn').exists():
        with (wave/'dat.wfn').open('rb') as f:
            require(f.read(12) == struct.pack('<iii', 4, 1, 4), 'Expected scalar wave functions')
    cell = np.loadtxt(files[0])
    require(cell.shape == (3, 3) and np.isfinite(cell).all() and np.linalg.det(cell) > 0, 'Invalid lattice')
    a, b, c = cell
    cross = np.array([np.cross(b, c), np.cross(c, a), np.cross(a, b)])
    rec = cross*(2*np.pi)/np.dot(a, cross[0])
    sym = numbers(files[1], np.int64)
    ops = sym[2:].reshape(-1, 12)
    require(len(ops) == sym[0] and sym[0] > 0 and sym[1] > 0, 'Invalid symmetry header')
    groups = expand(points(root), mesh, ops, rec@rec.T)
    index = np.full(tuple(mesh), -1, dtype=int)
    for i, group in enumerate(groups):
        for member in group:
            index[tuple(member.k % mesh)] = i
    cut, supplied, _ = numbers(files[3])
    data = numbers(files[4])
    require(cut > 0 and data[0] > 0 and int(data[0]) == data[0] and
            data.size == 1+int(data[0])*len(groups), 'Invalid spectrum')
    result = solve(data[1:].reshape(len(groups), -1), index, rec, supplied, electrons)
    require(hashes == {f.name: digest(f) for f in files}, 'Input changed during integration')
    return dict(**result, input_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory containing dir-wfn')
    parser.add_argument('--mesh', nargs=3, type=int, required=True, help='Full Gamma-centered mesh')
    parser.add_argument('--electrons', type=float, required=True, help='Number represented by these scalar bands')
    parser.add_argument('--report', type=Path, help='New JSON file with input hashes and counts')
    parser.add_argument('--shift-only', action='store_true', help='Print only the new absolute shift_ef in eV')
    opt = parser.parse_args()
    result = run(opt.source, opt.mesh, opt.electrons)
    if any(abs(x-opt.electrons) > 1.e-8 for x in result['other_near_tie_counts'].values()):
        print('Warning: tied diagonals give different counts. Check the diagonal used by calc_chiqw.',
              file=sys.stderr)
    data = json.dumps(result, indent=2, allow_nan=False)
    if opt.report:
        with opt.report.open('x') as out:
            out.write(data+'\n')
    print(format(result['shift_ef_eV'], '.17e') if opt.shift_only else data)


if __name__ == '__main__':
    main()
