#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bound the last additional band that can pass Max_excitation_energy.

Retain the input table. At each point append ordered eigenstates of the
compression to its orthogonal complement. The variance test uses integer
arithmetic. The optional Fourier trace test uses guarded double precision.
"""
import argparse
from fractions import Fraction as F
import json
from math import ceil, floor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from calc_w4_gpu import require
from nc_operator import point, potential
from qe_extend_bands import Source
from qe_velocity import atoms
from scan_bands import digest
from static_response import wave_rows

UNIT = 1 << 16
AU = F('27.21151')
PAD = F(1, 1 << 28)


def statistics(v):
    """Bounds on the mean and variance in integer units. Use once per cell."""
    require(isinstance(v, np.ndarray) and v.dtype == np.float64 and 0 < v.size <= 1 << 26
            and np.max(np.abs(v)) <= 256, 'Invalid grid or local potential')
    n, low, high, mass, upper = v.size, 256*UNIT, -256*UNIT, 0, 0
    data = v.ravel()
    for i in range(0, n, 65536):
        block = data[i:i+65536]*UNIT
        lo, hi = np.floor(block).astype(np.int64), np.ceil(block).astype(np.int64)
        mass += int(lo.sum())
        upper += int(hi.sum())
        low, high = min(low, int(lo.min())), max(high, int(hi.max()))
    center = mass//n
    variance = 0
    for i in range(0, n, 2048):
        block = data[i:i+2048]*UNIT
        z = np.maximum(center-np.floor(block).astype(np.int64), np.ceil(block).astype(np.int64)-center)
        variance += int((z*z).sum())
    return dict(minimum=low, maximum=high, lower=center, upper=-(-upper//n),
                variance=-(-variance//n), ticks_per_Ry=UNIT)


def ranks(groups):
    """Upper bounds on negative and positive inertia. No projector expansion."""
    neg = pos = 0
    for _, matrices in groups:
        for a in matrices:
            require(a.ndim == 2 and np.array_equal(a, a.T) and np.isfinite(a).all(),
                    'Need symmetric atom couplings')
            for i, row in enumerate(a):
                d = F(row[i])
                tail = sum(abs(F(x)) for j, x in enumerate(row) if i != j)
                neg += int(d < tail)
                pos += int(d > -tail)
    return neg, pos


def ticks(kinetic):
    require(kinetic.ndim == 1 and kinetic.dtype == np.float64 and 1 <= kinetic.size <= 1 << 22
            and kinetic.min() >= 0 and kinetic.max() <= 2048, 'Invalid kinetic diagonal')
    t = kinetic*UNIT
    return np.floor(t).astype(np.int64), np.ceil(t).astype(np.int64)


def excess(dist, variance):
    """Upper integer count from distances to the wrong side of a threshold."""
    require(0 < dist.size <= 1 << 22 and dist.dtype == np.int64 and dist.min() >= -(1 << 30)
            and dist.max() <= 1 << 30 and type(variance) is int and 0 <= variance <= 1 << 50,
            'Invalid count input')
    if not variance:
        return int(np.count_nonzero(dist <= 0))
    scale = 1 << min(30, 62-variance.bit_length())
    d = np.maximum(0, dist)
    probabilities = 1+(scale*variance-1)//(variance+d*d)
    return int(probabilities.sum())//scale


class Correlation:
    """Optional trace test. Library FFTs propose weights, checked DFTs price them."""

    def __init__(self, local, stats, xp=np):
        from nc_audit import Fourier
        self.xp = xp
        self.shape = local.shape
        self.size = local.size
        self.q = stats['variance']/UNIT**2
        self.transform = Fourier(local.shape, xp)
        v = xp.asarray(local-stats['lower']/UNIT, dtype=xp.complex128)
        u = self.transform.apply(v[None], True)
        u[(0, 0, 0, 0)] = 0.
        weight = (u.real**2+u.imag**2).astype(xp.complex128)
        self.kernel = xp.ascontiguousarray(self.transform.apply(weight)[0].real)
        require(bool(xp.isfinite(self.kernel).all()), 'Nonfinite local correlation')

    def propose(self, mass, locations):
        xp = self.xp
        m = xp.asarray(mass/UNIT)
        safe = xp.maximum(0., m)
        start = safe/(safe*safe+self.q)
        weights = xp.minimum(start, 32.)
        a = xp.zeros(self.shape, xp.float64)
        best = weights
        value = np.inf
        for _ in range(8):
            a.ravel()[locations] = weights
            y = xp.fft.ifftn(xp.fft.fftn(a)*self.kernel).real.ravel()[locations]
            estimate = float(xp.sum((1-m*weights)**2+weights*y))
            if estimate < value:
                best, value = weights, estimate
            proposal = (m-xp.maximum(y, 0.))/xp.maximum(m*m, 1.e-12)
            weights = .25*weights+.75*xp.clip(proposal, 0., 32.)
        return best

    def trace(self, mass, indices):
        """Upper count for the signed local operator before the rank correction."""
        xp = self.xp
        if not self.q:
            return int(np.count_nonzero(mass <= 0))
        require(mass.shape == indices.shape and mass.dtype == np.int64 and mass.ndim == 1
                and 0 < mass.size <= 1 << 22 and np.max(np.abs(mass)) <= 1 << 30
                and np.issubdtype(indices.dtype, np.integer) and indices.min() >= 0
                and indices.max() < self.size and len(np.unique(indices)) == len(indices),
                'Bad kinetic table or grid positions')
        loc = xp.asarray(indices)
        scale = 1 << 14
        prod = UNIT*scale
        weights = self.propose(mass, loc)
        require(bool(xp.isfinite(weights).all()) and float(xp.min(weights)) >= 0
                and float(xp.max(weights)) <= 32, 'Bad diagonal witness')
        numerator = xp.minimum(xp.floor(weights*scale).astype(xp.int64),
                               prod//xp.maximum(1, xp.asarray(mass)))
        numerator[xp.asarray(mass <= 0)] = 0
        residue = prod-numerator*xp.asarray(mass)
        require(int(xp.max(residue)) <= prod and int(xp.min(residue)) >= 0, 'Invalid diagonal price')
        diagonal = int(((residue*residue+prod-1)//prod).sum())/prod
        data = xp.zeros(self.shape, dtype=xp.complex128)
        data.ravel()[loc] = numerator/scale
        norm = int((numerator*numerator).sum())/scale**2
        z = self.transform.apply(data[None])[0]
        off = float(xp.sum(self.kernel*(z.real**2+z.imag**2)))/self.size
        result = diagonal+max(0., off)+2.**-19*self.q*norm+2.**-24*(1.+diagonal)
        require(np.isfinite(off) and np.isfinite(result), 'Nonfinite trace')
        return min(len(mass), floor(result))


def count(table, stats, signs, threshold, upper, correlation=None):
    """Upper count at or below threshold, or lower count strictly below it."""
    lo, hi = table
    neg, pos = signs
    require(type(threshold) is int and abs(threshold) <= 4096*UNIT and min(neg, pos) >= 0,
            'Invalid threshold or inertia')
    if upper:
        simple = int(np.count_nonzero(lo+stats['minimum'] <= threshold))
        mass = lo+stats['lower']-threshold
        price = excess(mass, stats['variance'])
        if correlation is not None and min(simple, price):
            price = min(price, correlation[0].trace(mass, correlation[1]))
        return min(len(lo), min(simple, price)+neg)
    simple = int(np.count_nonzero(hi+stats['maximum'] >= threshold))
    mass = threshold-hi-stats['upper']
    price = excess(mass, stats['variance'])
    if correlation is not None and min(simple, price):
        price = min(price, correlation[0].trace(mass, correlation[1]))
    return max(0, len(hi)-min(simple, price)-pos)


def thresholds(occupied, eV):
    """Midpoint comparisons in Ry, from the occupied RESPACK labels in Ha."""
    require(occupied.ndim == 2 and min(occupied.shape) > 0 and occupied.dtype == np.float64
            and np.max(np.abs(occupied)) <= 512 and 0 < eV <= 30000, 'Invalid window')
    centers = [F(a)+F(b) for a, b in zip(occupied.min(0), occupied.max(0))]
    width = 2*F(eV)/AU
    return dict(start=ceil(UNIT*(max(centers)-width+PAD)),
                common=floor(UNIT*(min(centers)+width-PAD)),
                end=ceil(UNIT*(max(centers)+width+PAD)))


def frame_limits(energy, evidence):
    """Use a full point report to avoid paying the input dimension twice."""
    from nc_counts import GRAM, SCALE
    require(1 < len(energy) <= 16384 and np.max(np.abs(energy)) <= 32
            and 0 < evidence['radius_ticks'] <= 1 << 18, 'Unsupported frame')
    r = F(128*evidence['radius_ticks'], SCALE)
    leak = r/(1-GRAM)
    top = 2*F(energy.max())+(128*GRAM+(1+GRAM)*r)/(1-GRAM)
    return dict(top=ceil(UNIT*top), leakage=ceil(UNIT*leak),
                floor=floor(UNIT*F(evidence['edge_Ry'])))


def point_bounds(table, stats, signs, limits, n, frame=None, correlation=None):
    """Count in the compressed space, returning one-based absolute band labels."""
    size = len(table[0])
    require(type(n) is int and 0 < n < size, 'Need room for at least one further band')

    def high(t):
        # With an audit use the transform at the shifted threshold.
        at_t = correlation if frame is None else None
        result = min(size, n+count(table, stats, signs, t, True, at_t))
        if frame is not None:
            if t < frame['floor']:
                return n
            bound = count(table, stats, signs, max(t, frame['top'])+frame['leakage'], True, correlation)
            require(n <= bound, 'Inconsistent retained energy or ranks')
            result = min(result, bound)
        return result

    return dict(size=size, frame=frame, start=high(limits['start'])+1,
                common=max(n, count(table, stats, signs, limits['common'], False, correlation)),
                end=high(limits['end']))


def summary(n, rows):
    """Intersect the passed ranges and take the union for the last possible pair."""
    size = min(a['size'] for a in rows)
    first, last = max(a['start'] for a in rows), min(a['common'] for a in rows)
    end = max(a['end'] for a in rows)
    require(n < first and n <= last <= size and n <= end and (first > last or last <= end),
            'Inconsistent excitation counts')
    return dict(input_bands=n, common_dimension=size,
                guaranteed_pass=[first, last] if first <= last else None,
                last_possible=min(end, size), proves_stop_before_dimension=end < size,
                points=rows)


def tilted_count(tables, stats, signs, n, clip, target, upper):
    """Absolute per-point counts on the original band numbering.

    Clip the real potential on the side that makes each count conservative.
    A Fourier witness always uses the unmodified potential. The count of
    the full operator at the shifted threshold is the one compared with
    the clipped potential. No clipped potential enters the frame test.
    """
    result = []
    for table, frame, field in tables:
        size = len(table[0])
        if frame is not None and target < frame['floor']:
            result.append(n)
            continue

        def bound(x, use_field=True):
            raw = count(table, stats, signs, x, upper, field if use_field else None)
            changed = count(table, clip[upper], signs, x, upper)
            return min(raw, changed) if upper else max(raw, changed)

        if not upper:
            value = max(n, bound(target))
        elif frame is None:
            value = min(size, n+bound(target))
        else:
            top = frame['top']
            leak = frame['leakage']
            # A two by two comparison replaces the linear price when
            # target is strictly above the top of the original span.
            gap = target-top
            shift = leak if gap <= 0 else min(leak, (leak*leak+gap-1)//gap)
            prior = bound(max(target, top)+shift)
            require(n <= prior, 'Inconsistent retained energy or ranks')
            value = min(prior, n+bound(target, False))
        result.append(value)
    return result


def joint_bounds(n, size, edges, counts):
    """Count from two extrema. All split coordinates are integer Ry ticks.

    A search is only a way to propose useful split points. Even if the
    guarded Fourier estimates are not monotone, each saved pair of
    per-point bounds proves its own conclusion.
    """
    require(0 < n < size and set(edges) == {'start', 'common', 'end'}
            and all(type(t) is int and abs(t) < 3500*UNIT for t in edges.values()),
            'Invalid midpoint range')

    def search(center, mode):
        lo, hi = max(-3500*UNIT, 2*center-3500*UNIT), center
        best = None

        def attempt(x):
            nonlocal best
            y = 2*center-x
            left = counts(x, mode != 'common')
            right = counts(y, mode == 'cap')
            require(left and len(left) == len(right) and min(left+right) >= n, 'Invalid spectral counts')
            a, b = max(left), min(right)
            if mode == 'common':
                score = min(a, b)
            elif mode == 'cap':
                score = -max(a, b)
            elif a <= b:
                score = x
            else:
                return False
            if best is None or score > best[0]:
                best = (score, dict(x=x, y=y, left=left, right=right))
            return a <= b

        if not attempt(hi) and attempt(lo):
            while hi-lo > 1:
                mid = (lo+hi)//2
                if attempt(mid):
                    lo = mid
                else:
                    hi = mid
        return None if best is None else best[1]

    low = search(edges['start'], 'cap')
    common = search(edges['common'], 'common')
    end = search(edges['end'], 'cap')
    admit = search(edges['common'], 'pair')
    exclude = search(edges['end'], 'pair')
    first = max(max(low['left']), min(low['right']))+1
    last = min(max(common['left']), min(common['right']), size)
    cap = min(max(max(end['left']), min(end['right'])), size)
    require(n < first and n <= last and n <= cap and (first > last or last <= cap),
            'Inconsistent midpoint bounds')
    return dict(first=first, guaranteed_pass=[first, last] if first <= last else None,
                last_possible=cap, proves_stop_before_dimension=cap < size,
                admitted_minimum_at_most_Ry=None if admit is None else admit['x']/UNIT,
                rejected_maximum_at_least_Ry=None if exclude is None else exclude['y']/UNIT,
                witness=dict(start=low, common=common, end=end, admit=admit, exclude=exclude))


def refine(doc, local, tables):
    """Add an optional second pass, preserving the original per-point tests."""
    from functools import lru_cache

    n = doc['input_bands']
    signs = doc['negative'], doc['positive']
    # The median is only a heuristic. All actual grid values enter
    # the clipped mean and variance, also on very large grids.
    sample = local.ravel()[::max(1, local.size//65536)]
    pivot = floor(float(np.median(sample))*UNIT)
    ceiling = min(256*UNIT, pivot+3*UNIT//8)
    clip = (statistics(np.maximum(local, pivot/UNIT)),
            statistics(np.minimum(local, ceiling/UNIT)))

    @lru_cache(maxsize=None)
    def counts(t, upper):
        estimates = tilted_count(tables, doc['local'], signs, n, clip, t, upper)
        # Reuse the old comparisons at the original thresholds. A Fourier
        # proposal need not be the best one at a new leakage shift.
        for key in (('start', 'end') if upper else ('common',)):
            if t == doc['thresholds'][key]:
                adjust = int(key == 'start')
                estimates = [(min if upper else max)(v, p[key]-adjust)
                             for v, p in zip(estimates, doc['points'])]
        return estimates

    extra = joint_bounds(n, doc['common_dimension'], doc['thresholds'], counts)
    extra.update(lower_clip_tick=pivot, upper_clip_tick=ceiling, lower_stats=clip[0], upper_stats=clip[1])
    doc['midpoint'] = extra
    # Combine only ranges starting at a proven lower edge. The 'first'
    # field belongs to the energy witness even when no complete range
    # of labels is guaranteed.
    old, new = doc['guaranteed_pass'], extra['guaranteed_pass']
    if old:
        require(new and new[0] <= old[0] and new[1] >= old[1], 'Lost an existing common range')
    require(extra['last_possible'] <= doc['last_possible'], 'Lost the previous upper bound')
    for key in ('guaranteed_pass', 'last_possible', 'proves_stop_before_dimension'):
        doc[key] = extra[key]


def window(src, occ, eV, audit=None, *, fourier=False, xp=np, midpoint=False):
    require(type(occ) is int and 1 <= occ <= src.n, 'Give the number of initial bands')
    require(0 < eV <= 30000 and np.max(np.abs(src.energy)) <= 512, 'Invalid cutoff or energies')
    evidence = [None]*src.nk
    if audit is not None:
        from band_tail import checked_floors
        model = SimpleNamespace(path=src.wave.parent, n=src.n, available=src.n)
        evidence = checked_floors(model, src.folder, audit)
    local = potential(src.folder, src.nk, src.cell)
    stats = statistics(local)
    field = Correlation(local, stats, xp) if fourier else None
    signs = ranks(atoms(src.folder/'atoms.bin', src.nk, src.cell).groups)
    edges = thresholds(src.energy[:, :occ], eV)
    rows, tables = [], []
    for k, (g, _) in enumerate(wave_rows(src.wave, src.sizes, src.n, 1), 1):
        p = point(src.folder, k, src.q[k-1], g, src.cell, local.shape, src.nk)
        info = evidence[k-1]
        frame = None if info is None else frame_limits(src.energy[k-1], info)
        trial = (field, p.fft) if fourier else None
        table = ticks(p.kinetic)
        if midpoint:
            tables.append((table, frame, trial))
        record = point_bounds(table, stats, signs, edges, src.n, frame, trial)
        record.update(k=k, action_sha256=digest(src.folder/f'action{k}.bin'), audit=info)
        rows.append(record)
    require(len(rows) == src.nk, 'Incomplete grid')
    data = dict(scope='Fixed table, ordered complementary eigenstates, excitation filter only',
                code_sha256=digest(Path(__file__)), inputs=src.common, initial_bands=occ,
                fourier=xp.__name__ if fourier else None,
                cutoff_eV=eV, thresholds=edges, local=stats, negative=signs[0], positive=signs[1],
                **summary(src.n, rows))
    if midpoint:
        refine(data, local, tables)
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path, help='calculation directory containing dir-wfn')
    cli.add_argument('folder', type=Path, help='qe_nc_beta --hamiltonian directory')
    cli.add_argument('output', type=Path, help='new report file')
    cli.add_argument('--initial', required=True, type=int, help='N_occ including partially occupied bands')
    cli.add_argument('--cutoff', required=True, type=float, help='Max_excitation_energy in eV')
    cli.add_argument('--audit', type=Path, nargs='+', help='qe_band_count.py point directories')
    cli.add_argument('--midpoint', action='store_true', help='bound both extrema and give energy thresholds')
    cli.add_argument('--fourier', action='store_true', help='also trace the Fourier couplings')
    cli.add_argument('--cupy', action='store_true', help='use one GPU for --fourier')
    args = cli.parse_args()
    require(not args.output.exists(), 'Choose a new report file')
    if args.cupy:
        require(args.fourier, 'Use --cupy with --fourier')
        import cupy as xp
    else:
        xp = np
    data = window(Source(args.root, args.folder), args.initial, args.cutoff, args.audit,
                  fourier=args.fourier, xp=xp, midpoint=args.midpoint)
    with args.output.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
    print('Passed for all initial bands', data['guaranteed_pass'])
    print('Upper limit on the last candidate', data['last_possible'])
    if args.midpoint:
        extra = data['midpoint']
        print('From band', extra['first'], 'admit if the minimum is at most (Ry)',
              extra['admitted_minimum_at_most_Ry'])
        print('Reject if the maximum is at least (Ry)', extra['rejected_maximum_at_least_Ry'])
    if not data['proves_stop_before_dimension']:
        print('The upper limit reaches the common dimension. No early stop established.')


if __name__ == '__main__':
    main()
