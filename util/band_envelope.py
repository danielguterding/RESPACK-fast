#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Enclose static interaction forms at all intermediate empty-band counts.

Use two consecutive scan_bands.py points with a fixed Fermi level. Check
the phases of the added transitions and a matrix inequality on both sets
of inverse dielectrics. See README-band-scan.md for the precise hypotheses.
"""
import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from fractions import Fraction
from math import hypot, sqrt
from pathlib import Path
import shutil
import tempfile

import numpy as np

import calc_w4_gpu as w4
from calc_w4_gpu import require
from passive_response import GUARD, TILE, U, fro, upper
from scan_bands import digest
from static_response import Model, translated


def multiplier(ratio, phase, *, forward=False):
    """Round either multiplier of an endpoint absorptive allowance upwards."""
    require(1 < ratio <= 2**20 and 0 <= phase < 1.e8, 'Invalid ratio or phase bound')
    t = Fraction(float(ratio))-1
    s = Fraction(float(phase))**2
    require(t*s < 1, 'Reduce the ratio or subdivide this band interval')
    value = t*(1+s)/(1+t*(1+s) if forward else 1-t*s)
    return float(np.nextafter(float(value), np.inf))


def cholesky(a, xp):
    policy = nullcontext()
    if xp is not np:
        from cupyx import errstate
        policy = errstate(linalg='raise')
    with policy:
        return xp.linalg.cholesky(a)


def slices(n):
    for j in range(0, n, TILE):
        yield slice(j, min(n, j+TILE))


def deficiency(a, lower, xp):
    adjoint = lower.conj().T
    err = 0.
    for k in slices(len(a)):
        err = hypot(err, fro(a[k]-lower[k]@adjoint, xp))
    return err


def compare(x, y, ratio, xp=np):
    """Check [[H0,K0],[K0,ratio H1-H0]] > 0 using a block triangular witness.

    X_i = H_i + i K_i. The checks use full products, including the upper
    triangle. No assumption on the accuracy of the proposed factors.
    """
    n = len(x)
    require(0 < n <= 65536 and x.shape == y.shape == (n, n)
            and x.dtype == y.dtype == xp.complex128 and 1 < ratio <= 2**20,
            'Invalid inverse pair or ratio')
    a, b = fro(x, xp), fro(y, xp)
    gamma = 64*n*U
    shift = 4*gamma*(1.+sqrt(n)*(2*a+ratio*b))
    diag = xp.arange(n)
    h = xp.empty_like(x)
    for k in slices(n):
        h[k] = .5*(x[k]+x[:, k].conj().T)
    h[diag, diag] -= shift
    l = cholesky(h, xp)
    nl = fro(l, xp)
    e0 = upper(deficiency(h, l, xp)+gamma*(a+sqrt(n)*shift+nl*nl))
    for k in slices(n):
        h[k] = (-.5j)*(x[k]-x[:, k].conj().T)
    if xp is np:
        s = np.linalg.solve(l, h)
    else:
        from cupyx.scipy.linalg import solve_triangular
        s = solve_triangular(l, h, lower=True)
    ns = fro(s, xp)
    off = 0.
    for k in slices(n):
        off = hypot(off, fro(h[k]-l[k]@s, xp))
    off = upper(off+gamma*(a+nl*ns))
    del l

    for k in slices(n):
        h[k] = (.5*ratio)*(y[k]+y[:, k].conj().T)-.5*(x[k]+x[:, k].conj().T)
        h[k] -= s[:, k].conj().T@s
    del s
    h[diag, diag] -= shift
    try:
        r = cholesky(h, xp)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Ratio check failed. Try a larger ratio or a smaller band range') from exc
    nr = fro(r, xp)
    e1 = upper(deficiency(h, r, xp)+gamma*(a+ratio*b+ns*ns+nr*nr+sqrt(n)*shift))
    margin = (shift-upper(max(e0, e1)+off))/GUARD
    require(margin > 0, 'Unverified ratio. Try a larger ratio or a smaller band range')
    return dict(order=n, shift=shift, margin=margin, errors=(e0, off, e1))


def phase_bound(w):
    """Maximum |Im w|/Re w, ignoring zero weights only."""
    a, b = w.real, np.abs(w.imag)
    require(np.isfinite(w).all() and (a >= 0).all() and not np.any((a == 0) & (b != 0)),
            'Added transitions outside a finite passive sector')
    with np.errstate(over='ignore'):
        peak = np.divide(b, a, out=np.zeros_like(b), where=a > 0).max()
    return upper(float(peak)) if b.any() else 0.


def check_models(old, new):
    msg = 'Need a direct band extension with the same basis, occupations and integration rule'
    a, b = old.manifest, new.manifest
    require(old.n < new.n and b['base'] == old.n and not b['reweight']
            and b['parent_sha256'] == old.fingerprints['band-sum.json']
            and a['signature']['files'] == b['signature']['files']
            and a['transition_grid'] == b['transition_grid'] and old.occ == new.occ
            and np.array_equal(old.mesh, new.mesh) and len(old.stars) == len(new.stars)
            and old.skip == new.skip and old.mu == new.mu
            and old.series == new.series and old.moments == new.moments and old.frozen == new.frozen
            and old.excitation == new.excitation and old.source_cutoff == new.source_cutoff
            and np.array_equal(old.parameters, new.parameters)
            and np.array_equal(old.energy, new.energy[:, :old.n])
            and old.fingerprints['dir-wan/dat.wan'] == new.fingerprints['dir-wan/dat.wan']
            and not new.prob[:, old.n:].any(), msg)


def scan_pair(old, new, program, ratio, scratch, xp):
    """Check the added coefficients before contraction, then the two inverse files."""
    check_models(old, new)
    for iq, (early, late) in enumerate(zip(old.stars, new.stars), 1):
        q = np.rint(late.q*new.mesh).astype(np.int64)
        target, _ = translated(new.zone, new.mesh, q)
        # All new bands are outside the projection window. The cRPA
        # factor is exactly one, and the volume multiplier is positive.
        w = new.weights(program, target, len(late.blocks) == 3, scratch)
        phase = phase_bound(-w[old.n-new.skip:])
        count = w[old.n-new.skip:].size
        del w
        alpha = multiplier(ratio, phase)
        beta = multiplier(ratio, phase, forward=True)
        for axis, (p, r) in enumerate(zip(early.blocks, late.blocks), 1):
            print(f'Pair q={iq} axis={axis} phase bound={phase:.6g}', flush=True)
            x = w4.inverse(replace(early, blocks=[p]), xp)
            y = w4.inverse(replace(late, blocks=[r]), xp)
            record = compare(x, y, ratio, xp)
            del x, y
            w4.clear(xp)
            yield dict(q=iq, axis=axis, phase=phase, transitions=count, multiplier=alpha,
                       forward_multiplier=beta, **record)


def bounds(early, late, alpha, beta=1.):
    """Return Hermitian lower and upper correction forms with scalar allowances."""
    require(np.isfinite(alpha) and alpha >= 0 and 0 <= beta <= 1 and
            all(np.array_equal(early[k], late[k]) for k in ('mesh', 'grid', 'orbitals'))
            and not np.any(early['passive_tilt']) and not np.any(late['passive_tilt']),
            'Expected the same products and untilted endpoint calculations')

    def endpoint(result, factor):
        c, p = result['passive_correction'], result['passive_increase']
        n = len(c)
        require(c.shape == p.shape == (n,)*4 and 0 < n <= 256, 'Invalid correction shape')
        # The operator on ordered density products reverses the second pair.
        a = (c+factor*p).swapaxes(2, 3).reshape(n*n, n*n)
        h = .5*(a+a.conj().T)
        error = result['passive_center_error_eV']+abs(factor)*result['passive_increase_error_eV']
        error = upper(error+32*U*(fro(c, np)+abs(factor)*fro(p, np)))
        require(np.isfinite(h).all(), 'Nonfinite correction form')
        return h, error

    lo, el = endpoint(late, -alpha)
    hi, eh = endpoint(early, beta)
    return dict(lower=lo, upper=hi, lower_error_eV=el, upper_error_eV=eh)


def common_products(old, new, selection, batch, scratch, stream, xp):
    """Use one set of Fourier coefficients for both inverses, including optical weights."""
    require(isinstance(batch, int) and batch > 0, 'Invalid orbital batch')
    stars, mesh = old.stars, old.mesh
    shape, _ = w4.fft_layout(stars, mesh)
    order, scale = w4.layout(stars, mesh, shape)
    w4.clear(xp)
    results = []
    with tempfile.TemporaryFile(dir=scratch) as tmp:
        with ExitStack() as stack:
            disk = stack.enter_context(tempfile.TemporaryFile(dir=scratch)) if stream else None
            f, chosen = w4.orbitals(old.path/'dir-wan/dat.wan', stars, mesh, shape, selection, xp,
                                    stream=disk, scratch=scratch)
            n = len(chosen)
            require(n <= 256, 'Too many orbitals for the band interval')
            w4.clear(xp)
            w4.space(scratch, w4.Z.itemsize*n*n*len(order))
            rho = np.memmap(tmp, dtype=w4.Z, mode='w+', shape=(n*n, len(order)))
            overlap = w4.triangular_products(rho, f, shape, order, scale, batch, xp)
            del f, order, scale
        for model in (old, new):
            w4.clear(xp)
            info = w4.passive_contract(model.stars, model.den, model.volume, rho, n, xp)
            results.append(dict(**info, mesh=mesh, grid=np.array(shape)//mesh,
                                orbitals=chosen, overlap_error=overlap))
        del rho
    return results


def identities(model):
    return [digest(path) for star in model.stars for path in star.blocks]


def run(first, last, mesh, program, *, ratio=1.25, selection=None, batch=1,
        scratch=None, stream=False, velocity=None, xp=np):
    multiplier(ratio, 0)
    old, new = (Model(path, mesh, velocity) for path in (first, last))
    program = Path(program).resolve(strict=True)
    helper = digest(program)
    fingerprint = [identities(m) for m in (old, new)]
    checks = list(scan_pair(old, new, program, ratio, scratch, xp))
    alpha = max(b['multiplier'] for b in checks)
    beta = max(b['forward_multiplier'] for b in checks)
    results = common_products(old, new, selection, batch, scratch, stream, xp)
    require(all(len(r['passive_margin']) == len(checks) for r in results), 'Missing inverse')
    require(fingerprint == [identities(m) for m in (old, new)] and digest(program) == helper
            and all(m.verify() == m.fingerprints for m in (old, new)), 'Changed input during comparison')
    early, late = results
    result = bounds(early, late, alpha, beta)
    return dict(**result, V=early['V'], W_first=early['W'], W_last=late['W'],
                bands=[old.n, new.n], mesh=old.mesh, grid=early['grid'], orbitals=early['orbitals'],
                overlap_error=early['overlap_error'], ratio=ratio, multiplier=alpha, forward_multiplier=beta,
                inverse_sha256=fingerprint, weights_sha256=helper,
                manifest_sha256=[m.fingerprints['band-sum.json'] for m in (old, new)],
                unit='eV', **{'block_'+k: [row[k] for row in checks] for k in checks[0]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('first', type=Path, help='Earlier scan point')
    cli.add_argument('last', type=Path, help='Direct band extension of the earlier point')
    cli.add_argument('output', type=Path, help='New NPZ file')
    cli.add_argument('--mesh', nargs=3, type=int, required=True)
    cli.add_argument('--ratio', type=float, default=1.25, help='Trial comparison ratio greater than one')
    cli.add_argument('--weights', default='calc_chiqw_weights')
    cli.add_argument('--velocity', type=Path, help='Relocated table covering both points')
    cli.add_argument('--orbitals', help='1-based indices or ranges, e.g. 1-4,9 (default all)')
    cli.add_argument('--scratch', type=Path)
    cli.add_argument('--batch', type=int, default=1)
    cli.add_argument('--stream-orbitals', action='store_true')
    cli.add_argument('--numpy', action='store_true')
    args = cli.parse_args()
    require(not args.output.exists(), 'Choose a new report path')
    program = shutil.which(args.weights)
    require(program, 'Build calc_chiqw_weights and use --weights or put it on PATH')
    if args.numpy:
        xp = np
    else:
        import cupy as xp
    result = run(args.first, args.last, args.mesh, program, ratio=args.ratio,
                 selection=args.orbitals, batch=args.batch, stream=args.stream_orbitals,
                 velocity=args.velocity, scratch=args.scratch, xp=xp)
    with args.output.open('xb') as f:
        np.savez(f, **result)
    v = result['V'][0, 0, 0, 0].real
    print('Conditional interval for the first self-interaction (eV)',
          v+result['lower'][0, 0].real-result['lower_error_eV'],
          v+result['upper'][0, 0].real+result['upper_error_eV'])


if __name__ == '__main__':
    main()
