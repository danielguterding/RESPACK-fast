#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Enclose a real symmetric screening matrix on a set of Hermitian densities.

The returned numerical matrices bound every real mixture in this basis,
including signed mixtures. No inverse at the larger cutoff is stored.
"""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from math import fsum, prod, sqrt
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

import calc_w4_gpu as w4
from calc_w4_gpu import clear, host, require
from probe_eps_gpu import GCRImages, apply_inverse, gcr_update, mixture
from scan_bands import digest
from static_response import Model, Response


def coefficients(path, count):
    """Read the entire density basis in dat.wan order."""
    with path.open('rb') as f:
        require(f.read(6) == b'\x93NUMPY', 'Need a single .npy density basis')
        f.seek(0)
        data = np.load(f, allow_pickle=False)
        require(not f.read(1) and data.ndim == 3 and data.shape[1:] == (count, count)
                and len(data) > 0 and data.dtype.kind in 'fiuc', 'Wrong density basis shape or type')
    c = np.asarray(data, dtype=np.complex128)
    require(np.isfinite(c).all() and np.array_equal(c, c.conj().swapaxes(1, 2))
            and np.all(np.any(c != 0., axis=(1, 2))), 'Every density must be finite, Hermitian and nonzero')
    return c


def products(model, shape, matrices, stream, scratch, xp, layout=None):
    """Transform every active orbital once and retain only the needed reciprocal samples."""
    use = np.flatnonzero(np.any(matrices != 0., axis=(0, 2)))
    chosen = ','.join(map(str, use+1))
    order, scale = w4.layout(model.stars, model.mesh, shape) if layout is None else layout
    idx = xp.asarray(order)
    rho = np.empty((len(matrices), len(order)), dtype=np.complex128)
    charges = np.empty(len(matrices))
    error = 0.
    with ExitStack() as stack:
        disk = stack.enter_context(tempfile.TemporaryFile(dir=scratch)) if stream else None
        f, labels = w4.orbitals(model.path/'dir-wan/dat.wan', model.stars, model.mesh,
                                shape, chosen, xp, stream=disk, scratch=scratch)
        require(np.array_equal(labels, use+1), 'Wrong Wannier order')
        for j, matrix in enumerate(matrices):
            c = matrix[np.ix_(use, use)]
            real, err = mixture(f, c, prod(shape), xp)
            require(err < 1.e-7, 'Bad external orbital normalization')
            error = max(error, err)
            v = xp.fft.fftn(real.reshape(shape)).ravel()/prod(shape)
            charges[j] = fsum(float(a) for a in c.diagonal().real)
            norm = np.sum(abs(c))
            require(0 < norm < np.inf and np.isfinite(charges[j]**2)
                    and abs(complex(v[0].item())-charges[j]) < 2.e-7*norm, 'Wrong external charge')
            rho[j] = host(xp, v[idx])*scale
            del real, v
        del f
    return rho, charges, error


def symmetric(matrix):
    a = matrix.real
    return (a+a.T)*.5


def fields(op, rho, charges, *, offset=None, original=None):
    """One block of columns per star member, plus a separate Gamma head."""
    model = op.model if original is None else original
    keep = op.keep if original is None else np.arange(len(original.stars[op.iq].g))
    star = replace(model.stars[op.iq], keep=keep)
    pref = w4.EV*4*np.pi/(model.volume*len(model.zone))
    count = len(star.blocks)
    if offset is None:
        offset = sum(len(t.members)*len(t.g) for t in model.stars[:op.iq])
    bare = np.zeros((len(charges),)*2, dtype=np.complex128)
    blocks = []
    for m in star.members:
        end = offset+len(star.g)
        b = w4.member_charge(star, m, model.den, rho[:, offset:end], bare, np)
        blocks.append((b.conj().T if m.reversal == 1 else b.T)*sqrt(pref/count))
        offset = end
    bare = pref*symmetric(bare)
    if op.gamma and np.any(charges):
        head = w4.EV*(2/np.pi)*(6*np.pi**2/(model.volume*len(model.zone)))**(1/3)
        v = np.zeros((len(keep), len(charges)), dtype=np.complex128)
        v[op.zero] = charges*sqrt(head/count)
        blocks.append(v)
        bare += head*np.outer(charges, charges)
    x = np.hstack(blocks)
    if original is not None:
        x = np.pad(x, ((0, len(op.keep)-len(keep)), (0, 0)))
    return bare, x


def contract(x, y, d, xp):
    """Sum Re(X*Y) over the independent star members and symmetrize."""
    a, b = (v.reshape(-1, d) for v in (x, y))
    return symmetric(host(xp, a.conj().T@b))


def radius(p, q, floor):
    """Weighted Young inequality with the minimum-trace scalar weight."""
    require(0. < floor <= 1. and np.isfinite([p, q]).all(), 'Bad residual data')
    rp, rq = np.trace(p), np.trace(q)
    require(np.isfinite([rp, rq]).all() and min(rp, rq) >= 0., 'Invalid residual traces')
    t = sqrt(rq)/sqrt(rp) if min(rp, rq) > 0. else 1.
    e = (t*p+q/t)/(4*floor)
    require(np.isfinite(e).all(), 'Invalid matrix uncertainty')
    return t, e


def measure(x, yz, ayaz, d, floor, xp):
    """One simultaneous two-sided bound for every real mixture."""
    n = x.shape[1]
    require(d > 0 and n % d == 0 and yz.shape == ayaz.shape == (len(x), 2*n)
            and 0. < floor <= 1., 'Invalid subspace actions')
    y, z = yz[:, :n], yz[:, n:]
    residual = xp.hstack((x, x))-ayaz
    r, s = residual[:, :n], residual[:, n:]
    p, q = contract(r, r, d, xp), contract(s, s, d, xp)
    mid = contract(x, y-x, d, xp)+contract(z+s/(2*floor), r, d, xp)
    t, err = radius(p, q, floor)
    require(np.isfinite(mid).all(), 'Nonfinite matrix estimate')
    return mid, err, p, q, t, residual


def width(a):
    return max(0., float(np.linalg.eigvalsh(a)[-1]))


def refine(x, yz, d, initial, action, update, limit, gcr, goal, xp, observe=None, *, trial_image=None):
    """Refresh all columns together. Keep the best complete matrix inequality."""
    best = None
    trace, counts = [], []
    images = GCRImages(action, trial_image, xp)
    raw = xp.zeros(yz.shape[1], dtype=bool)
    step = 0
    while True:
        ayaz, floor = initial if step == 0 else action(yz)
        mid, err, p, q, t, res = measure(x, yz, ayaz, d, floor, xp)
        half = width(err)
        trace.append([step, half])
        if best is None or half < best['half_width_eV']:
            best = dict(step=step, half_width_eV=half, center_eV=mid.tolist(), radius_eV=err.tolist(),
                        primal_gram_eV=p.tolist(), adjoint_gram_eV=q.tolist(), balance=t, floor=floor)
        if step >= limit or half <= goal:
            if observe is not None:
                best['band_tail'] = observe(yz, ayaz, floor)
                best['band_tail']['step'] = step
            break
        if gcr:
            images.begin(res)
            history = []
            for _ in range(min(limit-step, gcr)):
                counts.append(int(raw.sum()))
                raw = gcr_update(yz, res, history, raw, images, update, xp)
                step += 1
            del history
        else:
            yz += update(res)
            step += 1
    return dict(**best, **images.report(), trace=trace, gcr_raw_columns=counts)


def compare(op, axis, x, d, steps, gcr, check, columns, goal, xp, tail=None, *, gcr_single=False):
    star = op.model.stars[op.iq]
    src = replace(star, blocks=[star.blocks[axis]])
    signature = digest(src.blocks[0])
    low = xp.asarray(op.low)
    compact = xp.arange(len(low))
    matrix = None if columns else w4.inverse(src, xp)

    def update(rhs, indices=low):
        return apply_inverse(rhs, indices, matrix, lambda: w4.inverse_panels(src, columns, xp), xp)

    def restricted(p, mixed=False):
        full = xp.zeros((len(x), p.shape[1]), dtype=xp.complex128)
        full[low] = p
        if mixed:
            return op.trial_image(full, axis)[low]
        out, a = op.apply(full, axis)
        return out[low], a

    t = x.shape[1]
    x = xp.asarray(x)
    rhs = xp.zeros((len(x), 2*t), dtype=xp.complex128)
    rhs[low] = xp.hstack((x[low], x[low]))
    yz = update(rhs)
    ayaz, floor = op.apply(yz, axis)
    norm = xp.linalg.norm(rhs[low], axis=0)
    rel = xp.linalg.norm(rhs[low]-ayaz[low], axis=0)/xp.maximum(norm, 1.e-14)
    error = float(rel.max())
    require(error <= check, f'Small-sphere reconstruction error {error:.6g} exceeds {check:.6g}')
    del rhs
    base = contract(x[low], yz[low, :t]-x[low], d, xp)
    def measure_tail(v, av, a):
        return tail.evaluate(op, axis, x, v, av, a, d)

    shared = op.model.spec is not None and np.array_equal(op.low, np.arange(len(x)))
    if shared:
        remaining = .5*goal
    else:
        small = refine(x[low], yz[low], d, (ayaz[low], floor), restricted,
                       lambda p: update(p, compact), steps if gcr else 0, gcr, .5*goal, xp,
                       trial_image=(lambda p: restricted(p, True)) if gcr_single else None)
        remaining = max(0., goal-small['half_width_eV'])
    large = refine(x, yz, d, (ayaz, floor), lambda p: op.apply(p, axis), update,
                   steps, gcr, remaining, xp, observe=measure_tail if tail is not None else None,
                   trial_image=(lambda p: op.trial_image(p, axis)) if gcr_single else None)
    require(signature == digest(src.blocks[0]), 'Small inverse changed during iteration')
    if shared:
        small = {k:v for k, v in large.items() if k != 'band_tail'}
        passes = len(large['trace'])+len(large['gcr_raw_columns'])
    else:
        passes = sum(len(v['trace'])+len(v['gcr_raw_columns']) for v in (small, large))-1
    extra = {'shared_refinement': True} if shared else {}
    return dict(**extra, direction=axis+1, initial_relative_residual=error, inverse_sha256=signature,
                saved_correction_eV=base.tolist(), source=small, target=large, operator_passes=passes)


def interval(c, e):
    require(np.isfinite([c, e]).all(), 'Nonfinite total')
    bounds = [float(np.linalg.eigvalsh(c-e)[0]), float(np.linalg.eigvalsh(c+e)[-1])]
    return dict(center_eV=c.tolist(), radius_eV=e.tolist(), half_width_meV=1000*width(e),
                unit_mixture_range_eV=bounds)


def run(root, mesh, cutoff, program, basis, *, q=None, iterations=3, goal_meV=.01, source_tolerance=1.e-5,
        batch=16, field_batch=1, final_batch=0, gemm_batch=0, scratch=None, velocity=None, stream_orbitals=False,
        dielectric_columns=0, gcr=3, xp=np, tail_edge_ry=None, tail_audit=None, tail_qe=None, tail_steps=0, tail_variance=False,
        all_products=False, extend_density=False, operator_spec=None, tail_geometry=False, tail_batch=0, tail_single=False,
        gcr_single=False, state_cache_mib=None):
    tic = time.perf_counter()
    model = Model(root, mesh, velocity, operator_spec=operator_spec)
    support = None
    if all_products:
        from product_support import Support
        require(cutoff is None, 'Choose a cutoff or all products')
        support = Support(model)
    else:
        require(not extend_density and cutoff is not None and model.source_cutoff <= cutoff <= model.maximum,
                'Invalid cutoff or density extension without --all-products')
    require(type(iterations) is int and iterations >= 0
            and 0 <= goal_meV < np.inf and 0 <= source_tolerance < np.inf
            and type(batch) is int and batch > 0 and type(field_batch) is int and field_batch > 0
            and type(gemm_batch) is int and gemm_batch >= 0
            and type(final_batch) is int and final_batch >= 0 and type(gcr) is int and gcr >= 0
            and type(dielectric_columns) is int and dielectric_columns >= 0, 'Invalid probe settings')
    require(isinstance(gcr_single, bool) and (not gcr_single or (iterations > 0 and gcr > 0)),
            'Use --gcr-single with positive --gcr and --iterations')
    command = Path(program).resolve(strict=True)
    identity, basis_hash = digest(command), digest(basis)
    c = coefficients(basis, model.nw)
    d = len(c)
    ids = list(range(len(model.stars))) if q is None else [q-1]
    require(0 <= ids[0] < len(model.stars), 'Invalid irreducible point')
    tail = None
    if tail_edge_ry is not None or tail_audit is not None:
        from band_tail_matrix import MatrixTail
        tail = MatrixTail(model, ids, tail_edge_ry, tail_audit, tail_qe, tail_steps, tail_variance, tail_geometry,
                        batch=tail_batch, single=tail_single)
    else:
        require(tail_qe is None and not tail_steps and not tail_variance and not tail_geometry
                and not tail_batch and not tail_single,
                'Use tail options with --tail-edge-ry or --tail-audit')
    target = goal_meV*.001/sum(len(model.stars[i].blocks) for i in ids)
    layout, offsets = None, {}
    if support is None:
        shape, _ = w4.fft_layout(model.stars, model.mesh)
        grid = tuple(int(a//b) for a, b in zip(shape, model.mesh))
    else:
        shape, grid = support.shape, support.grid
        if extend_density:
            layout, offsets = support.layout(model, ids)
    rho, charges, overlap = products(model, shape, c, stream_orbitals, scratch, xp, layout)
    del layout
    clear(xp)
    bare, added, old, center, err, other, rad = np.zeros((7, d, d))
    blocks = []
    for iq in ids:
        star = model.stars[iq]
        view = model if support is None else support.extend(model, iq)
        op = Response(view, iq, cutoff if support is None else np.inf, grid, batch, command, scratch, xp,
                      field_batch=field_batch, final_batch=final_batch, gemm_batch=gemm_batch,
                      state_cache_mib=state_cache_mib)
        part, x = fields(op, rho, charges, offset=offsets.get(iq),
                         original=model if support is not None and not extend_density else None)
        meta = {}
        if support is not None:
            n = len(star.g)
            require(np.array_equal(op.keep, np.arange(len(view.stars[iq].g))), 'Incomplete product response')
            high = x[n:]
            delta = len(star.blocks)*contract(high, high, d, np) if len(high) else np.zeros_like(added)
            meta = dict(wave_order=n, added_bare_eV=delta.tolist())
            part -= delta
            added += delta
            del high
        bare += part
        rows = []
        for axis in range(len(star.blocks)):
            row = compare(op, axis, x, d, iterations, gcr, source_tolerance, dielectric_columns,
                          target, xp, tail, gcr_single=gcr_single)
            rows.append(row)
            old += row['saved_correction_eV']
            center += row['source']['center_eV']
            err += row['source']['radius_eV']
            other += row['target']['center_eV']
            rad += row['target']['radius_eV']
            print(f"q={iq+1} direction={axis+1} target radius {1000*row['target']['half_width_eV']:.8g} meV",
                  flush=True)
            clear(xp)
        if op.cache is not None:
            meta['state_cache'] = op.cache.report()
        blocks.append(dict(q=iq+1, members=len(star.members), source_order=len(op.low), order=len(op.keep),
                           bare_eV=part.tolist(), directions=rows, **meta))
        del op, x, view
    require(digest(basis) == basis_hash and model.verify() == model.fingerprints
            and digest(command) == identity, 'Inputs changed during subspace probe')
    change = interval(added+other-center, rad+err)
    extra = {}
    if gcr_single:
        extra['gcr_single'] = True
    if tail is not None:
        extra['band_tail'] = tail.summary(blocks, bare+added, bare+center, err, interval)
    if support is not None:
        extra.update(product_support=support.report(), extend_density=extend_density,
                     product_support_sha256=digest(Path(__file__).with_name('product_support.py')),
                     added_bare_eV=added.tolist(), target_bare_eV=(bare+added).tolist())
    return dict(**model.operator_report(), **extra, scope='Numerical Loewner bounds on real mixtures of Hermitian Wannier densities',
                complete=q is None, mesh=model.mesh.tolist(), grid=list(grid), backend=xp.__name__,
                source_sha256=model.fingerprints, weights_sha256=identity, basis_sha256=basis_hash,
                code_sha256={s: digest(Path(__file__).with_name(s+'.py')) for s in
                             ('probe_subspace', 'probe_eps_gpu', 'static_response', 'calc_w4_gpu')},
                dimension=d, charges=charges.tolist(), external_overlap_error=overlap,
                bands=model.n, occupied=model.occ, source_Ry=model.source_cutoff, target_Ry=float(cutoff) if support is None else None,
                batch=batch, field_batch=field_batch, final_batch=final_batch, gemm_batch=gemm_batch, gcr_restart=gcr,
                dielectric_columns=dielectric_columns, streamed_orbitals=stream_orbitals,
                max_updates=iterations, goal_meV=goal_meV, goal_reached=bool(change['half_width_meV'] <= goal_meV),
                blocks=blocks, bare_eV=bare.tolist(), saved_eV=(bare+old).tolist(),
                source=interval(bare+center, err), target=interval(bare+added+other, rad), change=change,
                seconds=time.perf_counter()-tic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('basis', type=Path, help='Hermitian coefficients in full Wannier order (d,n,n), .npy')
    parser.add_argument('output', type=Path)
    parser.add_argument('--operator-spec', type=Path,
                        help='Specify the target operator in JSON and use dir-eps for trial inverses')
    parser.add_argument('--mesh', nargs=3, type=int, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--cutoff', type=float, help='Larger dielectric cutoff in Ry')
    target.add_argument('--all-products', action='store_true', help='Include all transition product components')
    parser.add_argument('--extend-density', action='store_true',
                        help='Also include all external charge components at the all-product endpoint')
    parser.add_argument('--q', type=int, help='One irreducible point, numbered from one')
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--gcr', type=int, default=3, help='Restart interval, zero for unit updates')
    parser.add_argument('--gcr-single', action='store_true',
                        help='Use complex64 projections for GCR proposals and double-precision residuals')
    parser.add_argument('--goal-mev', type=float, default=.01, help='Operator norm half-width for the change')
    parser.add_argument('--source-tolerance', type=float, default=1.e-5)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--field-batch', type=int, default=1)
    parser.add_argument('--state-cache-mib', type=int,
                        help='Reuse virtual panels for time reversal and retain up to this many MiB across actions')
    parser.add_argument('--gemm-batch', type=int, default=0,
                        help='Initial bands per pair of matrix products, 0 to use --batch')
    parser.add_argument('--final-batch', type=int, default=0)
    parser.add_argument('--dielectric-columns', type=int, default=0)
    parser.add_argument('--weights', default='calc_chiqw_weights')
    tail = parser.add_mutually_exclusive_group()
    tail.add_argument('--tail-edge-ry', type=float, help='Assumed absolute lower energy for all omitted bands in Ry')
    tail.add_argument('--tail-audit', type=Path, nargs='+', metavar='POINT',
                      help='Use qe_band_count.py point folders to verify energy floors')
    parser.add_argument('--tail-steps', type=int, default=0,
                        help='Use N trial steps for a shifted QE inverse moment, requires --tail-audit')
    parser.add_argument('--tail-batch', type=int, default=0,
                        help='Source rows per shifted solve or residual, 0 uses --batch. FFTs stay tiled.')
    parser.add_argument('--tail-single', action='store_true',
                        help='Use complex64 for the CG proposals only, recheck every residual in complex128')
    parser.add_argument('--tail-variance', action='store_true',
                        help='Reuse shifted residuals at each quadrature node, requires --tail-steps')
    parser.add_argument('--tail-geometry', action='store_true',
                        help='Use tetrahedron neighbors and clipped occupations in the omitted-band bounds')
    parser.add_argument('--tail-qe', type=Path, help='qe_nc_beta export for a tail audit or nonlocal velocity')
    parser.add_argument('--velocity', type=Path)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--stream-orbitals', action='store_true')
    parser.add_argument('--numpy', action='store_true')
    args = parser.parse_args()
    require(not args.output.exists(), 'Choose a new report path')
    program = shutil.which(args.weights)
    require(program, 'Build calc_chiqw_weights and use --weights or put it on PATH')
    if args.numpy:
        xp = np
    else:
        import cupy as xp
    options = vars(args).copy()
    for k in ('output', 'weights', 'numpy'):
        options.pop(k)
    options['goal_meV'] = options.pop('goal_mev')
    options['root'] = options.pop('source')
    doc = run(program=program, xp=xp, **options)
    text = json.dumps(doc, indent=2, allow_nan=False)
    with args.output.open('x') as out:
        out.write(text+'\n')
    print('All stars' if doc['complete'] else 'Partial star contribution',
          'unit mixture change', doc['change']['unit_mixture_range_eV'], 'eV',
          'numerical half-width', doc['change']['half_width_meV'], 'meV')
    if 'band_tail' in doc:
        print('Unit mixture change including empty bands',
              doc['band_tail']['change']['unit_mixture_range_eV'], 'eV')
    if not doc['goal_reached']:
        print('Numerical width target missed. Report retained.', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
