#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Joint dielectric cutoff and empty-band checks against dense RESPACK scans."""
import argparse
import json
import os
from pathlib import Path
import shlex
import struct
import tempfile

import numpy as np

from test_chiqw_bands import fixture, record, scan, w4
from test_probe_eps_gpu import fractional
from test_screening_chain import wannier
from test_qe_velocity import rejected
from band_tail import coherent, deflate, extrema
from calc_w4_gpu import host
import probe_eps_gpu as probe


def algebra(xp):
    rng = np.random.default_rng(74661)

    def z(*shape):
        return rng.standard_normal(shape)+1j*rng.standard_normal(shape)

    for k in range(80):
        b, v = z(2, 9)
        if k % 3 == 0:
            v = np.exp(1j*rng.random())*b
        h = np.outer(b+v, (b+v).conj())-np.outer(b, b.conj())
        _, u = np.linalg.eigh(h)
        p = u[:, -1]
        optimum = max(np.linalg.norm(b)**2, np.linalg.norm(b+p*np.vdot(p, v))**2)
        q = coherent(xp.asarray(b[None]), xp.asarray(v[None]), xp)
        np.testing.assert_allclose(float(q[0]), optimum, rtol=1.e-13, atol=1.e-12)
        # Dependent, non-normalized and even inaccurate deflation vectors.
        frames = z(8, 24)/9
        frames[4] = frames[0]
        src = z(3, 24)
        trial = xp.asarray(src.copy())
        deflate(trial, frames, 3, -1, xp)
        exact = src.T-frames.conj().T@np.linalg.lstsq(frames.conj().T, src.T, rcond=1.e-11)[0]
        assert np.all(np.linalg.norm(exact, axis=0) <= np.linalg.norm(host(xp, trial), axis=1)+1.e-13)
        # Nonnormal dielectric with a partially active, complex increment.
        a = z(5, 9)
        d = z(9, 9)
        a = .35*np.eye(9)+a.conj().T@a+.5j*(d+d.conj().T)
        c = z(6, 9)
        diag = (1+np.exp(2j*np.pi*rng.random(6)))*rng.random(6)/2
        diag[k % 6] = 0.
        x = z(9, 3)
        f = np.linalg.solve(a, x)
        g = np.linalg.solve(a.conj().T, x)
        t = 10.**rng.uniform(-8., .5)
        y, h = f+t*z(9, 3), g+t*z(9, 3)
        yz = np.column_stack((y, h))
        av = np.column_stack((a@y, a.conj().T@h))
        strength = np.stack([np.linalg.norm(c@(y+s*h)/2, axis=0)**2 for s in [1, -1]])
        span, mul = extrema(xp.asarray(x), xp.asarray(yz), xp.asarray(av), .35, strength, xp)
        assert np.all((0 <= mul) & (mul <= 2))
        for mat in [a, a+c.conj().T@(diag[:, None]*c)]:
            true = np.sum(x.conj()*(np.linalg.solve(mat, x)-x), axis=0).real
            assert np.all(span[0] <= true+1.e-11) and np.all(true <= span[1]+1.e-11)
        # Direct evaluation of each chosen scale.
        for j, sign in enumerate([-1., 1.]):
            tv = np.tile(mul[j], 2)
            stat, _ = probe.forms(x, yz*tv, av*tv, .35, np)
            mid, _, r, s = stat
            value = mid+sign*((r*r+s*s)/(4*.35)+strength[j]*mul[j]**2)
            np.testing.assert_allclose(span[j], value, atol=1.e-11, rtol=1.e-12)
    print('Tail algebra checks passed', flush=True)


def moments(xp):
    """Check the shifted majorant, compression leak term and both solves."""
    from band_moment import bound, integrate
    rng = np.random.default_rng(43361)
    x, w = np.polynomial.legendre.leggauss(180)
    x = (1+x)/2
    w *= 6*x*(1-x)**2
    gaps = np.exp(rng.uniform(0., 4., size=(80, 65)))
    d = .7+rng.random(80)
    gaps *= d[:, None]
    gaps[0] = d[0]
    mass = rng.random(gaps.shape)
    actual = np.sum(mass*sum(v/(q*gaps+(1-q)*d[:, None]) for q, v in zip(x, w)), axis=1)
    first = np.sum(mass/(d[:, None]+gaps), axis=1)
    total = mass.sum(axis=1)
    a = host(xp, integrate(xp.asarray(total), xp.asarray(first), xp.asarray(d), xp))
    b = host(xp, integrate(xp.asarray(total+.1), xp.asarray(first+.1), xp.asarray(d), xp))
    assert np.all(a+1.e-11 >= actual) and np.all(a <= total/d+1.e-11) and np.all(b >= a-1.e-12)
    assert abs(a[0]-actual[0]) < 1.e-11
    for _ in range(35):
        def z(*size):
            return rng.normal(size=size)+1j*rng.normal(size=size)
        mat = z(9, 9)
        mat = .5*(mat+mat.conj().T)
        mat[4:, 4:] = 2*np.eye(5)+mat[4:, 4:]@mat[4:, 4:]
        coupling = np.linalg.norm(mat[4:, :4], 2)
        source = z(3, 9)
        exact = np.linalg.solve(mat[4:, 4:], source[:, 4:].T).T
        form = np.sum(exact.conj()*source[:, 4:], axis=1).real
        y = z(3, 9)*10.**rng.uniform(-8., .5)
        y[:, 4:] += exact
        leak = np.linalg.norm(y[:, :4], axis=1)
        res = source-y@mat.T
        top, size = bound(*(xp.asarray(t) for t in (source, y, res, leak)), coupling, 2., xp)
        assert np.all(host(xp, top)+1.e-11 >= form)
        assert np.all(host(xp, size)+1.e-11 >= np.linalg.norm(y[:, 4:]-exact, axis=1))
    print('Shifted inverse checks passed', flush=True)


def variance(xp):
    """Two-point support makes every variational node sharp for an exact trial."""
    from band_moment import integrate, variance_data, variance_estimate, upper_rule
    z = np.linspace(.001, 1., 129)
    d = .5+z
    f = d*(1.+z)
    gap = np.column_stack((f, f/z))
    source = np.sqrt(np.column_stack((z, 1.-z)))
    source[0] = 0.
    y = source/(gap+d[:, None])
    exact = np.sum(source**2*sum(float(w)/(float(x)*gap+(1.-float(x))*d[:, None])
                                  for x, w in upper_rule()), axis=1)
    inp = source, y, np.zeros_like(y), np.zeros_like(z)
    data = variance_data(*(xp.asarray(t) for t in inp), 0., xp.asarray(f+d), xp)
    mass = xp.asarray(np.sum(source**2, axis=1))
    value = variance_estimate(mass, data, xp.asarray(f), xp.asarray(d), xp)
    assert np.max(abs(host(xp, value)-exact)) < 2.e-12
    first = xp.asarray(np.sum(source*y, axis=1))
    assert float(xp.max(integrate(mass, first, xp.asarray(d), xp)-value)) > .01
    print('Second moment contacts passed', flush=True)


def check(doc, values, evidence, label):
    data = doc['band_tail']
    lo, hi = data['interval_eV']
    assert data['evidence'] == evidence and doc['complete']
    assert all(lo-1.e-10 <= v <= hi+1.e-10 for v in values), (lo, values, hi)
    dlo, dhi = data['change_eV']
    assert all(dlo-1.e-10 <= v-doc['source_eV'] <= dhi+1.e-10 for v in values)
    print(f'{label} [{lo:.12g}, {hi:.12g}] eV contains {values}', flush=True)


def matrices(xp):
    """Check matrix inequalities on dependent, nonnormal and complex inputs."""
    from band_tail_matrix import coherent_form, endpoints, gram, moment_form, tangent

    rng = np.random.default_rng(864)

    def z(*size):
        return rng.uniform(-1., 1., size)+1j*rng.uniform(-1., 1., size)

    def positive(m):
        assert np.isfinite(m).all() and np.linalg.eigvalsh(m).min() >= -1.e-9, np.linalg.eigvalsh(m)

    for k in range(60):
        d, n, ng = 5, 3, 10
        b, v = z(2, d, n, ng)
        if k % 5 == 0:
            v *= 0.
        q = coherent_form(xp.asarray(b), xp.asarray(v), xp)
        p, _ = np.linalg.qr(z(ng, k % ng+1))
        w = b+(v@p)@p.conj().T
        positive(host(xp, q-gram(xp.asarray(w), xp.asarray(w), xp)))
        # The compressed shifted solution is known without a proposal.
        gap = .6+np.abs(z(n, ng))
        floor = np.full(n, .6)
        exact = b/(gap+floor[:, None])
        y = exact+z(*b.shape)*10.**rng.uniform(-8., .5)
        residual = b-y*(gap+floor[:, None])
        h = moment_form(*(xp.asarray(a) for a in (b, y, residual, np.zeros((d, n)))),
                        0., xp.asarray(2*floor), xp)
        base = gram(xp.asarray(b), xp.asarray(b), xp)
        positive(host(xp, h)-gram(b, exact, np))
        estimate = tangent(base, h, xp.asarray(floor), xp)
        nodes, weights = np.polynomial.legendre.leggauss(48)
        weight = np.zeros_like(gap)
        for t, u in zip((nodes+1)/2, weights):
            weight += 6*u*t*(1-t)**2/(t*gap+(1-t)*floor[:, None])
        positive(host(xp, estimate)-gram(b, b*weight, np))
        # Include imperfect projection on the retained part, nonzero
        # coupling across the cut, and a nearly exact or very bad trial.
        from band_tail_matrix import variance_form
        from band_moment import variance_data, variance_estimate
        cut = 2
        yq = y.copy()
        yq[..., :cut] *= .01
        if k % 5 == 0:
            yq[..., :cut] = 0.
        off = .1*z(n, ng-cut, cut)
        loss = np.max(np.linalg.norm(off, axis=(-2, -1), ord=2))
        r = b-yq*(gap+floor[:, None])
        r[..., cut:] -= np.einsum('ngi,dni->dng', off, yq[..., :cut])
        r[..., :cut] -= np.einsum('ngi,dng->dni', off.conj(), yq[..., cut:])
        leak = np.linalg.norm(yq[..., :cut], axis=-1)
        local = xp.asarray(gap[:, cut:].min(axis=1))
        cols = [xp.asarray(t) for t in (b, yq, r, leak)]
        upper = variance_form(cols[0], base, *cols[1:], loss, local, xp.asarray(floor), xp)
        weight[:, :cut] = 0.
        actual = gram(b, b*weight, np)
        positive(host(xp, upper)-actual)
        single = variance_data(*(t[0] for t in cols), loss, local+xp.asarray(floor), xp)
        scalar = variance_estimate(base[:, 0, 0], single, local, xp.asarray(floor), xp)
        assert np.min(host(xp, scalar)-actual[:, 0, 0]) >= -1.e-10
        # One nonnormal operator, with several separate charged arms.
        a = z(ng, ng)
        a = .5*np.eye(ng)+a.conj().T@a
        f = z(ng, ng)
        a += .6j*(f+f.conj().T)
        c = z(8, ng)
        diag = .5*(1+np.exp(2j*np.pi*rng.random(8)))*rng.random(8)
        x = z(ng, n*d)
        y, r = np.linalg.solve(a, x), np.linalg.solve(a.conj().T, x)
        y += z(*x.shape)*10.**rng.uniform(-10., -.5)
        if k % 2:
            x[:, d-1::d] = 2*x[:, ::d]
            y[:, d-1::d] = 2*y[:, ::d]
            r[:, d-1::d] = 2*r[:, ::d]
        def prod(u, v):
            return u.reshape(-1, d).conj().T@v.reshape(-1, d)
        def sym(u):
            return .5*(u+u.T).real
        def matrix(u):
            return sym(prod(u, u))
        strength = np.stack([matrix(c@(y+s*r)/2) for s in (1, -1)])
        yr, av = np.hstack((y, r)), np.hstack((a@y, a.conj().T@r))
        lo, hi, _, _ = endpoints(xp.asarray(x), xp.asarray(yr), xp.asarray(av), d, .5, strength, xp)
        u, v = x-a@y, x-a.conj().T@r
        center = sym(prod(x, y-x)+prod(r, u))
        positive(lo-(center-matrix(u-v)/2-strength[0]))
        positive(center+matrix(u+v)/2+strength[1]-hi)
        for op in [a, a+c.conj().T@(diag[:, None]*c)]:
            true = sym(prod(x, np.linalg.solve(op, x)-x))
            positive(true-lo)
            positive(hi-true)
    print('Joint matrix checks passed', flush=True)


def matrix_scan(src, helper, folder, xp):
    from test_probe_subspace import verify
    import probe_subspace as sub
    basis = folder/'matrix.npy'
    c = np.zeros((5, 3, 3), complex)
    c[0, 0, 0] = c[1, 1, 1] = 1.
    c[2, 0, 1] = c[2, 1, 0] = .5
    c[3, 0, 1], c[3, 1, 0] = -.5j, .5j
    c[4] = c[0]-c[1]+.3*c[3]
    np.save(basis, c)
    doc = sub.run(src, [3]*3, 2.71, helper, basis, iterations=1, batch=3,
                  field_batch=3, final_batch=3, tail_edge_ry=1.6, xp=xp)
    def value(p):
        t = w4.run(p, [3]*3, xp=np)['W']
        m = np.einsum('aij,ijkl,bkl->ab', c, t, c).real
        return (m+m.T)*.5
    old = value(src)
    t = doc['band_tail']
    for n in (8, 9, 10):
        actual = value(folder/f'large/b{n}')
        verify(t['target'], actual)
        verify(t['change'], actual-old)
    print('SYNTHETIC_MATRIX', t['change']['unit_mixture_range_eV'])


def synthetic(work, args, xp):
    sample = work/'source'
    fixture(sample)
    wannier(sample)
    fractional(sample)
    template = (sample/'input.in').read_text()
    for folder, text, n in [('small', template.replace('2.71', '1.64'), [8]),
                            ('large', template, [8, 9, 10])]:
        scan.run(sample, text, args.program, args.launcher, work/folder, n)
    src = work/'small/b8'
    ref = [w4.run(work/f'large/b{n}', [3]*3, selection='1-2', xp=np)['W'].real for n in (8, 9, 10)]
    for contrast, step, it in [(None, 0, 3), (2, 3, 2)]:
        def form(y):
            if contrast is None:
                return y[0, 0, 0, 0]
            return .5*(y[0, 0, 0, 0]+y[1, 1, 1, 1]-y[0, 0, 1, 1]-y[1, 1, 0, 0])
        doc = probe.run(src, [3]*3, 2.71, args.weights, orbital=1, contrast=contrast, iterations=it,
                        goal_meV=1.e-8, batch=3, field_batch=3, gcr=it, final_batch=step,
                        dielectric_columns=4, tail_edge_ry=1.6, xp=xp)
        check(doc, [form(y) for y in ref], 'assumed', f'SYNTHETIC_{contrast}')
        assert doc['band_tail']['optical_velocity'] == 'kinetic'
    rejected(lambda: probe.run(src, [3]*3, 2.71, args.weights, tail_edge_ry=1.6, tail_steps=2, xp=xp),
             'require positive')
    rejected(lambda: probe.run(src, [3]*3, 2.71, args.weights, tail_edge_ry=1.6, tail_variance=True, xp=xp),
             'positive --tail-steps')
    rejected(lambda: probe.run(src, [3]*3, 2.71, args.weights, tail_variance=True, xp=xp),
             'Use tail options')
    matrix_scan(src, args.weights, work, xp)
    # A finite star, complete product space and a nonzero added bare interaction.
    options = dict(q=2, all_products=True, extend_density=True, tail_edge_ry=1.6,
                   iterations=0, batch=3, field_batch=2, xp=xp)
    doc = probe.run(src, [3]*3, None, args.weights, **options)
    t = doc['band_tail']
    assert not doc['complete'] and doc['additional_bare_eV'] > 0 and t['optical_velocity'] is None
    assert t['interval_eV'][0] <= doc['interval_eV'][0]+1.e-11
    assert t['interval_eV'][1] >= doc['interval_eV'][1]-1.e-11
    rejected(lambda: probe.run(src, [3]*3, 2.71, args.weights, tail_edge_ry=-1., xp=xp), 'separated')
    rejected(lambda: probe.run(src, [3]*3, 2.71, args.weights, tail_audit=[], xp=xp), 'tail-qe')


def compressed(root, base, n, template, args):
    """Keep the first n columns and diagonalize each exact complement on CPU."""
    from nc_operator import Hamiltonian, point, potential
    from qe_extend_bands import Source
    from qe_velocity import run as velocity
    src = Source(base, root)
    high = root/f'ceiling{n}'
    wave = high/'dir-wfn'
    wave.mkdir(parents=True)
    (high/'dir-wan').symlink_to(base/'dir-wan')
    for name in src.fields:
        (wave/name).symlink_to(src.wave/name)
    m = int(src.sizes.min())
    local = potential(root, src.nk, src.cell)
    levels = []
    with (wave/'dat.wfn').open('xb') as f:
        record(f, struct.pack('<i', 1))
        for k in range(1, src.nk+1):
            g, x = src.states(k)
            p = point(root, k, src.q[k-1], g, src.cell, local.shape, src.nk)
            op = Hamiltonian(p, local, np, 8)
            q = np.linalg.qr(x[:n].T, mode='complete')[0][:, n:]
            h = op(q.T).T/2
            e, v = np.linalg.eigh(q.conj().T@h)
            u = q@v[:, :m-n]
            assert np.max(abs(x[:n].conj()@u)) < 1.e-12
            levels.extend(src.energy[k-1, :n])
            levels.extend(e[:m-n])
            for row in np.vstack((x[:n], u.T)):
                record(f, row.astype('<c16').tobytes())
    np.savetxt(wave/'dat.eigenvalue', levels, header=str(m), comments='')
    vel = root/f'ceiling-vel{n}'
    velocity(high, root, vel, [3]*3, 4)
    os.environ['RESPACK_VELOCITY_FILE'] = str(vel/'velocity.bin')
    dest = root/f'ceiling-scan{n}'
    scan.run(high, template, args.program, args.launcher, dest, [m])
    del os.environ['RESPACK_VELOCITY_FILE']
    value = w4.run(dest/f'b{m}', [3]*3, selection='1', xp=np)['W'][0, 0, 0, 0].real
    print('SI_COMPLEMENT', n, m, value)
    return value


def silicon(root, args, xp):
    from test_qe_band_count import silicon as counts
    from qe_extend_bands import Source
    counts(root, args, xp)
    final = root/'extended-20'
    src = Source(final, root)
    os.environ['RESPACK_VELOCITY_FILE'] = str(root/'velocity-20/velocity.bin')
    template = ('&param_chiqw\n flg_cRPA=1\n Ecut_for_eps=2.71\n Num_freq_grid=1\n'
                ' shift_ef=0.25\n flg_fast=1\n fast_mem_mb=32.0\n fast_gemm_sp=0\n'
                ' fast_fft_sp=0\n fast_wfn_sp=0\n flg_gpu=0\n/\n')
    scan.run(final, template, args.program, args.launcher, root/'scan', [14, 20])
    del os.environ['RESPACK_VELOCITY_FILE']
    path = root/'scan/b14'
    stars, den, _ = w4.geometry(path, np.array([3]*3))
    with (final/'dir-wan/dat.wan').open('xb') as f:
        record(f, struct.pack('<i', 1))
        for k, star in enumerate(stars, 1):
            g, x = src.states(k)
            for m in star.members:
                col = (.6*x[2]+.8*x[3])*m.phase(g, den)
                if m.reversal == -1:
                    col = col.conj()
                record(f, col[w4.sorted_rows(m.positive(g))].astype('<c16').tobytes())
    parts = [root/f'k{k}' for k in (3, 2, 4, 1)]
    values = [w4.run(root/f'scan/b{n}', [3]*3, selection='1', xp=np)['W'][0, 0, 0, 0].real
              for n in (14, 20)]
    from test_probe_subspace import verify
    import probe_subspace as sub
    basis = root/'basis.npy'
    c = np.array([1., -2.])
    np.save(basis, c[:, None, None])
    for n in [14, 20]:
        here = root/f'scan/b{n}'
        doc = probe.run(here, [3]*3, 2.71, args.weights, iterations=0, tail_audit=parts, tail_qe=root,
                        batch=3, field_batch=2, final_batch=7 if n == 14 else 0, xp=xp)
        t = doc['band_tail']
        ref = list(values if n == 14 else values[1:])
        ref.append(compressed(root, final, n, template, args))
        check(doc, ref, 'QE point reports', f'SILICON_{n}')
        assert t['optical_velocity'] == 'nonlocal' and t['max_nonlocal_error'] < 1.e-10
        floor = min(row['edge_Ry'] for row in t['points'])
        assert (1.57 < floor < 1.58) if n == 14 else floor == 2.
        print('Velocity projection error', t['max_nonlocal_error'])
        shifted = probe.run(here, [3]*3, 2.71, args.weights, iterations=0, tail_audit=parts, tail_qe=root,
                            tail_steps=8, batch=3, field_batch=2, final_batch=7 if n == 14 else 0, xp=xp)
        check(shifted, ref, 'QE point reports', f'SILICON_MOMENT_{n}')
        left, right = shifted['band_tail']['interval_eV']
        assert t['interval_eV'][0] < left <= right <= t['interval_eV'][1]+1.e-12
        refined = probe.run(here, [3]*3, 2.71, args.weights, iterations=0, tail_audit=parts, tail_qe=root,
                            tail_steps=8, tail_variance=True, batch=3, field_batch=2,
                            final_batch=7 if n == 14 else 0, xp=xp)
        check(refined, ref, 'QE point reports', f'SILICON_VARIANCE_{n}')
        lo, hi = refined['band_tail']['interval_eV']
        assert refined['band_tail']['tail_variance'] and left-1.e-12 <= lo <= hi <= right+1.e-12
        full = sub.run(here, [3]*3, 2.71, args.weights, basis, iterations=0, tail_audit=parts, tail_qe=root,
                       tail_steps=8, tail_variance=True, batch=3, field_batch=2,
                       final_batch=7 if n == 14 else 0, xp=xp)
        assert full['band_tail']['tail_variance']
        for value in ref:
            verify(full['band_tail']['target'], value*np.outer(c, c))
        print('SILICON_MATRIX', n, full['band_tail']['target']['unit_mixture_range_eV'])
    # Reuse the 14-band inverse without a scan manifest. Specify the
    # 20-band operator and regenerate both actions on the final states.
    trial = root/'trial'
    trial.mkdir()
    for name in ('dir-wfn', 'dir-wan', 'dir-eps'):
        (trial/name).symlink_to(path/name)
    params = root/'spec.json'
    target = probe.Model(here, [3]*3)
    params.write_text(json.dumps(dict(bands=20, fermi_Ha=target.mu, max_excitation_Ha=target.excitation,
                                      integration='standard', velocity='external')))
    fresh = probe.run(trial, [3]*3, 2.71, args.weights, operator_spec=params,
                      velocity=root/'velocity-20/velocity.bin', tail_audit=parts, tail_qe=root,
                      iterations=6, gcr=3, goal_meV=1.e-7, source_tolerance=.5, tail_steps=8,
                      tail_variance=True, batch=3, field_batch=2, final_batch=7, xp=xp)
    lo, hi = fresh['interval_eV']
    assert fresh['goal_reached'] and lo-1.e-10 <= values[1] <= hi+1.e-10
    assert abs(values[0]-fresh['source_eV']) < 1.e-11 and fresh['source_interval_eV'] == [lo, hi]
    lo, hi = fresh['band_tail']['interval_eV']
    assert lo <= ref[-1] <= hi and lo <= values[1] <= hi
    assert fresh['band_tail']['points'] == t['points']
    assert all(v['shared_refinement'] for b in fresh['blocks'] for v in b['directions'])
    print('SILICON_TRIAL', values[0], *fresh['interval_eV'], values[1], lo, hi, ref[-1], flush=True)
    rejected(lambda: probe.run(path, [3]*3, 2.71, args.weights, tail_edge_ry=1., xp=xp), 'tail-qe')
    rejected(lambda: probe.run(path, [3]*3, 2.71, args.weights, tail_audit=parts[:-1], tail_qe=root,
                               xp=xp), 'every representative')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--program', type=Path, default=Path('build/cpu/src/chiqw/calc_chiqw'))
    cli.add_argument('--weights', type=Path)
    cli.add_argument('--launcher', default='mpiexec -np 2 --bind-to none')
    cli.add_argument('--cupy', action='store_true')
    for key in ('pw', 'pseudo', 'exporter'):
        cli.add_argument('--'+key, type=Path)
    args = cli.parse_args()
    args.launcher = shlex.split(args.launcher)
    args.weights = (args.weights or args.program.with_name('calc_chiqw_weights')).resolve(strict=True)
    opt = [args.pw, args.pseudo, args.exporter]
    if any(opt) and not all(opt):
        cli.error('Use --pw, --pseudo and --exporter together')
    if args.cupy:
        import cupy as xp
    else:
        xp = np
    for key in list(os.environ):
        if key.startswith('RESPACK_'):
            del os.environ[key]
    algebra(xp)
    moments(xp)
    variance(xp)
    matrices(xp)
    with tempfile.TemporaryDirectory() as work:
        synthetic(Path(work).resolve(), args, xp)
    if all(opt):
        with tempfile.TemporaryDirectory() as work:
            silicon(Path(work).resolve(), args, xp)
    print('Joint empty-band tail checks passed', xp.__name__)


if __name__ == '__main__':
    main()
