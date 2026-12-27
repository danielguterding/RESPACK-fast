#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Recover an explicit static response from an unrelated inverse on the same sphere."""
import argparse
import json
import os
from pathlib import Path
import shlex
import tempfile

import numpy as np

from test_chiqw_bands import fixture, scan, w4
from test_chiqw_velocity import write_table
from test_probe_eps_gpu import fractional
from test_probe_subspace import verify
from test_qe_velocity import rejected
from test_screening_chain import wannier
import probe_eps_gpu as probe
import probe_subspace as sub
from static_response import Model


def build(root, args, external):
    origin = root/'source'
    fixture(origin)
    wannier(origin)
    if not external:
        fractional(origin)
    high = (origin/'input.in').read_text()
    low = high.replace('2.71', '1.64')
    scan.run(origin, low, args.program, args.launcher, root/'eight', [8])
    vel = None
    if external:
        vel = root/'velocity.bin'
        write_table(origin, vel)
        os.environ['RESPACK_VELOCITY_FILE'] = str(vel.resolve())
        os.environ['RESPACK_STATIC_SERIES'] = '1'
        os.environ['RESPACK_STATIC_MOMENTS'] = '1'
    for name, template in [('ten', low), ('high', high)]:
        template = template.replace('flg_cRPA=1', 'shift_ef=0.07\n flg_cRPA=1')
        scan.run(origin, template, args.program, args.launcher, root/name, [10])
    clear()
    src = root/'plain'
    src.mkdir()
    for name in ('dir-wfn', 'dir-wan', 'dir-eps'):
        (src/name).symlink_to(root/'eight/b8'/name)
    spec = root/'operator.json'
    target = Model(root/'ten/b10', [3]*3)
    params = dict(bands=target.n, fermi_Ha=target.mu, max_excitation_Ha=target.excitation,
                  integration='moments' if external else 'standard',
                  velocity='external' if external else 'kinetic')
    spec.write_text(json.dumps(params))
    assert not (src/'band-sum.json').exists()
    return src, spec, params, vel


def clear():
    for key in list(os.environ):
        if key.startswith('RESPACK_'):
            del os.environ[key]


def invalid(src, spec, params, vel):
    def read():
        return Model(src, [3]*3, vel, operator_spec=spec)

    model = read()
    assert model.verify() == model.fingerprints
    mismatch = None if vel else Path('absent')
    rejected(lambda: Model(src, [3]*3, mismatch, operator_spec=spec), '--velocity')
    for bad, label in [
            ({'fermi_Ha': True}, 'operator parameters'), ({'fermi_Ha': 999}, 'integration parameters'),
            ({'max_excitation_Ha': float('nan')}, 'operator parameters'), ({'A': 1}, 'operator fields'),
            ({'bands': 10.}, 'operator parameters'), ({'bands': 11}, 'Not enough bands'),
            ({'integration': 'none'}, 'operator parameters')]:
        spec.write_text(json.dumps({**params, **bad}))
        rejected(read, label)
    spec.write_text('{"bands": 10, "bands": 10}')
    rejected(read, 'Repeated')
    rejected(model.verify, 'Changed operator')
    spec.write_text(json.dumps(params))


def check(root, args, external, xp):
    src, spec, params, vel = build(root, args, external)
    invalid(src, spec, params, vel)
    basis = root/'c.npy'
    c = np.zeros((3, 3, 3), complex)
    c[0, 0, 0] = c[1, 1, 1] = 1.
    c[2, 0, 1], c[2, 1, 0] = -.5j, .5j
    np.save(basis, c)

    def form(path):
        t = w4.run(path, [3]*3, xp=np)['W']
        m = np.einsum('aij,ijkl,bkl->ab', c, t, c).real
        return (m+m.T)*.5

    old, low, hi = (form(p) for p in (src, root/'ten/b10', root/'high/b10'))
    assert abs(old[0, 0]-low[0, 0]) > 1.e-6
    kwargs = dict(operator_spec=spec, velocity=vel, iterations=4, gcr=3, field_batch=3,
                  final_batch=3, batch=2, gemm_batch=3, dielectric_columns=4, goal_meV=1.e-8, xp=xp)
    rejected(lambda: probe.run(src, [3]*3, 1.64, args.weights, q=1, **kwargs), 'reconstruction error')
    kwargs['source_tolerance'] = 1.
    for options in [dict(iterations=0), dict(gcr=0)]:
        rejected(lambda: probe.run(src, [3]*3, 1.64, args.weights, gcr_single=True,
                                   **dict(kwargs, **options)), '--gcr-single')
        rejected(lambda: sub.run(src, [3]*3, 1.64, args.weights, basis, gcr_single=True,
                                 **dict(kwargs, **options)), '--gcr-single')
    for cut, ref in [(1.64, low), (2.71, hi)]:
        tail = {} if external else dict(tail_edge_ry=2.3)
        kwargs['gcr_single'] = external or cut == 2.71
        doc = probe.run(src, [3]*3, cut, args.weights, **kwargs, **tail)
        matrix = sub.run(src, [3]*3, cut, args.weights, basis, **kwargs, **tail)
        for out in (doc, matrix):
            assert out.get('gcr_single', False) is kwargs['gcr_single']
            assert out['trial_operator']['specification'] == params
            assert out['trial_operator']['saved_inverse'] == 'trial only'
            assert out['trial_operator']['first_final_band'] == 4
            assert ('velocity_prefix' in out['source_sha256']) == external
            assert scan.digest(spec) == out['source_sha256']['operator_spec']
            for row in out['blocks']:
                for v in row['directions']:
                    if cut == 1.64:
                        target = v.get('target', v)
                        assert v['shared_refinement']
                        if external:
                            source = v['source']['gcr_single_images'] if 'source' in v else v['source_gcr_single_images']
                            assert source == target['gcr_single_images']
                        assert v['operator_passes'] == len(target['trace'])+len(target['gcr_raw_columns'])
        assert abs(doc['source_eV']-old[0, 0]) < 2.e-11
        np.testing.assert_allclose(matrix['saved_eV'], old, rtol=0., atol=2.e-11)
        for key, value in [('interval_eV', ref[0, 0]), ('source_interval_eV', low[0, 0]),
                           ('change_eV', ref[0, 0]-low[0, 0])]:
            lo, high = doc[key]
            assert lo-2.e-11 <= value <= high+2.e-11, (key, value, lo, high)
        for name, value in [('source', low), ('target', ref), ('change', ref-low)]:
            verify(matrix[name], value)
        if tail:
            verify(matrix['band_tail']['target'], ref)
            lo, high = doc['band_tail']['interval_eV']
            assert lo-2.e-11 <= ref[0, 0] <= high+2.e-11
        widths = doc['half_width_meV'], matrix['target']['half_width_meV']
        print('TRIAL', params['velocity'], cut, old[0, 0], *doc['interval_eV'], ref[0, 0], *widths, flush=True)
        assert max(widths) < 1.e-4


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--program', type=Path, default=Path('build/cpu/src/chiqw/calc_chiqw'))
    cli.add_argument('--weights', type=Path)
    cli.add_argument('--launcher', default='mpiexec -np 2 --bind-to none')
    cli.add_argument('--cupy', action='store_true')
    args = cli.parse_args()
    args.launcher = shlex.split(args.launcher)
    args.weights = (args.weights or args.program.with_name('calc_chiqw_weights')).resolve(strict=True)
    if args.cupy:
        import cupy as xp
    else:
        xp = np
    clear()
    with tempfile.TemporaryDirectory() as work:
        for external in (False, True):
            check(Path(work)/str(int(external)), args, external, xp)
    print('Trial operator checks passed', xp.__name__)


if __name__ == '__main__':
    main()
