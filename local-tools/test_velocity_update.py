#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the two-pass Gamma velocity update to fresh native screening and W4."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import tempfile

import numpy as np

from test_chiqw_bands import fixture, scan, w4
from test_screening_chain import wannier
from test_probe_eps_gpu import fractional
from static_response import Model
import update_velocity as update
import project_velocity as projection


def table(model, path):
    """General complex changes, with Cartesian maps and time reversal."""
    rng = np.random.default_rng(1284)
    members = model.members
    with path.open('wb') as out:
        n, m = model.available, model.occ
        out.write(struct.pack('<5i', 1, n, m, len(model.stars), len(members)))
        np.array([(j+1, x.reversal) for j, x in zip(model.ids, members)], dtype='<i4').tofile(out)
        np.array([x.reversal*x.rotation.T for x in members], dtype='<f8').tofile(out)
        for g, w in model.states:
            assert len(w) == n
            p = np.einsum('jg,gd,ig->jid', w[:m], g, w.conj())
            d = .07*(rng.normal(size=p.shape)+1j*rng.normal(size=p.shape))
            np.stack([p, d]).astype('<c16').tofile(out)


def reject(call, message):
    try:
        call()
    except ValueError as exc:
        if message not in str(exc):
            raise
    else:
        raise AssertionError(f'Expected rejection: {message}')


def compare(model, direct, folder, xp):
    blocks, worst, delta = 0, 0., 0.
    with np.load(folder/'velocity-change.npz') as change:
        asymmetry = np.max(abs(change['row']-change['column'].conj()))
        if not asymmetry > 1.e-6:
            raise AssertionError('Need distinct wings to test the adjoint')
        for star in model.stars:
            for axis, path in enumerate(star.blocks):
                def matrix(root):
                    src = path.relative_to(model.path)
                    return w4.inverse(replace(star, blocks=[root/src]), np)
                x, y = matrix(direct), matrix(folder)
                error = np.max(abs(x-y))
                if not error < 1.e-10:
                    raise AssertionError(f'Incorrect inverse for {path.name}: {error}')
                worst = max(worst, error)
                if len(star.blocks) == 3:
                    z = matrix(model.path)
                    u, v = update.factors(int(change['zero']), change['head'][axis],
                                          change['column'][axis], change['row'][axis])
                    np.testing.assert_allclose(np.linalg.inv(x)-np.linalg.inv(z), u@v,
                                               rtol=0., atol=1.e-10)
                    delta = max(delta, abs(x-z).max())
                elif not (folder/path.relative_to(model.path)).samefile(path):
                    raise AssertionError('Lost finite q link')
                blocks += 1
    assert delta > .001
    print(f'{blocks} blocks, maximum inverse difference {worst:.6g}, signal {delta:.6g}', flush=True)
    ref = w4.run(direct, model.mesh)
    test = w4.run(folder, model.mesh, stream=True, batch=2, dielectric_columns=4, xp=xp)
    for k in ('V', 'W'):
        np.testing.assert_allclose(test[k], ref[k], rtol=0., atol=1.e-10)
    print(f"Maximum W difference {np.max(abs(test['W']-ref['W'])):.6g} eV", flush=True)


def projected_fields(model, xp):
    """High-signal test of complex fields against the full supercell product FFT."""
    shape, _ = w4.fft_layout(model.stars, model.mesh)
    grid = tuple(int(d//m) for d, m in zip(shape, model.mesh))
    path = model.path/'dir-wan/dat.wan'
    psi, _ = w4.orbitals(path, model.stars, model.mesh, shape, '3,1,2', np)
    star, = [s for s in model.stars if len(s.blocks) == 3]
    g = star.g[star.keep]
    rng = np.random.default_rng(515)
    rows = rng.normal(size=(11, len(g)))+1j*rng.normal(size=(11, len(g)))
    # Explicit supercell transform for every ordered pair and every field.
    order = w4.indices(-g*model.mesh, shape)
    expected = []
    for a in psi:
        for b in psi:
            q = np.fft.fftn((a.conj()*b).reshape(shape)).ravel()[order]
            expected.append(rows@q/len(a))
    expected = np.array(expected).T.reshape(-1, 3, 3)
    with path.open('rb') as f:
        assert (w4.marker(f), w4.marker(f), w4.marker(f)) == (4, 3, 4)
        packets = w4.packets(f, model.stars, np.ones(3, dtype=int), grid, 3, np.array([2, 0, 1]))
        fields = projection.normalized_fft(xp.asarray(rows), xp.asarray(w4.indices(g, grid)), grid, xp)
        value, _, count = projection.project(packets, fields, 4, xp)
    assert count == 27 and np.max(abs(value[:, 0, 2])) > .001
    np.testing.assert_allclose(value, expected, rtol=0., atol=1.e-12)
    print(f'Maximum field projection difference {np.max(abs(value-expected)):.6g}', flush=True)


def compact_check(source, model, direct, folder, compact, xp):
    """Compare every projected entry with the difference of two full supercell sums."""
    if (compact/'dir-eps').exists() or not (compact/'velocity-update.json').is_file():
        raise AssertionError('Expected factor-only output')
    a = json.loads((folder/'velocity-update.json').read_text())
    b = json.loads((compact/'velocity-update.json').read_text())
    if not b['compact'] or a['compact'] or any('output_sha256' in d for d in b['directions']):
        raise AssertionError('Inconsistent factor-only report')
    worst = 0.
    for grid, sel, block in ((None, None, 1), ([7, 8, 9], '3,1', 5)):
        args = dict(grid=grid, allow_alias=bool(grid), selection=sel)
        kinetic = w4.run(source, model.mesh, **args)
        fresh = w4.run(direct, model.mesh, **args)
        ref = fresh['W']-kinetic['W']
        diff = projection.run(compact, root=source, **args, xp=xp, expand=True, field_batch=block)
        if not np.array_equal(diff['orbitals'], fresh['orbitals']) or diff['uniform_eV'] != b['uniform_change_eV']:
            raise AssertionError('Wrong projected labels or scalar')
        np.testing.assert_allclose(ref, diff['delta_W'], rtol=0., atol=2.e-13)
        unit = np.einsum('ij,kl->ijkl', np.eye(len(ref)), np.eye(len(ref)))
        body = ref-unit*diff['uniform_eV']
        print(f'Maximum regular correction {np.max(abs(body)):.6g} eV', flush=True)
        if not np.max(abs(body)) > 1.e-10:
            raise AssertionError('No regular body correction')
        worst = max(worst, np.max(abs(diff['delta_W']-ref)))
        saved = projection.run(folder, **args, xp=xp)
        if 'delta_W' in saved:
            raise AssertionError('Unrequested dense tensor')
        check = projection.tensor(saved['left'], saved['right'], saved['uniform_eV'])
        np.testing.assert_allclose(check, ref, rtol=0., atol=1.e-10)
    print(f'Maximum projected difference {worst:.6g} eV', flush=True)
    file = compact/'velocity-factors.npz'
    raw = file.read_bytes()
    file.write_bytes(raw[:-1])
    reject(lambda: projection.run(compact, xp=xp), 'Wrong factors')
    file.write_bytes(raw)
    reject(lambda: projection.run(compact, root=direct, xp=xp), 'Different kinetic scan')
    reject(lambda: projection.run(compact, grid=[2]*3, xp=xp), 'aliases the wavefunctions')


def exercise(root, program, helper, launcher, xp, rotate):
    root.mkdir()
    for key in list(os.environ):
        if key.startswith('RESPACK_'):
            del os.environ[key]
    gpu = xp is not np
    if gpu:
        os.environ.update(RESPACK_GPU_HEAD='1', RESPACK_GPU_GEMM='fp64')
    src = root/'states'
    fixture(src, gpu=gpu, flat=rotate)
    wannier(src)
    template = (src/'input.in').read_text()
    if rotate:
        fractional(src)
        os.environ.update(RESPACK_FFT_GRID='padded', RESPACK_STATIC_SERIES='1', RESPACK_STATIC_MOMENTS='1')
        template = template.replace('&param_chiqw', '&param_chiqw\n Max_excitation_energy=32.0')
    scan.run(src, template, program, launcher, root/'kinetic', [8, 10])
    source = root/'kinetic/b10'
    if rotate:
        scan.run(src, template, program, launcher, root/'shift', [10], parent=source, shift_ef=.45)
        source = root/'shift/b10'
        template = scan.shift_input(template, .45)
    grid = [3]*3
    model = Model(source, grid)
    projected_fields(model, xp)
    velocity = root/'velocity.bin'
    table(model, velocity)
    os.environ['RESPACK_VELOCITY_FILE'] = str(velocity.resolve())
    scan.run(src, template, program, launcher, root/'fresh', [10])
    direct = root/'fresh/b10'
    folder = root/'corrected'
    def run(out=folder, base=source):
        return update.run(base, velocity, out, grid, helper, xp=xp, batch=3,
                          field_batch=4 if rotate else 6, final_batch=2 if rotate else 0,
                          dielectric_columns=4 if rotate else 99)
    report = run()
    if (folder/'band-sum.json').exists() or json.loads((folder/'velocity-update.json').read_text()) != report:
        raise AssertionError('Wrong completion marker')
    assert report['series'] == report['moments'] == rotate
    for stats in report['directions']:
        name = folder/'dir-eps'/f"q{report['q']:03d}"/stats['file']
        assert stats['output_sha256'] == hashlib.sha256(name.read_bytes()).hexdigest()
    compare(model, direct, folder, xp)
    compact = root/'compact'
    update.run(source, velocity, compact, grid, helper, xp=xp, compact=True, batch=4,
               field_batch=3, final_batch=3, dielectric_columns=2)
    compact_check(source, model, direct, folder, compact, xp)
    reject(run, 'new output')
    reject(lambda: run(root/'twice', direct), 'kinetic-only')
    if rotate:
        return
    original = velocity.read_bytes()
    data = np.frombuffer(original, dtype='<c16', offset=20+80*27).copy()
    data[3*model.skip] += .003j
    velocity.write_bytes(original[:20+80*27]+data.tobytes())
    reject(lambda: run(root/'gauge'), 'different gauges')
    velocity.write_bytes(original)
    # Private copies inside TemporaryDirectory. A broken inverse should
    # fail the independent test even when the file size is unchanged.
    path = model.stars[0].blocks[0]
    value = path.read_bytes()
    path.write_bytes(value[:4]+struct.pack('<2d', .125, 0.)+value[20:])
    reject(lambda: run(root/'broken'), 'inconsistent with band sum')
    assert not (root/'broken/velocity-update.json').exists()
    path.write_bytes(value)
    path = source/'log.chiqw'
    original = path.read_text()
    path.write_text(original+'\n nwx2=32\n')
    reject(lambda: run(root/'badgrid'), 'Duplicate FFT size')
    path.write_text(original)
    path = source/'dir-sum/q001.bin'
    path.write_bytes(path.read_bytes()+b'x')
    reject(lambda: run(root/'badsize'), 'Changed Gamma band sum')
    assert not (root/'badsize/velocity-update.json').exists()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--program', type=Path, default=Path('build/cpu/src/chiqw/calc_chiqw'))
    cli.add_argument('--weights', type=Path)
    cli.add_argument('--launcher', default='mpiexec -np 2 --bind-to none')
    cli.add_argument('--cupy', action='store_true')
    args = cli.parse_args()
    helper = (args.weights or args.program.with_name('calc_chiqw_weights')).resolve(strict=True)
    if args.cupy:
        import cupy as xp
    else:
        xp = np
    eye = np.eye(2, dtype=complex)
    reject(lambda: update.solve_core(eye, -eye, eye, -eye), 'Singular')
    with tempfile.TemporaryDirectory() as work:
        for rotate in (False, True):
            exercise(Path(work)/str(rotate), args.program, helper, shlex.split(args.launcher), xp, rotate)
    print('Velocity update checks passed', xp.__name__)


if __name__ == '__main__':
    main()
