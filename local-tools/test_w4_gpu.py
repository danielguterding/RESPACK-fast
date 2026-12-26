#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Small, data-free reference tests of the static GPU utility using NumPy."""
import contextlib
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'util'))
import calc_w4_gpu as w4


def record(data):
    marker = struct.pack('<i', len(data))
    return marker + data + marker


def write_case(root):
    wave, eps, wan = [root/name for name in ('dir-wfn', 'dir-eps', 'dir-wan')]
    wave.mkdir()
    wan.mkdir()
    q = eps/'q001'
    q.mkdir(parents=True)
    (wave/'dat.bandcalc').write_text('1.1\n0.1\n-7.5\n')
    (wave/'dat.sample-k').write_text('1\n0 0 0\n')
    (wave/'dat.symmetry').write_text('1\n1\n1 0 0 0 1 0 0 0 1\n0 0 0\n')
    (wave/'dat.nkm').write_text('3\n')
    (wave/'dat.kg').write_text('3\n1 0 0\n-1 0 0\n0 0 0\n')
    (eps/'dat.wgrid').write_text('1\n0 0\n')
    (eps/'dat.chi_cutoff').write_text('1.05\n')
    (q/'dat.sq').write_text('0 0 0\n')
    np.savetxt(wave/'dat.lattice', np.diag([2*np.pi, np.pi, np.pi]))
    # dat.wan uses lexicographic G order, independent of the order in dat.kg.
    c = np.array([[1, 1j, 0], [1, -1j, 2]], dtype='<c16')
    c /= np.array([[np.sqrt(2)], [np.sqrt(6)]])
    (wan/'dat.wan').write_bytes(record(struct.pack('<i', 2)) + record(c.tobytes()))
    a = np.array([[.6, .13j, -.12 + .04j], [0, .35, 0], [.05j, 0, .81]], dtype='<c16')
    for s, weight in enumerate((.5, 1., 1.5)):
        (q/f'dat.epsqw.{600+s}').write_bytes(record((a*weight).tobytes(order='F')))
    return c, a


def direct(c, inverse):
    # Explicit, unwrapped reciprocal sums for the synthetic one-point case.
    result = np.zeros((2,)*4, complex)
    for i, j, k, l in np.ndindex(result.shape):
        pair = 0j
        for g in (-1, 1):
            for h in (-1, 1):
                for p in (0, 1, 2):
                    for t in (0, 1, 2):
                        if 0 <= p-g < 3 and 0 <= t-h < 3:
                            pair += (c[i, p].conjugate() * c[j, p-g] * inverse[1+g, 1+h]
                                     * c[l, t] * c[k, t-h].conjugate())
        result[i, j, k, l] = 2/np.pi**2 * pair
        if i == j and k == l:
            result[i, j, k, l] += 2/np.pi * (3/np.pi)**(1/3) * inverse[1, 1].real
    return result * w4.EV


class TestW4(unittest.TestCase):
    def test_explicit_coulomb_sum(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            c, a = write_case(root)
            values = w4.run(root, [1]*3, selection='2,1', batch=3)
            for name, kernel in [('W', a), ('V', np.eye(3))]:
                np.testing.assert_allclose(values[name], direct(c[::-1], kernel), atol=2.e-13, rtol=0)
            self.assertTrue(values['sufficient_fft_grid'])
            self.assertLess(values['overlap_error'], 1.e-14)
            with self.assertRaisesRegex(ValueError, 'product FFT'):
                w4.run(root, [1]*3, grid=[3, 1, 1])
            (root/'dir-eps/dat.wgrid').write_text('1\n0.1 0\n')
            with self.assertRaisesRegex(ValueError, 'static'):
                w4.run(root, [1]*3)

    def test_star_boundary_and_fractional_translation(self):
        ops = np.array([[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
                        [0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0]])
        points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, -1, 0]]) / 3.
        groups = w4.expand(points, np.array([3, 3, 1]), ops, np.eye(3))
        self.assertEqual(list(map(len, groups)), [1, 4, 2, 2])
        g = np.array([[2, 1, 0], [0, 2, 0]])
        matrix = np.array([[.7, .3j], [.1, .6]])
        rho = np.array([[.4, .2j], [1.+.5j, .7j]])
        for member in groups[1][2:]:
            phase = member.phase(g, 3)
            product = (rho*phase) @ (matrix if member.reversal == 1 else matrix.T)
            physical = member.reversal * (g @ member.rotation.T)
            # Direct two-index phase from make_eps of the pair program.
            delta = physical[:, None, 0] - physical[None, :, 0]
            direct_phase = np.exp(-2j*np.pi * member.reversal * delta / 3)
            rotated = (matrix if member.reversal == 1 else matrix.T) * direct_phase
            np.testing.assert_allclose(product @ (rho*phase).conj().T,
                                       rho @ rotated @ rho.conj().T, atol=1.e-14, rtol=0)
            np.testing.assert_array_equal(member.phase(g, 2), [-1, 1])
        edge = w4.expand(np.array([[0., 0, 0], [-.5, 0, 0]]), np.array([2, 1, 1]), ops[:1], np.eye(3))
        np.testing.assert_array_equal(edge[1][0].k, [1, 0, 0])
        np.testing.assert_array_equal(edge[1][0].positive(g), g-[1, 0, 0])

    def test_continuations_split_element(self):
        data = np.array([1.+2j, 3.-4j], dtype='<c16')
        raw = data.tobytes()
        split = struct.pack('<i', -19) + raw[:19] + struct.pack('<ii', 19, 13)
        split += raw[19:] + struct.pack('<i', -13)
        np.testing.assert_array_equal(np.concatenate(list(w4.chunks(io.BytesIO(split), 2))), data)
        for broken in (split[:-1], split[:-4] + struct.pack('<i', 13), record(raw[:16])):
            with self.assertRaises(ValueError):
                list(w4.chunks(io.BytesIO(broken), 2))

    def test_streamed_complex_orbitals(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            c, a = write_case(root)
            contents = sorted(root.iterdir())
            for batch in (1, 2, 4):
                for stream in (False, True):
                    values = w4.run(root, [1]*3, selection='2,1', batch=batch, stream=stream,
                                    scratch=root, triangular=not stream)
                    self.assertTrue(values['triangular_products'])
                    self.assertEqual(values['streamed_orbitals'], stream)
                    self.assertLess(values['overlap_error'], 1.e-14)
                    for name, kernel in [('W', a), ('V', np.eye(3))]:
                        np.testing.assert_allclose(values[name], direct(c[::-1], kernel),
                                                   rtol=0., atol=2.e-13)
                    self.assertEqual(sorted(root.iterdir()), contents)

    def test_all_ordered_products(self):
        # Mixed even/odd extents with Nyquist entries and a one-sided request.
        # Neither the orbital products nor the requested samples are real.
        rng = np.random.default_rng(216)
        shape = (5, 6, 8)
        size = np.prod(shape)
        n = 5
        raw = rng.normal(size=(size, n)) + 1j*rng.normal(size=(size, n))
        f = np.linalg.qr(raw)[0].T*np.sqrt(size)
        order = np.array([4, 0, 10, 17, 24, 28, 121, 57, 198, 238])
        scale = np.arange(1, len(order)+1)/10.
        scale[1] = 0.
        np.testing.assert_array_equal(w4.opposite(w4.opposite(order, shape), shape), order)
        self.assertIn(24, w4.opposite(order, shape))
        expected = np.empty((n*n, len(order)), dtype=w4.Z)
        w4.charge_products(expected, f, shape, order, scale, 4, np)
        for batch in (1, 3, 10):
            actual = np.full_like(expected, np.nan)
            w4.triangular_products(actual, f, shape, order, scale, batch, np)
            np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-14)

    def test_streamed_stars(self):
        # Nonzero mesh indices, permuted G vectors and a reversed member.
        rng = np.random.default_rng(815)
        mesh = np.array([3, 1, 1])
        shape = (21, 5, 6)
        g = np.array([[-2, 0, 0], [-1, 1, 0], [0, 0, 0], [1, 0, -1]])
        zeros = np.zeros(3, dtype=int)
        members = [w4.Member(np.array([s, 0, 0]), np.diag([1, -1, 1]), -1 if s < 0 else 1,
                             zeros, zeros) for s in (0, 1, -1)]
        stars = [w4.Star(zeros, group, g, np.ones(4), np.arange(4), [])
                 for group in (members[:1], members[1:])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'dat.wan'
            with path.open('wb') as out:
                out.write(record(struct.pack('<i', 4)))
                for _ in members:
                    data = rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4))
                    out.write(record(np.linalg.qr(data)[0].astype(w4.Z).tobytes()))
            a, order = w4.orbitals(path, stars, mesh, shape, '4,1-2', np)
            with tempfile.TemporaryFile(dir=tmp) as stream:
                b, other = w4.orbitals(path, stars, mesh, shape, '4,1-2', np,
                                       stream=stream, scratch=tmp)
                self.assertIsInstance(b, np.memmap)
                np.testing.assert_array_equal(order, other)
                np.testing.assert_allclose(a, b, atol=1.e-14, rtol=0.)
                np.testing.assert_allclose(b@b.conj().T/b.shape[1], np.eye(3), atol=1.e-14, rtol=0.)
                del b

    def test_partial_columns(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            c, a = write_case(root)
            for width in (1, 2, 3, 10):
                values = w4.run(root, [1]*3, selection='2,1', batch=2, stream=True,
                                scratch=root, dielectric_columns=width)
                self.assertEqual(values['dielectric_columns'], width)
                np.testing.assert_allclose(values['W'], direct(c[::-1], a), atol=2.e-13, rtol=0.)
            with self.assertRaises(ValueError):
                w4.run(root, [1]*3, dielectric_columns=-1)

    def test_split_panels(self):
        # The three input records need not share continuation boundaries.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, a = write_case(root)
            stars, _, _ = w4.geometry(root, np.ones(3, dtype=int))
            star, = stars
            for i, cut in enumerate((2, 49, 143)):
                path = star.blocks[i]
                payload = path.read_bytes()[4:-4]
                stream = (struct.pack('<i', -cut) + payload[:cut]
                          + struct.pack('<ii', cut, len(payload)-cut)
                          + payload[cut:] + struct.pack('<i', cut-len(payload)))
                path.write_bytes(stream)
            for width in (1, 2, 3, 30):
                panels = list(w4.inverse_panels(star, width, np))
                self.assertEqual([start for start, _ in panels], list(range(0, 3, width)))
                np.testing.assert_allclose(np.hstack([p for _, p in panels]), a,
                                           atol=1.e-15, rtol=0.)
            for bad in (stream+b'x', stream[:-1], stream[:-4]+struct.pack('<i', 1)):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    list(w4.inverse_panels(star, 1, np))
                with self.assertRaises(ValueError):
                    w4.inverse(star, np)

    def test_panel_contraction(self):
        # Complex, nonsymmetric inverse. A reversed arm uses the transpose,
        # not the adjoint. The nontrivial translation has denominator 3.
        rng = np.random.default_rng(596)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            write_case(root)
            stars, _, volume = w4.geometry(root, np.ones(3, dtype=int))
            g = rng.integers(-4, 5, size=(11, 3))
            keep = np.array([0, 1, 3, 4, 5, 6, 9])
            q = np.array([1, 0, 0])
            group = [w4.Member(q*s, np.diag([1, -1, 1]), s, -q, np.array([1, 1, 0]))
                     for s in (1, -1)]
            a = rng.normal(size=(7, 7))+1j*rng.normal(size=(7, 7))
            file = root/'inverse'
            file.write_bytes(record(a.astype(w4.Z).tobytes(order='F')))
            stars.append(w4.Star(q, group, g, np.ones(11), keep, [file]))
            rho = (rng.normal(size=(9, 25))+1j*rng.normal(size=(9, 25)))/10
            ref = w4.contract(stars, 3, volume, rho, 3, np)
            for width in (1, 2, 3, 4, 6, 7, 13):
                value = w4.contract(stars, 3, volume, rho, 3, np, dielectric_columns=width)
                for name in ('V', 'W', 'screened_head_eV'):
                    np.testing.assert_allclose(value[name], ref[name], atol=2.e-13, rtol=0.)

    def test_passive_optical(self):
        # The average is real. Using only the average in the increase
        # calculation would incorrectly bound a strictly positive change by zero.
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            c, _ = write_case(root)
            ident = np.eye(3, dtype=w4.Z)
            for i, t in enumerate((-1, 0, 1)):
                x = (.6+.3j*t)*ident
                (root/f'dir-eps/q001/dat.epsqw.{600+i}').write_bytes(record(x.tobytes(order='F')))
            values = w4.run(root, [1]*3, selection='2,1', stream=True, passivity=True)
            v = direct(c[::-1], ident)
            # Supremum per axis is .6 + (.3 t)^2/.6, then average the three.
            np.testing.assert_allclose(values['W'], .6*v, atol=2.e-13, rtol=0.)
            np.testing.assert_allclose(values['passive_correction'], -.4*v, atol=2.e-13, rtol=0.)
            np.testing.assert_allclose(values['passive_increase'], .1*v, atol=4.e-12, rtol=0.)
            self.assertAlmostEqual(values['passive_head_increase_eV'], .1*values['bare_head_eV'], 11)
            self.assertEqual(len(values['passive_margin']), 3)
            self.assertTrue(np.all(values['passive_margin'] > 0.))
            with self.assertRaisesRegex(ValueError, 'full dielectric'):
                w4.run(root, [1]*3, passivity=True, dielectric_columns=1)
            (root/'dir-eps/q001/dat.epsqw.601').write_bytes(record((-ident).tobytes()))
            with self.assertRaises(np.linalg.LinAlgError):
                w4.run(root, [1]*3, passivity=True)

    def test_tilt_removes_scalar_absorption(self):
        # If X=(1-it)h I, the tilted allowance vanishes for this t.
        # Ordinary passivity permits a nonzero increase.
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            write_case(root)
            a = (.625-.078125j)*np.eye(3, dtype=w4.Z)
            for i in range(3):
                (root/f'dir-eps/q001/dat.epsqw.{600+i}').write_bytes(record(a.tobytes(order='F')))
            ordinary = w4.run(root, [1]*3, passivity=True)
            rotated = w4.run(root, [1]*3, passivity=True, tilt=.125)
            np.testing.assert_allclose(rotated['passive_tilt'], [.125]*3, atol=0., rtol=0.)
            np.testing.assert_allclose(rotated['W'], ordinary['W'], atol=1.e-13, rtol=0.)
            self.assertGreater(abs(ordinary['passive_increase']).max(), 1.e-3)
            self.assertLess(abs(rotated['passive_increase']).max(), 1.e-23)
            self.assertLess(rotated['passive_increase_error_eV'], 1.e-10)
            for bad in (-.01, np.nan, np.inf, 1.):
                with self.assertRaisesRegex(ValueError, 'tilt'):
                    w4.run(root, [1]*3, passivity=True, tilt=bad)
            with self.assertRaisesRegex(ValueError, 'tilt'):
                w4.run(root, [1]*3, tilt=.125)

    def test_tilt_nonnormal(self):
        import passive_response as pr
        rng = np.random.default_rng(95286)
        def rnd():
            return rng.normal(size=(11, 11))+1j*rng.normal(size=(11, 11))
        def herm(a):
            return .5*(a+a.conj().T)
        def positive():
            m = rnd()
            return m@m.conj().T/11
        for t in (1.e-7, 1/128, .3127, .95):
            a = np.eye(11)+positive()+1j*positive()
            x = np.linalg.inv(a)
            c = rnd()[:, :8]
            chol = pr.factor(x, np, tilt=t)
            center, gain, ec, eg = pr.response(x, chol, c, np)
            def slack(y):
                return np.linalg.eigvalsh(gain-herm(c.conj().T@(y-x)@c))
            # The maximum under the tilted hypothesis alone can be
            # realized by a change on the boundary of that half-plane.
            d = herm((1-1j*t)**2*a)
            optimum = (1-1j*t)*np.linalg.inv(d)
            e = slack(optimum)
            self.assertGreaterEqual(e[0], -eg)
            self.assertLess(abs(e).max(), 1.e-7)
            for b in (positive(), 1j*positive(), (1-.5j*(1-t*t)/t)*positive()):
                self.assertGreaterEqual(slack(np.linalg.inv(a+b))[0], -eg)
        with self.assertRaises(np.linalg.LinAlgError):
            pr.factor((1+3j)*np.eye(2), np, tilt=.5)

    def test_passive_residuals(self):
        # The trial solve may be bad. The residual must cover the entire
        # omitted term even when the solver returns a zero vector.
        from unittest.mock import patch
        import passive_response as pr
        a = np.array([[.7-.06j, .11+.04j], [.03-.08j, .45+.02j]], complex)
        c = np.array([[1., .125j], [-.5+.2j, .375]], complex)
        chol = pr.factor(a, np)
        h = (a+a.conj().T)/2
        k = (a-a.conj().T)/(2j)
        z = k@c
        exact = z.conj().T@np.linalg.solve(h, z)
        with patch.object(np.linalg, 'solve', return_value=np.zeros_like(z)):
            _, gain, _, error = pr.response(a, chol, c, np)
            self.assertGreater(np.linalg.eigvalsh(exact-gain)[-1], 1.e-3)
            self.assertLess(np.linalg.eigvalsh(exact-gain)[-1], error)
        with patch.object(np.linalg, 'cholesky', return_value=np.eye(2, dtype=complex)):
            with self.assertRaisesRegex(ValueError, 'positive Hermitian part'):
                pr.factor(a, np)
        for bad in (a.real, np.full_like(a, np.nan), np.full_like(a, 1.e110)):
            with self.assertRaises(ValueError):
                pr.factor(bad, np)

    def test_passive_star(self):
        # Compare with explicit inverses after adding a skew-Hermitian part
        # that attains the upper limit, and after strictly passive changes.
        def herm(a):
            return .5*(a+a.conj().T)
        def pairs(t):
            return t.swapaxes(2, 3).reshape((9, 9))
        rng = np.random.default_rng(763552)
        def draw(n):
            return rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            write_case(root)
            stars, _, volume = w4.geometry(root, np.ones(3, dtype=int))
            g = rng.integers(-4, 5, size=(11, 3))
            keep = np.array([0, 1, 3, 4, 5, 6, 9])
            q = np.array([1, 0, 0])
            group = [w4.Member(q*s, np.diag([1, -1, 1]), s, -q, np.array([1, 1, 0]))
                     for s in (1, -1)]
            stars.append(w4.Star(q, group, g, np.ones(11), keep, [root/'inverse']))
            rho = (rng.normal(size=(9, 25))+1j*rng.normal(size=(9, 25)))/10
            cases = {}
            def write(path, a):
                path.write_bytes(record(np.linalg.inv(a).astype(w4.Z).tobytes(order='F')))
            for star in stars:
                for path in star.blocks:
                    n = len(star.keep)
                    u = draw(n)
                    a = np.eye(n)+u@u.conj().T/n+.5j*herm(draw(n))
                    write(path, a)
                    cases[path] = a
            ref = w4.contract(stars, 3, volume, rho, 3, np)
            val = w4.passive_contract(stars, 3, volume, rho, 3, np)
            np.testing.assert_allclose(val['W'], ref['W'], rtol=0., atol=1.e-13)
            for label in ('center', 'increase'):
                self.assertTrue(0. < val['passive_'+label+'_error_eV'] < 1.e-8)
            estimate = pairs(val['passive_increase'])
            self.assertLess(np.max(abs(estimate-estimate.conj().T)), 1.e-13)
            for t in (0., .0001, .1, 1., 10.):
                for path, a in cases.items():
                    u = draw(len(a))
                    write(path, herm(a) + t*(u@u.conj().T+1j*herm(draw(len(a)))))
                new = w4.contract(stars, 3, volume, rho, 3, np)
                diff = estimate-herm(pairs(new['W']-ref['W']))
                self.assertGreater(np.linalg.eigvalsh(diff)[0], -val['passive_increase_error_eV'])
                if t == 0.:
                    self.assertLess(np.linalg.norm(diff), 1.e-9)

    def test_selection(self):
        np.testing.assert_array_equal(w4.select('3-4,1', 4), [2, 3, 0])
        for bad in ['0', '5', '3-2', '1-3,3']:
            with self.assertRaises(ValueError):
                w4.select(bad, 4)


if __name__ == '__main__':
    unittest.main()
