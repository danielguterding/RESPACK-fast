#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Static dielectric reduction checks using independent small CPU solves."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from test_w4_gpu import w4, write_case
import reduce_eps_gpu as schur


class TestReduction(unittest.TestCase):
    def test_two_steps_nonhermitian(self):
        rng = np.random.default_rng(132)
        z = rng.normal(size=(2, 11, 11))
        a = 12*np.eye(11) + z[0] + 1j*z[1]
        m = np.linalg.inv(a)
        keep = np.arange(len(m)) % 3 != 1
        child, info = schur.reduce_block(m, keep)
        expected = np.linalg.inv(a[np.ix_(keep, keep)])
        np.testing.assert_allclose(child, expected, rtol=0., atol=1.e-14)
        self.assertGreater(abs(m[np.ix_(keep, keep)]-child).max(), 1.e-5)
        self.assertLess(info['residual_F'], 1.e-14)
        mask = np.arange(len(child)) % 2 == 0
        grandchild, _ = schur.reduce_block(child, mask)
        keep[keep] = mask
        np.testing.assert_allclose(grandchild, np.linalg.inv(a[np.ix_(keep, keep)]),
                                   rtol=0., atol=1.e-14)
        same, info = schur.reduce_block(m, np.ones(len(m), bool))
        np.testing.assert_array_equal(same, m)
        self.assertEqual(info['before'], info['after'])

    def test_gamma_separated_and_tensor_readable(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            write_case(root)
            values = []
            for axis in range(3):
                # Different off-diagonal entries make averaging before the solve wrong.
                a = np.eye(3, dtype=complex)*(2+axis)
                a[0, 1] = axis+1j
                a[1, 0] = 1.-axis*.2
                path = root/'dir-eps/q001'/f'dat.epsqw.{600+axis}'
                path.unlink()
                schur.write_matrix(path, np.linalg.inv(a), limit=17)
                values.append(1./a[1, 1])
            out = root/'cuts'
            report = schur.run(root, out, [1]*3, [.9, .8])
            self.assertEqual(json.loads((out/'reduction.json').read_text()), report)
            self.assertEqual(len(report['blocks']), 3)
            for block, expected in zip(report['blocks'], values):
                for info in block['steps']:
                    path = out/('e'+str(info['cutoff_Ry']))/'dir-eps'/block['path']
                    self.assertEqual(info['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
                    with path.open('rb') as f:
                        value, = np.concatenate(list(w4.chunks(f, 1)))
                        self.assertFalse(f.read(1))
                    self.assertAlmostEqual(value, expected, places=14)
            result = w4.run(out/'e0.8', [1]*3)
            self.assertAlmostEqual(result['screened_head_eV']/result['bare_head_eV'],
                                   float(np.mean(values).real), places=14)
            with self.assertRaises(FileExistsError):
                schur.run(root, out, [1]*3, [.9])

    def test_stream_unsorted_low_indices(self):
        rng = np.random.default_rng(576)
        n = 23
        a = 9*np.eye(n)+rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'inverse'
            schur.write_matrix(path, np.linalg.inv(a), limit=39)
            star = w4.Star(None, [], None, None, np.arange(n), [path])
            for i, size in enumerate((n, 18, 12, 4, 1)):
                keep = np.zeros(n, bool)
                keep[rng.choice(n, size, replace=False)] = True
                exact = np.linalg.inv(a[np.ix_(keep, keep)])
                for width in (1, 2, 5, 23, 39):
                    target = root/f'child{i}_{width}'
                    digest, info = schur.reduce_panels(star, target, keep, width, limit=17)
                    self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), digest)
                    child = w4.inverse(w4.Star(None, [], None, None, np.flatnonzero(keep), [target]), np)
                    np.testing.assert_allclose(child, exact, rtol=0., atol=3.e-15)
                    self.assertLess(info['residual_F'], 1.e-14)
                    self.assertEqual(info['after'], size)

    def test_stream_gamma_and_next_step(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            write_case(root)
            a = schur.run(root, root/'full', [1]*3, [.91, .88])
            b = schur.run(root, root/'panel', [1]*3, [.91, .88], columns=1)
            self.assertEqual(b.pop('dielectric_columns'), 1)
            self.assertEqual(a, b)
            for cut in ('e0.91', 'e0.88'):
                p = w4.run(root/'panel'/cut, [1]*3)
                f = w4.run(root/'full'/cut, [1]*3)
                self.assertEqual(p['screened_head_eV'], f['screened_head_eV'])
            with self.assertRaises(ValueError):
                schur.run(root, root/'bad', [1]*3, [.88], columns=-3)

    def test_stream_fails_closed(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            write_case(root)
            orig = schur.selected
            def changing(star, mask, width, digest):
                for block in orig(star, mask, width, digest):
                    yield block
                if mask.sum() == 1:
                    digest.update(b'unstable input')
            with patch.object(schur, 'selected', changing):
                with self.assertRaisesRegex(ValueError, 'changed between passes'):
                    schur.run(root, root/'changed', [1]*3, [.9], columns=2)
            self.assertFalse((root/'changed'/'reduction.json').exists())
            with patch('scipy.linalg.lu_solve', side_effect=lambda _, c, **k: c*0+1.):
                with self.assertRaisesRegex(ValueError, 'Unreliable Schur'):
                    schur.run(root, root/'error', [1]*3, [.9], columns=2)
            self.assertFalse((root/'error'/'reduction.json').exists())
            path = root/'singular'
            schur.write_matrix(path, np.array([[0, 1], [1, 0]], dtype=complex))
            star = w4.Star(None, [], None, None, np.arange(2), [path])
            with self.assertRaisesRegex(ValueError, 'discarded block'):
                schur.reduce_panels(star, root/'failed', [False, True], 1)
            with self.assertRaisesRegex(ValueError, 'Incomplete matrix output'):
                schur.write_panels(root/'short', 3, [np.ones((3, 2), dtype=complex)])
            with self.assertRaisesRegex(ValueError, 'Invalid output panel'):
                schur.write_panels(root/'long', 3, [np.ones((3, 4), dtype=complex)])

    def test_split_record(self):
        rng = np.random.default_rng(212)
        a = rng.normal(size=(7, 7)) + 1j*rng.normal(size=(7, 7))
        with tempfile.TemporaryDirectory() as tmp:
            for n in (1, 7, 16, 17, 29, 1000):
                path = Path(tmp)/str(n)
                sha = schur.write_matrix(path, a, limit=n)
                self.assertEqual(sha, hashlib.sha256(path.read_bytes()).hexdigest())
                with path.open('rb') as f:
                    data = np.concatenate(list(w4.chunks(f, a.size)))
                    np.testing.assert_array_equal(data.reshape(a.shape, order='F'), a)
                    self.assertFalse(f.read(1))

    def test_reject_invalid(self):
        a = np.array([[0, 1], [1, 0]], dtype=complex)
        with self.assertRaises(np.linalg.LinAlgError):
            schur.reduce_block(a, [False, True])
        for bad in ([False, False], [True], [0, 1]):
            with self.assertRaises(ValueError):
                schur.reduce_block(a, bad)
        a[0, 0] = np.nan
        with self.assertRaises(ValueError):
            schur.reduce_block(a, [True, True])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_case(root)
            for cuts in ([], [0.], [1.05], [1.], [.7, .8], [.8, .8], [np.nan]):
                with self.assertRaises(ValueError):
                    schur.run(root, root/'invalid', [1]*3, cuts)
            self.assertFalse((root/'invalid').exists())


if __name__ == '__main__':
    unittest.main()
