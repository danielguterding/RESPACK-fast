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
