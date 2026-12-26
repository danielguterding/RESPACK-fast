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

    def test_selection(self):
        np.testing.assert_array_equal(w4.select('3-4,1', 4), [2, 3, 0])
        for bad in ['0', '5', '3-2', '1-3,3']:
            with self.assertRaises(ValueError):
                w4.select(bad, 4)


if __name__ == '__main__':
    unittest.main()
