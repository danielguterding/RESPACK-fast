#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the shift utility against RESPACK's native clipping routine."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from test_chiqw_bands import fixture
import tetra_shift as ts


DRIVER = """
program check
  use m_tetrahedron_fast, only: ttct, ttrhdrn_mkidx
  implicit none
  integer, parameter :: limit=99
  integer :: mesh(3), n, k, j, count
  integer, allocatable :: ind(:,:)
  real(8), allocatable :: energy(:)
  real(8) :: rec(3,3), mu, volume(limit), weight(4,4,limit), occupied
  do
    read(*,*,end=10) mesh, mu
    n=product(mesh)
    allocate(ind(4,6*n),energy(n))
    read(*,*) rec, energy
    call ttrhdrn_mkidx(mesh(1),mesh(2),mesh(3),ind,rec(:,1),rec(:,2),rec(:,3))
    occupied=0.d0
    do j=1,6*n
      count=1
      volume(1)=1.d0
      weight(:,:,1)=0.d0
      do k=1,4
        weight(k,k,1)=1.d0
      end do
      call ttct(mu,energy(ind(:,j)),-1,limit,count,weight,volume)
      occupied=occupied+sum(volume(:count))
    end do
    write(*,'(es27.17e3)') occupied/(3*n)
    deallocate(ind,energy)
  end do
10 continue
end program
"""


class TestShift(unittest.TestCase):
    def test_vertex_ties(self):
        e = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1], [0, 1, 1, 1]], dtype=float)
        np.testing.assert_array_equal(ts.occupied(e, 0.), [0.]*4)
        np.testing.assert_array_equal(ts.occupied(e, 1.), [1.]*4)
        np.testing.assert_allclose(ts.occupied(e, .5), [1., .5, .875, .125])
        with self.assertRaises(ValueError):
            ts.occupied(e[:, ::-1], 0.)

    def test_gap_and_flat_band(self):
        e = np.array([[0., 1., 2.], [.2, 1., 2.1]])
        index = np.array([0, 1]).reshape(1, 2, 1)
        self.assertEqual(ts.solve(e, index, np.eye(3), .5, 2)['shift_ef_eV'], 0.)
        case = ts.solve(e, index, np.eye(3), -.5, 2)
        self.assertEqual(case['method'], 'gap')
        self.assertAlmostEqual(case['balanced']['mu_Ha'], .6, places=14)
        with self.assertRaisesRegex(ValueError, 'flat band'):
            ts.solve(e, index, np.eye(3), .5, 3)
        with self.assertRaisesRegex(ValueError, 'empty band'):
            ts.solve(e, index, np.eye(3), .5, 5)
        with self.assertRaises(ValueError):
            ts.solve(e[:, ::-1], index, np.eye(3), .5, 2)

    def test_irreducible_cli(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)/'model'
            fixture(folder, 8, False)
            report = Path(work)/'shift.json'
            out = subprocess.run([sys.executable, ts.__file__, folder, '--mesh', '3', '3', '3',
                                  '--electrons', '7', '--shift-only', '--report', report],
                                 capture_output=True, text=True, check=True)
            data = json.loads(report.read_text())
            self.assertEqual(data, ts.run(folder, [3, 3, 3], 7))
            self.assertEqual(data['shift_ef_eV'], float(out.stdout))
            self.assertIn('tied diagonals', out.stderr)
            self.assertEqual(len(data['other_near_tie_counts']), 3)
            self.assertAlmostEqual(data['balanced']['count'], 7., places=12)
            self.assertEqual(data['diagonal_index'], 1)
            before = ts.run(folder, [3, 3, 3], data['supplied']['count'])
            self.assertEqual(before['shift_ef_eV'], 0.)
            self.assertLess(float(out.stdout), 0.)
            with self.assertRaises(ValueError):
                ts.run(folder, [3, 3, 5], 7)
            (folder/'dir-wfn/dat.wfn').write_bytes(b'wrong format')
            with self.assertRaisesRegex(ValueError, 'scalar'):
                ts.run(folder, [3, 3, 3], 7)

    @unittest.skipUnless(shutil.which('gfortran'), 'gfortran required for the native comparison')
    def test_fortran(self):
        rng = np.random.default_rng(103)
        expected, lines = [], []
        for grid in ((2, 3, 1), (3, 3, 3), (2, 4, 5)):
            n = int(np.prod(grid))
            energy = np.sort(rng.normal(size=(n, 6)), axis=1)
            energy[:, -1] += 5.
            index = np.arange(n).reshape(grid, order='F')
            for j in range(6):
                rec = np.eye(3) if j == 0 else np.eye(3)+.12*rng.normal(size=(3, 3))
                result = ts.solve(energy, index, rec, -.08, 4.7)
                for key in ('supplied', 'balanced'):
                    item = result[key]
                    for band, total in item['partial_bands'].items():
                        lines.append(' '.join(map(str, (*grid, item['mu_Ha']))))
                        lines.append(' '.join(map(str, map(float, [*rec.flat, *energy[:, int(band)-1]]))))
                        expected.append(total)
        root = Path(__file__).resolve().parents[1]/'src/chiqw'
        src = (root/'m_tetrahedron_fast.F').read_text()
        marker = '      public :: ttrhdrn_mkidx'
        self.assertEqual(src.count(marker), 1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path/'module.F').write_text(src.replace(marker, marker+'\n      public :: ttct'))
            (path/'check.f90').write_text(DRIVER)
            subprocess.run(['gfortran', '-ffixed-line-length-none', '-fcheck=all', '-O2',
                            root/'static_gap.f90', root/'m_tetrahedron_soa.f90',
                            'module.F', 'check.f90', '-o', 'check'], cwd=path, check=True)
            run = subprocess.run(['./check'], cwd=path, input='\n'.join(lines)+'\n',
                                 text=True, capture_output=True, timeout=30, check=True)
        measured = np.fromstring(run.stdout, sep=' ')
        np.testing.assert_allclose(measured, expected, atol=1.e-13, rtol=0.)
        print(len(expected), 'native occupation tests, maximum error', max(abs(measured-expected)))


if __name__ == '__main__':
    unittest.main()
