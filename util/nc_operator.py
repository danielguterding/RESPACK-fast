# SPDX-License-Identifier: GPL-3.0-only
"""Fixed scalar Quantum ESPRESSO plane-wave Hamiltonian in Rydberg."""
from dataclasses import dataclass
from math import prod

import numpy as np

from calc_w4_gpu import host, require
from qe_velocity import atoms, factors, read_vector


def potential(folder, nk, cell):
    path = folder/'potential.bin'
    with path.open('rb') as f:
        require(f.read(4) == b'QEHL', 'Expected qe_nc_beta --hamiltonian')
        version, nx, ny, nz, count = map(int, read_vector(f, '<i4', 5))
        shape = (nz, ny, nx)
        require(version == 1 and count == nk and min(shape) > 0 and
                np.max(abs(read_vector(f, '<f8', 9).reshape(3, 3)-cell)) < 1.e-10 and
                path.stat().st_size == f.tell()+8*prod(shape), 'Invalid potential dimensions or lattice')
        return read_vector(f, '<f8', prod(shape)).reshape(shape)


@dataclass
class Point:
    kinetic: np.ndarray
    fft: np.ndarray
    beta: np.ndarray
    shifted: np.ndarray
    atoms: object
    probes: np.ndarray
    actions: np.ndarray


def point(folder, k, frac, g, cell, grid, nk):
    """Match the kinetic diagonal, projector factors and four h_psi probes."""
    ng = len(g)
    a = atoms(folder/'atoms.bin', nk, cell)
    data, _ = factors(folder/f'beta{k}.bin', k, frac, g, a.compact)
    require(np.isfinite(data[0]).all(), 'Nonfinite projectors')
    with (folder/f'action{k}.bin').open('rb') as f:
        require(tuple(read_vector(f, '<i4', 3)) == (k, ng, 4)
                and np.max(abs(read_vector(f, '<f8', 3)-frac)) < 1.e-12
                and np.array_equal(read_vector(f, '<i4', 3*ng).reshape(ng, 3), g),
                'Different QE Hamiltonian point or plane-wave order')
        t = read_vector(f, '<f8', ng)
        x = read_vector(f, '<c16', 4*ng).reshape(4, ng)
        y = read_vector(f, '<c16', 4*ng).reshape(4, ng)
        require(not f.read(1) and np.max(abs(np.linalg.norm(x, axis=1)-1)) < 1.e-10,
                'Invalid QE probe vectors')
    q = g+frac
    rec = 2*np.pi*np.linalg.inv(cell.T)
    require(np.max(abs(((q@rec)**2).sum(axis=1)-t)) < 1.e-8, 'Nonstandard kinetic operator')
    fft = np.ravel_multi_index(g.T[::-1], grid, mode='wrap')
    require(np.unique(fft).size == ng and np.max(fft) < 2**31, 'Aliased or unsupported FFT indices')
    return Point(t, fft, data[0], q, a, x, y)


class Hamiltonian:
    """Row-oriented application of T + F V F^-1 + B D B^H."""

    def __init__(self, p, local, xp, batch, single=False):
        self.xp = xp
        self.batch = batch
        self.dtype = xp.complex64 if single else xp.complex128
        real = xp.float32 if single else xp.float64
        self.indices = xp.asarray(p.fft, dtype=xp.int32)
        self.t = xp.asarray(p.kinetic, dtype=real)
        self.local = xp.asarray(local, dtype=real)
        require(batch > 0 and local.ndim == 3, 'Invalid FFT batch or potential')
        if xp is np:
            import scipy.fft as fft
        else:
            import cupyx.scipy.fft as fft
        self.fft = fft
        # Expand once per operator. Generate the phases in double precision
        # even for the optional single precision warm start.
        a = p.atoms
        self.beta = xp.empty((len(a.site), len(self.t)), dtype=self.dtype)
        compact, q = xp.asarray(p.beta), xp.asarray(p.shifted)
        for start in range(0, len(a.site), 64):
            s = slice(start, start+64)
            sites, rows = np.unique(a.site[s], return_inverse=True)
            phase = xp.exp((-2j*np.pi)*(xp.asarray(a.position[sites])@q.T))
            self.beta[s] = compact[xp.asarray(a.orbital[s])]*phase[xp.asarray(rows)]
        self.groups = [(xp.asarray(cols), xp.asarray(d, dtype=self.dtype)) for cols, d in a.groups]

    def __call__(self, x):
        xp = self.xp
        require(x.ndim == 2 and x.shape[1] == len(self.t) and x.dtype == self.dtype,
                'Wrong state shape or precision')
        # Conjugate the thin states instead of the large projector array.
        p = (x.conj()@self.beta.T).conj()
        for ids, d in self.groups:
            u = p[:, ids].transpose(1, 0, 2)
            p[:, ids] = (u@d.transpose(0, 2, 1)).transpose(1, 0, 2)
        out = p@self.beta
        for start in range(0, len(x), self.batch):
            s = slice(start, min(start+self.batch, len(x)))
            buf = xp.zeros((len(x[s]), *self.local.shape), dtype=self.dtype)
            buf.reshape(len(buf), -1)[:, self.indices] = x[s]
            buf = self.fft.ifftn(buf, axes=(1, 2, 3), overwrite_x=True)
            buf *= self.local
            buf = self.fft.fftn(buf, axes=(1, 2, 3), overwrite_x=True)
            out[s] += self.t*x[s]+buf.reshape(len(buf), -1)[:, self.indices]
            del buf
        return out

    def validate(self, p):
        y = host(self.xp, self(self.xp.asarray(p.probes, dtype=self.dtype)))
        err = np.linalg.norm(y-p.actions, axis=1)
        require(err.max() < (2.e-4 if self.dtype == self.xp.complex64 else 1.e-10),
                f'Hamiltonian disagrees with QE h_psi, residuals in Ry {err}')
        return err.tolist()
