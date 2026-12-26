# Static four-index interactions on a GPU

`calc_w4_gpu.py` computes the **origin-cell** bare and screened tensors
of a completed RESPACK calculation. It reads `dir-wfn`, `dir-wan` and
`dir-eps` directly. It runs on one GPU with NumPy and CuPy, separately
from `calc_chiqw`. It needs no Wannier90 files and no material-specific
parameters in its source. Use `--cpu` for the same algorithm with NumPy
on a small system.

## Example

From the checkout, run the following for a calculation on a full
$3\times3\times3$ Gamma-centered mesh. Use the actual dimensions
of your mesh and an existing scratch directory with sufficient space.

```bash
python3 util/calc_w4_gpu.py /path/to/run local.npz \
    --mesh 3 3 3 --orbitals 1-4,9 --scratch /path/to/scratch
```

CMake also installs the executable script in `bin`. The optional
`--orbitals` argument takes 1-based Wannier labels and preserves their
order on **all four legs**. Omitting it selects all orbitals. This
selection has no effect on the bands or polarization excluded by cRPA.
The output path must be new.

```python
import numpy as np
with np.load("local.npz", allow_pickle=False) as data:
    print(data["orbitals"], data["unit"])
    print("screened onsite", data["W"][0, 0, 0, 0])
    print("bare direct", data["V"][0, 0, 1, 1])
    print("screened exchange", data["W"][0, 1, 1, 0])
    print("overlap error", data["overlap_error"])
```

`V[i,j,k,l]` and `W[i,j,k,l]` are complex arrays in eV with the
index order used by `calc_w4`. The archive retains complex values.
It also records the 1-based orbital labels, mesh, FFT grid, head
contributions and the result of the product-grid test.

## Scope and cost

* Use a Gamma-centered, commensurate mesh and scalar Wannier functions
  in RESPACK's full-zone order. Inputs are little-endian gfortran
  sequential records with 4-byte markers and complex double precision
  payloads. Continuation subrecords can split a complex value.
* Provide the three Gamma directions and one dielectric record for
  every other irreducible point, with one frequency at zero. The
  dielectric sphere must fit within the wavefunction sphere. This
  calculation covers $R=0$ only. The utility checks ordering, counts,
  reciprocal stars, the overlap and record sizes. It cannot establish
  whether files copied from separate runs describe the same basis.
* For $n$ selected functions, $D$ spatial supercell grid sites and a
  total of $P$ full-zone reciprocal indices, budget $16nD$ bytes for
  resident orbitals plus FFT workspace and $16n^2P$ bytes on scratch.
  By default a dielectric star needs one complex double precision matrix
  and the products for one member at a time. Temporary scratch is
  removed on normal exit. `--batch` sets the number of orbital pairs
  per forward FFT batch. The default is one.
* The default primitive grid is chosen conservatively from the actual
  reciprocal support. For each axis require more than three times
  the maximum absolute supercell wave index in grid samples. This
  prevents an index difference of two wave functions and a bare
  Coulomb field from wrapping through a grid period. An explicit
  `--grid NX NY NZ` gives primitive-cell dimensions. Smaller product
  grids require `--allow-aliasing` for controlled comparisons. Grids
  that alias individual wave functions are rejected in all modes.

## Larger meshes

For grids that exceed device memory when storing all orbitals, add
`--stream-orbitals --batch 1` and choose a large local scratch directory.
Only a few grids need to fit on the GPU at once, independently of the
orbital count. The code first groups the reciprocal coefficients by
orbital, then scatters and transforms each orbital into a memory-mapped
file. The product step keeps one left orbital and transfers the right
orbitals in batches. The dielectric contraction follows after the orbital
file is closed. Budget roughly $16(nD+n^2P)$ bytes of scratch, including
the density file. The operating system may cache these files in host
memory. The principal GPU allocations are the active grids, FFT
workspace, index and sampling tables and, in the final step, one
dielectric block with its density panels. For example, 21 complex
double orbitals on a $7^3$ mesh with an $84^3$ primitive grid require
about 63.6 GiB together, or about 3.03 GiB per grid.

Streaming implies `--triangular`, which is also available on its own
with resident orbitals. This reduces the number of forward FFTs from
$n^2$ to $n(n+1)/2$. For the product $a_{ij}=\overline{w_i}w_j$,

$$
 \widehat{a}_{ji}(k)=\overline{\widehat{a}_{ij}(-k)}.
$$

For each $i<j$, sample the same transform at both signs of the
reciprocal index and conjugate the second sample. The sign reversal
operates on each of the three grid coordinates modulo its own length.
This works for complex orbitals, even Nyquist planes and nonsymmetric
sets of requested samples. Both ordered densities are written in the
usual order. The complete tensor remains available.

## Streaming a large dielectric matrix

If a single dielectric matrix dominates memory, use
`--dielectric-columns 1024`. This option is independent of
`--stream-orbitals`. The two options can be combined.

```bash
python3 util/calc_w4_gpu.py /path/to/run local-panels.npz \
    --mesh 3 3 3 --orbitals 1-21 --scratch /path/to/scratch \
    --stream-orbitals --dielectric-columns 1024
```

A width of zero keeps the full matrix method. For a positive width,
read all three Gamma records in step and average the corresponding
columns. The record boundaries may differ between directions.
Every input file is read once. If $A=\epsilon^{-1}-I$ and $D$
contains the phase-corrected product densities, the contribution is

$$
 D A D^\dagger=\sum_C (D A_{:,C})D_{:,C}^\dagger .
$$

For a reversed member conjugate $D$ before this operation and
transpose the result. This yields $D A^T D^\dagger$, including
when $A$ has an absorptive part. The head is taken from the panel
containing $G=0$ before subtracting the identity.

With $p$ reciprocal vectors inside the dielectric sphere and $c$
columns, the panel uses $16pc$ bytes in place of $16p^2$. The
method keeps the screened density legs of **all** $s$ members of
one star together, using $16sn^2p$ bytes with $n$ selected Wannier
functions. It also needs the bare density of one member at a time,
the panel products and the interaction tensors. For many selected
orbitals the full matrix algorithm may use less memory. Check with
a smaller case first. The archive records the requested width as
`dielectric_columns`.

## Conventions and verification

The supercell Fourier index for a Bloch coefficient is $mG+mq$
componentwise for mesh $m$. Reversal negates the sorted positive
reciprocal list. The code samples the Fourier transform of
$\overline{w_i}w_j$ at $-(q+G)$, and checks its zero components
against the identity before applying the Coulomb factors.

For the bare interaction, accumulate the Gram matrix of the densities
divided by $|q+G|$ over all retained plane waves. For each dielectric
star, apply the correction $\epsilon^{-1}-I$ inside its shell.
Averaging the three Gamma inverses and treating the head separately
uses the convention of `calc_w4`. The normalization is $4\pi/(\Omega
N_q)$ with the energy conversion in `src/calc_w4/config.h`.

For symmetry operation $(R,p/\mathrm{nnp})$ the two density legs
receive conjugate phases. The left phase is
$\exp(-2\pi i G_{\rm pos}\cdot p/\mathrm{nnp})$ with $G_{\rm pos}$
after rotation and reciprocal rewind, before sign reversal.
A reversed star uses the transpose of the dielectric block.
This follows `src/calc_int/calc_int_sub.F`. In the parent version
of `src/calc_w4/calc_intW4_sub.F`, `make_eps` omits the divisor
`nnp`. For nonsymmorphic structures that routine can disagree with
the pair program and this utility. The legacy executable remains
available unchanged.

Run `python3 local-tools/test_w4_gpu.py` without any input data or
GPU. The tests compare every tensor entry of a synthetic system with
a direct reciprocal sum, and check translation phases, time reversal,
reciprocal rewinds, subrecord handling, the grid guard and the
orbital order. They also compare both streamed and triangular products
with direct ordered FFTs on complex data and exercise incomplete panels,
different continuation boundaries and reversed stars in the contraction.

Added 26 December 2026 on `gpu-screening` under GPLv3. The utility
and its NumPy tests are in `util/calc_w4_gpu.py` and
`local-tools/test_w4_gpu.py`.
