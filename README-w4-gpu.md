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

## Can more bands undo a decrease?

Use `--passivity` for an upper bound on **any increase** in the real
self-interaction of a charge. This includes a single orbital, a
difference of densities and coherent sums of orbital products. Keep
the dielectric sphere, density fields, occupations, exclusions, mesh
and all previously included transition weights fixed. The added
dielectric response must have a positive semidefinite Hermitian part.
The test gives no small bound on a possible further decrease.

```bash
python3 util/calc_w4_gpu.py run local-limit.npz --mesh 3 3 3 \
    --orbitals 1-4 --passivity
```

Read the tensor as a matrix with row $(i,j)$ and column $(l,k)$.
For example, the following limits the increase in the self-interaction
of the normalized difference of the first two densities.

```python
import numpy as np
with np.load("local-limit.npz", allow_pickle=False) as d:
    n = len(d["orbitals"])
    v = np.zeros((n, n))
    v[0, 0], v[1, 1] = 1/np.sqrt(2), -1/np.sqrt(2)
    c = v.ravel()
    def form(t):
        m = t.swapaxes(2, 3).reshape(n*n, n*n)
        return np.vdot(c, m @ c).real
    gain = form(d["passive_increase"])
    print("upper increase in eV", gain + d["passive_increase_error_eV"]*np.vdot(c, c).real)
```

The same bound works for every complex coordinate vector $c$ with
this matrix convention. It bounds quadratic forms. It gives no
monotonicity rule for individual off-diagonal entries. Use
`passive_correction` to evaluate the finite correction to the bare
interaction. Allow an extra `passive_center_error_eV` times $\|c\|^2$
when using that correction as the starting point. The returned `V`
and `W` use the ordinary tensor conventions. The two error scalars
cover the dielectric contractions on the supplied data. Computing a
new scalar quadratic form also involves rounding.

This mode needs full matrices. Allow space for the inverse, its
Hermitian part, the Cholesky factor, a copy of the adjoint, solver
workspace and the products of one star. The calculation works with
`--stream-orbitals` and `--triangular`. It rejects `--dielectric-columns`,
more than 256 orbitals, dielectric blocks above order 65536, more
than one million terms or failure to establish a positive margin.
A failure can occur for a positive but ill-conditioned matrix.

### Exact limit for a passive addition

Write $\mathcal H(A)=(A+A^\dagger)/2$, $X=\epsilon^{-1}=H+iK$,
$H=\mathcal H(X)\succ0$ and $K=K^\dagger$. For
$\mathcal H(B)\succeq 0$ in the **dielectric** matrix, put
$Y=(X^{-1}+B)^{-1}$. Then
$$
 0\prec\mathcal H(Y)
 \preceq \mathcal H(X^{-1}+B)^{-1}
 \preceq \mathcal H(X^{-1})^{-1}
 = H + K H^{-1}K.
$$
Indeed, $\mathcal H(X^{-1})=X^{-\dagger}HX^{-1}$. Invert
and multiply out to obtain the last identity. Applying the same
identity to $Y$ proves the first inequality from above. Equality
at the upper end is possible for $B=\mathcal H(X^{-1})-X^{-1}$.
Such a purely anti-Hermitian change need not be available from
physical transitions. For an added sum of outer products with
nonnegative real parts of the weights the required sign follows
term by term. Verify that sign for the integration method and
occupation rule in use. Recomputing a different low-energy
spectrum can invalidate the premise.

For the product columns $C$ in one dielectric frame the increase
is thus bounded by $Z^\dagger H^{-1}Z$ for $Z=KC$. Keep the
three Gamma inverses separate through this step. Opposite
anti-Hermitian parts can cancel in the average of the inverses while
each direction permits an increase. The spherical head uses a
single unit vector at $G=0$ and its result multiplies the squared
trace of the orbital coefficients. Positive weights, transposition
for reversed stars and the sum over directions preserve matrix order.

### Checking the contractions

The [calculation](util/passive_response.py) finds a triangular
factor $L$ and checks $H\succeq LL^\dagger+dI$ with $d>0$.
For any trial $S$ and $R=Z-LS$,
$$
 Z^\dagger H^{-1}Z\preceq S^\dagger S+R^\dagger R/d.
$$
The block matrix with diagonal blocks $H$ and the right side,
and upper right block $Z$, is positive semidefinite. Subtract the
Gram matrix of the stacked blocks $(L,S^\dagger)$ to see this.
Take a triangular solve as a trial. The code returns the Hermitian
part of its computed Gram matrix, with a separate allowance
including $\|R\|_F^2/d$. Even a poor solve is assessed by its
fresh residual. The positive shift can make the bound slightly
larger than the exact limit.

For each inverse of order $p$, set $u=2^{-53}$ and $\gamma=32pu$.
Norm symbols in the following estimates denote Frobenius norms.
Use the saved `passive_shift` $\sigma$ to form the trial factor of
$H-\sigma I$. Subtract from $\sigma$ the measured norm of
$H-\sigma I-LL^\dagger$ and an allowance
$\gamma(\|L\|^2+\|X\|+\sqrt p\,\sigma)$ to obtain a lower margin.
The code reduces it further and saves it in `passive_margin`.
The residual allowance is $\gamma(\|X\|\|C\|+\|L\|\|S\|)$.
For the Gram matrix and $C^\dagger(X-I)C$ use respectively
$\gamma\|S\|^2$ and $\gamma(\|X\|+1)\|C\|^2$.

These arithmetic estimates assume ordinary binary64 operations,
rounding to nearest, classical complex dot products and no overflow.
For a real component there are $2p$ products and at most $2p$
additions along a summation path. Bounding the two components by
the sum of product magnitudes gives a normwise coefficient below
$8pu$ for one matrix product. The stated $\gamma$ covers two
products and the elementary sums and differences. The code
inflates measured norms and absolute error estimates by $1.0001$
and adds $10^{-130}$, with magnitudes limited by range checks.
Each norm tile contains at most $512\cdot65536$ entries, so even
sequential summation of squares accumulates a relative error below
$10^{-7}$ in the normal range. The tiny absolute guard covers
underflow. For $m$ terms allow $32(m+1)u$ times the sum of weighted
matrix norms for scaling and accumulation. The trace form contributes
the extra factor $n$ since $|\mathrm{tr}\,v|^2\le n\|v\|_F^2$.

The inputs here are the actual complex inverse matrices,
phase-corrected product columns and positive floating-point weights.
These checks do not enclose errors in those inputs, basis truncation,
the FFT, the bare tensor or the underlying band calculation. The
[unit tests](local-tools/test_w4_gpu.py) include a corrupted factor,
an intentionally useless solve, opposite optical absorption,
complex phases and time reversal. The
[full chain test](local-tools/test_screening_chain.py) compares with
independent dense inversions and direct reciprocal sums at the
attainable maximum.

### Using the sign of the absorptive response

An upper bound under passivity alone permits a purely imaginary
change of either sign. More information about the sign can reduce
this allowance. For example, an additional transition with positive
gap $\Delta$ and nonnegative broadening $\eta$ has a weight
$1/(\Delta-i\eta)$ in the first quadrant. If all the added terms
are nonnegative multiples of such weights times Hermitian positive
semidefinite matrices, **both** Hermitian parts
$\mathcal H(B)$ and $\mathcal K(B)=(B-B^\dagger)/(2i)$ are positive
semidefinite. The following option then applies.

```bash
python3 util/calc_w4_gpu.py run local-tilted.npz --mesh 3 3 3 \
    --orbitals 1-4 --passivity --passivity-tilt 0.0078125
```

The exact hypothesis for $0\le t<1$ is
$$
 T_t(B)=(1-t^2)\mathcal H(B)+2t\mathcal K(B)\succeq 0 .
$$
The option `--passivity-tilt` sets $t$ and `passive_tilt` records it
for each block. Zero gives ordinary passivity. For a nonzero tilt
the hypothesis differs from passivity. Check it for the sign
convention and numerical response being used. The program can
check the starting matrices, but cannot check future additions.
A small positive tilt may help when the inverse has negative
imaginary part on the charge of interest. For a scalar inverse
$h(1-it)$ with $h>0$ the tilted allowance vanishes. Different
charges can favor different tilts. When several hypotheses apply,
one may take the smallest upper bound **on the quadratic form for
each charge**. Taking entrywise minima of tensors is invalid.

To prove the bound, take $A=X^{-1}$ and define
$M=(1-t^2)H-2tK=X^\dagger T_t(A)X$. Require $M\succ0$.
With $D=T_t(A+B)\succeq T_t(A)$ and $Y=(A+B)^{-1}$,
$$
 (Y-(1-it)D^{-1})^\dagger D (Y-(1-it)D^{-1})
 =(1+t^2)\big[D^{-1}-\mathcal H(Y)\big].
$$
This follows by expansion using
$Y^\dagger D Y=(1-t^2)\mathcal H(Y)-2t\mathcal K(Y)$.
It gives
$$
 \mathcal H(Y)-H \preceq T_t(A)^{-1}-H
 = (K+tH)M^{-1}(K+tH).
$$
For the last identity apply the same square to $Y=X$, using
$M-(1-it)X^\dagger=(i-t)(K+tH)$. The largest real part under
$T_t(B)\succeq0$ alone is attained at
$Y=(1-it)T_t(A)^{-1}$. Indeed this gives $T_t(B)=0$. This
extremizer need not satisfy any further conditions imposed on $B$.

The implementation replaces $H$ by $M$ in the factor check and
$Z$ by $(K+tH)C$ in the triangular solve. It multiplies the factor
rounding coefficient and the $\|X\|\|C\|$ term of the solve allowance
by four to cover both matrix components, their weighted sum and
the rounded $1-t^2$. The chosen tilt is the actual binary64 value.
The cost remains one Cholesky factor per inverse.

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
This follows `src/calc_int/calc_int_sub.F`.

### Native four-index symmetry correction

The parent version of `src/calc_w4/calc_intW4_sub.F` omits the divisor
`nnp` in `make_eps`. It evaluates the translation phase at an integer
number of turns. This branch also corrects the native `calc_w4` program.
It computes the index and phase once per reciprocal vector and uses the
same pair of factors at every frequency. Rebuild the program and repeat
the contraction for structures whose stars use fractional translations.
The correction uses the existing dielectric and Wannier files.

```bash
cmake --build build/cpu --target calc_w4
OMP_NUM_THREADS=1 python3 local-tools/test_native_w4.py build/cpu/src/calc_w4/calc_w4
```

The test compares all 81 printed entries of each real tensor for a
three-orbital static example with complex nonsymmetric dielectric
matrices, direct and time-reversed rotations and denominators 1, 2
and 3. It deliberately matches the native FFT grid, including its
possible aliasing. This checks the symmetry transformation separately
from grid convergence. Allow for the native program's single-precision
dielectric storage and decimal output when comparing against this
utility.

Run `python3 local-tools/test_w4_gpu.py` without any input data or
GPU. The tests compare every tensor entry of a synthetic system with
a direct reciprocal sum, and check translation phases, time reversal,
reciprocal rewinds, subrecord handling, the grid guard and the
orbital order. They also compare both streamed and triangular products
with direct ordered FFTs on complex data and exercise incomplete panels,
different continuation boundaries and reversed stars in the contraction.
The [passivity option](#can-more-bands-undo-a-decrease) is tested separately
for matrix order and contraction errors.

Added 26 December 2026 on `gpu-screening` under GPLv3. The utility
and its NumPy tests are in `util/calc_w4_gpu.py` and
`local-tools/test_w4_gpu.py`.
