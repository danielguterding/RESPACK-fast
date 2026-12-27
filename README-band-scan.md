# Reuse a static cRPA band sum

Use `scan_bands.py` to test increasing empty-band cutoffs at fixed
screening parameters. It runs `calc_chiqw` once per limit, preserving
the polarizability before inversion. Later runs evaluate only the added
transitions. The script works with the CPU, CUDA and HIP builds on
`gpu-screening`. A normal invocation of `calc_chiqw` leaves checkpointing
disabled. For a conditional bound on the values between completed
points use [the two-inverse test](#bounding-every-intermediate-band-count).

For a spectrum that is too short, you can [add empty bands at fixed
QE potential](README-qe-extend.md) and continue this scan with the
checked prefix. An optional [independent level count](README-qe-count.md)
can exclude missing states below selected cuts. Both utilities require
scalar norm-conserving inputs.

For a checked [zero-broadening calculation](README-static-series.md#zero-broadening-for-frozen-bands)
set `RESPACK_STATIC_FROZEN_BANDS` and `RESPACK_STATIC_SERIES=1`
throughout the scan. Use a fresh directory for each width and
projector convention. The gap check includes the lower band prefix
even for an incremental calculation.

## Example

Start from an existing directory `model` with `dir-wfn` and `dir-wan`
and the usual input for `calc_chiqw`. Use a single static frequency,
one q group, all q and band-cRPA. For instance, for a CUDA run set
these lines in the screening namelist, adapting the cutoff to the model.

```fortran
&param_chiqw
 flg_cRPA = 1
 Num_freq_grid = 1
 Ecut_for_eps = 12
 flg_fast = 1
 flg_gpu = 1
/
```

Assume 800 bands are available at every k, with all occupied and
projected bands strictly below band 400. With two allocated GPUs and
the [CUDA build](README-gpu-screening.md), run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RESPACK_GPU_HEAD=1 RESPACK_GPU_INVERSE=1
export RESPACK_FFT_GRID=padded
python3 util/scan_bands.py model input.in scan --bands 400 600 800 \
  --program build/cuda/src/chiqw/calc_chiqw --launcher "mpirun -np 2 --bind-to none"
```

For CPU calculations set `flg_gpu=0`. Select the corresponding executable
and leave the GPU options unset. Omit `--launcher` for a single process.
CMake installs the Python scripts together. Use Python 3.9 or later
with NumPy. Keep `&param_chiqw` and any existing `N_calc_band` setting
on their own lines. The script sets the requested band limit.

Each step produces a separate run directory, here `scan/b400`,
`scan/b600` and `scan/b800`. It links the original inputs, writes a new
`input.in` and `log.chiqw`, and creates `dir-eps` and `dir-sum`. Treat
the links as read-only. Check `band-sum.json` for successful completion.
The [cutoff utility](README-reduce-eps.md) and [tensor
utility](README-w4-gpu.md) can read the usual dielectric files directly.
Each completed point is also a starting guess for the
[larger-cutoff probe](README-probe-eps.md).

To continue, use a new output directory and name a completed parent.
This works for additional bands in the same spectrum or a longer
spectrum with the **identical frozen prefix**.

```bash
python3 util/scan_bands.py larger-model input.in next --bands 1000 1200 \
  --parent scan/b800 --program build/cuda/src/chiqw/calc_chiqw \
  --launcher "mpirun -np 2 --bind-to none"
```

If you use an [external velocity table](README-velocity.md), export
the full path in `RESPACK_VELOCITY_FILE` before each invocation.
You can supply a larger table in a new file when extending the bands.
The initial-band count, k stars, rotations, and **both** the kinetic and
nonlocal elements for every earlier final band must remain byte-identical.
The driver compares all these data at each irreducible point. It also
checks the log to confirm that the executable enabled the requested
velocity and static integration settings. A new manifest stores the
file path for provenance, without making it part of the match. The
driver and program themselves must stay the same between scan steps.

## What is reusable

For fixed occupied states, projected subspace, dielectric sphere,
occupations, integration weights and broadening, the pre-inversion
response adds over virtual final states. Write $p_{ij}$ for a
transition density and $c_{ij}$ for its static weight including the
cRPA exclusion. With $B$ above all partially occupied bands and
$N>B$, in each momentum block

$$
 \chi_N=\chi_B+\sum_i\sum_{B<j\le N} c_{ij} p_{ij}p_{ij}^\dagger .
$$

Checkpoint the MPI-reduced sum in complex double precision, separately
for each of the three Gamma directions. Read and add the parent in
strips of at most 128 columns. Run the normal volume normalization,
dielectric assembly and inversion on the combined response. Neither
the inverse dielectric matrix nor the screened interactions are
additive. Different grouping and summation order can change roundoff.

The driver checks the program, template, numerical settings, k points,
lattice, reciprocal basis, Fermi level, projections, eigenvalues and
wave-function records through the parent cutoff at every k. It checks
the header, size and digest of every parent sum. The Fortran component
checks the occupation ranges, projected-band limits, q list and zero
frequency. Its internal `RESPACK_BAND_SUM=1` switch is set by the
driver. Use the driver for the input checks. Asynchronous inversion
is disabled during a scan.

The optional [transition grid check](README-gpu-screening.md#excluding-fft-aliasing-in-transition-densities)
in the example verifies that FFT wraparound cannot enter the retained
dielectric sphere. The driver replays the reported integer inequalities
and the automatic choice. Each manifest includes these values under
`transition_grid` or stores `null` for the legacy grid. Keep the same
setting throughout a scan, including Fermi-level reweighting.

## Avoiding an apparent plateau at high band counts

Check the `excitation_window` section of each `band-sum.json`.
The screening loop skips a candidate final and initial band pair
when the absolute separation of their band midpoints is **at least**
`Max_excitation_energy`. The midpoint is half the sum of the minimum
and maximum over k. The input is in eV and defaults to 200 eV.
The manifest reports both the limit and the largest candidate
midpoint separation in Hartree.

The Fortran code counts the excluded pairs before other cRPA
restrictions, over the complete range through the requested cutoff.
Python checks the counts directly against `dat.eigenvalue`, including
the earlier bands of a resumed sum. The driver prints a warning for
any exclusion. A nonzero `excluded_final_bands` means that the
window removes all initial bands for at least one final band.
For a full empty-band convergence study, start with a sufficiently
wide window and check that `excluded_pairs` stays zero. To change
the energy window, start a fresh sum. Individual pair indices are
omitted in checkpoint mode to limit log size. Ordinary runs keep
their existing output.

For norm-conserving QE inputs you can also [bound the last
candidate band](README-qe-excitation.md) in advance using the
kinetic spectrum, local potential and nonlocal coupling signs.

In the small integration test, using 20 eV instead of the default
excludes all transitions to bands 9 and 10. The results through
8 and 10 then agree exactly on two CPU ranks, solely because the
higher transitions were skipped.

## Changing the Fermi level

For `flg_fast=1` at a fixed band limit, a second use of the checkpoint
is to vary `shift_ef`. This option is useful for testing how occupations
affect the response of a metal. Determine the physical Fermi level
separately. The driver accepts the new **absolute** shift in eV
relative to the Fermi level in `dat.bandcalc`. It uses RESPACK's
conversion of 27.21151 eV per Hartree. The template must match the
parent. For example, to replace its shift by 0.001 eV, use

```bash
python3 util/scan_bands.py model scan/b600/input.in shifted --bands 600 800 \
  --parent scan/b600 --shift-ef 0.001 --program build/cuda/src/chiqw/calc_chiqw \
  --launcher "mpirun -np 2 --bind-to none"
```

Repeat the parent band limit first. If more limits follow, they extend
the new response at the new level. Keep any `shift_ef` assignment on
its own line. The program writes the actual Fermi energy in Hartree in
`dir-sum/fermi` with round-trip precision. The driver checks this file
before and after each use of a checkpoint.

This optimization requires that both Fermi levels classify **each**
band in the same way, with at least one partially occupied band.
A band is full if its maximum is strictly below the level, empty if
its minimum is strictly above it, and partially occupied otherwise.
The check uses extrema over the supplied k points, as in
`judge_FermiInside`. If a band changes class, run a new sum at the
new level.

To see why reuse works, consider a transition from a full band to an
empty one. Neither Fermi cut removes any part of a tetrahedron at
either level. The linear interpolants are convex combinations of
vertex energies. The gap, matrix elements and band-cRPA factors are
unchanged. Only transitions touching a partially occupied band can
have a different weight. For those pairs calculate the two weights
with the same tetrahedra and broadening, take their difference,
and apply the existing response kernel once. Add the saved response
before inversion. The calculation retains the usual band-cRPA rules
for intraband transitions at Gamma.

The update can save many pair FFTs. It still reads the wave functions
and performs the dielectric inversions. Subtracting nearby weights
can lose relative precision in a very small change. Compare against
a fresh calculation at one or more endpoints.

## Matching the occupation rule

A Fermi level obtained with smearing can give a different electron
count with RESPACK's linear tetrahedra. Use `tetra_shift.py` to
evaluate the tetrahedron count at fixed **input eigenvalues** before starting
an expensive GPU scan. The utility reports the electron number at
the supplied level, the absolute `shift_ef` for the target filling
and the count after applying it. It makes no change to the input
files, charge density, eigenvalues or orbitals.

For example, for scalar bands representing seven electrons per
primitive cell on a Gamma-centered $3\times3\times3$ mesh, use

```bash
python3 util/tetra_shift.py model --mesh 3 3 3 --electrons 7 --report count.json
```

Set `shift_ef` to the reported `shift_ef_eV` for a fresh calculation.
It already includes the conversion with 27.21151 eV per Hartree
used in `config.h`. To [update a checkpoint](#changing-the-fermi-level)
with unchanged partial bands, use

```bash
delta=$(python3 util/tetra_shift.py model --mesh 3 3 3 --electrons 7 --shift-only)
python3 util/scan_bands.py model scan/b600/input.in balanced --bands 600 \
  --parent scan/b600 --shift-ef="$delta" --program build/cuda/src/chiqw/calc_chiqw \
  --launcher "mpirun -np 2 --bind-to none"
```

Skip the update if the shift is unchanged. Check the actual
`dir-sum/fermi` against `balanced.mu_Ha`. This is a count for the
full **scalar band spectrum** with two spin states per band, before
any cRPA exclusions. Supply the number of electrons represented
by those bands. There must be a completely empty band above the
supplied and new levels. In a gap the utility preserves a supplied
interior level, otherwise it takes the midpoint. It rejects a
fractional filling in a flat band when no threshold gives the
requested count.

The script expands irreducible stars using the lattice and symmetry
files. It divides each periodic grid cell into six tetrahedra about
the shortest reciprocal diagonal and sums their volumes strictly
below the level, using the same choice of vertex ordering as
`ttrhdrn_mkidx`. With two vertices on each side the occupied region
is the union of three tetrahedra. The formulas use only crossing
edges, so equal energies on one side present no division by zero.
If diagonals tie, floating-point choices can matter. The JSON
includes the counts for other nearly shortest diagonals at the
chosen threshold and the program warns if those counts differ.
Check the diagonal before using such a shift. The density of the
starting calculation can still depend on its smearing width.

Run `python3 local-tools/test_tetra_shift.py` for volume, gap, partial
band, flat level and symmetry tests. With gfortran the test also
compares the occupations to `ttct` on three grid shapes using a
temporary copy of the native module with the routine made public.

## Bounding every intermediate band count

At finite broadening the real screened interaction can have either an
interior maximum or an interior minimum. For example the real part of
the scalar inverse along the sequence $1+2i,2+2i,4+2i$ is $0.20,0.25,0.20$.
Both increments are real and positive. The following test allows a
complex, nonnormal static dielectric.

Use two **consecutive** `scan_bands.py` checkpoints at the same Fermi
level. The second must extend the first. All added bands must be
outside the Wannier projection window. The optional velocity table
may have been extended. Compute both inverse sets from an identical
frozen prefix, using the same mesh, basis and numerical settings.

```bash
python3 util/band_envelope.py scan/b400 scan/b600 limits.npz \
    --mesh 3 3 3 --orbitals 1-4 --ratio 1.25 --stream-orbitals \
    --weights build/cuda/src/chiqw/calc_chiqw_weights
```

Use CuPy on one GPU or `--numpy` for a small CPU test. The weight
helper comes from the same build as `calc_chiqw`. One shared set of
Wannier density products is used for both endpoints. Use `--scratch`
for the temporary products and weights and `--velocity` for a relocated
velocity file covering both checkpoints. The ratio is a **trial**
for the matrix test below. A smaller successful value tightens both
bounds. If the check fails, try a larger value or a shorter band range. Budget at least six complex square matrices of the largest order
plus panels, work space and library overhead. This test needs complete
inverse blocks. It does not construct an intermediate inverse.

For coefficients $c_{ij}$ of the product density, read the correction
in eV relative to the **same bare interaction** at all band counts.
The output limits are already matrices on ordered pairs. For example,
use a neutral contrast as follows.

```python
import numpy as np
with np.load("limits.npz") as d:
    n = len(d["orbitals"])
    c = np.zeros((n, n))
    c[0, 0], c[1, 1] = 1., -1.
    c = c.ravel()/np.sqrt(2.)
    v = d["V"].swapaxes(2, 3).reshape(n*n, n*n)
    bare = np.vdot(c, v @ c).real
    size = np.vdot(c, c).real
    lo = bare + np.vdot(c, d["lower"] @ c).real - d["lower_error_eV"]*size
    hi = bare + np.vdot(c, d["upper"] @ c).real + d["upper_error_eV"]*size
    print(d["bands"], lo, hi)
```

The result covers every intermediate integer band count. It also
covers arbitrary subsets of the added transition rows satisfying
the same hypotheses. The two limits hold for **all** $c$ together.
Individual off-diagonal entries are not ordered by this statement.

### Conditions and derivation

Write $\mathcal H(M)=(M+M^\dagger)/2$, and $X_j=A_j^{-1}=H_j+iK_j$
with Hermitian $H_j,K_j$ for the earlier and later endpoint $j=0,1$.
Assume $H_j\succ0$. For an intermediate dielectric $A$ assume

$$
 A-A_0=B^\dagger(I+iS)B,\qquad
 A_1-A=C^\dagger(I+iT)C,
$$

where $S,T$ are Hermitian with norms at most $\kappa$.

These conditions hold in exact arithmetic for a fixed sum of
transition outer products with added coefficients $w$ satisfying
$\operatorname{Re}w\ge0$ and $|\operatorname{Im}w|\le
\kappa\operatorname{Re}w$. Absorb $\sqrt{\operatorname{Re}w}$ in
each row and drop zero coefficients. The script re-evaluates the
added weights, allowing zeros from the excitation limit. The largest
ratio in each star is recorded with a numerical allowance. The
cRPA factors are one for the added bands.

For a proposed $\lambda>1$ verify

$$
 \begin{pmatrix} H_0 & K_0\\ K_0 & \lambda H_1-H_0\end{pmatrix}\succ0 .
$$

Write $P_j=K_jH_j^{-1}K_j$. The Schur complement and the
[passivity identity](README-w4-gpu.md#exact-limit-for-a-passive-addition)
give $\mathcal H(A_0)^{-1}=H_0+P_0\preceq\lambda H_1$ and
$\mathcal H(A_1)\preceq H_1^{-1}$. Hence

$$
  C^\dagger C=\mathcal H(A_1-A)\preceq
  (1-1/\lambda)H_1^{-1}=mH_1^{-1}.
$$

Let $d=1/(1+\kappa^2)$ and require $d>m$. By the inverse update formula,

$$
  A^{-1}-X_1=X_1 C^\dagger Q C X_1,\qquad
  Q^{-1}=(I+iT)^{-1}-C X_1 C^\dagger.
$$

Here $\mathcal H(Q^{-1})\succeq (d-m)I$, so
$\|I-2(d-m)Q\|\le1$ by multiplying the inequality on both sides
by $Q^\dagger,Q$. On a column $x$ use $p=CH_1x$, $s=CK_1x$.
The real part of $(p-is)^\dagger Q(p+is)$ is at least
$-\|s\|^2/(d-m)$. This follows by bounding the product of the
two norms by half the sum of their squares. Since
$\|s\|^2\le m\,x^\dagger P_1x$, the largest dip below the
last form is bounded by $mP_1/(d-m)$.

For the other direction the same endpoint comparison implies
$\mathcal H(A_1)\preceq\lambda\mathcal H(A_0)$. Thus
$B^\dagger B\preceq(\lambda-1)\mathcal H(A_0)
\preceq(\lambda-1)H_0^{-1}$. This time

$$
 X_0-A^{-1}=X_0 B^\dagger Q_0 B X_0,\qquad
 Q_0^{-1}=(I+iS)^{-1}+B X_0 B^\dagger.
$$

Put $R=dI+B H_0 B^\dagger$. Since $\mathcal H(Q_0^{-1})\succeq R$,
$\|I-2R^{1/2} Q_0 R^{1/2}\|\le1$. Applying the previous argument
with $R^{-1/2}B$ in place of $C$ bounds the rise above the first
form by $K_0 B^\dagger R^{-1} B K_0$. With $Z=B H_0^{1/2}$,

$$
 Z^\dagger(dI+ZZ^\dagger)^{-1}Z
 =Z^\dagger Z(dI+Z^\dagger Z)^{-1}
 \preceq\frac{\lambda-1}{d+\lambda-1}\,I,
$$

since each eigenvalue of $Z^\dagger Z$ is between zero and
$\lambda-1$. Combining both sides and writing $t=\lambda-1$ gives

$$
 \boxed{H_1-\frac{t(1+\kappa^2)}{1-t\kappa^2}\,P_1
 \ \preceq\ \mathcal H(A^{-1})\ \preceq\
 H_0+\frac{t(1+\kappa^2)}{1+t(1+\kappa^2)}\,P_0 .}
$$

Both coefficients are computed as rational numbers from the chosen
binary64 constants and rounded upwards. Use the maximum of each
coefficient over the blocks for the summed tensor, since each
exact $P_j$ is positive semidefinite. The archive reports these
values in `multiplier` and `forward_multiplier` respectively.
For example at $\lambda=1.25$ and $\kappa\le 0.006$, the rise
is bounded by $0.200006\,P_0$ instead of the full passive allowance
$P_0$. The three optical directions are treated independently
before averaging.

### What the checks verify

The matrix test uses a triangular witness with blocks
$L,0$ in the first row and $S^\dagger,R$ in the second. For a common positive shift $\delta$,
compute full residuals for $H_0-\delta I-LL^\dagger$, $K_0-LS$,
and $\lambda H_1-H_0-\delta I-S^\dagger S-RR^\dagger$.
The maximum of the two diagonal Frobenius bounds plus the off-diagonal
Frobenius bound must be strictly below $\delta$. No accuracy assumption
on the proposed factors or the triangular solve is required.
The output includes each shift, margin and residual allowance.

The [same binary64 assumptions](README-w4-gpu.md#exact-limit-for-a-passive-addition)
apply. For order $n\le65536$ each residual receives an additional
$64n\,2^{-53}$ times the sum of the contributing input norm bounds.
For each product use the product of factor Frobenius norms. This
covers componentwise complex dot-product errors and assembly by
addition, scaling and conjugation. Norms include the guard used by
`passive_response.py`. The final scalar allowances cover contraction
and assembly of the two correction forms on the supplied data.

The bound assumes that the two endpoint inverses describe the stated
additive dielectric path. It does not certify rounding in the original
construction of those inverses, correspondence of the integrated
weights to exact physical integrals, Fourier fields, the bare
interaction or subsequent scalar evaluations. The program checks
input fingerprints, direct descent of the scan, signs, phases and
the displayed matrix test. The result is conditional on the path.
It covers no bands above the higher endpoint and makes no claim
about a many-body spin gap.

```bash
python3 local-tools/test_band_envelope.py
python3 local-tools/test_band_envelope.py --program build/cpu/src/chiqw/calc_chiqw
# For CUDA add --cuda and use the CUDA executable.
```

The first test exercises 512 subsets of complex transition rows,
both kinds of interior extremum and rejection of invalid hypotheses.
The second compares all product directions for 7 through 10 bands
with an independent reciprocal convolution. It uses two endpoint
inverses per block to bound the interval and fresh screening runs
at 8 and 9 bands to test the result.

## Limits and verification

* Use scalar states, ordered occupations and the standard RESPACK
  numerical text files. The prefix reader expects one little-endian
  gfortran complex double record per band and k, with 4-byte markers.
  Regenerating the lower eigenstates usually changes the data, even
  for physically equivalent choices of orbital phases. Start a new sum
  in that case. Avoid splitting degenerate manifolds.
* Allow one extra complex double matrix per static inverse in each
  step directory. The checks read the common inputs and parent data
  both before and after the calculation. Set aside time for this I/O.
  An interrupted job leaves its new directory for inspection. Restart
  from the last completed parent in a fresh directory.
* A split band scan tests numerical convergence at fixed inputs.
  Keep a direct calculation for an independent spot check. Changes
  of mesh, orbitals, exclusions, Fermi level, response parameters or
  precision settings require a fresh sum, with the Fermi-level
  exception described above.

For a small integration test, run

```bash
python3 local-tools/test_chiqw_bands.py build/cpu/src/chiqw/calc_chiqw \
  --launcher "mpirun -np 2 --bind-to none"
```

Use the CUDA executable with `--gpu` for GPU screening. Add
`--gpu-reduction` if CuPy is available. The test generates a synthetic
$3^3$ example with one partially filled band. It compares all 16
dielectric blocks with direct calculations after two band extensions
and two cutoff reductions. It also checks a Fermi shift followed by
another band extension, a shift back and a new level from the electron
count. It tests rejection of changed
occupation classes, an altered wave function at the last k point and
corrupt checkpoints. On two CPU ranks the nine maximum differences
were below $5\times10^{-16}$.
Added 26 December 2026 on `gpu-screening` under GPLv3.
