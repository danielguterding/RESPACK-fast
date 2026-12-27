# Test a larger static screening cutoff

`probe_eps_gpu.py` estimates how a larger dielectric sphere changes a
selected on-site interaction or neutral charge contrast. It applies the
dielectric to vectors, so it avoids storing or inverting a dense matrix
at the larger cutoff. The band limit, Bloch states, Wannier functions,
Fermi level, tetrahedron rule and bare interaction stay fixed.

Use a completed [static band scan](README-band-scan.md) and the original
scalar wave functions and `dat.wan`. For example, with a 12 Ry scan
point, a wave-function basis of at least 16 Ry and the branch built under
`build/cuda`, run

```bash
cmake --build build/cuda --target calc_chiqw_weights
export PATH="$PWD/build/cuda/src/chiqw:$PATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 util/probe_eps_gpu.py scan/b800 higher.json \
  --mesh 3 3 3 --cutoff 16 --orbital 1 --dielectric-columns 1024 \
  --iterations 3 --goal-mev 0.01
```

Run one process on one GPU with NumPy and CuPy. For a small CPU test,
use `--numpy` and the helper from a CPU build. CMake also installs the
scripts and helper together. Pass `--weights /path/to/calc_chiqw_weights`
if the executable is outside `PATH`. The helper is an ordinary Fortran
process using the static tetrahedron implementation in `calc_chiqw`. It
runs once per irreducible point. Avoid an MPI launcher around the probe.

- For ordinary static files or a different trial operator, see
  [using an existing inverse](#using-an-existing-inverse-for-a-different-operator).
- The [empty-band tail](README-band-tail.md) adds an interval for further
  bands at the target cutoff with either an assumed or a checked QE edge.
- [`--all-products`](#including-all-fourier-products) replaces `--cutoff`
  to include every transition Fourier component of the fixed input basis.
- `--orbital i` selects the density of Wannier orbital $i$, numbered from
  one. Its screened quadratic form is $U_{ii}$.
- `--contrast j` uses $(\rho_i-\rho_j)/\sqrt{2}$, so the result is
  $(U_{ii}+U_{jj}-2V_{ij})/2$. This cancels the spherical charge term at
  the origin. Both choices include local fields and average the three
  optical directions at the origin.
- `--q 2` processes one irreducible star including its symmetry partners.
  The output then has `complete=false`. It is only that star's contribution.
- `--sweep` checks [all intermediate cutoffs](#bounding-every-intermediate-cutoff)
  without another operator application.
- `--iterations 0` evaluates the initial trial. Additional steps use
  the original inverse on the small sphere and the identity outside.
  The unit step can stagnate. For a convergent alternative in exact
  arithmetic see [GCR](#convergence-for-a-fixed-dielectric). Each
  field retains the smallest radius
  seen across all evaluated steps, including step zero.
- `--goal-mev` is the requested numerical half-width for the **change**
  summed over the selected stars. The program writes a new JSON file
  and exits with code 2 if this precision is missed. A small radius
  can accompany a large physical change.

## Using an existing inverse for a different operator

For a conventional static RESPACK calculation without a scan checkpoint,
use `--operator-spec operator.json` with either the scalar or the subspace
probe. This option also works when the saved inverse came from another
band count, threshold, integration rule or velocity. It explicitly ignores
any `band-sum.json`. The saved inverse enters the initial trial and the
updates only. A fresh action defines **both** the small and large
dielectrics, including the adjoint, accretivity check and residuals.

Prepare a directory containing three subdirectories. These can be
symbolic links.

- `dir-wfn` holds the target scalar states, energies, symmetry and
  lattice. The retained bands are the first `bands` columns at each
  point. The full file can be longer.
- `dir-wan` holds `dat.wan` and the target band-cRPA exclusions
  (`dat.umat` and `dat.ns-nb`). All windows must fit the retained bands.
- `dir-eps` supplies the original sphere, the three integration
  parameters in `dat.ttrhdrn` (broadening and the two tetrahedron
  parameters), a single static frequency, and the trial inverse blocks.
  Keep the same cell, mesh, point order and reciprocal basis for these
  blocks. The program checks file sizes, directions and residuals.

For example, the following file requests 800 bands, a chemical potential
of 0.1 Hartree, and a midpoint excitation limit of 8 Hartree. These
example values must be replaced with those of the target calculation.

```json
{
  "bands": 800,
  "fermi_Ha": 0.1,
  "max_excitation_Ha": 8.0,
  "integration": "standard",
  "velocity": "external"
}
```

All five fields are required. The energy fields use **Hartree** and the
sphere uses **Ry**. The chemical potential is absolute and includes any
shift. The operator rebuilds the occupied and partially filled band
classes and checks that they occupy contiguous ranges. Use `standard`,
`series` or `moments` for the three [static integration rules](README-static-series.md).
Set `velocity` to `kinetic` to use only the plane-wave momentum or to
`external` to require `--velocity` in the target Bloch gauge.

The optional sixth field `"frozen_bands": "4:6"` declares an
inclusive one-based range of fully projected bands. See the
[gap and projection checks](README-static-series.md#zero-broadening-for-frozen-bands).
This option requires `series` or `moments`. It is mandatory if the
width in `dat.ttrhdrn` is zero. A scan without an operator
specification obtains the range from `band-sum.json`.

```bash
python3 util/probe_eps_gpu.py trial result.json --mesh 3 3 3 \
  --operator-spec operator.json --velocity velocity.bin --orbital 1 \
  --cutoff 12 --gcr 3 --iterations 6 --dielectric-columns 1024 \
  --source-tolerance 0.5
```

The default initial residual limit remains `1e-5`. Raise it explicitly
for deliberately different trials after checking the inputs. This
changes only the rejection threshold for the initial guess. The reported
interval still uses the measured residual. If both spheres coincide
the explicit mode reuses a single refinement. The finite change then
encloses zero and the [tail](README-band-tail.md) can still bound
additional empty states.

The report records `trial_operator`, the parsed settings and counts of
transitions excluded by the midpoint window before cRPA factors.
`source_sha256` covers the specification, target data, wave prefix and
any velocity prefix. Each block has a separate inverse digest.
The scalar `source_eV` and matrix `saved_eV` are contractions with the
trial files. Use `source_interval_eV` or `source` for the small-sphere
solution of the stated operator. A difference from the saved contraction
alone gives no error bound on that earlier calculation.

Run `python3 local-tools/test_operator_trial.py` from a CPU build tree's
source directory, adding `--cupy` to exercise the device actions. It uses
an eight-band kinetic inverse to estimate ten-band responses with a shifted
threshold at two cutoffs, including a change to an external velocity.
It checks both scalar and matrix bounds against dense calculations and
rejects invalid specifications and an overly inaccurate initial trial.

## Including all Fourier products

Two plane waves with squared momenta below $E$ can produce a
transition with squared momentum up to $4E$. A dielectric built on
the original list may therefore omit product components even at
the wave-function cutoff. For a test with no further reciprocal
cutoff on the dielectric, use a small inverse as a preconditioner
and apply the response on the complete support.

```bash
python3 util/probe_eps_gpu.py scan/b800 full.json --mesh 3 3 3 \
  --all-products --orbital 1 --gcr 3 --iterations 6 --field-batch 2
python3 util/probe_eps_gpu.py scan/b800 extended.json --mesh 3 3 3 \
  --all-products --extend-density --orbital 1 --gcr 3 --iterations 6 --field-batch 2
```

The first comparison holds the original external density and bare
interaction fixed. It pads that density with zeros outside the
wave-function list, while the dielectric includes the larger space.
The second comparison uses the full Wannier product and its larger
bare interaction **at the target only**. In each report `source_eV`
uses the original external support. The `interval_eV` and `change_eV`
fields use the selected target. The report lists the original
`bare_eV`, `additional_bare_eV` available beyond the original
support and the actual `target_bare_eV` included in the comparison.
The added bare term is already accounted for in the screened result.

The program reports `target_Ry=null` and stores the integer support
test in `product_support`. Per star, `source_order` is the small
inverse size, `wave_order` is the input wave count and `order` is
the enlarged response size. These modes work with the single-density
and subspace probes. They cannot be combined with `--sweep` or a
specified `--cutoff`. Use `--q` for a single-star memory test.
The dielectric action still uses the original final-band coefficient
table. The FFTs, potentials and iteration work vectors grow with the
enlarged support. See [the projection tiles](#tiling-the-dielectric-action).
No dense inverse is needed in the enlarged basis.

### Integer support and aliasing

The [support calculation](util/product_support.py) uses the reciprocal
indices actually in the wave lists. Let $L$ be the least common
multiple of the three mesh sizes. In units of $1/L$ of the reciprocal
basis each listed wave has integer coordinate $x=L(G+k)$. The code
checks the integer shifts of all star members against their
mesh labels. For each wave include all $R_1^{-1}R_2 x$ where
$R_1,R_2$ range over rotations used by the star maps. These matrices
are unimodular. The signs from time reversal do not affect the
symmetric bounds below.

Define $m_i$ as the largest absolute coordinate and $b$ as the
largest value of $x^TBx$ over those transformed waves. Here $B$
is a positive definite integer approximation to the reciprocal
metric. Its approximation error does not enter the proof. Only
positivity and actual evaluations on the finite wave lists are
used. The code drops this second test if a safe integer form
cannot be obtained.

Every transition product is a difference of two wave coordinates.
A Wannier density can also be evaluated on another star member.
Pulling such a difference back to the representative uses exactly
the compositions above. Thus every product coordinate $p$ satisfies

$$
 |p_i|\le2m_i,\qquad p^T B p\le4b .
$$

At each $q$ append to the input list all missing $G$ satisfying
those tests for $p=L(G+q)$. The source must already include every
row below its own dielectric cutoff. Off the enlarged support the
transition map is zero, the dielectric acts as the identity and the
external products vanish. When a rotated extra row lies outside
the physical support tests its external coefficient is set to zero
before any wrapped FFT read.

A grid of lengths $n_i>2m_i/L$ can alias two product coordinates
only if a nonzero vector $d_i=Ln_i z_i$, with $z_i$ in
$\{-1,0,1\}$, satisfies both $|d_i|\le4m_i$ and $d^TBd\le16b$.
The code increases smooth grid sizes until every such period is
excluded. These same periods apply to the Wannier products on the
supercell. This test proves coverage for the integer mesh and fixed
wave support. The residual intervals still use floating-point actions.
The band truncation, electronic structure, momentum mesh and choice
of effective model remain separate questions.

### Independent dense test

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 local-tools/test_product_support.py --program build/cpu/src/chiqw/calc_chiqw
```

The test enumerates every pair on a small oblique mesh with
nonzero reciprocal shifts. It also zero-pads a synthetic plane-wave
basis from 2.73 to 11.15 Ry and runs a separate dense screening
calculation at 11.02 Ry. The full inverse tests the extended charge.
Its principal block on the original wave list tests the fixed
charge. Both are compared with the matrix-free calculation from
the original 1.64 Ry checkpoint. Add `--cupy` for the device actions.

## Several densities and all their cross terms

To bound additional bands at the same time, see the
[empty-band matrix test](README-band-tail.md#every-real-mixture-of-a-density-basis).
It uses the same density basis and optional checked QE spectra.

[`probe_subspace.py`](util/probe_subspace.py) tests a set of Hermitian
density matrices together. It encloses the interaction of **every
real linear combination** in their span. To use the first two diagonal
densities and the real part of their transition density in a calculation
with six Wannier orbitals, create a stack in the full order of `dat.wan`.

```bash
python3 - <<'PY'
import numpy as np
c = np.zeros((3, 6, 6))
c[0, 0, 0] = c[1, 1, 1] = 1.
c[2, 0, 1] = c[2, 1, 0] = .5
np.save('basis.npy', c)
PY
python3 util/probe_subspace.py scan/b800 basis.npy matrix.json \
  --mesh 3 3 3 --cutoff 16 --iterations 6 --gcr 3 \
  --field-batch 4 --dielectric-columns 1024 --goal-mev 0.01
```

Both `--all-products` modes also work with the matrix probe.
For example, to include every external product in the target,
all additional dielectric rows and a joint bound on the empty
bands, supply an independently justified edge in Ry or use the
[QE point checks](README-band-tail.md).

```bash
python3 util/probe_subspace.py scan/b800 basis.npy full-matrix.json \
  --mesh 3 3 3 --all-products --extend-density --tail-edge-ry 2.5 \
  --iterations 3 --gcr 3 --field-batch 3 --batch 4 --stream-orbitals
```

The matrix report contains the original `bare_eV`, the actual
`added_bare_eV` included at the target, and their sum `target_bare_eV`.
With fixed external support the added matrix is zero. With
`--extend-density` it is the Gram matrix of the appended rows of the
Coulomb-normalized external columns, summed over the optical directions
and star members. It enters both `change` and `band_tail.change` exactly
once. The spherical head is already in the original support. Unsupported
rotated rows are masked before sampling even if a periodic index would
fall on a nonzero Fourier coefficient.

With `--extend-density` the host stores one complex double per
requested star row, star member and input density. Use `--q` to
process just one complete star at a time. Device memory for the
trial columns and GCR history also grows with the size of the
density basis and number of star members. A single column with
850000 complex entries takes about 13 MiB. The full calculation
may need many such columns simultaneously.

`local-tools/test_product_support.py` compares each matrix interval
against independent dense RESPACK runs with padded wave functions.
It checks both external supports, the added bare matrix and a
three-dimensional density basis containing a complex orbital product.

Each input is Hermitian and has the [single-density
convention](#general-orbital-products). Only the symmetrized real
quadratic form is estimated. This includes $U_{11}$, $U_{22}$,
their mutual direct term and the coupling of each density to the
transition product. For real orbitals the last diagonal term is
$W_{1221}$. A net charge, a neutral difference and any signed
combination of these three shapes can be evaluated from one report.
The optical head is kept separate from the regular part of the density.
Its matrix is proportional to the outer product of the charges.

For each of `source`, `target` and `change` let $C$ and $E$ be the
reported `center_eV` and `radius_eV`. The matrix $M$ of the true
quadratic form obeys, in exact arithmetic,

$$
 C-E\preceq M\preceq C+E.
$$

These are matrix inequalities. To evaluate the change of
$(U_{11}+U_{22}-2V_{12})/2$ in the example, use

```python
import json
import numpy as np
with open('matrix.json') as f:
    data = json.load(f)
assert data['complete']
c, e = (np.array(data['change'][k]) for k in ('center_eV', 'radius_eV'))
u = np.array([1., -1., 0.])/np.sqrt(2.)
print(u @ (c-e) @ u, u @ (c+e) @ u)
```

For an off-diagonal entry use $|M_{ij}-C_{ij}|\le\sqrt{E_{ii}E_{jj}}$.
In particular $|E_{ij}|$ alone is insufficient. The largest eigenvalue
of $E$ bounds the error for **unit coefficient vectors** and gives the
reported `half_width_meV` after unit conversion. No normalization of
the supplied shapes is imposed. The interval `unit_mixture_range_eV`
uses the smallest eigenvalue of $C-E$ and the largest of $C+E$.
It describes variation across all unit mixtures, which can be much
larger than the numerical error. A negative upper endpoint for `change`
means every nonzero mixture in the given basis decreases between the
two cutoffs.

### Why the matrix estimate works

Apply the [two-residual estimate](#residual-calculation) to a mixture
with coefficient vector $u$. Scale the columns by the square root of
each positive star and direction weight. Denote the two residual
matrices for member $j$ by $R_j,S_j$. Set
$P=\sum_j\operatorname{Re}(R_j^\dagger R_j)$ and
$Q=\sum_j\operatorname{Re}(S_j^\dagger S_j)$.
For a lower bound $a>0$ on the Hermitian part of the dielectric, the
error in this mixture is bounded by

$$
 \frac{\sum_j\|R_j u\|\|S_j u\|}{2a}
 \le \frac{\sqrt{(u^TPu)(u^TQu)}}{2a}
 \le u^T\frac{tP+Q/t}{4a}u .
$$

Any $t>0$ works. Use $t=\sqrt{\operatorname{tr}Q/\operatorname{tr}P}$
to minimize the trace when both traces are positive. Otherwise use
one. The program stores both Gram matrices, $t$ and $a$ per direction.
The center is the symmetric real part of the matrix expression for the
scalar center. Select a whole matrix estimate from one fresh residual
evaluation in each direction. Adding their radii preserves the order
bounds. For a difference of two cutoffs add both radii as well.

Use this for small subspaces. The program transforms the active
orbitals once, evaluates one external product at a time and stores
the retained Fourier samples on the host. The potentials, accumulated
responses and GCR history scale with the number of input densities
and members of the star. [Tiling](#tiling-the-dielectric-action)
controls the additional projection workspace. As in the scalar
probe, `--q` gives a partial contribution and exit code 2 reports
a missed precision goal. GCR defaults to a restart interval of three
here. The matrix probe compares just the two specified cutoffs.
Use the scalar `--sweep` to test intervening cutoffs.

These intervals measure solve residuals. Floating-point roundoff, basis
errors and changes of spectrum or Hamiltonian remain separate. A test
against complex nonnormal matrices and two independent dense RESPACK
calculations is available with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 local-tools/test_probe_subspace.py --program build/cpu/src/chiqw/calc_chiqw
```

Add `--cupy` to run the actions on one GPU.

## General orbital products

To probe a real charge built from several orbitals, supply a Hermitian
coefficient matrix $C$ in the full order of `dat.wan`. The tested
charge and its interaction are

$$
 \rho_C(r)=\sum_{ij}C_{ij}\overline{w_i(r)}w_j(r),\qquad
 Q(C)=\operatorname{Re}\sum_{ijkl} C_{ij} W_{ijkl} C_{kl}.
$$

The convention agrees with the index order of
[the four-index tensor](README-w4-gpu.md). For complex orbitals the
location of each conjugation matters. The charge is real, can have
either sign, and has net weight $\operatorname{tr}C$. The spherical
term scales as $(\operatorname{tr}C)^2$. Trace zero removes that term.
No normalization of $C$ is applied.

For example, to probe $\operatorname{Re}(\overline{w_1}w_2)$ for a
directory with six Wannier orbitals, create a NumPy file and run

```bash
python3 - <<'PY'
import numpy as np
c = np.zeros((6, 6))
c[0, 1] = c[1, 0] = 0.5
np.save('transition.npy', c)
PY
python3 util/probe_eps_gpu.py scan/b800 transition.json \
  --mesh 3 3 3 --cutoff 16 --density-matrix transition.npy \
  --iterations 8 --gcr 3 --stream-orbitals --scratch "$PWD"
```

For real orbitals this tests the exchange integral $W_{1221}$. For
the imaginary part of the transition product use complex coefficients
$C_{12}=-i/2$ and $C_{21}=i/2$. A normalized diagonal matrix
$C=I/\sqrt{n}$ probes the collective density of $n$ orbitals. Use zero
rows and columns to restrict that choice to a subset. Keep the matrix
in full Wannier order. These are external fields. Changing them does
not change any cRPA exclusion.

Use one finite, nonzero, numeric, exactly Hermitian `.npy` array.
The calculation converts it to complex double precision. Omit
`--orbital` and `--contrast` in this mode. The report includes the
file digest and the charge. As with all probes, the requested
half-width is in absolute units, so scaling $C$ by a factor $b$
scales the interval by $b^2$ for the same trials.

Only nonzero rows require orbital grids. With `--stream-orbitals`
the grids are kept on scratch and the density and overlaps are
accumulated in tiles. The device must still fit a single supercell
grid with FFT workspace and the separate response stage. The
regression test rephases all three synthetic orbitals and compares
both a complex Hermitian example and a trace-zero transition with
explicit tensor contractions.

## Reading the results

All interaction values and interval endpoints are in eV. Compare
`change_eV` to the desired cutoff tolerance. Positive means a larger
interaction at the larger cutoff. The JSON contains

| Field | Meaning |
| --- | --- |
| `source_eV` | Contraction with the saved small inverse on the probe's external density grid |
| `source_interval_eV` | Small-sphere residual estimate using the recomputed operator |
| `interval_eV` | Larger-sphere residual estimate |
| `change_eV` | Larger interval minus recomputed smaller interval |
| `change_vs_saved_eV` | Larger interval minus `source_eV` |
| `change_half_width_meV` | Sum of the two residual radii, converted to meV |
| `blocks` | Orders, direction weights, input hashes, lower bounds and trial residuals |

The external density and the transition products use a grid large
enough to exclude periodic wraparound into the retained Fourier
components. The bare term uses the same wave-function sphere in both
calculations. A reference from an earlier, coarser FFT may differ.
Set [`RESPACK_FFT_GRID=padded`](README-gpu-screening.md#excluding-fft-aliasing-in-transition-densities)
when **generating** the source with `calc_chiqw` to exclude this error
in the source transition products.
The initial primal and adjoint residuals **restricted to the original
sphere** must agree with the saved inverse to `--source-tolerance`
(default `1e-5`, relative to the small field norm with a `1e-14` floor).
Check input consistency, FFT grids and arithmetic precision if this
test fails. The restricted operator uses the same unaliased products
as the larger one. The small-sphere estimate accounts for its nonzero
residual even when the saved inverse passes the check.

## Residual calculation

Write the dimensionless dielectric as $A=I+P^\dagger D P$. Each row
of $P$ projects the potential times an initial Bloch state onto a
final state. It includes the Coulomb factors and, at the origin, the
optical velocity over the energy gap. $D$ includes the signed complex
static weights, the prefactor and the cRPA exclusion.
An FFT, a projection, a row scaling and the adjoints of the first two
operations apply the response without forming $P$. Conjugating the
weights gives the adjoint response. The two Fermi cuts remain distinct.

For each negative real weight the program bounds the squared row
norm by the product of the two squared wave norms times the sum of
$1/|q+G|^2$ away from the head, plus the squared optical element if
present. Subtracting these bounds times the negative weight magnitudes
from one gives $a$ with $(A+A^\dagger)/2\succeq aI$. The calculation
stops if it cannot establish $a>0$. The same lower bound holds for
the compression to the original sphere.

Given a field $x$ and trial columns $y,z$, let $r=x-Ay$ and
$s=x-A^\dagger z$. Then

$$
x^\dagger(A^{-1}-I)x=x^\dagger(y-x)+z^\dagger r+s^\dagger A^{-1}r .
$$

Since $\|(I-2aA^{-1})v\|^2\le\|v\|^2$ by expanding the square with
$v=Au$, the last term lies in a disk of center $s^\dagger r/(2a)$
and radius $\|s\|\|r\|/(2a)$. Take real parts and sum with the positive
Coulomb and star factors. For the small sphere, the initial trials are
zero outside it. Restricting the first pair of actions and residuals
therefore gives the second estimate at no extra operator application.

This argument holds in exact arithmetic. The program uses complex
double precision for the probes, ordinary floating-point reductions
and the stored input states. It does **not** enclose rounding error.
The interval concerns the specified pair of finite dielectrics. It
gives no bound for further bands, larger cutoffs, a different mesh
or a many-body observable.

## Bounding every intermediate cutoff

Add `--sweep` to a probe to check **every** dielectric sphere from the
source to the target, including cutoffs between the reported points.
For example, starting from a 12 Ry scan, use

```bash
python3 util/probe_eps_gpu.py scan/b800 sweep.json \
  --mesh 3 3 3 --cutoff 16 --orbital 1 --sweep 13 14 15
```

This reports point intervals at 12, 13, 14, 15 and 16 Ry and an
interval valid throughout each intervening closed range. The interior
list is optional and must be strictly increasing inside the two
endpoints. A sweep with no interior list reports one uniform range.
Use the same band cutoff, optical conventions and external grid for
the entire comparison.

A small endpoint difference alone can miss a change. For example, take
$A=I+vv^T$ with $v=(1,-1,1)^T$ and $x=(1,1,\sqrt2)^T$. For the first
one, two and three coordinates the screening corrections are
$-1/2,0,-1/2$. This example has a real positive definite dielectric.

Let $P$ select any intermediate sphere. The first trials $y,z$
are supported on the source, so $PAPy=PAy$ and
$PA^\dagger Pz=PA^\dagger z$. The real correction has the same disk
estimate as before, using $Px,Pr,Ps$. The three quantities required
for each column are sums over the retained rows $i$ of

$$
 \operatorname{Re}\left[\bar x_i(y_i-x_i)+\bar z_i r_i+
             \bar s_i r_i/(2a)\right], \quad |r_i|^2,\quad |s_i|^2.
$$

Sort the added rows by squared momentum, group equal values and
accumulate these three sums. This uses the first operator application
only. A cutoff retains rows with squared momentum at most that value,
using the probe's computed reciprocal lengths. Take weighted sums of
intervals at the **same** cutoff for all arms in a direction. The
minimum lower and maximum upper endpoints over all nested spheres in
the range bound that direction. Adding those bounds across stars
and directions remains valid even when their extrema occur at
different cutoffs. The original bare term is added once.

The report's `sweep` object uses `cutoffs_Ry` in increasing order.

| Field | Meaning |
| --- | --- |
| `point_eV` | Initial residual intervals at the listed cutoffs |
| `range_eV` | Bounds for all cutoffs between consecutive entries, including both endpoints |
| `point_change_eV`, `range_change_eV` | Corresponding intervals minus the final source interval |
| `blocks[].directions[].sweep` | Per-direction orders, correction bounds and cutoffs attaining the reported range limits |

The endpoint iterations still refine `interval_eV`, `source_interval_eV`
and `change_eV`. A later large-sphere trial can have nonzero entries
outside an intermediate sphere. Its residual cannot be restricted this
way. The sweep therefore uses step zero throughout. The numerical
tolerance and exit code still concern the refined **endpoint change**.
Check the ranges themselves before claiming stability between them.

## Convergence for a fixed dielectric

Use `--gcr 4 --iterations 12` for restarted generalized conjugate
residual (GCR) updates when plain corrections are slow. This keeps up
to four pairs of search directions and images for all columns. It
requires a fresh operator application at the end of each block
of up to four corrections. A small recurrence residual can request an early check.
Only a fresh application of both operators to the trial solutions
contributes to the reported intervals. `--gcr 0` (the default) keeps
the simpler unit-step updates without any direction history.

The following argument is for exact arithmetic with $a>0$ and finite
$\|A\|_2$. For each column,
GCR uses the small-sphere inverse on the low block and the identity on
the high block as a preconditioner. It orthogonalizes the image of the
new direction against the earlier images and minimizes the residual
in that enlarged space. The old trial belongs to that space, so
the residual norm cannot increase. If an update fails to halve the
residual norm, the next direction for that column is the residual
$r$ itself. This rule persists across restarts. A fallback clears
the previous directions for the whole batch. A nonzero raw image
therefore always survives the relative dependence test. On this
step the search space contains all corrections $\alpha r$, hence

$$
 \|r_{\rm new}\|^2
 \le \min_{\alpha\in\mathbb C}\|r-\alpha Ar\|^2
 = \|r\|^2-\frac{|r^\dagger Ar|^2}{\|Ar\|^2}
 \le \left(1-\frac{a^2}{\|A\|_2^2}\right)\|r\|^2
$$

for $r\ne0$. The adjoint has the same lower and upper norm bounds.
In any two successive steps either the first step halves the norm
or the second uses this line. Thus $\|r_{j+2}\|\le\theta\|r_j\|$ with
$\theta=\max(1/2,\sqrt{1-a^2/\|A\|_2^2})<1$, even with a singular
preconditioner. The rate can be slow.

The compressed operator also has Hermitian part bounded below by
$a I$. If the small-sphere estimate uses more than half of the
allocated precision, GCR refines this endpoint first, using
zero-padded vectors and restricting the actions to the small sphere.
The remaining budget goes to the larger solve. Both endpoints share
the initial application. `--iterations` caps updates per endpoint.
For any positive requested half-width, in exact arithmetic the
two contraction arguments guarantee termination at sufficient
iteration count. This assumes the initial consistency check passes.
The saved inverse itself is never changed.

In the floating-point implementation two passes of orthogonalization
are used. An image whose projected norm is at most 64 machine epsilons
times its original norm is set aside. The next update can use the raw
residual. Check `trace` for freshly measured residuals and
`gcr_raw_columns` for the number of unpreconditioned directions at
each step. `source_trace` and `source_gcr_raw_columns` record the
same diagnostics for the smaller solve. `operator_passes` includes
the checks. An iteration limit or loss of precision can prevent
reaching the requested half-width.

### Single precision inside GCR

On devices where the large complex double matrix products are
expensive, try `--gcr 3 --iterations 6 --gcr-single`. Either
probe supports this option with a positive block length and
update count. It affects just the two final-band projections
for each **search direction**. Their inputs are converted to
complex single precision. Each direction is scaled by its largest
entry magnitude before the action and rescaled afterward. This
keeps small residuals representable and preserves zero columns.
The forward and inverse FFTs, tetrahedron weights, velocity checks,
optical terms, GCR orthogonalization and accumulation remain in
double precision.

At nonzero momentum the code uploads the final frame in single
precision for these updates. At the optical point the kinetic
velocity still needs the double-precision frame. Budget an extra
eight bytes per complex entry of the current final-band panel for
the single-precision copy there. Use `--final-batch` when needed.

Approximate images can lead to incorrect **recurrence** residuals.
The initial action, every refreshed residual and the final actions
used for the [band bounds](README-band-tail.md) always run in
double precision, including the positivity test. Only these
evaluations enter the reported intervals. When the Frobenius norm
of the fresh joint primal and adjoint residual fails to fall by
a factor of two over a block, all subsequent updates for that
endpoint use the ordinary GCR algorithm. This rule makes the
convergence argument independent of the quality of the approximate
images, assuming finite updates and exact outer checks. Either
the joint residual halves after every block, or the algorithm
switches permanently to the preceding two-step contraction. As for
the regular calculation, finite precision can limit the attainable
accuracy. The program rejects nonfinite states.

The report records `gcr_single=true` when requested,
`gcr_single_images` for the number of approximate passes and
`gcr_double_after` for the update count at the switch, or `null`
if there was no switch. The scalar probe uses the prefix `source_`
for the smaller solve. The matrix probe places these counts under
`source` and `target`. If one refinement is shared by identical
spheres, count its images once. An initial trial meeting the goal
needs no search images. The separate `--tail-single` controls only
the optional one-electron trial solves.

## Tiling the dielectric action

Four independent settings control the working arrays on the device.
Use the defaults first on small jobs. For example, to share projection
work across four fields while keeping at most 1024 final states
resident, add `--batch 12 --field-batch 4 --final-batch 1024`.

| Setting | Default | Effect |
| --- | ---: | --- |
| `--batch` | 16 | Initial states transformed together |
| `--gemm-batch` | 0 | Initial states per pair of projections, zero uses `--batch` |
| `--field-batch` | 1 | Columns transformed and projected in one pair of complex GEMMs |
| `--final-batch` | 0 | Final-state rows per active panel, with zero meaning all |

By default the initial FFT and matrix multiplication use the same
tile. To reduce repeated access to the large final table, try
`--batch 8 --gemm-batch 64 --field-batch 3`. For $B$ initial states
per GEMM and $F$ fields, gather up to $BF$ products in field-major
order. Perform one pair of complex matrix products and recover
the output in FFT tiles again. Fields can straddle the primal and
adjoint groups. Only the adjoint columns use conjugated weights.

For $N_i$ initial states and $N_c$ fields including adjoints, each
momentum and final-state panel needs
$\lceil N_i/B\rceil\lceil N_c/F\rceil$ pairs of projections.
For example, at 292 initial states the initial-state factor falls
from 37 to 5 when $B$ increases from 8 to 64. FFT arithmetic,
transition count and final-state uploads stay the same. This is a
count of matrix products. Elapsed time also depends on the FFTs,
the BLAS implementation, the transfers and the device.

For $N_r$ real-space grid points, the cached initial functions
occupy $16 B N_r$ bytes. A packed input or output tile occupies
$16 BF N_G$ bytes. The two packed tiles are used in sequence.
Also allow space for FFT tiles, intermediate arrays, amplitudes,
the FFT workspace and the final wave table. Start small and keep
`--batch` low if FFT plans consume too much memory.

For $N_G$ plane waves, the complex double precision final-state
table uses $16 N_G \min(N_\mathrm{final},N_\mathrm{tile})$ bytes
with a positive `--final-batch`. At 100000 plane waves, splitting
4096 final states into groups of 1024 reduces this table from
6.11 to 1.53 GiB, rounded up. This is only one part of device memory.
The code reuses the same panel for all compatible star members,
including their individual rotations and phases. It repeats
initial-state transforms for each panel. Use a large enough panel
to limit this extra work. No transitions are dropped. Negative
weight estimates use a separate maximum wave norm per panel, so
the lower estimate for the Hermitian part can increase slightly.

### Reusing wave functions

Both probes and the timing script accept `--state-cache-mib M`.
If omitted, the previous transfer order and allocations are used.
Start with `--state-cache-mib 0`. This groups final states by their
irreducible representative and panel before processing the two
time directions. The second direction conjugates the private device
array in place. The G-vector map, phases, initial point, velocity,
weights and charge columns are still evaluated for every full-zone
member. No time-reversal relation is imposed on the input fields.
A positive `--final-batch` can change the order of summation.

For example, `--state-cache-mib 4096` also retains up to 4096 MiB
of wave coefficients for later applications of the same operator.
Storage is allocated on first use. The plan prioritizes the initial
panels of the most frequently visited representatives and spends
the remainder on whole final panels that fit. Initial and final
panels are separate, even when some occupied labels overlap.
The cache lasts for one irreducible response point, including all
its optical directions. The FFT workspace, current streamed panel,
density and projected tiles, inverse panels, tail solver and the
memory pool are **additional** costs. Reserve room for them first.
The code does not infer a safe cache size from free memory.

Resident coefficients are complex double precision, including on
a first request from a mixed GCR trial. A trial requiring single
precision casts the current panel on the device. Outside the cache,
a nonoptical mixed trial transfers single precision as before.
Double-precision actions and optical checks never read a rounded
trial table. A short mixed-only traversal can transfer more bytes
if a retained panel has to be loaded in double precision first.

For each response point, `state_cache` records the limit and actual
retained bytes, double plus mixed action count, trial image count,
conjugations, panel requests, uploads and corresponding coefficient
bytes. `unshared_bytes` counts what the previous traversal would
request for the same actions. These counts exclude other arrays
and transfer overhead. On NumPy they count the corresponding copies.
With the cache option the benchmark first computes an independent
uncached double action, excluded from its timings and counters.
The warm-up includes any first uploads. Compare both warm-up and
repeated times when choosing a budget for a short solve.

### Timing the projection tiles

The [action benchmark](local-tools/benchmark_response.py) reads the
same scan checkpoint or `--operator-spec` as the probes. For example,
use a nonoptical point and three fields per sign with

```bash
python3 local-tools/benchmark_response.py scan/b800 timing.json \
    --mesh 3 3 3 --q 2 --columns 3 --batch 8 --field-batch 3 \
    --gemm-batch 32 64 128 --rounds 2 --weights build/cpu/src/chiqw/calc_chiqw_weights
```

Supply `--velocity` for a checkpoint with external velocity. Use
`--numpy` for CPU or omit it for CuPy. The first size is always
the FFT batch. Each size starts with a separate warm-up. Timings
include wave uploads in the action and synchronized computation,
excluding model setup, weights, validation of the returned values
and densities. The benchmark checks the relative change of the
full response minus identity and the independent bilinear adjoint
identity on the same random complex fields at every size. Use this
to choose a tile on the target device. A successful timing run
does not measure screening convergence.

Add `--gcr-single` to time the proposed search images too. Each
`trial` entry includes its own warm-up, times, deviation from
the first double result and adjoint consistency statistic. The
diagnostic thresholds are $10^{-4}$ for the trial and $10^{-9}$
for the full action. Neither enters a residual bound.

## Limits, resources and verification

Use the single-frequency band-cRPA mode of `scan_bands.py`. The
explicit target cutoff must be between the saved cutoff and the
wave-function cutoff in Ry. The [complete product option](#including-all-fourier-products)
constructs its own support. The code expects the scalar little-endian wave record
format accepted by the band scan. It checks the energy, wave and
[external velocity](README-velocity.md) prefixes, the original inputs
and the saved Fermi threshold. Use `--velocity` to locate a moved
velocity table. The probe reads the [static series](README-static-series.md)
choice from the scan manifest. Keep the whole scan point and its
linked inputs intact.

By default the device holds the selected supercell orbitals during
density construction. Use `--stream-orbitals` for larger sets. The response stage needs a final-state frame for one
irreducible k, the initial states, grid vectors for the star and the
small inverse or a panel of its columns. Reduce `--batch` to lower
the initial-state FFT workspace. Use `--dielectric-columns N` to read
the small inverse in panels of $N$ columns at each update. The default
keeps it in memory. The host and temporary directory each need room
for a complex table with $N_k N_\mathrm{initial} N_\mathrm{final}$
entries per star, one star at a time. Use `--scratch` to choose the
temporary directory.

To compare against independent dense calculations, run from the source
tree with a two-rank MPI environment available

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 local-tools/test_probe_eps_gpu.py --program build/cpu/src/chiqw/calc_chiqw
```

Use `--cupy` to exercise the device actions. The test checks every
column and its adjoint with translated symmetries, time reversal and
shuffled wave rows. It compares grouped fields and tiled final states
to the ungrouped action, including a partial tile and a group spanning
both signs of the complex weights. It also checks both intervals and their difference
for a charge and a neutral contrast, including an external velocity
table, a restarted band sum, streamed columns and the static series.
A separate complex, nonnormal example with a singular preconditioner
checks the GCR fallback and the contraction bound against directly
recomputed residuals. A perturbed small inverse at identical cutoffs
tests that the refined difference contains zero even when comparison
to the saved contraction alone would give an apparent change.
