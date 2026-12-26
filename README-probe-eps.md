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

- `--orbital i` selects the density of Wannier orbital $i$, numbered from
  one. Its screened quadratic form is $U_{ii}$.
- `--contrast j` uses $(\rho_i-\rho_j)/\sqrt{2}$, so the result is
  $(U_{ii}+U_{jj}-2V_{ij})/2$. This cancels the spherical charge term at
  the origin. Both choices include local fields and average the three
  optical directions at the origin.
- `--q 2` processes one irreducible star including its symmetry partners.
  The output then has `complete=false`. It is only that star's contribution.
- `--iterations 0` evaluates the initial trial. Additional steps use
  the original inverse on the small sphere and the identity outside.
  The iteration can stagnate. Each field retains the smallest radius
  seen across all evaluated steps, including step zero.
- `--goal-mev` is the requested numerical half-width for the **change**
  summed over the selected stars. The program writes a new JSON file
  and exits with code 2 if this precision is missed. A small radius
  can accompany a large physical change.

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

## Limits, resources and verification

Use the single-frequency band-cRPA mode of `scan_bands.py`. The
target cutoff must be between the saved cutoff and the wave-function
cutoff in Ry. The code expects the scalar little-endian wave record
format accepted by the band scan. It checks the energy, wave and
[external velocity](README-velocity.md) prefixes, the original inputs
and the saved Fermi threshold. Use `--velocity` to locate a moved
velocity table. The probe reads the [static series](README-static-series.md)
choice from the scan manifest. Keep the whole scan point and its
linked inputs intact.

The device must hold the selected supercell orbitals during density
construction. The response stage needs a final-state frame for one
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
shuffled wave rows. It also checks both intervals and their difference
for a charge and a neutral contrast, including an external velocity
table, a restarted band sum, streamed columns and the static series.
