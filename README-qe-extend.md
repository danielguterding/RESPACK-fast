# More empty bands at fixed QE potential

`qe_extend_bands.py` adds bands without repeating the self-consistent
calculation. It preserves a chosen low-energy subspace byte for byte
and solves for additional states in the same plane-wave basis. Use
this when testing the band cutoff of [static screening](README-band-scan.md).
A new charge density, basis, **k** mesh or Wannier subspace needs
a separate convergence study.

Use a scalar, nonmagnetic, norm-conserving QE calculation with complex
orbitals, LDA or GGA and a common potential and wave-function FFT grid.
The [velocity exporter restrictions](README-velocity.md#generating-velocities-from-quantum-espresso)
apply. The Python program needs NumPy and SciPy on CPU. Add CuPy and
`--cupy` for the GPU solve. It uses one device per process and needs
no MPI inside the solver. Different irreducible points can run on
different devices.

## Run

Build the [standalone QE postprocessor](README-velocity.md#build-and-run)
and set `QE_BETA`, `PREFIX` and `OUTDIR` as described there. The
calculation directory `model` must contain `dir-wfn` from the same
nonmagnetic QE calculation. If present, `dir-wan` must belong to these
states and the complete projection window must be retained. Use new
directories for all results.

```bash
mkdir nc
(cd nc && ln -s ../model/dir-wfn . &&
  "$QE_BETA" "$PREFIX" "$OUTDIR" --hamiltonian > export.log)
grep 'JOB DONE' nc/export.log
```

The following example uses the small silicon test with eight input
states at four irreducible points. Its four occupied states are
preserved. The upper four states seed the search and may change.
Adjust all counts, tolerances and the **k** mesh for your system.

```bash
set -e
mkdir part
for k in 1 2 3 4; do
  qe_extend_bands.py solve model nc "part/k$k" --k "$k" \
      --bands 16 --keep 4 --guard 12 --batch 4 --cupy
done
qe_extend_bands.py assemble model nc extended part/k* --lookback 2
```

Use the actual final count in `extended/extension.json`. The assembly
chooses the largest common count passing the edge test from 16 down
through 14. For the supplied test it selects 14. The new `dir-wfn`
contains the original order of plane waves and the same k stars.
The original `dir-wan` is linked if present. No projection is invented.
Keep the source directory in place.

To increase the count again, use `extended` as the next input directory.
By default `solve` keeps **all** input states. It checks every locked
residual before iterating. If the input's highest bands fail, keep fewer
states and recompute the affected bands. That changes which earlier
screening checkpoints can be reused. Include all partially occupied
and projected states in the locked range when reusing `dir-wan`.
The program verifies coverage of `dat.ns-nb` and the unshifted
Fermi level. Also check coverage for any shifted Fermi level.

```bash
mkdir next
for k in 1 2 3 4; do
  qe_extend_bands.py solve extended nc "next/k$k" --k "$k" \
      --bands 20 --guard 12 --batch 4 --cupy
done
qe_extend_bands.py assemble extended nc final next/k*
qe_velocity.py extended nc vel14 --mesh 3 3 3 --initial 4 --cupy
qe_velocity.py final nc vel20 --mesh 3 3 3 --initial 4 --cupy --extend vel14
```

For the optional velocity input, `--extend` verifies the parent
orbitals, energies, star map and all projector digests. It recomputes
the initial block and compares it with the stored one. It copies the
verified prefix exactly and computes the newly added final bands.
This avoids differences from changing the shape of the GPU products.
Select the matching `RESPACK_VELOCITY_FILE` at each step of the
[band scan](README-band-scan.md). For example, with a matching
`dir-wan` and screening input,

```bash
export RESPACK_VELOCITY_FILE="$PWD/vel14/velocity.bin"
scan_bands.py extended input.in first --bands 14 --program "$CHI"
export RESPACK_VELOCITY_FILE="$PWD/vel20/velocity.bin"
scan_bands.py final input.in second --bands 20 --parent first/b14 --program "$CHI"
```

Set `CHI` to `calc_chiqw`'s full path. The scan driver independently
checks the entire shared input, including wave and velocity prefixes.
Set the excitation window high enough to include the new transitions.

## Numerical checks and scope

With row arrays for the wave functions, the solver applies the
following conventional column-vector Hamiltonian in Ry,

$$
H=\operatorname{diag}(|G+k|^2)+F V F^{-1}+\sum_a B_a D_a B_a^\dagger .
$$

Here an embedding by zeros and restriction to the original plane
waves are understood on the FFT term. `qe_nc_beta --hamiltonian`
also records the kinetic diagonal, real-space potential and the
results of QE's `h_psi` on four test inputs per point.
The solver checks the grid and plane-wave order, the kinetic
diagonal, projectors and these direct actions. It uses the unshifted
projectors for the Hamiltonian. No velocity derivative enters the
eigenvalue problem.

The block iteration does two passes of orthogonalization against the
frozen vectors, locked vectors, current Ritz basis and search history.
It minimizes in the span of the current basis, history and kinetically
preconditioned residuals. Every restart recomputes the projected
operator and can lock a converged prefix. Set `--warm 0` to omit
the single-precision search. The final refinement and a new direct
application of the Hamiltonian always use double precision. The
default `--tolerance` is $4\times10^{-6}$ Ry per state, including
the locked states. The solver rejects a large Gram or prefix overlap
error. Iteration histories and residuals are saved per point.

The additional `--guard` states are search directions above the
requested edge. If the iteration fails, increase `--refine` or
`--guard` or reduce the number of bands added in one stage. Lower
`--batch` to reduce the temporary FFT storage. The full prefix,
projectors and several blocks of states of size
`bands - keep + guard` must still fit on the device. The trial
space needs at least `keep + 3*(bands - keep + guard)` plane waves.

At every point let $r_i=\|H x_i-e_i x_i\|_2$ for the computed
normalized vector $x_i$. Assembly requires
$e_{N+1}-e_N-r_N-r_{N+1}$ to exceed `--min-gap` in Ry, default
zero, including a direct residual for the first guard. A
`--lookback` of zero tests just the requested count. A nonzero
lookback can only select a count above the original input size.
All points must pass at the same count. Inspect the per-point
gaps and residuals even when assembly succeeds.

By expansion in exact eigenvectors, a normalized state of a Hermitian
matrix has some eigenvalue within its residual norm of its Rayleigh
quotient. Disjoint intervals here distinguish two approximate levels.
**Small residuals and a separated edge cannot rule out a missing lower
level.** An independent diagonalization or an eigenvalue count is
needed for that stronger conclusion. The optional [level count](README-qe-count.md)
checks the actual complement and supplies thresholds for multiple
shorter prefixes of the same calculation. The floating-point checks also
do not establish convergence of a dielectric matrix or of an exchange
coupling.

## Tests

`python3 local-tools/test_qe_extend_bands.py` uses a nonorthogonal
lattice, a dense Fourier reference, two displaced atoms with
nondiagonal couplings and two independent point solves. It checks
the entire spectrum up to the requested count, the refreshed velocity
table and rejection of altered inputs, states and metadata. Append
`--cupy` to exercise a GPU.

For a real QE check, append `--extend` to the
[silicon test](README-velocity.md#derivative-and-validation). It
builds the whole plane-wave Hamiltonian for each small basis on CPU,
compares all recomputed energies to its complete eigensystem and
checks the assembled residuals again. With `--program` it also
compares a new 20-band dielectric calculation to an extension from
14 bands. CPU results using the same two-rank RESPACK program and
the local `Si.pz-vbc.UPF` follow. The errors are maximum absolute
differences over all tested entries.

| QE | Action vs `h_psi` (Ry) | New energies vs full spectrum (Ry) | Extended vs fresh velocities (a.u.) | Six inverse dielectric blocks |
|---|---:|---:|---:|---:|
| 7.4 | $1.14\,10^{-15}$ | $2.88\,10^{-12}$ | $3.21\,10^{-16}$ | $1.12\,10^{-16}$ |
| 7.6 | $1.79\,10^{-15}$ | $3.35\,10^{-12}$ | $4.54\,10^{-16}$ | $3.34\,10^{-16}$ |

The test intentionally uses a short wave basis and an artificial
exclusion window. The measured discrepancies are regression results.
