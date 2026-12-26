# Reuse a static cRPA band sum

Use `scan_bands.py` to test increasing empty-band cutoffs at fixed
screening parameters. It runs `calc_chiqw` once per limit, preserving
the polarizability before inversion. Later runs evaluate only the added
transitions. The script works with the CPU, CUDA and HIP builds on
`gpu-screening`. A normal invocation of `calc_chiqw` leaves checkpointing
disabled.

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
