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

To continue, use a new output directory and name a completed parent.
This works for additional bands in the same spectrum or a longer
spectrum with the **identical frozen prefix**.

```bash
python3 util/scan_bands.py larger-model input.in next --bands 1000 1200 \
  --parent scan/b800 --program build/cuda/src/chiqw/calc_chiqw \
  --launcher "mpirun -np 2 --bind-to none"
```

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
  precision settings require a fresh sum.

For a small integration test, run

```bash
python3 local-tools/test_chiqw_bands.py build/cpu/src/chiqw/calc_chiqw \
  --launcher "mpirun -np 2 --bind-to none"
```

Use the CUDA executable with `--gpu` for GPU screening. Add
`--gpu-reduction` if CuPy is available. The test generates a synthetic
$3^3$ example with one partially filled band. It compares all 16
dielectric blocks with direct calculations after two band extensions
and two cutoff reductions. It checks rejection of an altered wave
function at the last k point and a corrupted checkpoint. On two
CPU ranks the four maximum differences were below $5\times10^{-16}$.
Added 26 December 2026 on `gpu-screening` under GPLv3.
