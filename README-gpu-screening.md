# GPU screening in `calc_chiqw`

The `gpu-screening` branch adds three independent options to the
[GPU build](README-gpu.md). They default to off. Existing inputs, output
records and the default CPU and GPU precision choices are unchanged.

For the static origin-cell interaction tensor, see the separate
[GPU four-index utility](README-w4-gpu.md). It can use the dielectric
files of either a CPU or a GPU calculation. For cutoff scans,
[reduce an existing static inverse](README-reduce-eps.md) to several
smaller dielectric cutoffs with one GPU. For increasing band limits,
[reuse the static band sum](README-band-scan.md) and compute just the
additional transitions. For [small Fermi-level changes](README-band-scan.md#changing-the-fermi-level),
update only transitions touching partially occupied bands.
For band-cRPA with a nonlocal potential, [read external velocity
matrix elements](README-velocity.md) for the zero-momentum response.
For nearly equal gaps there is an optional [static tetrahedron
integral](README-static-series.md) with a series remainder bound.

| Setting | Operation | Requirements |
|---|---|---|
| `RESPACK_GPU_HEAD=1` | Compute all three kinetic matrix elements at $q=0$ by complex double precision GEMMs. | CUDA or HIP with ZGEMM |
| `RESPACK_GPU_GEMM=fp64` | Accumulate the weighted polarizability directly in complex double precision. | CUDA or HIP with ZGEMM |
| `RESPACK_GPU_INVERSE=1` | Invert each dielectric block with pivoted complex double precision LU and check the full inverse defect. | CUDA with cuSOLVER |

## Build and run

For a CUDA build targeting the L40S, with `nvcc` on `PATH`, run

```bash
git clone -b gpu-screening https://github.com/danielguterding/RESPACK-fast.git
cd RESPACK-fast
cmake --preset native -B build/cuda -DRESPACK_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda --parallel 4 --target calc_chiqw check_gpu_screening
```

Choose the architecture for your own GPU. See the [build notes](README-gpu.md#build)
for compiler versions, CPU requirements and the equivalent HIP command.
Use `flg_fast=1` and `flg_gpu=1` in `&param_chiqw`. Give each MPI rank
one GPU. For a large static calculation, try the following in a fresh
RESPACK run directory with the usual inputs and two allocated NVIDIA GPUs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export RESPACK_GPU_HEAD=1 RESPACK_GPU_INVERSE=1
mpirun -np 2 --bind-to none calc_chiqw < input.in > log.chiqw
```

This example assumes the built executable is on `PATH`. It keeps the
default mixed precision for the polarizability. For a precision check
also set `RESPACK_GPU_GEMM=fp64` and use `fast_fft_sp=0` and
`fast_wfn_sp=0` in `&param_chiqw`. The GEMM option alone leaves FFT
and wave-function precision unchanged. Unset the three environment
variables to restore the parent branch behaviour. For HIP, leave
`RESPACK_GPU_INVERSE` unset. The fused RDNA2 path avoids BLAS. The new
head calculation requires a supported rocBLAS target and `blas` or
`fp64` on those GPUs. An incompatible request stops with a diagnostic.

## What changes during the calculation

At $q=0$, the band FFTs already upload the occupied coefficients $J$
and the virtual coefficients $I$ in double precision. Keep both in
device memory until the three products

$$
H_d=I^\dagger \operatorname{diag}(G_d)J
$$

are ready. Strip the occupied dimension in groups of at most 128
columns to limit temporary storage. The host checks finiteness of the
whole result and recomputes the first, middle and last requested pair
by direct summation for every tile and $k$. A discrepancy above
$10^{-10}$ in absolute value stops the run. The same Fortran code
applies any supplied nonlocal velocity, small-denominator rules and
band selection in both paths. Sampling detects indexing errors but gives no bound
on untested entries.

With `fp64`, for each frequency the device builds
$B_{Gr}=\overline{A_{Gr}} W_{r\omega}$ and accumulates $B A^T$ in
complex double precision. The weights may be complex. The implementation
uses the existing subranges and leading dimensions for overlap with
tetrahedron integration. The head and wings still use their original
frequency-dependent weights.

The inverse uses `Zgetrf` and `Zgetrs` with the identity as the right
hand side. It reconstructs $AX-I$ using a second upload of the original
matrix $A$, and prints $\|AX-I\|_F$ for every block before returning
the inverse $X$. A failed factorization, nonfinite norm or norm above
$10^{-8}$ stops the run. This diagnostic tests the solve for the supplied
matrix. It cannot detect an inaccurate polarizability or a change in
the physical model.

In GPU inverse mode each rank finishes its solves before reusing the GPU
for the next momentum. `flg_async_eps` is disabled and the OpenMP
inversion loops execute serially on the thread that selected the GPU.
Allow approximately $48 n^2$ bytes for three complex double precision
$n\times n$ buffers, plus solver workspace if larger, libraries and any
resident pair buffers. The code releases large cached arrays under
memory pressure. The BLAS norm uses a signed 32-bit length, which
limits $n$ to 46340. Decrease `RESPACK_GPU_TILE_MB` if the pair stage
needs more space. For many small blocks the existing asynchronous CPU
inversion can be faster.

## Checking a build without material data

The optional `check_gpu_screening` target uses a tiny grid, padded
wave functions, a band tile crossing the strip boundary, two complex
frequencies and two disjoint row ranges. It checks all kinetic matrix
elements against scalar sums. It checks the response and both wings
against an independent cyclic cross-correlation in reciprocal space.
On CUDA it also checks a general complex system requiring a row pivot
and expects the singular-matrix test to report `Zgetrf` info 2.

```bash
for prune in 0 1; do
    RESPACK_GPU_HEAD=1 RESPACK_GPU_GEMM=fp64 RESPACK_GPU_INVERSE=1 \
    RESPACK_GPU_PRUNE=$prune build/cuda/src/chiqw/check_gpu_screening
done
```

On a supported HIP device use the corresponding executable with
`RESPACK_GPU_INVERSE=0`. The test reports whether the solve ran.
For a production validation, use identical input files in separate
working directories and compare all inverse dielectric blocks, including
the three at Gamma. Keep the mesh, number of bands, exclusion space,
frequency grid and dielectric cutoff fixed.

## Host memory and MPI counts

The CPU, CUDA and HIP builds share these changes. They require no
extra switches. At Gamma the old root rank held three sets of
directional matrices during inversion, plus two unused square arrays.
The polarization is now reduced onto the root in place. After saving
any band checkpoint, the code converts each block in column order to
the dielectric and then its inverse in the same array. It computes
each reciprocal length once per direction and frequency.

For $n$ reciprocal vectors and $f$ frequencies the main program now
stores $3fn^2$ complex numbers at Gamma. It saves
$16(6f+2)n^2$ bytes of declared arrays on the root during inversion
and $48fn^2$ bytes on the other ranks. For $f=1$ and $n=26296$
these differences are 88.51 GB and 33.19 GB. These are storage counts.
Actual peak memory also includes work arrays, wave functions, MPI,
the program's other phases and any asynchronous processing.

`screening_mpi.f90` passes at most $2^{23}$ complex values per
message for wave-function transfers and susceptibility reductions,
with 64-bit offsets. For example, the old single call to reduce the
three directional static blocks would already exceed a signed 32-bit
element count at $n=26755$. A ring shift now uses
`MPI_Sendrecv_replace` on bounded slices. It needs no second copy
of all the rank's virtual states. Each band pair list is bounded by
the local occupied and virtual buffer sizes. A list which would exceed
the default integer range is rejected. Other limits, including GPU
workspace and the BLAS size limit on a single inverse, still apply.

Test these paths without a GPU, using a CPU build and at least two
MPI ranks. The test deliberately uses short, uneven slices.
It covers point-to-point distribution, broadcast, a circular shift
and the three-direction sum. It also checks the Gamma inverse on
complex matrices with a nonleading head, with and without a plasma term.

```bash
cmake --build build/cpu --target check_screening_mpi
mpirun -np 3 build/cpu/src/chiqw/check_screening_mpi
```

On three CPU ranks the Gamma inverse residuals in maximum norm
were below $2.3\times10^{-16}$. On an artificial $3^3$ mesh the
old and new CPU programs gave identical stored dielectric entries
for all 16 blocks in seven small runs. The comparisons included the
legacy and fast paths, single and double wave functions, one and two
momentum groups, full and constrained screening, and 1 and 50
frequencies. Large reductions may use a different order of addition.

## Source changes

Modified 26 December 2026 on top of `gpu`, under the same GPLv3 license.
The kernels and device selection are in `src/chiqw/chi_gpu.cu`,
`chi_gpu_screening.h`, `gpu_api.h` and `eps_gpu.cu`. The bindings,
dispatch, checks and scheduling are in `chi_fast.f90`, `chiqw.F`,
`eps_async.f90`, `invZGE.F90` and `chi_gpu_stub.c` in the same directory.
Its `CMakeLists.txt` links cuSOLVER in CUDA builds and provides
`local-tools/check_gpu_screening.c` as an optional test.
