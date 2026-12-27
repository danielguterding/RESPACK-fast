# GPU screening in `calc_chiqw`

The `gpu-screening` branch adds independent options to the
[GPU build](README-gpu.md). They default to off. Existing inputs, output
records and the default CPU and GPU precision choices are unchanged.
The separate [native `calc_w4` symmetry correction](README-w4-gpu.md#native-four-index-symmetry-correction)
is always active when that executable is rebuilt. It affects dielectric
stars that use fractional translations.

For the static origin-cell interaction tensor, see the separate
[GPU four-index utility](README-w4-gpu.md). It can use the dielectric
files of either a CPU or a GPU calculation. To limit device memory
use [streamed columns](README-w4-gpu.md#streaming-a-large-dielectric-matrix)
in the tensor step. For cutoff scans,
[reduce an existing static inverse](README-reduce-eps.md) to several
smaller dielectric cutoffs with one GPU. Use a
[matrix-free probe](README-probe-eps.md) to check a larger dielectric
cutoff for selected interactions and [all intervening cutoffs](README-probe-eps.md#bounding-every-intermediate-cutoff).
To include products beyond the original wave list, use
[`--all-products`](README-probe-eps.md#including-all-fourier-products)
with the probe. To check several densities together, use the [matrix probe for all
real mixtures](README-probe-eps.md#several-densities-and-all-their-cross-terms).
For a conventional static directory or a change to the model, use
[`--operator-spec`](README-probe-eps.md#using-an-existing-inverse-for-a-different-operator)
to take only trial vectors from an old inverse and recompute the
residuals with the specified response. [Benchmark the projection tiles](README-probe-eps.md#timing-the-projection-tiles)
to choose an initial band count per GEMM independently of the FFT batch.
To reuse wave-function transfers between time directions and across
iterations, try [the optional wave cache](README-probe-eps.md#reusing-wave-functions)
with `--state-cache-mib 0` for streaming or a positive storage limit.
For increasing band limits,
[reuse the static band sum](README-band-scan.md) and compute just the
additional transitions. To [generate more empty states](README-qe-extend.md)
at fixed potential use the optional norm-conserving QE solver.
To check a computed prefix for missing lower states, [count the
levels](README-qe-count.md) using the same potential export. To plan
how many bands can pass a fixed energy window, [bound the last
candidate](README-qe-excitation.md) before generating any new states.
The [empty-band tail test](README-band-tail.md) uses these levels to
bound both directions of the change in a charge interaction, including
a simultaneous increase in the dielectric cutoff. With a shifted
trial, [reuse its residual at every quadrature node](README-band-tail.md#reusing-the-residual-at-all-quadrature-nodes)
to retain information on spectral variance. Both probes can
[group more projector products and use single precision for trial solves](README-band-tail.md#choosing-the-trial-precision-and-batch-size)
while measuring fresh residuals in double precision. For the
[dielectric iteration](README-probe-eps.md#single-precision-inside-gcr),
`--gcr-single` uses single precision for search projections with
automatic fallback on slow progress. The optional
[tetrahedron geometry calculation](README-band-tail.md#using-the-other-three-vertices-and-the-occupied-fraction)
uses the energy floors of adjacent vertices and integrates the
partial occupations for the omitted-band bounds.
To bound how far later bands can reverse a
measured decrease, [check passivity](README-w4-gpu.md#can-more-bands-undo-a-decrease)
on the final inverse. For [small Fermi-level changes](README-band-scan.md#changing-the-fermi-level),
update only transitions touching partially occupied bands. The
[occupation utility](README-band-scan.md#matching-the-occupation-rule)
computes a shift for the requested electron count.
For band-cRPA with a nonlocal potential, [read external velocity
matrix elements](README-velocity.md) for the zero-momentum response.
For norm-conserving QE inputs, [generate the table on CPU or GPU](README-velocity.md#generating-velocities-from-quantum-espresso).
If the kinetic scan is already complete, [update only the three
Gamma inverses](README-velocity.md#updating-a-saved-kinetic-calculation).
For a saved kinetic tensor, [project the change directly](README-velocity.md#compact-update-of-the-interaction)
without storing any new inverse matrices.
For nearly equal gaps there is an optional [static tetrahedron
integral](README-static-series.md) with a series remainder bound.
A checked [frozen band interval](README-static-series.md#zero-broadening-for-frozen-bands)
allows zero broadening when all retained transitions are gapped.
A [two-node option](README-static-series.md#two-nodes-for-narrow-gaps)
reduces the host work for weakly dispersing transitions. Its error
bound carries through the static inverse under a positivity condition.

| Setting | Operation | Requirements |
|---|---|---|
| `RESPACK_GPU_HEAD=1` | Compute all three kinetic matrix elements at $q=0$ by complex double precision GEMMs. | CUDA or HIP with ZGEMM |
| `RESPACK_GPU_GEMM=fp64` | Accumulate the weighted polarizability directly in complex double precision. | CUDA or HIP with ZGEMM |
| `RESPACK_GPU_INVERSE=1` | Invert each dielectric block with pivoted complex double precision LU and check the full inverse defect. | CUDA with cuSOLVER |
| `RESPACK_GPU_COLUMNS=1024` | [Limit temporary matrix widths](#column-panels-for-large-static-blocks) during mixed BLAS products, copy-back and CUDA inversion. | CUDA or HIP for staging, CUDA 12 or later for panel solves |
| `RESPACK_FFT_GRID=padded` | [Exclude wraparound](#excluding-fft-aliasing-in-transition-densities) in the transition products. | CPU, CUDA or HIP |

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
and wave-function precision unchanged. Unset the screening options in the table
above to restore the parent branch settings. For HIP, leave
`RESPACK_GPU_INVERSE` unset. The fused RDNA2 path avoids BLAS. The new
head calculation requires a supported rocBLAS target and `blas` or
`fp64` on those GPUs. An incompatible request stops with a diagnostic.

## Running the screening regression suite

The CMake option `RESPACK_SCREENING_TESTS=ON` registers synthetic
tests with CTest and builds the corresponding check executables.
It defaults to off. Start in a shell without RESPACK run settings.
Use Python 3.9 or later with NumPy and SciPy, the usual MPI installation
and two available MPI ranks. With `gfortran` on `PATH`, this includes
three independent tetrahedron tests. None of the synthetic tests
needs a material directory, a pseudopotential or an installation of QE.

```bash
cmake -S . -B build/cpu -DRESPACK_SCREENING_TESTS=ON
cmake --build build/cpu --parallel 2
(cd build/cpu && ctest -L screening --output-on-failure)
```

The CPU suite checks message slicing, the native four-index program,
the band scan, kinetic and external velocities, transitions on padded
grids, cutoff reduction, the response probes, omitted bands and the
end-to-end comparison with direct convolution. To run one test use
`ctest -R '^screening.cpu.band_tail$' --output-on-failure` from the
build directory. For MPI launchers that need initial flags pass a
CMake list, for example `-DMPIEXEC_PREFLAGS="--bind-to;none"` for
Open MPI. The synthetic Python drivers support flags **before** the
program name. `MPIEXEC_POSTFLAGS` applies only to the native MPI test.

For a node with two NVIDIA GPUs, select the architecture and the
Python interpreter for that environment. The following example
targets an L40S and includes CuPy.

```bash
cmake -S . -B build/cuda -DRESPACK_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DRESPACK_SCREENING_TESTS=ON -DRESPACK_DEVICE_TESTS=ON \
    -DRESPACK_CUPY_TESTS=ON -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build/cuda --parallel 2
(cd build/cuda && ctest -L '^(cuda|cupy)$' --output-on-failure)
```

The labels `cpu`, `cuda`, `hip` and `cupy` select independent groups.
The device tests include direct kernel checks, an external-velocity
scan, the two-group MPI grid test and the full screening chain.
`ctest -L kernel --output-on-failure` uses a single visible device.
The GPU cases share a CTest resource lock. Reserve hardware before
launching CTest. A GPU build alone does not register device tests.

On supported AMD hardware configure `RESPACK_HIP=ON` with the HIP
build settings and select `-L hip` for native device tests.
`RESPACK_CUPY_TESTS` is independent of `RESPACK_DEVICE_TESTS`.
Enable it only with a working CuPy installation. It adds device
checks of the Python solvers and probes, and enables the CuPy
reductions in the native device tests. The optional [silicon
calculations](README-band-tail.md) using an installed QE executable
are separate from this synthetic suite.

## Excluding FFT aliasing in transition densities

Set `export RESPACK_FFT_GRID=padded` before launching `calc_chiqw`
to exclude periodic wraparound into **every retained dielectric
component**. This option works for the reference and fast CPU paths
and for the GPU paths. It acts before creating any FFT plans.
The setting on world rank zero is broadcast to all ranks. Leave it
unset or use `legacy` to reproduce the original grid choice. That
choice can represent individual states while aliasing their products.

For a fixed grid use, for example, `RESPACK_FFT_GRID=90x90x90`.
Each dimension must be a positive integer with up to five decimal
digits and factors 2, 3 and 5 only. RESPACK rejects a requested grid
if its work arrays overflow the native integer indices or if the
support test cannot establish sufficient separation. A failed
separation test may be conservative. Check available memory before
increasing a grid. The real-space workspace per state scales as the
product of the three dimensions. This setting only changes the FFT of
the **screening** calculation. The external Wannier products in
[the four-index contraction](README-w4-gpu.md) have a separate grid,
which must also cover the bare Coulomb sphere. Changing the FFT cannot
supply absent bands, plane waves or dielectric vectors.

### Integer support test

Let $G_j$ and $G_i$ be wave indices at $k$ and $k'$ respectively,
with $k+q=k'+s$ in reciprocal coordinates. The code samples
$\overline{I}J$ at $-L$, with the index of $I$ shifted by $-s$.
An incorrect Fourier contribution on grid $n$ would require

$$
 D=G_j-G_i+s+L=\operatorname{diag}(n)m,\qquad
 m\in\mathbb Z^3\setminus\{0\}.
$$

For each integer normal $u$ the extrema of $u^TD$ are sums of
individual extrema over the actual wave and dielectric index lists.
Take both signs, all $k,q$ and the MPI maximum across q groups to
bound $|u^TD|$ by $h(u)$. Three coordinate normals give a box $d$.
The grid has to cover the individual lists without collisions and
satisfy $2n_i>d_i$ on every axis. This leaves 13 possible nonzero
$m$ up to sign, with entries in $\{-1,0,1\}$. Exclude each by the
box or by the strict inequality

$$
 |u^T\operatorname{diag}(n)m|>h(u).
$$

For a skew lattice, useful normals come from $B^TB\operatorname{diag}(n_0)m$
with reciprocal columns $B$ and starting grid $n_0$. These vectors
are scaled to maximum absolute component 4096 and rounded once.
Only the proposal uses floating point. The bounds and final comparisons
are integer operations. The automatic choice starts at the original
grid enlarged to cover the individual lists. If any test fails, advance
each axis still within the box to the next supported length. This
terminates by the time the grid exceeds the whole box. It need not
find the cheapest grid.

The log records the original dimensions, individual-list minima,
box spans, all 13 shifts with normals and bounds, and the final grid.
[Band scans](README-band-scan.md) check the inequalities again and
record them in `band-sum.json`.

### Testing an aliased example

```bash
python3 local-tools/test_transition_grid.py build/cpu/src/chiqw/calc_chiqw \
  --launcher "mpirun -np 2 --bind-to none" --two-groups
```

Build `calc_chiqw_weights` alongside `calc_chiqw`. For CUDA or HIP
pass the corresponding binary and `--backend cuda` or `--backend hip`.
The fixture has a genuine collision $3-(-3)+2=8$. It checks the
inverse and its adjoint on all 16 blocks against an independent
larger-grid operator and compares the padded calculation with another
rectangular grid. A second fixture checks that the projected bounds
allow an $8^3$ grid even though each coordinate span reaches 9.
The tests also cover invalid sizes and changed band-scan settings.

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

The full-width inverse uses `Zgetrf` and `Zgetrs` with the identity as the right
hand side. It reconstructs $AX-I$ using a second upload of the original
matrix $A$, and prints $\|AX-I\|_F$ for every block before returning
the inverse $X$. A failed factorization, nonfinite norm or norm above
$10^{-8}$ stops the run. This diagnostic tests the solve for the supplied
matrix. It cannot detect an inaccurate polarizability or a change in
the physical model.

In GPU inverse mode each rank finishes its solves before reusing the GPU
for the next momentum. `flg_async_eps` is disabled and the OpenMP
inversion loops execute serially on the thread that selected the GPU.
In full-width mode allow approximately $48 n^2$ bytes for three complex double precision
$n\times n$ buffers, plus solver workspace if larger, libraries and any
resident pair buffers. The code releases large cached arrays under
memory pressure. The BLAS norm uses a signed 32-bit length, which
limits $n$ to 46340. Decrease `RESPACK_GPU_TILE_MB` if the pair stage
needs more space. For many small blocks the existing asynchronous CPU
inversion can be faster.

## Column panels for large static blocks

Set `RESPACK_GPU_COLUMNS=1024` to limit the width of three temporary
arrays. Use a positive integer up to 65536. The value 0 or an unset
variable keeps full-width operations. The option never truncates the
reciprocal sphere or skips a column. For example, on CUDA 12 or later
with the static input above, start with

```bash
export RESPACK_GPU_HEAD=1 RESPACK_GPU_INVERSE=1
export RESPACK_GPU_COLUMNS=1024 RESPACK_GPU_TILE_MB=6000
export RESPACK_GPU_GEMM=blas
mpirun -np 2 --bind-to none calc_chiqw < input.in > log.chiqw
```

* For mixed precision BLAS products compute the result of the complex
  single precision GEMM in column panels. The second operand is a view
  into the original matrix with its original leading dimension. Each
  panel is added to the same double precision susceptibility. Convert
  each block of at most `kc` transition rows to single precision once
  for all frequencies. The original double precision tile stays
  available for the Gamma wings. The `fp64` path already writes
  directly into the susceptibility. This option leaves the
  experimental FP16 and fused products unchanged.
* Copy back the response through at most one panel of pinned host
  memory per rank, for all precision choices. The zero-momentum
  operation still replaces the destination and finite momenta add to
  it. These first two features are available in CUDA and HIP builds.
* In GPU inverse mode use the
  [cuSOLVER](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdnxgetrf)
  64-bit interface with `CUSOLVER_ALG_1` for its smaller LU workspace.
  This combination requires a CUDA build with toolkit 12 or later.
  Factor once. Solve for successive columns of the identity and stage
  the resulting inverse in ordinary host memory. Upload the original
  dielectric again in place of the factors. Check every column of
  $AX-I$ and combine the panel norms by `hypot` to obtain the full
  Frobenius norm. The input on the host is replaced only after the
  same $10^{-8}$ test passes. The width is reduced if necessary so
  the number of entries in one norm fits a signed 32-bit integer.

For $n$ reciprocal vectors, $f$ frequencies and width $c\le n$, device
storage for the susceptibility is still $16fn^2$ bytes. The single
precision GEMM result uses $8nc$ bytes. For a call with $m$ transition
rows and block length $k=\min(m,\mathtt{kc})$, the converted tile
uses $8nk$ bytes instead of $8nm$. For example, with $n=40479$,
$m=16384$ and $k=2048$ this buffer drops from 4.94 to 0.62 GiB.
The weighted operand uses a further $8nk$ bytes. The pinned host transfer buffer
uses $16nc$ bytes. The inverse stage uses one device matrix of $16n^2$
bytes, one $16nc$ panel and another allocation of the larger of $16nc$
and the queried LU device workspace. It also needs a $16n^2$ host
result plus any solver host workspace. The log prints the queried
sizes in bytes. Pivots, library state, FFT plans, cached allocations
and band tiles also use memory. The response and inversion happen
at different times.

For example, at $n=40479$ with 1024 columns, the three full inverse
arrays would occupy 73.25 GiB. One matrix and two panels occupy
25.65 GiB, before extra workspace. Check the actual free memory and
the pair stage separately. Panels increase host transfers and may
slow a calculation that already fits. Very large problems still need
sufficient host memory and a compatible Fortran file reader.

## Checking a build without material data

The optional `check_gpu_screening` target uses a tiny grid, padded
wave functions, a band tile crossing the strip boundary, two complex
frequencies and two disjoint row ranges. It checks all kinetic matrix
elements against scalar sums. It checks the response and both wings
against an independent cyclic cross-correlation in reciprocal space.
On CUDA it also checks a general complex system requiring a row pivot
and a 67-column matrix with multiple pivots. A singular-matrix test
expects `Zgetrf` or `Xgetrf` info 2.

```bash
for prune in 0 1; do
    RESPACK_GPU_HEAD=1 RESPACK_GPU_GEMM=fp64 RESPACK_GPU_INVERSE=1 \
    RESPACK_GPU_PRUNE=$prune build/cuda/src/chiqw/check_gpu_screening
done
# CUDA 12 or later. Include a short final panel and the mixed product.
for mode in fp64 blas; do
    RESPACK_GPU_HEAD=1 RESPACK_GPU_GEMM=$mode RESPACK_GPU_INVERSE=1 \
    RESPACK_GPU_COLUMNS=3 NVIDIA_TF32_OVERRIDE=0 build/cuda/src/chiqw/check_gpu_screening
done
```

On a supported HIP device use the corresponding executable with
`RESPACK_GPU_INVERSE=0`. The test reports whether the solve ran.
For a production validation, use identical input files in separate
working directories and compare all inverse dielectric blocks, including
the three at Gamma. Keep the mesh, number of bands, exclusion space,
frequency grid and dielectric cutoff fixed.

## End-to-end test from a clean checkout

[The integration test](local-tools/test_screening_chain.py) creates
scalar complex wave functions on a $3^3$ mesh with one partially
occupied band. It uses the same three orthonormal columns for the
Wannier records and the cRPA exclusions. It generates an anisotropic
test velocity, applies the static series, moves the Fermi energy by
0.45 eV at eight bands, adds bands 9 and 10 and reduces the cutoff
from 2.71 to 1.64 Ry. It compares all 16 dielectric matrices with a
fresh calculation on the CPU at the final parameters. It then
streams the orbitals and inverse panels to compute all 81 complex
entries of both tensors in a permuted orbital order.

A second implementation forms each product density by a direct
sum of shifted reciprocal coefficients on a zero-padded grid, with
no FFT or periodic wrap. It contracts against the direct CPU
dielectric matrices, including all three Gamma directions and the
reversed members of the 13 other stars. Every comparison must pass
the absolute tolerance of $10^{-10}$ in the respective units.

Use Python 3.10 or later with NumPy, and an MPI launcher suitable
for the machine. Run from the checkout with a built `calc_chiqw`.
The CPU test also works with a GPU-linked executable.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 local-tools/test_screening_chain.py build/cpu/src/chiqw/calc_chiqw \
    --launcher "mpirun -np 2 --bind-to none"
```

For the full CUDA test use a CUDA 12 or later build, CuPy and one
device per MPI rank. This exercises the FP64 response, kinetic
matrix elements, inverse and residual in three-column panels, then
the [streamed cutoff reduction](README-reduce-eps.md#reducing-large-matrices-in-column-panels)
and four-index calculation on one GPU.

```bash
python3 local-tools/test_screening_chain.py build/cuda/src/chiqw/calc_chiqw \
    --launcher "mpirun -np 2 --bind-to none" --backend cuda --cupy --schur-columns 3
```

For HIP use `--backend hip` with the corresponding executable.
This keeps the CPU inverse. Omit `--cupy` to run the final reduction
and contraction with NumPy on either platform. No material files
are needed. The test works in a temporary directory.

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
`transition_grid.f90`, `eps_async.f90`, `invZGE.F90` and
`chi_gpu_stub.c` in the same directory.
Its `CMakeLists.txt` links cuSOLVER in CUDA builds and provides
`local-tools/check_gpu_screening.c` as an optional test.

## Reproducing early validation builds

The branch history includes the exact sources of the earlier CUDA
experiments. Use the branch tip for new calculations. The old builds
used different interfaces, had more restrictive input assumptions and
predate subsequent fixes. They are kept for comparison only.

Each row identifies a complete Git tree. For example, use
`git worktree add --detach ../respack-early 1bf4b6640867`
to inspect the original inverse path without changing a current build.
Use a full clone for these historical checks. No run data or binaries
are needed to extract the source.

| Validation build | Revision | Change under test |
| --- | --- | --- |
| 2518 | `c2e8e92e0145` | Static Gamma head |
| 2527 | `1bf4b6640867` | Checked inverse |
| 2556 | `18541ef25b06` | Incremental susceptibility |
| 2606 | `c32e7bf2f3dc` | Nonlocal velocity |
| 2642 | `71e7719a8e74` | Larger band windows |
| 2792 | `204540fcec04` | Occupation threshold update |
| 2843 | `e041240ee44a` | Failed to compile because a fixed-form string exceeded column 72 |
| 2844 | `ed90da2c9aab` | Static tetrahedron integral, compiled after shortening the diagnostic |
| Port 1 | `dcfc8cf0504a` | CUDA kernels before adding the test target |
| Port 2 | `5b2dd5f3c941` | Same kernels with the test target |
| Four-index preview | `89cc1b7de33c` | First GPU contraction script |

The first eight snapshots were reconstructed from the generated build
sources on `ae97867`. The two ports and the four-index preview use
`293eaa1` as their base. The original source bytes are preserved,
including fixed-form formatting. The history merge retains the maintained
implementation and adds only this index to the working tree.
