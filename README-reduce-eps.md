# Dielectric cutoff scans from one static run

`reduce_eps_gpu.py` computes the inverse dielectric matrix at smaller
cutoffs without repeating the sum over transitions. It reads a completed
static `calc_chiqw` output. It works with either CPU or GPU screening.
For a run at 12 Ry on a Gamma-centered $3\times3\times3$ mesh, try

```bash
python3 util/reduce_eps_gpu.py /path/to/run cuts --mesh 3 3 3 --cutoffs 8 5
python3 util/calc_w4_gpu.py cuts/e8 local8.npz --mesh 3 3 3 --orbitals 1-3
python3 util/calc_w4_gpu.py cuts/e5 local5.npz --mesh 3 3 3 --orbitals 1-3
```

CMake installs both scripts together. The default uses CuPy on one
GPU. For a small NumPy test add `--cpu` to each command. Allow room on
the device for the original complex double matrix, the extracted
blocks, the linear solve with multiple right hand sides, and its
workspace. Reducing through intermediate steps can save memory when
the discarded block would be very large.

Use an output directory that does not exist. Each cutoff gets a new
`dir-eps` and links to the original `dir-wfn` and, if present, `dir-wan`.
Keep the original files in place. Treat all links as read-only.
The [four-index utility](README-w4-gpu.md) reads these directories
directly. `cuts/reduction.json` is written at completion and contains
the sequence of block sizes, residual norms and SHA-256 digests of
the new inverse records. A failed operation may leave partial files.

## Why the reduction works

At fixed lattice, energy bands, wave functions, integration parameters
and cRPA exclusions, the dielectric matrix for the smaller sphere is
the principal block $A_{LL}$ of the larger one. Let $X=A^{-1}$ and
let $H$ index the discarded plane waves. Solve $X_{HH}Y=X_{HL}$. Then

$$
 X\begin{pmatrix} I \\ -Y\end{pmatrix}
 = \begin{pmatrix} X_{LL}-X_{LH}Y \\ 0 \end{pmatrix}.
$$

Multiplying by $A$ proves $(A_{LL})^{-1}=X_{LL}-X_{LH}Y$ whenever
the indicated inverses exist. Simply taking $X_{LL}$ retains the
screening through $H$. This identity also holds for complex
nonsymmetric matrices. Apply it separately to the three directions
at Gamma, before any average. For a sequence of cutoffs each step
uses the immediately preceding reduced inverse.

## Reducing large matrices in column panels

Set `--dielectric-columns` to a positive integer when the full inverse
and the extracted blocks would exhaust device memory. For example,
to reduce a static 32 Ry calculation in two steps, use

```bash
python3 util/reduce_eps_gpu.py /path/to/run cuts --mesh 3 3 3 \
    --cutoffs 28 24 --dielectric-columns 1024
```

The first pass gathers only the discarded columns $X_{LH},X_{HH}$
on the device. It factors $X_{HH}$ once by pivoted complex LU.
A second pass gathers retained columns, solves the corresponding
right hand sides in panels and writes the result in column order.
Retained and discarded indices may interleave. Both passes check
the complete record and must give the same SHA-256 digest of the
decoded complex entries. A step that drops no modes needs one
read and no solve. The next step reads the file just written.

For $n$ initial columns and $r$ discarded columns the persistent
matrix storage on the device is $16(nr+r^2)$ bytes, including
the original discarded block for the full residual. Add the
factorization workspace, pivots, panel buffers and library
allocations. With $n=40479$ and $r=7363$ the persistent matrices
take 5.25 GiB. Narrow cutoff steps reduce the storage for $r$ at
the cost of additional disk traffic. The host also uses panels.
A width of zero keeps the original full-matrix path.

The panel solve uses `cupyx.scipy.linalg` on the GPU. The CPU
panel reference uses SciPy. Compare with the direct inversion
of the restricted dielectric using `local-tools/test_reduce_eps_gpu.py`.
For the [full screening test](README-gpu-screening.md#end-to-end-test-from-a-clean-checkout)
add `--schur-columns 3` to exercise the solve with short panels.

## Scope and checks

* Use descending positive cutoffs in Ry strictly below the original
  value. A cutoff must leave at least one plane wave per momentum.
  Avoid thresholds on a reciprocal shell. The script tests the
  distance to the requested threshold and uses $|q+G|^2\le E$ in
  the ordering of `make_KG0`.
* Use the same input conventions as [the tensor utility](README-w4-gpu.md).
  The source must have a single static frequency and respect the
  wavefunction cutoff. In particular, keep the same response basis
  and data on every retained mode. A different band count, projected
  subspace, frequency or broadening requires new screening data.
* The solve must pass $\|X_{HH}Y-X_{HL}\|_F\le
  10^{-10}\max(1,\|X_{HL}\|_F)$. This residual measures the solve.
  Ill conditioning can still amplify errors. Recheck a sample against
  independent calculations at lower cutoffs. Points from the same
  source are correlated and inherit any errors in it.

Run `python3 local-tools/test_reduce_eps_gpu.py` for a direct
comparison against independent inversions, a test of the separate
Gamma directions through the four-index reader, continuation records
and invalid inputs. Added 26 December 2026 on `gpu-screening` under GPLv3.
