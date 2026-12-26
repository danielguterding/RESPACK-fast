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
