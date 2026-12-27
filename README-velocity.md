# External nonlocal velocities in `calc_chiqw`

For scalar band-cRPA runs with `flg_fast=1` the long-wavelength
response can now use a supplied nonlocal velocity. Set

```bash
export RESPACK_VELOCITY_FILE="$PWD/velocity.bin"
mpirun -np 2 --bind-to none calc_chiqw < input.in > log.chiqw
```

Leave the variable unset for the usual kinetic term alone. Use a
fresh calculation directory. This option works with CPU or GPU pair
densities and with either implementation of the kinetic head.
It requires band-cRPA because this path excludes the separate
intraband plasma term. For a [band scan](README-band-scan.md), either supply a single table
covering all cutoffs or extend the table together with the states.
The driver checks the common data when saving and reading checkpoints.

## Physical input

For a Hamiltonian with a nonlocal potential, the transition velocity
contains a derivative of that potential. At each irreducible point
supply two complex Cartesian vectors per band pair, in atomic units.
For final band $i$ and initial band $j$ they are

$$
 p_{ij}=\sum_G \overline{c_{Gi}}\,G\,c_{Gj},
 \qquad d_{ij}=\langle i|\partial_{\boldsymbol k} V_{\rm NL}|j\rangle .
$$

Omit the diagonal $k$ term in $p$. Provide $d$ in the same gauge
and units as $p$, before multiplication by any phase or division by
an energy gap. The code replaces $p$ by $p+d$ in the existing
zero-momentum transition amplitude, retaining the usual energy
denominator, small-gap convention and exclusions. Nonzero momenta
are unchanged. This input differs from the old, inactive
`dat.MAT_NLr_rNL` format.

The table must be computed separately for the actual wave functions
and potential. This interface does not differentiate a pseudopotential.
PAW or ultrasoft calculations may require further terms. Check the
formula for your Hamiltonian before using the option.

## File layout, version 1

Use a native binary stream without Fortran record markers. The
following array shapes are in **Fortran order**, with the first
index changing fastest. All indices in the file are one-based.

| Field | Type and shape | Contents |
|---|---|---|
| Header | int32 `(5)` | Version 1, final bands $N$, initial bands $M$, irreducible points $K$, full points $L$ |
| Star map | int32 `(2,L)` | Irreducible point and time-reversal sign $s$ for each full point in RESPACK order |
| Cartesian maps | real64 `(3,3,L)` | Orthogonal velocity map $R$ including $s$ |
| Matrix elements | complex128 `(3,N,M,2,K)` | Cartesian direction, final band, initial band, kinetic or nonlocal, irreducible point |

In a NumPy writer use `array.tobytes(order='F')` for those shapes.
The size in bytes is $20+80L+96NMK$. Include all bands through the
largest requested final band and all initial bands through the last
partially occupied one. At a full point the code conjugates both
vectors if $s=-1$ and applies $R$ to them. For an operation $S$ on
fractional reciprocal coordinates with reciprocal vectors in the
columns of $B$, use $R=sBSB^{-1}$. In particular, pure time reversal
uses $R=-I$.

The reader checks the version, size, coverage, star indices, reversal
signs and orthogonality. For every requested pair at Gamma it compares
the transformed $p$ against the kinetic element computed by
`calc_chiqw`. The maximum absolute component error must be at most
$10^{-10}$ for double precision wave functions or $3\times10^{-6}$
when stored in single precision. This checks ordering and gauge on
the used pairs. It cannot certify the derivative itself.

Each rank reads the rectangle of its current MPI band block and
releases it after use. This requires at most $96 K N_{\rm block}
M_{\rm block}$ bytes of host memory per rank for the vectors.
With the option disabled no table is loaded. The old inactive zero
array of $48 K N_{\rm total}^2$ bytes per rank has been removed in
both modes.

## Updating a saved kinetic calculation

Given a completed kinetic-only [band scan](README-band-scan.md) and a
version 1 table, update all three directional inverses at Gamma in one
pass over the transition amplitudes. Keep the original scan, wave
functions, projection, `dat.wan` and log in place. Use the weight
helper from the same build. The following example uses one GPU with
CuPy and a uniform $3^3$ mesh.

```bash
python3 util/update_velocity.py scan/b800 velocity.bin corrected \
  --mesh 3 3 3 --weights build/cuda/src/chiqw/calc_chiqw_weights \
  --batch 16 --field-batch 3 --final-batch 1024 --dielectric-columns 1024
test -s corrected/velocity-update.json
python3 util/calc_w4_gpu.py corrected corrected.npz --mesh 3 3 3
```

Add `--cpu` to both utilities for the NumPy reference. `--batch` limits the initial
bands per FFT, `--field-batch` the number of simultaneous wings
(up to six), and `--final-batch` the number of final bands resident
at once (zero means all). Smaller final-band panels repeat part of
the FFT work. `--scratch` selects space for the weight helper.
The full static weight table is held on the host. For $n$ dielectric
rows the output needs $48n^2$ bytes plus record markers and small
auxiliary files. On the device the inverse step uses panels of
$n$ times `--dielectric-columns` entries and a few length-$n$ vectors.
No new dense factorization is needed.

The output directory must be new. In the default mode it links the wave functions,
Wannier data and unchanged finite-momentum folders to the original
source. Treat these links as read-only. Three new static Gamma
records can be used directly for tensor calculations or [cutoff
reduction](README-reduce-eps.md). `velocity-change.npz` contains the
three complex head changes, two sets of wings with a zero in the
head position, and the zero-based head index. Require the completion
file `velocity-update.json` before using the results. It records
input and output fingerprints and the checks below. A failed
calculation may have left partial files in its new folder.

For further band extensions continue from the original kinetic
checkpoint and repeat the update at the new endpoint. To keep the
velocity correction in the running band sum itself, supply
`RESPACK_VELOCITY_FILE` to the native scan from the start.

### Why the change has rank at most two

In one direction write the static symmetrized dielectric as
$A=I+\sum_t w_t b_t b_t^\dagger$, with the volume, sign, exclusion,
integration and spin factors included in $w_t$. The index $t$ runs
over transitions and full-zone points. Let $e$ select the zero
reciprocal vector. The head of $b_t$ is $\overline{p_t}$, where $p_t$
here includes division by the gap. Its change is $\overline{d_t}$
with the same denominator. Write $a_t=(I-ee^T)b_t$. Then

$$
h=\sum_t w_t(2\operatorname{Re}(\overline{p_t}d_t)+|d_t|^2),\quad
c=\sum_t w_t d_t a_t,\quad
r=\sum_t w_t\overline{d_t}\,a_t^\dagger .
$$

At finite broadening $w_t$ may be complex. Computing $r$ as
$c^\dagger$ would give incorrect results. The code combines the
final states with weights $w_t d_t$ and $\overline{w_t}d_t$ for each
initial state and direction before the product FFT. It conjugates the
second result to get $r$. The unchanged body drops out. With
$X=A^{-1}$,

$$
\Delta A=UV,\quad
U=[e\;\;c],\quad V=\begin{bmatrix}r+h e^T\\ e^T\end{bmatrix},
\qquad (A+UV)^{-1}=X-XU(I_2+VXU)^{-1}VX.
$$

Apply this identity to each direction **before** averaging.
The first read of $X$ forms $XU$ and $VX$. It also computes one
dense test vector from each side. The code checks the corresponding
actions of $AX$ and $XA$ with the separately saved susceptibility,
including its SHA-256 fingerprint. The residual limit is $10^{-8}$
in vector 2-norm divided by the greater of one and the reference
norm. For dense output the second read checks the input payload fingerprint
and both updated actions. The solve and update tests use $10^{-9}$.
The two-by-two matrix must have smallest singular value above
$10^{-10}\max(1,\sigma_{\max})$. These numerical checks sample the
inverse and do not certify every entry.

The update uses double precision, the original transition FFT grid,
the selected static quadrature and the source occupation classes.
It checks the kinetic gauge for all off-diagonal pairs in the scan
to $10^{-9}$ in absolute component error. Even a very small solve
residual does not bound errors from a mixed-precision source, FFT
wraparound, or an inaccurate external derivative. Compare a fresh
velocity calculation with the same precision and integration
settings before using this path in a convergence study.

## Compact update of the interaction

If a kinetic four-index tensor already exists, project only the
change. The `--compact` option reads each original Gamma inverse and
its susceptibility once and writes **no** new dense inverse. The
storage for the inverse changes drops from $48n^2$ to $192n$ bytes
for $n$ dielectric rows, excluding file headers and metadata.
The projection needs the original `dat.wan` and the kinetic scan.
It uses just the zero-momentum products and works one full-zone
point at a time on the primitive cell.

```bash
python3 util/update_velocity.py scan/b800 velocity.bin compact \
  --mesh 3 3 3 --weights build/cuda/src/chiqw/calc_chiqw_weights --compact
python3 util/project_velocity.py compact change.npz --orbitals 1-3,6 \
  --field-batch 2 --expand
```

Use the same orbitals, order and primitive `--grid` as the original
kinetic W4 calculation. The grid defaults to the same sufficient
no-alias test. Add `--allow-aliasing` only to reproduce a deliberately
coarse grid. Both utilities take `--cpu` for the NumPy reference.
Use `--source` on the projection command if the kinetic scan has
moved. The script checks the scan manifest, basis files, factor and
Wannier hashes and the overlap of the selected orbitals. It does
not read the dense inverse entries in the projection step. The
`dir-eps` file layout must still be present.

Both ordinary and compact updates save `velocity-factors.npz`.
For one direction the change in the inverse is
$L R=-XU(I_2+VXU)^{-1}VX$. The head change is the $(0,0)$ entry of
this product, so it includes both wings. In compact mode the
checks of the updated actions use the factors directly. There is
no second pass over the inverse. The report's `uniform_change_eV`
is the head contribution to the change in the screened tensor.
The rest can matter even for neutral densities.

Write $F_{ij,G}$ for the Wannier product at Gamma including
$1/|G|$ for $G\ne0$, zero at $G=0$. The regular part of the change
is proportional to
$(FL)_{ij,t}(RF^\dagger)_{t,lk}$ summed over two columns and
three directions. To obtain these small matrices, Fourier transform
the six left columns and the adjoints of the six right rows into
twelve periodic potentials. The momentum sum of the matrix
elements of each potential uses only equal incoming and outgoing
momenta. In a supercell FFT this follows from conservation of the
mesh index modulo each mesh dimension. At fixed momentum the
common Bloch phase cancels in the products. The primitive-cell
calculation therefore also reproduces the same wrapped terms
when using a matching coarse grid.

The output contains two `(6,m,m)` arrays for $m$ selected orbitals
and a real scalar `uniform_eV`. The left array includes the
directional average and unit conversion. Recover the full change
in eV in the same index order as [W4](README-w4-gpu.md).

```python
import numpy as np

with np.load('change.npz') as data:
    m = len(data['orbitals'])
    change = np.einsum('tij,tlk->ijkl', data['left'], data['right'])
    change += data['uniform_eV'] * np.einsum('ij,kl->ijkl', np.eye(m), np.eye(m))
    # With --expand this is also available as data['delta_W'].
```

Add this change once to the **matching** kinetic `W`. The bare
interaction is unchanged. Check the original scan, projection, grid
and label order before adding tensors. The utility records hashes
of the scan, Wannier file and factors. It cannot verify the
provenance of a separate tensor that the caller loads later.

### Independent test of the update

```bash
python3 local-tools/test_velocity_update.py \
  --program build/cpu/src/chiqw/calc_chiqw
```

Use `--cupy` and a GPU executable for the GPU test. The two-rank
CPU test compared general complex changes against two fresh scans,
including a band extension, fractional translations, a changed
Fermi level, a finite excitation window and padded FFTs. The largest
inverse discrepancy was below $2.7\times10^{-14}$ across the two
tests. Every entry of the three-orbital screened tensor agreed to
$4.5\times10^{-16}$ eV. Corrupt inverse and susceptibility data,
a wrong gauge, inconsistent FFT dimensions, a repeated correction
and a singular small system were rejected.

The projected update agreed with the difference of two full
supercell contractions within $1.1\times10^{-15}$ eV on these
CPU tests. They included an orbital permutation and a coarse
rectangular grid. A separate comparison with eleven independent
complex potentials agreed within $1.9\times10^{-15}$ in absolute
value. A damaged factor file and a different parent were rejected.

## Test of the native option

```bash
python3 local-tools/test_chiqw_velocity.py build/cpu/src/chiqw/calc_chiqw \
  --launcher "mpirun -np 2 --bind-to none"
```

For CUDA or HIP give the corresponding executable and add `--gpu`.
The synthetic test supplies different multiples of $p$ in each
Cartesian direction and extends a six-band velocity table to ten
bands in a new file. If $D$ scales only
the head component, the modified dielectric is $I+D(A-I)D$.
The test independently inverts that expression, compares the
three directional inverses and all finite momenta, and rejects
altered input and incorrect kinetic elements. Byte checks cover the
star map, rotations, both ends of the common band range and the
unused suffix. A truncated file also fails. The maximum absolute
difference over 16 blocks on two CPU ranks was below $7\times10^{-16}$.

Added on 26 December 2026 and extended on 27 December 2026 on `gpu-screening` under GPLv3.
