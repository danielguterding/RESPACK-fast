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

## Test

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

Added on 26 December 2026 on `gpu-screening` under GPLv3.
