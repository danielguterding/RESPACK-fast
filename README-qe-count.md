# Are there missing bands?

`qe_band_count.py` checks whether a chosen prefix of a scalar
Quantum ESPRESSO band table misses a lower level. A state can have
zero residual even when the solver has skipped the ground state.
Here one additional matrix calculation per irreducible point tests
many possible cuts at once. The result is a list of common cuts for
the [band scan](README-band-scan.md), a lower gap at each point, and
a lower bound on the energy of **any** state orthogonal to the actual
retained vectors. No statement about convergence of a dielectric
matrix follows from counting alone. To check a fixed excitation
window, [reuse the point reports](README-qe-excitation.md) to
limit how many more bands could pass the midpoint test.

## Running the check

Use the same `dir-wfn` and `qe_nc_beta --hamiltonian` export as in
[the empty-band solver](README-qe-extend.md). The wave functions can
also come directly from QE. Use a scalar, nonmagnetic, norm-conserving
calculation on one common FFT grid. The check is optional and never
edits the input or the screening checkpoints.

The following example continues the [small silicon calculation](README-qe-extend.md#run)
using its final 20 states. Take energies in Ry on the absolute QE
scale. The units of the stored eigenvalue file are converted from
Hartree. Use NumPy and SciPy on CPU, or add `--cupy` to `check` for
one double-precision GPU. Independent point jobs may run concurrently.

```bash
set -e
mkdir audit
qe_band_count.py check final nc audit/k1 --k 1 --floor 2 --batch 4 --plan
for k in 1 2 3 4; do
    qe_band_count.py check final nc "audit/k$k" --k "$k" \
        --floor 2 --batch 4 --cupy
done
qe_band_count.py combine final nc counted audit/k* --require-cut 4 14
cat counted/cuts.tsv
```

* `--floor` proposes a lower bound $\mu$ on the complement of **all**
  $m$ input columns. Select it below the expected energy of the first
  omitted state and above the desired shorter cut. A larger table
  than the screening prefix is essential. The required distance from
  $\mu$ is at least $1/256$ Ry and grows with the residual bound.
* `--clip` caps the kinetic energy at $\tau$ in the lower-bound
  calculation. The default puts the shifted local potential at least
  two Ry above zero, subject to rounding. A larger value improves
  the operator bound at the expense of a larger matrix. If a few
  deep sites determine the size, choose a smaller `--clip` and use
  `--lift 2` to handle those sites as additional columns. The
  thresholds must be multiples of $1/1024$ Ry.
* `--plan` reports dimensions and working sizes, without writing a
  result or doing a factorization. It reads the operator and expands
  its projectors. Check the largest working size plus headroom for
  library workspace, cached allocations and temporary arrays. Reduce
  `--batch` to reduce transform storage. The dense factor alone
  requires roughly $32n^2$ bytes for the matrix and factor together.
  The supported ranges include at most 131072 plane waves, 16384 input
  bands, 2048 projectors, 256 points per grid axis and a certificate
  matrix of order 40000. The practical limits depend on device memory.
* A failed Cholesky test is inconclusive. Lower `--floor`, increase
  `--clip`, improve the states or extend the table. Failure of a
  residual check calls for a better solve. A missing cut in the
  output may also indicate an unresolved cluster. `--require-cut`
  makes a missing requested cut an error.
* `combine` requires a report from each point, in any order. It reads
  the input files again to match per-point hashes and checks the
  guard inequalities. `cuts.tsv` contains the minimum **same-point**
  gap and the minimum lower bound on the compressed energy, each
  taken over all points. The former is a direct gap. For a common
  energy interval across all points compare the largest lower endpoint
  with the smallest upper endpoint.
* The exact threshold records are in `intervals.npz`. The array
  `counts` contains successful indices $N$ in increasing order.
  `witness` has axes (cut, point, field). The fields are two
  signed integers $a,b$ in ticks of $2^{-32}$ Ry and the larger of
  their two integer costs. For each point, exactly $N$ eigenvalues
  are below each threshold, with strict separation
  $\lambda_N<a/2^{32}<b/2^{32}<\lambda_{N+1}$. On the complement
  of the stored first $N$ vectors the energy is above $b/2^{32}$.
  `counts.json` records checksums, point-specific residual bounds
  and final floors. Keep the point reports and the exact inputs.
  The output alone cannot reproduce the floating-point measurements.

## What is checked

The result concerns the finite plane-wave Hamiltonian whose entries
are defined by the stored binary64 kinetic and potential arrays,
the phase-expanded binary64 projector columns and the real symmetric
couplings. The program hashes the expanded columns and checks the
operator against four independent QE `h_psi` actions. That comparison
tests the import. It does not bound the discretization or the
difference between independent exports. The arithmetic assumptions
and checks on the numerical norms are given below.

### A lower bound on the last complement

Let $Z$ be the matrix of all stored states, without assuming
orthogonality. Embed the selected plane waves by zeros on the full
grid. Write the Hamiltonian as

$$
 H=T+F^*VF+BDB^* ,
$$

where $F$ maps reciprocal vectors to real space unitarily. Diagonal
couplings enter directly. For a general symmetric atom block, use
the diagonal minorant $d_i=D_{ii}-\sum_{j\ne i}|D_{ij}|$ by the
two-term quadratic inequality. Round each $d_i$ down to a multiple
of $2^{-30}$. This step can weaken the bound for strongly coupled
projectors. The separate residual check always uses the full $D$.

Cap $T$ at $\tau$. Write $A=F^*(\tau-\mu+V')F$ where $V'$ is
the local potential, optionally raised by integers on selected
deep sites. Verify the diagonal strictly above one. The low plane
waves with $T_g<\tau$, the negative projectors and the reciprocal
vectors of the raised sites form $R$. Give them weights
$\tau-T_g$, $-d_i$ and the site increments respectively, accounting
for the dyadic scaling of the site vectors. Let $S$ contain the
reciprocals. Raising a negative-term weight to at least $1/128$ and
omitting positive weights below $1/128$ preserves the lower bound.
Use $P$ and $D_+$ for the retained positive projectors and weights.
Then, on the selected plane-wave subspace,

$$
 H-\mu I\succeq A+P D_+P^* - R S^{-1} R^* .
$$

Set $U=[P,Z]$. Form the smaller matrix

$$
 G=[R,U]^* A^{-1}[R,U]+\mathrm{diag}(0_R,D_+^{-1},0_Z).
$$

For **any** trial matrix $Y$ the sufficient test is

$$
 S-\begin{bmatrix}I\\Y\end{bmatrix}^*G
   \begin{bmatrix}I\\Y\end{bmatrix}\succeq0.
$$

Indeed for $Z^*x=0$ the product $x^*Ru$ is the inner product of
$(A^{1/2}x,D_+^{1/2}P^*x)$ and
$(A^{-1/2}(R+UY)u,-D_+^{-1/2}Y_Pu)$. The test bounds the squared
norm of the second vector by $u^*Su$. Cauchy–Schwarz and maximization
over $u$ give $x^*Hx\ge\mu\|x\|^2$. The kinetic block of $G$ is
filled from Fourier coefficients at difference indices. Only
projectors, lifted sites and retained vectors need individual
transforms. The program never assembles the full grid operator.

### From one floor to many indices

Let $Z^*Z=I+E$, $\|E\|\le g=2^{-16}$ and $R_0=HZ-ZD_0$
with state labels $D_0=\mathrm{diag}(e_i)$. Each column residual
has norm at most $r$ in Ry. At $t\le\mu-2048r$ put $D_t=D_0-tI$.
For labels strictly below $t$ precisely at indices $1,\ldots,N$,
a sufficient test is

$$
 s(t)=\sum_i \frac{r^2}{(e_i-t)^2}\le\frac78.
$$

Use an orthonormal basis $W$ of the final complement. Congruence of
$H-tI$ by $[Z,W]$ gives blocks
$(I+E)D_t+Z^*R_0$, $R_0^*W$ and $C=W^*(H-tI)W\succ0$.
Join this matrix to $\mathrm{diag}(D_t,C)$ by linear interpolation,
with parameter $u$ from zero at the diagonal to one at the full
matrix. The Schur complement times $D_t^{-1}$ on the right is

$$
 I+uE+(uZ^*-u^2R_0^*WC^{-1}W^*)R_0 D_t^{-1}.
$$

Since $\|R_0\|\le128r$, $\|C^{-1}\|\le1/(2048r)$ and
$\|R_0D_t^{-1}\|\le\sqrt{s(t)}$, its distance to the identity
is less than one. The Hermitian path has constant inertia.

For the actual shorter prefix split $Z=[X,Y]$ and project $Y$
orthogonally off $X$. The projected Gram matrix still lies between
$(1-g)I$ and $(1+g)I$, by minimizing $\|Xc+Yb\|^2$ over $c$.
The new residual is the projection of
$R_Y-R_X(X^*X)^{-1}X^*Y$. Its norm is at most $129r$ and each
column norm at most $(257/256)r$, as $\|(X^*X)^{-1}X^*Y\|\le
g/(1-g)$. The same path on this restriction now counts zero
negative eigenvalues. The strict check for both paths is

$$
 (1+g+129/2048)^2 (257/256)^2 (7/8)<(1-g)^2 .
$$

`nc_counts.py` uses integer ticks and rounds each term in $2^{24}s$
up. Suffix minima and prefix maxima bracket the binary labels even
at slightly inverted ties. Each tail beyond the nearest 12 indices
on either side uses the last included distance as a lower bound.
Shorten distances above $2^{30}$ ticks, reject a wrong sign or any
distance within the radius, and require the sum at most $7\cdot
2^{21}$. The largest numerator is $2^{60}$ and the largest sum at
most $2^{38}$. Both endpoints are checked after bisection. The highest
and explicitly required counts also receive an independent rational
check with every label separately.

## Arithmetic and limits

The norm bounds assume ordinary binary64 operations with round to
nearest, classical complex matrix products, no reduced precision and
no consequential underflow or overflow. Cholesky and the linear
solve propose witnesses. The subsequent checks need no bound on
solver conditioning. The JSON files summarize measurements and
hashes. They do not authenticate the hardware or make this a formal
proof of a library implementation.

1. With $u=2^{-53}$ bound a length-$p$ complex inner product error
   by $32pu\|x\|\|y\|$ from the product and summation paths followed
   by Cauchy–Schwarz. For $p\le 2^{17}$ the coefficient is at most
   $2^{-31}$. A measured maximum entry error of $2^{-32}$ in the
   frame Gram matrix first bounds the squared column norms by
   1.00001 on the diagonal, then bounds every exact entry error by
   $2^{-30}$. The frame has at most $2^{14}$ columns.
2. `nc_audit.py` uses three short dense DFTs, independently of
   the FFT backend in the band solver. It bounds $2\pi$ by the
   Machin identity and alternating rational arctangent sums, then
   checks the degree-60 sine and cosine series with remainder below
   $7^{61}/61!$ and argument error at most $2\cdot10^{-20}$. The
   absolute complex coefficient error is below $2^{-50}$. For
   length $l\le256$ the relative 2-norm error is bounded by
   $(32lu+2^{-50})\sqrt l$ by summing component bounds. Multiplying
   three factors gives less than $4.4\cdot10^{-11}<2^{-34}$,
   including inverse scaling. A pair with the local multiplication
   costs below $2^{-33}\|V\|_\infty$ in operator norm.
3. For the atomic action use $L=\sum_{ij}|D_{ij}|\|b_i\|\|b_j\|$
   with $b_i$ the expanded projector columns. The measured value must
   not exceed 16000, so $L<2^{14}$ including rounding. Split long
   inner products into at most 32 strips of length 4096. The partial
   dot coefficient is $2^{-36}$, and the total is below $2^{-35}$
   after adding the strips and using Cauchy–Schwarz. Applying each
   atom block of width at most 256 and the final projector product
   of length at most 2048 adds coefficients $2^{-40}$ and $2^{-37}$.
   Summing absolute products with these factors bounds the total
   atomic action error on a unit vector by $2^{-34}L<2^{-20}$ Ry.
   With kinetic energy at most 128 Ry and local potential and label
   magnitudes at most 64 Ry, the other errors including additions
   are below $2^{-25}$ Ry. Select the least power of two from
   $2^{-19}$ through $2^{-14}$ Ry covering
   $1.00001(r_{\rm measured}+2^{-20}+2^{-25})$ or reject.
4. In the complement check, each Fourier coefficient of the
   reciprocal shifted potential has absolute error below $2^{-34}$
   by the DFT bound and normalized scaling. A full application has
   error below $2^{-33}$, including the potential shifts and
   reciprocals since the denominator is above 1.0001. A lifted site
   uses a power-of-two scale $c$ with $c^2\le N_g<4c^2$ for the
   number $N_g$ of grid points. Its entries are three roots divided
   by $c$, so their relative errors are below $2^{-46}$. The
   compensating inverse weight is $N_g/(c^2 w)$ for integer lift $w$.
   Use $p$ plane waves, $l$ low kinetic coordinates and Frobenius
   norm bound $z$ on the additional columns. The Gram and diagonal
   error allowance is
   $$
   (32pu+2^{-33})z^2+2^{-34}(l+4z+4).
   $$
   This sums the small-block dot product and transform errors,
   $l$ times the entry bound on the kinetic block and twice the
   rectangular-block error. The DFT bounds have slack for the
   site entries, Hermitian averaging and diagonal additions, with
   inverse weights at most 128. Increase the Gram diagonal by the
   next dyadic guard above 1.1 times this allowance.
5. Write $L_0=S-G_{RR}$, $C_0=G_{RU}$ and $B_0=G_{UU}$ including
   the guard. Use the numerical solve $B_0Y=-C_0^*$ only to choose
   $Y$. Recompute the complete quadratic
   $L_0-\mathrm{Herm}[(2C_0+(B_0Y)^*)Y]$ and subtract
   $2^{-14}I$. For inner dimension $b$ charge the two products,
   additions, averaging and shift
   $$
   128u(b+8)\left[1+\|L_0\|_F+
   (2\|C_0\|_F+\|B_0\|_F\|Y\|_F)\|Y\|_F\right].
   $$
   For the resulting matrix $M$ of order $n$ and proposed Cholesky
   factor $J$, measure $\|M-JJ^*\|_F$ afresh and add
   $64u(n+4)(1+\|M\|_F+\|J\|_F^2)$ for that product and subtraction.
   These allowances use the same dot product bound on each matrix
   product. The Frobenius norms are enlarged by a factor 1.00001
   and an absolute $10^{-100}$ for at most $2^{31}$ entries. The
   sum of both allowances and the residual must be below
   $0.999\cdot2^{-14}$. The reported positivity margin is in the
   compressed matrix. The energy gap follows from the integer tests.

## Regression tests

```bash
python3 local-tools/test_qe_band_count.py
python3 local-tools/test_qe_band_count.py --pw "$PW" --pseudo "$SI_UPF" \
    --exporter "$QE_BETA"
```

Append `--cupy` to either command for GPU tests. The synthetic
test includes nonorthogonal lattice vectors, unequal DFT lengths,
nondiagonal couplings and nine lifted sites. It deliberately omits
the ground state in one trial while keeping exact excited states.
The complement test rejects that trial despite residuals below
$10^{-12}$ Ry. The optional [silicon example](README-velocity.md#derivative-and-validation)
uses the same `Si.pz-vbc.UPF` and [band extension](README-qe-extend.md#tests).
For both QE 7.4 and 7.6 the CPU test obtained the following lower
bounds in Ry, rounded down, on this small grid. It compares all
successful cuts against independent full diagonalizations of both
the Hamiltonian and each compressed operator.

| Bands | Minimum direct gap | Minimum energy off the prefix |
|---:|---:|---:|
| 1 | 0.140034 | −0.028000 |
| 4 | 0.185902 | 0.516220 |
| 8 | 0.022272 | 1.015307 |
| 11 | 0.034383 | 1.293169 |
| 14 | 0.060134 | 1.574920 |
