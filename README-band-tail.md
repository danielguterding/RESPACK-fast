# How much more screening can additional bands produce?

Add a band-tail test to a [matrix-free dielectric probe](README-probe-eps.md).
Start from a completed `scan_bands.py` checkpoint or supply an
[explicit operator and a trial inverse](README-probe-eps.md#using-an-existing-inverse-for-a-different-operator).
Retain the specified wave functions, Fermi level, exclusion rule and
integration settings. The test allows a
larger response sphere **and** any number of further orthonormal empty
states in the same one-particle basis. With checked QE states, [one shifted inverse moment](#using-one-shifted-inverse-moment)
can further tighten the estimate. The optional [tetrahedron geometry](#using-the-other-three-vertices-and-the-occupied-fraction)
test uses the neighboring gaps and partial occupations. The test works for a single charge,
neutral contrast or Hermitian Wannier density matrix. It needs no
eigenvectors of the remaining states.

## Run

Pass either an assumed lower edge or a list of independent
[QE point checks](README-qe-count.md). Give **absolute energies in Ry**
on the QE scale. For example, with a saved inverse at 8 Ry, a target
at 12 Ry and an assumed lower edge of 2.5 Ry, use

```bash
probe_eps_gpu.py scan/b800 more.json --mesh 3 3 3 --cutoff 12 \
    --orbital 1 --gcr 3 --iterations 3 --tail-edge-ry 2.5
```

A numerical residual on the last computed band alone cannot supply
this lower edge. To check the edges from the wave functions and
the Hamiltonian, use the unmodified `qe_nc_beta --hamiltonian`
export and the `qe_band_count.py check` directories for all points.
For instance, on the four-point silicon example with 20 input bands
and a 14-band scan, run

```bash
probe_eps_gpu.py scan/b14 all.json --mesh 3 3 3 --all-products \
    --orbital 1 --tail-qe nc --tail-audit audit/k1 audit/k2 audit/k3 audit/k4
```

The point reports must match the full `dir-wfn` table linked from
the scan, its projection files and the QE export. For a shorter scan
the program replays a successful integer cut test at every point.
For a scan using all input columns it uses the checked floor of the
last complement directly. That last test only concerns the complement
of the retained columns. It need not resolve an energy gap at the cut.

When the scan used an external velocity table, include `--tail-qe nc`
for any test involving the optical point, even with an assumed edge.
The program forms the velocity **source vectors** with the same atomic
phases, derivatives, time reversal and Cartesian rotations as
[the table generator](README-velocity.md). It checks their retained
matrix elements against the velocity file. A table for a truncated
set alone does not determine the missing velocity norm. Kinetic-only
scans use just the kinetic operator. A finite star can be tested
separately with `--q`, which gives a partial contribution.

The probe uses one CuPy device or the NumPy reference with `--numpy`.
The extra projection works on the last target trials and reuses their
final pair of dielectric applications. It keeps an occupied source
table of `occupied * field_batch * final_wave_count` complex doubles,
plus the occupied states, optical vectors if present, field grids
and temporary products. With `--final-batch 0` the entire retained
frame is reused across each compatible group of vertices. A positive
value streams that many retained bands at a time for each tile.
`--batch` limits the initial FFTs. `--field-batch` controls the
additional source storage. See the [probe memory settings](README-probe-eps.md#tiling-the-dielectric-action).

## Reading the result

- The top-level `interval_eV` and `change_eV` refer to the **finite**
  retained sum. The numerical tolerance `--goal-mev` and exit code
  concern its residuals.
- `band_tail.interval_eV` includes both cutoff and further band
  effects. `band_tail.change_eV` gives the change from the original
  finite response including its residual interval. The test also
  includes the new bare density support with `--extend-density`.
- `band_tail.evidence` distinguishes a user assumption from matched
  point reports. Check the per-point energies and `min_gap_Ha`.
  Each direction reports the two strengths, the chosen dimensionless
  trial multipliers and the interval contributions before adding
  the bare interaction. The tail refers to the target cutoff only,
  even when the finite calculation uses `--sweep`.

All inequalities below are exact under the stated hypotheses. This
implementation evaluates numerical FFTs, norms, actions and integrals.
It does not enclose all rounding errors. It freezes the retained
response and requires the extra normalized weights to obey the disk
below, for example by exact static integration. Changes to the low
bands, Wannier functions, charge density, mesh, underlying plane-wave
basis or interaction model need independent tests.

## Two residuals and the omitted transitions

Write $A$ for the retained dielectric on the target sphere, with
$\operatorname{Re} A=(A+A^\dagger)/2\succeq aI$ and $a>0$, as
checked in [the finite calculation](README-probe-eps.md).
Suppose the additional response is $C^\dagger D C$ with
$\operatorname{Re}D^{-1}\succeq I$. For a charge $x$ and arbitrary
trial solutions $y,z$, put
$$
 r=x-Ay,\qquad s=x-A^\dagger z,\qquad
 b=\operatorname{Re}(x^\dagger y+z^\dagger r).
$$
If $E_\pm\ge\|C(y\pm z)/2\|^2$, the real part of
$x^\dagger(A+C^\dagger DC)^{-1}x$ belongs to
$$
 \left[b-\frac{\|r-s\|^2}{4a}-E_+,\quad
       b+\frac{\|r+s\|^2}{4a}+E_-\right].
$$

Indeed the augmented operator
$$
 L\begin{pmatrix}A&C^\dagger\\-C&D^{-1}\end{pmatrix}L,\qquad
 L=\operatorname{diag}(a^{-1/2}I,I)
$$
has Hermitian part at least $I$. Its inverse $W$ satisfies
$\|2W-I\|\le1$ by congruence with $W$. Apply the two-residual
estimate with right hand side $L(x,0)$ and trial columns
$L^{-1}(y,0),L^{-1}(z,0)$. Elimination gives the desired contraction
and residuals $(r/\sqrt a,Cy)$ and $(s/\sqrt a,-Cz)$. Bounding half
the product of their norms by one quarter of their squared norms
and completing the two squares gives the interval.

Both endpoints remain valid independently after replacing $y,z$
by $ty,tz$ for any real $t$, and $E_\pm$ by $t^2 E_\pm$. With
$u=\operatorname{Re} x^\dagger(y+z)$ and $v=\|x\|^2/a$, the lower
quadratic starts at zero with slope $u$. The upper one starts at
$v$ with slope $u-2v+\operatorname{Re}x^\dagger(r+s)/a$.
The values above at one determine the remaining coefficients.
Check zero, one and a useful stationary point clipped to $[0,2]$.
This captures part of the feedback of additional bands without
another response application. Subtract $\|x\|^2$ before applying
the usual outer scales and adding the bare interaction.

## Projecting the fields without the missing states

Use Hartree in this section. Fix an initial state $i,k$ with final
momentum $l=k+q$. Suppose the added states at $l$ are orthonormal,
orthogonal to **all** stored columns and have energies at least
$\mu_l$, above the Fermi level. Put
$$
 f=\mu_l-e_{ik}>0,\qquad d=\min_l\mu_l-\max_k e_{ik}>0 .
$$
No ordering of the omitted bands across vertices is needed.
Write the normalized additional weight as
$w=\int(\Delta-i\eta)^{-1}d\nu$, where $\nu$ is the nonnegative
vertex measure of the clipped tetrahedra, possibly further
reduced by exclusions. Cauchy–Schwarz gives
$$
 |w|^2\le\operatorname{Re}(w)\int\frac{d\nu}{\Delta}
 \le\operatorname{Re}(w)\left(\frac{2}{5 f}+\frac{3}{5 d}\right).
$$
For the last inequality, drop the clipping. The selected barycentric
coordinate $s$ has density $12s(1-s)^2$ after vertex weighting.
Use $\Delta\ge sf+(1-s)d$, convexity of the reciprocal and
$\mathbb E s=2/5$. Let $\alpha$ denote this diameter bound.
Put $w/\alpha$ on the diagonal of $D$, omitting zero weights,
and include the factor $\sqrt{16\pi\alpha/(\Omega N_k)}$ in the
corresponding row of $C$ for the scalar static sum.

For either field $(y\pm z)/2$ form the body source $b$ by multiplying
the initial orbital by the field in real space and transforming it
to the final momentum frame. Use the same phases, reciprocal shifts
and Fourier grid as the retained action. At the optical point also
form $v$, the velocity source times the head amplitude divided by
$f$. Off the optical point use $v=0$. Remove arbitrary linear
combinations of retained states from $b$ and $v$. The code applies
$I-ZZ^\dagger$ once per panel of columns $Z$, including the occupied
states absent from the transition sum. No orthogonality assumption
on these panels enters the inequality.

For added states $u_j$ of gap $g_j$, put
$P=\sum_j(f/g_j) u_j u_j^\dagger$. Then $0\preceq P\preceq I$.
Bessel's inequality bounds the squared sum of the desired amplitudes
by $\|b+Pv\|^2$. The maximum over all positive contractions has a
closed form. Indeed $P^2\preceq P$ gives
$$
 \|b+Pv\|^2\le\|b\|^2+
 \operatorname{tr}\big[P((b+v)(b+v)^\dagger-bb^\dagger)\big].
$$
The projector onto the positive eigenspace attains equality. The
matrix in parentheses has at most one positive eigenvalue. Its
positive part has trace
$$
 \frac{t+\sqrt{t^2+4(\|b\|^2\|v\|^2-|b^\dagger v|^2)}}2,\qquad
 t=\|v\|^2+2\operatorname{Re} b^\dagger v .
$$
This retains interference between optical and regular terms.
Multiply by the squared row scale and sum over all initial
states and vertices to obtain each $E_\pm$.

### Using the other three vertices and the occupied fraction

Add `--tail-geometry` to either probe, with or without a shifted
calculation. This uses the translated final momentum for each initial
point, all the individual audited energy floors when available and
the specified Fermi level. The report lists the extrema and mean of
the **upper bounds** on vertex masses for every partially occupied
band. They need not integrate to the electron count. The bounds allow
the shortest periodic body diagonal as in `ttrhdrn_mkidx`, including
all choices whose squared lengths differ from the minimum by at most
$10^{-12}$ of the largest squared length. The comparison uses rational
arithmetic on the binary64 reciprocal vectors. Check that the diagonal
used is among those reported. The calculation requires a single such
triangulation across the grid, a vertex-weighted
linear tetrahedron integral for the additions and nonnegative reductions
of that integral. It leaves the retained integration rule unchanged.

Write $f_k=\mu_{k+q}-e_{ik}$ for one fixed initial band. The 24
incident tetrahedra of a vertex $k$ give 72 other vertices $j$,
counted with periodic multiplicities. At fixed selected barycentric
coordinate $s$, the other three have equal mean $(1-s)/3$. For
each omitted level with gap $g\ge f_k$, convexity bounds its
inverse gap by the corresponding mixture of
$1/(s g+(1-s) f_j)$. This last expression is concave in $1/f_j$.
For the full vertex measure we may therefore replace the other
three gaps by the harmonic mean of all 72 floors. Use the smallest
of the candidate harmonic means, denoted by $h$.

If $h\le f_k$, use $d=h$ in the rules below. If $h>f_k$, use
$d=f_k$ and set $r=h/f_k$, reduced to at most eight for numerical
stability. With $p(s)=12s(1-s)^2$, the substitution
$t=s/(s+(1-s)r)$ gives
$$
 \int_0^1\frac{p(s)}{s g+(1-s)r f_k}\,ds
 =\int_0^1\frac{p(t)}{t g+(1-t)f_k}
          \frac{r}{[1+(r-1)t]^4}\,dt .
$$
The extra factor is positive and decreasing. Its product with the
reciprocal still has a nonpositive third derivative in $t$, as one
can see by differentiating each factor. Multiply the positive
quadrature weights below by this factor. Their contribution to the
concavity proof still has the required sign since the positive part
of $t(1-2t)$ occurs at smaller $t$ than the negative part.

For fractional occupation the incident tetrahedra need not remain
equally weighted at a given $s$. Use the smallest of the local
and all neighboring gap floors for $d$ instead. For each diagonal
compute the mean vertex mass of the occupied pieces and take the
largest such mass $m$. In one tetrahedron the normalized vertex
measure is uniform barycentric measure multiplied by $4s$.
Duplicating this vertex in a uniform four-dimensional simplex gives
precisely that law by combining its two coordinates. For the five
energies $x_0,\ldots,x_4$ including the duplicate, the occupied
fraction is the fourth divided difference of $(\mu_F-x)_+^4$.
Indeed the fourth derivative off the threshold is
$24\,\mathbf 1_{x<\mu_F}$, whose integral over the simplex gives
the divided difference by repeated integration. Use derivatives
divided by factorials at repeated nodes. A tetrahedron flat at
$\mu_F$ is retained in full for this bound. These steps treat the
binary64 energies as rationals.

Among subsets of a given mass the largest integral of a decreasing
function of $s$ keeps the smallest $s$. To see this, subtract its
value at the cutoff from the integrand and compare the two sides
separately. The function $1/(s g+(1-s)d)$ is decreasing since
$g\ge d$. Take the interval $[0,c]$ with
$6c^2-8c^3+3c^4=m$, rounding $c$ upwards on the $2^{-40}$ grid
using integer comparisons. Apply the same 16-panel rule on this
interval. The integral of $s(1-2s)$ against $p(s)$ remains
nonnegative, since clipping from the right removes the negative
part first. Both modifications therefore preserve the shifted
moment and variance inequalities below. The unshifted projection
bound uses the selected rule at $g=f_k$.

## Using one shifted inverse moment

Add `--tail-steps 8` to a run with `--tail-qe` and `--tail-audit`
to use more information than the omitted projection mass. This
option **narrows the class of extensions**. The new states must be
eigenvectors of the same QE Hamiltonian compressed to the complement
of the retained columns. Use any common number of additions and any
label matching across points. The phase-expanded QE projectors must
match the point audits byte for byte, so use the same backend.

The [optional calculation](util/band_moment.py) applies the QE
Hamiltonian on one representative at a time. It keeps both the
retained band frame or a panel of it and the nonlocal projector
matrix. The additional trial and residual storage grows with
`--field-batch`, `--batch` and the optional `--tail-batch`. Start with one field and a small FFT batch.
These steps are independent of the GCR iterations for the dielectric.
A trial that stalls or encounters nonpositive curvature is still
tested with a fresh residual. For every initial band and field the
program keeps the cheaper of the two diameter bounds, so the result
cannot be worse than projection alone in exact arithmetic.

### Choosing the trial precision and batch size

Both probes accept the following options with a positive `--tail-steps`.
For example, try `--batch 8 --tail-batch 64 --tail-steps 8 --tail-single`
on one charge field with an audited QE export.

* `--tail-batch` controls the number of source rows per Hamiltonian
  application for CG and for the final residual. A value of zero
  (the default) uses `--batch`. The two nonlocal projector matrix
  products use the whole tile. Local-potential FFTs still use at
  most `--batch` rows. With 292 rows, widening this tile from 8 to
  64 changes 37 projector pairs to 5 per application. Iteration
  counts, individual wavefunction FFTs and the number of rows
  tested stay the same. The separate `--gemm-batch` controls the
  dielectric operator.
* `--tail-single` generates CG trials in single precision. Each
  source is normalized in double precision before casting, with a
  zero column left at zero. The trial is rescaled in double
  precision. The retained-space projection, leakage allowance,
  **fresh residual with the audited double-precision Hamiltonian**
  and all subsequent bounds use double precision. This also applies
  to the velocity solve at the optical point. The proof uses the
  measured residual for an arbitrary trial, so no accuracy claim
  about the single-precision iterations is required. This is still
  a numerical check with ordinary floating-point arithmetic.
* Budget extra memory for the wider trial vectors. Single precision
  keeps an additional projector array of approximately
  $8\,n_{\rm projector} n_{\rm pw}$ bytes and a float copy of the
  potential. Compare timings and interval widths on the same input
  before choosing the options for a larger run. The report records
  nondefault choices under `band_tail`.

### Why a single shifted form suffices

For one selected vertex let the actual gap to an omitted eigenstate
be $g\ge f\ge d$. The diameter in the disk argument is at most
$$
 \int_0^1\frac{12s(1-s)^2}{sg+(1-s)d}\,ds
 =\frac{F(z)}d,\qquad z=\frac{2d}{g+d},\qquad
 F(z)=\int_0^1 12s(1-s)^2\frac{z}{2s+(1-2s)z}\,ds .
$$
A positive upper rule $\widehat F$ uses 16 equal panels in $s$, each
with its left endpoint and one interior node. In local coordinates
with moments $m_0,m_1,m_2$ of the density, put the interior weight
$m_1^2/m_2$ at $m_2/m_1$. Put the remaining mass at the left endpoint.
These rational weights integrate degree two exactly. The reciprocal
as a function of $s$ has a nonpositive third derivative. Interpolation
at the left endpoint and twice at the interior node bounds it above
because the error contains the factor $s_{\rm local}(s_{\rm local}
-m_2/m_1)^2$.

The shift $d$ makes $\widehat F$ increasing and concave on $0<z\le1$.
Indeed the second derivative of an integrand without its density is
$$
 -\frac{4s(1-2s)}{(2s+(1-2s)z)^3}.
$$
The cubic denominator is at most one for $s\le1/2$ and at least one
for $s\ge1/2$. Consequently this derivative is at most $-4s(1-2s)$
on both halves. Its upper bound sums to zero by the two exact moments
$2/5$ and $1/5$. Use the right limit at zero. For any source $b$,
write $Q$ for orthogonal projection off the retained columns and
$G=Q(H-e)Q$ on its range, in Hartree. Given upper bounds
$$
 M\ge\|Qb\|^2,\qquad I\ge\langle Qb,(G+d)^{-1}Qb\rangle,
$$
the total weighted squared amplitude is bounded by
$$
 \frac Md\,\widehat F\left(\min(1,2dI/M)\right)
$$
with value zero at zero mass. Apply Jensen's inequality to the
entire spectral measure and use positivity to drop any unwanted
states. The perspective on the right is nondecreasing in both
arguments by concavity, nonnegativity at zero and monotonicity.
The code uses $M=\|b\|^2$ after removing retained combinations.

### Testing the proposed solves

For shift $\sigma=d$ or $0$ set $B=G+\sigma$ and $L=f+\sigma$.
Use unprojected, diagonally preconditioned CG only to suggest a
column $w$. Set $y=(I-ZZ^\dagger)w$ with **all** retained columns
$Z$ and use a fresh residual $r=b-(H-e+\sigma)y$. Let
$\epsilon=\gamma\|w\|$ where
$\|Z^\dagger Z-I\|\le\gamma=2^{-16}$. Then
$\|(I-Q)y\|\le\epsilon$. The point audit also gives a bound
$\rho$ on $\|QH(I-Q)\|$. For $N$ retained columns with individual
residuals bounded by $\eta$ Ry, use
$\rho=(\eta/2)\sqrt{N/(1-\gamma)}$ since $QHZ=Q(HZ-ZE)$.

The actual compressed residual of $Qy$ is
$r_Q=Qr+QH(I-Q)y$ and has norm at most
$\delta=\|r\|+\rho\epsilon$. Completing the square gives
$$
 \begin{aligned}
 \langle Qb,B^{-1}Qb\rangle &=
 \operatorname{Re}\langle Qy,Qb+r_Q\rangle
 +\langle r_Q,B^{-1}r_Q\rangle\\
 &\le\operatorname{Re}\langle y,b+r\rangle+
 \epsilon(\|b+r\|+\rho\|y\|)+\delta^2/L .
 \end{aligned}
$$
This is the required upper moment for $\sigma=d$.

At the optical point first do the unshifted solve for the velocity
source $v_0$ before head weighting. Its trial $y_v$ obeys
$\|G^{-1}Qv_0-Qy_v\|\le\delta_v/f$. For head amplitude $p$, apply
the shifted calculation to the combined source $b+p y_v$. If the
result is $J$, replace it by
$(\sqrt J+\sqrt\alpha\,|p|\delta_v/f)^2$ using the uniform diameter
$\alpha$ and the triangle inequality. This retains the joint
amplitude even as the denominators change from band to band.

### Reusing the residual at all quadrature nodes

Add `--tail-variance` to `--tail-steps N` with $N>0$ in either
probe. This uses the local energy floor $f$ and three real forms
computed from the same trial and residual. It needs no additional
applications of the QE Hamiltonian, occupied projection or CG steps.
The scalar calculation takes the smaller of this estimate and the
first-moment estimate for each field and initial band. The matrix
calculation compares traces of whole upper matrices. Individual
directions in the two matrices can be ordered differently.

For a node $s$ of the positive upper rule put
$$
 D=G-fI,\qquad \ell=(1-s)d+sf,\qquad A=\ell I+sD .
$$
On the complementary subspace $D\succeq0$ and $\ell>0$. For any
real $t$ and trial $y$, we have
$$
 \langle Qb,A^{-1}Qb\rangle
 \ \le\ \frac{\|Qb-st DQy\|^2}{\ell}
               +s t^2\langle Qy,DQy\rangle .
$$
Subtracting the left side gives
$(s/\ell)\|D^{1/2}A^{1/2}(tQy-A^{-1}Qb)\|^2$. If the shifted
solution at $d$ is exact, then $DQy=Qb-(f+d)Qy$. The estimate uses
both the first and the second inverse moments and thus the spectral
variance. For support on $f$ and one other energy, one scalar matches
that second energy at each node and the inequality becomes equality.
The error of the positive quadrature remains.

The program also allows arbitrary inaccurate trials. From the
remeasured residual for $\sigma=d$ take $h=b-r-(f+d)y$.
Then $DQy=Qh-QH(I-Q)y$ and the last term has norm at most
$u=\rho\epsilon$. Define
$$
 \begin{aligned}
 M&=\|b\|^2, & B&=\operatorname{Re}\langle b,h\rangle-u\|b\|,\\
 C&=(\|h\|+u)^2, & V&=\operatorname{Re}\langle y,h\rangle+
             \epsilon(\|h\|+\rho\|y\|).
 \end{aligned}
$$
For $t\ge0$, bound $\|Qb-st DQy\|$ by
$\|b-sth\|+st u$. In the cross term use
$\|b-sth\|\le\|b\|+st\|h\|$. The resulting upper bound is
$$
 (M-2st B+s^2t^2 C)/\ell +s t^2 V .
$$
Choose $t=\max(B,0)/(s C+\ell V)$ when the denominator is positive.
Zero and clipped scales are also valid, with the original quadratic
evaluated at the chosen value. The leftmost node contributes only
$M/d$. Integrating the four coefficients before combining forms
avoids an extra dimension in the matrix storage.

For a matrix source use real symmetric Gram and cross matrices
in $M,B,C,V$. In each additive error term use Frobenius norms
of the corresponding columns and multiply by the identity. In
particular, $C=h^\dagger h+u(2\|h\|_F+u)I$ as a real form. Use
the Euclidean norm of all column leak bounds for $\epsilon$ and
choose $t$ from traces. The same derivation for every unit mixture
proves the matrix upper bound. The optical velocity error is added
as in the first-moment calculation.

## Every real mixture of a density basis

The [subspace probe](README-probe-eps.md#several-densities-and-all-their-cross-terms)
accepts the same `--tail-edge-ry` or `--tail-audit` options,
including `--tail-qe`, `--tail-steps` and `--tail-variance`. It also accepts
[`--all-products` with optional `--extend-density`](README-probe-eps.md#several-densities-and-all-their-cross-terms).
For example,

```bash
probe_subspace.py scan/b800 basis.npy matrix.json --mesh 3 3 3 \
    --cutoff 12 --iterations 3 --tail-edge-ry 2.5 --batch 4 --field-batch 3
```

Read `band_tail.target` and `band_tail.change`. Each contains a real
symmetric center $M$ and radius $R$ in eV. For **every** real
coefficient vector $c$, the corresponding contraction lies between
$c^T(M-R)c$ and $c^T(M+R)c$. This covers signed combinations, cross
terms and dependent input densities. The change includes the
finite source residual. The returned directions give the two
field bounds and the optimized coefficient matrices. The finite
estimate may come from an earlier step. The tail uses the last
target trials.

The additional projection workspace scales with the initial-state
batch times the basis dimension times the number of final plane waves.
By default the initial-state batch is `--batch`. With a positive
`--tail-batch B` and basis dimension $d$, the matrix calculation
groups $\max(1,\lfloor B/d\rfloor)$ initial states to keep all $d$
columns together. Local FFTs in the shifted solve use `--batch`.
The product transforms continue to respect `--field-batch`.
The shifted calculation needs
additional arrays of this size for the trial and residual. Use a
small initial-state batch to limit memory. With a nonzero
`--final-batch` the projection streams the final frame once per
occupied tile, field sign and star arm.

### Matrix bounds for the projected fields

Compute separate positive upper matrices $E_+,E_-$ for the two
field strengths. Sum the Gram matrices over all vertices and arms.
For each arm keep the orbital combinations together. All complex
matrix forms below are restricted to real mixtures by taking
their real symmetric parts.

For the optical term let $B,V$ have as columns the projected
body and scaled velocity sources above. For each mixture the
scalar maximum occurs at an orthogonal projector $P$. The
components $(I-P)Bc$ and $P(B+V)c$ are orthogonal. Multiplying
the second by any phase $\lambda$ preserves their total norm.
With $U_\pm=(B\pm\lambda(B+V))/2$, the result is
$U_+c+(I-2P)U_-c$. Thus for any $t>0$ the Gram matrix is bounded by
$$
 (1+t)U_+^\dagger U_++(1+t^{-1})U_-^\dagger U_- .
$$
Choose $\lambda$ to maximize the real trace of
$\lambda B^\dagger(B+V)$ and balance with the ratio of Frobenius
norms $\|U_-\|_F/\|U_+\|_F$. If one vanishes the other Gram suffices.

With `--tail-steps` the compressed solve bound is applied to
every linear combination of proposal columns, even though the
proposal algorithm itself is nonlinear. For source, trial and
residual matrices $S,Y,R$, combine the leakage bounds in Euclidean
norm $\epsilon$. For a unit mixture, bound the shifted inverse form
by the matrix
$$
 \operatorname{sym}(Y^\dagger(S+R))+\frac{R^\dagger R}{L}
 + I\left(\epsilon(\|S+R\|_F+\rho\|Y\|_F)
 +\frac{\rho\epsilon(2\|R\|_F+\rho\epsilon)}L\right).
$$
This follows from the same compressed residual expansion, retaining
$R^\dagger R$ instead of bounding all of it by a scalar. Take a
single tangent to the concave function $\widehat F$ at the ratio
of traces clipped to $[0,1]$. An intercept $a_0$ and slope $b_0$
give the upper matrix $a_0 S^\dagger S/d+2b_0 I_1$ with $I_1$ the
shifted inverse bound. At the optical point use the same balanced
sum-of-norms inequality with the velocity error matrix
$\alpha(\delta_v/f)^2 p^\dagger p$, for the row of head amplitudes
$p$. Choose one **whole matrix** with smaller trace per initial
state between projection and moment estimates. Entrywise minima
would lose the guarantee for mixtures.

### Optimizing the trial mixtures

For a charge matrix $X$, trials $Y,Z$ and $U=AY,V=A^\dagger Z$,
allow the real coefficient vector $t$ of the trials to differ from
$c$ of the charge. Stack the weighted arms as separate rows for all
cross products. Set
$$
 \begin{aligned}
 F &= \operatorname{Re}(X^\dagger(Y+Z))/2,&
 B &= \operatorname{Re}(X^\dagger(U+V))/(2a)-F,\\
 P &= \operatorname{sym}(Z^\dagger U)+(U-V)^\dagger(U-V)/(4a)+E_+,&
 Q &= -\operatorname{sym}(Z^\dagger U)+(U+V)^\dagger(U+V)/(4a)+E_- .
 \end{aligned}
$$
In $F,B$ take the entrywise real part and keep both coefficient
indices in order. The interval before subtracting the bare term is
$$
 2c^TFt-t^TPt,\qquad
 \|Xc\|^2/a-2c^TBt+t^TQt .
$$
Since these inequalities hold for all $t$, both quadratic penalties
are positive semidefinite. Choose separate linear maps $t=T c$
at the two endpoints. Start at the identity and solve for an
improvement on the positive eigenspace above a relative cutoff
of $10^{-12}$. Reevaluate the proposed maps in the two original
forms. Their validity requires neither a matrix inverse nor a
condition number bound on $P$ or $Q$.

## Verification

The silicon test also uses the 14-band inverse for a separate, explicitly
specified 20-band operator. The original scan manifest is absent. The
fresh 20-band residual interval is compared with the direct sum and the
tail interval is checked against the explicit 169-band calculation.

Run the following command with the CPU build or add `--cupy` to
test device projections. The optional silicon case needs an
installed QE executable, an existing local silicon pseudopotential
and the matching [exporter](README-qe-extend.md). No example
downloads input files.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 local-tools/test_band_tail.py --program build/cpu/src/chiqw/calc_chiqw
python3 local-tools/test_band_tail.py --program build/cpu/src/chiqw/calc_chiqw \
    --pw /path/to/pw.x --pseudo /path/to/Si.pz-vbc.UPF --exporter /path/to/qe_nc_beta
```

Tests cover complex nonnormal responses, both optimized scales,
dependent deflation columns, matrix bounds on signed density mixtures,
time reversal, translated permutations,
panelled projection and larger dense scans. The variance test includes
a sharp two-energy example, incomplete projection with coupling to the
retained frame and the pointwise inequality on complex charge mixtures.
The optional case retains
first 14 and then 20 QE-based columns. For each cut it explicitly
diagonalizes the compressed Hamiltonian and runs an independent
screening calculation with 169 bands, the largest common count in
this example. The example uses a fixed synthetic linear combination
of Bloch columns. It tests the interval within each run. Its orbital
is gauge dependent and its interaction can differ between QE builds.
