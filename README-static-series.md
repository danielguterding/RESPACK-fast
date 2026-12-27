# Static tetrahedron weights

For a single zero frequency and positive broadening, use
`RESPACK_STATIC_SERIES=1` with `flg_fast=1` to integrate the static
transition weights by a convergent expansion. This can help when
the four transition gaps are close and differences of logarithms
are sensitive to roundoff. It uses the original tetrahedra and
both Fermi cuts. It works in the CPU weight stage of both CPU
and GPU calculations. The default is off.

```bash
export RESPACK_STATIC_SERIES=1
mpirun -np 2 --bind-to none calc_chiqw < input.in > log.chiqw
```

Set `Num_freq_grid=1` in `&param_chiqw`. Look for
`static tetrahedron series enabled`. Use the same setting throughout
a [band scan](README-band-scan.md) and when comparing direct and
reweighted Fermi levels. Calculations with a separate intraband
term retain its existing implementation.

## Zero broadening for frozen bands

A fast band-cRPA run can evaluate the static limit directly when
the only transitions with a small or vanishing gap lie entirely
within the fully projected part of the target space. Declare that
part as one inclusive, one-based interval of **Bloch bands**. For
example, for a calculation where bands 4 through 6 belong to the
target at every k point, set

```bash
export RESPACK_STATIC_SERIES=1
export RESPACK_STATIC_FROZEN_BANDS=4:6
```

and in `&param_chiqw` use `flg_fast=1`, `flg_cRPA=1`,
`Num_freq_grid=1` and `Green_func_delt=0.d0` in eV. This also
works at positive broadening below the checked gap. The range is
an explicit assertion about the physical subspace. Its membership
does not follow from a small band gap alone.

The code checks all of the following before a band extension changes
the offset into the wave function file.

* Every declared band has weight within $10^{-10}$ of one at every
  k. The calculation uses exactly one for these weights, removes
  spurious imaginary parts up to $10^{-10}$ and caps overshoots of
  at most $10^{-10}$ at one elsewhere. Larger defects, negative
  weights and nonfinite values stop the calculation.
* The fully occupied, partially occupied and empty classes are
  consecutive. Over **all** initial and final bands through
  `N_CALC_BAND` outside the frozen square, the minimum final energy
  minus maximum initial energy for each pair must exceed the
  broadening. This sufficient condition deliberately ignores
  momentum restrictions, energy cutoffs and Fermi clipping. It
  implies a strictly positive gap on each surviving tetrahedron
  since its energies are affine. All partially occupied bands
  must therefore be in the declared window.
* The log reports `static frozen bands`, the minimum retained gap,
  the broadening in Hartree and the largest frozen projector defect.
  Every MPI rank receives the same range. The scan driver checks
  it against the requested settings.

Pairs inside the square have zero weight and bypass the quadrature
and optical division. All other pairs still go through both Fermi
cuts. This is a choice of exact exclusion for the declared bands.
It changes the model if the supplied orbitals only approximately
span those bands. Use the same choice at every width, including
the reference run. No change to a previously saved inverse is made.
A zero width without the checked range is rejected.

For a zero-width [matrix-free probe](README-probe-eps.md), build
`calc_chiqw_weights` and the Python tools from the same commit.
The private stream carries and echoes the frozen band indices only
when requested. The helper validates the spectrum again. A scan
replay reads the setting from its manifest. An explicit trial
specification instead takes an optional `"frozen_bands": "4:6"`
field with `"integration": "series"` or `"moments"`. The width
still comes from `dir-eps/dat.ttrhdrn`.

The synthetic regression exercises the partially occupied case,
positive and zero widths, invalid inputs, band extension, Fermi
shift, every column of the inverse and its adjoint. Use

```bash
ctest --test-dir build/cpu -R static_frozen --output-on-failure
```

## Formula

Let $d_i$ be the four gaps on a clipped piece, $\eta>0$ the
broadening, and $\lambda$ barycentric coordinates on a unit
tetrahedron of volume $1/6$. Put $c=(\min d+\max d)/2$,
$z=c-i\eta$ and $t_j=(c-d_j)/z$. The contribution at vertex $r$
before the signs and clipping volume is

$$
 \int \frac{\lambda_r}{\lambda\cdot d-i\eta}\,d\lambda
   = \frac{1}{z}\sum_{k\ge0}\frac{k!}{(k+4)!}
                  h_k(t_1,t_2,t_3,t_4,t_r).
$$

Here $h_k$ is the complete homogeneous symmetric polynomial. In
the geometric expansion, integrating a monomial of degree $k$
against $\lambda_r$ cancels the multinomial denominator and leaves
the multiplicity $1+\alpha_r$ for a monomial with exponent $\alpha_r$
at that vertex. Repeating $t_r$ once supplies this multiplicity.
At equal gaps the value is $1/(24z)$. The caller multiplies by
$-2$ for the two static signs and by the clipped volume fraction.

The routine bisects the edge with greatest gap separation until
$\rho=\max |t_j|\le1/4$. It maps the vertex integrals of the two
half-volumes back to the original coordinates. It then chooses the
degree $p\le25$ so $\rho^{p+1}\le2^{-52}$. In exact arithmetic
the absolute truncation error is bounded by

$$
 2^{-52} \int \frac{\lambda_r}{|\lambda\cdot d-i\eta|}\,d\lambda.
$$

This bound follows pointwise from the remainder of the geometric
series. It excludes finite-precision errors and any error in the
tetrahedra, occupations or input energies. Very small broadenings
can require many subdivisions. A recursion depth above 72 or
more than one million visits for a single clipped piece stops
the calculation. The routine also rejects nonfinite inputs and
clipped gaps below $-10^{-12}$ Hartree.

## Two nodes for narrow gaps

For an optional faster approximation to the static integral, set both

```bash
export RESPACK_STATIC_SERIES=1
export RESPACK_STATIC_MOMENTS=1
```

Look for `static tetrahedron moments enabled`. Both options default
to off. Set them at the start of a [band scan](README-band-scan.md).
The scan checks the log as well as the environment. The companion
weight generator takes the same rule from the scan when applying the
response or updating the optical velocity. Reweighting the Fermi level
uses the same rule on both sets of clipped pieces.

On each piece let $d$ and $h$ denote the minimum and maximum gaps.
The code uses two Gauss nodes per vertex when
$d\ge\eta>0$, $64(h-d)\le d$, $d\ge10^{-70}$ and $h\le10^{70}$
in Hartree. The last two tests protect the floating-point power
sums. Other pieces go through the series. A pair with the initial
band strictly below and the final band strictly above their
respective thresholds can skip both identity cuts for either rule.

### Formula and error

Normalize the vertex integral by multiplying by 24. This is the
expectation $w$ of $1/(X-i\eta)$ for the linear gap $X$ under a
uniform simplex measure with **five** knots. Repeat the gap at
the vertex under consideration. This follows by merging the two
coordinates with the same knot, or from the monomial expansion above.
With mean $\mu$, central knot sums $S_j=\sum_i(d_i-\mu)^j$ and
central moments $m_j$ of $X$, the same expansion gives
$$
m_2=S_2/30,\qquad m_3=S_3/105,\qquad m_4=(S_2^2+2S_4)/560.
$$
For $m_2>0$ the two-node result is
$$
 c=\mu+m_3/m_2,\qquad
 w_2=\left(\mu-i\eta-\frac{m_2}{c-i\eta}\right)^{-1}.
$$
At zero variance use the constant integrand. Divide by 24 to recover
the vertex integral. The implementation uses centered differences
before rounding the mean. It needs neither a root finder nor logarithms.

To see the positivity and the error bound, compress multiplication
by $X$ to the orthonormal pair $1,v=(X-\mu)/\sqrt{m_2}$. The diagonal
of the compression is $(\mu,c)$ and the off-diagonal is $\sqrt{m_2}$.
Its eigenvalues lie in $[d,h]$. Thus $w_2$ averages two resolvents
with nonnegative weights. Let $B$ be the compression to the full
orthogonal complement of the constant. Eliminating that complement
in the exact resolvent replaces $1/(c-i\eta)$ in the formula by
$\langle v,(B-i\eta)^{-1}v\rangle$. Expand this last resolvent
around $c$ through first order. The linear term averages to zero.
The quadratic remainder is bounded by $\|(B-c)v\|^2/d^3$. Hence
$$
 |w^{-1}-w_2^{-1}|\le
 \frac{m_4-m_2^2-m_3^2/m_2}{d^3}
 \le \frac{(h-d)^4}{490\,d^3}.
$$
For the numerator, project $Xv$ off both basis vectors and
multiply its squared norm by $m_2$. For the last inequality, sort
the five knots. Write $a,b,c',e$ for the four consecutive spacings
and $R=a+b+c'+e$. Let $A,B',C$ be the power sums of orders 2, 3,
4 of the five **centered knots multiplied by five**. Multiplying
$m_2(R^4/490-m_4+m_2^2)+m_3^2$ by 82687500000 gives
$$
 225000 A R^4-119 A^3-630 A C+480(B')^2.
$$
All 84 coefficients in the spacings are nonnegative. The
[integer check](local-tools/test_static_moments.py) expands this
identity over all $4^6$ ordered choices of spacings. The only zeros
are $b^6$ and $(c')^6$. A two versus three split between the
endpoints attains the moment bound.

Both inverse real parts are at least $d$ by Cauchy–Schwarz. Therefore
$$
 |w-w_2|\le\epsilon\sqrt{\operatorname{Re}w\,\operatorname{Re}w_2},
 \qquad \epsilon=\frac{1}{490}\left(\frac{h-d}{d}\right)^4
 \le 1.217\times10^{-10}.
$$
This compares the quadrature with the exact integral in exact
arithmetic. It excludes numerical roundoff and changes to other
settings. There is no comparable guarantee here for nonzero
frequencies or changes of basis.

### Effect on a static dielectric inverse

Suppose the unchanged part $D$ of the dielectric has Hermitian
part at least $\alpha I$ with $\alpha>0$. Assume the changed
contribution has the form $M=\sum_j w_j t_j t_j^\dagger$, with the
positive normalization, clipping factors and orbital weights
absorbed in $t_j$. In $\widetilde M$ change only the scalar weights.
If the above estimate holds with a common $\epsilon$, then for any
external field $x$,
$$
 |x^\dagger[(D+M)^{-1}-(D+\widetilde M)^{-1}]x|
 \le\frac{\epsilon}{4\alpha}\|x\|^2.
$$
Indeed, put $z=(D+M)^{-\dagger}x$ and $y=(D+\widetilde M)^{-1}x$.
Insert the difference of the weights between $z^\dagger$ and $y$
and apply Cauchy–Schwarz. The result is bounded by $\epsilon$
times the geometric mean of the real quadratic forms of $M$ on $z$
and $\widetilde M$ on $y$. The first is at most
$\|z\|\|x\|-\alpha\|z\|^2\le\|x\|^2/(4\alpha)$, and likewise for the
second. There is no factor counting bands or pieces. Check the
background and the signs for the calculation of interest. For
example, the identity plus passive terms permits $\alpha=1$.
This argument applies to two complete dielectric matrices. An
individual signed difference used for a Fermi shift can have either sign.

## Checks

With gfortran, NumPy and mpmath installed, run

```bash
python3 local-tools/test_static_gap.py
python3 local-tools/test_static_moments.py --benchmark
RESPACK_STATIC_SERIES=1 RESPACK_STATIC_MOMENTS=1 python3 local-tools/test_chiqw_bands.py \
    build/cpu/src/chiqw/calc_chiqw --launcher "mpirun -np 2 --bind-to none"
RESPACK_STATIC_SERIES=1 python3 local-tools/test_chiqw_bands.py \
    build/cpu/src/chiqw/calc_chiqw --launcher "mpirun -np 2 --bind-to none"
```

The first test uses 105-digit Hermite divided differences of
$z^3\log(z)/6$, whose fourth derivative is $1/z$. It covers repeated
gaps, nearly equal gaps, zero gaps, subdivisions, normalization
and both types of Fermi cut, including the zero-width limit for
strictly positive gaps. The maximum relative difference in
70 cases was below $9\times10^{-16}$ with gfortran 13.

The moments test checks 50 cases with 41 eligible for the short
formula. It includes both sides of the spread threshold, both Fermi
cuts, repeated grid points and an independent 90-digit moment
formula. The maximum relative difference from that formula or the
fallback integral was $8.4\times10^{-16}$ in a gfortran 13 test.
The maximum difference from the exact integral scaled by the
geometric mean of the real parts was $1.183\times10^{-10}$.
The optional single-thread benchmark times 648,000 uncut
tetrahedra. One median of five measurements was 0.079 s for
the series and 0.040 s for the two-node option. This measures the
host integration kernel only. A complete run also includes FFTs,
matrix products, inversions and I/O.

The last two commands check the complete calculation including band extensions,
cutoff reductions and shifted Fermi levels. Use `--gpu` with
the GPU executable to check the same path on a GPU.

The new implementation in `src/chiqw/static_gap.f90` was added
26 December 2026 on `gpu-screening` under GPLv3. The calling code
in `m_tetrahedron_fast.F` retains the original licensing and
citation notice for the generalized tetrahedron method.
