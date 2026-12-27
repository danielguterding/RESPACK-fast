# Can still higher bands pass the excitation filter?

`qe_excitation.py` gives an upper limit on the last candidate band
of a [static screening scan](README-band-scan.md#avoiding-an-apparent-plateau-at-high-band-counts).
It also finds a range of additional bands guaranteed to pass the
energy filter for **every** initial band. It needs no new eigenvectors
and no dielectric matrices. Use it to distinguish exhaustion of a
fixed energy window from decay of the physical response.

## Run

Use the scalar norm-conserving QE inputs of the
[empty-band solver](README-qe-extend.md). Give `N_occ` including
partially occupied states and the exact `Max_excitation_energy`
input in eV. For example, with four initial bands in silicon and
an 80 eV window, run

```bash
qe_excitation.py final nc plan.json --initial 4 --cutoff 80
qe_excitation.py final nc checked.json --initial 4 --cutoff 80 \
    --audit audit/k1 audit/k2 audit/k3 audit/k4 --fourier
```

The first command uses only the kinetic table, grid statistics,
coupling signs and input energies. It matches the export to the
wave grid. The second uses [full point reports](README-qe-count.md)
to account for the occupied dimension more closely and includes
the Fourier correlation of the potential. Add `--cupy` to use one
double-precision GPU for `--fourier`. The Fourier option uses dense
DFTs for verification and requires all three grid axes at most 256.
The two refinements are independent. The report names must be new.

* `input_bands` is the whole supplied prefix. Hold its energies
  and states fixed. Append ordered eigenstates of the one-electron
  Hamiltonian compressed to the complement of that prefix at each
  momentum. Preserve the initial band count. The estimates concern
  these additions, including any common prefix of them.
* `guaranteed_pass` is an inclusive range of one-based band labels,
  or `null` if no such range was established. Passing the midpoint
  filter allows a transition. The cRPA exclusions, integration
  weights and orbital matrix elements can still make it zero.
* `last_possible` is a safe upper limit under these assumptions.
  If `proves_stop_before_dimension` is true, **every** additional
  band strictly above this limit fails the energy filter for all
  initial bands. Otherwise the bound reaches the shortest available
  wave basis. If the limit equals `input_bands` then all additions
  fail the filter.
* The calculation says nothing about the size of the change up
  to the limit or about omitted transitions in a wider window.
  The [empty-band test](README-band-tail.md) addresses changes
  in an actual interaction. Review the [exclusion counts](README-band-scan.md#avoiding-an-apparent-plateau-at-high-band-counts)
  after a scan. Widening the excitation window requires a fresh sum.

The mathematical statement refers to ordered eigenvalues of the
specified finite compressions. An arbitrary extension with inaccurate
or missing states need not preserve the filter decisions. A fresh
self-consistent calculation or a change of the occupied table
requires a new check.

## From energies to band labels

Use Ry here. For an initial band let $c_i$ be the sum of its minimum
and maximum input energies in **Hartree**. Thus it is the midpoint
in Ry. Let $\Delta=2\,\text{cutoff}/27.21151$. Set

$$
 a=\max_i c_i-\Delta,\qquad
 b=\min_i c_i+\Delta,\qquad
 t=\max_i c_i+\Delta .
$$

Any added label whose energies at all momenta are in $(a,b)$
passes for every initial band. If all its energies exceed $t$,
the pair is excluded for every initial band. These tests are
sufficient since the midpoint lies in the same interval. Round
$a,t$ up and $b$ down to units of $2^{-16}$ Ry after enlarging
the uncertainty by $2^{-28}$ Ry. Decimal conversion of the cutoff
to binary64, the division and midpoint operations with energies
within $\pm2048$ Ry cost well below this allowance for the
supported cutoffs through 30000 eV. The padding does not cover
approximate eigenstates.

For an input of $n$ bands, let $Q$ project off their span. Write
$L_H(x)$ for a lower bound on the number of levels of $H$ strictly
below $x$, and $U_H(x)$ for an upper bound on the number at or below
$x$. By interlacing,

$$
 L_H(x)-n \ \le\ \#\{\lambda(QHQ)<x\}
 \ \le\ \#\{\lambda(QHQ)\le x\}\ \le\ U_H(x)
$$

on the range of $Q$. Add $n$ to change a count on the complement
to an absolute label and restrict to the common dimension. Take
the largest upper count at $a$ plus one, the smallest lower count
at $b$, and the largest upper count at $t$ across all momenta.

### Reusing the frame audit

When available, the full audit gives a floor on $QHQ$ and bounds
$\|Z^*Z-I\|\le g=2^{-16}$, $\|HZ-ZE\|\le r$ on the $n$ retained
columns. Use $r=128$ times the individual residual limit in Ry
since $n\le128^2$. The orthogonal off-block coupling is at most
$u=r/(1-g)$. For $z=Zv$, expand $z^*Hz$ as
$v^*Z^*ZE v+z^*(HZ-ZE)v$. With $\|E\|\le64$ Ry the upper
edge on the retained span is at most

$$
 h=\max E+\frac{128g+(1+g)r}{1-g}.
$$

Join this span to all complementary levels at or below $x$.
The largest Rayleigh quotient on their direct sum is at most
$\max(x,h)+u$. Consequently the **absolute** last label there
is at most $U_H(\max(x,h)+u)$. The code takes the better of
the two bounds and uses zero additional levels below the checked
floor. No ordering among the retained states and extra states
together is needed.

## Using both extrema

Add `--midpoint` to refine the three thresholds. The original
`points` remain in the report. The top-level range and last
candidate include this refinement. The `midpoint.witness` entries
record two thresholds in integer ticks and both arrays of absolute
counts. Fourier verification at many trial thresholds can take
considerably longer than the three original tests.

At any threshold $s\in\{a,b,t\}$, choose $x\le y$ with $x+y=2s$.
Write $L_k,U_k$ for the bounds in **absolute** numbering at $k$,
including the $n$ retained slots. For a common added label $j$,

* $j\le\min(\max_k L_k(x),\min_k L_k(y))$ forces the minimum
  energy below $x$ and the maximum below $y$. Its midpoint is
  strictly below $s$. Use this at $b$.
* $j>\max(\max_k U_k(x),\min_k U_k(y))$ forces the minimum
  above $x$ and the maximum above $y$. Use this at $a$ for
  `first` and at $t$ for `last_possible`.

A second application gives sufficient energy tests even for labels
outside the guaranteed range. Look for $\max_k U_k(x)\le\min_k L_k(y)$.
Then a minimum at most $x$ forces a maximum strictly below $y$,
and a maximum at least $y$ forces a minimum strictly above $x$.
At $b$, a label at or above `first` passes for all initial bands
if its minimum is at most `admitted_minimum_at_most_Ry`.
At $t$ any added label whose maximum reaches
`rejected_maximum_at_least_Ry` fails for all initial bands.
A `null` value disables that test. These are one-way implications.
The search need only find a valid split. No monotonicity of the
numerical estimates is needed.

Two further comparisons help. Raising the local potential pointwise
provides a lower count by the min-max principle. Lowering it gives an
upper count. The code clips at a sampled median rounded down and at
that pivot plus $3/8$ Ry (capped at 256 Ry), respectively. It recomputes
the integer statistics on **all** grid sites. The Fourier and frame
checks use the original potential. For a frame with $x>h$ the largest
eigenvalue of the two by two comparison with diagonal $h,x$ and
coupling $u$ is at most $x+u^2/(x-h)$. Round the shift upward in
ticks and use the smaller of this shift and $u$.

## Two counts without a diagonalization

Write $H=T+F^*VF+BDB^*$ with the unitary inverse DFT $F$
restricted to the selected plane waves. Start with $H_0=T+F^*VF$.
Add an upper bound on the negative inertia of $D$ to an upper
count and subtract an upper bound on the positive inertia from
a lower count. This follows by restriction to the kernel of
the corresponding signed update. The diagonal bounds on each
real symmetric atom block are $D_{ii}\pm\sum_{j\ne i}|D_{ij}|$,
evaluated as rational numbers. The vectors in $B$ can be arbitrary.

In the spectral measure of $H_0$ on wave $G$ the mean is
$m_G=T_G+\overline V$ and variance at most
$q=\overline{(V-\overline V)^2}$. Indeed the variance sums squared
off-diagonal Fourier coefficients and the missing waves only
decrease the sum. For $m_G>x$, the fraction at or below $x$
is at most $q/(q+(m_G-x)^2)$. Apply the quadratic majorant
$((\lambda-m_G-s)/(x-m_G-s))^2$ with $s=q/(m_G-x)$.
The constant-potential case follows directly. Charge one for
$m_G\le x$. Summing gives a trace bound. Apply the same proof to
$-H_0$ to count the levels at or above $x$ and subtract their
upper count from the dimension. Also use the diagonal bounds
$T+\min V$ and $T+\max V$.

Grid values and kinetic energies are enclosed in integer ticks.
Use the lower mean tick $c$ as a trial center and round the
mean square about $c$ upwards. This also covers the variance
since the exact mean minimizes the mean square. At most $2^{26}$
sites, $|V|\le256$ Ry and 2048 entries per squared-norm strip
keep integer sums at most $2^{61}$ before conversion to Python
integers. Each probability is rounded up on a binary grid chosen
to keep the numerator below $2^{62}$. The final sum is rounded
down to an integer since it bounds an integer count from above.

## Using the Fourier coefficients

For either sign, use a Hermitian matrix $A$ below
$\pm(H_0-xI)$ by rounding its diagonal down to $m_G$ in Ry.
Now $m_G$ denotes this signed diagonal. For any nonnegative
diagonal $D_0$ with entries $d_G$ the nonpositive count is at most

$$
 \operatorname{tr}(I-D_0^{1/2}A D_0^{1/2})^2 =
 \sum_G(1-d_Gm_G)^2 +
 \sum_{G\ne H}d_Gd_H|\widehat V_{G-H}|^2 .
$$

For positive entries use preservation of inertia under congruence
and a cost of at least one per nonpositive eigenvalue. Continuity
of the right hand side allows zero entries. Starting at the
variance proposal, eight damped coordinate updates with ordinary
FFTs choose a trial. Verification is separate. Round the trial
to multiples of $2^{-14}$ in $[0,32]$ with $0\le d_Gm_G\le1$.
The diagonal prices are rounded up to multiples of $2^{-30}$
using integer squares.

Use the [checked DFTs](README-qe-count.md#arithmetic-and-limits)
and the same arithmetic assumptions. On $N$ grid sites write $W$
for the unnormalized forward transform. Take
$\widehat V=W^*(V-c)/N$, set its zero coefficient to zero, and
form $p=W|\widehat V|^2$. Zero-pad $d$ on missing waves.
The off-diagonal term is the real part of
$\sum_j p_j |(Wd)_j|^2/N$ by circular convolution.

For the upward bound $Q$ on $\overline{(V-c)^2}$ we have
$\|\widehat V\|^2\le Q$ and $\|p\|_\infty\le Q$.
The normalized DFT error is below $2^{-34}$ in relative 2-norm.
Including subtraction of the center, squaring and zeroing
gives an error below $2^{-31}Q$ in 1-norm for the squared
coefficients. The transform producing $p$ contributes at most
$(1+2^{-31})\sqrt N\,2^{-34}Q$ in maximum norm.
With $N\le256^3$, the combined error is below $2^{-21}Q$.
The price sum uses $\|Wd\|^2=N\|d\|^2$. Its additional transform
and arithmetic errors are below $2^{-24}Q\|d\|^2$ using
$32N\,2^{-53}$ for the real products and reduction. The code
allows $2^{-19}Q\|d\|^2$ plus $2^{-24}$ times one plus the
diagonal price, before flooring. The independent integer
count remains available if no DFT is desired.

## Checks

```bash
python3 local-tools/test_qe_band_count.py
python3 local-tools/test_qe_band_count.py --pw "$PW" --pseudo "$SI_UPF" \
    --exporter "$QE_BETA"
```

The first test includes rectangular Fourier bases, deep local
sites, arbitrary retained subspaces, dense signed atom couplings
and exact threshold ties. Both commands also accept `--cupy`.
The silicon test diagonalizes the complement explicitly at all
four points of a 20-band input. At 80 eV with four initial bands,
QE 7.4 and 7.6 both gave the following CPU results.

| Check | Additional labels passing for every initial band | Upper limit on the last candidate |
|---|---:|---:|
| Integer count with point audits | 21 to 44 | 125 |
| Including Fourier correlations | 21 to 44 | 106 |
| Including `--midpoint` and Fourier correlations | 21 to 51 | 104 |
| Explicit diagonalization | 21 to 66 | 78 |

The common wave dimension is 169. The last row uses the actual
midpoint test. The regression checks the predicted inclusions
and exclusions for six excitation windows, separately for both
the integer and Fourier bounds. It also checks the midpoint
refinement with integer counts at 8, 80 and 200 eV and with
Fourier correlations at 80 eV. Synthetic sorted levels check
ties on both extrema and empty pass ranges.
