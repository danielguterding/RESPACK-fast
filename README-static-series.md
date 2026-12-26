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

## Checks

With gfortran, NumPy and mpmath installed, run

```bash
python3 local-tools/test_static_gap.py
RESPACK_STATIC_SERIES=1 python3 local-tools/test_chiqw_bands.py \
    build/cpu/src/chiqw/calc_chiqw --launcher "mpirun -np 2 --bind-to none"
```

The first test uses 105-digit Hermite divided differences of
$z^3\log(z)/6$, whose fourth derivative is $1/z$. It covers repeated
gaps, nearly equal gaps, zero gaps, subdivisions, normalization
and both types of Fermi cut. The maximum relative difference in
37 cases was below $9\times10^{-16}$ with gfortran 13. The second
test checks the complete calculation including band extensions,
cutoff reductions and shifted Fermi levels. Use `--gpu` with
the GPU executable to check the same path on a GPU.

The new implementation in `src/chiqw/static_gap.f90` was added
26 December 2026 on `gpu-screening` under GPLv3. The calling code
in `m_tetrahedron_fast.F` retains the original licensing and
citation notice for the generalized tetrahedron method.
