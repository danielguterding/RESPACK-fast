/* SPDX-License-Identifier: GPL-3.0-only
 * Exercise the same C ABI as chi_fast.f90 on one GPU. No wavefunction
 * files required. Column-major buffers, deliberately padded leading
 * dimensions. Compare against scalar sums in reciprocal space. */
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef double complex z;
extern int chi_gpu_init(int, int, int, int, int, int);
extern void chi_gpu_modes(int *, int *);
extern int chi_gpu_q_begin(int, int, int, const int *);
extern int chi_gpu_tile_begin(int, int, int, const int *, const int *);
extern int chi_gpu_bands(int, int, const z *, int, const int *, int);
extern int chi_gpu_head(int, int, int, const double *, z *);
extern int chi_gpu_pairs(int, int, int, int, double);
extern int chi_gpu_gemm(const z *, const z *, int, int, int, int);
extern int chi_gpu_q_end(z *, z *, z *);
extern int chi_gpu_inverse(int, z *, double *);

#define CHECK(expr) do { if (!(expr)) {                                        \
  fprintf(stderr, "check_gpu_screening:%d failed: %s\n", __LINE__, #expr);      \
  exit(1);                                                                     \
} } while (0)

static double max_error, mixed_error;
static int mixed;

static void compare(z actual, z expected) {
  const double err = cabs(actual - expected);
  CHECK(isfinite(err) && err < 2.e-11 * (1. + cabs(expected)));
  max_error = fmax(max_error, err);
}

enum { nx = 8, ng = 5, ld = 7, ni = 3, nj = 131, np = 3, nk = 2,
       rows = nk * np, ldw = rows + 1, ne = 2, n = 4 };

static void test_products(int gamma) {
  const int map[ng] = {0, 1, 2, 3, 5}, ext[n] = {0, 1, 6, 3};
  const int pj[np] = {130, 0, 87}, pi[np] = {1, 2, 0};
  z ci[ni][ld], cj[nj][ld], a[rows][n] = {{0}};
  z w[ne][ldw], v[3][ldw], head[3][nj][ni];
  z chi[ne][n][n], y[ne][3][n], zz[ne][3][n];
  double gv[3][ng];
  CHECK(!chi_gpu_q_begin(n, ne, gamma, ext));
  CHECK(!chi_gpu_tile_begin(rows, ni + nj, np, pj, pi));
  for (int k = 0; k < nk; ++k) {
    for (int g = 0; g < ld; ++g) {
      for (int j = 0; j < nj; ++j)
        cj[j][g] = g < ng ? (j + 2.) / 171 + I * (g - 3. + k) / 8 : 1234.;
      for (int i = 0; i < ni; ++i)
        ci[i][g] = g < ng ? (k + i - g + .2) / 11 + I * (g + i + 1.) / 9 : 5678.;
      if (g < ng) for (int d = 0; d < 3; ++d) gv[d][g] = (d - 1.3) * (g - 2.7 + k);
    }
    CHECK(!chi_gpu_bands(nj, ld, &cj[0][0], ng, map, 0));
    CHECK(!chi_gpu_bands(ni, ld, &ci[0][0], ng, map, nj));
    if (gamma) {
      CHECK(!chi_gpu_head(ng, ni, nj, &gv[0][0], &head[0][0][0]));
      for (int d = 0; d < 3; ++d) for (int j = 0; j < nj; ++j) for (int i = 0; i < ni; ++i) {
        z ref = 0;
        for (int g = 0; g < ng; ++g) ref += gv[d][g] * conj(ci[i][g]) * cj[j][g];
        compare(head[d][j][i], ref);
      }
    }
    CHECK(!chi_gpu_pairs(k, nk, 0, nj, 1. / (nx * 2 * 2)));
    /* The FFT coefficients lie on a single line of the 8 x 2 x 2 grid.
     * The Fourier transform of conj(I) J is a cyclic cross-correlation. */
    for (int p = 0; p < np; ++p) for (int t = 0; t < n; ++t)
      for (int i = 0; i < ng; ++i) for (int j = 0; j < ng; ++j)
        if ((map[j] + nx - map[i]) % nx == ext[t])
          a[k + nk*p][t] += conj(ci[pi[p]][i]) * cj[pj[p]][j];
  }
  for (int r = 0; r < ldw; ++r) {
    for (int e = 0; e < ne; ++e) w[e][r] = (r - 3.1*e) / 7 + I * (r + 2. + e) / 9;
    for (int d = 0; d < 3; ++d) v[d][r] = (r - 2.*d) / 5 + I * (3.*d - r + 1.) / 8;
  }
  /* Two subranges, with a final incomplete GEMM block in each. */
  for (int r = 0; r < rows; r += 3)
    CHECK(!chi_gpu_gemm(&w[0][0], &v[0][0], 2, ldw, r, 3));
  for (int e = 0; e < ne; ++e) for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) chi[e][j][i] = 1. - I;
  CHECK(!chi_gpu_q_end(&chi[0][0][0], &y[0][0][0], &zz[0][0][0]));
  for (int e = 0; e < ne; ++e) for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      z ref = gamma ? 0 : 1. - I;
      for (int r = 0; r < rows; ++r) ref += conj(a[r][i]) * w[e][r] * a[r][j];
      if (mixed) {
        const double err = cabs(chi[e][j][i] - ref);
        CHECK(isfinite(err) && err < 2.e-6 * (1. + cabs(ref)));
        mixed_error = fmax(mixed_error, err);
      } else {
        compare(chi[e][j][i], ref);
      }
    }
    if (gamma) for (int d = 0; d < 3; ++d) {
      z ry = 0, rz = 0;
      for (int r = 0; r < rows; ++r) {
        ry += conj(a[r][i]) * w[e][r] * v[d][r];
        rz += a[r][i] * w[e][r] * conj(v[d][r]);
      }
      compare(y[e][d][i], ry);
      compare(zz[e][d][i], rz);
    }
  }
}

static void test_solve(void) {
  /* Non-Hermitian, first pivot zero, one complex RHS per column. */
  const z a[] = {0, 2. + I, 1., 1. - I, 2., 0, .4, -2.*I, 3.};
  z x[9];
  double defect;
  memcpy(x, a, sizeof(x));
  CHECK(!chi_gpu_inverse(3, x, &defect));
  CHECK(isfinite(defect) && defect < 1.e-12);
  for (int j = 0; j < 3; ++j) for (int i = 0; i < 3; ++i) {
    z value = 0.;
    for (int k = 0; k < 3; ++k) value += a[i + k*3] * x[k + 3*j];
    compare(value, i == j ? 1. : 0.);
  }
  z singular[] = {1., 0., 0., 0.};
  fprintf(stderr, "check_gpu_screening: expecting a singular pivot at column 2\n");
  CHECK(chi_gpu_inverse(2, singular, &defect) == -2);
  CHECK(singular[0] == 1. && !singular[1] && !singular[2] && !singular[3]);
}

static void test_last_panel(void) {
  /* Dense matrix, complex diagonal and nontrivial pivot sequence. With
   * 2, 3 or 32 columns the final RHS panel is shorter than its stride. */
  enum { m = 67 };
  z a[m*m], x[m*m];
  double defect, norm2 = 0.;
  for (int j = 0; j < m; ++j) for (int i = 0; i < m; ++i) {
    const int row = (i + 19) % m;
    a[i + m*j] = (row == j ? 2. + .5*I : 0.)
                 + ((row*j+5)%13 - 6. + ((row+4*j)%11 - 5.)*I)/800.;
  }
  memcpy(x, a, sizeof(x));
  CHECK(!chi_gpu_inverse(m, x, &defect));
  for (int j = 0; j < m; ++j) for (int i = 0; i < m; ++i) {
    z value = 0.;
    for (int k = 0; k < m; ++k) value += a[i + k*m] * x[k + m*j];
    const double error = cabs(value - (i == j ? 1. : 0.));
    norm2 += error * error;
  }
  CHECK(isfinite(defect) && defect < 1.e-11 && sqrt(norm2) < 1.e-11);
  printf("check_gpu_screening: full residual GPU %.3e, CPU %.3e\n", defect, sqrt(norm2));
}

int main(void) {
  int head, inverse;
  CHECK(!chi_gpu_init(nx, 2, 2, 4, 1, 0));
  chi_gpu_modes(&head, &inverse);
  const char *mode = getenv("RESPACK_GPU_GEMM");
  mixed = mode && !strcmp(mode, "blas");
  CHECK(head && mode && (mixed || !strcmp(mode, "fp64")));
  test_products(1);
  test_products(0);
  if (inverse) { test_solve(); test_last_panel(); }
  if (mixed) printf("check_gpu_screening: mixed chi max absolute error %.3e\n", mixed_error);
  printf("check_gpu_screening: PASS (max absolute error %.3e, inverse %s)\n",
         max_error, inverse ? "checked" : "off");
  return 0;
}
