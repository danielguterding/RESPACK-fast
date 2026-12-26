// SPDX-License-Identifier: GPL-3.0-only
// Internal to chi_gpu.cu. All operations use the existing rank-local stream,
// BLAS handle and upload path, including the staging rules for integrated GPUs.

static int screening_flag(const char *name, int *out) {
  const char *s = getenv(name);
  if (!s || !*s || !strcmp(s, "0")) { *out = 0; return 0; }
  if (!strcmp(s, "1")) { *out = 1; return 0; }
  fprintf(stderr, "chi_gpu: %s must be 0 or 1\n", name);
  return -1;
}

static int read_columns() {
  const char *s = getenv("RESPACK_GPU_COLUMNS");
  g.columns = 0;
  if (!s || !*s) return 0;
  // Limit the requested panel width. Larger blocks also have a separate
  // vector-length check for cuBLAS in the residual calculation.
  for (; *s; ++s) {
    if (*s < '0' || *s > '9' || (g.columns = 10 * g.columns + (*s - '0')) > 65536) {
      fprintf(stderr, "chi_gpu: RESPACK_GPU_COLUMNS must be an integer from 0 to 65536\n");
      return -1;
    }
  }
  return 0;
}

static int panel_width(int n) {
  return g.columns && g.columns < n ? g.columns : n;
}

static int init_screening() {
  if (read_columns()) return -1;
  if (screening_flag("RESPACK_GPU_HEAD", &g.head) ||
      screening_flag("RESPACK_GPU_INVERSE", &g.inverse)) return -1;
#ifdef RESPACK_HIP
  if (g.inverse) {
    fprintf(stderr, "chi_gpu: RESPACK_GPU_INVERSE=1 requires a CUDA build with cuSOLVER\n");
    return -1;
  }
  if (g.head && g.fused) {
    fprintf(stderr, "chi_gpu: RESPACK_GPU_HEAD=1 requires BLAS. On supported RDNA2 cards set RESPACK_GPU_GEMM=blas or fp64\n");
    return -1;
  }
#elif CUDART_VERSION < 12000
  if (g.columns && g.inverse) {
    fprintf(stderr, "chi_gpu: combining RESPACK_GPU_COLUMNS with the GPU inverse requires CUDA >= 12\n");
    return -1;
  }
#endif
  if (g.verbose) {
    if (g.columns) printf(" chi_gpu: RESPACK_GPU_COLUMNS=%d: column limit for response staging and GPU inverse\n", g.columns);
    if (g.head) printf(" chi_gpu: RESPACK_GPU_HEAD=1: q=0 k.p products with ZGEMM\n");
    if (g.gemm_dp) printf(" chi_gpu: RESPACK_GPU_GEMM=fp64: chi products with ZGEMM\n");
    if (g.inverse) printf(" chi_gpu: RESPACK_GPU_INVERSE=1: synchronous pivoted LU with inverse check\n");
  }
  return 0;
}

extern "C" void chi_gpu_modes(int *head, int *inverse) {
  *head = g.head;
  *inverse = g.inverse;
}

__global__ void k_scale_g(size_t count, int ng, const double *gv, const zc *c, zc *gc) {
  for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < count; t += (size_t)gridDim.x * blockDim.x) {
    const double a = gv[t % ng];
    gc[t] = make_cuDoubleComplex(a * cuCreal(c[t]), a * cuCimag(c[t]));
  }
}

// At Gamma the two preceding chi_gpu_bands calls uploaded J, I in this order,
// with padding removed. Compute I^H diag(G_d) J in strips of at most 128
// occupied bands. Keep the product complex, even when the frequency is zero.
extern "C" int chi_gpu_head(int ng, int ni, int nj, const double *gv, zc *out) {
  if (!g.head || !g.lq0 || ng <= 0 || ni <= 0 || nj <= 0 || ng != g.head_ng ||
      nj != g.head_nj || ni != g.head_ni) return -1;
  const zc one = make_cuDoubleComplex(1., 0.), zero = make_cuDoubleComplex(0., 0.);
  const int block = nj < 128 ? nj : 128;
  const size_t nout = (size_t)ni * nj;
  if (ensure(&g.gv, &g.gv_cap, 3 * (size_t)ng) ||
      ensure(&g.zwork, &g.zwork_cap, (size_t)ng * block + nout)) return -1;
  if (h2d(g.gv, gv, 3 * (size_t)ng * sizeof(double))) return -1;
  zc *prod = g.zwork + (size_t)ng * block;
  const zc *ci = g.coef + (size_t)ng * nj;
  for (int d = 0; d < 3; ++d) {
    for (int j = 0; j < nj; j += block) {
      const int width = nj - j < block ? nj - j : block;
      const size_t size = (size_t)width * ng;
      k_scale_g<<<grid1(size), 256, 0, g.st>>>(size, ng, g.gv + (size_t)d * ng,
                                                g.coef + (size_t)j * ng, g.zwork);
      CK(cudaGetLastError());
      CB(cublasZgemm(g.blas, CUBLAS_OP_C, CUBLAS_OP_N, ni, width, ng, &one, ci, ng, g.zwork, ng,
                     &zero, prod + (size_t)j * ni, ni));
    }
    CK(cudaMemcpyAsync(out + nout * d, prod, nout * sizeof(zc), cudaMemcpyDeviceToHost, g.st));
  }
  SYNC();
  return 0;
}

__global__ void k_weight_z(size_t count, int ng, const zc *a, const zc *w, zc *b) {
  for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < count; t += (size_t)gridDim.x * blockDim.x)
    b[t] = cuCmul(cuConj(a[t]), w[t / ng]);
}

// At starts at row0. W is already packed with leading dimension rows.
// As on the CPU, chi += (conj(At) * W) At^T, separately at each frequency.
static int gemm_dp(const zc *At, int rows, int kc) {
  const int ng = g.NG;
  const zc one = make_cuDoubleComplex(1., 0.);
  if (ensure(&g.zwork, &g.zwork_cap, (size_t)ng * kc)) return -1;
  for (int ie = 0; ie < g.nen; ++ie) {
    zc *dest = g.chi + (size_t)ie * ng * ng;
    for (int j = 0; j < rows; j += kc) {
      const int width = rows - j < kc ? rows - j : kc;
      const size_t size = (size_t)ng * width;
      const zc *a = At + (size_t)ng * j;
      const zc *w = g.W + (size_t)rows * ie + j;
      k_weight_z<<<grid1(size), 256, 0, g.st>>>(size, ng, a, w, g.zwork);
      CK(cudaGetLastError());
      CB(cublasZgemm(g.blas, CUBLAS_OP_N, CUBLAS_OP_T, ng, ng, width, &one, g.zwork, ng, a, ng,
                     &one, dest, ng));
    }
  }
  return 0;
}

#ifndef RESPACK_HIP
// Defined in eps_gpu.cu. The caller must be on the rank's device.
int eps_gpu_inverse(cublasHandle_t blas, cudaStream_t stream, int n, int columns, zc *a, double *defect);

template<typename T>
static int release_scratch(T **p, size_t *capacity) {
  if (*p) CK(cudaFree(*p));
  *p = NULL;
  *capacity = 0;
  return 0;
}
#endif

extern "C" int chi_gpu_inverse(int n, zc *a, double *defect) {
#ifdef RESPACK_HIP
  (void)n; (void)a; (void)defect;
  return -1;
#else
  if (!g.init || !g.inverse || n <= 0) return -1;
  int device;
  CK(cudaGetDevice(&device));
  if (device != g.dev) {
    fprintf(stderr, "chi_gpu: inversion on device %d, expected rank-local device %d\n", device, g.dev);
    return -1;
  }
  // q_end has returned chi to the host. A large inversion can need the
  // memory occupied by the previous tile. In panel mode free that memory
  // unconditionally before allocating solver workspace.
  SYNC();
  size_t free_bytes, total;
  CK(cudaMemGetInfo(&free_bytes, &total));
  if (n > 46340 && !g.columns) {
    fprintf(stderr, "chi_gpu: n=%d exceeds the 32-bit BLAS residual length; set RESPACK_GPU_COLUMNS on CUDA >= 12\n", n);
    return -1;
  }
  if (g.columns || free_bytes < 3 * (size_t)n * n * sizeof(zc) + ((size_t)512 << 20)) {
    if (g.chi) { CK(cudaFree(g.chi)); g.chi = NULL; }
    if (release_scratch(&g.At, &g.At_cap) || release_scratch(&g.A4, &g.A4_cap) ||
        release_scratch(&g.T4, &g.T4_cap) || release_scratch(&g.zwork, &g.zwork_cap) ||
        release_scratch(&g.u, &g.u_cap) || release_scratch(&g.u4, &g.u4_cap) ||
        release_scratch(&g.wc, &g.wc_cap) || release_scratch(&g.coef, &g.coef_cap) ||
        release_scratch(&g.coef4, &g.coef4_cap) || release_scratch(&g.Bt, &g.Bt_cap) ||
        release_scratch(&g.Xh, &g.Xh_cap) || release_scratch(&g.Yh, &g.Yh_cap) ||
        release_scratch(&g.Tf, &g.Tf_cap)) return -1;
  }
  return eps_gpu_inverse(g.blas, g.st, n, g.columns, a, defect);
#endif
}
