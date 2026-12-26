// SPDX-License-Identifier: GPL-3.0-only
// Invert a general complex dielectric block on the device selected for
// this MPI rank. Preserve the host input until the inverse has been checked.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <cstdint>

namespace {
using Z = cuDoubleComplex;

struct Workspace {
  cusolverDnHandle_t handle = nullptr;
  Z *lu = nullptr, *x = nullptr, *work = nullptr;
  int *pivot = nullptr, *info = nullptr;

#if CUDART_VERSION >= 12000
  cusolverDnParams_t params = nullptr;
  int64_t *pivot64 = nullptr;
  void *host_work = nullptr;
  Z *result = nullptr;
#endif

  ~Workspace() {
    if (info) cudaFree(info);
    if (pivot) cudaFree(pivot);
    if (work) cudaFree(work);
    if (x) cudaFree(x);
    if (lu) cudaFree(lu);
#if CUDART_VERSION >= 12000
    if (pivot64) cudaFree(pivot64);
    if (params) cusolverDnDestroyParams(params);
    std::free(host_work);
    std::free(result);
#endif
    if (handle) cusolverDnDestroy(handle);
  }
};

#define CHECK(op) do {                                                       \
  const int status_ = static_cast<int>(op);                                   \
  if (status_) {                                                              \
    std::fprintf(stderr, "eps_gpu: %s failed, status %d at %s:%d\n",          \
                 #op, status_, __FILE__, __LINE__);                           \
    return -1;                                                                \
  }                                                                           \
} while (0)

__global__ void identity(int n, int first, int width, Z *x) {
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
    x[first + (size_t)j * ((size_t)n + 1)] = make_cuDoubleComplex(1., 0.);
}

int solver_status(const char *op, const int *info, cudaStream_t stream) {
  int value = 0;
  CHECK(cudaMemcpyAsync(&value, info, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CHECK(cudaStreamSynchronize(stream));
  if (value) std::fprintf(stderr, "eps_gpu: %s returned info=%d\n", op, value);
  return value;
}

#if CUDART_VERSION >= 12000
// One full device matrix, two n-by-columns panels and a pageable host result.
// The original host input must remain available until the entire defect passes.
int inverse_columns(cublasHandle_t blas, cudaStream_t stream, int n, int columns,
                    Z *host, double *defect, Workspace &w) {
  const size_t bytes = sizeof(Z) * (size_t)n * n;
  if (columns > n) columns = n;
  // Dznrm2 has a 32-bit vector length. The 64-bit LU API and individual
  // GEMMs do not require the entire n*n product to fit that limit.
  const int cap = std::numeric_limits<int>::max() / n;
  if (columns > cap) columns = cap;
  const size_t panel = sizeof(Z) * (size_t)n * columns;

  CHECK(cusolverDnCreateParams(&w.params));
  CHECK(cusolverDnSetAdvOptions(w.params, CUSOLVERDN_GETRF, CUSOLVER_ALG_1));
  CHECK(cudaMalloc(&w.lu, bytes));
  CHECK(cudaMalloc(&w.pivot64, sizeof(int64_t) * n));
  CHECK(cudaMalloc(&w.info, sizeof(int)));
  size_t dw = 0, hw = 0;
  CHECK(cusolverDnXgetrf_bufferSize(w.handle, w.params, n, n, CUDA_C_64F, w.lu, n, CUDA_C_64F,
                                    &dw, &hw));
  const size_t scratch = dw > panel ? dw : panel;
  std::printf(" eps_gpu: n=%d columns=%d matrix=%zu panel=%zu LU_workspace=%zu host_workspace=%zu bytes\n",
              n, columns, bytes, panel, dw, hw);
  CHECK(cudaMalloc(&w.work, scratch));
  CHECK(cudaMalloc(&w.x, panel));
  if (hw) w.host_work = std::malloc(hw);
  w.result = static_cast<Z *>(std::malloc(bytes));
  if ((hw && !w.host_work) || !w.result) {
    std::fprintf(stderr, "eps_gpu: failed to allocate host result or LU workspace\n");
    return -1;
  }
  CHECK(cudaMemcpyAsync(w.lu, host, bytes, cudaMemcpyHostToDevice, stream));
  CHECK(cusolverDnXgetrf(w.handle, w.params, n, n, CUDA_C_64F, w.lu, n, w.pivot64, CUDA_C_64F,
                         w.work, dw, w.host_work, hw, w.info));
  if (solver_status("Xgetrf", w.info, stream)) return -2;

  // Solve the columns of the identity in order with the same pivoted LU.
  for (int first = 0; first < n; ) {
    const int width = n - first < columns ? n - first : columns;
    const size_t chunk = sizeof(Z) * (size_t)n * width;
    CHECK(cudaMemsetAsync(w.x, 0, chunk, stream));
    identity<<<128, 256, 0, stream>>>(n, first, width, w.x);
    CHECK(cudaGetLastError());
    CHECK(cusolverDnXgetrs(w.handle, w.params, CUBLAS_OP_N, n, width,
                           CUDA_C_64F, w.lu, n, w.pivot64, CUDA_C_64F, w.x, n, w.info));
    if (solver_status("Xgetrs", w.info, stream)) return -3;
    CHECK(cudaMemcpyAsync(w.result + (size_t)n * first, w.x, chunk, cudaMemcpyDeviceToHost, stream));
    first += width;
  }
  CHECK(cudaStreamSynchronize(stream));

  // Factor storage now holds A, including its original pivot order. Each
  // column contributes once to the full Frobenius norm. Avoid squaring
  // very large individual block norms when combining them.
  CHECK(cudaMemcpyAsync(w.lu, host, bytes, cudaMemcpyHostToDevice, stream));
  const Z one = make_cuDoubleComplex(1., 0.), minus = make_cuDoubleComplex(-1., 0.);
  *defect = 0.;
  for (int first = 0; first < n; ) {
    const int width = n - first < columns ? n - first : columns;
    const size_t chunk = sizeof(Z) * (size_t)n * width;
    CHECK(cudaMemcpyAsync(w.x, w.result + (size_t)n * first, chunk, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemsetAsync(w.work, 0, chunk, stream));
    identity<<<128, 256, 0, stream>>>(n, first, width, w.work);
    CHECK(cudaGetLastError());
    CHECK(cublasZgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, width, n,
                      &one, w.lu, n, w.x, n, &minus, w.work, n));
    double part = 0.;
    CHECK(cublasDznrm2(blas, n * width, w.work, 1, &part));
    CHECK(cudaStreamSynchronize(stream));
    *defect = std::hypot(*defect, part);
    first += width;
  }
  if (!std::isfinite(*defect) || *defect > 1.e-8) {
    std::fprintf(stderr, "eps_gpu: n=%d Frobenius defect %.11e failed the 1e-8 check\n", n, *defect);
    return -4;
  }
  std::memcpy(host, w.result, bytes);
  return 0;
}
#endif
} // namespace

int eps_gpu_inverse(cublasHandle_t blas, cudaStream_t stream, int n, int columns, Z *host, double *defect) {
  if (n < 1 || columns < 0 || (size_t)n > std::numeric_limits<size_t>::max() / sizeof(Z) / n) return -1;
  Workspace w;
  CHECK(cusolverDnCreate(&w.handle));
  CHECK(cusolverDnSetStream(w.handle, stream));
#if CUDART_VERSION >= 12000
  if (columns) return inverse_columns(blas, stream, n, columns, host, defect, w);
#else
  if (columns) return -1;
#endif
  // Dznrm2 and the legacy Zgetrf workspace query both take 32-bit lengths.
  if (n > std::numeric_limits<int>::max() / n) return -1;
  const int count = n * n;
  const size_t bytes = sizeof(Z) * count;
  CHECK(cudaMalloc(&w.lu, bytes));
  CHECK(cudaMalloc(&w.x, bytes));
  CHECK(cudaMalloc(&w.pivot, sizeof(int) * n));
  CHECK(cudaMalloc(&w.info, sizeof(int)));
  int needed = 0;
  CHECK(cusolverDnZgetrf_bufferSize(w.handle, n, n, w.lu, n, &needed));
  if (needed < 0) return -1;
  CHECK(cudaMalloc(&w.work, sizeof(Z) * (needed > count ? needed : count)));
  CHECK(cudaMemcpyAsync(w.lu, host, bytes, cudaMemcpyHostToDevice, stream));
  CHECK(cusolverDnZgetrf(w.handle, n, n, w.lu, n, w.work, w.pivot, w.info));
  if (solver_status("Zgetrf", w.info, stream)) return -2;

  CHECK(cudaMemsetAsync(w.x, 0, bytes, stream));
  identity<<<128, 256, 0, stream>>>(n, 0, n, w.x);
  CHECK(cudaGetLastError());
  CHECK(cusolverDnZgetrs(w.handle, CUBLAS_OP_N, n, n, w.lu, n, w.pivot, w.x, n, w.info));
  if (solver_status("Zgetrs", w.info, stream)) return -3;

  // Reuse the LU scratch for A X - I. Compute the full Frobenius norm
  // against the original A, independently of the factors used in the solve.
  CHECK(cudaMemcpyAsync(w.lu, host, bytes, cudaMemcpyHostToDevice, stream));
  CHECK(cudaMemsetAsync(w.work, 0, bytes, stream));
  identity<<<128, 256, 0, stream>>>(n, 0, n, w.work);
  CHECK(cudaGetLastError());
  const Z one = make_cuDoubleComplex(1., 0.), minus = make_cuDoubleComplex(-1., 0.);
  CHECK(cublasZgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, w.lu, n, w.x, n, &minus, w.work, n));
  CHECK(cublasDznrm2(blas, count, w.work, 1, defect));
  CHECK(cudaStreamSynchronize(stream));
  if (!std::isfinite(*defect) || *defect > 1.e-8) {
    std::fprintf(stderr, "eps_gpu: n=%d Frobenius defect %.11e failed the 1e-8 check\n", n, *defect);
    return -4;
  }
  CHECK(cudaMemcpyAsync(host, w.x, bytes, cudaMemcpyDeviceToHost, stream));
  CHECK(cudaStreamSynchronize(stream));
  return 0;
}
