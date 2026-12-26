// SPDX-License-Identifier: GPL-3.0-only
// Invert a general complex dielectric block on the device selected for
// this MPI rank. Preserve the host input until the inverse has been checked.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <limits>

namespace {
using Z = cuDoubleComplex;

struct Workspace {
  cusolverDnHandle_t handle = nullptr;
  Z *lu = nullptr, *x = nullptr, *work = nullptr;
  int *pivot = nullptr, *info = nullptr;

  ~Workspace() {
    if (handle) cusolverDnDestroy(handle);
    if (info) cudaFree(info);
    if (pivot) cudaFree(pivot);
    if (work) cudaFree(work);
    if (x) cudaFree(x);
    if (lu) cudaFree(lu);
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

__global__ void identity(int n, Z *x) {
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x)
    x[(size_t)j * (n + 1)] = make_cuDoubleComplex(1., 0.);
}

int solver_status(const char *op, const int *info, cudaStream_t stream) {
  int value = 0;
  CHECK(cudaMemcpyAsync(&value, info, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CHECK(cudaStreamSynchronize(stream));
  if (value) std::fprintf(stderr, "eps_gpu: %s returned info=%d\n", op, value);
  return value;
}
} // namespace

int eps_gpu_inverse(cublasHandle_t blas, cudaStream_t stream, int n, Z *host, double *defect) {
  // Dznrm2 and the legacy Zgetrf workspace query both take 32-bit lengths.
  if (n < 1 || n > std::numeric_limits<int>::max() / n) return -1;
  const int count = n * n;
  const size_t bytes = sizeof(Z) * count;
  Workspace w;
  CHECK(cusolverDnCreate(&w.handle));
  CHECK(cusolverDnSetStream(w.handle, stream));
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
  identity<<<128, 256, 0, stream>>>(n, w.x);
  CHECK(cudaGetLastError());
  CHECK(cusolverDnZgetrs(w.handle, CUBLAS_OP_N, n, n, w.lu, n, w.pivot, w.x, n, w.info));
  if (solver_status("Zgetrs", w.info, stream)) return -3;

  // Reuse the LU scratch for A X - I. Compute the full Frobenius norm
  // against the original A, independently of the factors used in the solve.
  CHECK(cudaMemcpyAsync(w.lu, host, bytes, cudaMemcpyHostToDevice, stream));
  CHECK(cudaMemsetAsync(w.work, 0, bytes, stream));
  identity<<<128, 256, 0, stream>>>(n, w.work);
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
