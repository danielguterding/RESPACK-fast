// SPDX-License-Identifier: GPL-3.0-only
// Static TNN cRPA. Complex double LU solve and an independent recomputation
// of the full inverse defect on the same GPU. No Hermiticity assumption.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
using Z = cuDoubleComplex;
const Z one = make_cuDoubleComplex(1., 0.);
const Z zero = make_cuDoubleComplex(0., 0.);
const Z minus = make_cuDoubleComplex(-1., 0.);

#define REQUIRE_GPU(op) do {                                           \
    const int code = static_cast<int>(op);                              \
    if (code != 0) {                                                    \
        std::fprintf(stderr, "tnn_inverse line %d, status %d\n",         \
                     __LINE__, code);                                   \
        std::exit(86);                                                  \
    }                                                                   \
} while (false)

__global__ void identity(int n, Z* m) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        m[i * (size_t(n)+1)] = make_cuDoubleComplex(1., 0.);
}

__global__ void conjugate_weight(int n, size_t count, const Z* a, const Z* w, Z* out) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count;
         i += size_t(blockDim.x) * gridDim.x)
        out[i] = cuCmul(cuConj(a[i]), w[i / n]);
}
} // namespace

// Both original callers of invZGE pass a contiguous n x n matrix.
extern "C" void tnn_inv_(const int* dim, Z* host) {
    const int n = *dim;
    if (n < 1 || n > 40000) std::exit(87);
    const int count = n*n;
    const size_t bytes = count * sizeof(Z);
    cusolverDnHandle_t handle;
    cublasHandle_t blas;
    REQUIRE_GPU(cusolverDnCreate(&handle));
    REQUIRE_GPU(cublasCreate(&blas));
    Z *a, *x, *work;
    int *pivots, *info, needed, status;
    REQUIRE_GPU(cudaMalloc(&a, bytes));
    REQUIRE_GPU(cudaMalloc(&x, bytes));
    REQUIRE_GPU(cudaMalloc(&pivots, sizeof(int) * n));
    REQUIRE_GPU(cudaMalloc(&info, sizeof(int)));
    REQUIRE_GPU(cusolverDnZgetrf_bufferSize(handle, n, n, a, n, &needed));
    REQUIRE_GPU(cudaMalloc(&work, sizeof(Z) * (needed > count ? needed : count)));
    REQUIRE_GPU(cudaMemcpy(a, host, bytes, cudaMemcpyHostToDevice));
    REQUIRE_GPU(cusolverDnZgetrf(handle, n, n, a, n, work, pivots, info));
    REQUIRE_GPU(cudaMemcpy(&status, info, sizeof(int), cudaMemcpyDeviceToHost));
    REQUIRE_GPU(status);
    REQUIRE_GPU(cudaMemset(x, 0, bytes));
    identity<<<128,256>>>(n, x);
    REQUIRE_GPU(cudaGetLastError());
    REQUIRE_GPU(cusolverDnZgetrs(handle, CUBLAS_OP_N, n, n, a, n, pivots, x, n, info));
    REQUIRE_GPU(cudaMemcpy(&status, info, sizeof(int), cudaMemcpyDeviceToHost));
    REQUIRE_GPU(status);
    // Compare against the original matrix before returning the inverse.
    REQUIRE_GPU(cudaMemcpy(a, host, bytes, cudaMemcpyHostToDevice));
    REQUIRE_GPU(cudaMemset(work, 0, bytes));
    identity<<<128,256>>>(n, work);
    REQUIRE_GPU(cudaGetLastError());
    REQUIRE_GPU(cublasZgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                            &one, a, n, x, n, &minus, work, n));
    double error;
    REQUIRE_GPU(cublasDznrm2(blas, count, work, 1, &error));
    std::printf("tnn_inverse n=%d Frobenius defect=%.11e\n", n, error);
    std::fflush(stdout);
    if (!std::isfinite(error) || error > 1.e-8) std::exit(88);
    REQUIRE_GPU(cudaMemcpy(host, x, bytes, cudaMemcpyDeviceToHost));
    REQUIRE_GPU(cudaFree(info));
    REQUIRE_GPU(cudaFree(pivots));
    REQUIRE_GPU(cudaFree(a));
    REQUIRE_GPU(cudaFree(x));
    REQUIRE_GPU(cudaFree(work));
    REQUIRE_GPU(cublasDestroy(blas));
    REQUIRE_GPU(cusolverDnDestroy(handle));
}

// Optional fully double GEMM path, with A(G,r) in column-major order.
// Keep W complex and do not silently make the static response Hermitian.
extern "C" void tnn_chi_dp(cublasHandle_t blas, cudaStream_t stream, int n,
                            int rows, int frequencies, const Z* a, const Z* w, Z* chi) {
    const int block = 4096;
    Z* temp;
    REQUIRE_GPU(cudaMalloc(&temp, sizeof(Z)*n*block));
    for (int ie = 0; ie < frequencies; ++ie) {
        Z* out = chi + size_t(ie)*n*n;
        for (int j = 0; j < rows; j += block) {
            const int r = rows-j < block ? rows-j : block;
            const Z* data = a + size_t(j)*n;
            const Z* weights = w + size_t(ie)*rows + j;
            conjugate_weight<<<4096,256,0,stream>>>(n, size_t(n)*r, data, weights, temp);
            REQUIRE_GPU(cudaGetLastError());
            REQUIRE_GPU(cublasZgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, r,
                                    &one, temp, n, data, n, &one, out, n));
        }
    }
    REQUIRE_GPU(cudaStreamSynchronize(stream));
    REQUIRE_GPU(cudaFree(temp));
}
