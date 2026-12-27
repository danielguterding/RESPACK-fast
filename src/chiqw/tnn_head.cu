// SPDX-License-Identifier: GPL-3.0-only
// Static TNN cRPA, q = 0. For a fixed k and a fixed Cartesian axis
// form I^H diag(G_axis) J in complex double precision. No change to
// the nonlocal contribution, occupation factors or small denominators.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace {
using Z = cuDoubleComplex;

__global__ void scale_g(int ng, size_t count, const double* g,
                        const Z* in, Z* out) {
    for (size_t s = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
         s < count; s += size_t(blockDim.x) * gridDim.x) {
        const double a = g[s % ng];
        const Z v = in[s];
        out[s] = make_cuDoubleComplex(a * v.x, a * v.y);
    }
}

struct Workspace {
    cublasHandle_t handle = nullptr;
    Z* storage = nullptr;
    double* g = nullptr;
    ~Workspace() {
        if (handle) cublasDestroy(handle);
        if (storage) cudaFree(storage);
        if (g) cudaFree(g);
    }
};

#define CHECK_GPU(op) do {                                           \
    const int code = static_cast<int>(op);                            \
    if (code != 0) {                                                  \
        std::fprintf(stderr, "tnn_head line %d, status %d\n",          \
                     __LINE__, code);                                 \
        return __LINE__;                                              \
    }                                                                 \
} while (false)
} // namespace

extern "C" int tnn_head(int ng, int ld, int ni, int nj,
                         const double* g, const Z* ci, const Z* cj, Z* out) {
    if (ng < 1 || ng > ld || ni < 1 || nj < 1) return -1;
    const size_t a = size_t(ni) * ng, b = size_t(nj) * ng, c = size_t(ni) * nj;
    Workspace w;
    CHECK_GPU(cublasCreate(&w.handle));
    CHECK_GPU(cudaMalloc(&w.storage, sizeof(Z) * (a + 2 * b + c)));
    CHECK_GPU(cudaMalloc(&w.g, sizeof(double) * 3 * ng));
    Z* di = w.storage;
    Z* dj = di + a;
    Z* gj = dj + b;
    Z* sum = gj + b;
    const Z one = make_cuDoubleComplex(1., 0.), zero = make_cuDoubleComplex(0., 0.);
    const size_t width = ng * sizeof(Z), pitch = ld * sizeof(Z);
    CHECK_GPU(cudaMemcpy(w.g, g, sizeof(double) * 3 * ng, cudaMemcpyHostToDevice));
    CHECK_GPU(cudaMemcpy2D(di, width, ci, pitch, width, ni, cudaMemcpyHostToDevice));
    CHECK_GPU(cudaMemcpy2D(dj, width, cj, pitch, width, nj, cudaMemcpyHostToDevice));
    for (int d = 0; d < 3; ++d) {
        scale_g<<<4096, 256>>>(ng, b, w.g + d * ng, dj, gj);
        CHECK_GPU(cudaGetLastError());
        CHECK_GPU(cublasZgemm(w.handle, CUBLAS_OP_C, CUBLAS_OP_N, ni, nj, ng, &one,
                              di, ng, gj, ng, &zero, sum, ni));
        CHECK_GPU(cudaMemcpy(out + d * c, sum, sizeof(Z) * c, cudaMemcpyDeviceToHost));
    }
    return 0;
}
