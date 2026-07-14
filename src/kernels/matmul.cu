#include "kernel.hpp"
#include "cuda_utils.cuh"
#include "compare.hpp"

#include <cublas_v2.h>

#include <random>
#include <vector>

namespace {

constexpr int M = 1024;
constexpr int K = 1024;
constexpr int N = 1024;
constexpr int TILE = 32;

__global__ void matmul_tiled_kernel(const float* A, const float* B, float* C, int m, int n, int k) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    int numTiles = (k + TILE - 1) / TILE;
    for (int t = 0; t < numTiles; ++t) {
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < m && aCol < k) ? A[row * k + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < k && col < n) ? B[bRow * n + col] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < TILE; ++i) {
            acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        C[row * n + col] = acc;
    }
}

// C = A * B, row-major, M x K times K x N. Ground truth via cublasSgemm
// (pinned to pedantic/full-precision math so it's a true fp32 reference,
// not TF32-reduced), custom via a shared-memory tiled kernel.
class MatmulKernel : public Kernel {
public:
    const char* name() const override { return "matmul"; }

    void setup() override {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h_a((size_t)M * K), h_b((size_t)K * N);
        for (auto& v : h_a) v = dist(rng);
        for (auto& v : h_b) v = dist(rng);

        CUDA_CHECK(cudaMalloc(&d_a_, (size_t)M * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b_, (size_t)K * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_c_gt_, (size_t)M * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_c_custom_, (size_t)M * N * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_a_, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b_, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));

        h_c_gt_.resize((size_t)M * N);
        h_c_custom_.resize((size_t)M * N);

        CUBLAS_CHECK(cublasCreate(&handle_));
        CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH));
    }

    double run_ground_truth() override {
        const float alpha = 1.0f, beta = 0.0f;
        // Row-major A(MxK) * B(KxN) = C(MxN) via column-major cuBLAS: compute
        // C^T = B^T * A^T, which reinterprets our row-major buffers directly
        // as column-major without any transpose/copy.
        double ms = time_repeated(kTimingIters, [&] {
            CUBLAS_CHECK(cublasSgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N,
                                      N, M, K,
                                      &alpha,
                                      d_b_, N,
                                      d_a_, K,
                                      &beta,
                                      d_c_gt_, N));
        });
        CUDA_CHECK(cudaMemcpy(h_c_gt_.data(), d_c_gt_, h_c_gt_.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return ms;
    }

    double run_custom() override {
        dim3 block(TILE, TILE);
        dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
        double ms = time_repeated(kTimingIters, [&] {
            matmul_tiled_kernel<<<grid, block>>>(d_a_, d_b_, d_c_custom_, M, N, K);
        });
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_c_custom_.data(), d_c_custom_, h_c_custom_.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return ms;
    }

    bool verify(double& max_abs_err, double& max_rel_err) override {
        return compare_arrays(h_c_custom_.data(), h_c_gt_.data(), (size_t)M * N, 1e-2, 1e-3, max_abs_err, max_rel_err);
    }

    void teardown() override {
        cublasDestroy(handle_);
        cudaFree(d_a_);
        cudaFree(d_b_);
        cudaFree(d_c_gt_);
        cudaFree(d_c_custom_);
    }

private:
    float* d_a_ = nullptr;
    float* d_b_ = nullptr;
    float* d_c_gt_ = nullptr;
    float* d_c_custom_ = nullptr;
    std::vector<float> h_c_gt_, h_c_custom_;
    cublasHandle_t handle_{};
};

} // namespace

REGISTER_KERNEL(MatmulKernel, "matmul")
