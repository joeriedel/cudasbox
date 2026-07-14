#include "kernel.hpp"
#include "cuda_utils.cuh"
#include "compare.hpp"

#include <thrust/device_ptr.h>
#include <thrust/transform.h>
#include <thrust/functional.h>

#include <random>
#include <vector>

namespace {

constexpr size_t N = 1u << 24; // ~16.7M elements

__global__ void vecadd_kernel(const float* a, const float* b, float* c, size_t n) {
    size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = idx; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}

// c = a + b. Ground truth via thrust::transform, custom via a hand-written
// grid-stride-loop kernel.
class VecAddKernel : public Kernel {
public:
    const char* name() const override { return "vecadd"; }

    void setup() override {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h_a(N), h_b(N);
        for (size_t i = 0; i < N; ++i) {
            h_a[i] = dist(rng);
            h_b[i] = dist(rng);
        }

        CUDA_CHECK(cudaMalloc(&d_a_, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b_, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_c_gt_, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_c_custom_, N * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_a_, h_a.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b_, h_b.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        h_c_gt_.resize(N);
        h_c_custom_.resize(N);
    }

    double run_ground_truth() override {
        thrust::device_ptr<float> a(d_a_), b(d_b_), c(d_c_gt_);
        double ms = time_repeated(kTimingIters, [&] {
            thrust::transform(a, a + N, b, c, thrust::plus<float>());
        });
        CUDA_CHECK(cudaMemcpy(h_c_gt_.data(), d_c_gt_, N * sizeof(float), cudaMemcpyDeviceToHost));
        return ms;
    }

    double run_custom() override {
        const int block = 256;
        const int grid = 1024;
        double ms = time_repeated(kTimingIters, [&] {
            vecadd_kernel<<<grid, block>>>(d_a_, d_b_, d_c_custom_, N);
        });
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_c_custom_.data(), d_c_custom_, N * sizeof(float), cudaMemcpyDeviceToHost));
        return ms;
    }

    bool verify(double& max_abs_err, double& max_rel_err) override {
        return compare_arrays(h_c_custom_.data(), h_c_gt_.data(), N, 1e-5, 1e-4, max_abs_err, max_rel_err);
    }

    void teardown() override {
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
};

} // namespace

REGISTER_KERNEL(VecAddKernel, "vecadd")
