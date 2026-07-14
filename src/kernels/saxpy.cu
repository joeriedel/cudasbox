#include "kernel.hpp"
#include "cuda_utils.cuh"
#include "compare.hpp"

#include <cublas_v2.h>

#include <random>
#include <vector>

namespace {

constexpr size_t N = 1u << 24; // ~16.7M elements
constexpr float ALPHA = 2.5f;

__global__ void saxpy_kernel(float a, const float* x, float* y, size_t n) {
    size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = idx; i < n; i += stride) {
        y[i] = a * x[i] + y[i];
    }
}

// y = a*x + y (in place). Ground truth via cublasSaxpy, custom via a
// hand-written grid-stride-loop kernel.
class SaxpyKernel : public Kernel {
public:
    const char* name() const override { return "saxpy"; }

    void setup() override {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h_x(N), h_y(N);
        for (size_t i = 0; i < N; ++i) {
            h_x[i] = dist(rng);
            h_y[i] = dist(rng);
        }

        CUDA_CHECK(cudaMalloc(&d_x_, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y_gt_, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y_custom_, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y_pristine_, N * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_x_, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_y_gt_, h_y.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_y_custom_, h_y.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_y_pristine_, h_y.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        h_y_gt_.resize(N);
        h_y_custom_.resize(N);

        CUBLAS_CHECK(cublasCreate(&handle_));
    }

    double run_ground_truth() override {
        // y = a*x + y accumulates into y in place, so repeated calls without
        // resetting would keep adding a*x on top of the previous result and
        // drift away from the correct single-call answer. Reset from a
        // pristine copy every iteration so each timed call does the same
        // real work and the final state is still numerically correct.
        double ms = time_repeated(kTimingIters, [&] {
            CUDA_CHECK(cudaMemcpyAsync(d_y_gt_, d_y_pristine_, N * sizeof(float), cudaMemcpyDeviceToDevice));
            CUBLAS_CHECK(cublasSaxpy(handle_, (int)N, &ALPHA, d_x_, 1, d_y_gt_, 1));
        });
        CUDA_CHECK(cudaMemcpy(h_y_gt_.data(), d_y_gt_, N * sizeof(float), cudaMemcpyDeviceToHost));
        return ms;
    }

    double run_custom() override {
        const int block = 256;
        const int grid = 1024;
        double ms = time_repeated(kTimingIters, [&] {
            CUDA_CHECK(cudaMemcpyAsync(d_y_custom_, d_y_pristine_, N * sizeof(float), cudaMemcpyDeviceToDevice));
            saxpy_kernel<<<grid, block>>>(ALPHA, d_x_, d_y_custom_, N);
        });
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_y_custom_.data(), d_y_custom_, N * sizeof(float), cudaMemcpyDeviceToHost));
        return ms;
    }

    bool verify(double& max_abs_err, double& max_rel_err) override {
        return compare_arrays(h_y_custom_.data(), h_y_gt_.data(), N, 1e-5, 1e-4, max_abs_err, max_rel_err);
    }

    void teardown() override {
        cublasDestroy(handle_);
        cudaFree(d_x_);
        cudaFree(d_y_gt_);
        cudaFree(d_y_custom_);
        cudaFree(d_y_pristine_);
    }

private:
    float* d_x_ = nullptr;
    float* d_y_gt_ = nullptr;
    float* d_y_custom_ = nullptr;
    float* d_y_pristine_ = nullptr;
    std::vector<float> h_y_gt_, h_y_custom_;
    cublasHandle_t handle_{};
};

} // namespace

REGISTER_KERNEL(SaxpyKernel, "saxpy")
