#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err__ = (call);                                               \
        if (err__ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err__));                                   \
            exit(EXIT_FAILURE);                                                   \
        }                                                                         \
    } while (0)

#define CUBLAS_CHECK(call)                                                        \
    do {                                                                          \
        cublasStatus_t st__ = (call);                                             \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                      \
            fprintf(stderr, "cuBLAS error at %s:%d: status %d\n", __FILE__,       \
                    __LINE__, (int)st__);                                         \
            exit(EXIT_FAILURE);                                                   \
        }                                                                         \
    } while (0)

// Wall-clock timing of device work via CUDA events, recorded on the default
// stream. start() must be called immediately before the work to measure;
// stop_ms() enqueues the stop event and blocks until it completes.
class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start() { CUDA_CHECK(cudaEventRecord(start_)); }

    double stop_ms() {
        CUDA_CHECK(cudaEventRecord(stop_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return static_cast<double>(ms);
    }

private:
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
};

// Default repeat count for time_repeated(). A single cold call is dominated
// by one-time cost (lazy library init/JIT, first-touch allocator setup,
// launch heuristics) that has nothing to do with steady-state kernel cost,
// especially for library-backed ground truths (thrust/cub/cuBLAS) on small
// problem sizes - averaging over many back-to-back calls washes that out.
constexpr int kTimingIters = 50;

// Runs one untimed warm-up call of `fn`, then `iters` more back-to-back on
// the default stream under a single GpuTimer, and returns the average ms
// per call. `fn` must be safe to call repeatedly with identical results
// (e.g. it must not accumulate into its own output across calls) - if the
// operation being timed is in-place/accumulating, reset its state to the
// same starting point at the top of `fn` itself.
template <typename Fn>
double time_repeated(int iters, Fn&& fn) {
    fn(); // warm-up: absorbs lazy init/JIT/first-touch costs, not timed
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    timer.start();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    double total_ms = timer.stop_ms();
    return total_ms / iters;
}
