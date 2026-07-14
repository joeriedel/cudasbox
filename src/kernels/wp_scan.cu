#include "kernel.hpp"
#include "cuda_utils.cuh"
#include "compare.hpp"

#include <cub/device/device_scan.cuh>
#include <cooperative_groups.h>

#include <random>
#include <vector>

namespace cg = cooperative_groups;

namespace {

constexpr size_t N = 1u << 20; // ~1M elements (kept small-ish for a fast dev loop)

constexpr int kBlockThreads = 1024;
constexpr int kGrid = (N + kBlockThreads - 1) / kBlockThreads;
static_assert(kGrid <= 1024, "block_totals scan needs to fit in a single block-scan pass");

// TODO: implement an inclusive prefix sum (scan).
//   out[i] = in[0] + in[1] + ... + in[i]

__device__ float wp_scan_shuffle(float val, unsigned int lane) {
    // warp level register based Krogge-Stone
    for (unsigned int i = 1; i < 32; i *= 2) {
       float t = __shfl_up_sync(0xffffffff, val, i);
       if (lane >= i) val +=  t;
    }

    return val;
}

// warp level Krogge-Stone
__global__ void wp_scan(const float* in, float* out, float* block_totals, unsigned int n) {
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    unsigned int lane = warp.thread_rank();
    unsigned int warp_id = warp.meta_group_rank();

    unsigned int bs = block.size();
    unsigned int bn = block.group_index().x;
    unsigned int tr = block.thread_rank();
    unsigned int i = tr + bs*bn;
    float val = i < n ? in[i] : 0;

    __shared__ float warp_totals[kBlockThreads / 32];

    val = wp_scan_shuffle(val, lane);
    if (lane == 31) warp_totals[warp_id] = val;
    block.sync();

    if (warp_id == 0) {
        // prefix warp totals
        float t = warp_totals[lane];
        float v = wp_scan_shuffle(t, lane);
        // warp totals are exclusive sums (they signify where the warp starts)
        warp_totals[lane] = v - warp_totals[lane];
    }

    block.sync();

    val += warp_totals[warp_id];

    if (i < n) out[i] = val;

    if (block_totals && tr == bs - 1) { // last thread in block writes block_totals
       block_totals[bn] = val;
    }
}

__global__ void wp_fold(const float* block_totals, float* inout, unsigned int N) {
    cg::thread_block block = cg::this_thread_block();

    const unsigned int tr = block.thread_rank();
    const unsigned int bs = block.size();
    const unsigned int bn = block.group_index().x;
    const unsigned int seg = bn*bs;

    __shared__ float prefix;

    if (tr == 0) {
        if (bn < 1) {
            prefix = 0;
        } else {
            prefix = block_totals[bn-1];
        }
    }

    block.sync();

    if (prefix != 0) {
        if (seg+tr < N) inout[seg+tr] += prefix;
    }
}

// Inclusive prefix sum. Ground truth via cub::DeviceScan::InclusiveSum;
// custom implementation is a tiled Brent-Kung block scan (bk_scan) plus a
// second block-scan pass over the per-block totals and an add-back pass
// (bk_fold) to fold those totals into each block's segment.
class WPScan : public Kernel {
public:
    const char* name() const override { return "scan"; }

    void setup() override {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h_in(N);
        for (size_t i = 0; i < N; ++i) h_in[i] = dist(rng);

        CUDA_CHECK(cudaMalloc(&d_in_, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_gt_, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_custom_, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_block_totals_, kGrid * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_in_, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        h_out_gt_.resize(N);
        h_out_custom_.resize(N);

        // Query CUB's required scratch size once and allocate it up front, so
        // the timed ground-truth call never has to do its own cudaMalloc -
        // unlike thrust::inclusive_scan, which allocates/frees this scratch
        // internally on every call and would otherwise bury that cost in the
        // "kernel" timing.
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, temp_storage_bytes_, d_in_, d_out_gt_, (int)N));
        CUDA_CHECK(cudaMalloc(&d_temp_storage_, temp_storage_bytes_));
    }

    double run_ground_truth() override {
        double ms = time_repeated(kTimingIters, [&] {
            CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_temp_storage_, temp_storage_bytes_, d_in_, d_out_gt_, (int)N));
        });
        CUDA_CHECK(cudaMemcpy(h_out_gt_.data(), d_out_gt_, N * sizeof(float), cudaMemcpyDeviceToHost));
        return ms;
    }

    double run_custom() override {
        double ms = time_repeated(kTimingIters, [&] {
            wp_scan<<<kGrid, kBlockThreads>>>(d_in_, d_out_custom_, d_block_totals_, N);
            wp_scan<<<1, kGrid>>>(d_block_totals_, d_block_totals_, nullptr, kGrid);
            wp_fold<<<kGrid, kBlockThreads>>>(d_block_totals_, d_out_custom_, N);
        });
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_out_custom_.data(), d_out_custom_, N * sizeof(float), cudaMemcpyDeviceToHost));
        return ms;
    }

    bool verify(double& max_abs_err, double& max_rel_err) override {
        return compare_arrays(h_out_custom_.data(), h_out_gt_.data(), N, 1e-2, 1e-3, max_abs_err, max_rel_err);
    }

    void teardown() override {
        cudaFree(d_in_);
        cudaFree(d_out_gt_);
        cudaFree(d_out_custom_);
        cudaFree(d_block_totals_);
        cudaFree(d_temp_storage_);
    }

private:
    float* d_in_ = nullptr;
    float* d_out_gt_ = nullptr;
    float* d_out_custom_ = nullptr;
    float* d_block_totals_ = nullptr;
    void* d_temp_storage_ = nullptr;
    size_t temp_storage_bytes_ = 0;
    std::vector<float> h_out_gt_, h_out_custom_;
};

} // namespace

REGISTER_KERNEL(WPScan, "wp_scan")
