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
constexpr int kGrid = (N + kBlockThreads * 2 - 1) / (kBlockThreads * 2);
static_assert(kGrid <= 1024, "block_totals scan needs to fit in a single block-scan pass");

// TODO: implement an inclusive prefix sum (scan).
//   out[i] = in[0] + in[1] + ... + in[i]
// tiled Brent-Kung
__global__ void bk_scan(const float* in, float* out, float* block_totals, unsigned int n) {
    extern __shared__ float smem[];

    cg::thread_block block = cg::this_thread_block();

    const unsigned int tr = block.thread_rank();
    const unsigned int bs = block.size();
    const unsigned int bn = block.group_index().x;

    float* sums = smem; // sums[bs*2]

    // load shared memory
    // every thread processes 2 elements so
    // the segment of in the input this array processes is blocknum*blocksize*2
    const unsigned int seg = bn*bs*2;
    const unsigned int seg0 = seg+tr*2+0;
    const unsigned int seg1 = seg0+1;
    sums[tr*2+0] = seg0 < n ? in[seg0] : 0;
    sums[tr*2+1] = seg1 < n ? in[seg1] : 0;

    block.sync();

    auto elem_index = [&] (unsigned int stride) -> unsigned int {
        return (tr + 1) * 2 * stride - 1;
    };

    // reduction-tree
    for (unsigned int s = 1; s <= bs; s *= 2) {
        unsigned int i = elem_index(s);
        if (i < bs*2) {
            sums[i] += sums[i - s];
        }
        // process one level at a time
        block.sync();
    }

    // reduction-tree leaves some elements only partially summed
    // fill in those elements

    for (unsigned s = bs/2; s >= 1; s /= 2) {
        unsigned int i = elem_index(s);
        if (i+s < bs*2) {
           sums[i+s] += sums[i];
        }
        block.sync();
    }

    if (seg0 < n) out[seg0] = sums[tr*2+0];
    if (seg1 < n) out[seg1] = sums[tr*2+1];

    if (block_totals && tr == 0) {
        block_totals[bn] = sums[bs*2-1];
    }
}

__global__ void bk_fold(const float* block_totals, float* inout, unsigned int N) {
    cg::thread_block block = cg::this_thread_block();

    const unsigned int tr = block.thread_rank();
    const unsigned int bs = block.size();
    const unsigned int bn = block.group_index().x;
    const unsigned int seg = bn*bs*2;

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
        if (seg+tr*2 < N) inout[seg+tr*2] += prefix;
        if (seg+tr*2+1 < N) inout[seg+tr*2+1] += prefix;
    }
}

// Inclusive prefix sum. Ground truth via cub::DeviceScan::InclusiveSum;
// custom implementation is a tiled Brent-Kung block scan (bk_scan) plus a
// second block-scan pass over the per-block totals and an add-back pass
// (bk_fold) to fold those totals into each block's segment.
class BKScan : public Kernel {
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
            bk_scan<<<kGrid, kBlockThreads, sizeof(float) * kBlockThreads * 2>>>(d_in_, d_out_custom_, d_block_totals_, N);
            bk_scan<<<1, kGrid, sizeof(float) * kGrid * 2>>>(d_block_totals_, d_block_totals_, nullptr, kGrid);
            bk_fold<<<kGrid, kBlockThreads>>>(d_block_totals_, d_out_custom_, N);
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

REGISTER_KERNEL(BKScan, "bk_scan")
