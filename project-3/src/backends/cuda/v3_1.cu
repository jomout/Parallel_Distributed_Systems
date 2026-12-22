#include "execution.h"
#include "runner.cuh"
#include "stencil.cuh"

namespace {

__global__ void simulate(const int* current, int* next, int width) {
    extern __shared__ int cache[];

    const auto region = ising::block_region(width, blockDim.x, blockIdx.y, blockIdx.x);
    const int local_row = threadIdx.y;
    const int local_column = threadIdx.x;
    const int stride = blockDim.x + 2;
    const bool active = local_row < region.rows && local_column < region.columns;

    if (active) {
        ising::cache_spin(cache, stride, current, width, region, local_row, local_column);
    }
    // Threads outside a partial edge block still participate in the barrier.
    __syncthreads();
    if (active) {
        const int row = region.row + local_row;
        const int column = region.column + local_column;
        next[row * width + column] = ising::shared_spin(cache, stride, local_row, local_column);
    }
}

} // namespace

int ising_run_backend(int argc, char** argv) {
    return ising::run_cuda(argc, argv,
                           {ISING_CUDA_CELL, true, "v3_1.bin",
                            [](const ising::LaunchConfig& config, const int* current, int* next) {
                                simulate<<<config.grid, config.block, config.shared_bytes>>>(
                                    current, next, config.width);
                            }});
}
