#include "execution.h"
#include "runner.cuh"
#include "stencil.cuh"

namespace {

__global__ void simulate(const int* current, int* next, int width, int block_width,
                         int tile_width) {
    extern __shared__ int cache[];

    const auto region = ising::block_region(width, block_width, blockIdx.y, blockIdx.x);
    const int stride = block_width + 2;
    const auto patch = ising::thread_patch(region, tile_width, threadIdx.y, threadIdx.x);

    for (int row = patch.row; row < patch.row_end; ++row) {
        for (int column = patch.column; column < patch.column_end; ++column) {
            ising::cache_spin(cache, stride, current, width, region, row, column);
        }
    }
    __syncthreads();

    for (int row = patch.row; row < patch.row_end; ++row) {
        for (int column = patch.column; column < patch.column_end; ++column) {
            const int cell = (region.row + row) * width + region.column + column;
            next[cell] = ising::shared_spin(cache, stride, row, column);
        }
    }
}

} // namespace

int ising_run_backend(int argc, char** argv) {
    return ising::run_cuda(argc, argv,
                           {ISING_CUDA_TILED, true, "v3_2.bin",
                            [](const ising::LaunchConfig& config, const int* current, int* next) {
                                simulate<<<config.grid, config.block, config.shared_bytes>>>(
                                    current, next, config.width, config.block_width,
                                    config.tile_width);
                            }});
}
