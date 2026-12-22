#include "execution.h"
#include "runner.cuh"
#include "stencil.cuh"

namespace {

__global__ void simulate(const int* current, int* next, int width, int block_width,
                         int tile_width) {
    const auto region = ising::block_region(width, block_width, blockIdx.y, blockIdx.x);
    const auto patch = ising::thread_patch(region, tile_width, threadIdx.y, threadIdx.x);

    for (int local_row = patch.row; local_row < patch.row_end; ++local_row) {
        for (int local_column = patch.column; local_column < patch.column_end; ++local_column) {
            const int row = region.row + local_row;
            const int column = region.column + local_column;
            next[row * width + column] = ising::global_spin(current, width, row, column);
        }
    }
}

} // namespace

int ising_run_backend(int argc, char** argv) {
    return ising::run_cuda(argc, argv,
                           {ISING_CUDA_TILED, false, "v2.bin",
                            [](const ising::LaunchConfig& config, const int* current, int* next) {
                                simulate<<<config.grid, config.block>>>(current, next, config.width,
                                                                        config.block_width,
                                                                        config.tile_width);
                            }});
}
