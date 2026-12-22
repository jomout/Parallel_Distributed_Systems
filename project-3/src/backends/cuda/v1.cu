#include "execution.h"
#include "runner.cuh"
#include "stencil.cuh"

namespace {

__global__ void simulate(const int* current, int* next, int width) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < width && column < width) {
        next[row * width + column] = ising::global_spin(current, width, row, column);
    }
}

} // namespace

int ising_run_backend(int argc, char** argv) {
    return ising::run_cuda(argc, argv,
                           {ISING_CUDA_CELL, false, "v1.bin",
                            [](const ising::LaunchConfig& config, const int* current, int* next) {
                                simulate<<<config.grid, config.block>>>(current, next,
                                                                        config.width);
                            }});
}
