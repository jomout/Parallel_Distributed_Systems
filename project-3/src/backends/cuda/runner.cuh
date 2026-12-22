#ifndef ISING_CUDA_RUNNER_CUH
#define ISING_CUDA_RUNNER_CUH

#include "cli.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace ising {

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t shared_bytes;
    int width;
    int block_width;
    int tile_width;
};

using Launch = void (*)(const LaunchConfig&, const int*, int*);

struct CudaVariant {
    IsingBackend backend;
    bool use_shared_memory;
    const char* output;
    Launch launch;
};

int run_cuda(int argc, char** argv, const CudaVariant& variant);

} // namespace ising

#endif
