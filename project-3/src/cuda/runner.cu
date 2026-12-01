#include "runner.cuh"

#include "ising/lattice.h"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ising {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct DeviceFree {
    void operator()(int* address) const noexcept {
        cudaFree(address);
    }
};
using DeviceBuffer = std::unique_ptr<int, DeviceFree>;

DeviceBuffer allocate_device(std::size_t bytes) {
    int* address = nullptr;
    check_cuda(cudaMalloc(&address, bytes), "cudaMalloc");
    return DeviceBuffer(address);
}

class CudaEvent {
public:
    CudaEvent() {
        check_cuda(cudaEventCreate(&event_), "cudaEventCreate");
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    ~CudaEvent() {
        cudaEventDestroy(event_);
    }

    cudaEvent_t get() const noexcept {
        return event_;
    }

private:
    cudaEvent_t event_;
};

LaunchConfig make_config(const IsingOptions& options, std::size_t shared_bytes) {
    int device;
    cudaDeviceProp properties{};
    check_cuda(cudaGetDevice(&device), "get current CUDA device");
    check_cuda(cudaGetDeviceProperties(&properties, device), "read CUDA device limits");

    const int threads = 1 + (options.block_width - 1) / options.tile_width;
    const int blocks = 1 + (options.width - 1) / options.block_width;
    if (threads > properties.maxThreadsDim[0] || threads > properties.maxThreadsDim[1] ||
        threads > properties.maxThreadsPerBlock / threads) {
        throw std::runtime_error("block and tile widths exceed the device thread limit");
    }
    if (blocks > properties.maxGridSize[0] || blocks > properties.maxGridSize[1]) {
        throw std::runtime_error("lattice and block widths exceed the device grid limit");
    }
    if (shared_bytes > properties.sharedMemPerBlock) {
        throw std::runtime_error("block width exceeds the device shared-memory limit");
    }

    return {dim3(blocks, blocks), dim3(threads, threads), shared_bytes,
            options.width,        options.block_width,    options.tile_width};
}

} // namespace

int run_cuda(int argc, char** argv, const CudaVariant& variant) {
    IsingOptions options;
    const auto parsed = ising_parse_cli(argc, argv, variant.backend, variant.output, &options);
    if (parsed != ISING_CLI_READY) {
        return parsed == ISING_CLI_HELP ? EXIT_SUCCESS : 2;
    }

    std::size_t cells;
    std::size_t block_cells;
    if (!ising_lattice_size(options.width, &cells) ||
        !ising_lattice_size(options.block_width, &block_cells) ||
        options.tile_width > options.block_width) {
        std::fputs("Invalid lattice, block, or tile width.\n", stderr);
        return 2;
    }

    std::size_t shared_cells = 0;
    if (variant.use_shared_memory && !ising_lattice_size(options.block_width + 2, &shared_cells)) {
        std::fputs("Shared-memory block width is too large.\n", stderr);
        return 2;
    }

    try {
        const auto config = make_config(options, shared_cells * sizeof(int));
        std::vector<int> lattice(cells);
        ising_initialize(lattice.data(), lattice.size(), options.seed);

        const std::size_t bytes = lattice.size() * sizeof(int);
        auto current = allocate_device(bytes);
        auto next = allocate_device(bytes);
        check_cuda(cudaMemcpy(current.get(), lattice.data(), bytes, cudaMemcpyHostToDevice),
                   "copy initial lattice to the GPU");

        const CudaEvent start;
        const CudaEvent stop;
        check_cuda(cudaEventRecord(start.get()), "record start event");
        for (int iteration = 0; iteration < options.iterations; ++iteration) {
            variant.launch(config, current.get(), next.get());
            check_cuda(cudaGetLastError(), "launch simulation kernel");
            current.swap(next);
        }
        check_cuda(cudaEventRecord(stop.get()), "record stop event");
        check_cuda(cudaEventSynchronize(stop.get()), "complete CUDA simulation");

        float elapsed_ms;
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start.get(), stop.get()),
                   "measure elapsed time");
        std::printf("Time Elapsed: %f ms\n", elapsed_ms);
        check_cuda(cudaMemcpy(lattice.data(), current.get(), bytes, cudaMemcpyDeviceToHost),
                   "copy final lattice from the GPU");
        return ising_save(options.output, lattice.data(), lattice.size()) ? EXIT_SUCCESS
                                                                          : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Error: %s\n", error.what());
        return EXIT_FAILURE;
    }
}

} // namespace ising
