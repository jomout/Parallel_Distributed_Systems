#include "backends/cuda/stencil.cuh"
#include "ising/lattice.h"

#include <cstdio>
#include <vector>

namespace {

struct StencilCase {
    const char* name;
    int width;
    int block_width;
    int tile_width;
};

bool check_block(const StencilCase& test, const ising::BlockRegion& region,
                 const std::vector<int>& current, const std::vector<int>& expected,
                 std::vector<int>& updates) {
    const int stride = test.block_width + 2;
    const int threads = 1 + (test.block_width - 1) / test.tile_width;
    std::vector<int> cache(stride * stride, 1000);

    // Populate the shared-memory block and its halo before reading the stencil.
    for (int row = 0; row < region.rows; ++row) {
        for (int column = 0; column < region.columns; ++column) {
            ising::cache_spin(cache.data(), stride, current.data(), test.width, region, row,
                              column);
        }
    }

    // Visit each tile exactly as the CUDA threads would.
    for (int thread_row = 0; thread_row < threads; ++thread_row) {
        for (int thread_column = 0; thread_column < threads; ++thread_column) {
            const auto patch =
                ising::thread_patch(region, test.tile_width, thread_row, thread_column);
            for (int row = patch.row; row < patch.row_end; ++row) {
                for (int column = patch.column; column < patch.column_end; ++column) {
                    const int global_row = region.row + row;
                    const int global_column = region.column + column;
                    const int cell = global_row * test.width + global_column;
                    ++updates[cell];

                    const int global =
                        ising::global_spin(current.data(), test.width, global_row, global_column);
                    const int shared = ising::shared_spin(cache.data(), stride, row, column);
                    if (global != expected[cell] || shared != expected[cell]) {
                        std::fprintf(stderr,
                                     "%s: stencil at (%d, %d) expected %d, got global %d and "
                                     "shared %d.\n",
                                     test.name, global_row, global_column, expected[cell], global,
                                     shared);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool check_stencil(const StencilCase& test) {
    std::vector<int> current(test.width * test.width);
    std::vector<int> expected(current.size());
    std::vector<int> updates(current.size());
    ising_initialize(current.data(), current.size(), 42);
    ising_step(current.data(), expected.data(), test.width);

    const int blocks = 1 + (test.width - 1) / test.block_width;
    for (int block_row = 0; block_row < blocks; ++block_row) {
        for (int block_column = 0; block_column < blocks; ++block_column) {
            const auto region =
                ising::block_region(test.width, test.block_width, block_row, block_column);
            if (!check_block(test, region, current, expected, updates)) {
                return false;
            }
        }
    }

    for (std::size_t cell = 0; cell < updates.size(); ++cell) {
        if (updates[cell] != 1) {
            std::fprintf(stderr, "%s: cell %zu was visited %d times, expected once.\n", test.name,
                         cell, updates[cell]);
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    const StencilCase cases[] = {
        {"single_cell", 1, 8, 1},
        {"complete_blocks_and_tiles", 32, 8, 2},
        {"partial_blocks", 19, 8, 1},
        {"partial_blocks_and_tiles", 19, 8, 3},
    };
    for (const auto& test : cases) {
        if (!check_stencil(test)) {
            return 1;
        }
    }
    return 0;
}
