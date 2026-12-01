#include "cuda/stencil.cuh"
#include "ising/lattice.h"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {

bool check_stencil(int width, int block_width, int tile_width) {
    std::vector<int> current(width * width);
    std::vector<int> expected(current.size());
    std::vector<int> updates(current.size());
    ising_initialize(current.data(), current.size(), 42);
    ising_step(current.data(), expected.data(), width);

    const int stride = block_width + 2;
    const int blocks = 1 + (width - 1) / block_width;
    const int threads = 1 + (block_width - 1) / tile_width;
    for (int block_row = 0; block_row < blocks; ++block_row) {
        for (int block_column = 0; block_column < blocks; ++block_column) {
            const auto region = ising::block_region(width, block_width, block_row, block_column);
            std::vector<int> cache(stride * stride, 1000);

            for (int row = 0; row < region.rows; ++row) {
                for (int column = 0; column < region.columns; ++column) {
                    ising::cache_spin(cache.data(), stride, current.data(), width, region, row,
                                      column);
                }
            }

            for (int thread_row = 0; thread_row < threads; ++thread_row) {
                for (int thread_column = 0; thread_column < threads; ++thread_column) {
                    const auto patch =
                        ising::thread_patch(region, tile_width, thread_row, thread_column);
                    for (int row = patch.row; row < patch.row_end; ++row) {
                        for (int column = patch.column; column < patch.column_end; ++column) {
                            const int global_row = region.row + row;
                            const int global_column = region.column + column;
                            const int cell = global_row * width + global_column;
                            ++updates[cell];
                            if (ising::global_spin(current.data(), width, global_row,
                                                   global_column) != expected[cell] ||
                                ising::shared_spin(cache.data(), stride, row, column) !=
                                    expected[cell]) {
                                std::fprintf(stderr,
                                             "Stencil disagrees at (%d, %d) for width %d.\n",
                                             global_row, global_column, width);
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }

    return std::all_of(updates.begin(), updates.end(), [](int count) { return count == 1; });
}

} // namespace

int main() {
    if (!check_stencil(1, 8, 1) || !check_stencil(32, 8, 2) || !check_stencil(19, 8, 1) ||
        !check_stencil(19, 8, 3)) {
        std::fputs("CUDA stencil coverage or parity check failed.\n", stderr);
        return 1;
    }
    return 0;
}
