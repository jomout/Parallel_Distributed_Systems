#ifndef ISING_CUDA_STENCIL_CUH
#define ISING_CUDA_STENCIL_CUH

#include <cuda_runtime.h>

namespace ising {

struct BlockRegion {
    int row;
    int column;
    int rows;
    int columns;
};

struct ThreadPatch {
    int row;
    int column;
    int row_end;
    int column_end;
};

__host__ __device__ inline int smaller(int first, int second) {
    return first < second ? first : second;
}

__host__ __device__ inline BlockRegion block_region(int width, int block_width, int block_row,
                                                    int block_column) {
    const int row = block_row * block_width;
    const int column = block_column * block_width;
    return {row, column, smaller(block_width, width - row), smaller(block_width, width - column)};
}

__host__ __device__ inline ThreadPatch thread_patch(const BlockRegion& region, int tile_width,
                                                    int thread_row, int thread_column) {
    const int row = thread_row * tile_width;
    const int column = thread_column * tile_width;
    return {row, column, smaller(row + tile_width, region.rows),
            smaller(column + tile_width, region.columns)};
}

__host__ __device__ inline int previous(int index, int width) {
    return index == 0 ? width - 1 : index - 1;
}

__host__ __device__ inline int next_index(int index, int width) {
    return index == width - 1 ? 0 : index + 1;
}

__host__ __device__ inline int sign(int sum) {
    return (sum > 0) - (sum < 0);
}

__host__ __device__ inline int global_spin(const int* current, int width, int row, int column) {
    return sign(current[previous(row, width) * width + column] +
                current[next_index(row, width) * width + column] +
                current[row * width + previous(column, width)] +
                current[row * width + next_index(column, width)] + current[row * width + column]);
}

__host__ __device__ inline int shared_cell(int row, int column, int stride) {
    return (row + 1) * stride + column + 1;
}

// The stencil reads only the cardinal halo, so the four corners are unused.
__host__ __device__ inline void cache_spin(int* cache, int stride, const int* current, int width,
                                           const BlockRegion& region, int local_row,
                                           int local_column) {
    const int row = region.row + local_row;
    const int column = region.column + local_column;
    const int cell = shared_cell(local_row, local_column, stride);
    cache[cell] = current[row * width + column];
    if (local_row == 0) {
        cache[cell - stride] = current[previous(row, width) * width + column];
    }
    if (local_row == region.rows - 1) {
        cache[cell + stride] = current[next_index(row, width) * width + column];
    }
    if (local_column == 0) {
        cache[cell - 1] = current[row * width + previous(column, width)];
    }
    if (local_column == region.columns - 1) {
        cache[cell + 1] = current[row * width + next_index(column, width)];
    }
}

__host__ __device__ inline int shared_spin(const int* cache, int stride, int local_row,
                                           int local_column) {
    const int cell = shared_cell(local_row, local_column, stride);
    return sign(cache[cell - stride] + cache[cell + stride] + cache[cell - 1] + cache[cell + 1] +
                cache[cell]);
}

} // namespace ising

#endif
