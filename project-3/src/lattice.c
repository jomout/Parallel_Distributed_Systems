#include "ising/lattice.h"

#include <limits.h>
#include <stdint.h>

bool ising_lattice_size(int width, size_t* count) {
    // CUDA kernels use signed int indices for width * width cells.
    if (width <= 0 || width > INT_MAX / width) {
        return false;
    }
    const size_t cells = (size_t)width * (size_t)width;
    if (cells > SIZE_MAX / sizeof(int)) {
        return false;
    }
    *count = cells;
    return true;
}

void ising_initialize(int* lattice, size_t count, uint32_t seed) {
    for (size_t index = 0; index < count; ++index) {
        seed = seed * UINT32_C(1664525) + UINT32_C(1013904223);
        lattice[index] = (seed >> 31) ? 1 : -1;
    }
}

void ising_step(const int* current, int* next, int width) {
    for (int row = 0; row < width; ++row) {
        for (int column = 0; column < width; ++column) {
            const int sum = current[((row - 1 + width) % width) * width + column] +
                            current[((row + 1) % width) * width + column] +
                            current[row * width + column] +
                            current[row * width + (column - 1 + width) % width] +
                            current[row * width + (column + 1) % width];
            next[row * width + column] = (sum > 0) - (sum < 0);
        }
    }
}
