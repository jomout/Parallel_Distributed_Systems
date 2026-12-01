#include "ising/lattice.h"

#include <limits.h>
#include <stdio.h>

int main(void) {
    size_t cells = 0;
    if (!ising_lattice_size(3, &cells) || cells != 9 || ising_lattice_size(0, &cells) ||
        ising_lattice_size(-1, &cells) || ising_lattice_size(INT_MAX, &cells)) {
        fputs("Unexpected lattice size.\n", stderr);
        return 1;
    }

    const int initial[] = {1, -1, 1, -1, -1, -1, 1, 1, -1};
    const int expected[] = {1, 1, -1, -1, -1, -1, 1, -1, 1};
    int updated[9];
    ising_step(initial, updated, 3);
    for (size_t index = 0; index < 9; ++index) {
        if (updated[index] != expected[index]) {
            fprintf(stderr, "Unexpected spin at index %zu.\n", index);
            return 1;
        }
    }

    int single = -1;
    int next_spin = 0;
    ising_step(&single, &next_spin, 1);
    if (next_spin != -1) {
        fputs("A single spin should keep its value.\n", stderr);
        return 1;
    }
    return 0;
}
