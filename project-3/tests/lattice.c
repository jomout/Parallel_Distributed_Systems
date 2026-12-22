#include "ising/lattice.h"

#include <limits.h>
#include <stdio.h>

static bool test_lattice_size(void) {
    size_t cells = 0;
    if (!ising_lattice_size(3, &cells) || cells != 9) {
        fputs("Expected a width of 3 to contain 9 cells.\n", stderr);
        return false;
    }

    const int invalid_widths[] = {0, -1, INT_MAX};
    for (size_t index = 0; index < sizeof(invalid_widths) / sizeof(invalid_widths[0]); ++index) {
        if (ising_lattice_size(invalid_widths[index], &cells)) {
            fprintf(stderr, "Accepted invalid lattice width %d.\n", invalid_widths[index]);
            return false;
        }
    }
    return true;
}

static bool test_periodic_boundaries(void) {
    const int initial[] = {1, -1, 1, -1, -1, -1, 1, 1, -1};
    const int expected[] = {1, 1, -1, -1, -1, -1, 1, -1, 1};
    int updated[9];
    ising_step(initial, updated, 3);

    for (size_t index = 0; index < sizeof(expected) / sizeof(expected[0]); ++index) {
        if (updated[index] != expected[index]) {
            fprintf(stderr, "Periodic stencil at index %zu: expected %d, got %d.\n", index,
                    expected[index], updated[index]);
            return false;
        }
    }
    return true;
}

static bool test_single_spin(void) {
    const int initial = -1;
    int updated = 0;
    ising_step(&initial, &updated, 1);

    if (updated != initial) {
        fprintf(stderr, "A single spin should keep its value: expected %d, got %d.\n", initial,
                updated);
        return false;
    }
    return true;
}

int main(void) {
    if (!test_lattice_size() || !test_periodic_boundaries() || !test_single_spin()) {
        return 1;
    }
    return 0;
}
