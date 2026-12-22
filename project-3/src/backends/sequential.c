#include "cli.h"
#include "execution.h"
#include "ising/lattice.h"

#include <stdio.h>
#include <stdlib.h>

int ising_run_backend(int argc, char** argv) {
    IsingOptions options;
    const IsingCliResult result =
        ising_parse_cli(argc, argv, ISING_SEQUENTIAL, "array_data.bin", &options);
    if (result != ISING_CLI_READY) {
        return result == ISING_CLI_HELP ? EXIT_SUCCESS : 2;
    }

    size_t count;
    if (!ising_lattice_size(options.width, &count)) {
        fputs("Lattice width is too large.\n", stderr);
        return 2;
    }
    int* current = malloc(count * sizeof(*current));
    int* next = malloc(count * sizeof(*next));
    if (current == NULL || next == NULL) {
        free(current);
        free(next);
        fputs("Cannot allocate the lattices.\n", stderr);
        return EXIT_FAILURE;
    }

    ising_initialize(current, count, options.seed);
    for (int iteration = 0; iteration < options.iterations; ++iteration) {
        if (argc == 1) {
            printf("Iteration %d:\n", iteration);
        }
        ising_step(current, next, options.width);
        int* previous = current;
        current = next;
        next = previous;
    }

    const bool saved = ising_save(options.output, current, count);
    free(current);
    free(next);

    if (saved) {
        printf("Array saved to file: %s\n", options.output);
    }
    return saved ? EXIT_SUCCESS : EXIT_FAILURE;
}
