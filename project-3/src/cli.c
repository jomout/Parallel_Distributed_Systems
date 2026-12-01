#include "cli.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static bool parse_number(const char* token, uintmax_t minimum, uintmax_t maximum,
                         uintmax_t* result) {
    if (*token < '0' || *token > '9') {
        return false;
    }

    char* end;
    errno = 0;
    const uintmax_t value = strtoumax(token, &end, 10);
    if (errno || *end != '\0' || value < minimum || value > maximum) {
        return false;
    }
    *result = value;
    return true;
}

static bool parse_integer(const char* token, int minimum, int* value) {
    uintmax_t parsed;
    if (!parse_number(token, (uintmax_t)minimum, INT_MAX, &parsed)) {
        return false;
    }
    *value = (int)parsed;
    return true;
}

static bool ends_token(int character) {
    switch (character) {
    case EOF:
    case ' ':
    case '\t':
    case '\n':
    case '\r':
    case '\f':
    case '\v':
        return true;
    default:
        return false;
    }
}

static bool prompt_integer(const char* prompt, int minimum, int* value) {
    fputs(prompt, stdout);
    fflush(stdout);

    char token[64];
    if (scanf("%63s", token) == 1 && ends_token(getchar()) &&
        parse_integer(token, minimum, value)) {
        return true;
    }
    fprintf(stderr, "Expected an integer between %d and %d.\n", minimum, INT_MAX);
    return false;
}

static bool prompt_options(IsingBackend backend, IsingOptions* options) {
    return prompt_integer("Enter the lattice width: ", 1, &options->width) &&
           prompt_integer("Enter the number of iterations: ", 0, &options->iterations) &&
           (backend == ISING_SEQUENTIAL ||
            prompt_integer("Enter the block width: ", 1, &options->block_width)) &&
           (backend != ISING_CUDA_TILED ||
            prompt_integer("Enter the tile width: ", 1, &options->tile_width));
}

static void print_usage(FILE* stream, const char* program, IsingBackend backend) {
    fprintf(stream, "Usage: %s WIDTH ITERATIONS [--seed N] [--output FILE]", program);
    if (backend != ISING_SEQUENTIAL) {
        fputs(" [--block N]", stream);
    }
    if (backend == ISING_CUDA_TILED) {
        fputs(" [--tile N]", stream);
    }
    fputs("\nRun without arguments for interactive input.\n", stream);
}

static bool parse_option(const char* name, const char* value, IsingBackend backend,
                         IsingOptions* options) {
    if (strcmp(name, "--seed") == 0) {
        uintmax_t seed;
        if (parse_number(value, 0, UINT32_MAX, &seed)) {
            options->seed = (uint32_t)seed;
            return true;
        }
    } else if (strcmp(name, "--output") == 0 && *value != '\0') {
        options->output = value;
        return true;
    } else if (strcmp(name, "--block") == 0 && backend != ISING_SEQUENTIAL) {
        return parse_integer(value, 1, &options->block_width);
    } else if (strcmp(name, "--tile") == 0 && backend == ISING_CUDA_TILED) {
        return parse_integer(value, 1, &options->tile_width);
    }
    return false;
}

IsingCliResult ising_parse_cli(int argc, char** argv, IsingBackend backend,
                               const char* default_output, IsingOptions* options) {
    *options = (IsingOptions){
        .block_width = 16,
        .tile_width = backend == ISING_CUDA_TILED ? 2 : 1,
        .seed = 1,
        .output = default_output,
    };

    if (argc == 1) {
        return prompt_options(backend, options) ? ISING_CLI_READY : ISING_CLI_ERROR;
    }
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        print_usage(stdout, argv[0], backend);
        return ISING_CLI_HELP;
    }
    if (argc < 3 || !parse_integer(argv[1], 1, &options->width) ||
        !parse_integer(argv[2], 0, &options->iterations)) {
        print_usage(stderr, argv[0], backend);
        return ISING_CLI_ERROR;
    }

    for (int index = 3; index < argc; index += 2) {
        if (index + 1 == argc || !parse_option(argv[index], argv[index + 1], backend, options)) {
            fprintf(stderr, "Invalid option or value: %s\n", argv[index]);
            print_usage(stderr, argv[0], backend);
            return ISING_CLI_ERROR;
        }
    }
    return ISING_CLI_READY;
}
