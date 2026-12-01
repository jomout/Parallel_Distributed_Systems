#ifndef ISING_CLI_H
#define ISING_CLI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ISING_SEQUENTIAL,
    ISING_CUDA_CELL,
    ISING_CUDA_TILED,
} IsingBackend;

typedef struct {
    int width;
    int iterations;
    int block_width;
    int tile_width;
    uint32_t seed;
    const char* output;
} IsingOptions;

typedef enum {
    ISING_CLI_READY,
    ISING_CLI_HELP,
    ISING_CLI_ERROR,
} IsingCliResult;

IsingCliResult ising_parse_cli(int argc, char** argv, IsingBackend backend,
                               const char* default_output, IsingOptions* options);

#ifdef __cplusplus
}
#endif

#endif
