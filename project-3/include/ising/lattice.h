#ifndef ISING_LATTICE_H
#define ISING_LATTICE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

bool ising_lattice_size(int width, size_t* count);
void ising_initialize(int* lattice, size_t count, uint32_t seed);

// Applies one simultaneous update with periodic boundaries to separate buffers
// of width * width cells. Validate width with ising_lattice_size first.
void ising_step(const int* current, int* next, int width);

// Writes native int values and replaces the destination after the file closes.
bool ising_save(const char* filename, const int* lattice, size_t count);

#ifdef __cplusplus
}
#endif

#endif
