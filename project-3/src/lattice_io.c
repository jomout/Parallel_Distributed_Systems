#define _POSIX_C_SOURCE 200809L

#include "ising/lattice.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

bool ising_save(const char* filename, const int* lattice, size_t count) {
    struct stat destination;
    if (lstat(filename, &destination) == 0) {
        if (!S_ISREG(destination.st_mode)) {
            fprintf(stderr, "Output must be a regular file: %s\n", filename);
            return false;
        }
    } else if (errno != ENOENT) {
        fprintf(stderr, "Cannot access output file %s\n", filename);
        return false;
    }

    const char suffix[] = ".tmp.XXXXXX";
    const size_t length = strlen(filename);
    if (length > SIZE_MAX - sizeof(suffix)) {
        fputs("Output path is too long.\n", stderr);
        return false;
    }
    char* temporary = malloc(length + sizeof(suffix));
    if (temporary == NULL) {
        fputs("Cannot allocate the temporary output path.\n", stderr);
        return false;
    }
    memcpy(temporary, filename, length);
    memcpy(temporary + length, suffix, sizeof(suffix));

    const int descriptor = mkstemp(temporary);
    if (descriptor == -1) {
        fprintf(stderr, "Cannot create temporary output for %s\n", filename);
        free(temporary);
        return false;
    }

    bool saved = false;
    FILE* file = fdopen(descriptor, "wb");
    if (file != NULL) {
        const bool complete = fwrite(lattice, sizeof(int), count, file) == count;
        const int closed = fclose(file);
        saved = complete && closed == 0 && rename(temporary, filename) == 0;
    } else {
        close(descriptor);
    }

    if (!saved) {
        unlink(temporary);
        fprintf(stderr, "Cannot write output file %s\n", filename);
    }
    free(temporary);
    return saved;
}
