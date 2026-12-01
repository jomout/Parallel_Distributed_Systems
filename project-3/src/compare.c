#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int compare_files(FILE* first, FILE* second) {
    unsigned char left[4096];
    unsigned char right[4096];

    for (;;) {
        const size_t left_count = fread(left, 1, sizeof(left), first);
        const size_t right_count = fread(right, 1, sizeof(right), second);
        if (ferror(first) || ferror(second)) {
            fputs("Cannot read input files.\n", stderr);
            return 2;
        }
        if (left_count != right_count || memcmp(left, right, left_count) != 0) {
            puts("Arrays are not equal.");
            return 1;
        }
        if (left_count < sizeof(left)) {
            puts("Arrays are equal.");
            return 0;
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 1 && argc != 3) {
        fprintf(stderr, "Usage: %s [FIRST.bin SECOND.bin]\n", argv[0]);
        return 2;
    }
    const char* first_path = argc == 3 ? argv[1] : "array_data.bin";
    const char* second_path = argc == 3 ? argv[2] : "v3_2.bin";
    FILE* first = fopen(first_path, "rb");
    if (first == NULL) {
        fprintf(stderr, "Cannot open input file %s\n", first_path);
        return 2;
    }
    FILE* second = fopen(second_path, "rb");
    if (second == NULL) {
        fprintf(stderr, "Cannot open input file %s\n", second_path);
        fclose(first);
        return 2;
    }

    const int result = compare_files(first, second);
    fclose(first);
    fclose(second);
    return result;
}
