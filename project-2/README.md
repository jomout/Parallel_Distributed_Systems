# Project 2 — Distributed K-select

Project 2 finds the element at zero-based rank `K` in an unsorted array. Rank 0 selects the smallest value. Equal values occupy separate positions. Both C++23 implementations share an in-place three-way partition that groups values below, equal to, and above a pivot.

- **Sequential.** Reads the whole array and selects a pivot from the current range. Each partition narrows the search to the range containing the rank.
- **OpenMPI.** Each MPI rank reads a contiguous slice with collective MPI file I/O. All ranks partition their active slices around the same deterministic midpoint of the remaining value range. An MPI all-reduce combines the counts below and equal to the pivot so every rank can make the same next decision.

## Build and test

From the repository root, enter the pinned shell. OpenMPI and Python are included in the default environment.

```sh
cd project-2
devenv shell
just test
```

CTest runs both executables, including three-rank MPI checks for duplicate values, uneven slices, more ranks than input values, malformed files, and invalid selection ranks. Run `just clang` for the separate Clang build, `just lint` for clang-tidy, and `just format-check` to check formatting. Run `just format` to apply the style.

For editor support, run `just build` to generate `build/compile_commands.json`. Launch your editor from the development shell so clangd can resolve the OpenMPI headers.

## Run a small example

The two executables use the same arguments, `INPUT.bin K`. Generate a five-element input from inside `project-2/`, then select the third smallest value.

```sh
python3 -c 'import struct; open("sample.bin", "wb").write(struct.pack("=5I", 10, 4, 5, 4, 2))'
./build/kselect-sequential sample.bin 2
mpirun -n 3 ./build/kselect-mpi sample.bin 2
```

Both commands report `Selected value: 4`, followed by the selection duration in microseconds. The sorted order would be `2, 4, 4, 5, 10`.

## Input and timing

- The file is a contiguous array of native-endian unsigned 32-bit integers. It has no header, and its length must be a positive multiple of four bytes.
- For an array of length `N`, valid selection ranks range from `0` to `N - 1`.
- For a multi-node run, the input path must refer to the same file on all participating nodes. Use `mpirun -n N` to set the number of MPI processes. The process count and the selection rank are independent.
- Both timers exclude reading the input. The MPI timer also excludes MPI startup and includes the collectives used during selection. MPI rank zero prints the result and duration.

## Source layout and benchmark data

- [include/kselect](include/kselect/) and [selection.cpp](src/selection.cpp) provide the shared partition and sequential selection routines.
- [src](src/) contains the shared entry point, CLI, and selection logic. [src/backends](src/backends/) contains the sequential and MPI implementations, including their input and execution paths.
- [tests](tests/) contains the command-line integration suite.
- [kselect_reference.py](tools/kselect_reference.py) is the original standalone Python demo. Run it with `python3 tools/kselect_reference.py`.
- The [project report](reports/Project_2_Report.pdf) and [results workbook](reports/results.xlsx) describe the historical implementation and measurements.

The refactor changed the MPI pivot strategy and collective communication. For new benchmarks, record the source revision, compiler, input checksum, selection rank, MPI process count, node allocation, and selection duration.
