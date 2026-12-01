# Project 2 — Distributed K-select

Find the value at zero-based rank `K` in an unsorted array. Both C++ backends use the same in-place three-way partition. The OpenMPI backend reads one contiguous slice per process and combines partition counts to narrow the search. Its pivots are deterministic midpoints of the remaining value range.

The selection library lives in `include/kselect/` and `src/`. The integration tests in `tests/` exercise both executables through their command-line interfaces.

## Build and test

From the repository root, enter the development shell.

```sh
cd project-2
devenv shell
just test
just clang
just lint
just format-check
```

The shell pins GCC, Clang and its tools, OpenMPI, CMake, Ninja, just, and Python to the same Nixpkgs snapshot as Project 1. To upgrade that snapshot, change the revision in `devenv.yaml` and run `devenv update nixpkgs`. The C++ targets use C++23. Run `just format` to apply the clang-format style.

The devenv shell includes clangd. Run `just build` to generate `build/compile_commands.json`, then launch your editor from the shell so clangd can find the MPI headers. The database covers both the sequential and MPI targets.

## Run

Both backends take a binary file of contiguous, native-endian unsigned 32-bit integers with no header, followed by the zero-based rank. Use the same input path on all MPI processes.

```sh
python3 -c 'import struct; open("sample.bin", "wb").write(struct.pack("=5I", 10, 4, 5, 4, 2))'
./build/kselect-sequential sample.bin 2
mpirun -n 3 ./build/kselect-mpi sample.bin 2
```

Both commands select `4` because the sorted values are `2, 4, 4, 5, 10`. The reported duration covers selection in microseconds. The MPI measurement includes the selection collectives and excludes reading the input and MPI startup.

`tools/kselect_reference.py` is the original standalone Python demo. `Project_2_Report.pdf` and `results.xlsx` describe the historical implementation and measurements. The MPI pivot strategy and collective communication have changed, so record the revision and run parameters when comparing timings.
