# Project 3 — Ising model

Project 3 updates a two-dimensional Ising lattice with periodic boundaries.

## Layout

- `include/ising/` contains the shared lattice API.
- `src/` contains the sequential simulation, CLI, lattice I/O, and comparison utility.
- `src/cuda/` contains the four CUDA kernels, the shared stencil helpers, and the host runner.
- `tests/` contains CPU checks and CUDA comparisons against the sequential implementation.

## Build and test

From the repository root:

```sh
cd project-3
devenv shell
just test
just clang
just lint
just format-check
```

`just build` builds `build/ising-sequential` and `build/ising-compare`.
Run `just format` to apply the clang-format style.

```sh
./build/ising-sequential 19 5 --seed 42 --output sequential.bin
./build/ising-compare first.bin second.bin
```

The positional arguments are the lattice width and iteration count. Run a simulation without arguments to use the interactive prompts. All backends default to seed 1 and use the same generator, so identical seeds and dimensions produce the same starting lattice. `--seed` accepts unsigned 32-bit integers.

Output is a row-major array of native `int` values. A successful write replaces the output file atomically. The sequential default is `array_data.bin`, and the CUDA defaults are `v1.bin`, `v2.bin`, `v3_1.bin`, and `v3_2.bin`. The comparison utility compares the entire files and returns 0 for a match, 1 for a difference, or 2 for an error. With no arguments it compares `array_data.bin` and `v3_2.bin`.

The shell provides clangd. Launch your editor from the shell so it can use the pinned tool and headers. The `.clangd` configuration reads the C flags from `build/compile_commands.json`.

## CUDA build and clangd

On Linux, activate the profile to get the pinned CUDA 12.9 toolkit components. CMake uses NVIDIA's compiler for all four variants and exports their compiler flags.

```sh
devenv --profile cuda shell
just cuda
./build-cuda/ising-v3_2 19 5 --seed 42 --block 8 --tile 3 --output cuda.bin
./build-cuda/ising-compare sequential.bin cuda.bin
```

This builds `ising-v1`, `ising-v2`, `ising-v3_1`, and `ising-v3_2` in `build-cuda/`. The default CUDA architecture list is `61;75`. To select a different compute capability, pass it to the recipe, for example `just cuda 86`. CUDA defaults to a block width of 16. The tiled variants accept `--tile` and default to a tile width of 2. A tile cannot be wider than its block.

| Variant | Cells per thread | Stencil reads                      |
| ------- | ---------------- | ---------------------------------- |
| `v1`    | One              | Global memory                      |
| `v2`    | A square tile    | Global memory                      |
| `v3_1`  | One              | Shared memory with a one-cell halo |
| `v3_2`  | A square tile    | Shared memory with a one-cell halo |

With a compatible NVIDIA GPU and driver, run `just test-cuda` to compare all four variants against the sequential simulation. The parity test includes partial blocks, tile widths that do not divide the block width, a single-cell lattice, and zero iterations. To run the CUDA build's CPU-only tests, including the shared stencil coverage test, use `ctest --test-dir build-cuda -LE gpu`.

For CUDA editing, launch your editor from that profile shell. clangd reads `build-cuda/compile_commands.json` for `.cu` and `.cuh` files and analyzes their host compilation. The build still compiles the GPU code for the selected architectures.

`Parallel_3_Report.pdf` and `results.xlsx` contain historical results. The current CUDA timer measures the kernel sequence using events in the same stream and excludes host-device copies. The refactor changed initialization, halo handling, and synchronization, so record the revision when comparing timings.
