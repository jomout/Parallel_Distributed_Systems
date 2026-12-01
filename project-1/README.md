# Project 1 — Sparse graph contraction

Project 1 contracts a square sparse matrix using round-robin clusters. Vertex `i` belongs to cluster `i % clusters`, and each output entry is the sum of all input weights between the corresponding clusters. The sequential, Pthreads, OpenMP, and OpenCilk executables share the same Matrix Market reader and contraction kernel.

## Layout

- `include/graph_minor/` holds the shared core library headers.
- `src/` holds the implementations and backend dispatch. `cli.cpp` handles arguments for all backends, and `main.cpp` runs the contraction.
- `tests/` holds the CTest integration checks.
- `excels/` holds historical benchmark exports.

## Build and test

From the repository root, enter the [devenv](https://devenv.sh/getting-started/) shell, which provides GCC, Clang, CMake, Ninja, and `just`. Project 1 uses C++23.

The development tools share the exact Nixpkgs snapshot pinned in `devenv.yaml` and `devenv.lock`. To upgrade them, update the revision in `devenv.yaml` and run `devenv update nixpkgs`.

```sh
cd project-1
devenv shell
just --list
just build
just test
just clang
```

### Static analysis

The devenv shell includes clangd. Run `just build` to generate `build/compile_commands.json`, then launch your editor from the shell so it can use the pinned clangd. The default database covers the sequential, Pthreads, and OpenMP targets.

Run the clang-tidy static analyzer checks with `just lint`. This builds in `build-tidy/`.

The analysis covers the shared library, sequential, Pthreads, and OpenMP targets. The OpenCilk target requires its own compiler extensions.

Run `just format` to apply the project's clang-format style to the C++ files. Run `just format-check` to check formatting without editing files.

## Run

```sh
./build/graph-minor-sequential matrix.mtx --clusters 300 --output sequential.txt
./build/graph-minor-pthreads matrix.mtx --clusters 300 --threads 4 --output pthreads.txt
./build/graph-minor-openmp matrix.mtx --clusters 300 --threads 4 --output openmp.txt
cmp sequential.txt pthreads.txt
cmp sequential.txt openmp.txt
```

The input must be a square Matrix Market coordinate matrix with real, integer, or pattern entries. Unsorted records and duplicate coordinates are supported. Weights and cluster sums use double precision. Symmetric, skew-symmetric, and real-valued Hermitian input must store entries in the lower triangle. Use `general` for a matrix stored in full. The reader expands triangular storage and uses Matrix Market row and column order. Earlier versions swapped these coordinates, so results for asymmetric matrices can differ.

The defaults are 4,000 clusters and `output.txt`. Pthreads and OpenMP default to four workers. Output is sorted by zero-based cluster row and column and omits zero sums. Output must name a regular file or a new path. A successful write replaces the destination atomically. The benchmark reports contraction time in microseconds, excluding input parsing and output writing.

## Historical benchmark exports

- In `excels/OpenMP/bcsstk15.csv` and `excels/PThreads/bcsstk15.csv`, the `Mean` cluster column disagrees with the five run columns in 80 rows. Use the cluster count from the run columns when rebuilding a summary. The first mean, for example, belongs to 300 clusters.
- `excels/OpenCilk/e30r50002.csv` is tab-delimited. Its dataset name differs from the other backends' `e30r5000.csv` exports. Confirm the input identity before comparing timings and normalize the delimiter in derived datasets.
- For new runs, record the source revision, input name or checksum, backend, compiler and build type, requested worker count, cluster count, and duration in microseconds.

## OpenCilk

On x86-64 Linux, the opt-in devenv profile provides the pinned [OpenCilk 3.0 compiler and runtime](https://github.com/OpenCilk/opencilk-project/releases/tag/opencilk/v3.0). The first activation downloads the upstream archive (about 1.31 GiB). From `project-1`, run:

```sh
devenv --profile opencilk shell
just opencilk
just run-opencilk matrix.mtx 300 4 opencilk.txt
```

The profile exposes `opencilk-clang++` alongside the standard Clang compiler. For a separate OpenCilk installation, pass its compiler explicitly with `just opencilk /path/to/opencilk/bin/clang++`.

The optional run arguments are the cluster count, worker count, and output path. The recipe defaults are 300 clusters, four workers, and `opencilk.txt`.
