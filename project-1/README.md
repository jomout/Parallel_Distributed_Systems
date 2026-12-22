# Project 1 — Graph minor computation

I designed the algorithm in this project to compute a weighted graph minor by contracting vertex clusters in a graph represented by a square sparse adjacency matrix.

For a requested cluster count `k`, vertex `i` belongs to cluster `i % k`, using zero-based vertex indices. The weight from cluster `a` to cluster `b` is the sum of all input weights from vertices in `a` to vertices in `b`. Edges within a cluster contribute to its diagonal entry.

The C++23 code reads coordinate entries, converts them to compressed sparse row (CSR) storage, and computes one output row per active cluster. The backends share that calculation and differ in how they schedule the rows.

| Executable               | Scheduling                                                 |
| ------------------------ | ---------------------------------------------------------- |
| `graph-minor-sequential` | Processes the cluster rows in a single loop                |
| `graph-minor-pthreads`   | Assigns contiguous ranges of cluster rows to POSIX threads |
| `graph-minor-openmp`     | Uses an OpenMP parallel loop with static scheduling        |
| `graph-minor-opencilk`   | Uses OpenCilk's `cilk_for`                                 |

## Build and test

From the repository root, start the pinned development shell and build the sequential, Pthreads, and OpenMP targets.

```sh
cd project-1
devenv shell
just test
```

The tests cover matrix validation, unsorted coordinates, duplicate and cancelling weights, symmetry expansion, thread partitioning, and recovery from a failed output write. Use `just clang` for a separate Clang build, `just lint` for clang-tidy, and `just format-check` to check formatting. Run `just format` to apply the style.

`just build` generates `build/compile_commands.json` for clangd. Launch the editor from the development shell to use its pinned tools.

## Run a small example

Save the following as `example.mtx`. Matrix Market coordinates start at 1.

```text
%%MatrixMarket matrix coordinate real general
4 4 4
1 2 2
3 4 3
2 1 4
4 4 7
```

Run the three default backends from `project-1/` after building.

```sh
./build/graph-minor-sequential example.mtx --clusters 2 --output sequential.txt
./build/graph-minor-pthreads example.mtx --clusters 2 --threads 4 --output pthreads.txt
./build/graph-minor-openmp example.mtx --clusters 2 --threads 4 --output openmp.txt
cmp sequential.txt pthreads.txt
cmp sequential.txt openmp.txt
```

The output contains zero-based cluster row, cluster column, and weight. For example, the first two matrix entries map to the same cluster pair and produce the first line below.

```text
0 1 5
1 0 4
1 1 7
```

## Input, options, and timing

- The reader accepts square Matrix Market coordinate matrices with real, integer, or pattern entries. Unsorted coordinates and duplicate entries are supported. Weights and sums use `long double` precision, and output retains enough digits to round-trip those values. [Matrix Market file format](https://math.nist.gov/MatrixMarket/formats.html)
- Symmetric, skew-symmetric, and real-valued Hermitian input uses lower triangular storage. The reader expands that storage. Use `general` for a matrix supplied in full.
- `--clusters N` defaults to 4,000. Cluster IDs beyond the vertex count have no vertices. `--threads N` applies to Pthreads and OpenMP and defaults to 4. Both backends cap the requested worker count at the number of active clusters.
- `--output PATH` defaults to `output.txt`. Results are sorted by cluster row and column, omit zero sums, and replace the output file atomically. Use a destination separate from the input.
- The program prints contraction time in microseconds. The timer excludes reading, CSR conversion, and writing.
- To try a larger input, download a matrix and decompress its `.mtx.gz` file before running. [NIST Matrix Market catalog](https://math.nist.gov/MatrixMarket/matrices.html)

## OpenCilk

The opt-in profile supplies a pinned OpenCilk 3.0 compiler and runtime on x86-64 Linux. Its first activation downloads about 1.31 GiB.
[OpenCilk 3.0 release](https://github.com/OpenCilk/opencilk-project/releases/tag/opencilk/v3.0)

From `project-1/`, start the profile shell and run the OpenCilk build and integration test.

```sh
devenv --profile opencilk shell
just opencilk
just run-opencilk example.mtx 2 4 opencilk.txt
cmp sequential.txt opencilk.txt
```

The optional run arguments are cluster count, worker count, and output path. The recipe defaults are 300 clusters, four workers, and `opencilk.txt`. The worker argument sets `CILK_NWORKERS`. To use another OpenCilk installation,
pass its compiler to the build recipe with `just opencilk /path/to/opencilk/bin/clang++`.

## Source layout and benchmark data

- [include/graph_minor](include/graph_minor/) contains the public matrix and contraction interfaces.
- [src](src/) contains Matrix Market I/O, contraction, the CLI, and backend dispatch.
  [src/backends](src/backends/) implements the four cluster schedulers.
- [tests](tests/) contains the matrix and integration tests.
- [reports](reports/) contains historical benchmark exports. In the OpenMP and Pthreads `bcsstk15.csv` files, the `Mean` cluster column disagrees with all five run columns in 80 rows. Use the cluster count from the run columns when rebuilding a summary.
- The historical [OpenCilk e30r50002 export](reports/OpenCilk/e30r50002.csv) is tab-delimited. Confirm the dataset identity before comparing it with the other backends’ `e30r5000.csv` results.

The refactor unified the four backends around a shared contraction kernel, replaced dense preallocation with sparse accumulation, and corrected Matrix Market parsing. The earlier reader swapped the row and column coordinates, which can change results for asymmetric matrices. For new benchmarks, record the input checksum, cluster count, backend, worker count, compiler, and source revision.
