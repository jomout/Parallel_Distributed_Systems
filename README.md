# Parallel and Distributed Systems Projects

Three course projects explore parallelism with threads, distributed processes, and GPU kernels. Each project includes a sequential implementation for comparison and a development environment pinned to a Nixpkgs revision.

| Project                          | Problem                                                   | Implementations                                            |
| -------------------------------- | --------------------------------------------------------- | ---------------------------------------------------------- |
| [Project 1](project-1/README.md) | Compute a weighted graph minor with an original algorithm | C++23 with sequential, Pthreads, OpenMP, and OpenCilk      |
| [Project 2](project-2/README.md) | Find the element at a given rank in an unsorted array     | C++23 with sequential and OpenMPI                          |
| [Project 3](project-3/README.md) | Evolve a two-dimensional Ising lattice                    | C17 sequential implementation and four CUDA C++17 variants |

## Get started

Install Nix and devenv using the [devenv setup guide](https://devenv.sh/getting-started/). From the repository root, enter the directory of the project you want to run. For example, build and test Project 1 with the following commands.

```sh
cd project-1
devenv shell
just test
```

Use the same workflow in `project-2/` or `project-3/`. Each project README provides a small input or example command to try after building.

## Development commands

| Command             | What it does                                                    |
| ------------------- | --------------------------------------------------------------- |
| `just --list`       | Lists the recipes for the current project                       |
| `just build`        | Builds the default targets and generates a compilation database |
| `just test`         | Builds and runs the default CTest suite                         |
| `just clang`        | Builds and tests with Clang in a separate build directory       |
| `just lint`         | Runs clang-tidy during a separate build                         |
| `just format`       | Applies clang-format to the project sources                     |
| `just format-check` | Checks formatting without editing files                         |

Run `just build` before opening the project with clangd. Launch your editor from the project’s devenv shell so clangd sees the pinned tools and headers.

Each project records its package snapshot in `devenv.yaml` and `devenv.lock`. To upgrade it, change the revision in `devenv.yaml` and run `devenv update nixpkgs` from that project’s directory.

Project 2 includes OpenMPI in its default shell. Projects 1 and 3 supply their specialized toolchains through opt-in profiles. Running the CUDA kernels requires a compatible NVIDIA GPU and driver.
[OpenCilk setup](project-1/README.md#opencilk) - [CUDA setup](project-3/README.md#cuda)

The project guides link to the original reports and benchmark data where available. Use the same input and record the source revision, compiler, and parallel settings when comparing new runs.
