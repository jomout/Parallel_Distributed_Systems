#include "cli.hpp"
#include "execution.hpp"
#include "graph_minor/matrix.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

void run_contraction(const graph_minor::Options& options) {
    const auto matrix = graph_minor::read_matrix_market(options.input);
    if (std::filesystem::exists(options.output) &&
        std::filesystem::equivalent(options.input, options.output)) {
        throw std::invalid_argument("input and output refer to the same file");
    }

    const graph_minor::ClusterExecutor execute = [threads = options.threads](auto count,
                                                                             const auto& task) {
        graph_minor::execute_clusters(count, task, threads);
    };
    const auto start = std::chrono::steady_clock::now();
    const auto result = graph_minor::contract(matrix, options.clusters, execute);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    graph_minor::write_triplets(options.output, result);
    std::cout << "Duration: "
              << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()
              << " microseconds\n";
}

} // namespace

int main(int argc, char** argv) {
    return graph_minor::run_cli(argc, argv, graph_minor::supports_thread_count(), run_contraction);
}
