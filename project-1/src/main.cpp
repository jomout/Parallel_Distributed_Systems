#include "execution.hpp"
#include "graph_minor/matrix.hpp"

#include <charconv>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

constexpr std::size_t default_clusters = 4000;

void usage(std::ostream& stream, std::string_view program) {
    stream << "Usage: " << program << " INPUT.mtx [--clusters N] [--output PATH]";
    if (graph_minor::supports_thread_count()) {
        stream << " [--threads N]";
    }
    stream << '\n';
}

template <typename Integer>
Integer positive_integer(std::string_view text, std::string_view option) {
    Integer value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value <= 0) {
        throw std::invalid_argument(std::string(option) + " requires a positive integer");
    }
    return value;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(std::cout, argv[0]);
        return 0;
    }
    if (argc < 2 || std::string_view(argv[1]).starts_with("--")) {
        usage(std::cerr, argv[0]);
        return 2;
    }

    try {
        const std::filesystem::path input = argv[1];
        std::filesystem::path output = "output.txt";
        auto clusters = default_clusters;
        auto threads = graph_minor::default_threads;

        for (int index = 2; index < argc; ++index) {
            const std::string_view option = argv[index];
            if (index + 1 == argc) {
                throw std::invalid_argument("missing value for " + std::string(option));
            }
            const std::string_view value = argv[++index];
            if (option == "--clusters") {
                clusters = positive_integer<std::size_t>(value, option);
            } else if (option == "--output") {
                output = value;
            } else if (option == "--threads" && graph_minor::supports_thread_count()) {
                threads = positive_integer<int>(value, option);
            } else {
                throw std::invalid_argument("unknown option " + std::string(option));
            }
        }

        const auto matrix = graph_minor::read_matrix_market(input);
        if (std::filesystem::exists(output) && std::filesystem::equivalent(input, output)) {
            throw std::invalid_argument("input and output refer to the same file");
        }

        const graph_minor::ClusterExecutor execute = [threads](auto count, const auto& task) {
            graph_minor::execute_clusters(count, task, threads);
        };
        const auto start = std::chrono::steady_clock::now();
        const auto result = graph_minor::contract(matrix, clusters, execute);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        graph_minor::write_triplets(output, result);
        std::cout << "Duration: "
                  << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()
                  << " microseconds\n";
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
