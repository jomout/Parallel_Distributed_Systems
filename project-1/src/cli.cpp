#include "cli.hpp"

#include <charconv>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace graph_minor {
namespace {

void usage(std::ostream& stream, std::string_view program, bool supports_threads) {
    stream << "Usage: " << program << " INPUT.mtx [--clusters N] [--output PATH]";
    if (supports_threads) {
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

int run_cli(int argc, char** argv, bool supports_threads, Command command) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(std::cout, argv[0], supports_threads);
        return 0;
    }
    if (argc < 2 || std::string_view(argv[1]).starts_with("--")) {
        usage(std::cerr, argv[0], supports_threads);
        return 2;
    }

    try {
        Options options{argv[1]};
        for (int index = 2; index < argc; ++index) {
            const std::string_view option = argv[index];
            if (index + 1 == argc) {
                throw std::invalid_argument("missing value for " + std::string(option));
            }
            const std::string_view value = argv[++index];
            if (option == "--clusters") {
                options.clusters = positive_integer<std::size_t>(value, option);
            } else if (option == "--output") {
                options.output = value;
            } else if (option == "--threads" && supports_threads) {
                options.threads = positive_integer<int>(value, option);
            } else {
                throw std::invalid_argument("unknown option " + std::string(option));
            }
        }

        command(options);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

} // namespace graph_minor
