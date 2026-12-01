#include "cli.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace kselect {

int run_cli(int argc, char** argv, bool leader, Backend backend) {
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    if (help || argc != 3) {
        if (leader) {
            auto& stream = help ? std::cout : std::cerr;
            stream << "Usage: " << argv[0] << " INPUT.bin K\n"
                   << "K is the zero-based rank of an unsigned 32-bit value.\n";
        }
        return help ? 0 : 2;
    }

    const std::string_view text = argv[2];
    std::uint64_t rank = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), rank);
    if (error != std::errc{} || end != text.data() + text.size()) {
        if (leader) {
            std::cerr << "Error: K must be a nonnegative integer\n";
        }
        return 2;
    }

    const auto result = backend({argv[1], rank});
    if (leader) {
        std::cout << "Selected value: " << result.value << '\n'
                  << "Duration: " << result.elapsed.count() << " microseconds\n";
    }
    return 0;
}

std::uint64_t element_count(std::uint64_t bytes) {
    if (bytes % sizeof(std::uint32_t) != 0) {
        throw std::invalid_argument("input size must be a multiple of four bytes");
    }
    return bytes / sizeof(std::uint32_t);
}

void validate_rank(std::uint64_t rank, std::uint64_t count) {
    if (count == 0) {
        throw std::invalid_argument("input contains no values");
    }
    if (rank >= count) {
        throw std::invalid_argument("rank is outside the input");
    }
}

} // namespace kselect
