#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>

namespace kselect {

struct Options {
    std::filesystem::path input;
    std::uint64_t rank;
};

struct Result {
    std::uint32_t value;
    std::chrono::microseconds elapsed;
};

using Backend = Result (*)(const Options&);
int run_cli(int argc, char** argv, bool leader, Backend backend);
std::uint64_t element_count(std::uint64_t bytes);
void validate_rank(std::uint64_t rank, std::uint64_t count);

} // namespace kselect
