#include "cli.hpp"
#include "kselect/selection.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

kselect::Result run_selection(const kselect::Options& options) {
    std::ifstream input(options.input, std::ios::binary | std::ios::ate);
    const auto bytes = static_cast<std::streamoff>(input.tellg());
    if (bytes < 0 || !std::in_range<std::streamsize>(bytes)) {
        throw std::runtime_error("cannot determine input size for " + options.input.string());
    }
    const auto count = kselect::element_count(static_cast<std::uint64_t>(bytes));
    kselect::validate_rank(options.rank, count);
    std::vector<std::uint32_t> values;
    if (count > values.max_size()) {
        throw std::length_error("input is too large for a sequential buffer");
    }
    values.resize(static_cast<std::size_t>(count));
    if (!input.seekg(0) ||
        !input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("cannot read input " + options.input.string());
    }

    const auto start = std::chrono::steady_clock::now();
    const auto value = kselect::select(values, static_cast<std::size_t>(options.rank));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return {value, std::chrono::duration_cast<std::chrono::microseconds>(elapsed)};
}

} // namespace

int main(int argc, char** argv) {
    try {
        return kselect::run_cli(argc, argv, true, run_selection);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
