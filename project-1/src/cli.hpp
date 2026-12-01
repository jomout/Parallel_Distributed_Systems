#pragma once

#include <cstddef>
#include <filesystem>

namespace graph_minor {

struct Options {
    std::filesystem::path input;
    std::filesystem::path output = "output.txt";
    std::size_t clusters = 4000;
    int threads = 4;
};

using Command = void (*)(const Options&);
int run_cli(int argc, char** argv, bool supports_threads, Command command);

} // namespace graph_minor
