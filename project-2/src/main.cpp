#include "execution.hpp"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    try {
        return kselect::run_backend(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
