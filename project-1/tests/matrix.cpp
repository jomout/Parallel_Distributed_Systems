#include "graph_minor/matrix.hpp"

#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using graph_minor::SparseMatrix;

void check(bool condition, std::string_view description) {
    if (!condition) {
        throw std::runtime_error(std::string(description));
    }
}

void check_invalid_matrix(std::vector<std::size_t> offsets,
                          std::vector<SparseMatrix::Element> elements,
                          std::string_view description) {
    try {
        const SparseMatrix matrix(std::move(offsets), std::move(elements));
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string(description));
}

void test_row_access() {
    const SparseMatrix matrix({0, 1, 1}, {{1, 2}});

    check(matrix.dimension() == 2, "Expected a 2-by-2 matrix");

    const auto first_row = matrix.row(0);
    check(first_row.size() == 1, "Expected one element in the first row");
    check(first_row.front().column == 1, "Expected column index 1");
    check(first_row.front().value == 2, "Expected weight 2");
    check(matrix.row(1).empty(), "Expected an empty second row");
}

void test_matrix_validation() {
    check_invalid_matrix({}, {}, "Empty row offsets were accepted");
    check_invalid_matrix({0, 2}, {{0, 1}}, "Incorrect final row offset was accepted");
    check_invalid_matrix({0, 2, 1}, {{0, 1}}, "Unsorted row offsets were accepted");
    check_invalid_matrix({0, 1}, {{1, 1}}, "Out-of-bounds column index was accepted");
}

} // namespace

int main() {
    try {
        test_row_access();
        test_matrix_validation();
    } catch (const std::exception& error) {
        std::cerr << "Sparse matrix test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
