#include "graph_minor/matrix.hpp"

#include <iostream>
#include <stdexcept>
#include <utility>

int main() {
    using graph_minor::SparseMatrix;

    const auto rejects = [](auto offsets, auto elements) {
        try {
            const SparseMatrix matrix(std::move(offsets), std::move(elements));
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };

    using Offsets = std::vector<std::size_t>;
    using Elements = std::vector<SparseMatrix::Element>;
    const SparseMatrix matrix({0, 1, 1}, {{1, 2}});
    const auto first = matrix.row(0);
    if (matrix.dimension() != 2 || first.size() != 1 || first.front().column != 1 ||
        first.front().value != 2 || !matrix.row(1).empty() || !rejects(Offsets{}, Elements{}) ||
        !rejects(Offsets{0, 2}, Elements{{0, 1}}) || !rejects(Offsets{0, 2, 1}, Elements{{0, 1}}) ||
        !rejects(Offsets{0, 1}, Elements{{1, 1}})) {
        std::cerr << "Sparse matrix row or validation check failed\n";
        return 1;
    }
    return 0;
}
