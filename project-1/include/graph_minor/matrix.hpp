#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

namespace graph_minor {

struct Entry {
    std::size_t row;
    std::size_t column;
    long double value;
};

class SparseMatrix {
public:
    struct Element {
        std::size_t column;
        long double value;
    };

    SparseMatrix(std::vector<std::size_t> row_offsets, std::vector<Element> elements);
    SparseMatrix(const SparseMatrix&) = default;
    SparseMatrix(SparseMatrix&&) noexcept = default;
    SparseMatrix& operator=(SparseMatrix other) noexcept;

    [[nodiscard]] std::size_t dimension() const noexcept;
    [[nodiscard]] std::span<const Element> row(std::size_t index) const;

private:
    std::vector<std::size_t> row_offsets_;
    std::vector<Element> elements_;
};

SparseMatrix read_matrix_market(const std::filesystem::path& path);
void write_triplets(const std::filesystem::path& path, const std::vector<Entry>& entries);

} // namespace graph_minor
