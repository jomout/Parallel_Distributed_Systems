#include "graph_minor/graph_minor.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <unordered_map>

namespace graph_minor {

std::vector<Entry> contract(const SparseMatrix& matrix, std::size_t clusters,
                            const ClusterExecutor& execute) {
    if (clusters == 0) {
        throw std::invalid_argument("cluster count must be positive");
    }

    // Round-robin assignment leaves clusters beyond the matrix dimension empty.
    const auto dimension = matrix.dimension();
    const auto active_clusters = std::min(clusters, dimension);
    std::vector<std::vector<Entry>> cluster_rows(active_clusters);
    std::vector<std::exception_ptr> failures(active_clusters);

    execute(active_clusters, [&](std::size_t cluster) noexcept {
        try {
            std::unordered_map<std::size_t, long double> sums;
            for (auto row = cluster; row < dimension;) {
                for (const auto& element : matrix.row(row)) {
                    sums[element.column % clusters] += element.value;
                }
                if (clusters >= dimension - row) {
                    break;
                }
                row += clusters;
            }

            auto& result = cluster_rows[cluster];
            for (const auto& [column, value] : sums) {
                if (!std::isfinite(value)) {
                    throw std::overflow_error("cluster sum exceeds the supported numeric range");
                }
                if (value != 0) {
                    result.push_back({cluster, column, value});
                }
            }
            std::ranges::sort(result, {}, &Entry::column);
        } catch (...) {
            failures[cluster] = std::current_exception();
        }
    });

    std::size_t entry_count = 0;
    for (std::size_t cluster = 0; cluster < active_clusters; ++cluster) {
        if (failures[cluster]) {
            std::rethrow_exception(failures[cluster]);
        }
        entry_count += cluster_rows[cluster].size();
    }
    std::vector<Entry> result;
    result.reserve(entry_count);
    for (const auto& row : cluster_rows) {
        result.insert(result.end(), row.begin(), row.end());
    }
    return result;
}

} // namespace graph_minor
