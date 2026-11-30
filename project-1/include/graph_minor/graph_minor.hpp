#pragma once

#include "graph_minor/matrix.hpp"

#include <functional>

namespace graph_minor {

using ClusterTask = std::function<void(std::size_t)>;

// On success, invoke the task exactly once for each index in [0, count).
// Invocations may run concurrently and must finish before returning or throwing.
using ClusterExecutor = std::function<void(std::size_t, const ClusterTask&)>;

std::vector<Entry> contract(const SparseMatrix& matrix, std::size_t clusters,
                            const ClusterExecutor& execute);

} // namespace graph_minor
