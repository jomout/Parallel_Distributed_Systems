#pragma once

#include "graph_minor/graph_minor.hpp"

namespace graph_minor {

void execute_clusters(std::size_t count, const ClusterTask& task, int threads);
bool supports_thread_count() noexcept;
inline constexpr int default_threads = 4;

} // namespace graph_minor
