#include "execution.hpp"

#include <algorithm>

namespace graph_minor {

bool supports_thread_count() noexcept {
    return true;
}

void execute_clusters(std::size_t count, const ClusterTask& task, int threads) {
#pragma omp parallel for schedule(static) num_threads( \
        static_cast<int>(std::clamp(count, std::size_t{1}, static_cast<std::size_t>(threads))))
    for (std::size_t cluster = 0; cluster < count; ++cluster) {
        task(cluster);
    }
}

} // namespace graph_minor
