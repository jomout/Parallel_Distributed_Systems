#include "execution.hpp"

#include <cilk/cilk.h>

namespace graph_minor {

bool supports_thread_count() noexcept {
    return false;
}

void execute_clusters(std::size_t count, const ClusterTask& task, int) {
    cilk_for (std::size_t cluster = 0; cluster < count; ++cluster) {
        task(cluster);
    }
}

} // namespace graph_minor
