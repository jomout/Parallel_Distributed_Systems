#include "execution.hpp"

#include <pthread.h>

#include <algorithm>
#include <exception>
#include <system_error>
#include <vector>

namespace graph_minor {

namespace {

struct Work {
    std::size_t begin;
    std::size_t end;
    const ClusterTask* task;
};

void* run_worker(void* argument) noexcept {
    const auto& work = *static_cast<Work*>(argument);
    for (auto cluster = work.begin; cluster < work.end; ++cluster) {
        (*work.task)(cluster);
    }
    return nullptr;
}
} // namespace

bool supports_thread_count() noexcept {
    return true;
}

void execute_clusters(std::size_t count, const ClusterTask& task, int threads) {
    const auto workers = std::min(count, static_cast<std::size_t>(threads));
    if (workers == 0) {
        return;
    }
    std::vector<pthread_t> handles(workers);
    std::vector<Work> work(workers);
    std::size_t created = 0;
    std::size_t begin = 0;
    int error = 0;
    for (; created < workers; ++created) {
        const auto extra = static_cast<std::size_t>(created < count % workers);
        const auto end = begin + count / workers + extra;
        work[created] = {begin, end, &task};
        error = pthread_create(&handles[created], nullptr, run_worker, &work[created]);
        if (error != 0) {
            break;
        }
        begin = end;
    }
    for (std::size_t worker = 0; worker < created; ++worker) {
        // A failed join leaves the worker's lifetime unknown.
        if (pthread_join(handles[worker], nullptr) != 0) {
            std::terminate();
        }
    }
    if (error != 0) {
        throw std::system_error(error, std::generic_category(), "pthread_create");
    }
}

} // namespace graph_minor
