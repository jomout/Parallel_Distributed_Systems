#include "cli.hpp"
#include "execution.hpp"
#include "kselect/selection.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_mpi(int code, const char* operation) {
    if (code != MPI_SUCCESS) {
        char message[MPI_MAX_ERROR_STRING]{};
        int length = 0;
        MPI_Error_string(code, message, &length);
        throw std::runtime_error(std::string(operation) + ": " + message);
    }
}

std::vector<std::uint32_t> read_partition(const kselect::Options& options, int rank, int size) {
    const auto path = options.input.string();
    MPI_File file = MPI_FILE_NULL;
    check_mpi(MPI_File_open(MPI_COMM_WORLD, path.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &file),
              "MPI_File_open");
    MPI_Offset bytes = 0;
    if (rank == 0) {
        check_mpi(MPI_File_get_size(file, &bytes), "MPI_File_get_size");
    }
    check_mpi(MPI_Bcast(&bytes, 1, MPI_OFFSET, 0, MPI_COMM_WORLD), "MPI_Bcast");
    if (bytes < 0) {
        throw std::runtime_error("cannot determine input size");
    }

    std::uint64_t elements;
    try {
        elements = kselect::element_count(static_cast<std::uint64_t>(bytes));
        kselect::validate_rank(options.rank, elements);
    } catch (const std::invalid_argument&) {
        // Every rank validates the same file size and requested rank.
        check_mpi(MPI_File_close(&file), "MPI_File_close");
        throw;
    }
    const auto ranks = static_cast<std::uint64_t>(size);
    const auto index = static_cast<std::uint64_t>(rank);
    const auto base = elements / ranks;
    const auto extra = elements % ranks;
    const auto start = index * base + std::min(index, extra);
    const auto count = base + (index < extra ? 1 : 0);
    const auto longest = base + (extra != 0 ? 1 : 0);

    std::vector<std::uint32_t> values;
    if (count > values.max_size()) {
        throw std::length_error("input partition is too large for this MPI rank");
    }
    values.resize(static_cast<std::size_t>(count));

    // Keep each collective read's byte count below INT_MAX. Ranks with shorter
    // partitions still participate in every round with a zero-length buffer.
    constexpr auto chunk_limit =
        static_cast<std::uint64_t>(std::numeric_limits<int>::max()) / sizeof(std::uint32_t);
    std::uint32_t empty_buffer = 0;
    for (std::uint64_t offset = 0; offset < longest; offset += chunk_limit) {
        const auto local_offset = std::min(offset, count);
        const auto requested = static_cast<int>(std::min(chunk_limit, count - local_offset));
        auto* buffer = requested == 0 ? &empty_buffer : values.data() + local_offset;
        const auto file_offset =
            static_cast<MPI_Offset>((start + local_offset) * sizeof(std::uint32_t));
        MPI_Status status;
        check_mpi(MPI_File_read_at_all(file, file_offset, buffer, requested, MPI_UINT32_T, &status),
                  "MPI_File_read_at_all");
        int received = 0;
        check_mpi(MPI_Get_count(&status, MPI_UINT32_T, &received), "MPI_Get_count");
        if (received != requested) {
            throw std::runtime_error("unexpected end of input during MPI read");
        }
    }

    check_mpi(MPI_File_close(&file), "MPI_File_close");
    return values;
}

std::uint32_t select_distributed(std::span<std::uint32_t> values, std::uint64_t rank) {
    std::uint32_t low = 0;
    auto high = std::numeric_limits<std::uint32_t>::max();

    while (low < high) {
        const auto pivot = std::midpoint(low, high);
        const auto [less, equal] = kselect::partition(values, pivot);
        const std::array<std::uint64_t, 2> local{less, equal};
        std::array<std::uint64_t, 2> total{};
        check_mpi(
            MPI_Allreduce(local.data(), total.data(), 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD),
            "MPI_Allreduce");

        if (rank < total[0]) {
            values = values.first(less);
            high = pivot - 1;
        } else if (rank < total[0] + total[1]) {
            return pivot;
        } else {
            rank -= total[0] + total[1];
            values = values.subspan(less + equal);
            low = pivot + 1;
        }
    }
    return low;
}

kselect::Result run_selection(const kselect::Options& options) {
    int rank = 0;
    int size = 0;
    check_mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
    check_mpi(MPI_Comm_size(MPI_COMM_WORLD, &size), "MPI_Comm_size");
    auto values = read_partition(options, rank, size);

    check_mpi(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier");
    const auto start = std::chrono::steady_clock::now();
    const auto value = select_distributed(values, options.rank);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return {value, std::chrono::duration_cast<std::chrono::microseconds>(elapsed)};
}

} // namespace

namespace kselect {

int run_backend(int argc, char** argv) {
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        std::cerr << "Error: MPI_Init failed\n";
        return 1;
    }

    int rank = 0;
    int status = 1;
    try {
        check_mpi(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN),
                  "MPI_Comm_set_errhandler");
        check_mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
        status = run_cli(argc, argv, rank == 0, run_selection);
    } catch (const std::invalid_argument& error) {
        if (rank == 0) {
            std::cerr << "Error: " << error.what() << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "Error on MPI rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    return MPI_Finalize() == MPI_SUCCESS ? status : 1;
}

} // namespace kselect
