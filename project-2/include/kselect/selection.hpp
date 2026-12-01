#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace kselect {

struct Partition {
    std::size_t less;
    std::size_t equal;
};

// Groups the values into three contiguous ranges: below, equal to, and above pivot.
Partition partition(std::span<std::uint32_t> values, std::uint32_t pivot);

// Finds the value at a zero-based rank and may reorder the input.
std::uint32_t select(std::span<std::uint32_t> values, std::size_t rank);

} // namespace kselect
