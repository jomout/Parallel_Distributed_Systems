#include "kselect/selection.hpp"

#include <algorithm>
#include <stdexcept>

namespace kselect {

Partition partition(std::span<std::uint32_t> values, std::uint32_t pivot) {
    if (values.empty()) {
        return {};
    }
    const auto middle =
        std::partition(values.begin(), values.end(), [pivot](auto value) { return value < pivot; });
    const auto greater =
        std::partition(middle, values.end(), [pivot](auto value) { return value == pivot; });
    return {static_cast<std::size_t>(middle - values.begin()),
            static_cast<std::size_t>(greater - middle)};
}

std::uint32_t select(std::span<std::uint32_t> values, std::size_t rank) {
    if (rank >= values.size()) {
        throw std::out_of_range("rank is outside the input");
    }

    for (;;) {
        const auto pivot = values[values.size() / 2];
        const auto [less, equal] = partition(values, pivot);
        if (rank < less) {
            values = values.first(less);
        } else if (rank < less + equal) {
            return pivot;
        } else {
            rank -= less + equal;
            values = values.subspan(less + equal);
        }
    }
}

} // namespace kselect
