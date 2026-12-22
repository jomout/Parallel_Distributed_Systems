#include "graph_minor/matrix.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace graph_minor {
namespace {

std::string lower_case(std::string token) {
    for (char& letter : token) {
        letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
    }
    return token;
}

bool read_size(std::istream& input, std::size_t& value) {
    std::string token;
    if (!(input >> token)) {
        return false;
    }
    const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
    return error == std::errc{} && end == token.data() + token.size();
}

bool next_data_line(std::istream& input, std::string& line, std::size_t& line_number) {
    while (std::getline(input, line)) {
        ++line_number;
        const auto first = line.find_first_not_of(" \t\r");
        if (first != std::string::npos && line[first] != '%') {
            return true;
        }
    }
    if (input.bad()) {
        throw std::runtime_error("failed to read Matrix Market input");
    }
    return false;
}

class PendingOutput {
public:
    explicit PendingOutput(const std::filesystem::path& destination) {
        // Store the path before creation so no allocation can strand the directory.
        directory_ = (destination.parent_path() / ".graph-minor-XXXXXX").string();
        if (::mkdtemp(directory_.data()) == nullptr) {
            throw std::system_error(errno, std::generic_category(),
                                    "cannot create output directory");
        }
    }

    PendingOutput(const PendingOutput&) = delete;
    PendingOutput& operator=(const PendingOutput&) = delete;

    ~PendingOutput() {
        std::error_code ignored;
        std::filesystem::remove_all(directory_, ignored);
    }

    [[nodiscard]] std::filesystem::path path() const {
        return std::filesystem::path(directory_) / "result";
    }

private:
    std::string directory_;
};

} // namespace

SparseMatrix::SparseMatrix(std::vector<std::size_t> row_offsets, std::vector<Element> elements)
    : row_offsets_(std::move(row_offsets)), elements_(std::move(elements)) {
    if (row_offsets_.empty() || row_offsets_.front() != 0 ||
        row_offsets_.back() != elements_.size() || !std::ranges::is_sorted(row_offsets_)) {
        throw std::invalid_argument("invalid sparse matrix row offsets");
    }
    if (std::ranges::any_of(elements_, [this](const Element& element) {
            return element.column >= dimension() || !std::isfinite(element.value);
        })) {
        throw std::invalid_argument("invalid sparse matrix element");
    }
}

std::size_t SparseMatrix::dimension() const noexcept {
    return row_offsets_.empty() ? 0 : row_offsets_.size() - 1;
}

SparseMatrix& SparseMatrix::operator=(SparseMatrix other) noexcept {
    row_offsets_.swap(other.row_offsets_);
    elements_.swap(other.elements_);
    return *this;
}

std::span<const SparseMatrix::Element> SparseMatrix::row(std::size_t index) const {
    if (index >= dimension()) {
        throw std::out_of_range("sparse matrix row index out of range");
    }
    const auto start = row_offsets_[index];
    return std::span<const Element>(elements_).subspan(start, row_offsets_[index + 1] - start);
}

SparseMatrix read_matrix_market(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open input file " + path.string());
    }

    std::string line;
    std::size_t line_number = 1;
    const auto invalid = [&](std::string_view message) {
        return std::runtime_error(path.string() + ":" + std::to_string(line_number) + ": " +
                                  std::string(message));
    };

    std::getline(input, line);
    std::istringstream record(line);
    record.imbue(std::locale::classic());
    std::string banner, object, format, field, symmetry, extra;
    if (!(record >> banner >> object >> format >> field >> symmetry) || record >> extra ||
        lower_case(banner) != "%%matrixmarket" || lower_case(object) != "matrix" ||
        lower_case(format) != "coordinate") {
        throw invalid("expected a Matrix Market coordinate matrix");
    }

    field = lower_case(field);
    symmetry = lower_case(symmetry);
    if (field != "real" && field != "integer" && field != "pattern") {
        throw invalid("expected a real, integer, or pattern field");
    }
    if (symmetry != "general" && symmetry != "symmetric" && symmetry != "skew-symmetric" &&
        symmetry != "hermitian") {
        throw invalid("unsupported Matrix Market symmetry");
    }

    if (!next_data_line(input, line, line_number)) {
        throw invalid("missing matrix dimensions");
    }
    record.clear();
    record.str(line);
    std::size_t rows, columns, entry_count;
    if (!read_size(record, rows) || !read_size(record, columns) ||
        !read_size(record, entry_count) || record >> extra || rows == 0 || rows != columns ||
        rows == std::numeric_limits<std::size_t>::max()) {
        throw invalid("expected square matrix dimensions and an entry count");
    }

    std::vector<Entry> entries;
    std::vector<std::size_t> offsets(rows + 1);
    for (std::size_t index = 0; index < entry_count; ++index) {
        if (!next_data_line(input, line, line_number)) {
            throw invalid("fewer entries than declared");
        }
        record.clear();
        record.str(line);
        std::size_t row, column;
        long double value = 1;
        if (!read_size(record, row) || !read_size(record, column) || row == 0 || row > rows ||
            column == 0 || column > columns || (field != "pattern" && !(record >> value)) ||
            record >> extra || !std::isfinite(value) ||
            (field == "integer" && std::trunc(value) != value)) {
            throw invalid("invalid matrix entry");
        }
        if (symmetry != "general" && row < column) {
            throw invalid("symmetric storage requires lower-triangular entries");
        }
        if (symmetry == "skew-symmetric" && row == column && value != 0) {
            throw invalid("skew-symmetric diagonal entries must be zero");
        }
        entries.push_back({row - 1, column - 1, value});
        ++offsets[row];
        if (symmetry != "general" && row != column) {
            entries.push_back({column - 1, row - 1, symmetry == "skew-symmetric" ? -value : value});
            ++offsets[column];
        }
    }
    if (next_data_line(input, line, line_number)) {
        throw invalid("more entries than declared");
    }

    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    std::vector<SparseMatrix::Element> grouped(entries.size());
    for (const auto& entry : entries) {
        grouped[cursor[entry.row]++] = {entry.column, entry.value};
    }
    return {std::move(offsets), std::move(grouped)};
}

void write_triplets(const std::filesystem::path& path, const std::vector<Entry>& entries) {
    const auto destination = std::filesystem::symlink_status(path);
    if (std::filesystem::exists(destination) && !std::filesystem::is_regular_file(destination)) {
        throw std::runtime_error("output path must name a regular file " + path.string());
    }
    const PendingOutput pending(path);
    const auto temporary = pending.path();
    std::ofstream output(temporary);
    if (!output) {
        throw std::runtime_error("cannot open output file " + path.string());
    }
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<long double>::max_digits10);
    for (const auto& [row, column, value] : entries) {
        output << row << ' ' << column << ' ' << value << '\n';
    }
    output.close();
    if (!output) {
        throw std::runtime_error("failed to write output file " + path.string());
    }
    if (std::filesystem::is_regular_file(destination)) {
        std::filesystem::permissions(temporary,
                                     destination.permissions() & std::filesystem::perms::all);
    }
    std::filesystem::rename(temporary, path);
}

} // namespace graph_minor
