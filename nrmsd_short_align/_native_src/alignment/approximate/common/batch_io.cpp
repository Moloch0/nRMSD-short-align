#include "batch_io.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

ApproximateBatchDimensions validate_batch_coordinates_and_pairs(
    const CoordinateArray& coordinates,
    const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& left,
    const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& right
) {
    if (coordinates.ndim() != 3 || coordinates.shape(2) != 3) {
        throw std::invalid_argument(
            "coordinates must have shape (nodes, length, 3)"
        );
    }
    if (
        left.ndim() != 1
        || right.ndim() != 1
        || left.shape(0) != right.shape(0)
    ) {
        throw std::invalid_argument("left and right must be equal-length vectors");
    }
    ApproximateBatchDimensions output;
    output.node_count = static_cast<int>(coordinates.shape(0));
    output.length = static_cast<int>(coordinates.shape(1));
    output.pair_count = static_cast<int>(left.shape(0));
    return output;
}

void validate_batch_pair_indices(
    const std::int32_t* left,
    const std::int32_t* right,
    int pair_count,
    int node_count
) {
    for (int pair = 0; pair < pair_count; ++pair) {
        if (
            left[pair] < 0
            || left[pair] >= node_count
            || right[pair] < 0
            || right[pair] >= node_count
            || left[pair] == right[pair]
        ) {
            throw std::invalid_argument("invalid pair indices");
        }
    }
}

void validate_batch_match_range(
    const CoordinateArray& scales,
    int length,
    int min_matches,
    int match_limit
) {
    if (
        scales.ndim() != 1
        || min_matches <= 0
        || match_limit < min_matches
        || match_limit > length
        || scales.shape(0) <= match_limit
    ) {
        throw std::invalid_argument("invalid matched-cardinality range");
    }
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
