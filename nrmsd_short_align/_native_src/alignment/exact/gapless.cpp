#include "internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

namespace {

struct GaplessExactResult {
    Alignment alignment;
    int query_start = 0;
    int target_start = 0;
};

std::vector<float> validated_scales(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& scales,
    int min_matches,
    int maximum_matches
) {
    if (min_matches < 1 || min_matches > maximum_matches) {
        throw std::invalid_argument(
            "min_matches must be within the feasible correspondence range"
        );
    }
    if (scales.ndim() != 1 || scales.shape(0) <= maximum_matches) {
        throw std::invalid_argument(
            "scales must contain indices through the maximum matched length"
        );
    }
    std::vector<float> result(
        static_cast<std::size_t>(maximum_matches + 1), 1.0F
    );
    for (int length = min_matches; length <= maximum_matches; ++length) {
        const double value = scales.data()[length];
        if (!(value > 0.0) || !std::isfinite(value)) {
            throw std::invalid_argument(
                "legal normalization scales must be finite and positive"
            );
        }
        result[static_cast<std::size_t>(length)] = static_cast<float>(value);
    }
    return result;
}

bool better_gapless_alignment(
    const Alignment& candidate,
    int candidate_length,
    int candidate_query_start,
    int candidate_target_start,
    const Alignment& best,
    int best_query_start,
    int best_target_start
) {
    if (candidate.objective != best.objective) {
        return candidate.objective < best.objective;
    }
    if (candidate_length != static_cast<int>(best.correspondence.size())) {
        return candidate_length > static_cast<int>(best.correspondence.size());
    }
    if (candidate_query_start != best_query_start) {
        return candidate_query_start < best_query_start;
    }
    return candidate_target_start < best_target_start;
}

GaplessExactResult solve_gapless_exact(
    const float* query,
    const float* target,
    int query_length,
    int target_length,
    const float* scales,
    int min_matches,
    int match_limit
) {
    const int maximum_matches = match_limit;
    std::vector<int> query_indices(static_cast<std::size_t>(maximum_matches));
    std::vector<int> target_indices(static_cast<std::size_t>(maximum_matches));
    GaplessExactResult result;
    bool initialized = false;
    for (int length = min_matches; length <= maximum_matches; ++length) {
        for (int query_start = 0;
             query_start + length <= query_length;
             ++query_start) {
            for (int offset = 0; offset < length; ++offset) {
                query_indices[static_cast<std::size_t>(offset)] =
                    query_start + offset;
            }
            for (int target_start = 0;
                 target_start + length <= target_length;
                 ++target_start) {
                for (int offset = 0; offset < length; ++offset) {
                    target_indices[static_cast<std::size_t>(offset)] =
                        target_start + offset;
                }
                Alignment candidate = fit_prefix_correspondence(
                    query,
                    target,
                    query_indices.data(),
                    target_indices.data(),
                    length,
                    scales
                );
                if (
                    !initialized
                    || better_gapless_alignment(
                        candidate,
                        length,
                        query_start,
                        target_start,
                        result.alignment,
                        result.query_start,
                        result.target_start
                    )
                ) {
                    candidate.correspondence.resize(
                        static_cast<std::size_t>(length)
                    );
                    for (int offset = 0; offset < length; ++offset) {
                        candidate.correspondence[
                            static_cast<std::size_t>(offset)
                        ] = {
                            query_start + offset,
                            target_start + offset,
                        };
                    }
                    result.alignment = std::move(candidate);
                    result.query_start = query_start;
                    result.target_start = target_start;
                    initialized = true;
                }
            }
        }
    }
    if (!initialized) {
        throw std::runtime_error("gapless exact alignment produced no result");
    }
    return result;
}

}  // namespace

py::dict align_gapless_exact_cross_batch(
    CoordinateArray query_coordinates,
    CoordinateArray target_coordinates,
    IntArray left,
    IntArray right,
    py::array_t<double, py::array::c_style | py::array::forcecast> scales,
    int min_matches,
    int match_limit,
    int num_threads
) {
    validate_group(query_coordinates);
    validate_group(target_coordinates);
    if (
        left.ndim() != 1
        || right.ndim() != 1
        || left.shape(0) != right.shape(0)
    ) {
        throw std::invalid_argument(
            "left and right must be equal-length one-dimensional arrays"
        );
    }
    const int query_count = static_cast<int>(query_coordinates.shape(0));
    const int target_count = static_cast<int>(target_coordinates.shape(0));
    const int query_length = static_cast<int>(query_coordinates.shape(1));
    const int target_length = static_cast<int>(target_coordinates.shape(1));
    if (
        query_length > exact_max_length
        || target_length > exact_max_length
    ) {
        throw std::invalid_argument(
            "exact alignment requires both chain lengths <= 25"
        );
    }
    const int pair_count = static_cast<int>(left.shape(0));
    const float* query_coordinate_data = query_coordinates.data();
    const float* target_coordinate_data = target_coordinates.data();
    const std::int32_t* left_data = left.data();
    const std::int32_t* right_data = right.data();
    const int maximum_matches = std::min(query_length, target_length);
    if (match_limit < min_matches || match_limit > maximum_matches) {
        throw std::invalid_argument("match_limit is outside the feasible range");
    }
    const std::vector<float> scale_values = validated_scales(
        scales, min_matches, match_limit
    );
    for (int pair = 0; pair < pair_count; ++pair) {
        if (
            left_data[pair] < 0 || left_data[pair] >= query_count
            || right_data[pair] < 0 || right_data[pair] >= target_count
        ) {
            throw std::invalid_argument("pair index is outside its coordinate batch");
        }
    }

    py::array_t<float> objective(pair_count);
    py::array_t<std::int32_t> query_start(pair_count);
    py::array_t<std::int32_t> target_start(pair_count);
    py::array_t<std::int32_t> matched_length(pair_count);
    py::array_t<std::uint8_t> status(pair_count);
    float* objective_data = objective.mutable_data();
    std::int32_t* query_start_data = query_start.mutable_data();
    std::int32_t* target_start_data = target_start.mutable_data();
    std::int32_t* matched_length_data = matched_length.mutable_data();
    std::uint8_t* status_data = status.mutable_data();
    const int threads = resolve_threads(num_threads, pair_count);
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if(pair_count > 1)
        for (int pair = 0; pair < pair_count; ++pair) {
            try {
                const float* query = query_coordinate_data
                    + static_cast<std::size_t>(left_data[pair])
                        * query_length * 3;
                const float* target = target_coordinate_data
                    + static_cast<std::size_t>(right_data[pair])
                        * target_length * 3;
                const GaplessExactResult best = solve_gapless_exact(
                    query,
                    target,
                    query_length,
                    target_length,
                    scale_values.data(),
                    min_matches,
                    match_limit
                );
                objective_data[pair] = best.alignment.objective;
                query_start_data[pair] = best.query_start;
                target_start_data[pair] = best.target_start;
                matched_length_data[pair] = static_cast<std::int32_t>(
                    best.alignment.correspondence.size()
                );
                status_data[pair] = 0;
            } catch (...) {
                objective_data[pair] = std::numeric_limits<float>::quiet_NaN();
                query_start_data[pair] = 0;
                target_start_data[pair] = 0;
                matched_length_data[pair] = 0;
                status_data[pair] = 1;
            }
        }
    }
    py::dict result;
    result["objective"] = std::move(objective);
    result["query_start"] = std::move(query_start);
    result["target_start"] = std::move(target_start);
    result["matched_length"] = std::move(matched_length);
    result["status"] = std::move(status);
    return result;
}

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
