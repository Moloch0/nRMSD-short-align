#pragma once

#include "common/dtypes.hpp"
#include "common/threads.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

using Scalar = nrmsd_short_align::native_common::RmsdScalar;

using CoordinateArray = py::array_t<
    Scalar,
    py::array::c_style | py::array::forcecast>;

using IntArray = py::array_t<
    std::int32_t,
    py::array::c_style | py::array::forcecast>;

inline constexpr int exact_alignment_api_version = 3;
inline constexpr int exact_max_length = 25;

struct Pose {
    std::array<float, 9> rotation{};
    std::array<float, 3> translation{};
};

struct Alignment {
    std::vector<std::pair<int, int>> correspondence;
    Pose pose;
    float sse = std::numeric_limits<float>::infinity();
    float rmsd = std::numeric_limits<float>::infinity();
    float objective = std::numeric_limits<float>::infinity();
};

struct AlignmentSearchState {
    std::uint64_t visited_nodes = 0;
    std::uint64_t distortion_rows_materialized = 0;
    bool complete = true;
};

struct ScreeningMoments {
    int count = 0;
    std::array<double, 3> query_center{};
    std::array<double, 3> target_center{};
    std::array<double, 9> covariance{};
    double query_centered_squared = 0.0;
    double target_centered_squared = 0.0;
};

struct LocalRefinementResult {
    Alignment alignment;
    int iterations = 0;
};

struct ExactAlignmentCandidate {
    int query = 0;
    int target = 0;
    std::uint32_t ordering_rank = 0;
    float increment = 0.0F;
};

struct ExactAlignmentWorkspace {
    void prepare(int query_length, int target_length);

    std::vector<float> query_distances;
    std::vector<float> target_distances;
    std::vector<float> pairwise_distortion;
    std::vector<std::uint8_t> distortion_row_materialized;
    std::vector<float> prefix_candidate_costs;
    std::vector<int> cost_checkpoint_depth;
    std::vector<int> pending_cost_query;
    std::vector<int> pending_cost_target;
    std::vector<float> ordering_costs;
    std::vector<std::uint32_t> ordering_rank;
    std::vector<std::size_t> rank_to_pair;
    std::vector<float> relaxation_previous;
    std::vector<float> relaxation_current;
    std::vector<std::vector<ExactAlignmentCandidate>> candidate_buffers;
    std::vector<std::vector<std::uint64_t>> candidate_rank_bits;
    std::vector<int> prefix_query;
    std::vector<int> prefix_target;
    std::vector<ScreeningMoments> screening_states;
};

using nrmsd_short_align::native_common::resolve_threads;
void validate_group_shape(const CoordinateArray& coordinates);
void validate_group(const CoordinateArray& coordinates);

std::array<float, 9> optimal_row_rotation(
    const std::array<float, 9>& covariance
);
std::array<double, 9> optimal_row_rotation(
    const std::array<double, 9>& covariance
);

void append_screening_pair(
    ScreeningMoments& moments,
    const float* query,
    const float* target
);
bool davenport_threshold_prunes(
    const ScreeningMoments& moments,
    double sse_budget
);
bool prefix_spectral_prunes(
    const ScreeningMoments& moments,
    double sse_budget,
    const std::array<float, 9>& feasible_rotation,
    const std::array<float, 9>& secondary_rotation
);

Alignment fit_correspondence(
    const float* query,
    const float* target,
    const std::vector<std::pair<int, int>>& correspondence,
    const float* scales
);
Alignment fit_prefix_correspondence(
    const float* query,
    const float* target,
    const int* query_indices,
    const int* target_indices,
    int length,
    const float* scales
);
Alignment full_alignment(
    const float* query,
    const float* target,
    int query_length,
    int target_length,
    const float* scales
);
LocalRefinementResult local_refinement(
    const float* query,
    const float* target,
    int query_length,
    int target_length,
    const float* scales,
    int min_matches,
    int iterations,
    Alignment initial
);

std::pair<Alignment, AlignmentSearchState> solve_exact_alignment(
    const float* query,
    const float* target,
    int query_length,
    int target_length,
    const float* scales,
    int min_matches,
    Alignment incumbent,
    std::array<float, 9> secondary_rotation,
    ExactAlignmentWorkspace& workspace,
    std::uint64_t max_nodes,
    double max_seconds
);

py::dict align_exact_cross_batch(
    py::list queries,
    py::list targets,
    py::array_t<double, py::array::c_style | py::array::forcecast> scales,
    IntArray min_matches,
    int local_iterations,
    std::uint64_t max_nodes,
    double max_seconds,
    int num_threads
);

py::dict align_gapless_exact_cross_batch(
    CoordinateArray query_coordinates,
    CoordinateArray target_coordinates,
    IntArray left,
    IntArray right,
    py::array_t<double, py::array::c_style | py::array::forcecast> scales,
    int min_matches,
    int match_limit,
    int num_threads
);

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
