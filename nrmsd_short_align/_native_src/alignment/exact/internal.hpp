#pragma once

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

using CoordinateArray = py::array_t<
    float,
    py::array::c_style | py::array::forcecast>;

using IntArray = py::array_t<
    std::int32_t,
    py::array::c_style | py::array::forcecast>;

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

struct SearchStatistics {
    std::uint64_t nodes = 0;
    std::uint64_t bound_prunes = 0;
    std::uint64_t subset_prunes = 0;
    std::uint64_t leaves = 0;
    std::uint64_t candidates = 0;
    std::uint64_t relaxation_calls = 0;
    std::uint64_t relaxation_cells = 0;
    std::uint64_t relaxation_initialized_cells = 0;
    std::uint64_t relaxation_prunes = 0;
    std::uint64_t incumbent_updates = 0;
    std::uint64_t leaf_refits = 0;
    std::uint64_t prefix_kabsch_calls = 0;
    std::uint64_t prefix_jacobi_calls = 0;
    std::uint64_t prefix_rotation_skips = 0;
    std::uint64_t prefix_second_rotation_skips = 0;
    std::uint64_t prefix_algebraic_prunes = 0;
    std::uint64_t prefix_second_sweeps = 0;
    std::uint64_t prefix_first_sweep_prunes = 0;
    std::uint64_t prefix_second_sweep_prunes = 0;
    std::uint64_t prefix_kabsch_prunes = 0;
    std::uint64_t extend_cells = 0;
    std::uint64_t ordering_trivial = 0;
    std::uint64_t ordering_insertion = 0;
    std::uint64_t ordering_bitset = 0;
    std::uint64_t distortion_rows_materialized = 0;
    std::uint64_t distortion_full_materializations = 0;
    std::vector<std::uint64_t> candidate_visits_by_remaining;
    std::vector<std::uint64_t> subset_prunes_by_remaining;
    std::vector<std::uint64_t> relaxation_calls_by_remaining;
    std::vector<std::uint64_t> relaxation_cells_by_remaining;
    std::vector<std::uint64_t> relaxation_prunes_by_remaining;
    std::vector<std::uint64_t> relaxation_requested_planes_by_remaining;
    std::vector<std::uint64_t> relaxation_executed_planes_by_remaining;
    std::vector<std::uint64_t> extend_cells_by_remaining;
    std::vector<std::uint64_t> prefix_kabsch_calls_by_remaining;
    std::vector<std::uint64_t> prefix_kabsch_prunes_by_remaining;
    std::vector<std::uint64_t> candidate_count_histogram;
    std::vector<double> search_seconds_by_k;
    bool complete = true;
    double setup_seconds = 0.0;
    double seconds = 0.0;
    double total_seconds = 0.0;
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

struct ExactSearchCandidate {
    int query = 0;
    int target = 0;
    std::uint32_t ordering_rank = 0;
    float increment = 0.0F;
};

struct ExactSearchWorkspace {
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
    std::vector<std::vector<ExactSearchCandidate>> candidate_buffers;
    std::vector<std::vector<std::uint64_t>> candidate_rank_bits;
    std::vector<int> prefix_query;
    std::vector<int> prefix_target;
    std::vector<ScreeningMoments> screening_states;
};

int available_threads();
int resolve_threads(int requested, py::ssize_t work_items);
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
    const std::array<float, 9>& secondary_rotation,
    bool& ran_jacobi,
    bool& skipped_by_rotation,
    bool& skipped_by_secondary_rotation,
    bool& pruned_by_algebraic_bound,
    bool& used_second_sweep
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

std::pair<Alignment, SearchStatistics> run_exact_search(
    const float* query,
    const float* target,
    int query_length,
    int target_length,
    const float* scales,
    int min_matches,
    Alignment incumbent,
    std::array<float, 9> secondary_rotation,
    ExactSearchWorkspace& workspace,
    std::uint64_t max_nodes,
    double max_seconds
);

py::dict align_exact(
    CoordinateArray query,
    CoordinateArray target,
    py::array_t<double, py::array::c_style | py::array::forcecast> scales,
    int min_matches,
    int local_iterations,
    std::uint64_t max_nodes,
    double max_seconds
);

py::dict align_gapless_exact(
    CoordinateArray query,
    CoordinateArray target,
    py::array_t<double, py::array::c_style | py::array::forcecast> scales,
    int min_matches,
    int match_limit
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

py::array_t<float> scan_anchor_rmsd(
    const CoordinateArray& coordinates,
    int anchor,
    int num_threads
);
py::array_t<float> scan_anchor_rmsd_batch(
    const CoordinateArray& coordinates,
    IntArray anchors,
    int num_threads
);
py::dict sample_uniform_nrmsd(
    const CoordinateArray& coordinates,
    IntArray anchors,
    double nrmsd_scale,
    int target_count,
    double minimum_nrmsd,
    double maximum_nrmsd,
    double maximum_target_error,
    double zero_rmsd_epsilon,
    int num_threads
);
py::dict select_uniform_nrmsd_candidates(
    IntArray left,
    IntArray right,
    py::array_t<float, py::array::c_style | py::array::forcecast> rmsd,
    py::array_t<float, py::array::c_style | py::array::forcecast> nrmsd,
    int target_count,
    double minimum_nrmsd,
    double maximum_nrmsd
);
py::dict align_exact_pairs(
    py::object coordinates_object,
    py::object left_object,
    py::object right_object,
    py::array_t<double, py::array::c_style | py::array::forcecast> scales,
    py::object coverage,
    int local_iterations,
    std::uint64_t max_nodes,
    double max_seconds,
    int num_threads,
    py::object incumbent_correspondence_object,
    py::object incumbent_matches_object
);

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
