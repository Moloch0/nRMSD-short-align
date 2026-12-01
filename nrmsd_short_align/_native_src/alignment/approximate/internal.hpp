#pragma once
#include "types.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

int available_threads();

int resolve_threads(int requested, py::ssize_t work_items);

void validate_coordinates(const CoordinateArray& coords, const char* name);

void validate_finite(const CoordinateArray& values, const char* name);

std::array<Scalar, 9> optimal_row_rotation(const std::array<Scalar, 9>& covariance);

std::array<Scalar, 9> fast_fragment_row_rotation(
    const std::array<Scalar, 9>& covariance
);

std::array<double, 9> optimal_row_rotation_double(
    const std::array<double, 9>& covariance
);

void symmetric_eigensystem_3x3(
    const std::array<double, 9>& input,
    std::array<double, 3>& eigenvalues,
    std::array<double, 9>& eigenvectors
);

FitResult fit_correspondence(
    const Scalar* query,
    const Scalar* target,
    const std::vector<std::pair<int, int>>& correspondence
);

FitResult fit_correspondence_masks(
    const Scalar* query,
    const Scalar* target,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    bool compute_sse = true
);

void fit_correspondence_masks_pose_batch(
    const Scalar* query,
    const Scalar* target,
    const std::uint32_t* query_masks,
    const std::uint32_t* target_masks,
    const int* matched_lengths,
    int correspondence_count,
    bool use_lane_vectorization,
    Pose* poses
);

Scalar correspondence_sse_masks(
    const Scalar* query,
    const Scalar* target,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    const Pose& pose
);

FastFixedTransformResult fixed_transform_dp_fast_workspace(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Pose& pose,
    const Scalar* scales,
    int min_matches,
    int match_limit,
    FastDPWorkspace& workspace
);

std::uint64_t encode_gapless_correspondence(
    int query_start,
    int target_start,
    int matched_length
);

GaplessFixedTransformResult fixed_transform_gapless(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Pose& pose,
    const Scalar* scales,
    int min_matches,
    int match_limit
);

FitResult fit_gapless_correspondence(
    const Scalar* query,
    const Scalar* target,
    int query_start,
    int target_start,
    int matched_length
);

void fixed_transform_dp_fast_batch_workspace(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Pose* poses,
    int pose_count,
    const Scalar* scales,
    int min_matches,
    int match_limit,
    FastBatchedDPWorkspace& workspace,
    FastFixedTransformResult* results
);

double minimum_eigenvalue_symmetric_3x3(const std::array<Scalar, 9>& input);

double pose_distance_squared(
    const Scalar* query,
    int query_length,
    const Pose& first,
    const Pose& second
);

double query_radius_squared(const Scalar* query, int query_length);

py::dict align_approximate_batch_native(
    const CoordinateArray& coordinates,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> left,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> right,
    const CoordinateArray& token_centroids,
    const CoordinateArray& token_axes,
    const CoordinateArray& token_descriptors,
    const CoordinateArray& token_weights,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        token_lengths,
    const CoordinateArray& scales,
    int min_matches,
    const std::string& support_pair_mode_name,
    const std::string& pose_generator_name,
    const std::string& pose_ranking_name,
    int pose_budget,
    int density_tables,
    int density_projections,
    double density_width,
    double kabsch_length_prior,
    int correspondence_budget,
    int refinement_iterations,
    int num_threads,
    const std::string& refinement_quotient_mode,
    const std::string& kabsch_sse_mode,
    const std::string& kabsch_batch_mode,
    bool diagnostics,
    py::object audit_reference_codes_object,
    bool use_band
);

py::dict align_approximate_cross_batch_native(
    const CoordinateArray& query_coordinates,
    const CoordinateArray& target_coordinates,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> left,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> right,
    const CoordinateArray& query_token_centroids,
    const CoordinateArray& target_token_centroids,
    const CoordinateArray& query_token_axes,
    const CoordinateArray& target_token_axes,
    const CoordinateArray& query_token_descriptors,
    const CoordinateArray& target_token_descriptors,
    const CoordinateArray& query_token_weights,
    const CoordinateArray& target_token_weights,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> query_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> target_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> query_token_lengths,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> target_token_lengths,
    const CoordinateArray& scales,
    int min_matches,
    const std::string& support_pair_mode_name,
    const std::string& pose_generator_name,
    const std::string& pose_ranking_name,
    int pose_budget,
    int density_tables,
    int density_projections,
    double density_width,
    double kabsch_length_prior,
    int correspondence_budget,
    int refinement_iterations,
    int num_threads,
    const std::string& refinement_quotient_mode,
    const std::string& kabsch_sse_mode,
    const std::string& kabsch_batch_mode,
    bool diagnostics,
    py::object audit_reference_codes_object,
    bool use_band,
    const std::string& execution_mode,
    const std::string& correspondence_mode
);

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
