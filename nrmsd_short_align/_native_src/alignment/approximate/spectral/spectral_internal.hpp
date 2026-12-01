#pragma once

#include "../internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

enum class DiscreteSpectralStrategy {
    Regular,
    KCenter,
    KMedoids,
    Hybrid,
};

enum class SupportPairMode {
    EqualLength,
    CrossLength,
    AllLengths,
};

enum class PoseGeneratorMode {
    Pca,
    Kabsch,
};

enum class PoseRankingMode {
    None,
    Descriptor,
    Density,
};

py::dict build_regular_spectral_token_bank_scales_native(
    const CoordinateArray& coordinates,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> scales,
    double stride_fraction,
    int num_threads
);

py::dict build_discrete_spectral_token_bank_native(
    const CoordinateArray& coordinates,
    int minimum_window,
    int token_budget,
    const std::string& strategy_name,
    double regular_stride_fraction,
    int num_threads
);

std::vector<std::pair<int, int>> spectral_interval_layout(
    int length,
    int minimum_window,
    double stride_fraction
);

std::vector<Scalar> spectral_layout_weights(
    const std::vector<std::pair<int, int>>& layout
);

void build_spectral_tokens_one(
    const Scalar* coordinates,
    int length,
    const std::vector<std::pair<int, int>>& layout,
    const std::vector<Scalar>& layout_weights,
    SpectralTokenRecord* output
);

DiscreteSpectralStrategy parse_discrete_spectral_strategy(
    const std::string& strategy
);

std::vector<std::pair<int, int>> all_spectral_intervals(
    int length,
    int minimum_window
);

std::vector<double> discrete_spectral_masses(
    int length,
    int minimum_window
);

void spectral_global_moments(
    const Scalar* coordinates,
    int length,
    std::array<double, 3>& centroid,
    std::array<double, 9>& covariance
);

std::vector<double> spectral_frame_distance_matrix(
    const std::vector<SpectralTokenRecord>& records,
    const std::array<double, 3>& global_centroid,
    const std::array<double, 9>& global_covariance
);

std::vector<int> regular_spectral_representatives(
    int length,
    int minimum_window,
    double stride_fraction,
    const std::vector<std::pair<int, int>>& candidates
);

std::vector<int> centered_dyadic_backbone(
    int length,
    int minimum_window,
    const std::vector<std::pair<int, int>>& candidates
);

std::vector<int> farthest_point_spectral_cover(
    const std::vector<double>& distances,
    int candidate_count,
    int token_budget,
    std::vector<int> representatives
);

std::vector<int> assign_spectral_candidates(
    const std::vector<double>& distances,
    int candidate_count,
    const std::vector<int>& representatives,
    std::vector<double>* nearest_output = nullptr
);

int weighted_spectral_kmedoids(
    const std::vector<double>& distances,
    const std::vector<double>& masses,
    int candidate_count,
    std::vector<int>& representatives
);

void sort_spectral_representatives(
    std::vector<int>& representatives,
    const std::vector<std::pair<int, int>>& layout
);

void compose_spectral_pose_candidate(
    const Scalar* query,
    int length,
    const Scalar* query_centroid,
    const Scalar* query_axes,
    const Scalar* target_centroid,
    const Scalar* target_axes,
    SpectralPoseCandidate& candidate,
    bool compute_embedding
);

void populate_pose_embedding(
    const Scalar* query,
    int length,
    SpectralPoseCandidate& candidate
);

void rank_spectral_pose_density(
    std::vector<SpectralPoseCandidate>& candidates,
    int tables,
    int projections,
    double width,
    SpectralApproxWorkspace& workspace
);

ApproximatePairOutput evaluate_approximate_pose_candidates(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Scalar* scale_data,
    int min_matches,
    int match_limit,
    PoseRankingMode ranking_mode,
    int pose_budget,
    int density_tables,
    int density_projections,
    double density_width,
    int correspondence_budget,
    int refinement_iterations,
    bool batch_refinement_quotient,
    bool defer_terminal_sse,
    bool use_kabsch_lane_batch,
    bool diagnostics_enabled,
    std::uint16_t* refinement_dp_by_round,
    std::uint16_t* refinement_kabsch_by_round,
    bool round_audit_enabled,
    std::uint64_t audit_reference_code,
    std::uint64_t* minimum_objective_code_by_round,
    std::uint8_t* reference_state_hit_by_round,
    SpectralApproxWorkspace& workspace
);

ApproximatePairOutput evaluate_gapless_approximate_pose_candidates(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Scalar* scale_data,
    int min_matches,
    int match_limit,
    PoseRankingMode ranking_mode,
    int pose_budget,
    int density_tables,
    int density_projections,
    double density_width,
    int correspondence_budget,
    int refinement_iterations,
    SpectralApproxWorkspace& workspace
);

ApproximateCorrespondenceState advance_approximate_correspondence_state(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Scalar* scale_data,
    int min_matches,
    int match_limit,
    const ApproximateCorrespondenceState& source,
    FastDPWorkspace& workspace
);

SupportPairMode parse_support_pair_mode(const std::string& mode);

const std::vector<SpectralSupportPair>& prepare_support_pairs(
    int query_token_count,
    int target_token_count,
    int query_maximum_length,
    int target_maximum_length,
    const std::int16_t* query_start_data,
    const std::int16_t* target_start_data,
    const std::int16_t* query_length_data,
    const std::int16_t* target_length_data,
    SupportPairMode support_pair_mode,
    bool use_band,
    int query_deletion_budget,
    int target_deletion_budget,
    SpectralApproxWorkspace& workspace
);

PoseGeneratorMode parse_pose_generator_mode(const std::string& mode);

PoseRankingMode parse_pose_ranking_mode(const std::string& mode);

void append_marginal_pca_pose_candidates(
    const Scalar* query,
    int query_length,
    int target_length,
    int query_node,
    int target_node,
    int query_token_count,
    int target_token_count,
    const Scalar* query_centroid_data,
    const Scalar* target_centroid_data,
    const Scalar* query_axes_data,
    const Scalar* target_axes_data,
    const Scalar* query_descriptor_data,
    const Scalar* target_descriptor_data,
    const Scalar* query_weight_data,
    const Scalar* target_weight_data,
    const std::int16_t* query_start_data,
    const std::int16_t* target_start_data,
    const std::int16_t* query_length_data,
    const std::int16_t* target_length_data,
    SupportPairMode support_pair_mode,
    bool use_band,
    int query_deletion_budget,
    int target_deletion_budget,
    int seed_budget,
    bool compute_descriptor_score,
    bool compute_embedding,
    SpectralApproxWorkspace& workspace
);

void append_ordered_kabsch_pose_candidates(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    int query_node,
    int target_node,
    int query_token_count,
    int target_token_count,
    const Scalar* query_centroid_data,
    const Scalar* target_centroid_data,
    const Scalar* query_descriptor_data,
    const Scalar* target_descriptor_data,
    const Scalar* query_weight_data,
    const Scalar* target_weight_data,
    const std::int16_t* query_start_data,
    const std::int16_t* target_start_data,
    const std::int16_t* query_length_data,
    const std::int16_t* target_length_data,
    bool use_band,
    int query_deletion_budget,
    int target_deletion_budget,
    int seed_budget,
    double kabsch_length_prior,
    bool compute_descriptor_score,
    bool compute_embedding,
    SpectralApproxWorkspace& workspace
);

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
