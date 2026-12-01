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
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>


#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {


using Scalar = float;
using CoordinateArray = py::array_t<
    Scalar,
    py::array::c_style | py::array::forcecast>;

constexpr int kDtypeContractVersion = 1;
constexpr int kAlignmentApiVersion = 12;
static_assert(sizeof(Scalar) == 4, "Scalar must remain float32");

struct Pose {
    std::array<Scalar, 9> rotation{};
    std::array<Scalar, 3> translation{};
};

struct FitResult {
    Pose pose;
    Scalar sse = 0.0F;
};

struct FastDPWorkspace {
    std::vector<Scalar> costs;
    std::vector<Scalar> previous;
    std::vector<Scalar> current;
    std::vector<std::uint32_t> previous_query_mask;
    std::vector<std::uint32_t> current_query_mask;
    std::vector<std::uint32_t> previous_target_mask;
    std::vector<std::uint32_t> current_target_mask;
};

struct FastBatchedDPWorkspace {
    std::vector<Scalar> aligned;
    std::vector<Scalar> costs;
    std::vector<Scalar> previous;
    std::vector<Scalar> current;
    std::vector<std::uint8_t> choices;
    std::vector<int> best_length;
    std::vector<double> best_objective;
    std::vector<Scalar> best_sse;
};

struct FastFixedTransformResult {
    Scalar fixed_sse = 0.0F;
    std::uint32_t query_mask = 0;
    std::uint32_t target_mask = 0;
    std::uint64_t code = 0;
    int matched_length = 0;
};

struct GaplessFixedTransformResult {
    Scalar fixed_sse = 0.0F;
    std::uint64_t code = 0;
    int query_start = 0;
    int target_start = 0;
    int matched_length = 0;
};

struct GaplessCorrespondenceState {
    Pose pose;
    std::uint64_t code = 0;
    std::uint64_t multiplicity = 0;
    double proposal_mass = 0.0;
    double objective = std::numeric_limits<double>::infinity();
    double rmsd = std::numeric_limits<double>::infinity();
    int query_start = 0;
    int target_start = 0;
    int matched_length = 0;
};

struct SpectralTokenRecord {
    std::array<Scalar, 3> centroid{};
    std::array<Scalar, 9> axes{};
    std::array<Scalar, 3> descriptor{};
    Scalar weight = 0.0F;
    std::int16_t start = 0;
    std::int16_t length = 0;
};

struct SpectralPoseCandidate {
    Pose pose;
    std::array<Scalar, 12> embedding{};
    std::array<std::uint64_t, 8> density_keys{};
    double descriptor_score = 0.0;
    double density_score = 0.0;
    double weight = 0.0;
    int query_token = 0;
    int target_token = 0;
};

struct SpectralDescriptorCandidate {
    double descriptor_score = 0.0;
    int query_token = 0;
    int target_token = 0;
};

struct SpectralSupportPair {
    int query_token = 0;
    int target_token = 0;
};

struct ApproximateCorrespondenceState {
    Pose pose;
    std::uint32_t query_mask = 0;
    std::uint32_t target_mask = 0;
    std::uint64_t code = 0;
    std::uint64_t multiplicity = 0;
    double proposal_mass = 0.0;
    double objective = std::numeric_limits<double>::infinity();
    double rmsd = std::numeric_limits<double>::infinity();
    int matched_length = 0;
};

struct ApproximateSuccessorRecord {
    ApproximateCorrespondenceState state;
    std::uint64_t source_code = 0;
};

struct SpectralApproxWorkspace {
    std::array<std::vector<int>, 33> query_tokens_by_length;
    std::array<std::vector<int>, 33> target_tokens_by_length;
    std::vector<SpectralDescriptorCandidate> descriptor_candidates;
    std::vector<SpectralSupportPair> support_pairs;
    std::vector<std::int16_t> cached_query_token_starts;
    std::vector<std::int16_t> cached_target_token_starts;
    std::vector<std::int16_t> cached_query_token_lengths;
    std::vector<std::int16_t> cached_target_token_lengths;
    int cached_support_pair_mode = -1;
    bool cached_use_band = false;
    int cached_query_deletion_budget = -1;
    int cached_target_deletion_budget = -1;
    int cached_query_token_count = -1;
    int cached_target_token_count = -1;
    int cached_query_max_length = -1;
    int cached_target_max_length = -1;
    bool support_pair_cache_valid = false;
    std::vector<SpectralPoseCandidate> candidates;
    std::vector<SpectralPoseCandidate> shortlisted;
    std::vector<ApproximateCorrespondenceState> states;
    std::vector<ApproximateCorrespondenceState> retained;
    std::vector<ApproximateCorrespondenceState> converged;
    std::vector<ApproximateSuccessorRecord> successor_records;
    std::vector<Pose> poses;
    std::vector<std::uint32_t> fit_query_masks;
    std::vector<std::uint32_t> fit_target_masks;
    std::vector<int> fit_matched_lengths;
    std::vector<Pose> fit_poses;
    std::vector<FastFixedTransformResult> fixed_results;
    std::vector<std::size_t> pending_state_indices;
    std::vector<std::size_t> pending_successor_order;
    std::vector<int> pending_fit_indices;
    std::unordered_map<std::uint64_t, std::size_t> state_index;
    std::unordered_map<std::uint64_t, std::size_t> converged_index;
    std::unordered_map<std::uint64_t, ApproximateCorrespondenceState>
        successor_cache;
    std::unordered_map<std::uint64_t, double> density_buckets;
    FastDPWorkspace dp;
    FastBatchedDPWorkspace batched_dp;
};

struct ApproximatePairOutput {
    double objective = std::numeric_limits<double>::infinity();
    double rmsd = std::numeric_limits<double>::infinity();
    std::uint64_t code = 0;
    int matched_length = 0;
    int raw_unique_count = 0;
    int evaluated_pose_count = 0;
    int retained_correspondence_count = 0;
    int converged_correspondence_count = 0;
    int refinement_dp_evaluations = 0;
    int refinement_kabsch_evaluations = 0;
    double pose_generation_seconds = 0.0;
    double pose_ranking_seconds = 0.0;
    double first_dp_seconds = 0.0;
    double raw_quotient_seconds = 0.0;
    double raw_kabsch_seconds = 0.0;
    double refinement_bookkeeping_seconds = 0.0;
    double refinement_dp_seconds = 0.0;
    double refinement_kabsch_seconds = 0.0;
    double final_selection_seconds = 0.0;
};

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
