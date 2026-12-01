#include "spectral_internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

void populate_pose_embedding(
    const Scalar* query,
    int length,
    SpectralPoseCandidate& candidate
) {
    const std::array<int, 4> anchors = {
        0,
        length / 3,
        (2 * length) / 3,
        length - 1,
    };
    for (int anchor_index = 0; anchor_index < 4; ++anchor_index) {
        const Scalar* point = query + anchors[anchor_index] * 3;
        for (int axis = 0; axis < 3; ++axis) {
            candidate.embedding[anchor_index * 3 + axis] =
                point[0] * candidate.pose.rotation[axis]
                + point[1] * candidate.pose.rotation[3 + axis]
                + point[2] * candidate.pose.rotation[6 + axis]
                + candidate.pose.translation[axis];
        }
    }
}

void compose_spectral_pose_candidate(
    const Scalar* query,
    int length,
    const Scalar* query_centroid,
    const Scalar* query_axes,
    const Scalar* target_centroid,
    const Scalar* target_axes,
    SpectralPoseCandidate& candidate,
    bool compute_embedding
) {
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            double value = 0.0;
            for (int inner = 0; inner < 3; ++inner) {
                value += static_cast<double>(query_axes[row * 3 + inner])
                    * target_axes[column * 3 + inner];
            }
            candidate.pose.rotation[row * 3 + column] =
                static_cast<Scalar>(value);
        }
    }
    for (int axis = 0; axis < 3; ++axis) {
        candidate.pose.translation[axis] = target_centroid[axis]
            - query_centroid[0] * candidate.pose.rotation[axis]
            - query_centroid[1] * candidate.pose.rotation[3 + axis]
            - query_centroid[2] * candidate.pose.rotation[6 + axis];
    }
    if (compute_embedding) {
        populate_pose_embedding(query, length, candidate);
    }
}

PoseGeneratorMode parse_pose_generator_mode(const std::string& mode) {
    if (mode == "pca") {
        return PoseGeneratorMode::Pca;
    }
    if (mode == "kabsch") {
        return PoseGeneratorMode::Kabsch;
    }
    throw std::invalid_argument("pose_generator must be pca or kabsch");
}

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
) {
    const std::vector<SpectralSupportPair>& support_pairs =
        prepare_support_pairs(
        query_token_count,
        target_token_count,
        query_length,
        target_length,
        query_start_data,
        target_start_data,
        query_length_data,
        target_length_data,
        support_pair_mode,
        use_band,
        query_deletion_budget,
        target_deletion_budget,
        workspace
    );
    if (!compute_descriptor_score) {
        for (const SpectralSupportPair& support : support_pairs) {
            const int query_token = support.query_token;
            const int target_token = support.target_token;
            SpectralPoseCandidate candidate;
            candidate.query_token = query_token;
            candidate.target_token = target_token;
            candidate.weight = static_cast<double>(
                query_weight_data[query_token]
            ) * target_weight_data[target_token];
            const std::size_t query_offset =
                static_cast<std::size_t>(query_node) * query_token_count
                + query_token;
            const std::size_t target_offset =
                static_cast<std::size_t>(target_node) * target_token_count
                + target_token;
            compose_spectral_pose_candidate(
                query,
                query_length,
                query_centroid_data + query_offset * 3,
                query_axes_data + query_offset * 9,
                target_centroid_data + target_offset * 3,
                target_axes_data + target_offset * 9,
                candidate,
                compute_embedding
            );
            workspace.candidates.push_back(std::move(candidate));
        }
        return;
    }

    workspace.descriptor_candidates.clear();
    workspace.descriptor_candidates.reserve(
        static_cast<std::size_t>(query_token_count) * target_token_count
    );
    for (const SpectralSupportPair& pair : support_pairs) {
        const int query_token = pair.query_token;
        const Scalar* query_descriptor = query_descriptor_data
            + (
                static_cast<std::size_t>(query_node) * query_token_count
                + query_token
            ) * 3;
        const int target_token = pair.target_token;
        const Scalar* target_descriptor = target_descriptor_data
            + (
                static_cast<std::size_t>(target_node) * target_token_count
                + target_token
            ) * 3;
        SpectralDescriptorCandidate support;
        support.query_token = query_token;
        support.target_token = target_token;
        for (int component = 0; component < 3; ++component) {
            const double difference = query_descriptor[component]
                - target_descriptor[component];
            support.descriptor_score += difference * difference;
        }
        workspace.descriptor_candidates.push_back(support);
    }
    const auto support_better = [](
        const SpectralDescriptorCandidate& first,
        const SpectralDescriptorCandidate& second
    ) {
        if (first.descriptor_score != second.descriptor_score) {
            return first.descriptor_score < second.descriptor_score;
        }
        if (first.query_token != second.query_token) {
            return first.query_token < second.query_token;
        }
        return first.target_token < second.target_token;
    };
    if (
        seed_budget > 0
        && seed_budget < static_cast<int>(workspace.descriptor_candidates.size())
    ) {
        std::nth_element(
            workspace.descriptor_candidates.begin(),
            workspace.descriptor_candidates.begin() + seed_budget,
            workspace.descriptor_candidates.end(),
            support_better
        );
        workspace.descriptor_candidates.resize(
            static_cast<std::size_t>(seed_budget)
        );
        std::sort(
            workspace.descriptor_candidates.begin(),
            workspace.descriptor_candidates.end(),
            support_better
        );
    }
    for (const SpectralDescriptorCandidate& support : workspace.descriptor_candidates) {
        SpectralPoseCandidate candidate;
        candidate.query_token = support.query_token;
        candidate.target_token = support.target_token;
        candidate.descriptor_score = support.descriptor_score;
        candidate.weight =
            static_cast<double>(query_weight_data[candidate.query_token])
            * target_weight_data[candidate.target_token];
        const std::size_t query_offset =
            static_cast<std::size_t>(query_node) * query_token_count
            + candidate.query_token;
        const std::size_t target_offset =
            static_cast<std::size_t>(target_node) * target_token_count
            + candidate.target_token;
        compose_spectral_pose_candidate(
            query,
            query_length,
            query_centroid_data + query_offset * 3,
            query_axes_data + query_offset * 9,
            target_centroid_data + target_offset * 3,
            target_axes_data + target_offset * 9,
            candidate,
            compute_embedding
        );
        workspace.candidates.push_back(std::move(candidate));
    }
}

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
) {
    workspace.shortlisted.clear();
    const std::vector<SpectralSupportPair>& support_pairs =
        prepare_support_pairs(
            query_token_count,
            target_token_count,
            query_length,
            target_length,
        query_start_data,
        target_start_data,
            query_length_data,
            target_length_data,
            SupportPairMode::EqualLength,
        use_band,
        query_deletion_budget,
        target_deletion_budget,
            workspace
        );
    for (const SpectralSupportPair& support : support_pairs) {
            const int query_token = support.query_token;
            const int target_token = support.target_token;
            const int window = query_length_data[query_token];
            const int query_start = query_start_data[query_token];
            const std::size_t query_offset =
                static_cast<std::size_t>(query_node) * query_token_count + query_token;
            const Scalar* query_centroid = query_centroid_data + query_offset * 3;
            const Scalar* query_descriptor = compute_descriptor_score
                ? query_descriptor_data + query_offset * 3
                : nullptr;
                const int target_start = target_start_data[target_token];
                const std::size_t target_offset =
                    static_cast<std::size_t>(target_node) * target_token_count
                    + target_token;
                const Scalar* target_centroid = target_centroid_data + target_offset * 3;
                const Scalar* target_descriptor = compute_descriptor_score
                    ? target_descriptor_data + target_offset * 3
                    : nullptr;
                std::array<Scalar, 9> covariance{};
                for (int offset = 0; offset < window; ++offset) {
                    const Scalar* x = query + (query_start + offset) * 3;
                    const Scalar* y = target + (target_start + offset) * 3;
                    const Scalar ax = x[0] - query_centroid[0];
                    const Scalar ay = x[1] - query_centroid[1];
                    const Scalar az = x[2] - query_centroid[2];
                    const Scalar bx = y[0] - target_centroid[0];
                    const Scalar by = y[1] - target_centroid[1];
                    const Scalar bz = y[2] - target_centroid[2];
                    covariance[0] += ax * bx;
                    covariance[1] += ax * by;
                    covariance[2] += ax * bz;
                    covariance[3] += ay * bx;
                    covariance[4] += ay * by;
                    covariance[5] += ay * bz;
                    covariance[6] += az * bx;
                    covariance[7] += az * by;
                    covariance[8] += az * bz;
                }
                SpectralPoseCandidate candidate;
                candidate.query_token = query_token;
                candidate.target_token = target_token;
                candidate.weight =
                    static_cast<double>(query_weight_data[query_token])
                    * target_weight_data[target_token];
                candidate.pose.rotation = fast_fragment_row_rotation(covariance);
                for (int axis = 0; axis < 3; ++axis) {
                    candidate.pose.translation[axis] = target_centroid[axis]
                        - query_centroid[0] * candidate.pose.rotation[axis]
                        - query_centroid[1] * candidate.pose.rotation[3 + axis]
                        - query_centroid[2] * candidate.pose.rotation[6 + axis];
                }
                if (compute_descriptor_score) {
                    double fitted_cross = 0.0;
                    for (int component = 0; component < 9; ++component) {
                        fitted_cross += static_cast<double>(covariance[component])
                            * candidate.pose.rotation[component];
                    }
                    const double query_scatter = window * std::exp(
                        2.0 * static_cast<double>(query_descriptor[0])
                    );
                    const double target_scatter = window * std::exp(
                        2.0 * static_cast<double>(target_descriptor[0])
                    );
                    const double local_sse = std::max(
                        query_scatter + target_scatter - 2.0 * fitted_cross,
                        0.0
                    );
                    candidate.descriptor_score =
                        (local_sse + kabsch_length_prior) / window;
                }
                if (compute_embedding) {
                    populate_pose_embedding(query, query_length, candidate);
                }
                workspace.shortlisted.push_back(std::move(candidate));
    }
    const auto local_fit_better = [](
        const SpectralPoseCandidate& first,
        const SpectralPoseCandidate& second
    ) {
        if (first.descriptor_score != second.descriptor_score) {
            return first.descriptor_score < second.descriptor_score;
        }
        if (first.query_token != second.query_token) {
            return first.query_token < second.query_token;
        }
        return first.target_token < second.target_token;
    };
    if (
        seed_budget > 0
        && seed_budget < static_cast<int>(workspace.shortlisted.size())
    ) {
        std::nth_element(
            workspace.shortlisted.begin(),
            workspace.shortlisted.begin() + seed_budget,
            workspace.shortlisted.end(),
            local_fit_better
        );
        workspace.shortlisted.resize(static_cast<std::size_t>(seed_budget));
        std::sort(
            workspace.shortlisted.begin(),
            workspace.shortlisted.end(),
            local_fit_better
        );
    }
    workspace.candidates.insert(
        workspace.candidates.end(),
        std::make_move_iterator(workspace.shortlisted.begin()),
        std::make_move_iterator(workspace.shortlisted.end())
    );
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
