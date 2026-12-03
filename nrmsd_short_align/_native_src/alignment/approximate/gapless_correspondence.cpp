#include "spectral/spectral_internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

namespace {

bool gapless_result_better(
    double objective,
    int matched_length,
    int query_start,
    int target_start,
    double best_objective,
    int best_matched_length,
    int best_query_start,
    int best_target_start
) {
    if (objective != best_objective) {
        return objective < best_objective;
    }
    if (matched_length != best_matched_length) {
        return matched_length > best_matched_length;
    }
    if (query_start != best_query_start) {
        return query_start < best_query_start;
    }
    return target_start < best_target_start;
}

bool gapless_final_better(
    const GaplessCorrespondenceState& first,
    const GaplessCorrespondenceState& second
) {
    return gapless_result_better(
        first.objective,
        first.matched_length,
        first.query_start,
        first.target_start,
        second.objective,
        second.matched_length,
        second.query_start,
        second.target_start
    );
}

bool gapless_retention_better(
    const GaplessCorrespondenceState& first,
    const GaplessCorrespondenceState& second
) {
    if (first.objective != second.objective) {
        return first.objective < second.objective;
    }
    if (first.proposal_mass != second.proposal_mass) {
        return first.proposal_mass > second.proposal_mass;
    }
    if (first.matched_length != second.matched_length) {
        return first.matched_length > second.matched_length;
    }
    if (first.query_start != second.query_start) {
        return first.query_start < second.query_start;
    }
    return first.target_start < second.target_start;
}

void merge_gapless_state(
    std::vector<GaplessCorrespondenceState>& states,
    std::unordered_map<std::uint64_t, std::size_t>& state_index,
    GaplessCorrespondenceState state
) {
    const auto inserted = state_index.emplace(state.code, states.size());
    if (inserted.second) {
        states.push_back(std::move(state));
        return;
    }
    GaplessCorrespondenceState& existing = states[inserted.first->second];
    existing.multiplicity += state.multiplicity;
    existing.proposal_mass += state.proposal_mass;
}

GaplessCorrespondenceState contract_gapless_state(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Scalar* scales,
    int min_matches,
    int match_limit,
    const GaplessCorrespondenceState& source
) {
    const GaplessCorrespondenceSelection fixed = select_gapless_correspondence_at_pose(
        query,
        target,
        query_length,
        target_length,
        source.pose,
        scales,
        min_matches,
        match_limit
    );
    const FitResult fitted = fit_gapless_correspondence(
        query,
        target,
        fixed.query_start,
        fixed.target_start,
        fixed.matched_length
    );
    GaplessCorrespondenceState next;
    next.pose = fitted.pose;
    next.code = fixed.code;
    next.multiplicity = source.multiplicity;
    next.proposal_mass = source.proposal_mass;
    next.query_start = fixed.query_start;
    next.target_start = fixed.target_start;
    next.matched_length = fixed.matched_length;
    next.rmsd = std::sqrt(
        static_cast<double>(fitted.sse) / fixed.matched_length
    );
    next.objective = next.rmsd / scales[fixed.matched_length];
    return next;
}

}  // namespace

std::uint64_t encode_gapless_correspondence(
    int query_start,
    int target_start,
    int matched_length
) {
    constexpr std::uint64_t field_mask = (std::uint64_t{1} << 21) - 1;
    if (
        query_start < 0
        || target_start < 0
        || matched_length <= 0
        || static_cast<std::uint64_t>(query_start) > field_mask
        || static_cast<std::uint64_t>(target_start) > field_mask
        || static_cast<std::uint64_t>(matched_length) > field_mask
    ) {
        throw std::invalid_argument("gapless correspondence exceeds code range");
    }
    return (static_cast<std::uint64_t>(query_start) << 42)
        | (static_cast<std::uint64_t>(target_start) << 21)
        | static_cast<std::uint64_t>(matched_length);
}

GaplessCorrespondenceSelection select_gapless_correspondence_at_pose(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Pose& pose,
    const Scalar* scales,
    int min_matches,
    int match_limit
) {
    if (
        min_matches <= 0
        || match_limit < min_matches
        || match_limit > std::min(query_length, target_length)
    ) {
        throw std::invalid_argument("invalid gapless match range");
    }
    std::vector<Scalar> aligned(static_cast<std::size_t>(query_length) * 3);
    for (int query_index = 0; query_index < query_length; ++query_index) {
        const Scalar* point = query + query_index * 3;
        Scalar* transformed = aligned.data() + query_index * 3;
        for (int axis = 0; axis < 3; ++axis) {
            transformed[axis] = point[0] * pose.rotation[axis]
                + point[1] * pose.rotation[3 + axis]
                + point[2] * pose.rotation[6 + axis]
                + pose.translation[axis];
        }
    }

    std::vector<Scalar> squared_costs(
        static_cast<std::size_t>(query_length) * target_length
    );
    for (int query_index = 0; query_index < query_length; ++query_index) {
        const Scalar* x = aligned.data()
            + static_cast<std::size_t>(query_index) * 3;
        for (int target_index = 0; target_index < target_length; ++target_index) {
            const Scalar* y = target
                + static_cast<std::size_t>(target_index) * 3;
            const Scalar dx = x[0] - y[0];
            const Scalar dy = x[1] - y[1];
            const Scalar dz = x[2] - y[2];
            squared_costs[
                static_cast<std::size_t>(query_index) * target_length
                    + target_index
            ] = dx * dx + dy * dy + dz * dz;
        }
    }

    GaplessCorrespondenceSelection best;
    double best_objective = std::numeric_limits<double>::infinity();
    int best_length = -1;
    for (int query_start = 0; query_start < query_length; ++query_start) {
        for (int target_start = 0; target_start < target_length; ++target_start) {
            const int available = std::min({
                query_length - query_start,
                target_length - target_start,
                match_limit,
            });
            Scalar sse = 0.0F;
            for (int length = 1; length <= available; ++length) {
                const int offset = length - 1;
                sse += squared_costs[
                    static_cast<std::size_t>(query_start + offset)
                        * target_length
                        + target_start + offset
                ];
                if (length < min_matches) {
                    continue;
                }
                const double objective = std::sqrt(
                    static_cast<double>(sse) / length
                ) / scales[length];
                if (
                    best_length < 0
                    || gapless_result_better(
                        objective,
                        length,
                        query_start,
                        target_start,
                        best_objective,
                        best_length,
                        best.query_start,
                        best.target_start
                    )
                ) {
                    best.fixed_sse = sse;
                    best.query_start = query_start;
                    best.target_start = target_start;
                    best.matched_length = length;
                    best.code = encode_gapless_correspondence(
                        query_start, target_start, length
                    );
                    best_objective = objective;
                    best_length = length;
                }
            }
        }
    }
    if (best_length < 0) {
        throw std::runtime_error("gapless correspondence selection produced no result");
    }
    return best;
}

FitResult fit_gapless_correspondence(
    const Scalar* query,
    const Scalar* target,
    int query_start,
    int target_start,
    int matched_length
) {
    std::vector<std::pair<int, int>> correspondence;
    correspondence.reserve(static_cast<std::size_t>(matched_length));
    for (int offset = 0; offset < matched_length; ++offset) {
        correspondence.emplace_back(query_start + offset, target_start + offset);
    }
    return fit_correspondence(query, target, correspondence);
}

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
    bool diagnostics_enabled,
    SpectralApproxWorkspace& workspace
) {
    if (workspace.candidates.empty()) {
        throw std::runtime_error("pose generator produced no candidates");
    }
    using Clock = std::chrono::steady_clock;
    const auto diagnostic_now = [diagnostics_enabled]() {
        return diagnostics_enabled ? Clock::now() : Clock::time_point{};
    };
    const auto elapsed = [diagnostics_enabled](Clock::time_point started) {
        return diagnostics_enabled
            ? std::chrono::duration<double>(Clock::now() - started).count()
            : 0.0;
    };
    const auto started = diagnostic_now();
    if (ranking_mode == PoseRankingMode::Density) {
        rank_spectral_pose_density(
            workspace.candidates,
            density_tables,
            density_projections,
            density_width,
            workspace
        );
        std::sort(
            workspace.candidates.begin(),
            workspace.candidates.end(),
            [](const SpectralPoseCandidate& first,
               const SpectralPoseCandidate& second) {
                if (first.density_score != second.density_score) {
                    return first.density_score > second.density_score;
                }
                if (first.descriptor_score != second.descriptor_score) {
                    return first.descriptor_score < second.descriptor_score;
                }
                if (first.query_token != second.query_token) {
                    return first.query_token < second.query_token;
                }
                return first.target_token < second.target_token;
            }
        );
    } else if (ranking_mode == PoseRankingMode::Descriptor) {
        std::sort(
            workspace.candidates.begin(),
            workspace.candidates.end(),
            [](const SpectralPoseCandidate& first,
               const SpectralPoseCandidate& second) {
                if (first.descriptor_score != second.descriptor_score) {
                    return first.descriptor_score < second.descriptor_score;
                }
                if (first.query_token != second.query_token) {
                    return first.query_token < second.query_token;
                }
                return first.target_token < second.target_token;
            }
        );
    }
    if (
        pose_budget > 0
        && workspace.candidates.size() > static_cast<std::size_t>(pose_budget)
    ) {
        workspace.candidates.resize(static_cast<std::size_t>(pose_budget));
    }
    const double pose_ranking_seconds = elapsed(started);

    std::vector<GaplessCorrespondenceState> active;
    std::vector<GaplessCorrespondenceState> converged;
    std::unordered_map<std::uint64_t, std::size_t> state_index;
    std::unordered_map<std::uint64_t, std::size_t> converged_index;
    active.reserve(workspace.candidates.size());
    const auto first_alignment_started = diagnostic_now();
    for (const SpectralPoseCandidate& candidate : workspace.candidates) {
        GaplessCorrespondenceState source;
        source.pose = candidate.pose;
        source.multiplicity = 1;
        source.proposal_mass = candidate.weight;
        merge_gapless_state(
            active,
            state_index,
            contract_gapless_state(
                query,
                target,
                query_length,
                target_length,
                scale_data,
                min_matches,
                match_limit,
                source
            )
        );
    }
    const int raw_unique_count = diagnostics_enabled
        ? static_cast<int>(active.size())
        : 0;
    const double first_solve_seconds = elapsed(first_alignment_started);

    const auto apply_budget = [correspondence_budget](
        std::vector<GaplessCorrespondenceState>& states
    ) {
        std::sort(states.begin(), states.end(), gapless_retention_better);
        if (
            correspondence_budget > 0
            && states.size() > static_cast<std::size_t>(correspondence_budget)
        ) {
            states.resize(static_cast<std::size_t>(correspondence_budget));
        }
    };
    apply_budget(active);
    const int retained_count = diagnostics_enabled
        ? static_cast<int>(active.size())
        : 0;
    int dp_evaluations = diagnostics_enabled
        ? static_cast<int>(workspace.candidates.size())
        : 0;
    int kabsch_evaluations = dp_evaluations;
    const auto refinement_started = diagnostic_now();
    for (int iteration = 0;
         iteration < refinement_iterations && !active.empty();
         ++iteration) {
        std::vector<GaplessCorrespondenceState> next_states;
        std::unordered_map<std::uint64_t, std::size_t> next_index;
        next_states.reserve(active.size());
        for (const GaplessCorrespondenceState& state : active) {
            GaplessCorrespondenceState next = contract_gapless_state(
                query,
                target,
                query_length,
                target_length,
                scale_data,
                min_matches,
                match_limit,
                state
            );
            if (diagnostics_enabled) {
                ++dp_evaluations;
                ++kabsch_evaluations;
            }
            if (next.code == state.code) {
                merge_gapless_state(
                    converged, converged_index, std::move(next)
                );
            } else {
                merge_gapless_state(next_states, next_index, std::move(next));
            }
        }
        apply_budget(next_states);
        active = std::move(next_states);
    }
    for (GaplessCorrespondenceState& state : active) {
        merge_gapless_state(
            converged, converged_index, std::move(state)
        );
    }
    if (converged.empty()) {
        throw std::runtime_error("gapless refinement produced no result");
    }
    const double refinement_seconds = elapsed(refinement_started);
    const GaplessCorrespondenceState& best = *std::min_element(
        converged.begin(), converged.end(), gapless_final_better
    );

    ApproximatePairOutput output;
    output.objective = best.objective;
    output.rmsd = best.rmsd;
    output.code = best.code;
    output.matched_length = best.matched_length;
    if (diagnostics_enabled) {
        output.raw_unique_count = raw_unique_count;
        output.evaluated_pose_count = static_cast<int>(
            workspace.candidates.size()
        );
        output.retained_correspondence_count = retained_count;
        output.converged_correspondence_count = static_cast<int>(
            converged.size()
        );
        output.refinement_dp_evaluations = dp_evaluations;
        output.refinement_kabsch_evaluations = kabsch_evaluations;
        output.pose_ranking_seconds = pose_ranking_seconds;
        output.first_dp_seconds = first_solve_seconds;
        output.refinement_dp_seconds = refinement_seconds;
    }
    return output;
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
