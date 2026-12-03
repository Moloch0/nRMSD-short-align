#include "spectral_internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

namespace {

void fixed_transform_dp_fast_chunked(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const std::vector<Pose>& poses,
    const Scalar* scale_data,
    int min_matches,
    int match_limit,
    SpectralApproxWorkspace& workspace
) {
    constexpr int lane_block = 128;
    workspace.fixed_results.resize(poses.size());
    for (std::size_t begin = 0; begin < poses.size(); begin += lane_block) {
        const int count = static_cast<int>(std::min<std::size_t>(
            lane_block, poses.size() - begin
        ));
        fixed_transform_dp_fast_batch_workspace(
            query,
            target,
            query_length,
            target_length,
            poses.data() + begin,
            count,
            scale_data,
            min_matches,
            match_limit,
            workspace.batched_dp,
            workspace.fixed_results.data() + begin
        );
    }
}

}  // namespace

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
) {
    using Clock = std::chrono::steady_clock;
    const auto diagnostic_now = [diagnostics_enabled]() {
        return diagnostics_enabled
            ? Clock::now()
            : Clock::time_point{};
    };
    const auto add_elapsed = [diagnostics_enabled](
        double& destination,
        Clock::time_point started
    ) {
        if (diagnostics_enabled) {
            destination += std::chrono::duration<double>(
                Clock::now() - started
            ).count();
        }
    };
    double pose_ranking_seconds = 0.0;
    double first_dp_seconds = 0.0;
    double raw_quotient_seconds = 0.0;
    double raw_kabsch_seconds = 0.0;
    double refinement_bookkeeping_seconds = 0.0;
    double refinement_dp_seconds = 0.0;
    double refinement_kabsch_seconds = 0.0;
    double final_selection_seconds = 0.0;
    if (diagnostics_enabled && refinement_iterations > 0) {
        std::fill_n(
            refinement_dp_by_round,
            refinement_iterations,
            std::uint16_t{0}
        );
        std::fill_n(
            refinement_kabsch_by_round,
            refinement_iterations,
            std::uint16_t{0}
        );
    }
    auto phase_started = diagnostic_now();
    const auto descriptor_better = [](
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
    const auto density_better = [](
        const SpectralPoseCandidate& first,
        const SpectralPoseCandidate& second
    ) {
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
    };
    const auto state_better = [](
        const ApproximateCorrespondenceState& first,
        const ApproximateCorrespondenceState& second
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
        return first.code < second.code;
    };
    const auto final_state_better = [](
        const ApproximateCorrespondenceState& first,
        const ApproximateCorrespondenceState& second
    ) {
        if (first.objective != second.objective) {
            return first.objective < second.objective;
        }
        if (first.matched_length != second.matched_length) {
            return first.matched_length > second.matched_length;
        }
        std::uint32_t first_query = first.query_mask;
        std::uint32_t first_target = first.target_mask;
        std::uint32_t second_query = second.query_mask;
        std::uint32_t second_target = second.target_mask;
        for (int rank = 0; rank < first.matched_length; ++rank) {
            const int first_query_index = __builtin_ctz(first_query);
            const int second_query_index = __builtin_ctz(second_query);
            if (first_query_index != second_query_index) {
                return first_query_index < second_query_index;
            }
            const int first_target_index = __builtin_ctz(first_target);
            const int second_target_index = __builtin_ctz(second_target);
            if (first_target_index != second_target_index) {
                return first_target_index < second_target_index;
            }
            first_query &= first_query - 1;
            first_target &= first_target - 1;
            second_query &= second_query - 1;
            second_target &= second_target - 1;
        }
        return false;
    };

    const auto merge_state = [](
        std::vector<ApproximateCorrespondenceState>& states,
        std::unordered_map<std::uint64_t, std::size_t>& index,
        ApproximateCorrespondenceState state
    ) {
        const auto inserted = index.emplace(state.code, states.size());
        if (inserted.second) {
            states.push_back(std::move(state));
        } else {
            ApproximateCorrespondenceState& existing =
                states[inserted.first->second];
            existing.multiplicity += state.multiplicity;
            existing.proposal_mass += state.proposal_mass;
        }
    };

    const auto write_round_audit = [
        round_audit_enabled,
        audit_reference_code,
        correspondence_budget,
        minimum_objective_code_by_round,
        reference_state_hit_by_round,
        query,
        target,
        scale_data,
        &workspace
    ](int round) {
        if (!round_audit_enabled) {
            return;
        }
        const ApproximateCorrespondenceState* best = nullptr;
        double best_objective = std::numeric_limits<double>::infinity();
        bool reference_hit = false;
        std::uint64_t total_multiplicity = 0;
        const auto inspect = [
            audit_reference_code,
            query,
            target,
            scale_data,
            &best,
            &best_objective,
            &reference_hit,
            &total_multiplicity
        ](const std::vector<ApproximateCorrespondenceState>& states) {
            for (const ApproximateCorrespondenceState& state : states) {
                total_multiplicity += state.multiplicity;
                reference_hit = reference_hit
                    || state.code == audit_reference_code;
                const Scalar sse = correspondence_sse_masks(
                    query,
                    target,
                    state.query_mask,
                    state.target_mask,
                    state.matched_length,
                    state.pose
                );
                const double rmsd = std::sqrt(
                    static_cast<double>(sse) / state.matched_length
                );
                const double objective = rmsd / scale_data[state.matched_length];
                if (
                    best == nullptr
                    || objective < best_objective
                    || (
                        objective == best_objective
                        && (
                            state.proposal_mass > best->proposal_mass
                            || (
                                state.proposal_mass == best->proposal_mass
                                && (
                                    state.matched_length > best->matched_length
                                    || (
                                        state.matched_length
                                            == best->matched_length
                                        && state.code < best->code
                                    )
                                )
                            )
                        )
                    )
                ) {
                    best = &state;
                    best_objective = objective;
                }
            }
        };
        inspect(workspace.retained);
        inspect(workspace.converged);
        if (
            correspondence_budget == 0
            && total_multiplicity != workspace.candidates.size()
        ) {
            throw std::runtime_error(
                "round audit detected non-conserved correspondence multiplicity"
            );
        }
        minimum_objective_code_by_round[round] = best == nullptr
            ? std::uint64_t{0}
            : best->code;
        reference_state_hit_by_round[round] = reference_hit ? 1 : 0;
    };

    if (workspace.candidates.empty()) {
        throw std::runtime_error("pose generator produced no candidates");
    }
    if (ranking_mode == PoseRankingMode::Density && density_tables <= 0) {
        throw std::invalid_argument(
            "pose_ranking=density requires density_tables > 0"
        );
    }
    if (ranking_mode == PoseRankingMode::Density) {
        rank_spectral_pose_density(
            workspace.candidates,
            density_tables,
            density_projections,
            density_width,
            workspace
        );
    }
    const auto pose_comparator = [
        ranking_mode,
        &density_better,
        &descriptor_better
    ](
        const SpectralPoseCandidate& first,
        const SpectralPoseCandidate& second
    ) {
        return ranking_mode == PoseRankingMode::Density
            ? density_better(first, second)
            : descriptor_better(first, second);
    };
    if (ranking_mode != PoseRankingMode::None) {
        const int retained_pose_count = pose_budget <= 0
            ? static_cast<int>(workspace.candidates.size())
            : std::min(
                pose_budget,
                static_cast<int>(workspace.candidates.size())
            );
        if (retained_pose_count < static_cast<int>(workspace.candidates.size())) {
            std::nth_element(
                workspace.candidates.begin(),
                workspace.candidates.begin() + retained_pose_count,
                workspace.candidates.end(),
                pose_comparator
            );
            workspace.candidates.resize(
                static_cast<std::size_t>(retained_pose_count)
            );
        }
        if (pose_budget > 0) {
            std::sort(
                workspace.candidates.begin(),
                workspace.candidates.end(),
                pose_comparator
            );
        }
    }
    add_elapsed(pose_ranking_seconds, phase_started);

    phase_started = diagnostic_now();
    workspace.poses.resize(workspace.candidates.size());
    for (std::size_t index = 0; index < workspace.candidates.size(); ++index) {
        workspace.poses[index] = workspace.candidates[index].pose;
    }
    fixed_transform_dp_fast_chunked(
        query,
        target,
        query_length,
        target_length,
        workspace.poses,
        scale_data,
        min_matches,
        match_limit,
        workspace
    );
    add_elapsed(first_dp_seconds, phase_started);

    phase_started = diagnostic_now();
    workspace.states.clear();
    workspace.states.reserve(workspace.candidates.size());
    for (std::size_t index = 0; index < workspace.candidates.size(); ++index) {
        const SpectralPoseCandidate& candidate = workspace.candidates[index];
        const FastFixedTransformResult& fixed = workspace.fixed_results[index];
        ApproximateCorrespondenceState state;
        state.query_mask = fixed.query_mask;
        state.target_mask = fixed.target_mask;
        state.code = fixed.code;
        state.matched_length = fixed.matched_length;
        state.multiplicity = 1;
        state.proposal_mass = candidate.weight;
        workspace.states.push_back(std::move(state));
    }
    std::sort(
        workspace.states.begin(),
        workspace.states.end(),
        [](const ApproximateCorrespondenceState& first,
           const ApproximateCorrespondenceState& second) {
            return first.code < second.code;
        }
    );
    std::size_t unique_count = 0;
    for (ApproximateCorrespondenceState& state : workspace.states) {
        if (
            unique_count == 0
            || workspace.states[unique_count - 1].code != state.code
        ) {
            if (unique_count < static_cast<std::size_t>(
                &state - workspace.states.data()
            )) {
                workspace.states[unique_count] = std::move(state);
            }
            ++unique_count;
        } else {
            ApproximateCorrespondenceState& existing =
                workspace.states[unique_count - 1];
            existing.multiplicity += state.multiplicity;
            existing.proposal_mass += state.proposal_mass;
        }
    }
    workspace.states.resize(unique_count);
    add_elapsed(raw_quotient_seconds, phase_started);

    phase_started = diagnostic_now();
    const bool raw_objective_required =
        !defer_terminal_sse || correspondence_budget > 0;
    if (!raw_objective_required) {
        const int fit_count = static_cast<int>(workspace.states.size());
        workspace.fit_query_masks.resize(workspace.states.size());
        workspace.fit_target_masks.resize(workspace.states.size());
        workspace.fit_matched_lengths.resize(workspace.states.size());
        workspace.fit_poses.resize(workspace.states.size());
        for (int index = 0; index < fit_count; ++index) {
            const ApproximateCorrespondenceState& state = workspace.states[index];
            workspace.fit_query_masks[index] = state.query_mask;
            workspace.fit_target_masks[index] = state.target_mask;
            workspace.fit_matched_lengths[index] = state.matched_length;
        }
        fit_correspondence_masks_pose_batch(
            query,
            target,
            workspace.fit_query_masks.data(),
            workspace.fit_target_masks.data(),
            workspace.fit_matched_lengths.data(),
            fit_count,
            use_kabsch_lane_batch,
            workspace.fit_poses.data()
        );
        for (int index = 0; index < fit_count; ++index) {
            workspace.states[index].pose = workspace.fit_poses[index];
        }
    } else {
        for (ApproximateCorrespondenceState& state : workspace.states) {
            const FitResult fitted = fit_correspondence_masks(
                query,
                target,
                state.query_mask,
                state.target_mask,
                state.matched_length,
                true
            );
            state.pose = fitted.pose;
            state.rmsd = std::sqrt(
                static_cast<double>(fitted.sse) / state.matched_length
            );
            state.objective = state.rmsd / scale_data[state.matched_length];
        }
    }
    add_elapsed(raw_kabsch_seconds, phase_started);

    phase_started = diagnostic_now();
    const int raw_unique = diagnostics_enabled
        ? static_cast<int>(workspace.states.size())
        : 0;
    if (
        correspondence_budget > 0
        && static_cast<int>(workspace.states.size()) > correspondence_budget
    ) {
        std::nth_element(
            workspace.states.begin(),
            workspace.states.begin() + correspondence_budget,
            workspace.states.end(),
            state_better
        );
        workspace.states.resize(static_cast<std::size_t>(correspondence_budget));
    }
    workspace.retained = std::move(workspace.states);
    workspace.converged.clear();
    workspace.converged_index.clear();
    workspace.converged_index.reserve(workspace.retained.size() * 2);
    workspace.successor_cache.clear();
    workspace.successor_cache.reserve(workspace.retained.size() * 4);
    workspace.successor_records.clear();
    workspace.successor_records.reserve(workspace.retained.size());
    int refinement_dp_evaluations = 0;
    int refinement_kabsch_evaluations = 0;
    int audited_round_count = 0;
    write_round_audit(0);
    if (round_audit_enabled) {
        audited_round_count = 1;
    }

    const auto accept_successor = [
        &workspace,
        &merge_state
    ](
        const ApproximateCorrespondenceState& source,
        ApproximateCorrespondenceState next
    ) {
        if (next.code == source.code) {
            merge_state(
                workspace.converged,
                workspace.converged_index,
                std::move(next)
            );
            return;
        }
        const auto terminal = workspace.converged_index.find(next.code);
        if (terminal != workspace.converged_index.end()) {
            ApproximateCorrespondenceState& state =
                workspace.converged[terminal->second];
            state.multiplicity += next.multiplicity;
            state.proposal_mass += next.proposal_mass;
            return;
        }
        merge_state(
            workspace.states,
            workspace.state_index,
            std::move(next)
        );
    };
    add_elapsed(refinement_bookkeeping_seconds, phase_started);

    for (int iteration = 0; iteration < refinement_iterations; ++iteration) {
        if (workspace.retained.empty()) {
            break;
        }
        phase_started = diagnostic_now();
        workspace.states.clear();
        workspace.states.reserve(workspace.retained.size());
        workspace.state_index.clear();
        if (!batch_refinement_quotient) {
            workspace.state_index.reserve(workspace.retained.size() * 2);
        }
        workspace.successor_records.clear();
        workspace.successor_records.reserve(workspace.retained.size());
        workspace.pending_state_indices.clear();
        workspace.pending_state_indices.reserve(workspace.retained.size());
        workspace.poses.clear();
        workspace.poses.reserve(workspace.retained.size());

        for (std::size_t source_index = 0;
             source_index < workspace.retained.size();
             ++source_index) {
            const ApproximateCorrespondenceState& source =
                workspace.retained[source_index];
            const auto cached = workspace.successor_cache.find(source.code);
            if (cached != workspace.successor_cache.end()) {
                ApproximateCorrespondenceState next = cached->second;
                next.multiplicity = source.multiplicity;
                next.proposal_mass = source.proposal_mass;
                if (batch_refinement_quotient) {
                    ApproximateSuccessorRecord record;
                    record.state = std::move(next);
                    record.source_code = source.code;
                    workspace.successor_records.push_back(std::move(record));
                } else {
                    accept_successor(source, std::move(next));
                }
                continue;
            }
            workspace.pending_state_indices.push_back(source_index);
            workspace.poses.push_back(source.pose);
        }
        add_elapsed(refinement_bookkeeping_seconds, phase_started);

        if (!workspace.poses.empty()) {
            phase_started = diagnostic_now();
            fixed_transform_dp_fast_chunked(
                query,
                target,
                query_length,
                target_length,
                workspace.poses,
                scale_data,
                min_matches,
                match_limit,
                workspace
            );
            if (diagnostics_enabled) {
                refinement_dp_evaluations += static_cast<int>(
                    workspace.poses.size()
                );
                refinement_dp_by_round[iteration] = static_cast<std::uint16_t>(
                    workspace.poses.size()
                );
            }
            add_elapsed(refinement_dp_seconds, phase_started);
        }
        if (defer_terminal_sse && !workspace.pending_state_indices.empty()) {
            phase_started = diagnostic_now();
            const std::size_t pending_count =
                workspace.pending_state_indices.size();
            workspace.pending_successor_order.resize(pending_count);
            std::iota(
                workspace.pending_successor_order.begin(),
                workspace.pending_successor_order.end(),
                std::size_t{0}
            );
            std::sort(
                workspace.pending_successor_order.begin(),
                workspace.pending_successor_order.end(),
                [&workspace](std::size_t first, std::size_t second) {
                    const std::uint64_t first_code =
                        workspace.fixed_results[first].code;
                    const std::uint64_t second_code =
                        workspace.fixed_results[second].code;
                    return first_code < second_code
                        || (first_code == second_code && first < second);
                }
            );
            workspace.pending_fit_indices.assign(pending_count, -1);
            workspace.fit_query_masks.clear();
            workspace.fit_target_masks.clear();
            workspace.fit_matched_lengths.clear();
            workspace.fit_query_masks.reserve(pending_count);
            workspace.fit_target_masks.reserve(pending_count);
            workspace.fit_matched_lengths.reserve(pending_count);

            std::size_t group_begin = 0;
            while (group_begin < pending_count) {
                const std::size_t first_pending =
                    workspace.pending_successor_order[group_begin];
                const std::uint64_t code =
                    workspace.fixed_results[first_pending].code;
                std::size_t group_end = group_begin + 1;
                std::size_t fixed_point_pending = pending_count;
                while (
                    group_end < pending_count
                    && workspace.fixed_results[
                        workspace.pending_successor_order[group_end]
                    ].code == code
                ) {
                    ++group_end;
                }
                for (std::size_t position = group_begin;
                     position < group_end;
                     ++position) {
                    const std::size_t pending =
                        workspace.pending_successor_order[position];
                    const ApproximateCorrespondenceState& source =
                        workspace.retained[
                            workspace.pending_state_indices[pending]
                        ];
                    if (source.code == code) {
                        fixed_point_pending = pending;
                        break;
                    }
                }

                int fit_index = -2;
                if (fixed_point_pending != pending_count) {
                    fit_index = -3 - static_cast<int>(fixed_point_pending);
                } else if (
                    workspace.converged_index.find(code)
                    == workspace.converged_index.end()
                ) {
                    fit_index = static_cast<int>(
                        workspace.fit_query_masks.size()
                    );
                    const FastFixedTransformResult& fixed =
                        workspace.fixed_results[first_pending];
                    workspace.fit_query_masks.push_back(fixed.query_mask);
                    workspace.fit_target_masks.push_back(fixed.target_mask);
                    workspace.fit_matched_lengths.push_back(
                        fixed.matched_length
                    );
                }
                for (std::size_t position = group_begin;
                     position < group_end;
                     ++position) {
                    workspace.pending_fit_indices[
                        workspace.pending_successor_order[position]
                    ] = fit_index;
                }
                group_begin = group_end;
            }
            add_elapsed(refinement_bookkeeping_seconds, phase_started);

            const int fit_count = static_cast<int>(
                workspace.fit_query_masks.size()
            );
            workspace.fit_poses.resize(static_cast<std::size_t>(fit_count));
            if (fit_count > 0) {
                phase_started = diagnostic_now();
                fit_correspondence_masks_pose_batch(
                    query,
                    target,
                    workspace.fit_query_masks.data(),
                    workspace.fit_target_masks.data(),
                    workspace.fit_matched_lengths.data(),
                    fit_count,
                    use_kabsch_lane_batch,
                    workspace.fit_poses.data()
                );
                add_elapsed(refinement_kabsch_seconds, phase_started);
                if (diagnostics_enabled) {
                    refinement_kabsch_evaluations += fit_count;
                    refinement_kabsch_by_round[iteration] =
                        static_cast<std::uint16_t>(fit_count);
                }
            }
        }
        for (std::size_t pending = 0;
             pending < workspace.pending_state_indices.size();
             ++pending) {
            const ApproximateCorrespondenceState& source = workspace.retained[
                workspace.pending_state_indices[pending]
            ];
            const FastFixedTransformResult& fixed =
                workspace.fixed_results[pending];
            FitResult fitted;
            if (defer_terminal_sse) {
                const int fit_index = workspace.pending_fit_indices[pending];
                if (fit_index >= 0) {
                    fitted.pose = workspace.fit_poses[
                        static_cast<std::size_t>(fit_index)
                    ];
                } else if (fit_index == -2) {
                    fitted.pose = workspace.converged[
                        workspace.converged_index.at(fixed.code)
                    ].pose;
                } else {
                    const std::size_t fixed_point_pending =
                        static_cast<std::size_t>(-fit_index - 3);
                    fitted.pose = workspace.retained[
                        workspace.pending_state_indices[fixed_point_pending]
                    ].pose;
                }
            } else {
                phase_started = diagnostic_now();
                fitted = fit_correspondence_masks(
                    query,
                    target,
                    fixed.query_mask,
                    fixed.target_mask,
                    fixed.matched_length,
                    true
                );
                add_elapsed(refinement_kabsch_seconds, phase_started);
                if (diagnostics_enabled) {
                    ++refinement_kabsch_evaluations;
                    ++refinement_kabsch_by_round[iteration];
                }
            }

            phase_started = diagnostic_now();
            ApproximateCorrespondenceState next;
            next.pose = fitted.pose;
            next.query_mask = fixed.query_mask;
            next.target_mask = fixed.target_mask;
            next.code = fixed.code;
            next.matched_length = fixed.matched_length;
            next.multiplicity = source.multiplicity;
            next.proposal_mass = source.proposal_mass;
            if (!defer_terminal_sse) {
                next.rmsd = std::sqrt(
                    static_cast<double>(fitted.sse) / fixed.matched_length
                );
                next.objective = next.rmsd / scale_data[fixed.matched_length];
            }
            ApproximateCorrespondenceState cached = next;
            cached.multiplicity = 0;
            cached.proposal_mass = 0.0;
            workspace.successor_cache.emplace(source.code, std::move(cached));
            if (batch_refinement_quotient) {
                ApproximateSuccessorRecord record;
                record.state = std::move(next);
                record.source_code = source.code;
                workspace.successor_records.push_back(std::move(record));
            } else {
                accept_successor(source, std::move(next));
            }
            add_elapsed(refinement_bookkeeping_seconds, phase_started);
        }

        phase_started = diagnostic_now();
        if (batch_refinement_quotient) {
            std::sort(
                workspace.successor_records.begin(),
                workspace.successor_records.end(),
                [](const ApproximateSuccessorRecord& first,
                   const ApproximateSuccessorRecord& second) {
                    return first.state.code < second.state.code;
                }
            );
            std::size_t first = 0;
            while (first < workspace.successor_records.size()) {
                const std::uint64_t code =
                    workspace.successor_records[first].state.code;
                ApproximateCorrespondenceState state = std::move(
                    workspace.successor_records[first].state
                );
                bool fixed_point =
                    workspace.successor_records[first].source_code == code;
                std::size_t next = first + 1;
                while (
                    next < workspace.successor_records.size()
                    && workspace.successor_records[next].state.code == code
                ) {
                    state.multiplicity +=
                        workspace.successor_records[next].state.multiplicity;
                    state.proposal_mass +=
                        workspace.successor_records[next].state.proposal_mass;
                    fixed_point = fixed_point || (
                        workspace.successor_records[next].source_code == code
                    );
                    ++next;
                }
                const auto terminal = workspace.converged_index.find(code);
                if (fixed_point || terminal != workspace.converged_index.end()) {
                    merge_state(
                        workspace.converged,
                        workspace.converged_index,
                        std::move(state)
                    );
                } else {
                    workspace.states.push_back(std::move(state));
                }
                first = next;
            }
        } else {
            // A state may have entered next_active before another source proved
            // that the same correspondence is a fixed point in this round.
            std::size_t write_index = 0;
            for (std::size_t read_index = 0;
                 read_index < workspace.states.size();
                 ++read_index) {
                ApproximateCorrespondenceState& state =
                    workspace.states[read_index];
                const auto terminal = workspace.converged_index.find(state.code);
                if (terminal == workspace.converged_index.end()) {
                    if (write_index != read_index) {
                        workspace.states[write_index] = std::move(state);
                    }
                    ++write_index;
                    continue;
                }
                ApproximateCorrespondenceState& fixed =
                    workspace.converged[terminal->second];
                fixed.multiplicity += state.multiplicity;
                fixed.proposal_mass += state.proposal_mass;
            }
            workspace.states.resize(write_index);
        }
        workspace.retained = std::move(workspace.states);
        add_elapsed(refinement_bookkeeping_seconds, phase_started);
        write_round_audit(iteration + 1);
        if (round_audit_enabled) {
            audited_round_count = iteration + 2;
        }
    }

    if (round_audit_enabled && audited_round_count > 0) {
        for (int round = audited_round_count;
             round <= refinement_iterations;
             ++round) {
            minimum_objective_code_by_round[round] =
                minimum_objective_code_by_round[audited_round_count - 1];
            reference_state_hit_by_round[round] =
                reference_state_hit_by_round[audited_round_count - 1];
        }
    }

    phase_started = diagnostic_now();
    const int converged_count = diagnostics_enabled
        ? static_cast<int>(workspace.converged.size())
        : 0;
    for (ApproximateCorrespondenceState& state : workspace.retained) {
        merge_state(
            workspace.converged,
            workspace.converged_index,
            std::move(state)
        );
    }
    workspace.retained = std::move(workspace.converged);
    add_elapsed(final_selection_seconds, phase_started);
    if (defer_terminal_sse) {
        phase_started = diagnostic_now();
        for (ApproximateCorrespondenceState& state : workspace.retained) {
            const Scalar sse = correspondence_sse_masks(
                query,
                target,
                state.query_mask,
                state.target_mask,
                state.matched_length,
                state.pose
            );
            state.rmsd = std::sqrt(
                static_cast<double>(sse) / state.matched_length
            );
            state.objective = state.rmsd / scale_data[state.matched_length];
        }
        add_elapsed(refinement_kabsch_seconds, phase_started);
    }
    phase_started = diagnostic_now();
    const auto best = std::min_element(
        workspace.retained.begin(),
        workspace.retained.end(),
        final_state_better
    );
    if (best == workspace.retained.end()) {
        throw std::runtime_error("no retained correspondence state");
    }
    add_elapsed(final_selection_seconds, phase_started);
    ApproximatePairOutput output;
    output.objective = best->objective;
    output.rmsd = best->rmsd;
    output.code = best->code;
    output.matched_length = best->matched_length;
    if (diagnostics_enabled) {
        output.raw_unique_count = raw_unique;
        output.evaluated_pose_count = static_cast<int>(
            workspace.candidates.size()
        );
        output.retained_correspondence_count = static_cast<int>(
            workspace.retained.size()
        );
        output.converged_correspondence_count = converged_count;
        output.refinement_dp_evaluations = refinement_dp_evaluations;
        output.refinement_kabsch_evaluations = refinement_kabsch_evaluations;
        output.pose_ranking_seconds = pose_ranking_seconds;
        output.first_dp_seconds = first_dp_seconds;
        output.raw_quotient_seconds = raw_quotient_seconds;
        output.raw_kabsch_seconds = raw_kabsch_seconds;
        output.refinement_bookkeeping_seconds = refinement_bookkeeping_seconds;
        output.refinement_dp_seconds = refinement_dp_seconds;
        output.refinement_kabsch_seconds = refinement_kabsch_seconds;
        output.final_selection_seconds = final_selection_seconds;
    }
    return output;
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
