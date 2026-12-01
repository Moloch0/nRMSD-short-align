#include "search.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

void ExactSearch::evaluate_leaf() {
    ++statistics_.leaves;
    const ScreeningMoments& moments
        = screening_states_[static_cast<std::size_t>(target_matches_)];
    if (
        target_matches_ > 7
        && davenport_threshold_prunes(
            moments,
            screening_sse_budget()
        )
    ) {
        return;
    }
    ++statistics_.leaf_refits;
    Alignment candidate = fit_prefix_correspondence(
        query_,
        target_,
        prefix_query_.data(),
        prefix_target_.data(),
        target_matches_,
        scales_
    );
    bool better = candidate.objective < best_.objective;
    if (candidate.objective == best_.objective) {
        if (target_matches_ > static_cast<int>(best_.correspondence.size())) {
            better = true;
        } else if (
            target_matches_ == static_cast<int>(best_.correspondence.size())
            && prefix_lexicographically_less()
        ) {
            better = true;
        }
    }
    if (better) {
        candidate.correspondence.resize(static_cast<std::size_t>(target_matches_));
        for (int index = 0; index < target_matches_; ++index) {
            candidate.correspondence[static_cast<std::size_t>(index)] = {
                prefix_query_[index],
                prefix_target_[index],
            };
        }
        best_ = std::move(candidate);
        refresh_incumbent_sse_budget();
        ++statistics_.incumbent_updates;
        refresh_ordering_costs();
    }
}

void ExactSearch::search_prefix(
    int depth,
    int next_query,
    int next_target,
    float remaining_slack,
    float base_sse_budget
) {
    if (!statistics_.complete || !budget_available()) {
        return;
    }
    ++statistics_.nodes;
    const float fixed_threshold = rebased_threshold(
        remaining_slack,
        depth,
        base_sse_budget
    );
    if (
        fixed_threshold < -tolerance(std::max({
            base_sse_budget,
            incumbent_sse_budget(),
            std::abs(remaining_slack),
        }))
    ) {
        ++statistics_.bound_prunes;
        ++statistics_.subset_prunes;
        return;
    }
    if (depth == target_matches_) {
        evaluate_leaf();
        return;
    }
    const int remaining_after_choice = target_matches_ - depth - 1;
    const int maximum_query = query_length_ - remaining_after_choice - 1;
    const int maximum_target = target_length_ - remaining_after_choice - 1;
    auto& candidates = candidate_buffers_[static_cast<std::size_t>(depth)];
    candidates.clear();
    const float* costs = checkpoint_costs(depth);
    const float* pending_costs = pending_cost_row(depth);
    const int child_remaining = target_matches_ - depth - 1;
    const float generation_sse_budget = incumbent_sse_budget();
    const float candidate_threshold = rebased_threshold(
        remaining_slack,
        depth + 1,
        base_sse_budget
    );
    std::uint64_t generated_candidates = 0;
    std::uint64_t generated_subset_prunes = 0;
    for (int i = next_query; i <= maximum_query; ++i) {
        for (int j = next_target; j <= maximum_target; ++j) {
            ++generated_candidates;
            const std::size_t pair = pair_index(i, j);
            const float increment = costs[pair]
                + (pending_costs == nullptr ? 0.0F : pending_costs[pair]);
            const float subset_margin = tolerance(std::max({
                generation_sse_budget,
                std::abs(remaining_slack),
                std::abs(increment),
            }));
            if (increment > candidate_threshold + subset_margin) {
                ++generated_subset_prunes;
                continue;
            }
            candidates.push_back(Candidate{
                i,
                j,
                ordering_rank_[pair],
                increment,
            });
        }
    }
    statistics_.candidates += generated_candidates;
    statistics_.candidate_visits_by_remaining[
        static_cast<std::size_t>(child_remaining)
    ] += generated_candidates;
    statistics_.bound_prunes += generated_subset_prunes;
    statistics_.subset_prunes += generated_subset_prunes;
    statistics_.subset_prunes_by_remaining[
        static_cast<std::size_t>(child_remaining)
    ] += generated_subset_prunes;
    ++statistics_.candidate_count_histogram[generated_candidates];
    order_candidates(depth, candidates, costs, pending_costs);
    for (const Candidate& candidate : candidates) {
        if (!statistics_.complete) {
            return;
        }
        prefix_query_[depth] = candidate.query;
        prefix_target_[depth] = candidate.target;
        const int child_query = candidate.query + 1;
        const int child_target = candidate.target + 1;
        const int child_depth = depth + 1;
        const float sse_budget = incumbent_sse_budget();
        const float subset_margin = tolerance(std::max({
            sse_budget,
            std::abs(remaining_slack),
            std::abs(candidate.increment),
        }));
        if (
            candidate.increment > candidate_threshold + subset_margin
        ) {
            ++statistics_.bound_prunes;
            ++statistics_.subset_prunes;
            ++statistics_.subset_prunes_by_remaining[
                static_cast<std::size_t>(child_remaining)
            ];
            continue;
        }
        const float child_slack = remaining_slack - candidate.increment;
        screening_states_[static_cast<std::size_t>(child_depth)]
            = screening_states_[static_cast<std::size_t>(depth)];
        append_screening_pair(
            screening_states_[static_cast<std::size_t>(child_depth)],
            query_ + candidate.query * 3,
            target_ + candidate.target * 3
        );
        const double conservative_sse_budget = screening_sse_budget();
        if (child_depth > 3 && child_remaining > 0) {
            ++statistics_.prefix_kabsch_calls;
            ++statistics_.prefix_kabsch_calls_by_remaining[
                static_cast<std::size_t>(child_remaining)
            ];
            bool ran_jacobi = false;
            bool skipped_by_rotation = false;
            bool skipped_by_secondary_rotation = false;
            bool pruned_by_algebraic_bound = false;
            bool used_second_sweep = false;
            const bool prunes = prefix_spectral_prunes(
                screening_states_[static_cast<std::size_t>(child_depth)],
                conservative_sse_budget,
                best_.pose.rotation,
                secondary_rotation_,
                ran_jacobi,
                skipped_by_rotation,
                skipped_by_secondary_rotation,
                pruned_by_algebraic_bound,
                used_second_sweep
            );
            statistics_.prefix_jacobi_calls += ran_jacobi;
            statistics_.prefix_rotation_skips += skipped_by_rotation;
            statistics_.prefix_second_rotation_skips
                += skipped_by_secondary_rotation;
            statistics_.prefix_algebraic_prunes += pruned_by_algebraic_bound;
            if (used_second_sweep) {
                ++statistics_.prefix_second_sweeps;
            }
            if (prunes) {
                if (pruned_by_algebraic_bound) {
                    // Accounted separately from the Jacobi sweep counters.
                } else if (used_second_sweep) {
                    ++statistics_.prefix_second_sweep_prunes;
                } else {
                    ++statistics_.prefix_first_sweep_prunes;
                }
                ++statistics_.bound_prunes;
                ++statistics_.prefix_kabsch_prunes;
                ++statistics_.prefix_kabsch_prunes_by_remaining[
                    static_cast<std::size_t>(child_remaining)
                ];
                continue;
            }
        }
        if (child_remaining > 0) {
            if (
                extend_and_future_bound_prunes(
                    depth,
                    child_depth,
                    candidate.query,
                    candidate.target,
                    query_length_,
                    target_length_,
                    child_slack,
                    base_sse_budget
                )
            ) {
                continue;
            }
        } else {
            if (!budget_available()) {
                return;
            }
            ++statistics_.nodes;
            evaluate_leaf();
            continue;
        }
        search_prefix(
            child_depth,
            child_query,
            child_target,
            child_slack,
            base_sse_budget
        );
    }
}

void ExactSearch::initialize_endpoint_state(
    int first_query,
    int first_target,
    int last_query,
    int last_target,
    float sse_budget
) {
    prefix_query_[0] = first_query;
    prefix_target_[0] = first_target;
    prefix_query_[static_cast<std::size_t>(target_matches_ - 1)] = last_query;
    prefix_target_[static_cast<std::size_t>(target_matches_ - 1)] = last_target;
    screening_states_[2] = ScreeningMoments{};
    append_screening_pair(
        screening_states_[2],
        query_ + first_query * 3,
        target_ + first_target * 3
    );
    append_screening_pair(
        screening_states_[2],
        query_ + last_query * 3,
        target_ + last_target * 3
    );
    float* costs = prefix_candidate_costs_.data() + 2 * pair_count_;
    const float* first_distortion = distortion_row(first_query, first_target);
    const float* last_distortion = distortion_row(last_query, last_target);
    for (int i = first_query + 1; i < last_query; ++i) {
        for (int j = first_target + 1; j < last_target; ++j) {
            const std::size_t pair = pair_index(i, j);
            costs[pair] = first_distortion[pair]
                + last_distortion[pair]
                - sse_budget;
        }
    }
    set_materialized_cost_state(2);
}

void ExactSearch::search_anchored_endpoints() {
    struct EndpointCandidate {
        int first_query = 0;
        int first_target = 0;
        int last_query = 0;
        int last_target = 0;
        float ordering_cost = 0.0F;
    };

    const int first_query_maximum = query_length_ - target_matches_;
    const int first_target_maximum = target_length_ - target_matches_;
    const std::size_t query_span_count = static_cast<std::size_t>(
        query_length_ - target_matches_ + 1
    );
    const std::size_t target_span_count = static_cast<std::size_t>(
        target_length_ - target_matches_ + 1
    );
    const std::size_t query_endpoint_count
        = query_span_count * (query_span_count + 1) / 2;
    const std::size_t target_endpoint_count
        = target_span_count * (target_span_count + 1) / 2;
    std::vector<EndpointCandidate> endpoints;
    endpoints.reserve(query_endpoint_count * target_endpoint_count);
    for (int first_query = 0; first_query <= first_query_maximum; ++first_query) {
        for (int first_target = 0; first_target <= first_target_maximum; ++first_target) {
            const int minimum_last_query = first_query + target_matches_ - 1;
            const int minimum_last_target = first_target + target_matches_ - 1;
            for (
                int last_query = minimum_last_query;
                last_query < query_length_;
                ++last_query
            ) {
                for (
                    int last_target = minimum_last_target;
                    last_target < target_length_;
                    ++last_target
                ) {
                    endpoints.push_back(EndpointCandidate{
                        first_query,
                        first_target,
                        last_query,
                        last_target,
                        ordering_costs_[pair_index(first_query, first_target)]
                            + ordering_costs_[pair_index(last_query, last_target)],
                    });
                }
            }
        }
    }
    if (
        query_length_ - target_matches_ <= 4
        && target_length_ - target_matches_ <= 4
    ) {
        std::sort(
            endpoints.begin(),
            endpoints.end(),
            [](const EndpointCandidate& left, const EndpointCandidate& right) {
                if (left.ordering_cost != right.ordering_cost) {
                    return left.ordering_cost < right.ordering_cost;
                }
                return std::tie(
                    left.first_query,
                    left.first_target,
                    left.last_query,
                    left.last_target
                ) < std::tie(
                    right.first_query,
                    right.first_target,
                    right.last_query,
                    right.last_target
                );
            }
        );
    }
    for (const EndpointCandidate& endpoint : endpoints) {
        if (!statistics_.complete || !budget_available()) {
            return;
        }
        ++statistics_.nodes;
        const float pairwise_sum
            = distortion_row(endpoint.first_query, endpoint.first_target)[
                pair_index(endpoint.last_query, endpoint.last_target)
            ];
        const float sse_budget = incumbent_sse_budget();
        const float subset_threshold = 2.0F * sse_budget;
        if (
            pairwise_sum
            > subset_threshold
                + tolerance(std::max(subset_threshold, pairwise_sum))
        ) {
            ++statistics_.bound_prunes;
            ++statistics_.subset_prunes;
            ++statistics_.subset_prunes_by_remaining[
                static_cast<std::size_t>(target_matches_ - 2)
            ];
            continue;
        }
        initialize_endpoint_state(
            endpoint.first_query,
            endpoint.first_target,
            endpoint.last_query,
            endpoint.last_target,
            sse_budget
        );
        const float remaining_slack = subset_threshold - pairwise_sum;
        if (
            future_bound_prunes(
                2,
                endpoint.first_query + 1,
                endpoint.first_target + 1,
                endpoint.last_query,
                endpoint.last_target,
                remaining_slack,
                sse_budget
            )
        ) {
            continue;
        }
        if constexpr (use_outside_in_search_) {
            search_anchored_outside_in(
                2,
                endpoint.first_query,
                endpoint.first_target,
                endpoint.last_query,
                endpoint.last_target,
                remaining_slack,
                sse_budget
            );
        } else {
            search_anchored_prefix(
                2,
                endpoint.first_query + 1,
                endpoint.first_target + 1,
                endpoint.last_query,
                endpoint.last_target,
                remaining_slack,
                sse_budget
            );
        }
    }
}

void ExactSearch::search_anchored_prefix(
    int fixed_count,
    int next_query,
    int next_target,
    int last_query,
    int last_target,
    float remaining_slack,
    float base_sse_budget
) {
    if (!statistics_.complete || !budget_available()) {
        return;
    }
    ++statistics_.nodes;
    const float fixed_threshold = rebased_threshold(
        remaining_slack,
        fixed_count,
        base_sse_budget
    );
    if (
        fixed_threshold < -tolerance(std::max({
            base_sse_budget,
            incumbent_sse_budget(),
            std::abs(remaining_slack),
        }))
    ) {
        ++statistics_.bound_prunes;
        ++statistics_.subset_prunes;
        return;
    }
    if (fixed_count == target_matches_) {
        evaluate_leaf();
        return;
    }
    const int remaining_after_choice = target_matches_ - fixed_count - 1;
    const int maximum_query = last_query - remaining_after_choice - 1;
    const int maximum_target = last_target - remaining_after_choice - 1;
    auto& candidates = candidate_buffers_[static_cast<std::size_t>(fixed_count)];
    candidates.clear();
    const float* costs = checkpoint_costs(fixed_count);
    const float* pending_costs = pending_cost_row(fixed_count);
    const int child_remaining = target_matches_ - fixed_count - 1;
    const float generation_sse_budget = incumbent_sse_budget();
    const float candidate_threshold = rebased_threshold(
        remaining_slack,
        fixed_count + 1,
        base_sse_budget
    );
    std::uint64_t generated_candidates = 0;
    std::uint64_t generated_subset_prunes = 0;
    for (int i = next_query; i <= maximum_query; ++i) {
        for (int j = next_target; j <= maximum_target; ++j) {
            ++generated_candidates;
            const std::size_t pair = pair_index(i, j);
            const float increment = costs[pair]
                + (pending_costs == nullptr ? 0.0F : pending_costs[pair]);
            const float subset_margin = tolerance(std::max({
                generation_sse_budget,
                std::abs(remaining_slack),
                std::abs(increment),
            }));
            if (increment > candidate_threshold + subset_margin) {
                ++generated_subset_prunes;
                continue;
            }
            candidates.push_back(Candidate{
                i,
                j,
                ordering_rank_[pair],
                increment,
            });
        }
    }
    statistics_.candidates += generated_candidates;
    statistics_.candidate_visits_by_remaining[
        static_cast<std::size_t>(child_remaining)
    ] += generated_candidates;
    statistics_.bound_prunes += generated_subset_prunes;
    statistics_.subset_prunes += generated_subset_prunes;
    statistics_.subset_prunes_by_remaining[
        static_cast<std::size_t>(child_remaining)
    ] += generated_subset_prunes;
    ++statistics_.candidate_count_histogram[generated_candidates];
    order_candidates(fixed_count, candidates, costs, pending_costs);
    for (const Candidate& candidate : candidates) {
        if (!statistics_.complete) {
            return;
        }
        const int write_index = fixed_count - 1;
        prefix_query_[static_cast<std::size_t>(write_index)] = candidate.query;
        prefix_target_[static_cast<std::size_t>(write_index)] = candidate.target;
        const int child_count = fixed_count + 1;
        const float sse_budget = incumbent_sse_budget();
        const float subset_margin = tolerance(std::max({
            sse_budget,
            std::abs(remaining_slack),
            std::abs(candidate.increment),
        }));
        if (
            candidate.increment > candidate_threshold + subset_margin
        ) {
            ++statistics_.bound_prunes;
            ++statistics_.subset_prunes;
            ++statistics_.subset_prunes_by_remaining[
                static_cast<std::size_t>(child_remaining)
            ];
            continue;
        }
        const float child_slack = remaining_slack - candidate.increment;
        screening_states_[static_cast<std::size_t>(child_count)]
            = screening_states_[static_cast<std::size_t>(fixed_count)];
        append_screening_pair(
            screening_states_[static_cast<std::size_t>(child_count)],
            query_ + candidate.query * 3,
            target_ + candidate.target * 3
        );
        const double conservative_sse_budget = screening_sse_budget();
        if (child_count > 3 && child_remaining > 0) {
            ++statistics_.prefix_kabsch_calls;
            ++statistics_.prefix_kabsch_calls_by_remaining[
                static_cast<std::size_t>(child_remaining)
            ];
            bool ran_jacobi = false;
            bool skipped_by_rotation = false;
            bool skipped_by_secondary_rotation = false;
            bool pruned_by_algebraic_bound = false;
            bool used_second_sweep = false;
            const bool prunes = prefix_spectral_prunes(
                screening_states_[static_cast<std::size_t>(child_count)],
                conservative_sse_budget,
                best_.pose.rotation,
                secondary_rotation_,
                ran_jacobi,
                skipped_by_rotation,
                skipped_by_secondary_rotation,
                pruned_by_algebraic_bound,
                used_second_sweep
            );
            statistics_.prefix_jacobi_calls += ran_jacobi;
            statistics_.prefix_rotation_skips += skipped_by_rotation;
            statistics_.prefix_second_rotation_skips
                += skipped_by_secondary_rotation;
            statistics_.prefix_algebraic_prunes += pruned_by_algebraic_bound;
            if (used_second_sweep) {
                ++statistics_.prefix_second_sweeps;
            }
            if (prunes) {
                if (pruned_by_algebraic_bound) {
                    // Accounted separately from the Jacobi sweep counters.
                } else if (used_second_sweep) {
                    ++statistics_.prefix_second_sweep_prunes;
                } else {
                    ++statistics_.prefix_first_sweep_prunes;
                }
                ++statistics_.bound_prunes;
                ++statistics_.prefix_kabsch_prunes;
                ++statistics_.prefix_kabsch_prunes_by_remaining[
                    static_cast<std::size_t>(child_remaining)
                ];
                continue;
            }
        }
        if (child_remaining > 0) {
            if (
                extend_and_future_bound_prunes(
                    fixed_count,
                    child_count,
                    candidate.query,
                    candidate.target,
                    last_query,
                    last_target,
                    child_slack,
                    base_sse_budget
                )
            ) {
                continue;
            }
        } else {
            if (!budget_available()) {
                return;
            }
            ++statistics_.nodes;
            evaluate_leaf();
            continue;
        }
        search_anchored_prefix(
            child_count,
            candidate.query + 1,
            candidate.target + 1,
            last_query,
            last_target,
            child_slack,
            base_sse_budget
        );
    }
}

void ExactSearch::search_anchored_outside_in(
    int fixed_count,
    int left_query,
    int left_target,
    int right_query,
    int right_target,
    float remaining_slack,
    float base_sse_budget
) {
    if (!statistics_.complete || !budget_available()) {
        return;
    }
    ++statistics_.nodes;
    const float fixed_threshold = rebased_threshold(
        remaining_slack,
        fixed_count,
        base_sse_budget
    );
    if (
        fixed_threshold < -tolerance(std::max({
            base_sse_budget,
            incumbent_sse_budget(),
            std::abs(remaining_slack),
        }))
    ) {
        ++statistics_.bound_prunes;
        ++statistics_.subset_prunes;
        return;
    }
    if (fixed_count == target_matches_) {
        evaluate_leaf();
        return;
    }

    const int fixed_interior = fixed_count - 2;
    const bool choose_left = (fixed_interior & 1) == 0;
    const int child_remaining = target_matches_ - fixed_count - 1;
    const int query_begin = choose_left
        ? left_query + 1
        : left_query + child_remaining + 1;
    const int query_end = choose_left
        ? right_query - child_remaining
        : right_query;
    const int target_begin = choose_left
        ? left_target + 1
        : left_target + child_remaining + 1;
    const int target_end = choose_left
        ? right_target - child_remaining
        : right_target;
    const int left_fixed = (fixed_interior + 1) / 2;
    const int right_fixed = fixed_interior / 2;

    auto& candidates = candidate_buffers_[static_cast<std::size_t>(fixed_count)];
    candidates.clear();
    const float* costs = checkpoint_costs(fixed_count);
    const float* pending_costs = pending_cost_row(fixed_count);
    const float generation_sse_budget = incumbent_sse_budget();
    const float candidate_threshold = rebased_threshold(
        remaining_slack,
        fixed_count + 1,
        base_sse_budget
    );
    std::uint64_t generated_candidates = 0;
    std::uint64_t generated_subset_prunes = 0;
    for (int i = query_begin; i < query_end; ++i) {
        for (int j = target_begin; j < target_end; ++j) {
            ++generated_candidates;
            const std::size_t pair = pair_index(i, j);
            const float increment = costs[pair]
                + (pending_costs == nullptr ? 0.0F : pending_costs[pair]);
            const float subset_margin = tolerance(std::max({
                generation_sse_budget,
                std::abs(remaining_slack),
                std::abs(increment),
            }));
            if (increment > candidate_threshold + subset_margin) {
                ++generated_subset_prunes;
                continue;
            }
            candidates.push_back(Candidate{
                i,
                j,
                ordering_rank_[pair],
                increment,
            });
        }
    }
    statistics_.candidates += generated_candidates;
    statistics_.candidate_visits_by_remaining[
        static_cast<std::size_t>(child_remaining)
    ] += generated_candidates;
    statistics_.bound_prunes += generated_subset_prunes;
    statistics_.subset_prunes += generated_subset_prunes;
    statistics_.subset_prunes_by_remaining[
        static_cast<std::size_t>(child_remaining)
    ] += generated_subset_prunes;
    ++statistics_.candidate_count_histogram[generated_candidates];
    order_candidates(fixed_count, candidates, costs, pending_costs);

    for (const Candidate& candidate : candidates) {
        if (!statistics_.complete) {
            return;
        }
        const int write_index = choose_left
            ? 1 + left_fixed
            : target_matches_ - 2 - right_fixed;
        prefix_query_[static_cast<std::size_t>(write_index)] = candidate.query;
        prefix_target_[static_cast<std::size_t>(write_index)] = candidate.target;

        const int child_count = fixed_count + 1;
        const float sse_budget = incumbent_sse_budget();
        const float subset_margin = tolerance(std::max({
            sse_budget,
            std::abs(remaining_slack),
            std::abs(candidate.increment),
        }));
        if (candidate.increment > candidate_threshold + subset_margin) {
            ++statistics_.bound_prunes;
            ++statistics_.subset_prunes;
            ++statistics_.subset_prunes_by_remaining[
                static_cast<std::size_t>(child_remaining)
            ];
            continue;
        }
        const float child_slack = remaining_slack - candidate.increment;
        screening_states_[static_cast<std::size_t>(child_count)]
            = screening_states_[static_cast<std::size_t>(fixed_count)];
        append_screening_pair(
            screening_states_[static_cast<std::size_t>(child_count)],
            query_ + candidate.query * 3,
            target_ + candidate.target * 3
        );

        const double conservative_sse_budget = screening_sse_budget();
        if (child_count > 3 && child_remaining > 0) {
            ++statistics_.prefix_kabsch_calls;
            ++statistics_.prefix_kabsch_calls_by_remaining[
                static_cast<std::size_t>(child_remaining)
            ];
            bool ran_jacobi = false;
            bool skipped_by_rotation = false;
            bool skipped_by_secondary_rotation = false;
            bool pruned_by_algebraic_bound = false;
            bool used_second_sweep = false;
            const bool prunes = prefix_spectral_prunes(
                screening_states_[static_cast<std::size_t>(child_count)],
                conservative_sse_budget,
                best_.pose.rotation,
                secondary_rotation_,
                ran_jacobi,
                skipped_by_rotation,
                skipped_by_secondary_rotation,
                pruned_by_algebraic_bound,
                used_second_sweep
            );
            statistics_.prefix_jacobi_calls += ran_jacobi;
            statistics_.prefix_rotation_skips += skipped_by_rotation;
            statistics_.prefix_second_rotation_skips
                += skipped_by_secondary_rotation;
            statistics_.prefix_algebraic_prunes += pruned_by_algebraic_bound;
            if (used_second_sweep) {
                ++statistics_.prefix_second_sweeps;
            }
            if (prunes) {
                if (pruned_by_algebraic_bound) {
                    // Accounted separately from the Jacobi sweep counters.
                } else if (used_second_sweep) {
                    ++statistics_.prefix_second_sweep_prunes;
                } else {
                    ++statistics_.prefix_first_sweep_prunes;
                }
                ++statistics_.bound_prunes;
                ++statistics_.prefix_kabsch_prunes;
                ++statistics_.prefix_kabsch_prunes_by_remaining[
                    static_cast<std::size_t>(child_remaining)
                ];
                continue;
            }
        }

        const int child_left_query = choose_left
            ? candidate.query
            : left_query;
        const int child_left_target = choose_left
            ? candidate.target
            : left_target;
        const int child_right_query = choose_left
            ? right_query
            : candidate.query;
        const int child_right_target = choose_left
            ? right_target
            : candidate.target;
        if (child_remaining > 0) {
            if (
                extend_and_future_bound_prunes_rectangle(
                    fixed_count,
                    child_count,
                    candidate.query,
                    candidate.target,
                    child_left_query + 1,
                    child_left_target + 1,
                    child_right_query,
                    child_right_target,
                    child_slack,
                    base_sse_budget
                )
            ) {
                continue;
            }
        } else {
            if (!budget_available()) {
                return;
            }
            ++statistics_.nodes;
            evaluate_leaf();
            continue;
        }
        search_anchored_outside_in(
            child_count,
            child_left_query,
            child_left_target,
            child_right_query,
            child_right_target,
            child_slack,
            base_sse_budget
        );
    }
}

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
