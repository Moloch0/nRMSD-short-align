#include "search.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

template <bool HasPending, bool HasSelected>
float ExactSearch::relaxation_kernel(
    const float* base_costs,
    const float* pending_costs,
    const float* selected_costs,
    int next_query,
    int next_target,
    int query_count,
    int target_count,
    int matches,
    float remaining_slack,
    int fixed_count,
    float base_sse_budget,
    float threshold_tolerance
) {
    const float infinity = std::numeric_limits<float>::infinity();
    const int columns = target_count + 1;
    float* previous = relaxation_previous_.data();
    float* current = relaxation_current_.data();
    const std::size_t remaining = static_cast<std::size_t>(matches);
    statistics_.relaxation_requested_planes_by_remaining[remaining]
        += static_cast<std::uint64_t>(matches);

    const auto unary = [=](std::size_t pair) {
        float value = base_costs[pair];
        if constexpr (HasPending) {
            value += pending_costs[pair];
        }
        if constexpr (HasSelected) {
            value += selected_costs[pair];
        }
        return value;
    };

    int maximum_i = query_count - (matches - 1);
    int maximum_j = target_count - (matches - 1);
    const std::uint64_t first_cells
        = static_cast<std::uint64_t>(maximum_i)
        * static_cast<std::uint64_t>(maximum_j);
    statistics_.relaxation_cells += first_cells;
    statistics_.relaxation_cells_by_remaining[remaining] += first_cells;
    ++statistics_.relaxation_executed_planes_by_remaining[remaining];
    std::fill_n(current, static_cast<std::size_t>(maximum_j + 1), infinity);
    for (int local_i = 1; local_i <= maximum_i; ++local_i) {
        float* current_row
            = current + static_cast<std::size_t>(local_i) * columns;
        const float* upper_row = current_row - columns;
        current_row[0] = infinity;
        const int query_index = next_query + local_i - 1;
        const std::size_t pair_begin = pair_index(query_index, next_target);
        for (int local_j = 1; local_j <= maximum_j; ++local_j) {
            const std::size_t pair = pair_begin
                + static_cast<std::size_t>(local_j - 1);
            float best = std::min(
                upper_row[local_j],
                current_row[local_j - 1]
            );
            best = std::min(best, unary(pair));
            const float plane_limit = rebased_threshold(
                remaining_slack,
                fixed_count + 1,
                base_sse_budget
            ) + threshold_tolerance;
            current_row[local_j] = best <= plane_limit ? best : infinity;
        }
    }
    float plane_best = current[
        static_cast<std::size_t>(maximum_i) * columns + maximum_j
    ];
    if (plane_best == infinity || matches == 1) {
        return plane_best;
    }
    std::swap(previous, current);

    for (int selected = 2; selected <= matches; ++selected) {
        const float plane_limit = rebased_threshold(
            remaining_slack,
            fixed_count + selected,
            base_sse_budget
        ) + threshold_tolerance;
        maximum_i = query_count - (matches - selected);
        maximum_j = target_count - (matches - selected);
        const std::uint64_t cells
            = static_cast<std::uint64_t>(maximum_i - selected + 1)
            * static_cast<std::uint64_t>(maximum_j - selected + 1);
        statistics_.relaxation_cells += cells;
        statistics_.relaxation_cells_by_remaining[remaining] += cells;
        ++statistics_.relaxation_executed_planes_by_remaining[remaining];

        float* sentinel_row = current
            + static_cast<std::size_t>(selected - 1) * columns;
        std::fill(
            sentinel_row + selected - 1,
            sentinel_row + maximum_j + 1,
            infinity
        );
        for (int local_i = selected; local_i <= maximum_i; ++local_i) {
            float* current_row
                = current + static_cast<std::size_t>(local_i) * columns;
            const float* upper_row = current_row - columns;
            const float* previous_diagonal_row = previous
                + static_cast<std::size_t>(local_i - 1) * columns;
            current_row[selected - 1] = infinity;
            const int query_index = next_query + local_i - 1;
            const std::size_t pair_begin
                = pair_index(query_index, next_target);
            for (int local_j = selected; local_j <= maximum_j; ++local_j) {
                const std::size_t pair = pair_begin
                    + static_cast<std::size_t>(local_j - 1);
                float best = std::min(
                    upper_row[local_j],
                    current_row[local_j - 1]
                );
                const float candidate
                    = previous_diagonal_row[local_j - 1] + unary(pair);
                best = std::min(best, candidate);
                current_row[local_j] = best <= plane_limit ? best : infinity;
            }
        }
        plane_best = current[
            static_cast<std::size_t>(maximum_i) * columns + maximum_j
        ];
        if (plane_best == infinity) {
            return plane_best;
        }
        std::swap(previous, current);
    }
    return plane_best;
}


template <bool HasPending, bool HasSelected>
float ExactSearch::gap_state_relaxation_kernel(
    const float* base_costs,
    const float* pending_costs,
    const float* selected_costs,
    int next_query,
    int next_target,
    int query_count,
    int target_count,
    int matches,
    float remaining_slack,
    int fixed_count,
    float base_sse_budget,
    float threshold_tolerance
) {
    const float infinity = std::numeric_limits<float>::infinity();
    const int query_gap = query_count - matches;
    const int target_gap = target_count - matches;
    const int columns = target_gap + 1;
    float* previous = relaxation_previous_.data();
    float* current = relaxation_current_.data();
    const std::size_t remaining = static_cast<std::size_t>(matches);
    statistics_.relaxation_requested_planes_by_remaining[remaining]
        += static_cast<std::uint64_t>(matches);

    const auto unary = [=](std::size_t pair) {
        float value = base_costs[pair];
        if constexpr (HasPending) {
            value += pending_costs[pair];
        }
        if constexpr (HasSelected) {
            value += selected_costs[pair];
        }
        return value;
    };

    const std::uint64_t cells
        = static_cast<std::uint64_t>(query_gap + 1)
        * static_cast<std::uint64_t>(target_gap + 1);
    for (int selected = 0; selected < matches; ++selected) {
        const float plane_limit = rebased_threshold(
            remaining_slack,
            fixed_count + selected + 1,
            base_sse_budget
        ) + threshold_tolerance;
        statistics_.relaxation_cells += cells;
        statistics_.relaxation_cells_by_remaining[remaining] += cells;
        ++statistics_.relaxation_executed_planes_by_remaining[remaining];
        for (int query_gap_used = 0;
             query_gap_used <= query_gap;
             ++query_gap_used) {
            for (int target_gap_used = 0;
                 target_gap_used <= target_gap;
                 ++target_gap_used) {
                const std::size_t state
                    = static_cast<std::size_t>(query_gap_used) * columns
                    + target_gap_used;
                float best = infinity;
                if (query_gap_used > 0) {
                    best = current[state - columns];
                }
                if (target_gap_used > 0) {
                    best = std::min(best, current[state - 1]);
                }
                const int query_index
                    = next_query + selected + query_gap_used;
                const int target_index
                    = next_target + selected + target_gap_used;
                const float candidate = unary(
                    pair_index(query_index, target_index)
                )
                    + (selected == 0 ? 0.0F : previous[state]);
                best = std::min(best, candidate);
                current[state] = best <= plane_limit ? best : infinity;
            }
        }
        const float plane_best = current[
            static_cast<std::size_t>(query_gap) * columns + target_gap
        ];
        if (plane_best == infinity || selected + 1 == matches) {
            return plane_best;
        }
        std::swap(previous, current);
    }
    return infinity;
}


template <bool HasPending, bool HasSelected>
float ExactSearch::selected_relaxation_kernel(
    const float* base_costs,
    const float* pending_costs,
    const float* selected_costs,
    int next_query,
    int next_target,
    int query_count,
    int target_count,
    int matches,
    float remaining_slack,
    int fixed_count,
    float base_sse_budget,
    float threshold_tolerance
) {
    if constexpr (use_gap_state_relaxation_) {
        return gap_state_relaxation_kernel<HasPending, HasSelected>(
            base_costs,
            pending_costs,
            selected_costs,
            next_query,
            next_target,
            query_count,
            target_count,
            matches,
            remaining_slack,
            fixed_count,
            base_sse_budget,
            threshold_tolerance
        );
    }
    return relaxation_kernel<HasPending, HasSelected>(
        base_costs,
        pending_costs,
        selected_costs,
        next_query,
        next_target,
        query_count,
        target_count,
        matches,
        remaining_slack,
        fixed_count,
        base_sse_budget,
        threshold_tolerance
    );
}

float ExactSearch::future_relaxation(
    int depth,
    int next_query,
    int next_target,
    int end_query,
    int end_target,
    int matches,
    float remaining_slack,
    float base_sse_budget
) {
    if (matches == 0) {
        return 0.0F;
    }
    const int query_count = end_query - next_query;
    const int target_count = end_target - next_target;
    if (query_count < matches || target_count < matches) {
        return std::numeric_limits<float>::infinity();
    }
    const float* candidate_costs = checkpoint_costs(depth);
    const float* pending_costs = pending_cost_row(depth);
    ++statistics_.relaxation_calls;
    ++statistics_.relaxation_calls_by_remaining[static_cast<std::size_t>(matches)];
    const float threshold_tolerance = tolerance(std::max({
        base_sse_budget,
        incumbent_sse_budget(),
        std::abs(remaining_slack),
    }));
    if (pending_costs == nullptr) {
        return selected_relaxation_kernel<false, false>(
            candidate_costs,
            nullptr,
            nullptr,
            next_query,
            next_target,
            query_count,
            target_count,
            matches,
            remaining_slack,
            depth,
            base_sse_budget,
            threshold_tolerance
        );
    }
    return selected_relaxation_kernel<true, false>(
        candidate_costs,
        pending_costs,
        nullptr,
        next_query,
        next_target,
        query_count,
        target_count,
        matches,
        remaining_slack,
        depth,
        base_sse_budget,
        threshold_tolerance
    );
}

bool ExactSearch::future_bound_prunes(
    int depth,
    int next_query,
    int next_target,
    int end_query,
    int end_target,
    float remaining_slack,
    float base_sse_budget
) {
    const float current_sse_budget = incumbent_sse_budget();
    const float final_threshold = rebased_threshold(
        remaining_slack,
        target_matches_,
        base_sse_budget
    );
    const float threshold_tolerance = tolerance(std::max({
        base_sse_budget,
        current_sse_budget,
        std::abs(remaining_slack),
    }));
    const float relaxed = future_relaxation(
        depth,
        next_query,
        next_target,
        end_query,
        end_target,
        target_matches_ - depth,
        remaining_slack,
        base_sse_budget
    );
    if (relaxed > final_threshold + threshold_tolerance) {
        ++statistics_.bound_prunes;
        ++statistics_.relaxation_prunes;
        ++statistics_.relaxation_prunes_by_remaining[
            static_cast<std::size_t>(target_matches_ - depth)
        ];
        return true;
    }
    return false;
}

bool ExactSearch::extend_and_future_bound_prunes_rectangle(
    int parent_depth,
    int child_depth,
    int selected_query,
    int selected_target,
    int next_query,
    int next_target,
    int end_query,
    int end_target,
    float remaining_slack,
    float base_sse_budget
) {
    const int matches = target_matches_ - child_depth;
    const int query_count = end_query - next_query;
    const int target_count = end_target - next_target;
    if (query_count < matches || target_count < matches) {
        return true;
    }
    ++statistics_.relaxation_calls;
    ++statistics_.relaxation_calls_by_remaining[
        static_cast<std::size_t>(matches)
    ];
    const float* parent = checkpoint_costs(parent_depth);
    const float* pending = pending_cost_row(parent_depth);
    const float* distortion = distortion_row(selected_query, selected_target);
    const float current_sse_budget = incumbent_sse_budget();
    const float final_threshold = rebased_threshold(
        remaining_slack,
        target_matches_,
        base_sse_budget
    );
    const float threshold_tolerance = tolerance(std::max({
        base_sse_budget,
        current_sse_budget,
        std::abs(remaining_slack),
    }));
    const float relaxed = pending == nullptr
        ? selected_relaxation_kernel<false, true>(
            parent,
            nullptr,
            distortion,
            next_query,
            next_target,
            query_count,
            target_count,
            matches,
            remaining_slack,
            child_depth,
            base_sse_budget,
            threshold_tolerance
        )
        : selected_relaxation_kernel<true, true>(
            parent,
            pending,
            distortion,
            next_query,
            next_target,
            query_count,
            target_count,
            matches,
            remaining_slack,
            child_depth,
            base_sse_budget,
            threshold_tolerance
        );
    if (relaxed > final_threshold + threshold_tolerance) {
        ++statistics_.bound_prunes;
        ++statistics_.relaxation_prunes;
        ++statistics_.relaxation_prunes_by_remaining[
            static_cast<std::size_t>(matches)
        ];
        return true;
    }
    if (pending == nullptr) {
        set_virtual_cost_state(
            parent_depth,
            child_depth,
            selected_query,
            selected_target
        );
    } else {
        extend_prefix_costs_rectangle(
            parent_depth,
            child_depth,
            selected_query,
            selected_target,
            next_query,
            next_target,
            end_query,
            end_target,
            matches
        );
    }
    return false;
}

bool ExactSearch::extend_and_future_bound_prunes(
    int parent_depth,
    int child_depth,
    int selected_query,
    int selected_target,
    int end_query,
    int end_target,
    float remaining_slack,
    float base_sse_budget
) {
    return extend_and_future_bound_prunes_rectangle(
        parent_depth,
        child_depth,
        selected_query,
        selected_target,
        selected_query + 1,
        selected_target + 1,
        end_query,
        end_target,
        remaining_slack,
        base_sse_budget
    );
}

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
