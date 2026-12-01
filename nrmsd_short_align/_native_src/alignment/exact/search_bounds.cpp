#include "search.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

void ExactSearch::refresh_incumbent_sse_budget() {
    const float objective = best_.objective;
    const float scale = scales_[target_matches_];
    incumbent_sse_budget_ = objective * objective
        * static_cast<float>(target_matches_)
        * scale * scale;
}

float ExactSearch::incumbent_sse_budget(float objective_margin) const {
    if (objective_margin == 0.0F) {
        return incumbent_sse_budget_;
    }
    const float objective = best_.objective + objective_margin;
    const float scale = scales_[target_matches_];
    return objective * objective
        * static_cast<float>(target_matches_)
        * scale * scale;
}

double ExactSearch::screening_sse_budget() const {
    const double budget = static_cast<double>(incumbent_sse_budget());
    const double round_trip_guard
        = 256.0 * static_cast<double>(std::numeric_limits<float>::epsilon())
        * std::max(1.0, std::abs(budget));
    return budget + round_trip_guard;
}

float ExactSearch::tolerance(float scale) const {
    return 128.0F * std::numeric_limits<float>::epsilon()
        * std::max(1.0F, scale);
}

float ExactSearch::budget_delta(float base_sse_budget) const {
    if constexpr (!use_dynamic_rebasing_) {
        return 0.0F;
    }
    return stale_budget_delta(base_sse_budget);
}

float ExactSearch::stale_budget_delta(float base_sse_budget) const {
    return std::max(0.0F, base_sse_budget - incumbent_sse_budget());
}

float ExactSearch::rebased_threshold(
    float remaining_slack,
    int selected_count,
    float base_sse_budget
) const {
    return remaining_slack
        - static_cast<float>(selected_count) * budget_delta(base_sse_budget);
}

bool ExactSearch::better_alignment(const Alignment& candidate, const Alignment& incumbent) const {
    if (candidate.objective != incumbent.objective) {
        return candidate.objective < incumbent.objective;
    }
    if (candidate.correspondence.size() != incumbent.correspondence.size()) {
        return candidate.correspondence.size() > incumbent.correspondence.size();
    }
    return std::lexicographical_compare(
        candidate.correspondence.begin(),
        candidate.correspondence.end(),
        incumbent.correspondence.begin(),
        incumbent.correspondence.end()
    );
}

bool ExactSearch::prefix_lexicographically_less() const {
    for (int index = 0; index < target_matches_; ++index) {
        const auto& incumbent = best_.correspondence[static_cast<std::size_t>(index)];
        if (prefix_query_[index] != incumbent.first) {
            return prefix_query_[index] < incumbent.first;
        }
        if (prefix_target_[index] != incumbent.second) {
            return prefix_target_[index] < incumbent.second;
        }
    }
    return false;
}

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
