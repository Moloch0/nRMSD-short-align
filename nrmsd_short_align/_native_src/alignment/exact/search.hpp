#pragma once

#include "internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

class ExactSearch {
public:
    using Candidate = ExactSearchCandidate;
    using Workspace = ExactSearchWorkspace;

    ExactSearch(
        const float* query,
        const float* target,
        int query_length,
        int target_length,
        const float* scales,
        int min_matches,
        Alignment incumbent,
        std::array<float, 9> secondary_rotation,
        Workspace& workspace,
        std::uint64_t max_nodes,
        double max_seconds
    );

    std::pair<Alignment, SearchStatistics> run();

private:
    static constexpr bool use_outside_in_search_ = true;
    static constexpr bool use_gap_state_relaxation_ = true;
    static constexpr bool use_dynamic_rebasing_ = false;

    std::size_t pair_index(int query, int target) const;
    static std::size_t distance_index(int first, int second, int length);
    void prepare_distances(
        const float* coordinates,
        int length,
        std::vector<float>& output
    );
    const float* distortion_row(int query, int target);
    double elapsed_seconds() const;
    bool budget_available();
    const float* prefix_costs(int depth) const;
    const float* checkpoint_costs(int depth) const;
    const float* pending_cost_row(int depth);
    void set_materialized_cost_state(int depth);
    void set_virtual_cost_state(
        int parent_depth,
        int child_depth,
        int selected_query,
        int selected_target
    );
    void extend_prefix_costs_rectangle(
        int parent_depth,
        int child_depth,
        int selected_query,
        int selected_target,
        int begin_query,
        int begin_target,
        int end_query,
        int end_target,
        int remaining
    );
    void extend_prefix_costs(
        int parent_depth,
        int child_depth,
        int selected_query,
        int selected_target,
        int end_query,
        int end_target,
        int remaining
    );
    void refresh_ordering_costs();
    void order_candidates(
        int depth,
        std::vector<Candidate>& candidates,
        const float* base_costs,
        const float* pending_costs
    );

    void refresh_incumbent_sse_budget();
    float incumbent_sse_budget(float objective_margin = 0.0F) const;
    double screening_sse_budget() const;
    float tolerance(float scale) const;
    float budget_delta(float base_sse_budget) const;
    float stale_budget_delta(float base_sse_budget) const;
    float rebased_threshold(
        float remaining_slack,
        int selected_count,
        float base_sse_budget
    ) const;

    template <bool HasPending, bool HasSelected>
    float relaxation_kernel(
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
    );
    template <bool HasPending, bool HasSelected>
    float gap_state_relaxation_kernel(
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
    );
    template <bool HasPending, bool HasSelected>
    float selected_relaxation_kernel(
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
    );

    bool better_alignment(const Alignment& candidate, const Alignment& incumbent) const;
    bool prefix_lexicographically_less() const;
    float future_relaxation(
        int depth,
        int next_query,
        int next_target,
        int end_query,
        int end_target,
        int matches,
        float remaining_slack,
        float base_sse_budget
    );
    bool future_bound_prunes(
        int depth,
        int next_query,
        int next_target,
        int end_query,
        int end_target,
        float remaining_slack,
        float base_sse_budget
    );
    bool extend_and_future_bound_prunes_rectangle(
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
    );
    bool extend_and_future_bound_prunes(
        int parent_depth,
        int child_depth,
        int selected_query,
        int selected_target,
        int end_query,
        int end_target,
        float remaining_slack,
        float base_sse_budget
    );

    void evaluate_leaf();
    void search_prefix(
        int depth,
        int next_query,
        int next_target,
        float remaining_slack,
        float base_sse_budget
    );
    void initialize_endpoint_state(
        int first_query,
        int first_target,
        int last_query,
        int last_target,
        float sse_budget
    );
    void search_anchored_endpoints();
    void search_anchored_prefix(
        int fixed_count,
        int next_query,
        int next_target,
        int last_query,
        int last_target,
        float remaining_slack,
        float base_sse_budget
    );
    void search_anchored_outside_in(
        int fixed_count,
        int left_query,
        int left_target,
        int right_query,
        int right_target,
        float remaining_slack,
        float base_sse_budget
    );

    const float* query_;
    const float* target_;
    int query_length_;
    int target_length_;
    int maximum_matches_;
    const float* scales_;
    int min_matches_;
    Alignment best_;
    std::array<float, 9> secondary_rotation_;
    std::uint64_t max_nodes_;
    double max_seconds_;
    std::chrono::steady_clock::time_point started_;
    std::size_t pair_count_;
    Workspace& workspace_;
    std::vector<float>& query_distances_;
    std::vector<float>& target_distances_;
    std::vector<float>& pairwise_distortion_;
    std::vector<std::uint8_t>& distortion_row_materialized_;
    std::vector<float>& prefix_candidate_costs_;
    std::vector<int>& cost_checkpoint_depth_;
    std::vector<int>& pending_cost_query_;
    std::vector<int>& pending_cost_target_;
    std::vector<float>& ordering_costs_;
    std::vector<std::uint32_t>& ordering_rank_;
    std::vector<std::size_t>& rank_to_pair_;
    std::vector<float>& relaxation_previous_;
    std::vector<float>& relaxation_current_;
    std::vector<std::vector<Candidate>>& candidate_buffers_;
    std::vector<std::vector<std::uint64_t>>& candidate_rank_bits_;
    std::vector<int>& prefix_query_;
    std::vector<int>& prefix_target_;
    std::vector<ScreeningMoments>& screening_states_;
    int target_matches_ = 0;
    float incumbent_sse_budget_ = std::numeric_limits<float>::infinity();
    SearchStatistics statistics_;
};

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
