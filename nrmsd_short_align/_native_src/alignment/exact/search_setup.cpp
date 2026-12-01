#include "search.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {


void ExactSearchWorkspace::prepare(int query_length, int target_length) {
    const std::size_t pair_count
        = static_cast<std::size_t>(query_length) * target_length;
    const int maximum_matches = std::min(query_length, target_length);
    const std::size_t depth_count
        = static_cast<std::size_t>(maximum_matches + 1);
    query_distances.resize(
        static_cast<std::size_t>(query_length) * query_length
    );
    target_distances.resize(
        static_cast<std::size_t>(target_length) * target_length
    );
    pairwise_distortion.resize(pair_count * pair_count);
    distortion_row_materialized.resize(pair_count);
    std::fill(
        distortion_row_materialized.begin(),
        distortion_row_materialized.end(),
        std::uint8_t{0}
    );
    prefix_candidate_costs.resize(depth_count * pair_count);
    cost_checkpoint_depth.resize(depth_count);
    pending_cost_query.resize(depth_count);
    pending_cost_target.resize(depth_count);
    ordering_costs.resize(pair_count);
    ordering_rank.resize(pair_count);
    rank_to_pair.resize(pair_count);
    const std::size_t relaxation_size
        = static_cast<std::size_t>(query_length + 1) * (target_length + 1);
    relaxation_previous.resize(relaxation_size);
    relaxation_current.resize(relaxation_size);
    candidate_buffers.resize(depth_count);
    for (auto& candidates : candidate_buffers) {
        candidates.clear();
        candidates.reserve(pair_count);
    }
    const std::size_t rank_words = (pair_count + 63) / 64;
    candidate_rank_bits.resize(depth_count);
    for (auto& bits : candidate_rank_bits) {
        bits.resize(rank_words);
    }
    prefix_query.resize(static_cast<std::size_t>(maximum_matches));
    prefix_target.resize(static_cast<std::size_t>(maximum_matches));
    screening_states.resize(depth_count);
    std::fill(
        screening_states.begin(),
        screening_states.end(),
        ScreeningMoments{}
    );
}

ExactSearch::ExactSearch(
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
)
    : query_(query),
      target_(target),
      query_length_(query_length),
      target_length_(target_length),
      maximum_matches_(std::min(query_length, target_length)),
      scales_(scales),
      min_matches_(min_matches),
      best_(std::move(incumbent)),
      secondary_rotation_(secondary_rotation),
      max_nodes_(max_nodes),
      max_seconds_(max_seconds),
      started_(std::chrono::steady_clock::now()),
      pair_count_(static_cast<std::size_t>(query_length) * target_length),
      workspace_(workspace),
      query_distances_(workspace.query_distances),
      target_distances_(workspace.target_distances),
      pairwise_distortion_(workspace.pairwise_distortion),
      distortion_row_materialized_(workspace.distortion_row_materialized),
      prefix_candidate_costs_(workspace.prefix_candidate_costs),
      cost_checkpoint_depth_(workspace.cost_checkpoint_depth),
      pending_cost_query_(workspace.pending_cost_query),
      pending_cost_target_(workspace.pending_cost_target),
      ordering_costs_(workspace.ordering_costs),
      ordering_rank_(workspace.ordering_rank),
      rank_to_pair_(workspace.rank_to_pair),
      relaxation_previous_(workspace.relaxation_previous),
      relaxation_current_(workspace.relaxation_current),
      candidate_buffers_(workspace.candidate_buffers),
      candidate_rank_bits_(workspace.candidate_rank_bits),
      prefix_query_(workspace.prefix_query),
      prefix_target_(workspace.prefix_target),
      screening_states_(workspace.screening_states) {
    workspace_.prepare(query_length_, target_length_);
    prepare_distances(query_, query_length_, query_distances_);
    prepare_distances(target_, target_length_, target_distances_);
    refresh_ordering_costs();
    const std::size_t depth_count
        = static_cast<std::size_t>(maximum_matches_ + 1);
    statistics_.candidate_visits_by_remaining.resize(depth_count);
    statistics_.subset_prunes_by_remaining.resize(depth_count);
    statistics_.relaxation_calls_by_remaining.resize(depth_count);
    statistics_.relaxation_cells_by_remaining.resize(depth_count);
    statistics_.relaxation_prunes_by_remaining.resize(depth_count);
    statistics_.relaxation_requested_planes_by_remaining.resize(depth_count);
    statistics_.relaxation_executed_planes_by_remaining.resize(depth_count);
    statistics_.extend_cells_by_remaining.resize(depth_count);
    statistics_.prefix_kabsch_calls_by_remaining.resize(depth_count);
    statistics_.prefix_kabsch_prunes_by_remaining.resize(depth_count);
    statistics_.candidate_count_histogram.resize(pair_count_ + 1);
    statistics_.search_seconds_by_k.resize(depth_count);
    statistics_.setup_seconds = elapsed_seconds();
}

std::pair<Alignment, SearchStatistics> ExactSearch::run() {
    std::vector<int> lengths;
    lengths.reserve(
        static_cast<std::size_t>(maximum_matches_ - min_matches_ + 1)
    );
    const int preferred = static_cast<int>(best_.correspondence.size());
    for (int k = min_matches_; k <= maximum_matches_; ++k) {
        lengths.push_back(k);
    }
    std::sort(
        lengths.begin(),
        lengths.end(),
        [preferred](int left, int right) {
            const int left_distance = std::abs(left - preferred);
            const int right_distance = std::abs(right - preferred);
            return left_distance != right_distance
                ? left_distance < right_distance
                : left > right;
        }
    );
    for (const int target_length : lengths) {
        if (!statistics_.complete) {
            break;
        }
        target_matches_ = target_length;
        refresh_incumbent_sse_budget();
        const std::uint64_t query_span_count = static_cast<std::uint64_t>(
            query_length_ - target_matches_ + 1
        );
        const std::uint64_t target_span_count = static_cast<std::uint64_t>(
            target_length_ - target_matches_ + 1
        );
        const std::uint64_t query_endpoint_count
            = query_span_count * (query_span_count + 1) / 2;
        const std::uint64_t target_endpoint_count
            = target_span_count * (target_span_count + 1) / 2;
        const std::uint64_t endpoint_pair_count
            = query_endpoint_count * target_endpoint_count;
        const auto length_started = std::chrono::steady_clock::now();
        if (target_matches_ >= 2 && endpoint_pair_count <= 65536) {
            search_anchored_endpoints();
        } else {
            const float base_sse_budget = incumbent_sse_budget();
            std::fill_n(
                prefix_candidate_costs_.data(),
                pair_count_,
                -base_sse_budget
            );
            set_materialized_cost_state(0);
            search_prefix(0, 0, 0, 0.0F, base_sse_budget);
        }
        statistics_.search_seconds_by_k[static_cast<std::size_t>(target_length)]
            += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - length_started
            ).count();
    }
    statistics_.total_seconds = elapsed_seconds();
    statistics_.seconds = std::max(
        0.0,
        statistics_.total_seconds - statistics_.setup_seconds
    );
    return {best_, statistics_};
}


std::size_t ExactSearch::pair_index(int query, int target) const {
    return static_cast<std::size_t>(query) * target_length_ + target;
}

std::size_t ExactSearch::distance_index(int first, int second, int length) {
    return static_cast<std::size_t>(first) * length + second;
}

void ExactSearch::prepare_distances(
    const float* coordinates,
    int length,
    std::vector<float>& output
) {
    for (int i = 0; i < length; ++i) {
        output[distance_index(i, i, length)] = 0.0F;
        for (int j = i + 1; j < length; ++j) {
            float squared = 0.0F;
            for (int axis = 0; axis < 3; ++axis) {
                const float delta = coordinates[i * 3 + axis]
                    - coordinates[j * 3 + axis];
                squared += delta * delta;
            }
            const float distance = std::sqrt(squared);
            output[distance_index(i, j, length)] = distance;
            output[distance_index(j, i, length)] = distance;
        }
    }
}

const float* ExactSearch::distortion_row(int query, int target) {
    const std::size_t source_pair = pair_index(query, target);
    float* row = pairwise_distortion_.data() + source_pair * pair_count_;
    if (distortion_row_materialized_[source_pair]) {
        return row;
    }
    constexpr std::uint64_t lazy_row_limit = 16;
    if (statistics_.distortion_rows_materialized >= lazy_row_limit) {
        for (int query_a = 0; query_a < query_length_; ++query_a) {
            for (int target_a = 0; target_a < target_length_; ++target_a) {
                const std::size_t pair_a = pair_index(query_a, target_a);
                if (distortion_row_materialized_[pair_a]) {
                    continue;
                }
                float* pending_row
                    = pairwise_distortion_.data() + pair_a * pair_count_;
                for (int query_b = 0; query_b < query_length_; ++query_b) {
                    const float query_distance = query_distances_[
                        distance_index(query_a, query_b, query_length_)
                    ];
                    for (int target_b = 0; target_b < target_length_; ++target_b) {
                        const float delta = query_distance
                            - target_distances_[distance_index(
                                target_a, target_b, target_length_
                            )];
                        pending_row[pair_index(query_b, target_b)]
                            = delta * delta;
                    }
                }
                distortion_row_materialized_[pair_a] = 1;
                ++statistics_.distortion_rows_materialized;
            }
        }
        ++statistics_.distortion_full_materializations;
        return row;
    }
    for (int query_b = 0; query_b < query_length_; ++query_b) {
        const float query_distance
            = query_distances_[distance_index(query, query_b, query_length_)];
        for (int target_b = 0; target_b < target_length_; ++target_b) {
            const float delta = query_distance
                - target_distances_[distance_index(
                    target, target_b, target_length_
                )];
            row[pair_index(query_b, target_b)] = delta * delta;
        }
    }
    distortion_row_materialized_[source_pair] = 1;
    ++statistics_.distortion_rows_materialized;
    return row;
}

double ExactSearch::elapsed_seconds() const {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started_
    ).count();
}

bool ExactSearch::budget_available() {
    if (max_nodes_ != 0 && statistics_.nodes >= max_nodes_) {
        statistics_.complete = false;
        return false;
    }
    if (
        max_seconds_ > 0.0
        && (statistics_.nodes & 1023U) == 0U
        && elapsed_seconds() >= max_seconds_
    ) {
        statistics_.complete = false;
        return false;
    }
    return true;
}

const float* ExactSearch::prefix_costs(int depth) const {
    return prefix_candidate_costs_.data()
        + static_cast<std::size_t>(depth) * pair_count_;
}

const float* ExactSearch::checkpoint_costs(int depth) const {
    return prefix_costs(
        cost_checkpoint_depth_[static_cast<std::size_t>(depth)]
    );
}

const float* ExactSearch::pending_cost_row(int depth) {
    const int query = pending_cost_query_[static_cast<std::size_t>(depth)];
    if (query < 0) {
        return nullptr;
    }
    return distortion_row(
        query,
        pending_cost_target_[static_cast<std::size_t>(depth)]
    );
}


void ExactSearch::set_materialized_cost_state(int depth) {
    cost_checkpoint_depth_[static_cast<std::size_t>(depth)] = depth;
    pending_cost_query_[static_cast<std::size_t>(depth)] = -1;
    pending_cost_target_[static_cast<std::size_t>(depth)] = -1;
}

void ExactSearch::set_virtual_cost_state(
    int parent_depth,
    int child_depth,
    int selected_query,
    int selected_target
) {
    cost_checkpoint_depth_[static_cast<std::size_t>(child_depth)]
        = cost_checkpoint_depth_[static_cast<std::size_t>(parent_depth)];
    pending_cost_query_[static_cast<std::size_t>(child_depth)]
        = selected_query;
    pending_cost_target_[static_cast<std::size_t>(child_depth)]
        = selected_target;
}

void ExactSearch::extend_prefix_costs_rectangle(
    int parent_depth,
    int child_depth,
    int selected_query,
    int selected_target,
    int begin_query,
    int begin_target,
    int end_query,
    int end_target,
    int remaining
) {
    const float* parent = checkpoint_costs(parent_depth);
    const float* pending = pending_cost_row(parent_depth);
    float* child = prefix_candidate_costs_.data()
        + static_cast<std::size_t>(child_depth) * pair_count_;
    const float* distortion = distortion_row(selected_query, selected_target);
    const std::uint64_t cells = static_cast<std::uint64_t>(
        std::max(0, end_query - begin_query)
    ) * static_cast<std::uint64_t>(
        std::max(0, end_target - begin_target)
    );
    statistics_.extend_cells += cells;
    statistics_.extend_cells_by_remaining[
        static_cast<std::size_t>(remaining)
    ] += cells;
    for (int future_query = begin_query; future_query < end_query; ++future_query) {
        for (int future_target = begin_target; future_target < end_target; ++future_target) {
            const std::size_t pair = pair_index(future_query, future_target);
            child[pair] = parent[pair] + pending[pair] + distortion[pair];
        }
    }
    set_materialized_cost_state(child_depth);
}

void ExactSearch::extend_prefix_costs(
    int parent_depth,
    int child_depth,
    int selected_query,
    int selected_target,
    int end_query,
    int end_target,
    int remaining
) {
    extend_prefix_costs_rectangle(
        parent_depth,
        child_depth,
        selected_query,
        selected_target,
        selected_query + 1,
        selected_target + 1,
        end_query,
        end_target,
        remaining
    );
}

void ExactSearch::refresh_ordering_costs() {
    for (int i = 0; i < query_length_; ++i) {
        const float* x = query_ + i * 3;
        std::array<float, 3> aligned{};
        for (int axis = 0; axis < 3; ++axis) {
            aligned[axis] = x[0] * best_.pose.rotation[axis]
                + x[1] * best_.pose.rotation[3 + axis]
                + x[2] * best_.pose.rotation[6 + axis]
                + best_.pose.translation[axis];
        }
        for (int j = 0; j < target_length_; ++j) {
            const float* y = target_ + j * 3;
            float squared = 0.0F;
            for (int axis = 0; axis < 3; ++axis) {
                const float residual = aligned[axis] - y[axis];
                squared += residual * residual;
            }
            ordering_costs_[pair_index(i, j)] = squared;
        }
    }
    std::iota(rank_to_pair_.begin(), rank_to_pair_.end(), std::size_t{0});
    std::sort(
        rank_to_pair_.begin(),
        rank_to_pair_.end(),
        [this](std::size_t left, std::size_t right) {
            if (ordering_costs_[left] != ordering_costs_[right]) {
                return ordering_costs_[left] < ordering_costs_[right];
            }
            const int left_query = static_cast<int>(left / target_length_);
            const int left_target = static_cast<int>(left % target_length_);
            const int right_query = static_cast<int>(right / target_length_);
            const int right_target = static_cast<int>(right % target_length_);
            const int left_offset = std::abs(left_query - left_target);
            const int right_offset = std::abs(right_query - right_target);
            if (left_offset != right_offset) {
                return left_offset < right_offset;
            }
            return left != right ? left < right : false;
        }
    );
    for (std::size_t rank = 0; rank < rank_to_pair_.size(); ++rank) {
        ordering_rank_[rank_to_pair_[rank]] = static_cast<std::uint32_t>(rank);
    }
}

void ExactSearch::order_candidates(
    int depth,
    std::vector<Candidate>& candidates,
    const float* base_costs,
    const float* pending_costs
) {
    if (candidates.size() <= 1) {
        ++statistics_.ordering_trivial;
        return;
    }
    if (candidates.size() <= 8) {
        ++statistics_.ordering_insertion;
        for (std::size_t index = 1; index < candidates.size(); ++index) {
            Candidate value = candidates[index];
            std::size_t position = index;
            while (
                position > 0
                && value.ordering_rank < candidates[position - 1].ordering_rank
            ) {
                candidates[position] = candidates[position - 1];
                --position;
            }
            candidates[position] = value;
        }
        return;
    }
    ++statistics_.ordering_bitset;
    auto& bits = candidate_rank_bits_[static_cast<std::size_t>(depth)];
    std::fill(bits.begin(), bits.end(), std::uint64_t{0});
    for (const Candidate& candidate : candidates) {
        const std::size_t rank = candidate.ordering_rank;
        bits[rank >> 6] |= std::uint64_t{1} << (rank & 63);
    }
    candidates.clear();
    for (std::size_t word_index = 0; word_index < bits.size(); ++word_index) {
        std::uint64_t word = bits[word_index];
        while (word != 0) {
            const unsigned offset = static_cast<unsigned>(__builtin_ctzll(word));
            const std::size_t rank = (word_index << 6) + offset;
            const std::size_t pair = rank_to_pair_[rank];
            candidates.push_back(Candidate{
                static_cast<int>(pair / target_length_),
                static_cast<int>(pair % target_length_),
                static_cast<std::uint32_t>(rank),
                base_costs[pair]
                    + (pending_costs == nullptr ? 0.0F : pending_costs[pair]),
            });
            word &= word - 1;
        }
    }
}

std::pair<Alignment, SearchStatistics> run_exact_search(
    const float* query,
    const float* target,
    int query_length,
    int target_length,
    const float* scales,
    int min_matches,
    Alignment incumbent,
    std::array<float, 9> secondary_rotation,
    ExactSearchWorkspace& workspace,
    std::uint64_t max_nodes,
    double max_seconds
) {
    ExactSearch search(
        query,
        target,
        query_length,
        target_length,
        scales,
        min_matches,
        std::move(incumbent),
        secondary_rotation,
        workspace,
        max_nodes,
        max_seconds
    );
    return search.run();
}

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
