#include "spectral_internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

SupportPairMode parse_support_pair_mode(const std::string& mode) {
    if (mode == "equal_length") {
        return SupportPairMode::EqualLength;
    }
    if (mode == "cross_length") {
        return SupportPairMode::CrossLength;
    }
    if (mode == "all_lengths") {
        return SupportPairMode::AllLengths;
    }
    throw std::invalid_argument(
        "support_pair_mode must be equal_length, cross_length, or all_lengths"
    );
}

namespace {

bool support_pair_allowed(
    SupportPairMode mode,
    int query_length,
    int target_length
) {
    if (mode == SupportPairMode::EqualLength) {
        return query_length == target_length;
    }
    if (mode == SupportPairMode::CrossLength) {
        return query_length != target_length;
    }
    return true;
}

void index_support_tokens_by_length(
    int query_token_count,
    int target_token_count,
    const std::int16_t* query_length_data,
    const std::int16_t* target_length_data,
    SpectralApproxWorkspace& workspace
) {
    for (int length = 0; length <= 32; ++length) {
        workspace.query_tokens_by_length[length].clear();
        workspace.target_tokens_by_length[length].clear();
    }
    for (int token = 0; token < query_token_count; ++token) {
        workspace.query_tokens_by_length[query_length_data[token]].push_back(token);
    }
    for (int token = 0; token < target_token_count; ++token) {
        workspace.target_tokens_by_length[target_length_data[token]].push_back(token);
    }
}

}  // namespace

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
) {
    const bool cache_matches = workspace.support_pair_cache_valid
        && workspace.cached_query_token_count == query_token_count
        && workspace.cached_target_token_count == target_token_count
        && workspace.cached_query_max_length == query_maximum_length
        && workspace.cached_target_max_length == target_maximum_length
        && workspace.cached_support_pair_mode
            == static_cast<int>(support_pair_mode)
        && workspace.cached_use_band == use_band
        && workspace.cached_query_deletion_budget == query_deletion_budget
        && workspace.cached_target_deletion_budget == target_deletion_budget
        && std::equal(
            workspace.cached_query_token_starts.begin(),
            workspace.cached_query_token_starts.end(),
            query_start_data
        )
        && std::equal(
            workspace.cached_target_token_starts.begin(),
            workspace.cached_target_token_starts.end(),
            target_start_data
        )
        && std::equal(
            workspace.cached_query_token_lengths.begin(),
            workspace.cached_query_token_lengths.end(),
            query_length_data
        )
        && std::equal(
            workspace.cached_target_token_lengths.begin(),
            workspace.cached_target_token_lengths.end(),
            target_length_data
        );
    if (cache_matches) {
        return workspace.support_pairs;
    }

    workspace.cached_query_token_lengths.assign(
        query_length_data, query_length_data + query_token_count
    );
    workspace.cached_target_token_lengths.assign(
        target_length_data, target_length_data + target_token_count
    );
    workspace.cached_query_token_starts.assign(
        query_start_data, query_start_data + query_token_count
    );
    workspace.cached_target_token_starts.assign(
        target_start_data, target_start_data + target_token_count
    );
    workspace.cached_query_token_count = query_token_count;
    workspace.cached_target_token_count = target_token_count;
    workspace.cached_query_max_length = query_maximum_length;
    workspace.cached_target_max_length = target_maximum_length;
    workspace.cached_support_pair_mode = static_cast<int>(support_pair_mode);
    workspace.cached_use_band = use_band;
    workspace.cached_query_deletion_budget = query_deletion_budget;
    workspace.cached_target_deletion_budget = target_deletion_budget;
    workspace.support_pair_cache_valid = true;

    index_support_tokens_by_length(
        query_token_count,
        target_token_count,
        query_length_data,
        target_length_data,
        workspace
    );
    workspace.support_pairs.clear();
    workspace.support_pairs.reserve(
        static_cast<std::size_t>(query_token_count) * target_token_count
    );
    for (int query_length = 3;
         query_length <= query_maximum_length;
         ++query_length) {
        for (int target_length = 3;
             target_length <= target_maximum_length;
             ++target_length) {
            if (!support_pair_allowed(
                support_pair_mode, query_length, target_length
            )) {
                continue;
            }
            for (
                const int query_token
                : workspace.query_tokens_by_length[query_length]
            ) {
                for (
                    const int target_token
                    : workspace.target_tokens_by_length[target_length]
                ) {
                    const int query_start = query_start_data[query_token];
                    const int target_start = target_start_data[target_token];
                    const int start_difference = query_start - target_start;
                    if (use_band) {
                        const int minimum_difference = start_difference
                            - target_length + 1;
                        const int maximum_difference = start_difference
                            + query_length - 1;
                        if (
                            minimum_difference > query_deletion_budget
                            || maximum_difference < -target_deletion_budget
                        ) {
                            continue;
                        }
                    }
                    workspace.support_pairs.push_back({
                        query_token,
                        target_token,
                    });
                }
            }
        }
    }
    return workspace.support_pairs;
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
