#include "internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

FastFixedTransformResult fixed_transform_dp_fast_workspace(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Pose& pose,
    const Scalar* scales,
    int min_matches,
    int match_limit,
    FastDPWorkspace& workspace
) {
    workspace.costs.resize(
        static_cast<std::size_t>(query_length) * target_length
    );
    for (int i = 0; i < query_length; ++i) {
        const Scalar* x = query + i * 3;
        const Scalar aligned_x = x[0] * pose.rotation[0]
            + x[1] * pose.rotation[3] + x[2] * pose.rotation[6]
            + pose.translation[0];
        const Scalar aligned_y = x[0] * pose.rotation[1]
            + x[1] * pose.rotation[4] + x[2] * pose.rotation[7]
            + pose.translation[1];
        const Scalar aligned_z = x[0] * pose.rotation[2]
            + x[1] * pose.rotation[5] + x[2] * pose.rotation[8]
            + pose.translation[2];
        for (int j = 0; j < target_length; ++j) {
            const Scalar* y = target + j * 3;
            const Scalar dx = aligned_x - y[0];
            const Scalar dy = aligned_y - y[1];
            const Scalar dz = aligned_z - y[2];
            workspace.costs[
                static_cast<std::size_t>(i) * target_length + j
            ] = dx * dx + dy * dy + dz * dz;
        }
    }
    const int rows = query_length + 1;
    const int columns = target_length + 1;
    const std::size_t plane_size = static_cast<std::size_t>(rows) * columns;
    const Scalar infinity = std::numeric_limits<Scalar>::infinity();
    workspace.previous.assign(plane_size, 0.0F);
    workspace.current.resize(plane_size);
    workspace.previous_query_mask.assign(plane_size, 0U);
    workspace.previous_target_mask.assign(plane_size, 0U);
    workspace.current_query_mask.resize(plane_size);
    workspace.current_target_mask.resize(plane_size);
    int best_length = -1;
    double best_objective = std::numeric_limits<double>::infinity();
    Scalar best_sse = infinity;
    std::uint32_t best_query_mask = 0;
    std::uint32_t best_target_mask = 0;
    for (int matched_length = 1; matched_length <= match_limit; ++matched_length) {
        std::fill(workspace.current.begin(), workspace.current.end(), infinity);
        const int future_matches = std::max(min_matches - matched_length, 0);
        const int maximum_i = query_length - future_matches;
        const int maximum_j = target_length - future_matches;
        for (int i = matched_length; i <= maximum_i; ++i) {
            for (int j = matched_length; j <= maximum_j; ++j) {
                const std::size_t index =
                    static_cast<std::size_t>(i) * columns + j;
                Scalar best = workspace.current[index - columns];
                std::uint32_t query_mask =
                    workspace.current_query_mask[index - columns];
                std::uint32_t target_mask =
                    workspace.current_target_mask[index - columns];
                if (workspace.current[index - 1] < best) {
                    best = workspace.current[index - 1];
                    query_mask = workspace.current_query_mask[index - 1];
                    target_mask = workspace.current_target_mask[index - 1];
                }
                const std::size_t predecessor_index = index - columns - 1;
                const Scalar predecessor = workspace.previous[predecessor_index];
                if (std::isfinite(predecessor)) {
                    const Scalar candidate = predecessor
                        + workspace.costs[
                            static_cast<std::size_t>(i - 1) * target_length + j - 1
                        ];
                    if (candidate <= best) {
                        best = candidate;
                        query_mask =
                            workspace.previous_query_mask[predecessor_index]
                            | (std::uint32_t{1} << (i - 1));
                        target_mask =
                            workspace.previous_target_mask[predecessor_index]
                            | (std::uint32_t{1} << (j - 1));
                    }
                }
                workspace.current[index] = best;
                workspace.current_query_mask[index] = query_mask;
                workspace.current_target_mask[index] = target_mask;
            }
        }
        if (matched_length >= min_matches) {
            const std::size_t terminal_index = plane_size - 1;
            const Scalar terminal = workspace.current[terminal_index];
            const double objective =
                std::sqrt(static_cast<double>(terminal) / matched_length)
                / scales[matched_length];
            if (
                objective < best_objective
                || (objective == best_objective && matched_length > best_length)
            ) {
                best_length = matched_length;
                best_objective = objective;
                best_sse = terminal;
                best_query_mask =
                    workspace.current_query_mask[terminal_index];
                best_target_mask =
                    workspace.current_target_mask[terminal_index];
            }
        }
        workspace.previous.swap(workspace.current);
        workspace.previous_query_mask.swap(workspace.current_query_mask);
        workspace.previous_target_mask.swap(workspace.current_target_mask);
    }
    if (best_length < 0) {
        throw std::runtime_error("fast DP produced no legal terminal");
    }
    FastFixedTransformResult result;
    result.fixed_sse = best_sse;
    result.query_mask = best_query_mask;
    result.target_mask = best_target_mask;
    result.matched_length = best_length;
    const std::uint32_t query_full = query_length == 32
        ? std::numeric_limits<std::uint32_t>::max()
        : (std::uint32_t{1} << query_length) - 1;
    const std::uint32_t target_full = target_length == 32
        ? std::numeric_limits<std::uint32_t>::max()
        : (std::uint32_t{1} << target_length) - 1;
    result.code = static_cast<std::uint64_t>(query_full ^ best_query_mask)
        | (static_cast<std::uint64_t>(target_full ^ best_target_mask) << 32);
    return result;
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target_clones("avx2,fma", "default")))
#endif
void fixed_transform_dp_fast_batch_workspace(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Pose* poses,
    int pose_count,
    const Scalar* scales,
    int min_matches,
    int match_limit,
    FastBatchedDPWorkspace& workspace,
    FastFixedTransformResult* results
) {
    if (pose_count <= 0) {
        return;
    }
    if (
        query_length > 32
        || target_length > 32
        || min_matches <= 0
        || match_limit < min_matches
        || match_limit > std::min(query_length, target_length)
    ) {
        throw std::invalid_argument("invalid fast batched DP dimensions");
    }

    const std::size_t lanes = static_cast<std::size_t>(pose_count);
    workspace.aligned.resize(
        static_cast<std::size_t>(query_length) * 3 * lanes
    );
    for (int i = 0; i < query_length; ++i) {
        const Scalar* point = query + i * 3;
        for (int axis = 0; axis < 3; ++axis) {
            Scalar* aligned = workspace.aligned.data()
                + (static_cast<std::size_t>(i) * 3 + axis) * lanes;
#pragma omp simd
            for (int pose_index = 0; pose_index < pose_count; ++pose_index) {
                const Pose& pose = poses[static_cast<std::size_t>(pose_index)];
                aligned[pose_index] = point[0] * pose.rotation[axis]
                    + point[1] * pose.rotation[3 + axis]
                    + point[2] * pose.rotation[6 + axis]
                    + pose.translation[axis];
            }
        }
    }

    const int query_deletions = query_length - min_matches;
    const int target_deletions = target_length - min_matches;
    workspace.costs.resize(
        static_cast<std::size_t>(query_length) * target_length * lanes
    );
    for (int i = 0; i < query_length; ++i) {
        const Scalar* aligned = workspace.aligned.data()
            + static_cast<std::size_t>(i) * 3 * lanes;
        const int first_target = std::max(0, i - query_deletions);
        const int target_end = std::min(
            target_length,
            i + target_deletions + 1
        );
        for (int j = first_target; j < target_end; ++j) {
            const Scalar* point = target + j * 3;
            Scalar* costs = workspace.costs.data()
                + (
                    static_cast<std::size_t>(i) * target_length + j
                ) * lanes;
#pragma omp simd
            for (int pose_index = 0; pose_index < pose_count; ++pose_index) {
                const Scalar dx = aligned[pose_index] - point[0];
                const Scalar dy = aligned[lanes + pose_index] - point[1];
                const Scalar dz = aligned[2 * lanes + pose_index] - point[2];
                costs[pose_index] = dx * dx + dy * dy + dz * dz;
            }
        }
    }

    // A state is indexed by (matched_length, deleted_query, deleted_target).
    // This is the same recurrence as the full (i, j) lattice, with
    // i = matched_length + deleted_query and likewise for j.
    const int deletion_columns = target_deletions + 1;
    const std::size_t compact_plane = static_cast<std::size_t>(
        query_deletions + 1
    ) * deletion_columns;
    const std::size_t plane_values = compact_plane * lanes;
    const Scalar infinity = std::numeric_limits<Scalar>::infinity();

    workspace.previous.assign(plane_values, 0.0F);
    workspace.current.resize(plane_values);
    workspace.choices.resize(
        static_cast<std::size_t>(match_limit + 1)
        * compact_plane
        * lanes
    );
    workspace.best_length.assign(pose_count, -1);
    workspace.best_objective.assign(
        pose_count, std::numeric_limits<double>::infinity()
    );
    workspace.best_sse.assign(pose_count, infinity);

    constexpr std::uint8_t delete_query_choice = 0;
    constexpr std::uint8_t delete_target_choice = 1;
    constexpr std::uint8_t match_choice = 2;

    for (int matched_length = 1;
         matched_length <= match_limit;
         ++matched_length) {
        const int maximum_query_deletions =
            query_length - std::max(min_matches, matched_length);
        const int maximum_target_deletions =
            target_length - std::max(min_matches, matched_length);
        for (int deleted_query = 0;
             deleted_query <= maximum_query_deletions;
             ++deleted_query) {
            for (int deleted_target = 0;
                 deleted_target <= maximum_target_deletions;
                 ++deleted_target) {
                const std::size_t state = (
                    static_cast<std::size_t>(deleted_query)
                        * deletion_columns
                    + deleted_target
                ) * lanes;
                Scalar* destination = workspace.current.data() + state;
                std::uint8_t* destination_choice = workspace.choices.data()
                    + (
                        static_cast<std::size_t>(matched_length)
                            * compact_plane
                        + static_cast<std::size_t>(deleted_query)
                            * deletion_columns
                        + deleted_target
                    ) * lanes;
                const Scalar* deleted_query_cost = deleted_query > 0
                    ? workspace.current.data()
                        + state
                        - static_cast<std::size_t>(deletion_columns) * lanes
                    : nullptr;
                const Scalar* deleted_target_cost = deleted_target > 0
                    ? workspace.current.data() + state - lanes
                    : nullptr;
                const Scalar* predecessor = workspace.previous.data() + state;
                const int query_index =
                    matched_length + deleted_query - 1;
                const int target_index =
                    matched_length + deleted_target - 1;
                const Scalar* match_cost = workspace.costs.data()
                    + (
                        static_cast<std::size_t>(query_index) * target_length
                        + target_index
                    ) * lanes;
                if (deleted_query_cost == nullptr) {
                    if (deleted_target_cost == nullptr) {
#pragma omp simd
                        for (int pose_index = 0;
                             pose_index < pose_count;
                             ++pose_index) {
                            destination[pose_index] = predecessor[pose_index]
                                + match_cost[pose_index];
                            destination_choice[pose_index] = match_choice;
                        }
                    } else {
#pragma omp simd
                        for (int pose_index = 0;
                             pose_index < pose_count;
                             ++pose_index) {
                            const Scalar candidate = predecessor[pose_index]
                                + match_cost[pose_index];
                            const bool take_match = candidate
                                <= deleted_target_cost[pose_index];
                            destination[pose_index] = take_match
                                ? candidate
                                : deleted_target_cost[pose_index];
                            destination_choice[pose_index] = take_match
                                ? match_choice
                                : delete_target_choice;
                        }
                    }
                } else if (deleted_target_cost == nullptr) {
#pragma omp simd
                    for (int pose_index = 0;
                         pose_index < pose_count;
                         ++pose_index) {
                        const Scalar candidate = predecessor[pose_index]
                            + match_cost[pose_index];
                        const bool take_match = candidate
                            <= deleted_query_cost[pose_index];
                        destination[pose_index] = take_match
                            ? candidate
                            : deleted_query_cost[pose_index];
                        destination_choice[pose_index] = take_match
                            ? match_choice
                            : delete_query_choice;
                    }
                } else {
#pragma omp simd
                    for (int pose_index = 0;
                         pose_index < pose_count;
                         ++pose_index) {
                        const Scalar query_deleted =
                            deleted_query_cost[pose_index];
                        const Scalar target_deleted =
                            deleted_target_cost[pose_index];
                        const bool take_target = target_deleted
                            < query_deleted;
                        const Scalar deletion_best = take_target
                            ? target_deleted
                            : query_deleted;
                        const std::uint8_t deletion_choice = take_target
                            ? delete_target_choice
                            : delete_query_choice;
                        const Scalar candidate = predecessor[pose_index]
                            + match_cost[pose_index];
                        const bool take_match = candidate <= deletion_best;
                        destination[pose_index] = take_match
                            ? candidate
                            : deletion_best;
                        destination_choice[pose_index] = take_match
                            ? match_choice
                            : deletion_choice;
                    }
                }
            }
        }

        if (matched_length >= min_matches) {
            const int terminal_query_deletions =
                query_length - matched_length;
            const int terminal_target_deletions =
                target_length - matched_length;
            const std::size_t terminal_state = (
                static_cast<std::size_t>(terminal_query_deletions)
                    * deletion_columns
                + terminal_target_deletions
            ) * lanes;
            const Scalar* terminal = workspace.current.data() + terminal_state;
            for (int pose_index = 0;
                 pose_index < pose_count;
                 ++pose_index) {
                const double objective = std::sqrt(
                    static_cast<double>(terminal[pose_index]) / matched_length
                ) / scales[matched_length];
                if (
                    objective < workspace.best_objective[pose_index]
                    || (
                        objective == workspace.best_objective[pose_index]
                        && matched_length > workspace.best_length[pose_index]
                    )
                ) {
                    workspace.best_length[pose_index] = matched_length;
                    workspace.best_objective[pose_index] = objective;
                    workspace.best_sse[pose_index] = terminal[pose_index];
                }
            }
        }
        workspace.previous.swap(workspace.current);
    }

    const std::uint32_t query_full = query_length == 32
        ? std::numeric_limits<std::uint32_t>::max()
        : (std::uint32_t{1} << query_length) - 1;
    const std::uint32_t target_full = target_length == 32
        ? std::numeric_limits<std::uint32_t>::max()
        : (std::uint32_t{1} << target_length) - 1;
    for (int pose_index = 0; pose_index < pose_count; ++pose_index) {
        if (workspace.best_length[pose_index] < 0) {
            throw std::runtime_error("fast batched DP produced no legal terminal");
        }
        FastFixedTransformResult& result = results[pose_index];
        result.fixed_sse = workspace.best_sse[pose_index];
        result.matched_length = workspace.best_length[pose_index];
        int matched_length = result.matched_length;
        int deleted_query = query_length - matched_length;
        int deleted_target = target_length - matched_length;
        std::uint32_t query_mask = 0U;
        std::uint32_t target_mask = 0U;
        while (matched_length > 0) {
            const std::uint8_t choice = workspace.choices[
                (
                    static_cast<std::size_t>(matched_length) * compact_plane
                    + static_cast<std::size_t>(deleted_query)
                        * deletion_columns
                    + deleted_target
                ) * lanes
                + static_cast<std::size_t>(pose_index)
            ];
            if (choice == match_choice) {
                const int query_index = matched_length + deleted_query - 1;
                const int target_index = matched_length + deleted_target - 1;
                query_mask |= std::uint32_t{1} << query_index;
                target_mask |= std::uint32_t{1} << target_index;
                --matched_length;
            } else if (choice == delete_query_choice) {
                --deleted_query;
            } else {
                --deleted_target;
            }
        }
        result.query_mask = query_mask;
        result.target_mask = target_mask;
        result.code = static_cast<std::uint64_t>(
            query_full ^ result.query_mask
        ) | (
            static_cast<std::uint64_t>(target_full ^ result.target_mask) << 32
        );
    }
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
