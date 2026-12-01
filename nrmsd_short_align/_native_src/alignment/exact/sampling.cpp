#include "internal.hpp"
#include "common/identity_rmsd.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

py::array_t<float> scan_anchor_rmsd(
    const CoordinateArray& coordinates,
    int anchor,
    int num_threads
) {
    validate_group_shape(coordinates);
    const int count = static_cast<int>(coordinates.shape(0));
    const int length = static_cast<int>(coordinates.shape(1));
    if (anchor < 0 || anchor >= count) {
        throw std::invalid_argument("anchor is outside the coordinate group");
    }
    const int threads = resolve_threads(num_threads, count);
    py::array_t<float> output(count);
    float* result = output.mutable_data();
    const float* data = coordinates.data();
    const float* query = data + static_cast<std::size_t>(anchor) * length * 3;
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (count > 1)
        for (int candidate = 0; candidate < count; ++candidate) {
            const float* target = data + static_cast<std::size_t>(candidate) * length * 3;
            result[candidate] = identity_rmsd_float(query, target, length);
        }
    }
    return output;
}

py::array_t<float> scan_anchor_rmsd_batch(
    const CoordinateArray& coordinates,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> anchors,
    int num_threads
) {
    validate_group_shape(coordinates);
    if (anchors.ndim() != 1) {
        throw std::invalid_argument("anchors must be one-dimensional");
    }
    const int count = static_cast<int>(coordinates.shape(0));
    const int length = static_cast<int>(coordinates.shape(1));
    const int anchor_count = static_cast<int>(anchors.shape(0));
    const std::int32_t* anchor_data = anchors.data();
    for (int index = 0; index < anchor_count; ++index) {
        if (anchor_data[index] < 0 || anchor_data[index] >= count) {
            throw std::invalid_argument("anchor is outside the coordinate group");
        }
    }

    py::array_t<float> output({
        static_cast<py::ssize_t>(anchor_count),
        static_cast<py::ssize_t>(count),
    });
    float* result = output.mutable_data();
    const float* data = coordinates.data();
    const std::int64_t total = static_cast<std::int64_t>(anchor_count) * count;
    const int threads = resolve_threads(num_threads, static_cast<int>(
        std::min<std::int64_t>(total, std::numeric_limits<int>::max())
    ));
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (total > 1)
        for (std::int64_t flat = 0; flat < total; ++flat) {
            const int anchor_index = static_cast<int>(flat / count);
            const int candidate = static_cast<int>(flat % count);
            const float* query = data
                + static_cast<std::size_t>(anchor_data[anchor_index]) * length * 3;
            const float* target = data
                + static_cast<std::size_t>(candidate) * length * 3;
            result[flat] = identity_rmsd_float(query, target, length);
        }
    }
    return output;
}

namespace {

struct UniformTargetBest {
    double error = std::numeric_limits<double>::infinity();
    double rmsd = std::numeric_limits<double>::quiet_NaN();
    double nrmsd = std::numeric_limits<double>::quiet_NaN();
    std::int32_t anchor = -1;
    std::int32_t neighbor = -1;
};

std::uint64_t unordered_pair_key(std::int32_t left, std::int32_t right) {
    const auto low = static_cast<std::uint32_t>(std::min(left, right));
    const auto high = static_cast<std::uint32_t>(std::max(left, right));
    return (static_cast<std::uint64_t>(low) << 32U) | high;
}

bool better_uniform_target(
    double error,
    std::int32_t anchor,
    std::int32_t neighbor,
    const UniformTargetBest& current
) {
    if (error < current.error) {
        return true;
    }
    if (error > current.error) {
        return false;
    }
    const std::uint64_t candidate_pair = unordered_pair_key(anchor, neighbor);
    const std::uint64_t current_pair = unordered_pair_key(
        current.anchor,
        current.neighbor
    );
    return candidate_pair < current_pair
        || (candidate_pair == current_pair && anchor < current.anchor);
}

}  // namespace

py::dict sample_uniform_nrmsd(
    const CoordinateArray& coordinates,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> anchors,
    double nrmsd_scale,
    int target_count,
    double minimum_nrmsd,
    double maximum_nrmsd,
    double maximum_target_error,
    double zero_rmsd_epsilon,
    int num_threads
) {
    validate_group(coordinates);
    if (anchors.ndim() != 1 || anchors.shape(0) <= 0) {
        throw std::invalid_argument("anchors must be a non-empty one-dimensional array");
    }
    if (!(nrmsd_scale > 0.0) || !std::isfinite(nrmsd_scale)) {
        throw std::invalid_argument("nrmsd_scale must be finite and positive");
    }
    if (target_count <= 0) {
        throw std::invalid_argument("target_count must be positive");
    }
    if (
        !std::isfinite(minimum_nrmsd) || !std::isfinite(maximum_nrmsd)
        || !(minimum_nrmsd < maximum_nrmsd)
    ) {
        throw std::invalid_argument("nRMSD range is invalid");
    }
    const double spacing = (maximum_nrmsd - minimum_nrmsd)
        / static_cast<double>(target_count);
    if (
        !std::isfinite(maximum_target_error) || maximum_target_error < 0.0
        || maximum_target_error > 0.5 * spacing
    ) {
        throw std::invalid_argument(
            "maximum_target_error must be between zero and half the target spacing"
        );
    }
    if (!std::isfinite(zero_rmsd_epsilon) || zero_rmsd_epsilon < 0.0) {
        throw std::invalid_argument("zero_rmsd_epsilon must be finite and non-negative");
    }

    const int count = static_cast<int>(coordinates.shape(0));
    const int length = static_cast<int>(coordinates.shape(1));
    const int anchor_count = static_cast<int>(anchors.shape(0));
    const std::int32_t* anchor_data = anchors.data();
    for (int index = 0; index < anchor_count; ++index) {
        if (anchor_data[index] < 0 || anchor_data[index] >= count) {
            throw std::invalid_argument("anchor is outside the coordinate group");
        }
    }

    const float* coordinate_data = coordinates.data();
    const int threads = resolve_threads(num_threads, anchor_count);
    std::vector<IdentityRmsdMoments> moments(static_cast<std::size_t>(count));
    const auto moments_started = std::chrono::steady_clock::now();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (count > 1)
        for (int node = 0; node < count; ++node) {
            moments[static_cast<std::size_t>(node)] = identity_rmsd_moments(
                coordinate_data + static_cast<std::size_t>(node) * length * 3,
                length
            );
        }
    }
    const auto scan_started = std::chrono::steady_clock::now();

    const int reduction_shards = std::min(anchor_count, 48);
    const std::size_t targets_per_shard = static_cast<std::size_t>(target_count);
    std::vector<UniformTargetBest> shard_best(
        static_cast<std::size_t>(reduction_shards) * targets_per_shard
    );
    std::vector<std::uint64_t> eligible_by_shard(
        static_cast<std::size_t>(reduction_shards), 0
    );
    std::vector<std::uint64_t> accepted_by_shard(
        static_cast<std::size_t>(reduction_shards), 0
    );
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static, 1) num_threads(threads) if (reduction_shards > 1)
        for (int shard = 0; shard < reduction_shards; ++shard) {
            UniformTargetBest* local_best = shard_best.data()
                + static_cast<std::size_t>(shard) * targets_per_shard;
            std::uint64_t local_eligible = 0;
            std::uint64_t local_accepted = 0;
            for (
                int anchor_index = shard;
                anchor_index < anchor_count;
                anchor_index += reduction_shards
            ) {
                const int anchor = anchor_data[anchor_index];
                const float* query = coordinate_data
                    + static_cast<std::size_t>(anchor) * length * 3;
                const IdentityRmsdMoments& query_moments = moments[
                    static_cast<std::size_t>(anchor)
                ];
                for (int neighbor = 0; neighbor < count; ++neighbor) {
                    if (neighbor == anchor) {
                        continue;
                    }
                    const double rmsd = identity_rmsd_from_moments(
                        query,
                        coordinate_data + static_cast<std::size_t>(neighbor) * length * 3,
                        query_moments,
                        moments[static_cast<std::size_t>(neighbor)],
                        length
                    );
                    if (!(rmsd > zero_rmsd_epsilon)) {
                        continue;
                    }
                    const double nrmsd = rmsd / nrmsd_scale;
                    if (!(nrmsd >= minimum_nrmsd && nrmsd < maximum_nrmsd)) {
                        continue;
                    }
                    ++local_eligible;
                    const int target_index = static_cast<int>(
                        std::floor((nrmsd - minimum_nrmsd) / spacing)
                    );
                    if (target_index < 0 || target_index >= target_count) {
                        continue;
                    }
                    const double target = minimum_nrmsd
                        + (static_cast<double>(target_index) + 0.5) * spacing;
                    const double error = std::abs(nrmsd - target);
                    if (error > maximum_target_error) {
                        continue;
                    }
                    ++local_accepted;
                    UniformTargetBest& slot = local_best[target_index];
                    if (better_uniform_target(error, anchor, neighbor, slot)) {
                        slot.error = error;
                        slot.rmsd = rmsd;
                        slot.nrmsd = nrmsd;
                        slot.anchor = static_cast<std::int32_t>(anchor);
                        slot.neighbor = static_cast<std::int32_t>(neighbor);
                    }
                }
            }
            eligible_by_shard[static_cast<std::size_t>(shard)] = local_eligible;
            accepted_by_shard[static_cast<std::size_t>(shard)] = local_accepted;
        }
    }
    const auto reduction_started = std::chrono::steady_clock::now();

    std::vector<UniformTargetBest> best(static_cast<std::size_t>(target_count));
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (target_count > 1)
        for (int target_index = 0; target_index < target_count; ++target_index) {
            UniformTargetBest winner;
            for (int shard = 0; shard < reduction_shards; ++shard) {
                const UniformTargetBest& candidate = shard_best[
                    static_cast<std::size_t>(shard) * targets_per_shard
                    + static_cast<std::size_t>(target_index)
                ];
                if (
                    candidate.anchor >= 0
                    && better_uniform_target(
                        candidate.error,
                        candidate.anchor,
                        candidate.neighbor,
                        winner
                    )
                ) {
                    winner = candidate;
                }
            }
            best[static_cast<std::size_t>(target_index)] = winner;
        }
    }
    std::size_t strict_selected_count = 0;
    for (const UniformTargetBest& candidate : best) {
        strict_selected_count += candidate.anchor >= 0;
    }

    std::vector<UniformTargetBest> proposals;
    proposals.reserve(
        std::min<std::size_t>(
            shard_best.size(),
            static_cast<std::size_t>(target_count) * 8
        )
    );
    for (const UniformTargetBest& candidate : shard_best) {
        if (candidate.anchor >= 0) {
            proposals.push_back(candidate);
        }
    }
    std::sort(
        proposals.begin(),
        proposals.end(),
        [](const UniformTargetBest& left, const UniformTargetBest& right) {
            const std::uint64_t left_pair = unordered_pair_key(
                left.anchor, left.neighbor
            );
            const std::uint64_t right_pair = unordered_pair_key(
                right.anchor, right.neighbor
            );
            if (left_pair != right_pair) {
                return left_pair < right_pair;
            }
            if (left.error != right.error) {
                return left.error < right.error;
            }
            return left.anchor < right.anchor;
        }
    );
    proposals.erase(
        std::unique(
            proposals.begin(),
            proposals.end(),
            [](const UniformTargetBest& left, const UniformTargetBest& right) {
                return unordered_pair_key(left.anchor, left.neighbor)
                    == unordered_pair_key(right.anchor, right.neighbor);
            }
        ),
        proposals.end()
    );
    std::sort(
        proposals.begin(),
        proposals.end(),
        [](const UniformTargetBest& left, const UniformTargetBest& right) {
            if (left.nrmsd != right.nrmsd) {
                return left.nrmsd < right.nrmsd;
            }
            return unordered_pair_key(left.anchor, left.neighbor)
                < unordered_pair_key(right.anchor, right.neighbor);
        }
    );

    struct SelectedTarget {
        std::int32_t target_index = -1;
        UniformTargetBest candidate;
    };
    std::vector<SelectedTarget> selected;
    if (proposals.size() >= static_cast<std::size_t>(target_count)) {
        selected.reserve(static_cast<std::size_t>(target_count));
        std::ptrdiff_t previous = -1;
        for (int target_index = 0; target_index < target_count; ++target_index) {
            const double target = minimum_nrmsd
                + (static_cast<double>(target_index) + 0.5) * spacing;
            const std::ptrdiff_t remaining = target_count - target_index - 1;
            const std::ptrdiff_t lower = previous + 1;
            const std::ptrdiff_t upper = static_cast<std::ptrdiff_t>(proposals.size())
                - remaining - 1;
            auto found = std::lower_bound(
                proposals.begin() + lower,
                proposals.begin() + upper + 1,
                target,
                [](const UniformTargetBest& candidate, double value) {
                    return candidate.nrmsd < value;
                }
            );
            std::ptrdiff_t position = found == proposals.begin() + upper + 1
                ? upper
                : found - proposals.begin();
            std::ptrdiff_t chosen = position;
            if (position > lower) {
                const std::ptrdiff_t left = position - 1;
                const double left_error = std::abs(proposals[left].nrmsd - target);
                const double right_error = std::abs(proposals[position].nrmsd - target);
                if (
                    left_error < right_error
                    || (
                        left_error == right_error
                        && unordered_pair_key(
                            proposals[left].anchor,
                            proposals[left].neighbor
                        ) < unordered_pair_key(
                            proposals[position].anchor,
                            proposals[position].neighbor
                        )
                    )
                ) {
                    chosen = left;
                }
            }
            UniformTargetBest candidate = proposals[chosen];
            candidate.error = std::abs(candidate.nrmsd - target);
            selected.push_back({
                static_cast<std::int32_t>(target_index),
                candidate,
            });
            previous = chosen;
        }
    } else {
        selected.reserve(strict_selected_count);
        for (int target_index = 0; target_index < target_count; ++target_index) {
            const UniformTargetBest& candidate = best[static_cast<std::size_t>(target_index)];
            if (candidate.anchor >= 0) {
                selected.push_back({
                    static_cast<std::int32_t>(target_index),
                    candidate,
                });
            }
        }
    }
    const auto reduction_finished = std::chrono::steady_clock::now();

    const std::size_t selected_count = selected.size();
    py::array_t<std::int32_t> target_indices(selected_count);
    py::array_t<std::int32_t> selected_anchors(selected_count);
    py::array_t<std::int32_t> selected_neighbors(selected_count);
    py::array_t<float> selected_rmsd(selected_count);
    py::array_t<float> selected_nrmsd(selected_count);
    py::array_t<float> selected_errors(selected_count);
    for (std::size_t output_index = 0; output_index < selected.size(); ++output_index) {
        const SelectedTarget& row = selected[output_index];
        const UniformTargetBest& candidate = row.candidate;
        target_indices.mutable_data()[output_index] = row.target_index;
        selected_anchors.mutable_data()[output_index] = candidate.anchor;
        selected_neighbors.mutable_data()[output_index] = candidate.neighbor;
        selected_rmsd.mutable_data()[output_index] = static_cast<float>(candidate.rmsd);
        selected_nrmsd.mutable_data()[output_index] = static_cast<float>(candidate.nrmsd);
        selected_errors.mutable_data()[output_index] = static_cast<float>(candidate.error);
    }
    py::array_t<std::int32_t> proposal_anchors(proposals.size());
    py::array_t<std::int32_t> proposal_neighbors(proposals.size());
    py::array_t<float> proposal_rmsd(proposals.size());
    py::array_t<float> proposal_nrmsd(proposals.size());
    for (std::size_t index = 0; index < proposals.size(); ++index) {
        const UniformTargetBest& candidate = proposals[index];
        proposal_anchors.mutable_data()[index] = candidate.anchor;
        proposal_neighbors.mutable_data()[index] = candidate.neighbor;
        proposal_rmsd.mutable_data()[index] = static_cast<float>(candidate.rmsd);
        proposal_nrmsd.mutable_data()[index] = static_cast<float>(candidate.nrmsd);
    }

    const double moments_seconds = std::chrono::duration<double>(
        scan_started - moments_started
    ).count();
    const double scan_seconds = std::chrono::duration<double>(
        reduction_started - scan_started
    ).count();
    const double reduction_seconds = std::chrono::duration<double>(
        reduction_finished - reduction_started
    ).count();
    std::uint64_t eligible_pairs = 0;
    std::uint64_t accepted_pairs = 0;
    for (int shard = 0; shard < reduction_shards; ++shard) {
        eligible_pairs += eligible_by_shard[static_cast<std::size_t>(shard)];
        accepted_pairs += accepted_by_shard[static_cast<std::size_t>(shard)];
    }

    py::dict result;
    result["target_index"] = std::move(target_indices);
    result["anchor"] = std::move(selected_anchors);
    result["neighbor"] = std::move(selected_neighbors);
    result["rmsd"] = std::move(selected_rmsd);
    result["nrmsd"] = std::move(selected_nrmsd);
    result["target_error"] = std::move(selected_errors);
    result["proposal_anchor"] = std::move(proposal_anchors);
    result["proposal_neighbor"] = std::move(proposal_neighbors);
    result["proposal_rmsd"] = std::move(proposal_rmsd);
    result["proposal_nrmsd"] = std::move(proposal_nrmsd);
    result["pair_evaluations"] = py::int_(
        static_cast<std::uint64_t>(anchor_count)
        * static_cast<std::uint64_t>(std::max(count - 1, 0))
    );
    result["eligible_pairs"] = py::int_(eligible_pairs);
    result["accepted_pairs"] = py::int_(accepted_pairs);
    result["proposal_pairs"] = py::int_(proposals.size());
    result["strict_selected_targets"] = py::int_(strict_selected_count);
    result["selected_targets"] = py::int_(selected_count);
    result["moments_seconds"] = moments_seconds;
    result["scan_seconds"] = scan_seconds;
    result["reduction_seconds"] = reduction_seconds;
    result["threads"] = threads;
    result["reduction_shards"] = reduction_shards;
    return result;
}

py::dict select_uniform_nrmsd_candidates(
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> left,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> right,
    py::array_t<float, py::array::c_style | py::array::forcecast> rmsd,
    py::array_t<float, py::array::c_style | py::array::forcecast> nrmsd,
    int target_count,
    double minimum_nrmsd,
    double maximum_nrmsd
) {
    if (
        left.ndim() != 1 || right.ndim() != 1 || rmsd.ndim() != 1 || nrmsd.ndim() != 1
        || right.shape(0) != left.shape(0) || rmsd.shape(0) != left.shape(0)
        || nrmsd.shape(0) != left.shape(0)
    ) {
        throw std::invalid_argument("candidate arrays must be one-dimensional and equally sized");
    }
    if (target_count <= 0 || !(minimum_nrmsd < maximum_nrmsd)) {
        throw std::invalid_argument("uniform target configuration is invalid");
    }
    std::vector<UniformTargetBest> candidates;
    candidates.reserve(static_cast<std::size_t>(left.shape(0)));
    for (py::ssize_t index = 0; index < left.shape(0); ++index) {
        const double score = nrmsd.data()[index];
        const double raw_rmsd = rmsd.data()[index];
        if (
            left.data()[index] == right.data()[index]
            || !std::isfinite(score) || !std::isfinite(raw_rmsd)
            || score < minimum_nrmsd || score >= maximum_nrmsd
        ) {
            continue;
        }
        UniformTargetBest candidate;
        candidate.anchor = left.data()[index];
        candidate.neighbor = right.data()[index];
        candidate.rmsd = raw_rmsd;
        candidate.nrmsd = score;
        candidate.error = 0.0;
        candidates.push_back(candidate);
    }
    std::sort(
        candidates.begin(),
        candidates.end(),
        [](const UniformTargetBest& first, const UniformTargetBest& second) {
            const std::uint64_t first_pair = unordered_pair_key(first.anchor, first.neighbor);
            const std::uint64_t second_pair = unordered_pair_key(second.anchor, second.neighbor);
            if (first_pair != second_pair) {
                return first_pair < second_pair;
            }
            return first.nrmsd < second.nrmsd;
        }
    );
    candidates.erase(
        std::unique(
            candidates.begin(),
            candidates.end(),
            [](const UniformTargetBest& first, const UniformTargetBest& second) {
                return unordered_pair_key(first.anchor, first.neighbor)
                    == unordered_pair_key(second.anchor, second.neighbor);
            }
        ),
        candidates.end()
    );
    std::sort(
        candidates.begin(),
        candidates.end(),
        [](const UniformTargetBest& first, const UniformTargetBest& second) {
            if (first.nrmsd != second.nrmsd) {
                return first.nrmsd < second.nrmsd;
            }
            return unordered_pair_key(first.anchor, first.neighbor)
                < unordered_pair_key(second.anchor, second.neighbor);
        }
    );
    if (candidates.size() < static_cast<std::size_t>(target_count)) {
        throw std::runtime_error(
            "candidate pool is smaller than the requested uniform panel"
        );
    }

    py::array_t<std::int32_t> target_indices(target_count);
    py::array_t<std::int32_t> selected_left(target_count);
    py::array_t<std::int32_t> selected_right(target_count);
    py::array_t<float> selected_rmsd(target_count);
    py::array_t<float> selected_nrmsd(target_count);
    py::array_t<float> selected_error(target_count);
    const double spacing = (maximum_nrmsd - minimum_nrmsd)
        / static_cast<double>(target_count);
    std::ptrdiff_t previous = -1;
    for (int target_index = 0; target_index < target_count; ++target_index) {
        const double target = minimum_nrmsd
            + (static_cast<double>(target_index) + 0.5) * spacing;
        const std::ptrdiff_t remaining = target_count - target_index - 1;
        const std::ptrdiff_t lower = previous + 1;
        const std::ptrdiff_t upper = static_cast<std::ptrdiff_t>(candidates.size())
            - remaining - 1;
        auto found = std::lower_bound(
            candidates.begin() + lower,
            candidates.begin() + upper + 1,
            target,
            [](const UniformTargetBest& candidate, double value) {
                return candidate.nrmsd < value;
            }
        );
        std::ptrdiff_t position = found == candidates.begin() + upper + 1
            ? upper
            : found - candidates.begin();
        std::ptrdiff_t chosen = position;
        if (position > lower) {
            const std::ptrdiff_t alternative = position - 1;
            const double alternative_error = std::abs(candidates[alternative].nrmsd - target);
            const double chosen_error = std::abs(candidates[position].nrmsd - target);
            if (
                alternative_error < chosen_error
                || (
                    alternative_error == chosen_error
                    && unordered_pair_key(
                        candidates[alternative].anchor,
                        candidates[alternative].neighbor
                    ) < unordered_pair_key(
                        candidates[position].anchor,
                        candidates[position].neighbor
                    )
                )
            ) {
                chosen = alternative;
            }
        }
        const UniformTargetBest& candidate = candidates[chosen];
        target_indices.mutable_data()[target_index] = target_index;
        selected_left.mutable_data()[target_index] = candidate.anchor;
        selected_right.mutable_data()[target_index] = candidate.neighbor;
        selected_rmsd.mutable_data()[target_index] = static_cast<float>(candidate.rmsd);
        selected_nrmsd.mutable_data()[target_index] = static_cast<float>(candidate.nrmsd);
        selected_error.mutable_data()[target_index] = static_cast<float>(
            std::abs(candidate.nrmsd - target)
        );
        previous = chosen;
    }
    py::dict result;
    result["target_index"] = std::move(target_indices);
    result["left"] = std::move(selected_left);
    result["right"] = std::move(selected_right);
    result["rmsd"] = std::move(selected_rmsd);
    result["nrmsd"] = std::move(selected_nrmsd);
    result["target_error"] = std::move(selected_error);
    result["unique_candidates"] = py::int_(candidates.size());
    return result;
}


}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
