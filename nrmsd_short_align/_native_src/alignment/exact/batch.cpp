#include "internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

py::dict align_exact(
    CoordinateArray query,
    CoordinateArray target,
    py::array_t<double, py::array::c_style | py::array::forcecast> scales,
    int min_matches,
    int local_iterations,
    std::uint64_t max_nodes,
    double max_seconds
) {
    const auto validate_coordinates = [](const CoordinateArray& coordinates) {
        if (
            coordinates.ndim() != 2
            || coordinates.shape(0) <= 0
            || coordinates.shape(1) != 3
        ) {
            throw std::invalid_argument(
                "query and target must each have shape (length, 3)"
            );
        }
        for (py::ssize_t index = 0; index < coordinates.size(); ++index) {
            if (!std::isfinite(coordinates.data()[index])) {
                throw std::invalid_argument(
                    "query and target coordinates must be finite"
                );
            }
        }
    };
    validate_coordinates(query);
    validate_coordinates(target);
    const int query_length = static_cast<int>(query.shape(0));
    const int target_length = static_cast<int>(target.shape(0));
    const int maximum_matches = std::min(query_length, target_length);
    if (min_matches < 1 || min_matches > maximum_matches) {
        throw std::invalid_argument(
            "min_matches must be within the feasible correspondence range"
        );
    }
    if (local_iterations <= 0) {
        throw std::invalid_argument("local_iterations must be positive");
    }
    if (!std::isfinite(max_seconds) || max_seconds < 0.0) {
        throw std::invalid_argument("max_seconds must be finite and nonnegative");
    }
    if (scales.ndim() != 1 || scales.shape(0) <= maximum_matches) {
        throw std::invalid_argument(
            "scales must contain indices through the maximum matched length"
        );
    }
    std::vector<float> scale_values(
        static_cast<std::size_t>(maximum_matches + 1), 1.0F
    );
    for (int length = min_matches; length <= maximum_matches; ++length) {
        const double value = scales.data()[length];
        if (!(value > 0.0) || !std::isfinite(value)) {
            throw std::invalid_argument(
                "legal normalization scales must be finite and positive"
            );
        }
        scale_values[static_cast<std::size_t>(length)]
            = static_cast<float>(value);
    }

    Alignment full;
    LocalRefinementResult local;
    Alignment best;
    SearchStatistics statistics;
    {
        py::gil_scoped_release release;
        full = full_alignment(
            query.data(),
            target.data(),
            query_length,
            target_length,
            scale_values.data()
        );
        local = local_refinement(
            query.data(),
            target.data(),
            query_length,
            target_length,
            scale_values.data(),
            min_matches,
            local_iterations,
            full
        );
        ExactSearchWorkspace workspace;
        std::tie(best, statistics) = run_exact_search(
            query.data(),
            target.data(),
            query_length,
            target_length,
            scale_values.data(),
            min_matches,
            local.alignment,
            full.pose.rotation,
            workspace,
            max_nodes,
            max_seconds
        );
    }
    if (!statistics.complete) {
        throw std::runtime_error(
            "native exact search stopped before proving optimality"
        );
    }

    py::array_t<std::int32_t> correspondence({
        static_cast<py::ssize_t>(best.correspondence.size()),
        py::ssize_t(2),
    });
    for (std::size_t index = 0; index < best.correspondence.size(); ++index) {
        correspondence.mutable_data()[index * 2]
            = best.correspondence[index].first;
        correspondence.mutable_data()[index * 2 + 1]
            = best.correspondence[index].second;
    }
    py::dict result;
    result["best_rmsd"] = best.rmsd;
    result["best_objective"] = best.objective;
    result["best_matches"]
        = static_cast<std::int32_t>(best.correspondence.size());
    result["best_correspondence"] = std::move(correspondence);
    result["exact_complete"] = true;
    result["search_nodes"] = statistics.nodes;
    result["search_seconds"] = statistics.seconds;
    return result;
}

py::dict align_exact_pairs(
    py::object coordinates_object,
    py::object left_object,
    py::object right_object,
    py::array_t<double, py::array::c_style | py::array::forcecast> scales,
    py::object coverage,
    int local_iterations,
    std::uint64_t max_nodes,
    double max_seconds,
    int num_threads,
    py::object incumbent_correspondence_object,
    py::object incumbent_matches_object
) {
    const py::object minimum_matches = py::module_::import("nrmsd_short_align.coverage")
        .attr("Coverage").attr("parse")(coverage).attr("minimum_matches");
    if (
        local_iterations <= 0
        || !std::isfinite(max_seconds)
        || max_seconds < 0.0
    ) {
        throw std::invalid_argument(
            "local iterations must be positive and max seconds nonnegative"
        );
    }
    using IntArray = py::array_t<
        std::int32_t,
        py::array::c_style | py::array::forcecast
    >;
    const bool has_incumbent_correspondence = !incumbent_correspondence_object.is_none();
    const bool has_incumbent_matches = !incumbent_matches_object.is_none();
    if (has_incumbent_correspondence != has_incumbent_matches) {
        throw std::invalid_argument(
            "incumbent_correspondence and incumbent_matches must be provided together"
        );
    }

    struct GroupInput {
        CoordinateArray coordinates;
        IntArray left;
        IntArray right;
        IntArray incumbent_correspondence;
        IntArray incumbent_matches;
        const std::int32_t* incumbent_correspondence_data = nullptr;
        const std::int32_t* incumbent_matches_data = nullptr;
        std::vector<float> scale_values;
        std::size_t offset = 0;
        int length = 0;
        int pair_count = 0;
        int min_matches = 0;
    };

    // A single rectangular array preserves the original API. A sequence of
    // rectangular arrays forms one priority-ordered cross-length work stream.
    // The OpenMP loop below may therefore start the next length as soon as all
    // pairs of the current length have been claimed, without waiting for its
    // final stragglers to finish.
    const bool grouped = !py::isinstance<py::array>(coordinates_object);
    py::list coordinate_groups;
    py::list left_groups;
    py::list right_groups;
    py::list incumbent_correspondence_groups;
    py::list incumbent_matches_groups;
    if (grouped) {
        coordinate_groups = py::list(coordinates_object);
        left_groups = py::list(left_object);
        right_groups = py::list(right_object);
        if (
            coordinate_groups.size() == 0
            || left_groups.size() != coordinate_groups.size()
            || right_groups.size() != coordinate_groups.size()
        ) {
            throw std::invalid_argument(
                "grouped coordinates, left and right must be non-empty equal-length sequences"
            );
        }
        if (has_incumbent_correspondence) {
            incumbent_correspondence_groups = py::list(incumbent_correspondence_object);
            incumbent_matches_groups = py::list(incumbent_matches_object);
            if (
                incumbent_correspondence_groups.size() != coordinate_groups.size()
                || incumbent_matches_groups.size() != coordinate_groups.size()
            ) {
                throw std::invalid_argument(
                    "grouped incumbents must have one array per coordinate group"
                );
            }
        }
    } else {
        coordinate_groups.append(coordinates_object);
        left_groups.append(left_object);
        right_groups.append(right_object);
        if (has_incumbent_correspondence) {
            incumbent_correspondence_groups.append(incumbent_correspondence_object);
            incumbent_matches_groups.append(incumbent_matches_object);
        }
    }

    std::vector<GroupInput> groups;
    groups.reserve(static_cast<std::size_t>(coordinate_groups.size()));
    std::vector<std::size_t> group_offsets;
    group_offsets.reserve(static_cast<std::size_t>(coordinate_groups.size()) + 1);
    group_offsets.push_back(0);
    int maximum_length = 0;
    for (py::size_t group_index = 0; group_index < coordinate_groups.size(); ++group_index) {
        GroupInput group;
        group.coordinates = py::cast<CoordinateArray>(coordinate_groups[group_index]);
        group.left = py::cast<IntArray>(left_groups[group_index]);
        group.right = py::cast<IntArray>(right_groups[group_index]);
        validate_group_shape(group.coordinates);
        if (
            group.left.ndim() != 1
            || group.right.ndim() != 1
            || group.left.shape(0) != group.right.shape(0)
        ) {
            throw std::invalid_argument(
                "left and right must be equal-length one-dimensional arrays in every group"
            );
        }
        group.length = static_cast<int>(group.coordinates.shape(1));
        group.pair_count = static_cast<int>(group.left.shape(0));
        group.min_matches = std::max(
            4,
            minimum_matches(group.length).cast<int>()
        );
        if (group.min_matches > group.length) {
            throw std::invalid_argument("coverage leaves no legal correspondence");
        }
        if (scales.ndim() != 1 || scales.shape(0) <= group.length) {
            throw std::invalid_argument(
                "scales must contain indices through every structure length"
            );
        }
        group.scale_values.assign(static_cast<std::size_t>(group.length + 1), 1.0F);
        for (int k = group.min_matches; k <= group.length; ++k) {
            if (!(scales.data()[k] > 0.0) || !std::isfinite(scales.data()[k])) {
                throw std::invalid_argument(
                    "legal normalization scales must be finite and positive"
                );
            }
            group.scale_values[static_cast<std::size_t>(k)]
                = static_cast<float>(scales.data()[k]);
        }
        if (has_incumbent_correspondence) {
            group.incumbent_correspondence = py::cast<IntArray>(
                incumbent_correspondence_groups[group_index]
            );
            group.incumbent_matches = py::cast<IntArray>(
                incumbent_matches_groups[group_index]
            );
            if (
                group.incumbent_correspondence.ndim() != 3
                || group.incumbent_correspondence.shape(0) != group.pair_count
                || group.incumbent_correspondence.shape(1) != group.length
                || group.incumbent_correspondence.shape(2) != 2
                || group.incumbent_matches.ndim() != 1
                || group.incumbent_matches.shape(0) != group.pair_count
            ) {
                throw std::invalid_argument(
                    "incumbent correspondence must have shape (pair_count, length, 2) "
                    "and incumbent matches shape (pair_count,) in every group"
                );
            }
            group.incumbent_correspondence_data = group.incumbent_correspondence.data();
            group.incumbent_matches_data = group.incumbent_matches.data();
        }
        group.offset = group_offsets.back();
        group_offsets.push_back(
            group.offset + static_cast<std::size_t>(group.pair_count)
        );
        maximum_length = std::max(maximum_length, group.length);
        groups.push_back(std::move(group));
    }
    const std::size_t total_pair_count_size = group_offsets.back();
    if (total_pair_count_size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("total grouped pair count exceeds the supported range");
    }
    const int pair_count = static_cast<int>(total_pair_count_size);
    const int length = maximum_length;

    py::array_t<float> full_rmsd(pair_count);
    py::array_t<float> full_objective(pair_count);
    py::array_t<double> full_seconds(pair_count);
    py::array_t<float> local_rmsd(pair_count);
    py::array_t<float> local_objective(pair_count);
    py::array_t<std::int32_t> local_matches(pair_count);
    py::array_t<std::int32_t> local_iterations_used(pair_count);
    py::array_t<double> local_seconds(pair_count);
    py::array_t<float> initial_rmsd(pair_count);
    py::array_t<float> initial_objective(pair_count);
    py::array_t<std::int32_t> initial_matches(pair_count);
    py::array_t<std::uint8_t> initial_source(pair_count);
    py::array_t<float> best_rmsd(pair_count);
    py::array_t<float> best_objective(pair_count);
    py::array_t<std::int32_t> best_matches(pair_count);
    py::array_t<std::uint8_t> exact_complete(pair_count);
    py::array_t<std::uint64_t> search_nodes(pair_count);
    py::array_t<std::uint64_t> bound_prunes(pair_count);
    py::array_t<std::uint64_t> subset_prunes(pair_count);
    py::array_t<std::uint64_t> leaves(pair_count);
    py::array_t<std::uint64_t> candidates(pair_count);
    py::array_t<std::uint64_t> relaxation_calls(pair_count);
    py::array_t<std::uint64_t> relaxation_cells(pair_count);
    py::array_t<std::uint64_t> relaxation_initialized_cells(pair_count);
    py::array_t<std::uint64_t> relaxation_prunes(pair_count);
    py::array_t<std::uint64_t> incumbent_updates(pair_count);
    py::array_t<std::uint64_t> leaf_refits(pair_count);
    py::array_t<std::uint64_t> prefix_kabsch_calls(pair_count);
    py::array_t<std::uint64_t> prefix_jacobi_calls(pair_count);
    py::array_t<std::uint64_t> prefix_rotation_skips(pair_count);
    py::array_t<std::uint64_t> prefix_second_rotation_skips(pair_count);
    py::array_t<std::uint64_t> prefix_algebraic_prunes(pair_count);
    py::array_t<std::uint64_t> prefix_second_sweeps(pair_count);
    py::array_t<std::uint64_t> prefix_first_sweep_prunes(pair_count);
    py::array_t<std::uint64_t> prefix_second_sweep_prunes(pair_count);
    py::array_t<std::uint64_t> prefix_kabsch_prunes(pair_count);
    py::array_t<std::uint64_t> extend_cells(pair_count);
    py::array_t<std::uint64_t> ordering_trivial(pair_count);
    py::array_t<std::uint64_t> ordering_insertion(pair_count);
    py::array_t<std::uint64_t> ordering_bitset(pair_count);
    py::array_t<std::uint64_t> distortion_rows_materialized(pair_count);
    py::array_t<std::uint64_t> distortion_full_materializations(pair_count);
    py::array_t<double> setup_seconds(pair_count);
    py::array_t<double> search_seconds(pair_count);
    py::array_t<double> exact_seconds(pair_count);
    py::array_t<std::int32_t> best_correspondence(
        {static_cast<py::ssize_t>(pair_count), static_cast<py::ssize_t>(length), py::ssize_t(2)}
    );
    std::fill(
        best_correspondence.mutable_data(),
        best_correspondence.mutable_data() + static_cast<std::size_t>(pair_count) * length * 2,
        -1
    );

    const int threads = resolve_threads(num_threads, pair_count);
    struct DepthProfile {
        explicit DepthProfile(int depth_count)
            : candidate_visits(static_cast<std::size_t>(depth_count)),
              subset_prunes(static_cast<std::size_t>(depth_count)),
              relaxation_calls(static_cast<std::size_t>(depth_count)),
              relaxation_cells(static_cast<std::size_t>(depth_count)),
              relaxation_prunes(static_cast<std::size_t>(depth_count)),
              relaxation_requested_planes(static_cast<std::size_t>(depth_count)),
              relaxation_executed_planes(static_cast<std::size_t>(depth_count)),
              extend_cells(static_cast<std::size_t>(depth_count)),
              prefix_kabsch_calls(static_cast<std::size_t>(depth_count)),
              prefix_kabsch_prunes(static_cast<std::size_t>(depth_count)),
              candidate_count_histogram(
                  static_cast<std::size_t>(depth_count - 1)
                      * static_cast<std::size_t>(depth_count - 1) + 1
              ),
              search_seconds_by_k(static_cast<std::size_t>(depth_count)) {}

        std::vector<std::uint64_t> candidate_visits;
        std::vector<std::uint64_t> subset_prunes;
        std::vector<std::uint64_t> relaxation_calls;
        std::vector<std::uint64_t> relaxation_cells;
        std::vector<std::uint64_t> relaxation_prunes;
        std::vector<std::uint64_t> relaxation_requested_planes;
        std::vector<std::uint64_t> relaxation_executed_planes;
        std::vector<std::uint64_t> extend_cells;
        std::vector<std::uint64_t> prefix_kabsch_calls;
        std::vector<std::uint64_t> prefix_kabsch_prunes;
        std::vector<std::uint64_t> candidate_count_histogram;
        std::vector<double> search_seconds_by_k;
    };
    std::vector<DepthProfile> depth_profiles;
    depth_profiles.reserve(static_cast<std::size_t>(threads));
    for (int thread = 0; thread < threads; ++thread) {
        depth_profiles.emplace_back(length + 1);
    }
    std::vector<ExactSearchWorkspace> exact_workspaces(
        static_cast<std::size_t>(threads)
    );
    std::vector<std::string> errors(static_cast<std::size_t>(pair_count));
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if (pair_count > 1)
        for (int pair = 0; pair < pair_count; ++pair) {
            try {
                int thread_index = 0;
#ifdef _OPENMP
                thread_index = omp_get_thread_num();
#endif
                const std::size_t global_pair = static_cast<std::size_t>(pair);
                // Groups occupy contiguous ranges in caller-supplied priority
                // order. schedule(dynamic, 1) preserves that claim order while
                // allowing unfinished pairs from adjacent lengths to overlap.
                const auto group_position = std::upper_bound(
                    group_offsets.begin() + 1,
                    group_offsets.end(),
                    global_pair
                );
                const std::size_t group_index = static_cast<std::size_t>(
                    group_position - group_offsets.begin() - 1
                );
                const GroupInput& group = groups[group_index];
                const int local_pair = static_cast<int>(global_pair - group.offset);
                const int pair_length = group.length;
                const int min_matches = group.min_matches;
                const float* scale_data = group.scale_values.data();
                const float* coordinate_data = group.coordinates.data();
                const std::int32_t* left_data = group.left.data();
                const std::int32_t* right_data = group.right.data();
                const float* query = coordinate_data
                    + static_cast<std::size_t>(left_data[local_pair]) * pair_length * 3;
                const float* target = coordinate_data
                    + static_cast<std::size_t>(right_data[local_pair]) * pair_length * 3;
                const auto full_started = std::chrono::steady_clock::now();
                const Alignment full = full_alignment(
                    query,
                    target,
                    pair_length,
                    pair_length,
                    scale_data
                );
                const double full_elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - full_started
                ).count();
                LocalRefinementResult local_result{full, 0};
                double local_elapsed = 0.0;
                Alignment initial = full;
                std::uint8_t source = 0;
                if (group.incumbent_correspondence_data != nullptr) {
                    const int matches = group.incumbent_matches_data[local_pair];
                    const std::int32_t* supplied_pairs
                        = group.incumbent_correspondence_data
                        + static_cast<std::size_t>(local_pair) * pair_length * 2;
                    std::vector<std::pair<int, int>> correspondence;
                    correspondence.reserve(static_cast<std::size_t>(matches));
                    for (int index = 0; index < matches; ++index) {
                        correspondence.emplace_back(
                            supplied_pairs[index * 2],
                            supplied_pairs[index * 2 + 1]
                        );
                    }
                    Alignment supplied = fit_correspondence(
                        query,
                        target,
                        correspondence,
                        scale_data
                    );
                    if (
                        supplied.objective < initial.objective
                        || (
                            supplied.objective == initial.objective
                            && supplied.correspondence.size() > initial.correspondence.size()
                        )
                    ) {
                        initial = std::move(supplied);
                        source = 1;
                    }
                } else {
                    const auto local_started = std::chrono::steady_clock::now();
                    local_result = local_refinement(
                        query,
                        target,
                        pair_length,
                        pair_length,
                        scale_data,
                        min_matches,
                        local_iterations,
                        full
                    );
                    local_elapsed = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - local_started
                    ).count();
                    initial = local_result.alignment;
                }
                const Alignment& local = local_result.alignment;
                auto [best, statistics] = run_exact_search(
                    query,
                    target,
                    pair_length,
                    pair_length,
                    scale_data,
                    min_matches,
                    initial,
                    full.pose.rotation,
                    exact_workspaces[static_cast<std::size_t>(thread_index)],
                    max_nodes,
                    max_seconds
                );
                if (!statistics.complete) {
                    throw std::runtime_error(
                        "native exact search stopped before proving optimality"
                    );
                }
                full_rmsd.mutable_data()[pair] = full.rmsd;
                full_objective.mutable_data()[pair] = full.objective;
                full_seconds.mutable_data()[pair] = full_elapsed;
                local_rmsd.mutable_data()[pair] = local.rmsd;
                local_objective.mutable_data()[pair] = local.objective;
                local_matches.mutable_data()[pair] = static_cast<std::int32_t>(local.correspondence.size());
                local_iterations_used.mutable_data()[pair] = local_result.iterations;
                local_seconds.mutable_data()[pair] = local_elapsed;
                initial_rmsd.mutable_data()[pair] = initial.rmsd;
                initial_objective.mutable_data()[pair] = initial.objective;
                initial_matches.mutable_data()[pair] = static_cast<std::int32_t>(initial.correspondence.size());
                initial_source.mutable_data()[pair] = source;
                best_rmsd.mutable_data()[pair] = best.rmsd;
                best_objective.mutable_data()[pair] = best.objective;
                best_matches.mutable_data()[pair] = static_cast<std::int32_t>(best.correspondence.size());
                exact_complete.mutable_data()[pair] = statistics.complete ? 1 : 0;
                search_nodes.mutable_data()[pair] = statistics.nodes;
                bound_prunes.mutable_data()[pair] = statistics.bound_prunes;
                subset_prunes.mutable_data()[pair] = statistics.subset_prunes;
                leaves.mutable_data()[pair] = statistics.leaves;
                candidates.mutable_data()[pair] = statistics.candidates;
                relaxation_calls.mutable_data()[pair] = statistics.relaxation_calls;
                relaxation_cells.mutable_data()[pair] = statistics.relaxation_cells;
                relaxation_initialized_cells.mutable_data()[pair]
                    = statistics.relaxation_initialized_cells;
                relaxation_prunes.mutable_data()[pair] = statistics.relaxation_prunes;
                incumbent_updates.mutable_data()[pair] = statistics.incumbent_updates;
                leaf_refits.mutable_data()[pair] = statistics.leaf_refits;
                prefix_kabsch_calls.mutable_data()[pair] = statistics.prefix_kabsch_calls;
                prefix_jacobi_calls.mutable_data()[pair]
                    = statistics.prefix_jacobi_calls;
                prefix_rotation_skips.mutable_data()[pair]
                    = statistics.prefix_rotation_skips;
                prefix_second_rotation_skips.mutable_data()[pair]
                    = statistics.prefix_second_rotation_skips;
                prefix_algebraic_prunes.mutable_data()[pair]
                    = statistics.prefix_algebraic_prunes;
                prefix_second_sweeps.mutable_data()[pair]
                    = statistics.prefix_second_sweeps;
                prefix_first_sweep_prunes.mutable_data()[pair]
                    = statistics.prefix_first_sweep_prunes;
                prefix_second_sweep_prunes.mutable_data()[pair]
                    = statistics.prefix_second_sweep_prunes;
                prefix_kabsch_prunes.mutable_data()[pair] = statistics.prefix_kabsch_prunes;
                extend_cells.mutable_data()[pair] = statistics.extend_cells;
                ordering_trivial.mutable_data()[pair] = statistics.ordering_trivial;
                ordering_insertion.mutable_data()[pair] = statistics.ordering_insertion;
                ordering_bitset.mutable_data()[pair] = statistics.ordering_bitset;
                distortion_rows_materialized.mutable_data()[pair]
                    = statistics.distortion_rows_materialized;
                distortion_full_materializations.mutable_data()[pair]
                    = statistics.distortion_full_materializations;
                setup_seconds.mutable_data()[pair] = statistics.setup_seconds;
                search_seconds.mutable_data()[pair] = statistics.seconds;
                exact_seconds.mutable_data()[pair] = statistics.total_seconds;
                DepthProfile& depth_profile
                    = depth_profiles[static_cast<std::size_t>(thread_index)];
                for (int remaining = 0; remaining <= pair_length; ++remaining) {
                    const std::size_t index = static_cast<std::size_t>(remaining);
                    depth_profile.candidate_visits[index]
                        += statistics.candidate_visits_by_remaining[index];
                    depth_profile.subset_prunes[index]
                        += statistics.subset_prunes_by_remaining[index];
                    depth_profile.relaxation_calls[index]
                        += statistics.relaxation_calls_by_remaining[index];
                    depth_profile.relaxation_cells[index]
                        += statistics.relaxation_cells_by_remaining[index];
                    depth_profile.relaxation_prunes[index]
                        += statistics.relaxation_prunes_by_remaining[index];
                    depth_profile.relaxation_requested_planes[index]
                        += statistics.relaxation_requested_planes_by_remaining[index];
                    depth_profile.relaxation_executed_planes[index]
                        += statistics.relaxation_executed_planes_by_remaining[index];
                    depth_profile.extend_cells[index]
                        += statistics.extend_cells_by_remaining[index];
                    depth_profile.prefix_kabsch_calls[index]
                        += statistics.prefix_kabsch_calls_by_remaining[index];
                    depth_profile.prefix_kabsch_prunes[index]
                        += statistics.prefix_kabsch_prunes_by_remaining[index];
                    depth_profile.search_seconds_by_k[index]
                        += statistics.search_seconds_by_k[index];
                }
                for (std::size_t count = 0;
                     count < statistics.candidate_count_histogram.size();
                     ++count) {
                    depth_profile.candidate_count_histogram[count]
                        += statistics.candidate_count_histogram[count];
                }
                std::int32_t* correspondence_output = best_correspondence.mutable_data()
                    + static_cast<std::size_t>(pair) * length * 2;
                for (std::size_t index = 0; index < best.correspondence.size(); ++index) {
                    correspondence_output[index * 2] = best.correspondence[index].first;
                    correspondence_output[index * 2 + 1] = best.correspondence[index].second;
                }
            } catch (const std::exception& error) {
                errors[static_cast<std::size_t>(pair)] = error.what();
            }
        }
    }
    for (int pair = 0; pair < pair_count; ++pair) {
        if (!errors[static_cast<std::size_t>(pair)].empty()) {
            throw std::runtime_error(
                "pair " + std::to_string(pair) + " failed: "
                + errors[static_cast<std::size_t>(pair)]
            );
        }
    }
    py::array_t<std::uint64_t> candidate_visits_by_remaining(length + 1);
    py::array_t<std::uint64_t> subset_prunes_by_remaining(length + 1);
    py::array_t<std::uint64_t> relaxation_calls_by_remaining(length + 1);
    py::array_t<std::uint64_t> relaxation_cells_by_remaining(length + 1);
    py::array_t<std::uint64_t> relaxation_prunes_by_remaining(length + 1);
    py::array_t<std::uint64_t> relaxation_requested_planes_by_remaining(length + 1);
    py::array_t<std::uint64_t> relaxation_executed_planes_by_remaining(length + 1);
    py::array_t<std::uint64_t> extend_cells_by_remaining(length + 1);
    py::array_t<std::uint64_t> prefix_kabsch_calls_by_remaining(length + 1);
    py::array_t<std::uint64_t> prefix_kabsch_prunes_by_remaining(length + 1);
    py::array_t<std::uint64_t> candidate_count_histogram(
        static_cast<py::ssize_t>(length) * length + 1
    );
    py::array_t<double> search_seconds_by_k(length + 1);
    for (int remaining = 0; remaining <= length; ++remaining) {
        const std::size_t index = static_cast<std::size_t>(remaining);
        candidate_visits_by_remaining.mutable_data()[index] = 0;
        subset_prunes_by_remaining.mutable_data()[index] = 0;
        relaxation_calls_by_remaining.mutable_data()[index] = 0;
        relaxation_cells_by_remaining.mutable_data()[index] = 0;
        relaxation_prunes_by_remaining.mutable_data()[index] = 0;
        relaxation_requested_planes_by_remaining.mutable_data()[index] = 0;
        relaxation_executed_planes_by_remaining.mutable_data()[index] = 0;
        extend_cells_by_remaining.mutable_data()[index] = 0;
        prefix_kabsch_calls_by_remaining.mutable_data()[index] = 0;
        prefix_kabsch_prunes_by_remaining.mutable_data()[index] = 0;
        search_seconds_by_k.mutable_data()[index] = 0.0;
        for (const DepthProfile& profile : depth_profiles) {
            candidate_visits_by_remaining.mutable_data()[index]
                += profile.candidate_visits[index];
            subset_prunes_by_remaining.mutable_data()[index]
                += profile.subset_prunes[index];
            relaxation_calls_by_remaining.mutable_data()[index]
                += profile.relaxation_calls[index];
            relaxation_cells_by_remaining.mutable_data()[index]
                += profile.relaxation_cells[index];
            relaxation_prunes_by_remaining.mutable_data()[index]
                += profile.relaxation_prunes[index];
            relaxation_requested_planes_by_remaining.mutable_data()[index]
                += profile.relaxation_requested_planes[index];
            relaxation_executed_planes_by_remaining.mutable_data()[index]
                += profile.relaxation_executed_planes[index];
            extend_cells_by_remaining.mutable_data()[index]
                += profile.extend_cells[index];
            prefix_kabsch_calls_by_remaining.mutable_data()[index]
                += profile.prefix_kabsch_calls[index];
            prefix_kabsch_prunes_by_remaining.mutable_data()[index]
                += profile.prefix_kabsch_prunes[index];
            search_seconds_by_k.mutable_data()[index]
                += profile.search_seconds_by_k[index];
        }
    }
    for (std::size_t count = 0;
         count <= static_cast<std::size_t>(length) * length;
         ++count) {
        candidate_count_histogram.mutable_data()[count] = 0;
        for (const DepthProfile& profile : depth_profiles) {
            candidate_count_histogram.mutable_data()[count]
                += profile.candidate_count_histogram[count];
        }
    }
    py::dict result;
    result["full_rmsd"] = std::move(full_rmsd);
    result["full_objective"] = std::move(full_objective);
    result["full_seconds"] = std::move(full_seconds);
    result["local_rmsd"] = std::move(local_rmsd);
    result["local_objective"] = std::move(local_objective);
    result["local_matches"] = std::move(local_matches);
    result["local_iterations_used"] = std::move(local_iterations_used);
    result["local_seconds"] = std::move(local_seconds);
    result["initial_rmsd"] = std::move(initial_rmsd);
    result["initial_objective"] = std::move(initial_objective);
    result["initial_matches"] = std::move(initial_matches);
    result["initial_source"] = std::move(initial_source);
    result["best_rmsd"] = std::move(best_rmsd);
    result["best_objective"] = std::move(best_objective);
    result["best_matches"] = std::move(best_matches);
    result["exact_complete"] = std::move(exact_complete);
    result["search_nodes"] = std::move(search_nodes);
    result["bound_prunes"] = std::move(bound_prunes);
    result["subset_prunes"] = std::move(subset_prunes);
    result["leaves"] = std::move(leaves);
    result["candidates"] = std::move(candidates);
    result["relaxation_calls"] = std::move(relaxation_calls);
    result["relaxation_cells"] = std::move(relaxation_cells);
    result["relaxation_initialized_cells"]
        = std::move(relaxation_initialized_cells);
    result["relaxation_prunes"] = std::move(relaxation_prunes);
    result["incumbent_updates"] = std::move(incumbent_updates);
    result["leaf_refits"] = std::move(leaf_refits);
    result["prefix_kabsch_calls"] = std::move(prefix_kabsch_calls);
    result["prefix_jacobi_calls"] = std::move(prefix_jacobi_calls);
    result["prefix_rotation_skips"] = std::move(prefix_rotation_skips);
    result["prefix_second_rotation_skips"]
        = std::move(prefix_second_rotation_skips);
    result["prefix_algebraic_prunes"] = std::move(prefix_algebraic_prunes);
    result["prefix_second_sweeps"] = std::move(prefix_second_sweeps);
    result["prefix_first_sweep_prunes"]
        = std::move(prefix_first_sweep_prunes);
    result["prefix_second_sweep_prunes"]
        = std::move(prefix_second_sweep_prunes);
    result["prefix_kabsch_prunes"] = std::move(prefix_kabsch_prunes);
    result["extend_cells"] = std::move(extend_cells);
    result["ordering_trivial"] = std::move(ordering_trivial);
    result["ordering_insertion"] = std::move(ordering_insertion);
    result["ordering_bitset"] = std::move(ordering_bitset);
    result["distortion_rows_materialized"]
        = std::move(distortion_rows_materialized);
    result["distortion_full_materializations"]
        = std::move(distortion_full_materializations);
    result["candidate_visits_by_remaining"]
        = std::move(candidate_visits_by_remaining);
    result["subset_prunes_by_remaining"]
        = std::move(subset_prunes_by_remaining);
    result["relaxation_calls_by_remaining"]
        = std::move(relaxation_calls_by_remaining);
    result["relaxation_cells_by_remaining"]
        = std::move(relaxation_cells_by_remaining);
    result["relaxation_prunes_by_remaining"]
        = std::move(relaxation_prunes_by_remaining);
    result["relaxation_requested_planes_by_remaining"]
        = std::move(relaxation_requested_planes_by_remaining);
    result["relaxation_executed_planes_by_remaining"]
        = std::move(relaxation_executed_planes_by_remaining);
    result["extend_cells_by_remaining"]
        = std::move(extend_cells_by_remaining);
    result["prefix_kabsch_calls_by_remaining"]
        = std::move(prefix_kabsch_calls_by_remaining);
    result["prefix_kabsch_prunes_by_remaining"]
        = std::move(prefix_kabsch_prunes_by_remaining);
    result["candidate_count_histogram"] = std::move(candidate_count_histogram);
    result["search_seconds_by_k"] = std::move(search_seconds_by_k);
    result["setup_seconds"] = std::move(setup_seconds);
    result["search_seconds"] = std::move(search_seconds);
    result["exact_seconds"] = std::move(exact_seconds);
    result["best_correspondence"] = std::move(best_correspondence);
    py::array_t<std::uint64_t> output_group_offsets(
        static_cast<py::ssize_t>(group_offsets.size())
    );
    for (std::size_t index = 0; index < group_offsets.size(); ++index) {
        output_group_offsets.mutable_data()[index]
            = static_cast<std::uint64_t>(group_offsets[index]);
    }
    py::array_t<std::int32_t> output_group_lengths(
        static_cast<py::ssize_t>(groups.size())
    );
    py::array_t<std::int32_t> output_group_pair_counts(
        static_cast<py::ssize_t>(groups.size())
    );
    py::array_t<std::int32_t> output_minimum_matches(
        static_cast<py::ssize_t>(groups.size())
    );
    for (std::size_t index = 0; index < groups.size(); ++index) {
        output_group_lengths.mutable_data()[index] = groups[index].length;
        output_group_pair_counts.mutable_data()[index] = groups[index].pair_count;
        output_minimum_matches.mutable_data()[index] = groups[index].min_matches;
    }
    result["group_offsets"] = std::move(output_group_offsets);
    result["group_lengths"] = std::move(output_group_lengths);
    result["group_pair_counts"] = std::move(output_group_pair_counts);
    result["minimum_matches_by_group"] = output_minimum_matches;
    if (groups.size() == 1) {
        result["minimum_matches"] = groups.front().min_matches;
    } else {
        result["minimum_matches"] = std::move(output_minimum_matches);
    }
    result["threads"] = threads;
    return result;
}


}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
