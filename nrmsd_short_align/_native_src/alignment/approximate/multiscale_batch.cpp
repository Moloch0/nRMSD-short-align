#include "spectral/spectral_internal.hpp"
#include "common/batch_io.hpp"

#include <algorithm>

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

static py::dict align_approximate_cross_batch_impl(
    const CoordinateArray& query_coordinates,
    const CoordinateArray& target_coordinates,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> left,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> right,
    const CoordinateArray& query_token_centroids,
    const CoordinateArray& target_token_centroids,
    const CoordinateArray& query_token_axes,
    const CoordinateArray& target_token_axes,
    const CoordinateArray& query_token_descriptors,
    const CoordinateArray& target_token_descriptors,
    const CoordinateArray& query_token_weights,
    const CoordinateArray& target_token_weights,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_lengths,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_lengths,
    const CoordinateArray& scales,
    int min_matches,
    int match_limit,
    const std::string& support_pair_mode_name,
    const std::string& pose_generator_name,
    const std::string& pose_ranking_name,
    int pose_budget,
    int density_tables,
    int density_projections,
    double density_width,
    double kabsch_length_prior,
    int correspondence_budget,
    int refinement_iterations,
    int num_threads,
    const std::string& refinement_quotient_mode,
    const std::string& kabsch_sse_mode,
    const std::string& kabsch_batch_mode,
    bool diagnostics,
    py::object audit_reference_codes_object,
    bool use_band,
    const std::string& execution_mode,
    const std::string& correspondence_mode
) {
    const SupportPairMode support_pair_mode =
        parse_support_pair_mode(support_pair_mode_name);
    const PoseGeneratorMode pose_generator =
        parse_pose_generator_mode(pose_generator_name);
    const PoseRankingMode pose_ranking =
        parse_pose_ranking_mode(pose_ranking_name);
    if (
        refinement_quotient_mode != "online"
        && refinement_quotient_mode != "batch"
    ) {
        throw std::invalid_argument(
            "refinement_quotient_mode must be online or batch"
        );
    }
    const bool batch_refinement_quotient =
        refinement_quotient_mode == "batch";
    if (kabsch_sse_mode != "eager" && kabsch_sse_mode != "deferred") {
        throw std::invalid_argument(
            "kabsch_sse_mode must be eager or deferred"
        );
    }
    const bool defer_terminal_sse = kabsch_sse_mode == "deferred";
    if (kabsch_batch_mode != "scalar" && kabsch_batch_mode != "lane") {
        throw std::invalid_argument(
            "kabsch_batch_mode must be scalar or lane"
        );
    }
    const bool use_kabsch_lane_batch = kabsch_batch_mode == "lane";
    if (
        execution_mode != "pair_static"
        && execution_mode != "target_query"
    ) {
        throw std::invalid_argument(
            "execution_mode must be pair_static or target_query"
        );
    }
    if (
        correspondence_mode != "ordered"
        && correspondence_mode != "gapless"
    ) {
        throw std::invalid_argument(
            "correspondence_mode must be ordered or gapless"
        );
    }
    if (
        pose_generator == PoseGeneratorMode::Kabsch
        && support_pair_mode != SupportPairMode::EqualLength
    ) {
        throw std::invalid_argument(
            "ordered Kabsch requires support_pair_mode=equal_length"
        );
    }
    if (
        query_coordinates.ndim() != 3
        || target_coordinates.ndim() != 3
        || query_coordinates.shape(2) != 3
        || target_coordinates.shape(2) != 3
        || left.ndim() != 1
        || right.ndim() != 1
        || left.shape(0) != right.shape(0)
    ) {
        throw std::invalid_argument("invalid cross-batch coordinates or pairs");
    }
    const int query_node_count = static_cast<int>(query_coordinates.shape(0));
    const int target_node_count = static_cast<int>(target_coordinates.shape(0));
    const int query_length = static_cast<int>(query_coordinates.shape(1));
    const int target_length = static_cast<int>(target_coordinates.shape(1));
    const int pair_count = static_cast<int>(left.shape(0));
    py::array_t<
        std::uint64_t,
        py::array::c_style | py::array::forcecast
    > audit_reference_codes;
    const std::uint64_t* audit_reference_code_data = nullptr;
    if (!audit_reference_codes_object.is_none()) {
        audit_reference_codes = py::cast<py::array_t<
            std::uint64_t,
            py::array::c_style | py::array::forcecast
        >>(audit_reference_codes_object);
        if (
            audit_reference_codes.ndim() != 1
            || audit_reference_codes.shape(0) != pair_count
        ) {
            throw std::invalid_argument(
                "audit_reference_codes must have shape (pair_count,)"
            );
        }
        audit_reference_code_data = audit_reference_codes.data();
    }
    if (query_length > 32 || target_length > 32) {
        throw std::invalid_argument("multiscale seed alignment supports length <= 32");
    }
    if (
        query_token_centroids.ndim() != 3
        || query_token_centroids.shape(0) != query_node_count
        || query_token_centroids.shape(2) != 3
        || target_token_centroids.ndim() != 3
        || target_token_centroids.shape(0) != target_node_count
        || target_token_centroids.shape(2) != 3
    ) {
        throw std::invalid_argument("invalid token centroids");
    }
    const int query_token_count = static_cast<int>(query_token_centroids.shape(1));
    const int target_token_count = static_cast<int>(target_token_centroids.shape(1));
    const bool query_per_node_weights = query_token_weights.ndim() == 2;
    const bool target_per_node_weights = target_token_weights.ndim() == 2;
    const bool query_per_node_intervals = query_token_starts.ndim() == 2;
    const bool target_per_node_intervals = target_token_starts.ndim() == 2;
    const auto validate_token_bank = [](
        int node_count,
        int structure_length,
        int token_count,
        const CoordinateArray& axes,
        const CoordinateArray& descriptors,
        const CoordinateArray& weights,
        const auto& starts,
        const auto& lengths,
        bool per_node_weights,
        bool per_node_intervals
    ) {
        if (
            axes.ndim() != 4
            || axes.shape(0) != node_count
            || axes.shape(1) != token_count
            || axes.shape(2) != 3
            || axes.shape(3) != 3
            || descriptors.ndim() != 3
            || descriptors.shape(0) != node_count
            || descriptors.shape(1) != token_count
            || descriptors.shape(2) != 3
            || (!per_node_weights && (
                weights.ndim() != 1 || weights.shape(0) != token_count
            ))
            || (per_node_weights && (
                weights.shape(0) != node_count || weights.shape(1) != token_count
            ))
            || lengths.ndim() != starts.ndim()
            || (!per_node_intervals && (
                starts.ndim() != 1
                || starts.shape(0) != token_count
                || lengths.shape(0) != token_count
            ))
            || (per_node_intervals && (
                starts.shape(0) != node_count
                || starts.shape(1) != token_count
                || lengths.shape(0) != node_count
                || lengths.shape(1) != token_count
            ))
        ) {
            throw std::invalid_argument("inconsistent multiscale token bank");
        }
        const std::int16_t* all_starts = starts.data();
        const std::int16_t* all_lengths = lengths.data();
        for (int node = 0; node < (per_node_intervals ? node_count : 1); ++node) {
            const std::int16_t* node_starts = all_starts
                + static_cast<std::size_t>(node) * token_count;
            const std::int16_t* node_lengths = all_lengths
                + static_cast<std::size_t>(node) * token_count;
            for (int token = 0; token < token_count; ++token) {
                if (
                    node_lengths[token] < 3
                    || node_starts[token] < 0
                    || node_starts[token] + node_lengths[token] > structure_length
                ) {
                    throw std::invalid_argument("invalid multiscale interval");
                }
            }
        }
    };
    validate_token_bank(
        query_node_count, query_length, query_token_count,
        query_token_axes, query_token_descriptors, query_token_weights,
        query_token_starts, query_token_lengths,
        query_per_node_weights, query_per_node_intervals
    );
    validate_token_bank(
        target_node_count, target_length, target_token_count,
        target_token_axes, target_token_descriptors, target_token_weights,
        target_token_starts, target_token_lengths,
        target_per_node_weights, target_per_node_intervals
    );
    validate_batch_match_range(
        scales, std::min(query_length, target_length), min_matches, match_limit
    );
    if (
        !(kabsch_length_prior >= 0.0)
        || !std::isfinite(kabsch_length_prior)
        || pose_budget < 0
        || correspondence_budget < 0
        || density_tables < 0
        || density_tables > 8
        || density_projections <= 0
        || density_projections > 6
        || !(density_width > 0.0)
        || !std::isfinite(density_width)
        || refinement_iterations < 0
    ) {
        throw std::invalid_argument("invalid multiscale seed configuration");
    }
    if (pose_ranking == PoseRankingMode::None && pose_budget != 0) {
        throw std::invalid_argument(
            "pose_budget must be zero when pose_ranking=none"
        );
    }
    validate_finite(query_coordinates, "query_coordinates");
    validate_finite(target_coordinates, "target_coordinates");
    validate_finite(query_token_centroids, "query_token_centroids");
    validate_finite(target_token_centroids, "target_token_centroids");
    validate_finite(query_token_axes, "query_token_axes");
    validate_finite(target_token_axes, "target_token_axes");
    validate_finite(query_token_descriptors, "query_token_descriptors");
    validate_finite(target_token_descriptors, "target_token_descriptors");
    validate_finite(query_token_weights, "query_token_weights");
    validate_finite(target_token_weights, "target_token_weights");
    validate_finite(scales, "scales");
    const std::int16_t* query_start_data = query_token_starts.data();
    const std::int16_t* target_start_data = target_token_starts.data();
    const std::int16_t* query_length_data = query_token_lengths.data();
    const std::int16_t* target_length_data = target_token_lengths.data();
    const std::int32_t* left_data = left.data();
    const std::int32_t* right_data = right.data();
    for (int pair = 0; pair < pair_count; ++pair) {
        if (
            left_data[pair] < 0 || left_data[pair] >= query_node_count
            || right_data[pair] < 0 || right_data[pair] >= target_node_count
        ) {
            throw std::invalid_argument("invalid cross-batch pair indices");
        }
    }

    struct TargetQueryTask {
        int begin = 0;
        int end = 0;
        int target = 0;
    };
    std::vector<TargetQueryTask> target_tasks;
    if (execution_mode == "target_query") {
        target_tasks.reserve(static_cast<std::size_t>(target_node_count));
        int task_begin = 0;
        while (task_begin < pair_count) {
            const int target = right_data[task_begin];
            int task_end = task_begin + 1;
            while (task_end < pair_count && right_data[task_end] == target) {
                ++task_end;
            }
            if (task_end < pair_count && right_data[task_end] < target) {
                throw std::invalid_argument(
                    "target_query execution requires right indices in "
                    "nondecreasing order"
                );
            }
            target_tasks.push_back({task_begin, task_end, target});
            task_begin = task_end;
        }
        std::stable_sort(
            target_tasks.begin(),
            target_tasks.end(),
            [](const TargetQueryTask& first, const TargetQueryTask& second) {
                const int first_size = first.end - first.begin;
                const int second_size = second.end - second.begin;
                if (first_size != second_size) {
                    return first_size > second_size;
                }
                return first.target < second.target;
            }
        );
    }

    const Scalar* query_coordinate_data = query_coordinates.data();
    const Scalar* target_coordinate_data = target_coordinates.data();
    const Scalar* query_centroid_data = query_token_centroids.data();
    const Scalar* target_centroid_data = target_token_centroids.data();
    const Scalar* query_axes_data = query_token_axes.data();
    const Scalar* target_axes_data = target_token_axes.data();
    const Scalar* query_descriptor_data = query_token_descriptors.data();
    const Scalar* target_descriptor_data = target_token_descriptors.data();
    const Scalar* query_weight_data = query_token_weights.data();
    const Scalar* target_weight_data = target_token_weights.data();
    const Scalar* scale_data = scales.data();
    ApproximateBatchOutputs<std::uint16_t> batch_outputs(
        pair_count, refinement_iterations, diagnostics,
        audit_reference_code_data != nullptr
    );
    const auto write_pair = [&](int pair, const ApproximatePairOutput& output) {
        batch_outputs.write(pair, output);
    };
    const int work_items = execution_mode == "target_query"
        ? static_cast<int>(target_tasks.size())
        : pair_count;
    const int threads = resolve_threads(num_threads, work_items);
    std::vector<SpectralApproxWorkspace> workspaces(
        static_cast<std::size_t>(threads)
    );
    std::vector<double> worker_active_seconds(
        static_cast<std::size_t>(threads),
        0.0
    );
    const auto execute_pair = [&] (
        int pair,
        SpectralApproxWorkspace& workspace
    ) {
        try {
                const int query_node = left_data[pair];
                const int target_node = right_data[pair];
                const Scalar* query = query_coordinate_data
                    + static_cast<std::size_t>(query_node) * query_length * 3;
                const Scalar* target = target_coordinate_data
                    + static_cast<std::size_t>(target_node) * target_length * 3;
                if (
                    query_length == target_length
                    && min_matches == query_length
                ) {
                    const auto fit_started = diagnostics
                        ? std::chrono::steady_clock::now()
                        : std::chrono::steady_clock::time_point{};
                    const std::uint32_t full_mask = query_length == 32
                        ? std::numeric_limits<std::uint32_t>::max()
                        : (std::uint32_t{1} << query_length) - 1;
                    const FitResult fitted = fit_correspondence_masks(
                        query,
                        target,
                        full_mask,
                        full_mask,
                        query_length,
                        true
                    );
                    ApproximatePairOutput output;
                    output.rmsd = std::sqrt(
                        static_cast<double>(fitted.sse) / query_length
                    );
                    output.objective = output.rmsd / scale_data[query_length];
                    output.code = correspondence_mode == "gapless"
                        ? encode_gapless_correspondence(0, 0, query_length)
                        : 0;
                    output.matched_length = query_length;
                    output.raw_unique_count = 1;
                    output.evaluated_pose_count = 0;
                    output.retained_correspondence_count = 1;
                    output.converged_correspondence_count = 1;
                    if (diagnostics) {
                        output.raw_kabsch_seconds =
                            std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - fit_started
                            ).count();
                        if (refinement_iterations > 0) {
                            std::fill_n(
                                batch_outputs.refinement_dp_round_data
                                    + static_cast<std::size_t>(pair)
                                        * refinement_iterations,
                                refinement_iterations,
                                std::uint16_t{0}
                            );
                            std::fill_n(
                                batch_outputs.refinement_kabsch_round_data
                                    + static_cast<std::size_t>(pair)
                                        * refinement_iterations,
                                refinement_iterations,
                                std::uint16_t{0}
                            );
                        }
                    }
                    if (audit_reference_code_data != nullptr) {
                        const std::uint8_t reference_hit =
                            audit_reference_code_data[pair] == 0 ? 1 : 0;
                        std::fill_n(
                            batch_outputs.minimum_objective_code_round_data
                                + static_cast<std::size_t>(pair)
                                    * batch_outputs.audit_round_count,
                            batch_outputs.audit_round_count,
                            std::uint64_t{0}
                        );
                        std::fill_n(
                            batch_outputs.reference_hit_round_data
                                + static_cast<std::size_t>(pair)
                                    * batch_outputs.audit_round_count,
                            batch_outputs.audit_round_count,
                            reference_hit
                        );
                    }
                    write_pair(pair, output);
                    return;
                }
                const Scalar* query_weights = query_weight_data
                    + (query_per_node_weights
                        ? static_cast<std::size_t>(query_node) * query_token_count
                        : 0);
                const Scalar* target_weights = target_weight_data
                    + (target_per_node_weights
                        ? static_cast<std::size_t>(target_node) * target_token_count
                        : 0);
                const std::int16_t* query_starts = query_start_data
                    + (query_per_node_intervals
                        ? static_cast<std::size_t>(query_node) * query_token_count
                        : 0);
                const std::int16_t* target_starts = target_start_data
                    + (target_per_node_intervals
                        ? static_cast<std::size_t>(target_node) * target_token_count
                        : 0);
                const std::int16_t* query_lengths = query_length_data
                    + (query_per_node_intervals
                        ? static_cast<std::size_t>(query_node) * query_token_count
                        : 0);
                const std::int16_t* target_lengths = target_length_data
                    + (target_per_node_intervals
                        ? static_cast<std::size_t>(target_node) * target_token_count
                        : 0);
                const auto pose_generation_started = diagnostics
                    ? std::chrono::steady_clock::now()
                    : std::chrono::steady_clock::time_point{};
                workspace.candidates.clear();
                workspace.candidates.reserve(
                    static_cast<std::size_t>(query_token_count)
                        * target_token_count
                );
                if (pose_generator == PoseGeneratorMode::Pca) {
                    append_marginal_pca_pose_candidates(
                        query,
                        query_length,
                        target_length,
                        query_node,
                        target_node,
                        query_token_count,
                        target_token_count,
                        query_centroid_data,
                        target_centroid_data,
                        query_axes_data,
                        target_axes_data,
                        query_descriptor_data,
                        target_descriptor_data,
                        query_weights,
                        target_weights,
                        query_starts,
                        target_starts,
                        query_lengths,
                        target_lengths,
                        support_pair_mode,
                        use_band,
                        query_length - min_matches,
                        target_length - min_matches,
                        0,
                        pose_ranking != PoseRankingMode::None,
                        pose_ranking == PoseRankingMode::Density,
                        workspace
                    );
                } else {
                    append_ordered_kabsch_pose_candidates(
                        query,
                        target,
                        query_length,
                        target_length,
                        query_node,
                        target_node,
                        query_token_count,
                        target_token_count,
                        query_centroid_data,
                        target_centroid_data,
                        query_descriptor_data,
                        target_descriptor_data,
                        query_weights,
                        target_weights,
                        query_starts,
                        target_starts,
                        query_lengths,
                        target_lengths,
                        use_band,
                        query_length - min_matches,
                        target_length - min_matches,
                        0,
                        kabsch_length_prior,
                        pose_ranking != PoseRankingMode::None,
                        pose_ranking == PoseRankingMode::Density,
                        workspace
                    );
                }
                const double pose_generation_seconds = diagnostics
                    ? std::chrono::duration<double>(
                        std::chrono::steady_clock::now()
                        - pose_generation_started
                    ).count()
                    : 0.0;
                ApproximatePairOutput output;
                if (correspondence_mode == "gapless") {
                    output = evaluate_gapless_approximate_pose_candidates(
                        query,
                        target,
                        query_length,
                        target_length,
                        scale_data,
                        min_matches,
                        match_limit,
                        pose_ranking,
                        pose_budget,
                        density_tables,
                        density_projections,
                        density_width,
                        correspondence_budget,
                        refinement_iterations,
                        workspace
                    );
                } else {
                    output = evaluate_approximate_pose_candidates(
                        query,
                        target,
                        query_length,
                        target_length,
                        scale_data,
                        min_matches,
                        match_limit,
                        pose_ranking,
                        pose_budget,
                        density_tables,
                        density_projections,
                        density_width,
                        correspondence_budget,
                        refinement_iterations,
                        batch_refinement_quotient,
                        defer_terminal_sse,
                        use_kabsch_lane_batch,
                        diagnostics,
                        diagnostics && refinement_iterations > 0
                            ? batch_outputs.refinement_dp_round_data
                                + static_cast<std::size_t>(pair)
                                    * refinement_iterations
                            : nullptr,
                        diagnostics && refinement_iterations > 0
                            ? batch_outputs.refinement_kabsch_round_data
                                + static_cast<std::size_t>(pair)
                                    * refinement_iterations
                            : nullptr,
                        audit_reference_code_data != nullptr,
                        audit_reference_code_data != nullptr
                            ? audit_reference_code_data[pair]
                            : std::uint64_t{0},
                        audit_reference_code_data != nullptr
                            ? batch_outputs.minimum_objective_code_round_data
                                + static_cast<std::size_t>(pair)
                                    * batch_outputs.audit_round_count
                            : nullptr,
                        audit_reference_code_data != nullptr
                            ? batch_outputs.reference_hit_round_data
                                + static_cast<std::size_t>(pair)
                                    * batch_outputs.audit_round_count
                            : nullptr,
                        workspace
                    );
                }
                output.pose_generation_seconds = pose_generation_seconds;
                write_pair(pair, output);
        } catch (...) {
            batch_outputs.write_error(pair);
        }
    };
    const auto started = std::chrono::steady_clock::now();
    {
        py::gil_scoped_release release;
        if (execution_mode == "target_query") {
            const int task_count = static_cast<int>(target_tasks.size());
#pragma omp parallel num_threads(threads) if (task_count > 1)
            {
#ifdef _OPENMP
                const int thread_index = omp_get_thread_num();
#else
                const int thread_index = 0;
#endif
                SpectralApproxWorkspace& workspace =
                    workspaces[static_cast<std::size_t>(thread_index)];
#pragma omp for schedule(dynamic, 1)
                for (int task_index = 0; task_index < task_count; ++task_index) {
                    const auto task_started = std::chrono::steady_clock::now();
                    const TargetQueryTask& task =
                        target_tasks[static_cast<std::size_t>(task_index)];
                    for (int pair = task.begin; pair < task.end; ++pair) {
                        execute_pair(pair, workspace);
                    }
                    worker_active_seconds[static_cast<std::size_t>(thread_index)]
                        += std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - task_started
                        ).count();
                }
            }
        } else {
#pragma omp parallel for schedule(static) num_threads(threads) if (pair_count > 1)
            for (int pair = 0; pair < pair_count; ++pair) {
#ifdef _OPENMP
                const int thread_index = omp_get_thread_num();
#else
                const int thread_index = 0;
#endif
                execute_pair(
                    pair,
                    workspaces[static_cast<std::size_t>(thread_index)]
                );
            }
        }
    }
    const double elapsed_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started
    ).count();
    const double worker_active_total = std::accumulate(
        worker_active_seconds.begin(),
        worker_active_seconds.end(),
        0.0
    );
    const double maximum_worker_active = worker_active_seconds.empty()
        ? 0.0
        : *std::max_element(
            worker_active_seconds.begin(),
            worker_active_seconds.end()
        );
    const double worker_capacity = elapsed_seconds * threads;
    py::dict result = batch_outputs.result(
        elapsed_seconds, pair_count, threads
    );
    result["execution_mode"] = execution_mode;
    result["target_query_tasks"] = static_cast<int>(target_tasks.size());
    result["worker_active_seconds"] = worker_active_total;
    result["worker_capacity_seconds"] = worker_capacity;
    result["parallel_efficiency"] = worker_capacity > 0.0
        ? worker_active_total / worker_capacity
        : 0.0;
    result["max_worker_active_seconds"] = maximum_worker_active;
    result["tail_seconds"] = std::max(
        0.0,
        elapsed_seconds - maximum_worker_active
    );
    result["support_pair_mode"] = support_pair_mode_name;
    result["use_band"] = use_band;
    result["pose_generator"] = pose_generator_name;
    result["pose_ranking"] = pose_ranking_name;
    result["pose_budget"] = pose_budget;
    result["correspondence_budget"] = correspondence_budget;
    result["kabsch_length_prior"] = kabsch_length_prior;
    result["refinement_iterations"] = refinement_iterations;
    result["refinement_quotient_mode"] = refinement_quotient_mode;
    result["kabsch_sse_mode"] = kabsch_sse_mode;
    result["kabsch_batch_mode"] = kabsch_batch_mode;
    result["diagnostics"] = diagnostics;
    result["round_audit_enabled"] = audit_reference_code_data != nullptr;
    result["correspondence_mode"] = correspondence_mode;
    return result;
}

py::dict align_approximate_cross_batch_native(
    const CoordinateArray& query_coordinates,
    const CoordinateArray& target_coordinates,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> left,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> right,
    const CoordinateArray& query_token_centroids,
    const CoordinateArray& target_token_centroids,
    const CoordinateArray& query_token_axes,
    const CoordinateArray& target_token_axes,
    const CoordinateArray& query_token_descriptors,
    const CoordinateArray& target_token_descriptors,
    const CoordinateArray& query_token_weights,
    const CoordinateArray& target_token_weights,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_lengths,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_lengths,
    const CoordinateArray& scales,
    int min_matches,
    const std::string& support_pair_mode_name,
    const std::string& pose_generator_name,
    const std::string& pose_ranking_name,
    int pose_budget,
    int density_tables,
    int density_projections,
    double density_width,
    double kabsch_length_prior,
    int correspondence_budget,
    int refinement_iterations,
    int num_threads,
    const std::string& refinement_quotient_mode,
    const std::string& kabsch_sse_mode,
    const std::string& kabsch_batch_mode,
    bool diagnostics,
    py::object audit_reference_codes_object,
    bool use_band,
    const std::string& execution_mode,
    const std::string& correspondence_mode
) {
    if (
        query_coordinates.ndim() != 3
        || target_coordinates.ndim() != 3
        || scales.ndim() != 1
    ) {
        throw std::invalid_argument(
            "coordinates and scales must have their documented dimensions"
        );
    }
    const int match_limit = std::min({
        static_cast<int>(query_coordinates.shape(1)),
        static_cast<int>(target_coordinates.shape(1)),
        static_cast<int>(scales.shape(0)) - 1,
    });
    return align_approximate_cross_batch_impl(
        query_coordinates, target_coordinates, std::move(left), std::move(right),
        query_token_centroids, target_token_centroids,
        query_token_axes, target_token_axes,
        query_token_descriptors, target_token_descriptors,
        query_token_weights, target_token_weights,
        query_token_starts, target_token_starts,
        query_token_lengths, target_token_lengths,
        scales, min_matches, match_limit, support_pair_mode_name,
        pose_generator_name, pose_ranking_name, pose_budget, density_tables,
        density_projections, density_width, kabsch_length_prior,
        correspondence_budget, refinement_iterations, num_threads,
        refinement_quotient_mode, kabsch_sse_mode, kabsch_batch_mode,
        diagnostics, std::move(audit_reference_codes_object), use_band,
        execution_mode, correspondence_mode
    );
}

py::dict align_approximate_batch_native(
    const CoordinateArray& coordinates,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> left,
    py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> right,
    const CoordinateArray& token_centroids,
    const CoordinateArray& token_axes,
    const CoordinateArray& token_descriptors,
    const CoordinateArray& token_weights,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> token_lengths,
    const CoordinateArray& scales,
    int min_matches,
    const std::string& support_pair_mode_name,
    const std::string& pose_generator_name,
    const std::string& pose_ranking_name,
    int pose_budget,
    int density_tables,
    int density_projections,
    double density_width,
    double kabsch_length_prior,
    int correspondence_budget,
    int refinement_iterations,
    int num_threads,
    const std::string& refinement_quotient_mode,
    const std::string& kabsch_sse_mode,
    const std::string& kabsch_batch_mode,
    bool diagnostics,
    py::object audit_reference_codes_object,
    bool use_band
) {
    const ApproximateBatchDimensions dimensions =
        validate_batch_coordinates_and_pairs(coordinates, left, right);
    validate_batch_pair_indices(
        left.data(), right.data(), dimensions.pair_count, dimensions.node_count
    );
    return align_approximate_cross_batch_native(
        coordinates, coordinates, left, right,
        token_centroids, token_centroids,
        token_axes, token_axes,
        token_descriptors, token_descriptors,
        token_weights, token_weights,
        token_starts, token_starts,
        token_lengths, token_lengths,
        scales, min_matches,
        support_pair_mode_name, pose_generator_name, pose_ranking_name,
        pose_budget, density_tables, density_projections, density_width,
        kabsch_length_prior, correspondence_budget, refinement_iterations,
        num_threads, refinement_quotient_mode, kabsch_sse_mode,
        kabsch_batch_mode, diagnostics, audit_reference_codes_object, use_band,
        "pair_static", "ordered"
    );
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
