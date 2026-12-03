#include "internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

py::dict align_exact_cross_batch(
    py::list queries,
    py::list targets,
    py::array_t<double, py::array::c_style | py::array::forcecast> scales,
    IntArray min_matches,
    int local_iterations,
    std::uint64_t max_nodes,
    double max_seconds,
    int num_threads
) {
    const py::ssize_t pair_count = queries.size();
    if (targets.size() != pair_count) {
        throw std::invalid_argument("queries and targets must have equal sizes");
    }
    if (min_matches.ndim() != 1 || min_matches.shape(0) != pair_count) {
        throw std::invalid_argument(
            "min_matches must be one-dimensional with one value per pair"
        );
    }
    if (local_iterations <= 0) {
        throw std::invalid_argument("local_iterations must be positive");
    }
    if (!std::isfinite(max_seconds) || max_seconds < 0.0) {
        throw std::invalid_argument("max_seconds must be finite and nonnegative");
    }

    struct PairInput {
        CoordinateArray query;
        CoordinateArray target;
        int query_length = 0;
        int target_length = 0;
        int minimum = 0;
    };
    if (scales.ndim() != 1) {
        throw std::invalid_argument("scales must be one-dimensional");
    }
    std::vector<float> scale_values(
        static_cast<std::size_t>(scales.shape(0)), 1.0F
    );
    std::vector<PairInput> inputs(static_cast<std::size_t>(pair_count));
    for (py::ssize_t pair = 0; pair < pair_count; ++pair) {
        PairInput& input = inputs[static_cast<std::size_t>(pair)];
        input.query = py::cast<CoordinateArray>(queries[pair]);
        input.target = py::cast<CoordinateArray>(targets[pair]);
        const auto validate_pair_coordinates = [](const CoordinateArray& values) {
            if (
                values.ndim() != 2
                || values.shape(0) <= 0
                || values.shape(1) != 3
            ) {
                throw std::invalid_argument(
                    "queries and targets must each have shape (length, 3)"
                );
            }
            for (py::ssize_t index = 0; index < values.size(); ++index) {
                if (!std::isfinite(values.data()[index])) {
                    throw std::invalid_argument(
                        "query and target coordinates must be finite"
                    );
                }
            }
        };
        validate_pair_coordinates(input.query);
        validate_pair_coordinates(input.target);
        input.query_length = static_cast<int>(input.query.shape(0));
        input.target_length = static_cast<int>(input.target.shape(0));
        if (
            input.query_length > exact_max_length
            || input.target_length > exact_max_length
        ) {
            throw std::invalid_argument(
                "exact alignment requires both chain lengths <= 25"
            );
        }
        const int maximum = std::min(
            input.query_length, input.target_length
        );
        input.minimum = min_matches.data()[pair];
        if (input.minimum < 1 || input.minimum > maximum) {
            throw std::invalid_argument(
                "min_matches contains an infeasible value"
            );
        }
        if (scales.shape(0) <= maximum) {
            throw std::invalid_argument(
                "scales must contain indices through every maximum match length"
            );
        }
        for (int length = input.minimum; length <= maximum; ++length) {
            const double value = scales.data()[length];
            if (!(value > 0.0) || !std::isfinite(value)) {
                throw std::invalid_argument(
                    "legal normalization scales must be finite and positive"
                );
            }
            scale_values[static_cast<std::size_t>(length)] =
                static_cast<float>(value);
        }
    }

    py::array_t<float> best_objective(pair_count);
    py::array_t<std::int32_t> best_matches(pair_count);
    py::array_t<std::int32_t> best_correspondence({
        pair_count,
        static_cast<py::ssize_t>(exact_max_length),
        py::ssize_t(2),
    });
    std::fill(
        best_correspondence.mutable_data(),
        best_correspondence.mutable_data()
            + static_cast<std::size_t>(pair_count) * exact_max_length * 2,
        -1
    );
    const int threads = resolve_threads(num_threads, pair_count);
    std::vector<ExactAlignmentWorkspace> workspaces(
        static_cast<std::size_t>(threads)
    );
    std::vector<std::string> errors(static_cast<std::size_t>(pair_count));
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if (pair_count > 1)
        for (py::ssize_t pair = 0; pair < pair_count; ++pair) {
            try {
                int thread_index = 0;
#ifdef _OPENMP
                thread_index = omp_get_thread_num();
#endif
                const PairInput& input = inputs[static_cast<std::size_t>(pair)];
                const float* scale_data = scale_values.data();
                const Alignment full = full_alignment(
                    input.query.data(),
                    input.target.data(),
                    input.query_length,
                    input.target_length,
                    scale_data
                );
                const LocalRefinementResult local = local_refinement(
                    input.query.data(),
                    input.target.data(),
                    input.query_length,
                    input.target_length,
                    scale_data,
                    input.minimum,
                    local_iterations,
                    full
                );
                auto [best, state] = solve_exact_alignment(
                    input.query.data(),
                    input.target.data(),
                    input.query_length,
                    input.target_length,
                    scale_data,
                    input.minimum,
                    local.alignment,
                    full.pose.rotation,
                    workspaces[static_cast<std::size_t>(thread_index)],
                    max_nodes,
                    max_seconds
                );
                if (!state.complete) {
                    throw std::runtime_error(
                        "native exact alignment stopped before proving optimality"
                    );
                }
                best_objective.mutable_data()[pair] = best.objective;
                best_matches.mutable_data()[pair] = static_cast<std::int32_t>(
                    best.correspondence.size()
                );
                std::int32_t* output = best_correspondence.mutable_data()
                    + static_cast<std::size_t>(pair) * exact_max_length * 2;
                for (std::size_t index = 0;
                     index < best.correspondence.size();
                     ++index) {
                    output[index * 2] = best.correspondence[index].first;
                    output[index * 2 + 1] = best.correspondence[index].second;
                }
            } catch (const std::exception& error) {
                errors[static_cast<std::size_t>(pair)] = error.what();
            }
        }
    }
    for (py::ssize_t pair = 0; pair < pair_count; ++pair) {
        if (!errors[static_cast<std::size_t>(pair)].empty()) {
            throw std::runtime_error(
                "pair " + std::to_string(pair) + " failed: "
                + errors[static_cast<std::size_t>(pair)]
            );
        }
    }
    py::dict result;
    result["best_objective"] = std::move(best_objective);
    result["best_matches"] = std::move(best_matches);
    result["best_correspondence"] = std::move(best_correspondence);
    return result;
}

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
