#include "spectral_internal.hpp"
#include "token_bank_io.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

py::dict build_regular_spectral_token_bank_scales_native(
    const CoordinateArray& coordinates,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> scales,
    double stride_fraction,
    int num_threads
) {
    if (coordinates.ndim() != 3 || coordinates.shape(2) != 3) {
        throw std::invalid_argument(
            "coordinates must have shape (nodes, length, 3)"
        );
    }
    if (scales.ndim() != 1 || scales.shape(0) <= 0) {
        throw std::invalid_argument("scales must be a nonempty 1D array");
    }
    const int node_count = static_cast<int>(coordinates.shape(0));
    const int length = static_cast<int>(coordinates.shape(1));
    if (node_count <= 0 || length <= 0) {
        throw std::invalid_argument("coordinates must not be empty");
    }
    if (
        !(stride_fraction > 0.0)
        || !(stride_fraction <= 1.0)
        || !std::isfinite(stride_fraction)
    ) {
        throw std::invalid_argument("invalid spectral stride fraction");
    }
    validate_finite(coordinates, "coordinates");

    std::vector<int> unique_scales;
    unique_scales.reserve(static_cast<std::size_t>(scales.shape(0)));
    for (py::ssize_t index = 0; index < scales.shape(0); ++index) {
        const int scale = scales.data()[index];
        if (scale < 2 || scale > length) {
            throw std::invalid_argument("explicit spectral scale is invalid");
        }
        if (
            std::find(unique_scales.begin(), unique_scales.end(), scale)
            == unique_scales.end()
        ) {
            unique_scales.push_back(scale);
        }
    }
    std::sort(unique_scales.begin(), unique_scales.end());

    std::vector<std::pair<int, int>> layout;
    for (const int scale : unique_scales) {
        if (scale == length) {
            layout.emplace_back(0, scale);
            continue;
        }
        const int stride = std::max(
            1,
            static_cast<int>(std::ceil(scale * stride_fraction))
        );
        const int final = length - scale;
        int last = -1;
        for (int start = 0; start <= final; start += stride) {
            layout.emplace_back(start, scale);
            last = start;
        }
        if (last != final) {
            layout.emplace_back(final, scale);
        }
    }
    const auto weights = spectral_layout_weights(layout);
    const int token_count = static_cast<int>(layout.size());
    SpectralTokenBankArrays arrays(node_count, token_count, false);
    for (int token = 0; token < token_count; ++token) {
        arrays.weight_data[token] = weights[token];
        arrays.start_data[token] = static_cast<std::int16_t>(
            layout[static_cast<std::size_t>(token)].first
        );
        arrays.length_data[token] = static_cast<std::int16_t>(
            layout[static_cast<std::size_t>(token)].second
        );
    }

    const Scalar* coordinate_data = coordinates.data();
    const int threads = resolve_threads(num_threads, node_count);
    const auto started = std::chrono::steady_clock::now();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (node_count > 1)
        for (int node = 0; node < node_count; ++node) {
            std::vector<SpectralTokenRecord> records(
                static_cast<std::size_t>(token_count)
            );
            build_spectral_tokens_one(
                coordinate_data
                    + static_cast<std::size_t>(node) * length * 3,
                length,
                layout,
                weights,
                records.data()
            );
            for (int token = 0; token < token_count; ++token) {
                arrays.write_geometry(
                    node,
                    token,
                    token_count,
                    records[static_cast<std::size_t>(token)]
                );
            }
        }
    }
    const double elapsed_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started
    ).count();
    py::dict result = arrays.result(token_count, elapsed_seconds, threads);
    result["strategy"] = "regular_explicit_scales";
    result["stride_fraction"] = stride_fraction;
    result["scale_count"] = static_cast<int>(unique_scales.size());
    return result;
}

py::dict build_discrete_spectral_token_bank_native(
    const CoordinateArray& coordinates,
    int minimum_window,
    int token_budget,
    const std::string& strategy_name,
    double regular_stride_fraction,
    int num_threads
) {
    if (coordinates.ndim() != 3 || coordinates.shape(2) != 3) {
        throw std::invalid_argument(
            "coordinates must have shape (nodes, length, 3)"
        );
    }
    const int node_count = static_cast<int>(coordinates.shape(0));
    const int length = static_cast<int>(coordinates.shape(1));
    if (node_count <= 0 || length <= 0) {
        throw std::invalid_argument("coordinates must not be empty");
    }
    if (minimum_window < 3 || minimum_window > length) {
        throw std::invalid_argument("invalid minimum discrete spectral window");
    }
    const DiscreteSpectralStrategy strategy =
        parse_discrete_spectral_strategy(strategy_name);
    if (
        strategy == DiscreteSpectralStrategy::Regular
        && (
            !(regular_stride_fraction > 0.0)
            || !(regular_stride_fraction <= 1.0)
            || !std::isfinite(regular_stride_fraction)
        )
    ) {
        throw std::invalid_argument("invalid regular spectral stride fraction");
    }
    validate_finite(coordinates, "coordinates");

    const auto candidate_layout = all_spectral_intervals(length, minimum_window);
    const auto candidate_masses = discrete_spectral_masses(length, minimum_window);
    const int candidate_count = static_cast<int>(candidate_layout.size());
    std::vector<int> regular_representatives;
    std::vector<int> backbone;
    int output_token_count = token_budget;
    if (strategy == DiscreteSpectralStrategy::Regular) {
        regular_representatives = regular_spectral_representatives(
            length,
            minimum_window,
            regular_stride_fraction,
            candidate_layout
        );
        output_token_count = static_cast<int>(regular_representatives.size());
    } else {
        if (token_budget <= 0 || token_budget > candidate_count) {
            throw std::invalid_argument("invalid discrete spectral token budget");
        }
        if (strategy == DiscreteSpectralStrategy::Hybrid) {
            backbone = centered_dyadic_backbone(
                length, minimum_window, candidate_layout
            );
            if (static_cast<int>(backbone.size()) > token_budget) {
                throw std::invalid_argument(
                    "hybrid token budget is smaller than dyadic backbone"
                );
            }
        }
    }

    SpectralTokenBankArrays arrays(node_count, output_token_count, true);
    py::array_t<Scalar> maximum_cover_error(node_count);
    py::array_t<Scalar> weighted_mean_cover_error(node_count);
    py::array_t<Scalar> weighted_rms_cover_error(node_count);
    py::array_t<std::uint8_t> medoid_iterations(node_count);
    py::array_t<std::uint16_t> selected_candidate_indices({
        static_cast<py::ssize_t>(node_count),
        static_cast<py::ssize_t>(output_token_count),
    });

    Scalar* maximum_error_output = maximum_cover_error.mutable_data();
    Scalar* weighted_mean_output = weighted_mean_cover_error.mutable_data();
    Scalar* weighted_rms_output = weighted_rms_cover_error.mutable_data();
    std::uint8_t* iteration_output = medoid_iterations.mutable_data();
    std::uint16_t* selected_index_output = selected_candidate_indices.mutable_data();
    const Scalar* coordinate_data = coordinates.data();
    std::vector<Scalar> record_weights(candidate_masses.size());
    for (std::size_t index = 0; index < candidate_masses.size(); ++index) {
        record_weights[index] = static_cast<Scalar>(candidate_masses[index]);
    }

    const int threads = resolve_threads(num_threads, node_count);
    const auto started_at = std::chrono::steady_clock::now();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (node_count > 1)
        for (int node = 0; node < node_count; ++node) {
            const Scalar* node_coordinates = coordinate_data
                + static_cast<std::size_t>(node) * length * 3;
            std::vector<SpectralTokenRecord> records(
                static_cast<std::size_t>(candidate_count)
            );
            build_spectral_tokens_one(
                node_coordinates,
                length,
                candidate_layout,
                record_weights,
                records.data()
            );
            std::array<double, 3> global_centroid{};
            std::array<double, 9> global_covariance{};
            spectral_global_moments(
                node_coordinates,
                length,
                global_centroid,
                global_covariance
            );
            const std::vector<double> distances = spectral_frame_distance_matrix(
                records, global_centroid, global_covariance
            );
            std::vector<int> representatives;
            int iteration_count = 0;
            if (strategy == DiscreteSpectralStrategy::Regular) {
                representatives = regular_representatives;
            } else if (strategy == DiscreteSpectralStrategy::Hybrid) {
                representatives = farthest_point_spectral_cover(
                    distances,
                    candidate_count,
                    token_budget,
                    backbone
                );
            } else {
                representatives = farthest_point_spectral_cover(
                    distances,
                    candidate_count,
                    token_budget,
                    {}
                );
                if (strategy == DiscreteSpectralStrategy::KMedoids) {
                    iteration_count = weighted_spectral_kmedoids(
                        distances,
                        candidate_masses,
                        candidate_count,
                        representatives
                    );
                }
            }
            sort_spectral_representatives(representatives, candidate_layout);
            std::vector<double> nearest;
            const std::vector<int> assignment = assign_spectral_candidates(
                distances,
                candidate_count,
                representatives,
                &nearest
            );
            std::vector<double> representative_mass(
                representatives.size(), 0.0
            );
            double maximum_error = 0.0;
            double weighted_mean = 0.0;
            double weighted_squared = 0.0;
            for (int candidate = 0; candidate < candidate_count; ++candidate) {
                representative_mass[assignment[candidate]] +=
                    candidate_masses[candidate];
                maximum_error = std::max(maximum_error, nearest[candidate]);
                weighted_mean += candidate_masses[candidate] * nearest[candidate];
                weighted_squared += candidate_masses[candidate]
                    * nearest[candidate] * nearest[candidate];
            }
            for (int token = 0; token < output_token_count; ++token) {
                const int candidate = representatives[token];
                const SpectralTokenRecord& record = records[candidate];
                arrays.write_record(
                    node,
                    token,
                    output_token_count,
                    record,
                    static_cast<Scalar>(representative_mass[token])
                );
                const std::size_t token_offset =
                    static_cast<std::size_t>(node) * output_token_count + token;
                selected_index_output[token_offset] =
                    static_cast<std::uint16_t>(candidate);
            }
            maximum_error_output[node] = static_cast<Scalar>(maximum_error);
            weighted_mean_output[node] = static_cast<Scalar>(weighted_mean);
            weighted_rms_output[node] = static_cast<Scalar>(
                std::sqrt(weighted_squared)
            );
            iteration_output[node] = static_cast<std::uint8_t>(
                std::min(iteration_count, 255)
            );
        }
    }
    const double elapsed_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started_at
    ).count();
    py::dict result = arrays.result(
        output_token_count, elapsed_seconds, threads
    );
    result["selected_candidate_indices"] = std::move(selected_candidate_indices);
    result["maximum_cover_error"] = std::move(maximum_cover_error);
    result["weighted_mean_cover_error"] = std::move(weighted_mean_cover_error);
    result["weighted_rms_cover_error"] = std::move(weighted_rms_cover_error);
    result["medoid_iterations"] = std::move(medoid_iterations);
    result["candidate_count"] = candidate_count;
    result["backbone_count"] = static_cast<int>(backbone.size());
    result["strategy"] = strategy_name;
    result["regular_stride_fraction"] = regular_stride_fraction;
    return result;
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
