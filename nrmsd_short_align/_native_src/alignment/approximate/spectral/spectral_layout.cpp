#include "spectral_internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

std::vector<std::pair<int, int>> spectral_interval_layout(
    int length,
    int minimum_window,
    double stride_fraction
) {
    std::vector<int> scales;
    int window = std::min(minimum_window, length);
    while (window < length) {
        scales.push_back(window);
        if (window > length / 2) {
            break;
        }
        window *= 2;
    }
    if (scales.empty() || scales.back() != length) {
        scales.push_back(length);
    }
    std::vector<std::pair<int, int>> layout;
    for (const int scale : scales) {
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
    return layout;
}

void build_spectral_tokens_one(
    const Scalar* coordinates,
    int length,
    const std::vector<std::pair<int, int>>& layout,
    const std::vector<Scalar>& layout_weights,
    SpectralTokenRecord* output
) {
    std::vector<std::array<double, 3>> prefix_sum(length + 1);
    std::vector<std::array<double, 3>> prefix_index_sum(length + 1);
    std::vector<std::array<double, 3>> prefix_index2_sum(length + 1);
    std::vector<std::array<double, 9>> prefix_second(length + 1);
    std::vector<std::array<double, 3>> curvature(length);
    std::vector<std::array<double, 3>> prefix_curvature(length + 1);
    for (int index = 0; index < length; ++index) {
        const Scalar* point = coordinates + index * 3;
        for (int axis = 0; axis < 3; ++axis) {
            prefix_sum[index + 1][axis] =
                prefix_sum[index][axis] + point[axis];
            prefix_index_sum[index + 1][axis] =
                prefix_index_sum[index][axis] + index * point[axis];
            prefix_index2_sum[index + 1][axis] =
                prefix_index2_sum[index][axis]
                + static_cast<double>(index) * index * point[axis];
        }
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                prefix_second[index + 1][row * 3 + column] =
                    prefix_second[index][row * 3 + column]
                    + static_cast<double>(point[row]) * point[column];
            }
        }
    }
    for (int index = 1; index + 1 < length; ++index) {
        const Scalar* previous = coordinates + (index - 1) * 3;
        const Scalar* current = coordinates + index * 3;
        const Scalar* next = coordinates + (index + 1) * 3;
        const double ax = current[0] - previous[0];
        const double ay = current[1] - previous[1];
        const double az = current[2] - previous[2];
        const double bx = next[0] - current[0];
        const double by = next[1] - current[1];
        const double bz = next[2] - current[2];
        curvature[index] = {
            ay * bz - az * by,
            az * bx - ax * bz,
            ax * by - ay * bx,
        };
    }
    for (int index = 0; index < length; ++index) {
        for (int axis = 0; axis < 3; ++axis) {
            prefix_curvature[index + 1][axis] =
                prefix_curvature[index][axis] + curvature[index][axis];
        }
    }

    for (std::size_t token_index = 0; token_index < layout.size(); ++token_index) {
        const int start = layout[token_index].first;
        const int window = layout[token_index].second;
        const int stop = start + window;
        std::array<double, 3> total{};
        std::array<double, 3> indexed_total{};
        std::array<double, 3> indexed2_total{};
        std::array<double, 3> centroid{};
        for (int axis = 0; axis < 3; ++axis) {
            total[axis] = prefix_sum[stop][axis] - prefix_sum[start][axis];
            indexed_total[axis] =
                prefix_index_sum[stop][axis] - prefix_index_sum[start][axis];
            indexed2_total[axis] =
                prefix_index2_sum[stop][axis] - prefix_index2_sum[start][axis];
            centroid[axis] = total[axis] / window;
        }
        std::array<double, 9> covariance{};
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                covariance[row * 3 + column] =
                    (prefix_second[stop][row * 3 + column]
                        - prefix_second[start][row * 3 + column]) / window
                    - centroid[row] * centroid[column];
            }
        }
        for (int row = 0; row < 3; ++row) {
            for (int column = row + 1; column < 3; ++column) {
                const double value = 0.5 * (
                    covariance[row * 3 + column]
                    + covariance[column * 3 + row]
                );
                covariance[row * 3 + column] = value;
                covariance[column * 3 + row] = value;
            }
        }
        std::array<double, 3> eigenvalues{};
        std::array<double, 9> axes{};
        symmetric_eigensystem_3x3(covariance, eigenvalues, axes);

        const double center_index = 0.5 * (start + stop - 1);
        const double mean_q2 = (window * window - 1.0) / 12.0;
        std::array<double, 3> direction{};
        std::array<double, 3> bend{};
        std::array<double, 3> normal{};
        for (int axis = 0; axis < 3; ++axis) {
            direction[axis] = indexed_total[axis] - center_index * total[axis];
            bend[axis] = indexed2_total[axis]
                - 2.0 * center_index * indexed_total[axis]
                + (center_index * center_index - mean_q2) * total[axis];
            normal[axis] = prefix_curvature[stop - 1][axis]
                - prefix_curvature[start + 1][axis];
        }
        auto projection = [&axes](const std::array<double, 3>& value, int column) {
            return value[0] * axes[column]
                + value[1] * axes[3 + column]
                + value[2] * axes[6 + column];
        };
        const double direction_projection = projection(direction, 0);
        const double first_sign = direction_projection >= 0.0 ? 1.0 : -1.0;
        const double bend_projection = projection(bend, 1);
        const double normal_projection = projection(normal, 2);
        double bend_norm = 0.0;
        double normal_norm = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            bend_norm += bend[axis] * bend[axis];
            normal_norm += normal[axis] * normal[axis];
        }
        const double bend_confidence = std::abs(bend_projection)
            / std::max(std::sqrt(bend_norm), 1.0e-24);
        const double normal_confidence = std::abs(normal_projection)
            / std::max(std::sqrt(normal_norm), 1.0e-24);
        double second_sign = 1.0;
        if (bend_confidence >= normal_confidence) {
            second_sign = bend_projection >= 0.0 ? 1.0 : -1.0;
        } else {
            const double third_sign = normal_projection >= 0.0 ? 1.0 : -1.0;
            second_sign = first_sign * third_sign;
        }
        for (int row = 0; row < 3; ++row) {
            axes[row * 3] *= first_sign;
            axes[row * 3 + 1] *= second_sign;
        }
        axes[2] = axes[3] * axes[7] - axes[6] * axes[4];
        axes[5] = axes[6] * axes[1] - axes[0] * axes[7];
        axes[8] = axes[0] * axes[4] - axes[3] * axes[1];

        SpectralTokenRecord& token = output[token_index];
        for (int axis = 0; axis < 3; ++axis) {
            token.centroid[axis] = static_cast<Scalar>(centroid[axis]);
        }
        for (int index = 0; index < 9; ++index) {
            token.axes[index] = static_cast<Scalar>(axes[index]);
        }
        const double trace = std::max(
            eigenvalues[0] + eigenvalues[1] + eigenvalues[2],
            1.0e-24
        );
        token.descriptor[0] = static_cast<Scalar>(0.5 * std::log(trace));
        token.descriptor[1] = static_cast<Scalar>(
            (eigenvalues[0] * eigenvalues[0]
                + eigenvalues[1] * eigenvalues[1]
                + eigenvalues[2] * eigenvalues[2]) / (trace * trace)
        );
        token.descriptor[2] = static_cast<Scalar>(
            eigenvalues[0] * eigenvalues[1] * eigenvalues[2]
            / (trace * trace * trace)
        );
        token.weight = layout_weights[token_index];
        token.start = static_cast<std::int16_t>(start);
        token.length = static_cast<std::int16_t>(window);
    }
}

double spectral_frame_rms_displacement(
    const SpectralTokenRecord& source,
    const SpectralTokenRecord& target,
    const std::array<double, 3>& global_centroid,
    const std::array<double, 9>& global_covariance
) {
    std::array<double, 9> rotation{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            for (int inner = 0; inner < 3; ++inner) {
                rotation[row * 3 + column] +=
                    static_cast<double>(source.axes[row * 3 + inner])
                    * target.axes[column * 3 + inner];
            }
        }
    }
    std::array<double, 3> translation{};
    for (int axis = 0; axis < 3; ++axis) {
        translation[axis] = target.centroid[axis]
            - source.centroid[0] * rotation[axis]
            - source.centroid[1] * rotation[3 + axis]
            - source.centroid[2] * rotation[6 + axis];
    }
    std::array<double, 9> difference = rotation;
    difference[0] -= 1.0;
    difference[4] -= 1.0;
    difference[8] -= 1.0;
    std::array<double, 3> mean_displacement = translation;
    for (int axis = 0; axis < 3; ++axis) {
        for (int source_axis = 0; source_axis < 3; ++source_axis) {
            mean_displacement[axis] += global_centroid[source_axis]
                * difference[source_axis * 3 + axis];
        }
    }
    double squared = 0.0;
    for (const double value : mean_displacement) {
        squared += value * value;
    }
    for (int output_axis = 0; output_axis < 3; ++output_axis) {
        for (int first = 0; first < 3; ++first) {
            for (int second = 0; second < 3; ++second) {
                squared += difference[first * 3 + output_axis]
                    * global_covariance[first * 3 + second]
                    * difference[second * 3 + output_axis];
            }
        }
    }
    return std::sqrt(std::max(squared, 0.0));
}

DiscreteSpectralStrategy parse_discrete_spectral_strategy(
    const std::string& strategy
) {
    if (strategy == "regular") {
        return DiscreteSpectralStrategy::Regular;
    }
    if (strategy == "kcenter") {
        return DiscreteSpectralStrategy::KCenter;
    }
    if (strategy == "kmedoids") {
        return DiscreteSpectralStrategy::KMedoids;
    }
    if (strategy == "hybrid") {
        return DiscreteSpectralStrategy::Hybrid;
    }
    throw std::invalid_argument(
        "discrete spectral strategy must be regular, kcenter, kmedoids, or hybrid"
    );
}

std::vector<std::pair<int, int>> all_spectral_intervals(
    int length,
    int minimum_window
) {
    std::vector<std::pair<int, int>> layout;
    const int candidate_count =
        (length - minimum_window + 1) * (length - minimum_window + 2) / 2;
    layout.reserve(static_cast<std::size_t>(candidate_count));
    for (int window = minimum_window; window <= length; ++window) {
        for (int start = 0; start + window <= length; ++start) {
            layout.emplace_back(start, window);
        }
    }
    return layout;
}

int spectral_interval_index(
    const std::vector<std::pair<int, int>>& layout,
    int start,
    int window
) {
    for (int index = 0; index < static_cast<int>(layout.size()); ++index) {
        if (layout[index].first == start && layout[index].second == window) {
            return index;
        }
    }
    throw std::runtime_error("spectral interval is absent from candidate layout");
}

std::vector<double> discrete_spectral_masses(
    int length,
    int minimum_window
) {
    const double minimum_log_scale = std::log(minimum_window);
    const double maximum_log_scale = std::log(length);
    const double log_scale_range = maximum_log_scale - minimum_log_scale;
    std::vector<double> masses;
    masses.reserve(static_cast<std::size_t>(
        (length - minimum_window + 1) * (length - minimum_window + 2) / 2
    ));
    for (int window = minimum_window; window <= length; ++window) {
        const int positions = length - window + 1;
        const double lower_log_boundary = window == minimum_window
            ? std::log(window)
            : 0.5 * (std::log(window - 1.0) + std::log(window));
        const double upper_log_boundary = window == length
            ? std::log(window)
            : 0.5 * (std::log(window) + std::log(window + 1.0));
        const double scale_mass = log_scale_range > 0.0
            ? (upper_log_boundary - lower_log_boundary) / log_scale_range
            : 1.0;
        const double interval_mass = scale_mass / positions;
        for (int start = 0; start < positions; ++start) {
            masses.push_back(interval_mass);
        }
    }
    const double total_mass = std::accumulate(masses.begin(), masses.end(), 0.0);
    for (double& mass : masses) {
        mass /= total_mass;
    }
    return masses;
}

void spectral_global_moments(
    const Scalar* coordinates,
    int length,
    std::array<double, 3>& centroid,
    std::array<double, 9>& covariance
) {
    centroid.fill(0.0);
    covariance.fill(0.0);
    for (int index = 0; index < length; ++index) {
        for (int axis = 0; axis < 3; ++axis) {
            centroid[axis] += coordinates[index * 3 + axis] / length;
        }
    }
    for (int index = 0; index < length; ++index) {
        for (int row = 0; row < 3; ++row) {
            const double centered_row = coordinates[index * 3 + row] - centroid[row];
            for (int column = 0; column < 3; ++column) {
                covariance[row * 3 + column] += centered_row
                    * (coordinates[index * 3 + column] - centroid[column])
                    / length;
            }
        }
    }
}

std::vector<double> spectral_frame_distance_matrix(
    const std::vector<SpectralTokenRecord>& records,
    const std::array<double, 3>& global_centroid,
    const std::array<double, 9>& global_covariance
) {
    const int count = static_cast<int>(records.size());
    std::vector<double> distances(
        static_cast<std::size_t>(count) * count,
        0.0
    );
    for (int first = 0; first < count; ++first) {
        for (int second = first + 1; second < count; ++second) {
            const double distance = spectral_frame_rms_displacement(
                records[first],
                records[second],
                global_centroid,
                global_covariance
            );
            distances[static_cast<std::size_t>(first) * count + second] = distance;
            distances[static_cast<std::size_t>(second) * count + first] = distance;
        }
    }
    return distances;
}

std::vector<int> regular_spectral_representatives(
    int length,
    int minimum_window,
    double stride_fraction,
    const std::vector<std::pair<int, int>>& candidates
) {
    const auto regular_layout = spectral_interval_layout(
        length, minimum_window, stride_fraction
    );
    std::vector<int> representatives;
    representatives.reserve(regular_layout.size());
    for (const auto& interval : regular_layout) {
        representatives.push_back(spectral_interval_index(
            candidates, interval.first, interval.second
        ));
    }
    return representatives;
}

std::vector<int> centered_dyadic_backbone(
    int length,
    int minimum_window,
    const std::vector<std::pair<int, int>>& candidates
) {
    const auto dyadic_layout = spectral_interval_layout(length, minimum_window, 1.0);
    std::vector<int> scales;
    for (const auto& interval : dyadic_layout) {
        if (scales.empty() || scales.back() != interval.second) {
            scales.push_back(interval.second);
        }
    }
    std::vector<int> representatives;
    representatives.reserve(scales.size());
    for (const int window : scales) {
        const int start = (length - window) / 2;
        representatives.push_back(spectral_interval_index(
            candidates, start, window
        ));
    }
    return representatives;
}

int exact_discrete_one_center(
    const std::vector<double>& distances,
    int candidate_count
) {
    int best = 0;
    double best_radius = std::numeric_limits<double>::infinity();
    for (int center = 0; center < candidate_count; ++center) {
        double radius = 0.0;
        for (int candidate = 0; candidate < candidate_count; ++candidate) {
            radius = std::max(
                radius,
                distances[static_cast<std::size_t>(candidate) * candidate_count
                    + center]
            );
        }
        if (radius < best_radius || (radius == best_radius && center < best)) {
            best = center;
            best_radius = radius;
        }
    }
    return best;
}

std::vector<int> farthest_point_spectral_cover(
    const std::vector<double>& distances,
    int candidate_count,
    int token_budget,
    std::vector<int> representatives
) {
    if (representatives.empty()) {
        representatives.push_back(exact_discrete_one_center(
            distances, candidate_count
        ));
    }
    if (static_cast<int>(representatives.size()) > token_budget) {
        throw std::invalid_argument("spectral backbone exceeds token budget");
    }
    std::vector<std::uint8_t> selected(
        static_cast<std::size_t>(candidate_count), 0
    );
    std::vector<double> nearest(
        static_cast<std::size_t>(candidate_count),
        std::numeric_limits<double>::infinity()
    );
    for (const int representative : representatives) {
        selected[representative] = 1;
        for (int candidate = 0; candidate < candidate_count; ++candidate) {
            nearest[candidate] = std::min(
                nearest[candidate],
                distances[static_cast<std::size_t>(candidate) * candidate_count
                    + representative]
            );
        }
    }
    while (static_cast<int>(representatives.size()) < token_budget) {
        int farthest = -1;
        double farthest_distance = -1.0;
        for (int candidate = 0; candidate < candidate_count; ++candidate) {
            if (selected[candidate]) {
                continue;
            }
            if (
                nearest[candidate] > farthest_distance
                || (
                    nearest[candidate] == farthest_distance
                    && (farthest < 0 || candidate < farthest)
                )
            ) {
                farthest = candidate;
                farthest_distance = nearest[candidate];
            }
        }
        if (farthest < 0) {
            break;
        }
        representatives.push_back(farthest);
        selected[farthest] = 1;
        for (int candidate = 0; candidate < candidate_count; ++candidate) {
            nearest[candidate] = std::min(
                nearest[candidate],
                distances[static_cast<std::size_t>(candidate) * candidate_count
                    + farthest]
            );
        }
    }
    return representatives;
}

std::vector<int> assign_spectral_candidates(
    const std::vector<double>& distances,
    int candidate_count,
    const std::vector<int>& representatives,
    std::vector<double>* nearest_output
) {
    std::vector<int> assignment(static_cast<std::size_t>(candidate_count), 0);
    if (nearest_output != nullptr) {
        nearest_output->assign(
            static_cast<std::size_t>(candidate_count),
            std::numeric_limits<double>::infinity()
        );
    }
    for (int candidate = 0; candidate < candidate_count; ++candidate) {
        int best_cluster = 0;
        int best_representative = representatives.front();
        double best_distance = distances[
            static_cast<std::size_t>(candidate) * candidate_count
                + best_representative
        ];
        for (int cluster = 1; cluster < static_cast<int>(representatives.size()); ++cluster) {
            const int representative = representatives[cluster];
            const double distance = distances[
                static_cast<std::size_t>(candidate) * candidate_count
                    + representative
            ];
            if (
                distance < best_distance
                || (distance == best_distance && representative < best_representative)
            ) {
                best_cluster = cluster;
                best_representative = representative;
                best_distance = distance;
            }
        }
        assignment[candidate] = best_cluster;
        if (nearest_output != nullptr) {
            (*nearest_output)[candidate] = best_distance;
        }
    }
    return assignment;
}

std::vector<int> assign_spectral_candidates_to_representatives(
    const std::vector<SpectralTokenRecord>& records,
    const std::array<double, 3>& global_centroid,
    const std::array<double, 9>& global_covariance,
    const std::vector<int>& representatives,
    std::vector<double>* nearest_output
) {
    const int candidate_count = static_cast<int>(records.size());
    std::vector<int> assignment(static_cast<std::size_t>(candidate_count), 0);
    if (nearest_output != nullptr) {
        nearest_output->assign(
            static_cast<std::size_t>(candidate_count),
            std::numeric_limits<double>::infinity()
        );
    }
    for (int candidate = 0; candidate < candidate_count; ++candidate) {
        int best_cluster = 0;
        int best_representative = representatives.front();
        double best_distance = 0.0;
        for (int cluster = 0; cluster < static_cast<int>(representatives.size()); ++cluster) {
            const int representative = representatives[cluster];
            const int first = std::min(candidate, representative);
            const int second = std::max(candidate, representative);
            const double distance = first == second
                ? 0.0
                : spectral_frame_rms_displacement(
                    records[first],
                    records[second],
                    global_centroid,
                    global_covariance
                );
            if (
                cluster == 0
                || distance < best_distance
                || (distance == best_distance && representative < best_representative)
            ) {
                best_cluster = cluster;
                best_representative = representative;
                best_distance = distance;
            }
        }
        assignment[candidate] = best_cluster;
        if (nearest_output != nullptr) {
            (*nearest_output)[candidate] = best_distance;
        }
    }
    return assignment;
}

int weighted_spectral_kmedoids(
    const std::vector<double>& distances,
    const std::vector<double>& masses,
    int candidate_count,
    std::vector<int>& representatives
) {
    int iterations = 0;
    for (; iterations < 32; ++iterations) {
        const std::vector<int> assignment = assign_spectral_candidates(
            distances, candidate_count, representatives
        );
        std::vector<int> updated = representatives;
        for (int cluster = 0; cluster < static_cast<int>(representatives.size()); ++cluster) {
            int best_medoid = representatives[cluster];
            double best_cost = std::numeric_limits<double>::infinity();
            for (int candidate = 0; candidate < candidate_count; ++candidate) {
                if (assignment[candidate] != cluster) {
                    continue;
                }
                double cost = 0.0;
                for (int member = 0; member < candidate_count; ++member) {
                    if (assignment[member] != cluster) {
                        continue;
                    }
                    const double distance = distances[
                        static_cast<std::size_t>(member) * candidate_count
                            + candidate
                    ];
                    cost += masses[member] * distance * distance;
                }
                if (
                    cost < best_cost
                    || (cost == best_cost && candidate < best_medoid)
                ) {
                    best_medoid = candidate;
                    best_cost = cost;
                }
            }
            updated[cluster] = best_medoid;
        }
        if (updated == representatives) {
            break;
        }
        representatives = std::move(updated);
    }
    return iterations;
}

void sort_spectral_representatives(
    std::vector<int>& representatives,
    const std::vector<std::pair<int, int>>& layout
) {
    std::sort(
        representatives.begin(),
        representatives.end(),
        [&layout](int first, int second) {
            if (layout[first].second != layout[second].second) {
                return layout[first].second < layout[second].second;
            }
            return layout[first].first < layout[second].first;
        }
    );
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
