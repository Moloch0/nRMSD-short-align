#include "internal.hpp"
#include "common/row_rotation.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

int available_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int resolve_threads(int requested, py::ssize_t work_items) {
    if (requested < 0) {
        throw std::invalid_argument("num_threads must be non-negative");
    }
    const int maximum = available_threads();
    const int selected = requested == 0 ? std::min(maximum, 48) : std::min(requested, maximum);
    return std::max(
        1,
        std::min(selected, static_cast<int>(std::max<py::ssize_t>(work_items, 1)))
    );
}

void validate_group_shape(const CoordinateArray& coordinates) {
    if (coordinates.ndim() != 3 || coordinates.shape(2) != 3) {
        throw std::invalid_argument("coordinates must have shape (count, length, 3)");
    }
    if (coordinates.shape(0) <= 0 || coordinates.shape(1) <= 0) {
        throw std::invalid_argument("coordinates must be non-empty");
    }
}

void validate_group(const CoordinateArray& coordinates) {
    validate_group_shape(coordinates);
    const float* values = coordinates.data();
    for (py::ssize_t index = 0; index < coordinates.size(); ++index) {
        if (!std::isfinite(values[index])) {
            throw std::invalid_argument("coordinates contain non-finite values");
        }
    }
}

std::array<float, 9> optimal_row_rotation(
    const std::array<float, 9>& covariance
) {
    static constexpr nrmsd_short_align::geometry::common::Jacobi4x4Policy policy{
        32, 16, true, false,
    };
    return nrmsd_short_align::geometry::common::optimal_row_rotation(
        covariance, policy
    );
}

std::array<double, 9> optimal_row_rotation(
    const std::array<double, 9>& covariance
) {
    static constexpr nrmsd_short_align::geometry::common::Jacobi4x4Policy policy{
        32, 16, true, false,
    };
    return nrmsd_short_align::geometry::common::optimal_row_rotation(
        covariance, policy
    );
}

void append_screening_pair(
    ScreeningMoments& moments,
    const float* query,
    const float* target
) {
    const int previous_count = moments.count;
    const int next_count = previous_count + 1;
    const double inverse_count = 1.0 / static_cast<double>(next_count);
    const double centered_weight
        = static_cast<double>(previous_count) * inverse_count;
    std::array<double, 3> query_delta{};
    std::array<double, 3> target_delta{};
    for (int axis = 0; axis < 3; ++axis) {
        query_delta[axis] = query[axis] - moments.query_center[axis];
        target_delta[axis] = target[axis] - moments.target_center[axis];
        moments.query_center[axis] += query_delta[axis] * inverse_count;
        moments.target_center[axis] += target_delta[axis] * inverse_count;
    }
    for (int query_axis = 0; query_axis < 3; ++query_axis) {
        for (int target_axis = 0; target_axis < 3; ++target_axis) {
            moments.covariance[query_axis * 3 + target_axis]
                += centered_weight
                * query_delta[query_axis]
                * target_delta[target_axis];
        }
        moments.query_centered_squared
            += centered_weight * query_delta[query_axis] * query_delta[query_axis];
        moments.target_centered_squared
            += centered_weight * target_delta[query_axis] * target_delta[query_axis];
    }
    moments.count = next_count;
}

bool davenport_threshold_prunes(
    const ScreeningMoments& moments,
    double sse_budget
) {
    const double centered_energy = moments.query_centered_squared
        + moments.target_centered_squared;
    const double theta = 0.5 * (centered_energy - sse_budget);
    if (theta <= 0.0) {
        return false;
    }
    const double xx = moments.covariance[0];
    const double xy = moments.covariance[1];
    const double xz = moments.covariance[2];
    const double yx = moments.covariance[3];
    const double yy = moments.covariance[4];
    const double yz = moments.covariance[5];
    const double zx = moments.covariance[6];
    const double zy = moments.covariance[7];
    const double zz = moments.covariance[8];
    const double k00 = xx + yy + zz;
    const double k10 = yz - zy;
    const double k20 = zx - xz;
    const double k30 = xy - yx;
    const double k11 = xx - yy - zz;
    const double k21 = xy + yx;
    const double k31 = zx + xz;
    const double k22 = -xx + yy - zz;
    const double k32 = yz + zy;
    const double k33 = -xx - yy + zz;
    const double scale = std::max({
        1.0,
        centered_energy,
        std::abs(theta),
        std::abs(k00),
        std::abs(k10),
        std::abs(k20),
        std::abs(k30),
        std::abs(k11),
        std::abs(k21),
        std::abs(k31),
        std::abs(k22),
        std::abs(k32),
        std::abs(k33),
    });
    const double guard
        = 64.0 * std::numeric_limits<double>::epsilon() * scale;
    const double guarded_theta = theta - guard;
    if (guarded_theta <= 0.0) {
        return false;
    }

    // Test guarded_theta * I - K(H) for positive definiteness with a fixed
    // unpivoted LDL^T factorization.  A failed/near-zero pivot means only that
    // this prefix cannot be pruned safely by the spectral threshold.
    const double a00 = guarded_theta - k00;
    const double a10 = -k10;
    const double a20 = -k20;
    const double a30 = -k30;
    const double a11 = guarded_theta - k11;
    const double a21 = -k21;
    const double a31 = -k31;
    const double a22 = guarded_theta - k22;
    const double a32 = -k32;
    const double a33 = guarded_theta - k33;

    const double d0 = a00;
    if (!(d0 > guard)) {
        return false;
    }
    const double l10 = a10 / d0;
    const double l20 = a20 / d0;
    const double l30 = a30 / d0;

    const double d1 = a11 - l10 * a10;
    if (!(d1 > guard)) {
        return false;
    }
    const double residual21 = a21 - l20 * a10;
    const double residual31 = a31 - l30 * a10;
    const double l21 = residual21 / d1;
    const double l31 = residual31 / d1;

    const double d2 = a22 - l20 * a20 - l21 * residual21;
    if (!(d2 > guard)) {
        return false;
    }
    const double residual32 = a32 - l30 * a20 - l31 * residual21;
    const double l32 = residual32 / d2;

    const double d3 = a33
        - l30 * a30
        - l31 * residual31
        - l32 * residual32;
    return d3 > guard;
}

bool prefix_spectral_prunes(
    const ScreeningMoments& moments,
    double sse_budget,
    const std::array<float, 9>& feasible_rotation,
    const std::array<float, 9>& secondary_rotation,
    bool& ran_jacobi,
    bool& skipped_by_rotation,
    bool& skipped_by_secondary_rotation,
    bool& pruned_by_algebraic_bound,
    bool& used_second_sweep
) {
    const double centered_energy = moments.query_centered_squared
        + moments.target_centered_squared;
    double feasible_trace = 0.0;
    double secondary_trace = 0.0;
    for (std::size_t index = 0; index < moments.covariance.size(); ++index) {
        const double covariance = moments.covariance[index];
        feasible_trace += feasible_rotation[index] * covariance;
        secondary_trace += secondary_rotation[index] * covariance;
    }
    ran_jacobi = false;
    skipped_by_rotation = false;
    skipped_by_secondary_rotation = false;
    pruned_by_algebraic_bound = false;
    used_second_sweep = false;
    const double feasible_sse = std::max(
        0.0,
        centered_energy - 2.0 * feasible_trace
    );
    if (feasible_sse <= sse_budget) {
        skipped_by_rotation = true;
        return false;
    }
    const double secondary_sse = std::max(
        0.0,
        centered_energy - 2.0 * secondary_trace
    );
    if (secondary_sse <= sse_budget) {
        skipped_by_secondary_rotation = true;
        return false;
    }
    const bool prunes = davenport_threshold_prunes(moments, sse_budget);
    pruned_by_algebraic_bound = prunes;
    return prunes;
}

Alignment fit_correspondence(
    const float* query,
    const float* target,
    const std::vector<std::pair<int, int>>& correspondence,
    const float* scales
) {
    if (correspondence.empty()) {
        throw std::invalid_argument("cannot fit an empty correspondence");
    }
    std::array<float, 3> center_query{};
    std::array<float, 3> center_target{};
    for (const auto& pair : correspondence) {
        const float* x = query + pair.first * 3;
        const float* y = target + pair.second * 3;
        for (int axis = 0; axis < 3; ++axis) {
            center_query[axis] += x[axis];
            center_target[axis] += y[axis];
        }
    }
    const float inverse_length = 1.0F / static_cast<float>(correspondence.size());
    for (int axis = 0; axis < 3; ++axis) {
        center_query[axis] *= inverse_length;
        center_target[axis] *= inverse_length;
    }
    std::array<float, 9> covariance{};
    for (const auto& pair : correspondence) {
        const float* x = query + pair.first * 3;
        const float* y = target + pair.second * 3;
        const float ax = x[0] - center_query[0];
        const float ay = x[1] - center_query[1];
        const float az = x[2] - center_query[2];
        const float bx = y[0] - center_target[0];
        const float by = y[1] - center_target[1];
        const float bz = y[2] - center_target[2];
        covariance[0] += ax * bx;
        covariance[1] += ax * by;
        covariance[2] += ax * bz;
        covariance[3] += ay * bx;
        covariance[4] += ay * by;
        covariance[5] += ay * bz;
        covariance[6] += az * bx;
        covariance[7] += az * by;
        covariance[8] += az * bz;
    }
    Alignment result;
    result.correspondence = correspondence;
    result.pose.rotation = optimal_row_rotation(covariance);
    for (int axis = 0; axis < 3; ++axis) {
        result.pose.translation[axis] = center_target[axis]
            - center_query[0] * result.pose.rotation[axis]
            - center_query[1] * result.pose.rotation[3 + axis]
            - center_query[2] * result.pose.rotation[6 + axis];
    }
    result.sse = 0.0F;
    for (const auto& pair : correspondence) {
        const float* x = query + pair.first * 3;
        const float* y = target + pair.second * 3;
        for (int axis = 0; axis < 3; ++axis) {
            const float aligned = x[0] * result.pose.rotation[axis]
                + x[1] * result.pose.rotation[3 + axis]
                + x[2] * result.pose.rotation[6 + axis]
                + result.pose.translation[axis];
            const float residual = aligned - y[axis];
            result.sse += residual * residual;
        }
    }
    const int length = static_cast<int>(correspondence.size());
    result.rmsd = std::sqrt(std::max(0.0F, result.sse) / static_cast<float>(length));
    result.objective = result.rmsd / scales[length];
    return result;
}

Alignment fit_prefix_correspondence(
    const float* query,
    const float* target,
    const int* query_indices,
    const int* target_indices,
    int length,
    const float* scales
) {
    std::array<float, 3> center_query{};
    std::array<float, 3> center_target{};
    for (int index = 0; index < length; ++index) {
        const float* x = query + query_indices[index] * 3;
        const float* y = target + target_indices[index] * 3;
        for (int axis = 0; axis < 3; ++axis) {
            center_query[axis] += x[axis];
            center_target[axis] += y[axis];
        }
    }
    const float inverse_length = 1.0F / static_cast<float>(length);
    for (int axis = 0; axis < 3; ++axis) {
        center_query[axis] *= inverse_length;
        center_target[axis] *= inverse_length;
    }
    std::array<float, 9> covariance{};
    for (int index = 0; index < length; ++index) {
        const float* x = query + query_indices[index] * 3;
        const float* y = target + target_indices[index] * 3;
        const float ax = x[0] - center_query[0];
        const float ay = x[1] - center_query[1];
        const float az = x[2] - center_query[2];
        const float bx = y[0] - center_target[0];
        const float by = y[1] - center_target[1];
        const float bz = y[2] - center_target[2];
        covariance[0] += ax * bx;
        covariance[1] += ax * by;
        covariance[2] += ax * bz;
        covariance[3] += ay * bx;
        covariance[4] += ay * by;
        covariance[5] += ay * bz;
        covariance[6] += az * bx;
        covariance[7] += az * by;
        covariance[8] += az * bz;
    }
    Alignment result;
    result.pose.rotation = optimal_row_rotation(covariance);
    for (int axis = 0; axis < 3; ++axis) {
        result.pose.translation[axis] = center_target[axis]
            - center_query[0] * result.pose.rotation[axis]
            - center_query[1] * result.pose.rotation[3 + axis]
            - center_query[2] * result.pose.rotation[6 + axis];
    }
    result.sse = 0.0F;
    for (int index = 0; index < length; ++index) {
        const float* x = query + query_indices[index] * 3;
        const float* y = target + target_indices[index] * 3;
        for (int axis = 0; axis < 3; ++axis) {
            const float aligned = x[0] * result.pose.rotation[axis]
                + x[1] * result.pose.rotation[3 + axis]
                + x[2] * result.pose.rotation[6 + axis]
                + result.pose.translation[axis];
            const float residual = aligned - y[axis];
            result.sse += residual * residual;
        }
    }
    result.rmsd = std::sqrt(std::max(0.0F, result.sse) / static_cast<float>(length));
    result.objective = result.rmsd / scales[length];
    return result;
}

Alignment full_alignment(
    const float* query,
    const float* target,
    int query_length,
    int target_length,
    const float* scales
) {
    const int length = std::min(query_length, target_length);
    std::vector<std::pair<int, int>> correspondence;
    correspondence.reserve(static_cast<std::size_t>(length));
    for (int index = 0; index < length; ++index) {
        correspondence.emplace_back(index, index);
    }
    return fit_correspondence(query, target, correspondence, scales);
}

static std::vector<float> transformed_costs(
    const float* query,
    const float* target,
    int query_length,
    int target_length,
    const Pose& pose
) {
    std::vector<float> costs(
        static_cast<std::size_t>(query_length) * target_length
    );
    for (int i = 0; i < query_length; ++i) {
        const float* x = query + i * 3;
        std::array<float, 3> aligned{};
        for (int axis = 0; axis < 3; ++axis) {
            aligned[axis] = x[0] * pose.rotation[axis]
                + x[1] * pose.rotation[3 + axis]
                + x[2] * pose.rotation[6 + axis]
                + pose.translation[axis];
        }
        for (int j = 0; j < target_length; ++j) {
            const float* y = target + j * 3;
            float squared = 0.0F;
            for (int axis = 0; axis < 3; ++axis) {
                const float residual = aligned[axis] - y[axis];
                squared += residual * residual;
            }
            costs[static_cast<std::size_t>(i) * target_length + j] = squared;
        }
    }
    return costs;
}

std::vector<std::pair<int, int>> fixed_transform_dp(
    const float* query,
    const float* target,
    int query_length,
    int target_length,
    const Pose& pose,
    const float* scales,
    int min_matches,
    int match_limit
) {
    const auto costs = transformed_costs(
        query, target, query_length, target_length, pose
    );
    const int rows = query_length + 1;
    const int columns = target_length + 1;
    const std::size_t plane_size = static_cast<std::size_t>(rows) * columns;
    const float infinity = std::numeric_limits<float>::infinity();
    std::vector<float> previous(plane_size, 0.0F);
    std::vector<float> current(plane_size, infinity);
    std::vector<std::uint8_t> choices(
        static_cast<std::size_t>(match_limit + 1) * plane_size,
        0
    );
    int best_length = -1;
    float best_objective = infinity;
    for (int length = 1; length <= match_limit; ++length) {
        std::fill(current.begin(), current.end(), infinity);
        for (int i = 1; i <= query_length; ++i) {
            for (int j = 1; j <= target_length; ++j) {
                const std::size_t index = static_cast<std::size_t>(i) * columns + j;
                float best = current[index - columns];
                std::uint8_t choice = 1;
                if (current[index - 1] < best) {
                    best = current[index - 1];
                    choice = 2;
                }
                const float predecessor = previous[index - columns - 1];
                if (std::isfinite(predecessor)) {
                    const float matched = predecessor
                        + costs[static_cast<std::size_t>(i - 1) * target_length + j - 1];
                    if (matched <= best) {
                        best = matched;
                        choice = 3;
                    }
                }
                current[index] = best;
                choices[static_cast<std::size_t>(length) * plane_size + index] = choice;
            }
        }
        const float terminal = current[plane_size - 1];
        if (length >= min_matches && std::isfinite(terminal)) {
            const float objective = std::sqrt(terminal / static_cast<float>(length))
                / scales[length];
            if (
                objective < best_objective
                || (objective == best_objective && length > best_length)
            ) {
                best_objective = objective;
                best_length = length;
            }
        }
        previous.swap(current);
    }
    if (best_length < 0) {
        throw std::runtime_error("fixed-transform DP produced no legal correspondence");
    }
    std::vector<std::pair<int, int>> result;
    result.reserve(static_cast<std::size_t>(best_length));
    int length = best_length;
    int i = query_length;
    int j = target_length;
    while (length > 0) {
        if (i <= 0 || j <= 0) {
            throw std::runtime_error("fixed-transform DP traceback reached a boundary");
        }
        const std::size_t index = static_cast<std::size_t>(i) * columns + j;
        const std::uint8_t choice =
            choices[static_cast<std::size_t>(length) * plane_size + index];
        if (choice == 3) {
            result.emplace_back(i - 1, j - 1);
            --i;
            --j;
            --length;
        } else if (choice == 1) {
            --i;
        } else if (choice == 2) {
            --j;
        } else {
            throw std::runtime_error("fixed-transform DP traceback is incomplete");
        }
    }
    std::reverse(result.begin(), result.end());
    return result;
}


LocalRefinementResult local_refinement(
    const float* query,
    const float* target,
    int query_length,
    int target_length,
    const float* scales,
    int min_matches,
    int iterations,
    Alignment initial
) {
    Alignment best = std::move(initial);
    Pose pose = best.pose;
    std::vector<std::pair<int, int>> previous_correspondence = best.correspondence;
    int completed_iterations = 0;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        const auto correspondence = fixed_transform_dp(
            query,
            target,
            query_length,
            target_length,
            pose,
            scales,
            min_matches,
            std::min(query_length, target_length)
        );
        Alignment candidate = fit_correspondence(query, target, correspondence, scales);
        ++completed_iterations;
        const bool fixed_point = candidate.correspondence == previous_correspondence;
        if (
            candidate.objective < best.objective
            || (
                candidate.objective == best.objective
                && candidate.correspondence.size() > best.correspondence.size()
            )
        ) {
            best = candidate;
        }
        pose = candidate.pose;
        previous_correspondence = candidate.correspondence;
        if (fixed_point) {
            break;
        }
    }
    return LocalRefinementResult{std::move(best), completed_iterations};
}

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
