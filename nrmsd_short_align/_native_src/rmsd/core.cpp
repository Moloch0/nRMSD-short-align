#include "internal.hpp"
#include "common/row_rotation.hpp"

namespace rmsd_native {

int available_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int resolve_threads(
    int requested,
    py::ssize_t batch_size,
    int automatic_limit
) {
    if (requested < 0) {
        throw std::invalid_argument("num_threads must be non-negative");
    }
    const int maximum = available_threads();
    const int selected = requested == 0
        ? std::min(maximum, automatic_limit)
        : std::min(requested, maximum);
    return std::max(1, std::min(selected, static_cast<int>(std::max<py::ssize_t>(batch_size, 1))));
}

void validate_pair_batches(const RmsdArray& coords_a, const RmsdArray& coords_b) {
    if (coords_a.ndim() != 3 || coords_a.shape(2) != 3) {
        throw std::invalid_argument("coords_a must have shape (batch, n, 3)");
    }
    if (coords_b.ndim() != 3 || coords_b.shape(2) != 3) {
        throw std::invalid_argument("coords_b must have shape (batch, n, 3)");
    }
    for (py::ssize_t axis = 0; axis < 3; ++axis) {
        if (coords_a.shape(axis) != coords_b.shape(axis)) {
            throw std::invalid_argument("coordinate batches must have identical shapes");
        }
    }
}

std::array<RmsdScalar, 9> optimal_row_rotation(
    const std::array<RmsdScalar, 9>& covariance
) {
    static constexpr nrmsd_short_align::geometry::common::Jacobi4x4Policy policy{
        16, 8, false, true,
    };
    return nrmsd_short_align::geometry::common::optimal_row_rotation(
        covariance, policy
    );
}

PairMetrics compute_pair(
    const RmsdScalar* coords_a,
    const RmsdScalar* coords_b,
    py::ssize_t length,
    unsigned int metric_mask,
    RmsdScalar nrmsd_short_scale,
    RmsdScalar* aligned_output,
    RmsdScalar* rotation_output,
    RmsdScalar* translation_output,
    RmsdScalar* geometry_output,
    bool accumulate_metrics
) {
    if (length == 0) {
        return {0.0F, 0.0F};
    }
    std::array<RmsdScalar, 3> center_a{};
    std::array<RmsdScalar, 3> center_b{};
    for (py::ssize_t atom = 0; atom < length; ++atom) {
        for (int axis = 0; axis < 3; ++axis) {
            center_a[axis] += coords_a[atom * 3 + axis];
            center_b[axis] += coords_b[atom * 3 + axis];
        }
    }
    const RmsdScalar inverse_length = 1.0F / static_cast<RmsdScalar>(length);
    for (int axis = 0; axis < 3; ++axis) {
        center_a[axis] *= inverse_length;
        center_b[axis] *= inverse_length;
    }

    std::array<RmsdScalar, 9> covariance{};
    RmsdScalar centered_squared_a = 0.0F;
    RmsdScalar centered_squared_b = 0.0F;
    for (py::ssize_t atom = 0; atom < length; ++atom) {
        const RmsdScalar ax = coords_a[atom * 3] - center_a[0];
        const RmsdScalar ay = coords_a[atom * 3 + 1] - center_a[1];
        const RmsdScalar az = coords_a[atom * 3 + 2] - center_a[2];
        const RmsdScalar bx = coords_b[atom * 3] - center_b[0];
        const RmsdScalar by = coords_b[atom * 3 + 1] - center_b[1];
        const RmsdScalar bz = coords_b[atom * 3 + 2] - center_b[2];
        centered_squared_a += ax * ax + ay * ay + az * az;
        centered_squared_b += bx * bx + by * by + bz * bz;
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
    const auto rotation = optimal_row_rotation(covariance);
    if (rotation_output != nullptr) {
        std::copy(rotation.begin(), rotation.end(), rotation_output);
    }
    if (translation_output != nullptr) {
        for (int axis = 0; axis < 3; ++axis) {
            translation_output[axis] = center_b[axis]
                - center_a[0] * rotation[axis]
                - center_a[1] * rotation[3 + axis]
                - center_a[2] * rotation[6 + axis];
        }
    }

    const bool need_rmsd =
        (metric_mask & (kMetricRmsd | kMetricNrmsdShort)) != 0U;
    RmsdScalar aligned_squared_sum = 0.0F;
    RmsdScalar aligned_dot_sum = 0.0F;
    for (py::ssize_t atom = 0; atom < length; ++atom) {
        const RmsdScalar ax = coords_a[atom * 3] - center_a[0];
        const RmsdScalar ay = coords_a[atom * 3 + 1] - center_a[1];
        const RmsdScalar az = coords_a[atom * 3 + 2] - center_a[2];
        const RmsdScalar bx = coords_b[atom * 3] - center_b[0];
        const RmsdScalar by = coords_b[atom * 3 + 1] - center_b[1];
        const RmsdScalar bz = coords_b[atom * 3 + 2] - center_b[2];
        const RmsdScalar aligned_x = ax * rotation[0] + ay * rotation[3] + az * rotation[6];
        const RmsdScalar aligned_y = ax * rotation[1] + ay * rotation[4] + az * rotation[7];
        const RmsdScalar aligned_z = ax * rotation[2] + ay * rotation[5] + az * rotation[8];
        const RmsdScalar dx = aligned_x - bx;
        const RmsdScalar dy = aligned_y - by;
        const RmsdScalar dz = aligned_z - bz;
        const RmsdScalar distance_squared = dx * dx + dy * dy + dz * dz;
        if (aligned_output != nullptr) {
            aligned_output[atom] = std::sqrt(distance_squared);
        }
        if (accumulate_metrics) {
            if (need_rmsd) {
                aligned_squared_sum += distance_squared;
            }
        }
        if (geometry_output != nullptr) {
            aligned_dot_sum += aligned_x * bx + aligned_y * by + aligned_z * bz;
        }
    }
    if (geometry_output != nullptr) {
        geometry_output[0] = std::sqrt(centered_squared_a * inverse_length);
        geometry_output[1] = std::sqrt(centered_squared_b * inverse_length);
        const RmsdScalar norm_product = std::sqrt(centered_squared_a * centered_squared_b);
        geometry_output[2] = norm_product > 0.0F ? aligned_dot_sum / norm_product : 0.0F;
    }

    const RmsdScalar rmsd_value = need_rmsd
        ? std::sqrt(aligned_squared_sum * inverse_length)
        : 0.0F;
    return {
        rmsd_value,
        need_rmsd ? rmsd_value / nrmsd_short_scale : 0.0F,
    };
}

}  // namespace rmsd_native
