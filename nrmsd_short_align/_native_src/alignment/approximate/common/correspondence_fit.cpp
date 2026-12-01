#include "correspondence_fit.hpp"

#include <type_traits>

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

template <typename Accumulator>
FitResult fit_correspondence_indices_typed(
    const Scalar* query,
    const Scalar* target,
    const int* query_indices,
    const int* target_indices,
    int matched_length,
    bool compute_sse
) {
    if (matched_length <= 0) {
        throw std::invalid_argument("cannot fit an empty correspondence");
    }
    std::array<Accumulator, 3> center_query{};
    std::array<Accumulator, 3> center_target{};
    for (int rank = 0; rank < matched_length; ++rank) {
        const Scalar* x = query + query_indices[rank] * 3;
        const Scalar* y = target + target_indices[rank] * 3;
        for (int axis = 0; axis < 3; ++axis) {
            center_query[axis] += static_cast<Accumulator>(x[axis]);
            center_target[axis] += static_cast<Accumulator>(y[axis]);
        }
    }
    const Accumulator inverse_length =
        Accumulator(1) / static_cast<Accumulator>(matched_length);
    for (int axis = 0; axis < 3; ++axis) {
        center_query[axis] *= inverse_length;
        center_target[axis] *= inverse_length;
    }
    std::array<Accumulator, 9> covariance{};
    for (int rank = 0; rank < matched_length; ++rank) {
        const Scalar* x = query + query_indices[rank] * 3;
        const Scalar* y = target + target_indices[rank] * 3;
        const Accumulator ax = x[0] - center_query[0];
        const Accumulator ay = x[1] - center_query[1];
        const Accumulator az = x[2] - center_query[2];
        const Accumulator bx = y[0] - center_target[0];
        const Accumulator by = y[1] - center_target[1];
        const Accumulator bz = y[2] - center_target[2];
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
    std::array<Accumulator, 9> rotation;
    if (std::is_same<Accumulator, double>::value) {
        std::array<double, 9> covariance_double{};
        for (int index = 0; index < 9; ++index) {
            covariance_double[index] = static_cast<double>(covariance[index]);
        }
        const auto rotation_double = optimal_row_rotation_double(covariance_double);
        for (int index = 0; index < 9; ++index) {
            rotation[index] = static_cast<Accumulator>(rotation_double[index]);
        }
    } else {
        std::array<Scalar, 9> covariance_scalar{};
        for (int index = 0; index < 9; ++index) {
            covariance_scalar[index] = static_cast<Scalar>(covariance[index]);
        }
        const auto rotation_scalar = optimal_row_rotation(covariance_scalar);
        for (int index = 0; index < 9; ++index) {
            rotation[index] = static_cast<Accumulator>(rotation_scalar[index]);
        }
    }
    FitResult result;
    for (int index = 0; index < 9; ++index) {
        result.pose.rotation[index] = static_cast<Scalar>(rotation[index]);
    }
    for (int axis = 0; axis < 3; ++axis) {
        result.pose.translation[axis] = static_cast<Scalar>(
            center_target[axis]
            - center_query[0] * rotation[axis]
            - center_query[1] * rotation[3 + axis]
            - center_query[2] * rotation[6 + axis]
        );
    }
    if (!compute_sse) {
        return result;
    }
    for (int rank = 0; rank < matched_length; ++rank) {
        const Scalar* x = query + query_indices[rank] * 3;
        const Scalar* y = target + target_indices[rank] * 3;
        for (int axis = 0; axis < 3; ++axis) {
            const Scalar aligned = x[0] * result.pose.rotation[axis]
                + x[1] * result.pose.rotation[3 + axis]
                + x[2] * result.pose.rotation[6 + axis]
                + result.pose.translation[axis];
            const Scalar residual = aligned - y[axis];
            result.sse += residual * residual;
        }
    }
    return result;
}

FitResult fit_correspondence_indices(
    const Scalar* query,
    const Scalar* target,
    const int* query_indices,
    const int* target_indices,
    int matched_length,
    CorrespondenceFitOptions options
) {
    if (options.double_precision) {
        return fit_correspondence_indices_typed<double>(
            query,
            target,
            query_indices,
            target_indices,
            matched_length,
            options.compute_sse
        );
    }
    return fit_correspondence_indices_typed<Scalar>(
        query,
        target,
        query_indices,
        target_indices,
        matched_length,
        options.compute_sse
    );
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
