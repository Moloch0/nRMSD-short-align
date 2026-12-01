#include "identity_rmsd.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

IdentityRmsdMoments identity_rmsd_moments(
    const float* coordinates,
    int length
) {
    IdentityRmsdMoments result;
    for (int residue = 0; residue < length; ++residue) {
        const float* point = coordinates + static_cast<std::size_t>(residue) * 3;
        result.center[0] += point[0];
        result.center[1] += point[1];
        result.center[2] += point[2];
    }
    const double inverse_length = 1.0 / static_cast<double>(length);
    for (double& value : result.center) {
        value *= inverse_length;
    }
    for (int residue = 0; residue < length; ++residue) {
        const float* point = coordinates + static_cast<std::size_t>(residue) * 3;
        const double x = static_cast<double>(point[0]) - result.center[0];
        const double y = static_cast<double>(point[1]) - result.center[1];
        const double z = static_cast<double>(point[2]) - result.center[2];
        result.centered_squared += x * x + y * y + z * z;
    }
    return result;
}

double identity_rmsd_from_moments(
    const float* query,
    const float* target,
    const IdentityRmsdMoments& query_moments,
    const IdentityRmsdMoments& target_moments,
    int length
) {
    std::array<double, 9> covariance{};
    for (int residue = 0; residue < length; ++residue) {
        const float* x = query + static_cast<std::size_t>(residue) * 3;
        const float* y = target + static_cast<std::size_t>(residue) * 3;
        covariance[0] += static_cast<double>(x[0]) * y[0];
        covariance[1] += static_cast<double>(x[0]) * y[1];
        covariance[2] += static_cast<double>(x[0]) * y[2];
        covariance[3] += static_cast<double>(x[1]) * y[0];
        covariance[4] += static_cast<double>(x[1]) * y[1];
        covariance[5] += static_cast<double>(x[1]) * y[2];
        covariance[6] += static_cast<double>(x[2]) * y[0];
        covariance[7] += static_cast<double>(x[2]) * y[1];
        covariance[8] += static_cast<double>(x[2]) * y[2];
    }
    const double count = static_cast<double>(length);
    for (int query_axis = 0; query_axis < 3; ++query_axis) {
        for (int target_axis = 0; target_axis < 3; ++target_axis) {
            covariance[query_axis * 3 + target_axis] -= count
                * query_moments.center[query_axis]
                * target_moments.center[target_axis];
        }
    }
    const auto rotation = optimal_row_rotation(covariance);
    double aligned_dot = 0.0;
    for (int element = 0; element < 9; ++element) {
        aligned_dot += rotation[element] * covariance[element];
    }
    const double squared_sum = std::max(
        0.0,
        query_moments.centered_squared
            + target_moments.centered_squared
            - 2.0 * aligned_dot
    );
    return std::sqrt(squared_sum / count);
}

float identity_rmsd_float(
    const float* query,
    const float* target,
    int length
) {
    std::array<float, 3> center_query{};
    std::array<float, 3> center_target{};
    for (int index = 0; index < length; ++index) {
        const float* x = query + index * 3;
        const float* y = target + index * 3;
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
        const float* x = query + index * 3;
        const float* y = target + index * 3;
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
    const auto rotation = optimal_row_rotation(covariance);
    std::array<float, 3> translation{};
    for (int axis = 0; axis < 3; ++axis) {
        translation[axis] = center_target[axis]
            - center_query[0] * rotation[axis]
            - center_query[1] * rotation[3 + axis]
            - center_query[2] * rotation[6 + axis];
    }
    float sse = 0.0F;
    for (int index = 0; index < length; ++index) {
        const float* x = query + index * 3;
        const float* y = target + index * 3;
        for (int axis = 0; axis < 3; ++axis) {
            const float aligned = x[0] * rotation[axis]
                + x[1] * rotation[3 + axis]
                + x[2] * rotation[6 + axis]
                + translation[axis];
            const float residual = aligned - y[axis];
            sse += residual * residual;
        }
    }
    return std::sqrt(std::max(0.0F, sse) / static_cast<float>(length));
}

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
