#pragma once

#include "jacobi_4x4.hpp"

#include <array>

namespace nrmsd_short_align {
namespace geometry {
namespace common {

template <typename Scalar>
inline std::array<Scalar, 16> davenport_matrix(
    const std::array<Scalar, 9>& covariance
) {
    const Scalar xx = covariance[0];
    const Scalar xy = covariance[1];
    const Scalar xz = covariance[2];
    const Scalar yx = covariance[3];
    const Scalar yy = covariance[4];
    const Scalar yz = covariance[5];
    const Scalar zx = covariance[6];
    const Scalar zy = covariance[7];
    const Scalar zz = covariance[8];
    return {
        xx + yy + zz, yz - zy,      zx - xz,       xy - yx,
        yz - zy,      xx - yy - zz, xy + yx,       zx + xz,
        zx - xz,      xy + yx,      -xx + yy - zz, yz + zy,
        xy - yx,      zx + xz,      yz + zy,       -xx - yy + zz,
    };
}

template <typename Scalar>
inline std::array<Scalar, 9> quaternion_to_row_rotation(
    const std::array<Scalar, 4>& quaternion
) {
    const Scalar w = quaternion[0];
    const Scalar x = quaternion[1];
    const Scalar y = quaternion[2];
    const Scalar z = quaternion[3];
    return {
        Scalar(1) - Scalar(2) * (y * y + z * z), Scalar(2) * (x * y + z * w),             Scalar(2) * (x * z - y * w),
        Scalar(2) * (x * y - z * w),             Scalar(1) - Scalar(2) * (x * x + z * z), Scalar(2) * (y * z + x * w),
        Scalar(2) * (x * z + y * w),             Scalar(2) * (y * z - x * w),             Scalar(1) - Scalar(2) * (x * x + y * y),
    };
}

template <typename Scalar>
inline std::array<Scalar, 9> optimal_row_rotation(
    const std::array<Scalar, 9>& covariance,
    const Jacobi4x4Policy& policy
) {
    return quaternion_to_row_rotation(
        largest_eigenvector_4x4(davenport_matrix(covariance), policy)
    );
}

}  // namespace common
}  // namespace geometry
}  // namespace nrmsd_short_align
