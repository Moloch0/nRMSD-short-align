#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace nrmsd_short_align {
namespace geometry {
namespace common {

struct Jacobi4x4Policy {
    int max_sweeps;
    int epsilon_multiplier;
    bool clamp_diagonal_scale;
    bool use_hypot;
};

template <typename Scalar>
inline std::array<Scalar, 4> largest_eigenvector_4x4(
    std::array<Scalar, 16> matrix,
    const Jacobi4x4Policy& policy
) {
    std::array<Scalar, 16> vectors{};
    for (int index = 0; index < 4; ++index) {
        vectors[index * 4 + index] = Scalar(1);
    }
    for (int sweep = 0; sweep < policy.max_sweeps; ++sweep) {
        Scalar largest_off_diagonal = Scalar(0);
        for (int p = 0; p < 3; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                const Scalar apq = matrix[p * 4 + q];
                largest_off_diagonal = std::max(largest_off_diagonal, std::abs(apq));
                if (apq == Scalar(0)) {
                    continue;
                }
                const Scalar app = matrix[p * 4 + p];
                const Scalar aqq = matrix[q * 4 + q];
                const Scalar tau = (aqq - app) / (Scalar(2) * apq);
                const Scalar denominator_tail = policy.use_hypot
                    ? std::hypot(Scalar(1), tau)
                    : std::sqrt(Scalar(1) + tau * tau);
                const Scalar tangent = std::copysign(
                    Scalar(1) / (std::abs(tau) + denominator_tail), tau
                );
                const Scalar cosine = Scalar(1) / std::sqrt(Scalar(1) + tangent * tangent);
                const Scalar sine = tangent * cosine;
                for (int k = 0; k < 4; ++k) {
                    if (k == p || k == q) {
                        continue;
                    }
                    const Scalar akp = matrix[k * 4 + p];
                    const Scalar akq = matrix[k * 4 + q];
                    matrix[k * 4 + p] = cosine * akp - sine * akq;
                    matrix[p * 4 + k] = matrix[k * 4 + p];
                    matrix[k * 4 + q] = sine * akp + cosine * akq;
                    matrix[q * 4 + k] = matrix[k * 4 + q];
                }
                matrix[p * 4 + p] = app - tangent * apq;
                matrix[q * 4 + q] = aqq + tangent * apq;
                matrix[p * 4 + q] = Scalar(0);
                matrix[q * 4 + p] = Scalar(0);
                for (int k = 0; k < 4; ++k) {
                    const Scalar vkp = vectors[k * 4 + p];
                    const Scalar vkq = vectors[k * 4 + q];
                    vectors[k * 4 + p] = cosine * vkp - sine * vkq;
                    vectors[k * 4 + q] = sine * vkp + cosine * vkq;
                }
            }
        }
        Scalar diagonal_scale = Scalar(0);
        for (int index = 0; index < 4; ++index) {
            diagonal_scale = std::max(
                diagonal_scale, std::abs(matrix[index * 4 + index])
            );
        }
        if (policy.clamp_diagonal_scale) {
            diagonal_scale = std::max(diagonal_scale, Scalar(1));
        }
        if (
            largest_off_diagonal
            <= Scalar(policy.epsilon_multiplier)
                * std::numeric_limits<Scalar>::epsilon()
                * diagonal_scale
        ) {
            break;
        }
    }
    int largest = 0;
    for (int index = 1; index < 4; ++index) {
        if (matrix[index * 4 + index] > matrix[largest * 4 + largest]) {
            largest = index;
        }
    }
    std::array<Scalar, 4> result{};
    Scalar norm_squared = Scalar(0);
    for (int index = 0; index < 4; ++index) {
        result[index] = vectors[index * 4 + largest];
        norm_squared += result[index] * result[index];
    }
    const Scalar inverse_norm = Scalar(1) / std::sqrt(norm_squared);
    for (Scalar& value : result) {
        value *= inverse_norm;
    }
    return result;
}

}  // namespace common
}  // namespace geometry
}  // namespace nrmsd_short_align
