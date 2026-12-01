#pragma once

#include "common/row_rotation.hpp"

#include <immintrin.h>

namespace nrmsd_short_align::kernels::alignment::approximate {

// One float32 lane per independent Davenport matrix. Each lane retains the
// scalar Jacobi pivot order, hypot rounding, and sweep termination condition.
__attribute__((target("avx2")))
inline void jacobi_row_rotations_avx2(
    const float (&covariances)[9][8], std::array<float, 9> (&rotations)[8],
    const nrmsd_short_align::geometry::common::Jacobi4x4Policy& policy
) {
    alignas(32) float packed[16][8];
    for (int lane = 0; lane < 8; ++lane) {
        std::array<float, 9> covariance;
        for (int index = 0; index < 9; ++index) covariance[index] = covariances[index][lane];
        const auto davenport = nrmsd_short_align::geometry::common::davenport_matrix(covariance);
        for (int index = 0; index < 16; ++index) packed[index][lane] = davenport[index];
    }
    const auto zero = _mm256_setzero_ps();
    const auto one = _mm256_set1_ps(1.0F);
    const auto two = _mm256_set1_ps(2.0F);
    const auto sign = _mm256_set1_ps(-0.0F);
    const auto epsilon = _mm256_set1_ps(
        policy.epsilon_multiplier * std::numeric_limits<float>::epsilon());
    __m256 matrix[16];
    __m256 vectors[16];
    for (int index = 0; index < 16; ++index) {
        matrix[index] = _mm256_load_ps(packed[index]);
        vectors[index] = (index / 4 == index % 4) ? one : zero;
    }
    auto active = _mm256_cmp_ps(zero, zero, _CMP_EQ_OQ);
    for (int sweep = 0; sweep < policy.max_sweeps; ++sweep) {
        auto largest = zero;
        for (int p = 0; p < 3; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                const auto apq = matrix[p * 4 + q];
                largest = _mm256_max_ps(_mm256_andnot_ps(sign, apq), largest);
                const auto pivot = _mm256_and_ps(active,
                    _mm256_cmp_ps(apq, zero, _CMP_NEQ_UQ));
                const int lanes = _mm256_movemask_ps(pivot);
                if (lanes == 0) continue;
                const auto app = matrix[p * 4 + p];
                const auto aqq = matrix[q * 4 + q];
                const auto tau = _mm256_div_ps(_mm256_sub_ps(aqq, app),
                    _mm256_mul_ps(two, _mm256_blendv_ps(one, apq, pivot)));
                alignas(32) float taus[8];
                alignas(32) float tails[8];
                _mm256_store_ps(taus, tau);
                for (int lane = 0; lane < 8; ++lane) {
                    tails[lane] = (lanes & (1 << lane)) ? std::hypot(1.0F, taus[lane]) : 1.0F;
                }
                const auto magnitude = _mm256_div_ps(one, _mm256_add_ps(
                    _mm256_andnot_ps(sign, tau), _mm256_load_ps(tails)));
                const auto tangent = _mm256_or_ps(
                    _mm256_andnot_ps(sign, magnitude), _mm256_and_ps(sign, tau));
                const auto cosine = _mm256_div_ps(one, _mm256_sqrt_ps(_mm256_add_ps(
                    one, _mm256_mul_ps(tangent, tangent))));
                const auto sine = _mm256_mul_ps(tangent, cosine);
                for (int k = 0; k < 4; ++k) {
                    if (k == p || k == q) continue;
                    auto& akp = matrix[k * 4 + p];
                    auto& akq = matrix[k * 4 + q];
                    const auto next_p = _mm256_sub_ps(_mm256_mul_ps(cosine, akp), _mm256_mul_ps(sine, akq));
                    const auto next_q = _mm256_add_ps(_mm256_mul_ps(sine, akp), _mm256_mul_ps(cosine, akq));
                    matrix[p * 4 + k] = akp = _mm256_blendv_ps(akp, next_p, pivot);
                    matrix[q * 4 + k] = akq = _mm256_blendv_ps(akq, next_q, pivot);
                }
                const auto diagonal_change = _mm256_mul_ps(tangent, apq);
                matrix[p * 4 + p] = _mm256_blendv_ps(app, _mm256_sub_ps(app, diagonal_change), pivot);
                matrix[q * 4 + q] = _mm256_blendv_ps(aqq, _mm256_add_ps(aqq, diagonal_change), pivot);
                matrix[p * 4 + q] = matrix[q * 4 + p] = _mm256_blendv_ps(apq, zero, pivot);
                for (int k = 0; k < 4; ++k) {
                    auto& vkp = vectors[k * 4 + p];
                    auto& vkq = vectors[k * 4 + q];
                    const auto next_p = _mm256_sub_ps(_mm256_mul_ps(cosine, vkp), _mm256_mul_ps(sine, vkq));
                    const auto next_q = _mm256_add_ps(_mm256_mul_ps(sine, vkp), _mm256_mul_ps(cosine, vkq));
                    vkp = _mm256_blendv_ps(vkp, next_p, pivot);
                    vkq = _mm256_blendv_ps(vkq, next_q, pivot);
                }
            }
        }
        auto diagonal = policy.clamp_diagonal_scale ? one : zero;
        for (int index = 0; index < 16; index += 5) {
            diagonal = _mm256_max_ps(_mm256_andnot_ps(sign, matrix[index]), diagonal);
        }
        const auto done = _mm256_cmp_ps(largest, _mm256_mul_ps(epsilon, diagonal), _CMP_LE_OQ);
        active = _mm256_andnot_ps(done, active);
        if (_mm256_movemask_ps(active) == 0) break;
    }

    for (int index = 0; index < 16; ++index) _mm256_store_ps(packed[index], vectors[index]);
    alignas(32) float diagonal[4][8];
    for (int index = 0; index < 4; ++index) _mm256_store_ps(diagonal[index], matrix[index * 5]);
    for (int lane = 0; lane < 8; ++lane) {
        int largest = 0;
        for (int index = 1; index < 4; ++index) {
            if (diagonal[index][lane] > diagonal[largest][lane]) largest = index;
        }
        std::array<float, 4> quaternion;
        float norm_squared = 0.0F;
        for (int index = 0; index < 4; ++index) {
            const auto value = packed[index * 4 + largest][lane];
            quaternion[index] = value;
            norm_squared += value * value;
        }
        const auto inverse_norm = 1.0F / std::sqrt(norm_squared);
        for (auto& value : quaternion) value *= inverse_norm;
        rotations[lane] = nrmsd_short_align::geometry::common::quaternion_to_row_rotation(quaternion);
    }
}

}  // namespace nrmsd_short_align::kernels::alignment::approximate
