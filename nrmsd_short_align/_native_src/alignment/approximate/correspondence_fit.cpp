#include "common/correspondence_fit.hpp"
#include "common/legacy_kabsch_3x3.hpp"
#include "common/row_rotation.hpp"

#if defined(__x86_64__) || defined(__i386__)
#include "jacobi_avx2.hpp"
#include <immintrin.h>
#endif

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

static constexpr nrmsd_short_align::geometry::common::Jacobi4x4Policy row_rotation_policy{
    20, 8, true, true,
};

std::array<Scalar, 9> optimal_row_rotation(const std::array<Scalar, 9>& covariance) {
    return nrmsd_short_align::geometry::common::optimal_row_rotation(
        covariance, row_rotation_policy
    );
}

std::array<Scalar, 9> fast_fragment_row_rotation(
    const std::array<Scalar, 9>& covariance
) {
    double transposed_covariance[3][3];
    for (int target_axis = 0; target_axis < 3; ++target_axis) {
        for (int query_axis = 0; query_axis < 3; ++query_axis) {
            transposed_covariance[target_axis][query_axis] =
                covariance[query_axis * 3 + target_axis];
        }
    }
    double column_rotation[3][3];
    nrmsd_short_align::geometry::common::legacy_kabsch_rotation_from_covariance(
        transposed_covariance, column_rotation
    );
    std::array<Scalar, 9> row_rotation{};
    for (int query_axis = 0; query_axis < 3; ++query_axis) {
        for (int target_axis = 0; target_axis < 3; ++target_axis) {
            row_rotation[query_axis * 3 + target_axis] = static_cast<Scalar>(
                column_rotation[target_axis][query_axis]
            );
        }
    }
    return row_rotation;
}

std::array<double, 9> optimal_row_rotation_double(
    const std::array<double, 9>& covariance
) {
    static constexpr nrmsd_short_align::geometry::common::Jacobi4x4Policy policy{
        32, 16, true, true,
    };
    return nrmsd_short_align::geometry::common::optimal_row_rotation(
        covariance, policy
    );
}

FitResult fit_correspondence(
    const Scalar* query,
    const Scalar* target,
    const std::vector<std::pair<int, int>>& correspondence
) {
    std::vector<int> query_indices;
    std::vector<int> target_indices;
    query_indices.reserve(correspondence.size());
    target_indices.reserve(correspondence.size());
    for (const auto& pair : correspondence) {
        query_indices.push_back(pair.first);
        target_indices.push_back(pair.second);
    }
    return fit_correspondence_indices(
        query,
        target,
        query_indices.data(),
        target_indices.data(),
        static_cast<int>(correspondence.size())
    );
}

FitResult fit_correspondence_masks(
    const Scalar* query,
    const Scalar* target,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    bool compute_sse
) {
    std::array<int, 32> query_indices{};
    std::array<int, 32> target_indices{};
    std::uint32_t query_remaining = query_mask;
    std::uint32_t target_remaining = target_mask;
    for (int rank = 0; rank < matched_length; ++rank) {
        query_indices[rank] = __builtin_ctz(query_remaining);
        target_indices[rank] = __builtin_ctz(target_remaining);
        query_remaining &= query_remaining - 1;
        target_remaining &= target_remaining - 1;
    }
    CorrespondenceFitOptions options;
    options.compute_sse = compute_sse;
    return fit_correspondence_indices(
        query,
        target,
        query_indices.data(),
        target_indices.data(),
        matched_length,
        options
    );
}

namespace {

#if defined(__x86_64__) || defined(__i386__)

__attribute__((target("avx2")))
void fit_correspondence_masks_pose_batch_avx2(
    const Scalar* query,
    const Scalar* target,
    const std::uint32_t* query_masks,
    const std::uint32_t* target_masks,
    const int* matched_lengths,
    int correspondence_count,
    Pose* poses
) {
    constexpr int lane_count = 8;
    int base = 0;
    for (; base + lane_count <= correspondence_count; base += lane_count) {
        alignas(32) Scalar query_x[lane_count];
        alignas(32) Scalar query_y[lane_count];
        alignas(32) Scalar query_z[lane_count];
        alignas(32) Scalar target_x[lane_count];
        alignas(32) Scalar target_y[lane_count];
        alignas(32) Scalar target_z[lane_count];
        alignas(32) Scalar inverse_length[lane_count];
        alignas(32) Scalar center_query[3][lane_count];
        alignas(32) Scalar center_target[3][lane_count];
        alignas(32) Scalar covariance[9][lane_count];
        std::uint32_t query_remaining[lane_count];
        std::uint32_t target_remaining[lane_count];
        int maximum_length = 0;
        for (int lane = 0; lane < lane_count; ++lane) {
            query_remaining[lane] = query_masks[base + lane];
            target_remaining[lane] = target_masks[base + lane];
            maximum_length = std::max(
                maximum_length, matched_lengths[base + lane]
            );
            inverse_length[lane] = Scalar(1) /
                static_cast<Scalar>(matched_lengths[base + lane]);
        }

        __m256 center_query_x = _mm256_setzero_ps();
        __m256 center_query_y = _mm256_setzero_ps();
        __m256 center_query_z = _mm256_setzero_ps();
        __m256 center_target_x = _mm256_setzero_ps();
        __m256 center_target_y = _mm256_setzero_ps();
        __m256 center_target_z = _mm256_setzero_ps();
        for (int rank = 0; rank < maximum_length; ++rank) {
            for (int lane = 0; lane < lane_count; ++lane) {
                if (rank < matched_lengths[base + lane]) {
                    const int query_index = __builtin_ctz(query_remaining[lane]);
                    const int target_index = __builtin_ctz(target_remaining[lane]);
                    query_remaining[lane] &= query_remaining[lane] - 1;
                    target_remaining[lane] &= target_remaining[lane] - 1;
                    const Scalar* x = query + query_index * 3;
                    const Scalar* y = target + target_index * 3;
                    query_x[lane] = x[0];
                    query_y[lane] = x[1];
                    query_z[lane] = x[2];
                    target_x[lane] = y[0];
                    target_y[lane] = y[1];
                    target_z[lane] = y[2];
                } else {
                    query_x[lane] = query_y[lane] = query_z[lane] = 0.0F;
                    target_x[lane] = target_y[lane] = target_z[lane] = 0.0F;
                }
            }
            center_query_x = _mm256_add_ps(
                center_query_x, _mm256_load_ps(query_x)
            );
            center_query_y = _mm256_add_ps(
                center_query_y, _mm256_load_ps(query_y)
            );
            center_query_z = _mm256_add_ps(
                center_query_z, _mm256_load_ps(query_z)
            );
            center_target_x = _mm256_add_ps(
                center_target_x, _mm256_load_ps(target_x)
            );
            center_target_y = _mm256_add_ps(
                center_target_y, _mm256_load_ps(target_y)
            );
            center_target_z = _mm256_add_ps(
                center_target_z, _mm256_load_ps(target_z)
            );
        }
        const __m256 inverse = _mm256_load_ps(inverse_length);
        center_query_x = _mm256_mul_ps(center_query_x, inverse);
        center_query_y = _mm256_mul_ps(center_query_y, inverse);
        center_query_z = _mm256_mul_ps(center_query_z, inverse);
        center_target_x = _mm256_mul_ps(center_target_x, inverse);
        center_target_y = _mm256_mul_ps(center_target_y, inverse);
        center_target_z = _mm256_mul_ps(center_target_z, inverse);
        _mm256_store_ps(center_query[0], center_query_x);
        _mm256_store_ps(center_query[1], center_query_y);
        _mm256_store_ps(center_query[2], center_query_z);
        _mm256_store_ps(center_target[0], center_target_x);
        _mm256_store_ps(center_target[1], center_target_y);
        _mm256_store_ps(center_target[2], center_target_z);

        for (int lane = 0; lane < lane_count; ++lane) {
            query_remaining[lane] = query_masks[base + lane];
            target_remaining[lane] = target_masks[base + lane];
        }
        __m256 covariance_vectors[9];
        for (auto& value : covariance_vectors) {
            value = _mm256_setzero_ps();
        }
        for (int rank = 0; rank < maximum_length; ++rank) {
            for (int lane = 0; lane < lane_count; ++lane) {
                if (rank < matched_lengths[base + lane]) {
                    const int query_index = __builtin_ctz(query_remaining[lane]);
                    const int target_index = __builtin_ctz(target_remaining[lane]);
                    query_remaining[lane] &= query_remaining[lane] - 1;
                    target_remaining[lane] &= target_remaining[lane] - 1;
                    const Scalar* x = query + query_index * 3;
                    const Scalar* y = target + target_index * 3;
                    query_x[lane] = x[0];
                    query_y[lane] = x[1];
                    query_z[lane] = x[2];
                    target_x[lane] = y[0];
                    target_y[lane] = y[1];
                    target_z[lane] = y[2];
                } else {
                    query_x[lane] = center_query[0][lane];
                    query_y[lane] = center_query[1][lane];
                    query_z[lane] = center_query[2][lane];
                    target_x[lane] = center_target[0][lane];
                    target_y[lane] = center_target[1][lane];
                    target_z[lane] = center_target[2][lane];
                }
            }
            const __m256 ax = _mm256_sub_ps(
                _mm256_load_ps(query_x), center_query_x
            );
            const __m256 ay = _mm256_sub_ps(
                _mm256_load_ps(query_y), center_query_y
            );
            const __m256 az = _mm256_sub_ps(
                _mm256_load_ps(query_z), center_query_z
            );
            const __m256 bx = _mm256_sub_ps(
                _mm256_load_ps(target_x), center_target_x
            );
            const __m256 by = _mm256_sub_ps(
                _mm256_load_ps(target_y), center_target_y
            );
            const __m256 bz = _mm256_sub_ps(
                _mm256_load_ps(target_z), center_target_z
            );
            const __m256 query_axes[3] = {ax, ay, az};
            const __m256 target_axes[3] = {bx, by, bz};
            for (int query_axis = 0; query_axis < 3; ++query_axis) {
                for (int target_axis = 0; target_axis < 3; ++target_axis) {
                    const int index = query_axis * 3 + target_axis;
                    covariance_vectors[index] = _mm256_add_ps(
                        covariance_vectors[index],
                        _mm256_mul_ps(
                            query_axes[query_axis], target_axes[target_axis]
                        )
                    );
                }
            }
        }
        for (int index = 0; index < 9; ++index) {
            _mm256_store_ps(covariance[index], covariance_vectors[index]);
        }
        std::array<Scalar, 9> rotations[lane_count];
        jacobi_row_rotations_avx2(covariance, rotations, row_rotation_policy);
        for (int lane = 0; lane < lane_count; ++lane) {
            Pose& pose = poses[base + lane];
            pose.rotation = rotations[lane];
            for (int axis = 0; axis < 3; ++axis) {
                pose.translation[axis] = center_target[axis][lane]
                    - center_query[0][lane] * pose.rotation[axis]
                    - center_query[1][lane] * pose.rotation[3 + axis]
                    - center_query[2][lane] * pose.rotation[6 + axis];
            }
        }
    }
    for (; base < correspondence_count; ++base) {
        poses[base] = fit_correspondence_masks(
            query,
            target,
            query_masks[base],
            target_masks[base],
            matched_lengths[base],
            false
        ).pose;
    }
}

#endif

}  // namespace

void fit_correspondence_masks_pose_batch(
    const Scalar* query,
    const Scalar* target,
    const std::uint32_t* query_masks,
    const std::uint32_t* target_masks,
    const int* matched_lengths,
    int correspondence_count,
    bool use_lane_vectorization,
    Pose* poses
) {
    if (correspondence_count <= 0) {
        return;
    }
#if defined(__x86_64__) || defined(__i386__)
    if (use_lane_vectorization && __builtin_cpu_supports("avx2")) {
        fit_correspondence_masks_pose_batch_avx2(
            query,
            target,
            query_masks,
            target_masks,
            matched_lengths,
            correspondence_count,
            poses
        );
        return;
    }
#else
    (void) use_lane_vectorization;
#endif
    for (int index = 0; index < correspondence_count; ++index) {
        poses[index] = fit_correspondence_masks(
            query,
            target,
            query_masks[index],
            target_masks[index],
            matched_lengths[index],
            false
        ).pose;
    }
}

Scalar correspondence_sse_masks(
    const Scalar* query,
    const Scalar* target,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    const Pose& pose
) {
    Scalar sse = 0.0F;
    std::uint32_t query_remaining = query_mask;
    std::uint32_t target_remaining = target_mask;
    for (int rank = 0; rank < matched_length; ++rank) {
        const int query_index = __builtin_ctz(query_remaining);
        const int target_index = __builtin_ctz(target_remaining);
        query_remaining &= query_remaining - 1;
        target_remaining &= target_remaining - 1;
        const Scalar* x = query + query_index * 3;
        const Scalar* y = target + target_index * 3;
        for (int axis = 0; axis < 3; ++axis) {
            const Scalar aligned = x[0] * pose.rotation[axis]
                + x[1] * pose.rotation[3 + axis]
                + x[2] * pose.rotation[6 + axis]
                + pose.translation[axis];
            const Scalar residual = aligned - y[axis];
            sse += residual * residual;
        }
    }
    return sse;
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
