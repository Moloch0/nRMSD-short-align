#include "spectral_internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

namespace {

std::uint64_t spectral_hash_mix(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

struct SpectralDensityProjectionConfig {
    std::array<std::array<std::array<std::int8_t, 12>, 6>, 8> signs{};
    std::array<std::array<std::uint16_t, 6>, 8> offsets{};
};

const SpectralDensityProjectionConfig& spectral_density_projection_config() {
    static const SpectralDensityProjectionConfig config = []() {
        SpectralDensityProjectionConfig output;
        for (int table = 0; table < 8; ++table) {
            for (int projection = 0; projection < 6; ++projection) {
                for (int dimension = 0; dimension < 12; ++dimension) {
                    const std::uint64_t random = spectral_hash_mix(
                        (static_cast<std::uint64_t>(table + 1) << 40)
                        ^ (static_cast<std::uint64_t>(projection + 1) << 24)
                        ^ static_cast<std::uint64_t>(dimension + 1)
                    );
                    output.signs[table][projection][dimension] =
                        (random & 1U) == 0 ? -1 : 1;
                }
                const std::uint64_t offset_bits = spectral_hash_mix(
                    (static_cast<std::uint64_t>(table + 17) << 32)
                    ^ static_cast<std::uint64_t>(projection + 31)
                );
                output.offsets[table][projection] = static_cast<std::uint16_t>(
                    offset_bits & 0xffffU
                );
            }
        }
        return output;
    }();
    return config;
}

std::uint64_t spectral_density_key(
    const std::array<Scalar, 12>& embedding,
    int table,
    int projections,
    double width
) {
    std::uint64_t key = spectral_hash_mix(static_cast<std::uint64_t>(table));
    constexpr double inverse_sqrt_dimension = 0.28867513459481287;
    const SpectralDensityProjectionConfig& config =
        spectral_density_projection_config();
    for (int projection = 0; projection < projections; ++projection) {
        double value = 0.0;
        for (int dimension = 0; dimension < 12; ++dimension) {
            value += config.signs[table][projection][dimension]
                * embedding[dimension] * inverse_sqrt_dimension;
        }
        const double offset = width * (
            static_cast<double>(config.offsets[table][projection]) / 65536.0
        );
        const std::int64_t bin = static_cast<std::int64_t>(
            std::floor((value + offset) / width)
        );
        key ^= spectral_hash_mix(
            static_cast<std::uint64_t>(bin)
            + 0x9e3779b97f4a7c15ULL * static_cast<std::uint64_t>(projection + 1)
        ) + (key << 6) + (key >> 2);
    }
    return key;
}

}  // namespace

void rank_spectral_pose_density(
    std::vector<SpectralPoseCandidate>& candidates,
    int tables,
    int projections,
    double width,
    SpectralApproxWorkspace& workspace
) {
    workspace.density_buckets.clear();
    workspace.density_buckets.reserve(
        candidates.size() * static_cast<std::size_t>(tables) * 2
    );
    for (SpectralPoseCandidate& candidate : candidates) {
        for (int table = 0; table < tables; ++table) {
            const std::uint64_t key = spectral_density_key(
                candidate.embedding, table, projections, width
            );
            candidate.density_keys[table] = key;
            workspace.density_buckets[key] += candidate.weight;
        }
    }
    for (SpectralPoseCandidate& candidate : candidates) {
        double density = 0.0;
        for (int table = 0; table < tables; ++table) {
            density += workspace.density_buckets[candidate.density_keys[table]];
        }
        candidate.density_score = density;
    }
}

PoseRankingMode parse_pose_ranking_mode(const std::string& mode) {
    if (mode == "none") {
        return PoseRankingMode::None;
    }
    if (mode == "descriptor") {
        return PoseRankingMode::Descriptor;
    }
    if (mode == "density") {
        return PoseRankingMode::Density;
    }
    throw std::invalid_argument(
        "pose_ranking must be none, descriptor, or density"
    );
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
