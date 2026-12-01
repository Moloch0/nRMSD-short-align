#pragma once

#include "../internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace exact {

struct IdentityRmsdMoments {
    std::array<double, 3> center{};
    double centered_squared = 0.0;
};

IdentityRmsdMoments identity_rmsd_moments(
    const float* coordinates,
    int length
);

double identity_rmsd_from_moments(
    const float* query,
    const float* target,
    const IdentityRmsdMoments& query_moments,
    const IdentityRmsdMoments& target_moments,
    int length
);

float identity_rmsd_float(
    const float* query,
    const float* target,
    int length
);

}  // namespace exact
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
