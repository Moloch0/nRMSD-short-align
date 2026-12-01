#pragma once

#include "../internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

struct CorrespondenceFitOptions {
    bool double_precision = false;
    bool compute_sse = true;
};

FitResult fit_correspondence_indices(
    const Scalar* query,
    const Scalar* target,
    const int* query_indices,
    const int* target_indices,
    int matched_length,
    CorrespondenceFitOptions options = CorrespondenceFitOptions{}
);

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
