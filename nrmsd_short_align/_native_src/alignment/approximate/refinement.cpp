#include "spectral/spectral_internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

ApproximateCorrespondenceState advance_approximate_correspondence_state(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Scalar* scale_data,
    int min_matches,
    int match_limit,
    const ApproximateCorrespondenceState& source,
    FastDPWorkspace& workspace
) {
    const FastFixedTransformResult fixed = fixed_transform_dp_fast_workspace(
        query,
        target,
        query_length,
        target_length,
        source.pose,
        scale_data,
        min_matches,
        match_limit,
        workspace
    );
    const FitResult fitted = fit_correspondence_masks(
        query,
        target,
        fixed.query_mask,
        fixed.target_mask,
        fixed.matched_length
    );

    ApproximateCorrespondenceState next;
    next.pose = fitted.pose;
    next.query_mask = fixed.query_mask;
    next.target_mask = fixed.target_mask;
    next.code = fixed.code;
    next.matched_length = fixed.matched_length;
    next.multiplicity = source.multiplicity;
    next.proposal_mass = source.proposal_mass;
    next.rmsd = std::sqrt(
        static_cast<double>(fitted.sse) / fixed.matched_length
    );
    next.objective = next.rmsd / scale_data[fixed.matched_length];
    return next;
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
