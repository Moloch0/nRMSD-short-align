#include "internal.hpp"
#include "spectral/spectral_internal.hpp"

using namespace nrmsd_short_align::kernels::alignment::approximate;

PYBIND11_MODULE(approximate, module) {
    module.doc() = "Native approximate kernels for RMSD alignment";
    module.def(
        "build_discrete_spectral_token_bank",
        &build_discrete_spectral_token_bank_native,
        py::arg("coordinates"), py::arg("minimum_window") = 3,
        py::arg("token_budget") = 16, py::arg("strategy") = "kcenter",
        py::arg("regular_stride_fraction") = 1.0,
        py::arg("diagnostics") = false,
        py::arg("num_threads") =
            nrmsd_short_align::native_common::default_requested_threads
    );
    module.def(
        "align_approximate_cross_batch",
        &align_approximate_cross_batch_native,
        py::arg("query_coordinates"), py::arg("target_coordinates"),
        py::arg("left"), py::arg("right"),
        py::arg("query_token_centroids"), py::arg("target_token_centroids"),
        py::arg("query_token_axes"), py::arg("target_token_axes"),
        py::arg("query_token_descriptors"),
        py::arg("target_token_descriptors"),
        py::arg("query_token_weights"), py::arg("target_token_weights"),
        py::arg("query_token_starts"), py::arg("target_token_starts"),
        py::arg("query_token_lengths"), py::arg("target_token_lengths"),
        py::arg("scales"), py::arg("min_matches"),
        py::arg("support_pair_mode") = "equal_length",
        py::arg("pose_generator") = "pca",
        py::arg("pose_ranking") = "none",
        py::arg("pose_budget") = 0,
        py::arg("density_tables") = 4,
        py::arg("density_projections") = 2,
        py::arg("density_width") = 1.0,
        py::arg("kabsch_length_prior") = 16.0,
        py::arg("correspondence_budget") = 0,
        py::arg("refinement_iterations") = 16,
        py::arg("num_threads") =
            nrmsd_short_align::native_common::default_requested_threads,
        py::arg("refinement_quotient_mode") = "online",
        py::arg("kabsch_sse_mode") = "deferred",
        py::arg("kabsch_batch_mode") = "lane",
        py::arg("diagnostics") = false,
        py::arg("audit_reference_codes") = py::none(),
        py::arg("use_band") = true,
        py::arg("execution_mode") = "pair_dynamic",
        py::arg("correspondence_mode") = "ordered"
    );
    module.attr("DTYPE_CONTRACT_VERSION") =
        nrmsd_short_align::native_common::dtype_contract_version;
    module.attr("ALIGNMENT_API_VERSION") = kAlignmentApiVersion;
}
