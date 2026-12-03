#include "internal.hpp"

using namespace nrmsd_short_align::kernels::alignment::exact;

PYBIND11_MODULE(exact, module) {
    module.doc() = "Exact ordered and gapless RMSD-alignment kernels";
    module.def(
        "align_exact_cross_batch",
        &align_exact_cross_batch,
        py::arg("queries"),
        py::arg("targets"),
        py::arg("scales"),
        py::arg("min_matches"),
        py::arg("local_iterations") = 3,
        py::arg("max_nodes") = 0,
        py::arg("max_seconds") = 0.0,
        py::arg("num_threads") =
            nrmsd_short_align::native_common::default_requested_threads
    );
    module.def(
        "align_gapless_exact_cross_batch",
        &align_gapless_exact_cross_batch,
        py::arg("query_coordinates"),
        py::arg("target_coordinates"),
        py::arg("left"),
        py::arg("right"),
        py::arg("scales"),
        py::arg("min_matches"),
        py::arg("match_limit"),
        py::arg("num_threads") =
            nrmsd_short_align::native_common::default_requested_threads
    );
    module.attr("DTYPE_CONTRACT_VERSION") =
        nrmsd_short_align::native_common::dtype_contract_version;
    module.attr("EXACT_ALIGNMENT_API_VERSION") = exact_alignment_api_version;
}
