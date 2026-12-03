#include "internal.hpp"

using namespace rmsd_native;

PYBIND11_MODULE(rmsd, module) {
    module.doc() = "Float32 OpenMP backend for RMSD and nRMSD-short metrics";
    module.def(
        "compute_metrics_batch",
        &compute_metrics_batch,
        py::arg("coords_a"),
        py::arg("coords_b"),
        py::arg("metric_mask"),
        py::arg("nrmsd_short_lookup"),
        py::arg("nrmsd_short_lookup_min"),
        py::arg("num_threads")
    );
    module.def(
        "compute_details_batch",
        &compute_details_batch,
        py::arg("coords_a"),
        py::arg("coords_b"),
        py::arg("num_threads") =
            nrmsd_short_align::native_common::default_requested_threads
    );
    module.def(
        "compute_details_ragged",
        &compute_details_ragged,
        py::arg("coords_a"),
        py::arg("coords_b"),
        py::arg("offsets"),
        py::arg("num_threads") =
            nrmsd_short_align::native_common::default_requested_threads
    );
    module.def("openmp_max_threads", &openmp_max_threads);
    module.attr("DTYPE_CONTRACT_VERSION") =
        nrmsd_short_align::native_common::dtype_contract_version;
    module.attr("RMSD_API_VERSION") = kRmsdApiVersion;
#ifdef _OPENMP
    module.attr("OPENMP_ENABLED") = true;
#else
    module.attr("OPENMP_ENABLED") = false;
#endif
}
