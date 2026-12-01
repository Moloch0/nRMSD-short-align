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
        "compute_aligned_distances_batch",
        &compute_aligned_distances_batch,
        py::arg("coords_a"),
        py::arg("coords_b"),
        py::arg("num_threads") = 0
    );
    module.def(
        "compute_details_batch",
        &compute_details_batch,
        py::arg("coords_a"),
        py::arg("coords_b"),
        py::arg("num_threads") = 0
    );
    module.def("max_threads", &available_threads);
    module.attr("DTYPE_CONTRACT_VERSION") = kDtypeContractVersion;
    module.attr("RMSD_API_VERSION") = kRmsdApiVersion;
    module.attr("RMSD_DTYPE_NAME") = py::dtype::of<RmsdScalar>().attr("name");
    module.attr("RMSD_DTYPE_ITEMSIZE") = sizeof(RmsdScalar);
#ifdef _OPENMP
    module.attr("OPENMP_ENABLED") = true;
#else
    module.attr("OPENMP_ENABLED") = false;
#endif
}
