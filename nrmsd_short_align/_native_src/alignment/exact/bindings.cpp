#include "internal.hpp"

using namespace nrmsd_short_align::kernels::alignment::exact;

PYBIND11_MODULE(exact, module) {
    module.doc() = "Exact ordered and gapless RMSD-alignment kernels";
    module.def(
        "scan_anchor_rmsd",
        &scan_anchor_rmsd,
        py::arg("coordinates"),
        py::arg("anchor"),
        py::arg("num_threads") = 0
    );
    module.def(
        "scan_anchor_rmsd_batch",
        &scan_anchor_rmsd_batch,
        py::arg("coordinates"),
        py::arg("anchors"),
        py::arg("num_threads") = 0
    );
    module.def(
        "sample_uniform_nrmsd",
        &sample_uniform_nrmsd,
        py::arg("coordinates"),
        py::arg("anchors"),
        py::arg("nrmsd_scale"),
        py::arg("target_count"),
        py::arg("minimum_nrmsd") = 0.0,
        py::arg("maximum_nrmsd") = 0.5,
        py::arg("maximum_target_error") = 0.0,
        py::arg("zero_rmsd_epsilon") = 1e-6,
        py::arg("num_threads") = 0
    );
    module.def(
        "select_uniform_nrmsd_candidates",
        &select_uniform_nrmsd_candidates,
        py::arg("left"),
        py::arg("right"),
        py::arg("rmsd"),
        py::arg("nrmsd"),
        py::arg("target_count"),
        py::arg("minimum_nrmsd") = 0.0,
        py::arg("maximum_nrmsd") = 0.5
    );
    module.def(
        "align_exact",
        &align_exact,
        py::arg("query"),
        py::arg("target"),
        py::arg("scales"),
        py::arg("min_matches"),
        py::arg("local_iterations") = 3,
        py::arg("max_nodes") = 0,
        py::arg("max_seconds") = 0.0
    );
    module.def(
        "align_gapless_exact",
        &align_gapless_exact,
        py::arg("query"),
        py::arg("target"),
        py::arg("scales"),
        py::arg("min_matches"),
        py::arg("match_limit")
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
        py::arg("num_threads") = 0
    );
    module.def(
        "align_exact_pairs",
        &align_exact_pairs,
        py::arg("coordinates"),
        py::arg("left"),
        py::arg("right"),
        py::arg("scales"),
        py::arg("coverage") = 0.8,
        py::arg("local_iterations") = 3,
        py::arg("max_nodes") = 0,
        py::arg("max_seconds") = 0.0,
        py::arg("num_threads") = 0,
        py::arg("incumbent_correspondence") = py::none(),
        py::arg("incumbent_matches") = py::none()
    );
    module.def("max_threads", &available_threads);
}
