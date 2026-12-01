#pragma once

#include "spectral_internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

struct SpectralTokenBankArrays {
    py::array_t<Scalar> centroids;
    py::array_t<Scalar> axes;
    py::array_t<Scalar> descriptors;
    py::array_t<Scalar> weights;
    py::array_t<std::int16_t> starts;
    py::array_t<std::int16_t> lengths;

    Scalar* centroid_data;
    Scalar* axes_data;
    Scalar* descriptor_data;
    Scalar* weight_data;
    std::int16_t* start_data;
    std::int16_t* length_data;

    SpectralTokenBankArrays(
        int node_count,
        int token_count,
        bool per_node_metadata
    );

    void write_record(
        int node,
        int token,
        int token_count,
        const SpectralTokenRecord& record,
        Scalar weight
    );

    void write_geometry(
        int node,
        int token,
        int token_count,
        const SpectralTokenRecord& record
    );

    py::dict result(
        int token_count,
        double elapsed_seconds,
        int threads
    );
};

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
