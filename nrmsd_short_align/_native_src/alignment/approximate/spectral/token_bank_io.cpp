#include "token_bank_io.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

template <typename Value>
py::array_t<Value> make_token_metadata_array(
    int node_count,
    int token_count,
    bool per_node_metadata
) {
    if (per_node_metadata) {
        return py::array_t<Value>({
            static_cast<py::ssize_t>(node_count),
            static_cast<py::ssize_t>(token_count),
        });
    }
    return py::array_t<Value>(token_count);
}

SpectralTokenBankArrays::SpectralTokenBankArrays(
    int node_count,
    int token_count,
    bool per_node_metadata
) : centroids({
        static_cast<py::ssize_t>(node_count),
        static_cast<py::ssize_t>(token_count),
        py::ssize_t{3},
    }),
    axes({
        static_cast<py::ssize_t>(node_count),
        static_cast<py::ssize_t>(token_count),
        py::ssize_t{3},
        py::ssize_t{3},
    }),
    descriptors({
        static_cast<py::ssize_t>(node_count),
        static_cast<py::ssize_t>(token_count),
        py::ssize_t{3},
    }),
    weights(make_token_metadata_array<Scalar>(
        node_count, token_count, per_node_metadata
    )),
    starts(make_token_metadata_array<std::int16_t>(
        node_count, token_count, per_node_metadata
    )),
    lengths(make_token_metadata_array<std::int16_t>(
        node_count, token_count, per_node_metadata
    )),
    centroid_data(centroids.mutable_data()),
    axes_data(axes.mutable_data()),
    descriptor_data(descriptors.mutable_data()),
    weight_data(weights.mutable_data()),
    start_data(starts.mutable_data()),
    length_data(lengths.mutable_data()) {}

void SpectralTokenBankArrays::write_record(
    int node,
    int token,
    int token_count,
    const SpectralTokenRecord& record,
    Scalar weight
) {
    write_geometry(node, token, token_count, record);
    const std::size_t offset =
        static_cast<std::size_t>(node) * token_count + token;
    weight_data[offset] = weight;
    start_data[offset] = record.start;
    length_data[offset] = record.length;
}

void SpectralTokenBankArrays::write_geometry(
    int node,
    int token,
    int token_count,
    const SpectralTokenRecord& record
) {
    const std::size_t offset =
        static_cast<std::size_t>(node) * token_count + token;
    std::copy(
        record.centroid.begin(), record.centroid.end(), centroid_data + offset * 3
    );
    std::copy(record.axes.begin(), record.axes.end(), axes_data + offset * 9);
    std::copy(
        record.descriptor.begin(),
        record.descriptor.end(),
        descriptor_data + offset * 3
    );
}

py::dict SpectralTokenBankArrays::result(
    int token_count,
    double elapsed_seconds,
    int threads
) {
    py::dict output;
    output["centroids"] = std::move(centroids);
    output["axes"] = std::move(axes);
    output["descriptors"] = std::move(descriptors);
    output["weights"] = std::move(weights);
    output["starts"] = std::move(starts);
    output["lengths"] = std::move(lengths);
    output["token_count"] = token_count;
    output["elapsed_seconds"] = elapsed_seconds;
    output["threads"] = threads;
    return output;
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
