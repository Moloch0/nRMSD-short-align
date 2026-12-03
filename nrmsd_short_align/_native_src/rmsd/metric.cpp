#include "internal.hpp"

namespace rmsd_native {
py::list compute_metrics_batch(
    const RmsdArray& coords_a,
    const RmsdArray& coords_b,
    unsigned int metric_mask,
    const RmsdArray& nrmsd_short_lookup,
    py::ssize_t nrmsd_short_lookup_min,
    int num_threads
) {
    validate_pair_batches(coords_a, coords_b);
    const unsigned int all_metrics = kMetricRmsd | kMetricNrmsdShort;
    if (metric_mask == 0U || (metric_mask & ~all_metrics) != 0U) {
        throw std::invalid_argument(
            "compute_metrics_batch only supports rmsd and nrmsd_short"
        );
    }
    if (metric_mask & kMetricNrmsdShort) {
        if (nrmsd_short_lookup.ndim() != 1 || nrmsd_short_lookup.shape(0) <= 0) {
            throw std::invalid_argument(
                "nrmsd_short_lookup must be a non-empty one-dimensional array"
            );
        }
        if (nrmsd_short_lookup_min < 0) {
            throw std::invalid_argument("nrmsd_short_lookup_min must be non-negative");
        }
    }
    const py::ssize_t batch_size = coords_a.shape(0);
    const py::ssize_t length = coords_a.shape(1);
    const bool need_nrmsd_short = (metric_mask & kMetricNrmsdShort) != 0U;
    RmsdScalar nrmsd_short_scale = 1.0F;
    if (need_nrmsd_short) {
        const py::ssize_t index = length - nrmsd_short_lookup_min;
        if (index < 0 || index >= nrmsd_short_lookup.shape(0)) {
            throw std::invalid_argument(
                "coordinate length is outside the nrmsd_short lookup range"
            );
        }
        nrmsd_short_scale = nrmsd_short_lookup.data()[index];
        if (!(nrmsd_short_scale > 0.0F) || !std::isfinite(nrmsd_short_scale)) {
            throw std::invalid_argument("nrmsd_short lookup contains an invalid scale");
        }
    }
    const int threads = resolve_threads(num_threads, batch_size);
    py::array_t<RmsdScalar> rmsd;
    py::array_t<RmsdScalar> nrmsd_short;
    if (metric_mask & kMetricRmsd) rmsd = py::array_t<RmsdScalar>(batch_size);
    if (metric_mask & kMetricNrmsdShort) nrmsd_short = py::array_t<RmsdScalar>(batch_size);
    const RmsdScalar* input_a = coords_a.data();
    const RmsdScalar* input_b = coords_b.data();
    RmsdScalar* rmsd_output = (metric_mask & kMetricRmsd) ? rmsd.mutable_data() : nullptr;
    RmsdScalar* nrmsd_output = (metric_mask & kMetricNrmsdShort) ? nrmsd_short.mutable_data() : nullptr;

    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (batch_size > 1)
        for (py::ssize_t pair_idx = 0; pair_idx < batch_size; ++pair_idx) {
            const RmsdScalar* pair_a = length == 0 ? input_a : input_a + pair_idx * length * 3;
            const RmsdScalar* pair_b = length == 0 ? input_b : input_b + pair_idx * length * 3;
            const auto metrics = compute_pair(
                pair_a,
                pair_b,
                length,
                metric_mask,
                nrmsd_short_scale,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                true
            );
            if (rmsd_output != nullptr) rmsd_output[pair_idx] = metrics.rmsd;
            if (nrmsd_output != nullptr) nrmsd_output[pair_idx] = metrics.nrmsd_short;
        }
    }
    py::list output;
    if (metric_mask & kMetricRmsd) output.append(rmsd);
    if (metric_mask & kMetricNrmsdShort) output.append(nrmsd_short);
    return output;
}

py::dict compute_details_batch(
    const RmsdArray& coords_a,
    const RmsdArray& coords_b,
    int num_threads
) {
    validate_pair_batches(coords_a, coords_b);
    const py::ssize_t batch_size = coords_a.shape(0);
    const py::ssize_t length = coords_a.shape(1);
    if (length <= 0) {
        throw std::invalid_argument("Kabsch detail output requires a positive length");
    }
    const int threads = resolve_threads(num_threads, batch_size);
    py::array_t<RmsdScalar> rmsd(batch_size);
    py::array_t<RmsdScalar> distances({batch_size, length});
    py::array_t<RmsdScalar> rotation({batch_size, py::ssize_t(3), py::ssize_t(3)});
    py::array_t<RmsdScalar> translation({batch_size, py::ssize_t(3)});
    py::array_t<RmsdScalar> radius_a(batch_size);
    py::array_t<RmsdScalar> radius_b(batch_size);
    py::array_t<RmsdScalar> aligned_correlation(batch_size);

    const RmsdScalar* input_a = coords_a.data();
    const RmsdScalar* input_b = coords_b.data();
    RmsdScalar* rmsd_output = rmsd.mutable_data();
    RmsdScalar* distance_output = distances.mutable_data();
    RmsdScalar* rotation_output = rotation.mutable_data();
    RmsdScalar* translation_output = translation.mutable_data();
    RmsdScalar* radius_a_output = radius_a.mutable_data();
    RmsdScalar* radius_b_output = radius_b.mutable_data();
    RmsdScalar* correlation_output = aligned_correlation.mutable_data();

    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (batch_size > 1)
        for (py::ssize_t pair_idx = 0; pair_idx < batch_size; ++pair_idx) {
            const RmsdScalar* pair_a = input_a + pair_idx * length * 3;
            const RmsdScalar* pair_b = input_b + pair_idx * length * 3;
            RmsdScalar geometry[3]{};
            const auto metrics = compute_pair(
                pair_a,
                pair_b,
                length,
                kMetricRmsd,
                1.0F,
                distance_output + pair_idx * length,
                rotation_output + pair_idx * 9,
                translation_output + pair_idx * 3,
                geometry,
                true
            );
            rmsd_output[pair_idx] = metrics.rmsd;
            radius_a_output[pair_idx] = geometry[0];
            radius_b_output[pair_idx] = geometry[1];
            correlation_output[pair_idx] = geometry[2];
        }
    }

    py::dict output;
    output["rmsd"] = std::move(rmsd);
    output["distances"] = std::move(distances);
    output["rotation"] = std::move(rotation);
    output["translation"] = std::move(translation);
    output["radius_a"] = std::move(radius_a);
    output["radius_b"] = std::move(radius_b);
    output["aligned_correlation"] = std::move(aligned_correlation);
    return output;
}

py::dict compute_details_ragged(
    const RmsdArray& coords_a,
    const RmsdArray& coords_b,
    const Int64Array& offsets,
    int num_threads
) {
    if (
        coords_a.ndim() != 2
        || coords_b.ndim() != 2
        || coords_a.shape(1) != 3
        || coords_b.shape(1) != 3
        || coords_a.shape(0) != coords_b.shape(0)
    ) {
        throw std::invalid_argument(
            "ragged coordinates must have identical (total_points, 3) shapes"
        );
    }
    if (offsets.ndim() != 1 || offsets.shape(0) < 1) {
        throw std::invalid_argument("offsets must be a nonempty one-dimensional array");
    }
    const py::ssize_t pair_count = offsets.shape(0) - 1;
    const std::int64_t* offset_data = offsets.data();
    if (offset_data[0] != 0 || offset_data[pair_count] != coords_a.shape(0)) {
        throw std::invalid_argument("offsets must span the coordinate arrays");
    }
    for (py::ssize_t pair = 0; pair < pair_count; ++pair) {
        if (offset_data[pair + 1] <= offset_data[pair]) {
            throw std::invalid_argument(
                "every ragged coordinate pair must contain at least one point"
            );
        }
    }
    const int threads = resolve_threads(num_threads, pair_count);
    py::array_t<RmsdScalar> rmsd(pair_count);
    py::array_t<RmsdScalar> distances(coords_a.shape(0));
    py::array_t<RmsdScalar> rotation({pair_count, py::ssize_t(3), py::ssize_t(3)});
    py::array_t<RmsdScalar> translation({pair_count, py::ssize_t(3)});
    py::array_t<RmsdScalar> radius_a(pair_count);
    py::array_t<RmsdScalar> radius_b(pair_count);
    py::array_t<RmsdScalar> aligned_correlation(pair_count);
    const RmsdScalar* input_a = coords_a.data();
    const RmsdScalar* input_b = coords_b.data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (pair_count > 1)
        for (py::ssize_t pair = 0; pair < pair_count; ++pair) {
            const py::ssize_t begin = offset_data[pair];
            const py::ssize_t length = offset_data[pair + 1] - begin;
            RmsdScalar geometry[3]{};
            const PairMetrics metrics = compute_pair(
                input_a + begin * 3,
                input_b + begin * 3,
                length,
                kMetricRmsd,
                1.0F,
                distances.mutable_data() + begin,
                rotation.mutable_data() + pair * 9,
                translation.mutable_data() + pair * 3,
                geometry,
                true
            );
            rmsd.mutable_data()[pair] = metrics.rmsd;
            radius_a.mutable_data()[pair] = geometry[0];
            radius_b.mutable_data()[pair] = geometry[1];
            aligned_correlation.mutable_data()[pair] = geometry[2];
        }
    }
    py::dict output;
    output["rmsd"] = std::move(rmsd);
    output["distances"] = std::move(distances);
    output["offsets"] = offsets;
    output["rotation"] = std::move(rotation);
    output["translation"] = std::move(translation);
    output["radius_a"] = std::move(radius_a);
    output["radius_b"] = std::move(radius_b);
    output["aligned_correlation"] = std::move(aligned_correlation);
    return output;
}

}  // namespace rmsd_native

