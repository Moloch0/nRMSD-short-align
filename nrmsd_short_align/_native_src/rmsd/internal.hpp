#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace rmsd_native {

using RmsdScalar = float;
inline constexpr int kDtypeContractVersion = 1;
inline constexpr int kRmsdApiVersion = 12;
inline constexpr unsigned int kMetricRmsd = 1U;
inline constexpr unsigned int kMetricNrmsdShort = 4U;
static_assert(sizeof(RmsdScalar) == 4, "RmsdScalar must remain float32");

using RmsdArray = py::array_t<RmsdScalar, py::array::c_style | py::array::forcecast>;
using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Int32Array = py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>;

struct PairMetrics {
    RmsdScalar rmsd;
    RmsdScalar nrmsd_short;
};

int available_threads();
int resolve_threads(int requested, py::ssize_t batch_size, int automatic_limit = 8);
void validate_pair_batches(const RmsdArray& coords_a, const RmsdArray& coords_b);
std::array<RmsdScalar, 9> optimal_row_rotation(
    const std::array<RmsdScalar, 9>& covariance
);
PairMetrics compute_pair(
    const RmsdScalar* coords_a,
    const RmsdScalar* coords_b,
    py::ssize_t length,
    unsigned int metric_mask,
    RmsdScalar nrmsd_short_scale,
    RmsdScalar* aligned_output,
    RmsdScalar* rotation_output,
    RmsdScalar* translation_output,
    RmsdScalar* geometry_output,
    bool accumulate_metrics
);

py::list compute_metrics_batch(
    const RmsdArray& coords_a,
    const RmsdArray& coords_b,
    unsigned int metric_mask,
    const RmsdArray& nrmsd_short_lookup,
    py::ssize_t nrmsd_short_lookup_min,
    int num_threads
);
py::array_t<RmsdScalar> compute_aligned_distances_batch(
    const RmsdArray& coords_a,
    const RmsdArray& coords_b,
    int num_threads
);
py::dict compute_details_batch(
    const RmsdArray& coords_a,
    const RmsdArray& coords_b,
    int num_threads
);

}  // namespace rmsd_native
