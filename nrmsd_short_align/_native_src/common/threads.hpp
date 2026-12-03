#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace nrmsd_short_align::native_common {

inline constexpr int default_requested_threads = 32;

inline int openmp_max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

inline int resolve_threads(
    int requested,
    std::int64_t work_items,
    int automatic_limit = default_requested_threads
) {
    if (requested < 0) {
        throw std::invalid_argument("num_threads must be non-negative");
    }
    const int request = requested == 0 ? automatic_limit : requested;
    return std::max(
        1,
        std::min({
            request,
            openmp_max_threads(),
            static_cast<int>(std::max<std::int64_t>(work_items, 1)),
        })
    );
}

}  // namespace nrmsd_short_align::native_common
