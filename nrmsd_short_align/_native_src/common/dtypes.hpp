#pragma once

#include <cstddef>

namespace nrmsd_short_align::native_common {

using RmsdScalar = float;
inline constexpr int dtype_contract_version = 1;

static_assert(sizeof(RmsdScalar) == 4, "RmsdScalar must remain float32");

}  // namespace nrmsd_short_align::native_common
