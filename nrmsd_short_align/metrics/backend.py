from __future__ import annotations

import numpy as np

from .._common import DEFAULT_NUM_THREADS
from ..dtypes import (
    DTYPE_CONTRACT_VERSION,
    RMSD_DTYPE,
    _validate_native_dtype,
)

try:
    from .._native import rmsd as _native
except ImportError as exc:
    raise ImportError(
        "nRMSD-short-align requires its C++ RMSD extension; rebuild the package"
    ) from exc


_REQUIRED_NATIVE_API = (
    "RMSD_API_VERSION",
    "compute_details_batch",
    "compute_details_ragged",
    "compute_metrics_batch",
    "DTYPE_CONTRACT_VERSION",
    "OPENMP_ENABLED",
    "openmp_max_threads",
)
if not all(hasattr(_native, name) for name in _REQUIRED_NATIVE_API):
    raise ImportError(
        "nRMSD-short-align C++ RMSD extension is incomplete; rebuild the package"
    )
if int(_native.RMSD_API_VERSION) != 15:
    raise ImportError(
        "nRMSD-short-align C++ RMSD extension is incompatible; rebuild the package"
    )

_validate_native_dtype(
    _native,
    backend="nRMSD-short-align RMSD",
    error_type=ImportError,
)


METRIC_MASKS = {"rmsd": 1, "nrmsd_short": 4}


def compute_details(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    num_threads: int,
) -> dict[str, np.ndarray]:
    return dict(_native.compute_details_batch(coords_a, coords_b, num_threads))


def compute_details_ragged(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    offsets: np.ndarray,
    *,
    num_threads: int,
) -> dict[str, np.ndarray]:
    return dict(
        _native.compute_details_ragged(
            coords_a, coords_b, offsets, int(num_threads)
        )
    )


def compute_metrics(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    metric_mask: int,
    nrmsd_short_lookup: np.ndarray,
    nrmsd_short_lookup_min: int,
    num_threads: int,
) -> tuple[np.ndarray, ...] | list[np.ndarray]:
    return _native.compute_metrics_batch(
        coords_a,
        coords_b,
        int(metric_mask),
        np.asarray(nrmsd_short_lookup, dtype=RMSD_DTYPE, order="C"),
        int(nrmsd_short_lookup_min),
        int(num_threads),
    )


def backend_info() -> dict[str, object]:
    openmp_threads = int(_native.openmp_max_threads())
    return {
        "backend": "cpp",
        "dtype": RMSD_DTYPE.name,
        "dtype_contract_version": DTYPE_CONTRACT_VERSION,
        "openmp": bool(_native.OPENMP_ENABLED),
        "default_threads": DEFAULT_NUM_THREADS,
        "openmp_max_threads": openmp_threads,
    }


__all__ = [
    "METRIC_MASKS",
    "backend_info",
    "compute_details",
    "compute_details_ragged",
    "compute_metrics",
]
