from __future__ import annotations

import numpy as np

from ..dtypes import DTYPE_CONTRACT_VERSION, RMSD_DTYPE, dtype_name
from ..coordinates import aligned_distances_batch, kabsch_details_batch

try:
    from .._native import rmsd as _native
except ImportError:
    _native = None


_REQUIRED_NATIVE_API = (
    "RMSD_API_VERSION",
    "compute_aligned_distances_batch",
    "compute_details_batch",
    "compute_metrics_batch",
    "max_threads",
)
if _native is not None and not all(hasattr(_native, name) for name in _REQUIRED_NATIVE_API):
    _native = None
if _native is not None and int(_native.RMSD_API_VERSION) != 12:
    _native = None

if _native is not None:
    native_contract = (
        int(_native.DTYPE_CONTRACT_VERSION),
        str(_native.RMSD_DTYPE_NAME),
        int(_native.RMSD_DTYPE_ITEMSIZE),
    )
    python_contract = (
        DTYPE_CONTRACT_VERSION,
        dtype_name(RMSD_DTYPE),
        RMSD_DTYPE.itemsize,
    )
    if native_contract != python_contract:
        raise ImportError(
            "nRMSD-short-align RMSD extension has a stale dtype contract: "
            f"native={native_contract}, python={python_contract}; rebuild the extension"
        )


METRIC_MASKS = {"rmsd": 1, "nrmsd_short": 4}


def compute_aligned_distances(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    num_threads: int,
) -> np.ndarray:
    if _native is not None:
        return _native.compute_aligned_distances_batch(coords_a, coords_b, num_threads)
    return aligned_distances_batch(coords_a, coords_b)


def compute_details(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    num_threads: int,
) -> dict[str, np.ndarray]:
    if _native is not None:
        return dict(_native.compute_details_batch(coords_a, coords_b, num_threads))
    return kabsch_details_batch(coords_a, coords_b)


def compute_metrics(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    metric_mask: int,
    nrmsd_short_lookup: np.ndarray,
    nrmsd_short_lookup_min: int,
    num_threads: int,
) -> tuple[np.ndarray, ...] | list[np.ndarray] | None:
    if _native is None:
        return None
    return _native.compute_metrics_batch(
        coords_a,
        coords_b,
        int(metric_mask),
        np.asarray(nrmsd_short_lookup, dtype=RMSD_DTYPE, order="C"),
        int(nrmsd_short_lookup_min),
        int(num_threads),
    )


def backend_info() -> dict[str, object]:
    if _native is None:
        return {
            "backend": "numpy",
            "dtype": dtype_name(RMSD_DTYPE),
            "dtype_contract_version": DTYPE_CONTRACT_VERSION,
            "openmp": False,
            "default_threads": 1,
            "max_threads": 1,
        }
    max_threads = int(_native.max_threads())
    return {
        "backend": "cpp",
        "dtype": dtype_name(RMSD_DTYPE),
        "dtype_contract_version": DTYPE_CONTRACT_VERSION,
        "openmp": bool(_native.OPENMP_ENABLED),
        "default_threads": min(max_threads, 8),
        "max_threads": max_threads,
    }


__all__ = [
    "METRIC_MASKS",
    "backend_info",
    "compute_aligned_distances",
    "compute_details",
    "compute_metrics",
]
