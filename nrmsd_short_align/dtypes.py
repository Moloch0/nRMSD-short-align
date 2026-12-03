"""Numeric ABI contract used by RMSD kernels."""

from __future__ import annotations

from typing import Any

import numpy as np


DTYPE_CONTRACT_VERSION = 1
RMSD_DTYPE = np.dtype("<f4")


def _validate_native_dtype(
    native: Any,
    *,
    backend: str,
    error_type: type[Exception] = RuntimeError,
) -> None:
    """Validate one native module against the shared numerical contract."""
    if not hasattr(native, "DTYPE_CONTRACT_VERSION"):
        raise error_type(
            f"{backend} backend has no dtype contract; rebuild the package"
        )
    native_version = int(native.DTYPE_CONTRACT_VERSION)
    if native_version != DTYPE_CONTRACT_VERSION:
        raise error_type(
            f"{backend} backend has a stale dtype contract: "
            f"native={native_version}, python={DTYPE_CONTRACT_VERSION}; "
            "rebuild the package"
        )


__all__ = [
    "DTYPE_CONTRACT_VERSION",
    "RMSD_DTYPE",
]
