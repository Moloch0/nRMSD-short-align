"""Numeric ABI contract used by RMSD kernels."""

from __future__ import annotations

import numpy as np


DTYPE_CONTRACT_VERSION = 1
RMSD_DTYPE = np.dtype("<f4")


def dtype_name(dtype: np.dtype | type[np.generic] | str) -> str:
    return np.dtype(dtype).name


__all__ = ["DTYPE_CONTRACT_VERSION", "RMSD_DTYPE", "dtype_name"]
