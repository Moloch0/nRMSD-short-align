"""Coordinate coercion helpers shared by the public API."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .dtypes import RMSD_DTYPE


def as_single_coords(coords: np.ndarray) -> np.ndarray:
    array = np.asarray(coords, dtype=RMSD_DTYPE, order="C")
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"coords must have shape (n, 3), got {array.shape}")
    return array


def as_batch_coords(coords_batch: np.ndarray | Iterable[np.ndarray]) -> list[np.ndarray]:
    if isinstance(coords_batch, np.ndarray):
        array = np.asarray(coords_batch, dtype=RMSD_DTYPE, order="C")
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"coords batch must have shape (batch, n, 3), got {array.shape}")
        return [array[index] for index in range(array.shape[0])]
    return [as_single_coords(coords) for coords in coords_batch]


__all__ = [
    "as_batch_coords",
    "as_single_coords",
]
