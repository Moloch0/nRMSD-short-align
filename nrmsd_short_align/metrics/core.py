from __future__ import annotations

from typing import Mapping

import numpy as np

from .normalization import (
    RMSD_SHORT_MAX_LENGTH as SHORT_MAX_LENGTH,
    RMSD_SHORT_MIN_LENGTH as SHORT_MIN_LENGTH,
    RMSD_SHORT_SCALE_ASSET as SHORT_SCALE_ASSET,
)

SHORT_SCALE_ARRAY = np.load(SHORT_SCALE_ASSET, allow_pickle=False)
_EXPECTED_SCALE_COUNT = SHORT_MAX_LENGTH - SHORT_MIN_LENGTH + 1
if SHORT_SCALE_ARRAY.ndim != 1 or SHORT_SCALE_ARRAY.size != _EXPECTED_SCALE_COUNT:
    raise RuntimeError(f"invalid nRMSD-short scale asset: {SHORT_SCALE_ASSET}")
SHORT_SCALE_ARRAY = np.ascontiguousarray(SHORT_SCALE_ARRAY, dtype=np.float32)
SHORT_SCALE_ARRAY.setflags(write=False)


def short_scale(
    length: int,
    *,
    scales: Mapping[int, float] | None = None,
) -> float:
    length = int(length)
    if scales is not None:
        try:
            return float(scales[length])
        except KeyError as exc:
            raise ValueError(f"nRMSD-short has no calibrated scale for length {length}") from exc
    index = length - SHORT_MIN_LENGTH
    if index < 0 or index >= SHORT_SCALE_ARRAY.size:
        raise ValueError(
            f"nRMSD-short length {length} is outside the precomputed range "
            f"[{SHORT_MIN_LENGTH}, {SHORT_MAX_LENGTH}]"
        )
    return float(SHORT_SCALE_ARRAY[index])


__all__ = [
    "SHORT_MAX_LENGTH",
    "SHORT_MIN_LENGTH",
    "SHORT_SCALE_ARRAY",
    "SHORT_SCALE_ASSET",
    "short_scale",
]
