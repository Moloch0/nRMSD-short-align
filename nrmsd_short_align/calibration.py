"""Scale-asset validation and serialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_scale_asset(path: str | Path, scales: np.ndarray) -> Path:
    """Write one positive, contiguous float32 production lookup array."""
    target = Path(path)
    values = np.asarray(scales, dtype=np.float32)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("scale asset must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("scale asset values must be positive and finite")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.ascontiguousarray(values), allow_pickle=False)
    return target


__all__ = ["write_scale_asset"]
