from __future__ import annotations

from typing import Any

import numpy as np

from .coordinates import as_batch_coords


def coordinate_lists(
    coords_a: np.ndarray | list[np.ndarray],
    coords_b: np.ndarray | list[np.ndarray],
) -> tuple[bool, list[np.ndarray], list[np.ndarray]]:
    single = (
        isinstance(coords_a, np.ndarray)
        and isinstance(coords_b, np.ndarray)
        and coords_a.ndim == 2
        and coords_b.ndim == 2
    )
    first = as_batch_coords([coords_a] if single else coords_a)
    second = as_batch_coords([coords_b] if single else coords_b)
    if len(first) != len(second):
        raise ValueError(f"batch size mismatch: {len(first)} vs {len(second)}")
    for name, batch in (("coords_a", first), ("coords_b", second)):
        for index, coords in enumerate(batch):
            if not np.isfinite(coords).all():
                raise ValueError(f"{name}[{index}] contains non-finite coordinates")
    return single, first, second


def group_pair_indices(
    first: list[np.ndarray],
    second: list[np.ndarray],
) -> dict[tuple[int, int], list[int]]:
    groups: dict[tuple[int, int], list[int]] = {}
    for index, (coords_a, coords_b) in enumerate(zip(first, second, strict=True)):
        key = (int(coords_a.shape[0]), int(coords_b.shape[0]))
        groups.setdefault(key, []).append(index)
    return groups


def stack_if_uniform(values: list[np.ndarray]) -> list[np.ndarray] | np.ndarray:
    if not values:
        return values
    shape = values[0].shape
    if all(value.shape == shape for value in values):
        return np.stack(values)
    return values


def unwrap_detail(detail: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, value in detail.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1:
            item = value[0]
            output[name] = item.item() if np.ndim(item) == 0 else item
        elif isinstance(value, list):
            output[name] = value[0]
        else:
            output[name] = value
    return output


__all__ = [
    "coordinate_lists",
    "group_pair_indices",
    "stack_if_uniform",
    "unwrap_detail",
]
