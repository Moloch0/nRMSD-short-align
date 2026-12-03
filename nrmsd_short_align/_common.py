from __future__ import annotations

from typing import Any

import numpy as np

from .coordinates import as_batch_coords
from .dtypes import RMSD_DTYPE


DEFAULT_NUM_THREADS = 32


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


def sparse_coordinate_nodes(
    coordinates: np.ndarray,
    offsets: np.ndarray,
    pairs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Validate a sparse node layout and return C-contiguous arrays and views."""
    raw_coordinates = np.asarray(coordinates)
    if not np.issubdtype(raw_coordinates.dtype, np.number) or np.iscomplexobj(
        raw_coordinates
    ):
        raise TypeError("coordinates must contain real numbers")
    coordinate_array = np.asarray(
        raw_coordinates, dtype=RMSD_DTYPE, order="C"
    )
    if coordinate_array.ndim != 2 or coordinate_array.shape[1] != 3:
        raise ValueError(
            "coordinates must have shape (total_points, 3), "
            f"got {coordinate_array.shape}"
        )
    if not np.isfinite(coordinate_array).all():
        raise ValueError("coordinates contain non-finite values")

    raw_offsets = np.asarray(offsets)
    if raw_offsets.ndim != 1:
        raise ValueError(
            f"offsets must be one-dimensional, got {raw_offsets.shape}"
        )
    if not np.issubdtype(raw_offsets.dtype, np.integer):
        raise TypeError("offsets must contain integers")
    if raw_offsets.size == 0:
        raise ValueError("offsets must contain at least one element")
    if int(raw_offsets[0]) != 0:
        raise ValueError("offsets[0] must be 0")
    if int(raw_offsets[-1]) != coordinate_array.shape[0]:
        raise ValueError("offsets[-1] must equal len(coordinates)")
    if raw_offsets.size > 1 and np.any(raw_offsets[1:] <= raw_offsets[:-1]):
        raise ValueError("offsets must be strictly increasing")
    offset_array = np.asarray(raw_offsets, dtype=np.int64, order="C")

    raw_pairs = np.asarray(pairs)
    if raw_pairs.ndim != 2 or raw_pairs.shape[1] != 2:
        raise ValueError(
            f"pairs must have shape (pair_count, 2), got {raw_pairs.shape}"
        )
    if not np.issubdtype(raw_pairs.dtype, np.integer):
        raise TypeError("pairs must contain integers")
    node_count = offset_array.size - 1
    if raw_pairs.size and (
        np.any(raw_pairs < 0) or np.any(raw_pairs >= node_count)
    ):
        raise ValueError("pairs contain a node index outside the sparse layout")
    pair_array = np.asarray(raw_pairs, dtype=np.int64, order="C")

    nodes = [
        coordinate_array[offset_array[index] : offset_array[index + 1]]
        for index in range(node_count)
    ]
    return coordinate_array, offset_array, pair_array, nodes


def group_sparse_pair_indices(
    nodes: list[np.ndarray],
    pairs: np.ndarray,
) -> dict[tuple[int, int], list[int]]:
    if pairs.shape[0] == 0:
        return {}
    node_lengths = np.fromiter(
        (node.shape[0] for node in nodes),
        dtype=np.int64,
        count=len(nodes),
    )
    pair_lengths = node_lengths[np.asarray(pairs, dtype=np.intp)]
    unique_lengths, inverse = np.unique(
        pair_lengths,
        axis=0,
        return_inverse=True,
    )
    order = np.argsort(inverse, kind="stable")
    ends = np.cumsum(
        np.bincount(inverse, minlength=unique_lengths.shape[0])
    )
    starts = np.concatenate(([0], ends[:-1]))
    return {
        (int(lengths[0]), int(lengths[1])): order[start:end].tolist()
        for lengths, start, end in zip(
            unique_lengths, starts, ends, strict=True
        )
    }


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
    "group_sparse_pair_indices",
    "sparse_coordinate_nodes",
    "stack_if_uniform",
    "unwrap_detail",
]
