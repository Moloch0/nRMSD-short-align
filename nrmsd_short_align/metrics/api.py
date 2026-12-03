from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .._common import (
    DEFAULT_NUM_THREADS,
    coordinate_lists,
    group_pair_indices,
    stack_if_uniform,
    unwrap_detail,
)
from ..dtypes import RMSD_DTYPE
from .backend import METRIC_MASKS, backend_info, compute_details, compute_metrics
from .core import SHORT_MIN_LENGTH, SHORT_SCALE_ARRAY


_VALID_METRICS = frozenset(("rmsd", "nrmsd_short"))


def metric_names(metric: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(metric, str):
        names = (metric,)
    elif isinstance(metric, tuple):
        names = tuple(dict.fromkeys(str(name) for name in metric))
        if not names:
            raise ValueError("metric tuple cannot be empty")
    else:
        raise TypeError("metric must be a string or tuple of strings")
    invalid = set(names) - _VALID_METRICS
    if invalid:
        raise ValueError(f"unsupported RMSD metrics: {sorted(invalid)}")
    return names


def scale_lookup(
    short_scales: Mapping[int, float] | None,
) -> tuple[int, np.ndarray, dict[int, float]]:
    if short_scales is None:
        values = np.asarray(SHORT_SCALE_ARRAY, dtype=RMSD_DTYPE, order="C")
        mapping = {
            SHORT_MIN_LENGTH + index: float(value)
            for index, value in enumerate(values)
        }
        return SHORT_MIN_LENGTH, values, mapping
    mapping = {int(length): float(value) for length, value in short_scales.items()}
    lengths = sorted(mapping)
    if not lengths or lengths != list(range(lengths[0], lengths[-1] + 1)):
        raise ValueError("short_scales lengths must form one nonempty contiguous range")
    values = np.asarray([mapping[length] for length in lengths], dtype=RMSD_DTYPE)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("short_scales values must be positive and finite")
    return lengths[0], np.ascontiguousarray(values), mapping


def _metric_batch(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    metrics: tuple[str, ...],
    *,
    lookup_min: int,
    lookup: np.ndarray,
    num_threads: int,
) -> dict[str, np.ndarray]:
    metric_mask = sum(METRIC_MASKS[name] for name in metrics)
    native = compute_metrics(
        np.asarray(coords_a, dtype=RMSD_DTYPE, order="C"),
        np.asarray(coords_b, dtype=RMSD_DTYPE, order="C"),
        metric_mask=metric_mask,
        nrmsd_short_lookup=lookup,
        nrmsd_short_lookup_min=lookup_min,
        num_threads=int(num_threads),
    )
    output: dict[str, np.ndarray] = {}
    cursor = 0
    for name in ("rmsd", "nrmsd_short"):
        if name in metrics:
            output[name] = np.asarray(native[cursor], dtype=RMSD_DTYPE)
            cursor += 1
    return output


def _dense_coordinate_pair(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
) -> tuple[bool, np.ndarray, np.ndarray]:
    first = np.asarray(coords_a, dtype=RMSD_DTYPE, order="C")
    second = np.asarray(coords_b, dtype=RMSD_DTYPE, order="C")
    if first.ndim not in {2, 3} or first.shape[-1:] != (3,):
        raise ValueError(
            "coords_a must have shape (length, 3) or (batch, length, 3), "
            f"got {first.shape}"
        )
    if second.ndim not in {2, 3} or second.shape[-1:] != (3,):
        raise ValueError(
            "coords_b must have shape (length, 3) or (batch, length, 3), "
            f"got {second.shape}"
        )
    if first.ndim != second.ndim:
        raise ValueError(
            "coords_a and coords_b must both be single coordinates or both be batches"
        )
    single = first.ndim == 2
    if single:
        first = first[None, ...]
        second = second[None, ...]
    if first.shape[0] != second.shape[0]:
        raise ValueError(
            f"batch size mismatch: {first.shape[0]} vs {second.shape[0]}"
        )
    if first.shape[1] != second.shape[1]:
        raise ValueError(
            "fixed correspondence requires equal-length coordinates, "
            f"got {first.shape[1]} vs {second.shape[1]}"
        )
    if not np.isfinite(first).all():
        raise ValueError("coords_a contains non-finite coordinates")
    if not np.isfinite(second).all():
        raise ValueError("coords_b contains non-finite coordinates")
    return single, first, second


def _fixed_dense(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    metrics: tuple[str, ...],
    *,
    detail: bool,
    lookup_min: int,
    lookup: np.ndarray,
    num_threads: int,
) -> tuple[bool, dict[str, Any]]:
    single, first, second = _dense_coordinate_pair(coords_a, coords_b)
    if not detail:
        return single, _metric_batch(
            first,
            second,
            metrics,
            lookup_min=lookup_min,
            lookup=lookup,
            num_threads=num_threads,
        )

    native_detail = compute_details(first, second, num_threads=int(num_threads))
    rmsd_values = np.asarray(native_detail["rmsd"], dtype=RMSD_DTYPE)
    output: dict[str, Any] = dict(native_detail)
    if "rmsd" in metrics:
        output["rmsd"] = rmsd_values
    if "nrmsd_short" in metrics:
        offset = int(first.shape[1]) - lookup_min
        if offset < 0 or offset >= lookup.size:
            raise ValueError(
                f"nRMSD-short length {first.shape[1]} is outside the scale range"
            )
        output["nrmsd_short"] = rmsd_values / lookup[offset]
    return single, output


def _fixed_correspondence(
    first: list[np.ndarray],
    second: list[np.ndarray],
    metrics: tuple[str, ...],
    *,
    detail: bool,
    lookup_min: int,
    lookup: np.ndarray,
    num_threads: int,
) -> dict[str, Any]:
    size = len(first)
    output: dict[str, Any] = {
        name: np.empty(size, dtype=RMSD_DTYPE) for name in metrics
    }
    distances = [np.empty(0, dtype=RMSD_DTYPE) for _ in range(size)]
    if detail:
        if "rmsd" not in output:
            output["rmsd"] = np.empty(size, dtype=RMSD_DTYPE)
        output.update(
            rotation=np.empty((size, 3, 3), dtype=RMSD_DTYPE),
            translation=np.empty((size, 3), dtype=RMSD_DTYPE),
            radius_a=np.empty(size, dtype=RMSD_DTYPE),
            radius_b=np.empty(size, dtype=RMSD_DTYPE),
            aligned_correlation=np.empty(size, dtype=RMSD_DTYPE),
        )
    for (length_a, length_b), indices in group_pair_indices(first, second).items():
        if length_a != length_b:
            raise ValueError(
                "fixed correspondence requires equal-length coordinates, "
                f"got {length_a} vs {length_b}"
            )
        batch_a = np.stack([first[index] for index in indices])
        batch_b = np.stack([second[index] for index in indices])
        if detail:
            group_detail = compute_details(
                batch_a, batch_b, num_threads=int(num_threads)
            )
            rmsd_values = np.asarray(group_detail["rmsd"], dtype=RMSD_DTYPE)
            metric_values: dict[str, np.ndarray] = {}
            if "rmsd" in metrics:
                metric_values["rmsd"] = rmsd_values
            if "nrmsd_short" in metrics:
                offset = length_a - lookup_min
                if offset < 0 or offset >= lookup.size:
                    raise ValueError(
                        f"nRMSD-short length {length_a} is outside the scale range"
                    )
                metric_values["nrmsd_short"] = rmsd_values / lookup[offset]
            for local, global_index in enumerate(indices):
                for name in metrics:
                    output[name][global_index] = metric_values[name][local]
                output["rmsd"][global_index] = rmsd_values[local]
                distances[global_index] = np.asarray(
                    group_detail["distances"][local], dtype=RMSD_DTYPE
                )
                for name in (
                    "rotation",
                    "translation",
                    "radius_a",
                    "radius_b",
                    "aligned_correlation",
                ):
                    output[name][global_index] = group_detail[name][local]
        else:
            metric_values = _metric_batch(
                batch_a,
                batch_b,
                metrics,
                lookup_min=lookup_min,
                lookup=lookup,
                num_threads=num_threads,
            )
            pair_indices = np.asarray(indices, dtype=np.intp)
            for name in metrics:
                output[name][pair_indices] = metric_values[name]
    if detail:
        output["distances"] = stack_if_uniform(distances)
    return output


def rmsd(
    coords_a: np.ndarray | list[np.ndarray],
    coords_b: np.ndarray | list[np.ndarray],
    *,
    metric: str | tuple[str, ...] = "rmsd",
    detail: bool = False,
    short_scales: Mapping[int, float] | None = None,
    num_threads: int = DEFAULT_NUM_THREADS,
) -> Any:
    """Compute fixed-correspondence RMSD metrics."""
    metrics = metric_names(metric)
    if not isinstance(detail, bool):
        raise TypeError("detail must be boolean")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 0:
        raise ValueError("num_threads must be a nonnegative integer")
    lookup_min, lookup, _ = scale_lookup(short_scales)
    if isinstance(coords_a, np.ndarray) and isinstance(coords_b, np.ndarray):
        single, output = _fixed_dense(
            coords_a,
            coords_b,
            metrics,
            detail=detail,
            lookup_min=lookup_min,
            lookup=lookup,
            num_threads=num_threads,
        )
    else:
        single, first, second = coordinate_lists(coords_a, coords_b)
        output = _fixed_correspondence(
            first,
            second,
            metrics,
            detail=detail,
            lookup_min=lookup_min,
            lookup=lookup,
            num_threads=num_threads,
        )
    if detail:
        return unwrap_detail(output) if single else output
    if len(metrics) == 1:
        values = output[metrics[0]]
        return float(values[0]) if single else values
    if single:
        return {name: float(output[name][0]) for name in metrics}
    return {name: output[name] for name in metrics}


__all__ = ["backend_info", "metric_names", "rmsd", "scale_lookup"]
