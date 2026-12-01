from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..coverage import Coverage
from ..dtypes import RMSD_DTYPE
from .common import effective_match_range, match_detail


def search_gapless_group(
    first: list[np.ndarray],
    second: list[np.ndarray],
    indices: list[int],
    *,
    metric: str,
    coverage: Coverage,
    min_matches: int,
    lookup_min: int,
    lookup: np.ndarray,
    scale_mapping: Mapping[int, float],
    num_threads: int,
) -> dict[int, dict[str, Any]]:
    try:
        from .._native.alignment import exact as native
    except ImportError as exc:
        raise RuntimeError(
            "exact gapless correspondence search requires the native exact backend"
        ) from exc

    query_length = int(first[indices[0]].shape[0])
    target_length = int(second[indices[0]].shape[0])
    minimum, maximum = effective_match_range(
        query_length,
        target_length,
        metric=metric,
        coverage=coverage,
        min_matches=min_matches,
        scale_min=lookup_min,
        scale_count=lookup.size,
    )
    scale_vector = np.ones(maximum + 1, dtype=np.float64)
    if metric == "nrmsd_short":
        for length in range(minimum, maximum + 1):
            scale_vector[length] = scale_mapping[length]
    query_coordinates = np.stack([first[index] for index in indices]).astype(
        RMSD_DTYPE, copy=False
    )
    target_coordinates = np.stack([second[index] for index in indices]).astype(
        RMSD_DTYPE, copy=False
    )
    pair_indices = np.arange(len(indices), dtype=np.int32)
    native_result = dict(
        native.align_gapless_exact_cross_batch(
            query_coordinates,
            target_coordinates,
            pair_indices,
            pair_indices,
            scale_vector,
            minimum,
            maximum,
            int(num_threads),
        )
    )
    status = np.asarray(native_result["status"], dtype=np.uint8)
    if np.any(status != 0):
        failed = np.flatnonzero(status != 0).tolist()
        raise RuntimeError(f"native exact gapless alignment failed for rows {failed}")
    objectives = np.asarray(native_result["objective"], dtype=RMSD_DTYPE)
    query_starts = np.asarray(native_result["query_start"], dtype=np.int32)
    target_starts = np.asarray(native_result["target_start"], dtype=np.int32)
    matched = np.asarray(native_result["matched_length"], dtype=np.int32)
    results: dict[int, dict[str, Any]] = {}
    for local_index, global_index in enumerate(indices):
        matched_length = int(matched[local_index])
        query_start = int(query_starts[local_index])
        target_start = int(target_starts[local_index])
        correspondence = tuple(
            (query_start + offset, target_start + offset)
            for offset in range(matched_length)
        )
        details = match_detail(
            first[global_index],
            second[global_index],
            correspondence,
            num_threads=num_threads,
        )
        nrmsd_value = (
            details["rmsd"] / scale_mapping[matched_length]
            if matched_length in scale_mapping
            else None
        )
        results[global_index] = {
            metric: float(objectives[local_index]),
            **details,
            "nrmsd_short": nrmsd_value,
            "correspondence": correspondence,
            "matched_length": matched_length,
            "query_coverage": matched_length / query_length,
            "target_coverage": matched_length / target_length,
            "correspondence_mode": "gapless",
            "solver": "exact",
            "exact": True,
        }
    return results


def search_ordered_pair(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    metric: str,
    coverage: Coverage,
    min_matches: int,
    lookup_min: int,
    lookup: np.ndarray,
    scale_mapping: Mapping[int, float],
    num_threads: int,
) -> dict[str, Any]:
    try:
        from .._native.alignment import exact as native
    except ImportError as exc:
        raise RuntimeError(
            "exact correspondence search requires the native exact backend"
        ) from exc

    minimum, maximum = effective_match_range(
        int(coords_a.shape[0]),
        int(coords_b.shape[0]),
        metric=metric,
        coverage=coverage,
        min_matches=min_matches,
        scale_min=lookup_min,
        scale_count=lookup.size,
    )
    scale_vector = np.ones(maximum + 1, dtype=np.float64)
    if metric == "nrmsd_short":
        for length in range(minimum, maximum + 1):
            scale_vector[length] = scale_mapping[length]
    native_result = dict(
        native.align_exact(
            np.asarray(coords_a, dtype=RMSD_DTYPE, order="C"),
            np.asarray(coords_b, dtype=RMSD_DTYPE, order="C"),
            scale_vector,
            minimum,
            local_iterations=3,
            max_nodes=0,
            max_seconds=0.0,
        )
    )
    if not bool(native_result["exact_complete"]):
        raise RuntimeError("native exact search did not prove optimality")
    correspondence = tuple(
        (int(query), int(target))
        for query, target in np.asarray(
            native_result["best_correspondence"], dtype=np.int32
        )
    )
    details = match_detail(
        coords_a, coords_b, correspondence, num_threads=num_threads
    )
    matched_length = len(correspondence)
    nrmsd_value = (
        details["rmsd"] / scale_mapping[matched_length]
        if matched_length in scale_mapping
        else None
    )
    return {
        metric: float(native_result["best_objective"]),
        **details,
        "nrmsd_short": nrmsd_value,
        "correspondence": correspondence,
        "matched_length": matched_length,
        "query_coverage": matched_length / coords_a.shape[0],
        "target_coverage": matched_length / coords_b.shape[0],
        "correspondence_mode": "ordered",
        "solver": "exact",
        "exact": True,
    }


__all__ = ["search_gapless_group", "search_ordered_pair"]
