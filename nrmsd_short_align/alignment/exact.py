from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache, partial
from typing import Any

import numpy as np

from ..coverage import Coverage
from ..dtypes import RMSD_DTYPE, _validate_native_dtype
from .common import (
    build_alignment_result,
    effective_match_range,
    local_pair_indices,
    match_details,
    run_sparse_groups,
)


EXACT_MAX_LENGTH = 25


def validate_exact_lengths(
    query_length: int,
    target_length: int,
    *,
    context: str = "exact alignment",
) -> None:
    """Reject inputs whose full search space exceeds the exact solver limit."""
    if query_length > EXACT_MAX_LENGTH or target_length > EXACT_MAX_LENGTH:
        raise ValueError(
            f"{context} requires both chain lengths <= {EXACT_MAX_LENGTH}; "
            f"got ({query_length}, {target_length})"
        )


@lru_cache(maxsize=1)
def _native_backend() -> Any:
    try:
        from .._native.alignment import exact as native
    except ImportError as exc:
        raise RuntimeError(
            "exact correspondence alignment requires the native exact backend"
        ) from exc
    required = (
        "EXACT_ALIGNMENT_API_VERSION",
        "DTYPE_CONTRACT_VERSION",
        "align_exact_cross_batch",
        "align_gapless_exact_cross_batch",
    )
    if not all(hasattr(native, name) for name in required):
        raise RuntimeError(
            "exact correspondence alignment backend is incomplete; rebuild the package"
        )
    if int(native.EXACT_ALIGNMENT_API_VERSION) != 3:
        raise RuntimeError(
            "exact correspondence alignment backend is incompatible; rebuild the package"
        )
    _validate_native_dtype(native, backend="exact correspondence alignment")
    return native


def _run_gapless_batch(
    query_coordinates: np.ndarray,
    target_coordinates: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    detail_first: list[np.ndarray],
    detail_second: list[np.ndarray],
    result_indices: list[int],
    *,
    metric: str,
    coverage: Coverage,
    min_matches: int,
    lookup_min: int,
    lookup: np.ndarray,
    scale_mapping: Mapping[int, float],
    num_threads: int,
    detail: bool,
) -> np.ndarray | dict[int, dict[str, Any]]:
    query_length = int(query_coordinates.shape[1])
    target_length = int(target_coordinates.shape[1])
    validate_exact_lengths(
        query_length,
        target_length,
        context=f"exact gapless pair {result_indices[0]}",
    )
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
    native_result = dict(
        _native_backend().align_gapless_exact_cross_batch(
            query_coordinates,
            target_coordinates,
            left,
            right,
            scale_vector,
            minimum,
            maximum,
            int(num_threads),
        )
    )
    status = np.asarray(native_result["status"], dtype=np.uint8)
    if np.any(status != 0):
        failed = [result_indices[index] for index in np.flatnonzero(status != 0)]
        raise RuntimeError(
            f"native exact gapless alignment failed for pairs {failed}"
        )
    objectives = np.asarray(native_result["objective"], dtype=RMSD_DTYPE)
    if not detail:
        return objectives
    query_starts = np.asarray(native_result["query_start"], dtype=np.int32)
    target_starts = np.asarray(native_result["target_start"], dtype=np.int32)
    matched = np.asarray(native_result["matched_length"], dtype=np.int32)
    correspondences = [
        tuple(
            (
                int(query_starts[local_index]) + offset,
                int(target_starts[local_index]) + offset,
            )
            for offset in range(int(matched[local_index]))
        )
        for local_index in range(len(result_indices))
    ]
    batch_details = match_details(
        detail_first,
        detail_second,
        correspondences,
        num_threads=num_threads,
    )
    return {
        result_index: build_alignment_result(
            metric=metric,
            objective=float(objectives[local_index]),
            details=batch_details[local_index],
            correspondence=correspondences[local_index],
            query_length=query_length,
            target_length=target_length,
            scale_mapping=scale_mapping,
            correspondence_mode="gapless",
            solver="exact",
            exact=True,
        )
        for local_index, result_index in enumerate(result_indices)
    }


def align_gapless_group(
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
    detail: bool,
) -> np.ndarray | dict[int, dict[str, Any]]:
    query_length = int(first[indices[0]].shape[0])
    target_length = int(second[indices[0]].shape[0])
    query_coordinates = np.stack([first[index] for index in indices]).astype(
        RMSD_DTYPE, copy=False
    )
    target_coordinates = np.stack([second[index] for index in indices]).astype(
        RMSD_DTYPE, copy=False
    )
    pair_indices = np.arange(len(indices), dtype=np.int32)
    return _run_gapless_batch(
        query_coordinates,
        target_coordinates,
        pair_indices,
        pair_indices,
        [first[index] for index in indices],
        [second[index] for index in indices],
        indices,
        metric=metric,
        coverage=coverage,
        min_matches=min_matches,
        lookup_min=lookup_min,
        lookup=lookup,
        scale_mapping=scale_mapping,
        num_threads=num_threads,
        detail=detail,
    )


def align_gapless_pairs(
    nodes: list[np.ndarray],
    pairs: np.ndarray,
    groups: Mapping[tuple[int, int], list[int]],
    *,
    metric: str,
    coverage: Coverage,
    min_matches: int,
    lookup_min: int,
    lookup: np.ndarray,
    scale_mapping: Mapping[int, float],
    num_threads: int,
    detail: bool,
) -> np.ndarray | dict[int, dict[str, Any]]:
    if pairs.shape[0] == 0:
        return {} if detail else np.empty(0, dtype=RMSD_DTYPE)
    prepared_groups: list[tuple[list[int], Any]] = []
    for (query_length, target_length), result_indices in groups.items():
        pair_nodes = pairs[np.asarray(result_indices, dtype=np.intp)]
        if query_length == target_length:
            node_ids = np.unique(pair_nodes)
            query_ids = target_ids = node_ids
        else:
            query_ids = np.unique(pair_nodes[:, 0])
            target_ids = np.unique(pair_nodes[:, 1])
        query_coordinates = np.stack(
            [nodes[int(node_id)] for node_id in query_ids]
        ).astype(RMSD_DTYPE, copy=False)
        target_coordinates = (
            query_coordinates
            if query_ids is target_ids
            else np.stack([nodes[int(node_id)] for node_id in target_ids]).astype(
                RMSD_DTYPE, copy=False
            )
        )
        left, right = local_pair_indices(pair_nodes, query_ids, target_ids)
        detail_first = [
            nodes[int(pair_nodes[local_index, 0])]
            for local_index in range(len(result_indices))
        ]
        detail_second = [
            nodes[int(pair_nodes[local_index, 1])]
            for local_index in range(len(result_indices))
        ]
        prepared_groups.append(
            (
                result_indices,
                partial(
                    _run_gapless_batch,
                    query_coordinates,
                    target_coordinates,
                    left,
                    right,
                    detail_first,
                    detail_second,
                    result_indices,
                    metric=metric,
                    coverage=coverage,
                    min_matches=min_matches,
                    lookup_min=lookup_min,
                    lookup=lookup,
                    scale_mapping=scale_mapping,
                    detail=detail,
                ),
            )
        )
    return run_sparse_groups(
        prepared_groups,
        pair_count=int(pairs.shape[0]),
        num_threads=num_threads,
        detail=detail,
    )


def align_ordered_pairs(
    first: list[np.ndarray],
    second: list[np.ndarray],
    *,
    metric: str,
    coverage: Coverage,
    min_matches: int,
    lookup_min: int,
    lookup: np.ndarray,
    scale_mapping: Mapping[int, float],
    num_threads: int,
    detail: bool,
) -> np.ndarray | list[dict[str, Any]]:
    """Align ordered pairs through the native OpenMP cross-batch solver."""
    if len(first) != len(second):
        raise ValueError("exact ordered pair batches must have equal sizes")
    pair_count = len(first)
    if pair_count == 0:
        return [] if detail else np.empty(0, dtype=RMSD_DTYPE)
    for index, (coords_a, coords_b) in enumerate(zip(first, second, strict=True)):
        validate_exact_lengths(
            int(coords_a.shape[0]),
            int(coords_b.shape[0]),
            context=f"exact ordered pair {index}",
        )

    minimum_values = np.empty(pair_count, dtype=np.int32)
    scale_vector = np.ones(EXACT_MAX_LENGTH + 1, dtype=np.float64)
    if metric == "nrmsd_short":
        for length, value in scale_mapping.items():
            if 0 <= length <= EXACT_MAX_LENGTH:
                scale_vector[length] = value
    for index, (coords_a, coords_b) in enumerate(zip(first, second, strict=True)):
        minimum_values[index], _ = effective_match_range(
            int(coords_a.shape[0]),
            int(coords_b.shape[0]),
            metric=metric,
            coverage=coverage,
            min_matches=min_matches,
            scale_min=lookup_min,
            scale_count=lookup.size,
        )
    native_result = dict(
        _native_backend().align_exact_cross_batch(
            [np.asarray(coords, dtype=RMSD_DTYPE, order="C") for coords in first],
            [np.asarray(coords, dtype=RMSD_DTYPE, order="C") for coords in second],
            scale_vector,
            minimum_values,
            local_iterations=3,
            max_nodes=0,
            max_seconds=0.0,
            num_threads=int(num_threads),
        )
    )
    objectives = np.asarray(native_result["best_objective"], dtype=RMSD_DTYPE)
    if not detail:
        return objectives
    matches = np.asarray(native_result["best_matches"], dtype=np.int32)
    packed = np.asarray(native_result["best_correspondence"], dtype=np.int32)
    correspondences = [
        tuple(
            (int(query), int(target))
            for query, target in packed[index, :int(matches[index])]
        )
        for index in range(pair_count)
    ]
    batch_details = match_details(
        first,
        second,
        correspondences,
        num_threads=num_threads,
    )
    results: list[dict[str, Any]] = []
    for index in range(pair_count):
        correspondence = correspondences[index]
        results.append(
            build_alignment_result(
                metric=metric,
                objective=float(objectives[index]),
                details=batch_details[index],
                correspondence=correspondence,
                query_length=int(first[index].shape[0]),
                target_length=int(second[index].shape[0]),
                scale_mapping=scale_mapping,
                correspondence_mode="ordered",
                solver="exact",
                exact=True,
            )
        )
    return results


__all__ = [
    "align_gapless_group",
    "align_gapless_pairs",
    "align_ordered_pairs",
    "validate_exact_lengths",
]
