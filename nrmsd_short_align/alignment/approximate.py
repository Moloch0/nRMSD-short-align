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
    run_parallel_groups,
    run_sparse_groups,
)


def _decode_correspondence(
    code: int,
    query_length: int,
    target_length: int,
    matched_length: int,
) -> tuple[tuple[int, int], ...]:
    query_deleted = code & 0xFFFFFFFF
    target_deleted = (code >> 32) & 0xFFFFFFFF
    query = [
        index
        for index in range(query_length)
        if not (query_deleted >> index) & 1
    ]
    target = [
        index
        for index in range(target_length)
        if not (target_deleted >> index) & 1
    ]
    if len(query) != matched_length or len(target) != matched_length:
        raise RuntimeError(
            "native approximate alignment returned an invalid correspondence"
        )
    return tuple(zip(query, target, strict=True))


def _decode_gapless_correspondence(
    code: int,
    matched_length: int,
) -> tuple[tuple[int, int], ...]:
    field_mask = (1 << 21) - 1
    encoded_length = code & field_mask
    target_start = (code >> 21) & field_mask
    query_start = (code >> 42) & field_mask
    if encoded_length != matched_length:
        raise RuntimeError(
            "native approximate gapless alignment returned an invalid correspondence"
        )
    return tuple(
        (query_start + offset, target_start + offset)
        for offset in range(matched_length)
    )


@lru_cache(maxsize=1)
def _native_backend() -> Any:
    try:
        from .._native.alignment import approximate as native
    except ImportError as exc:
        raise RuntimeError(
            "approximate alignment requires the native alignment backend"
        ) from exc
    required = (
        "ALIGNMENT_API_VERSION",
        "DTYPE_CONTRACT_VERSION",
        "align_approximate_cross_batch",
        "build_discrete_spectral_token_bank",
    )
    if not all(hasattr(native, name) for name in required):
        raise RuntimeError(
            "approximate alignment backend is incomplete; rebuild the package"
        )
    if int(native.ALIGNMENT_API_VERSION) != 15:
        raise RuntimeError(
            "approximate alignment backend is incompatible; rebuild the package"
        )
    _validate_native_dtype(native, backend="approximate alignment")
    return native


def _build_bank(
    native: Any,
    coordinates: np.ndarray,
    *,
    length: int,
    num_threads: int,
) -> dict[str, np.ndarray]:
    return dict(
        native.build_discrete_spectral_token_bank(
            coordinates,
            minimum_window=min(3, length),
            token_budget=1,
            strategy="regular",
            regular_stride_fraction=0.5,
            diagnostics=False,
            num_threads=int(num_threads),
        )
    )


def _run_prepared_group(
    native: Any,
    query_coordinates: np.ndarray,
    target_coordinates: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    query_bank: Mapping[str, np.ndarray],
    target_bank: Mapping[str, np.ndarray],
    query_nodes: list[np.ndarray],
    target_nodes: list[np.ndarray],
    pair_nodes: np.ndarray,
    result_indices: list[int],
    *,
    metric: str,
    coverage: Coverage,
    min_matches: int,
    lookup_min: int,
    lookup: np.ndarray,
    scale_mapping: Mapping[int, float],
    num_threads: int,
    correspondence_mode: str,
    detail: bool,
) -> np.ndarray | dict[int, dict[str, Any]]:
    query_length = int(query_coordinates.shape[1])
    target_length = int(target_coordinates.shape[1])
    if query_length > 32 or target_length > 32:
        raise ValueError(
            "approximate alignment requires both chain lengths <= 32"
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
    scale_vector = np.ones(maximum + 1, dtype=RMSD_DTYPE)
    if metric == "nrmsd_short":
        for length, value in scale_mapping.items():
            if length < scale_vector.size:
                scale_vector[length] = value
    native_result = dict(
        native.align_approximate_cross_batch(
            query_coordinates,
            target_coordinates,
            left,
            right,
            query_bank["centroids"],
            target_bank["centroids"],
            query_bank["axes"],
            target_bank["axes"],
            query_bank["descriptors"],
            target_bank["descriptors"],
            query_bank["weights"],
            target_bank["weights"],
            query_bank["starts"],
            target_bank["starts"],
            query_bank["lengths"],
            target_bank["lengths"],
            scale_vector,
            minimum,
            support_pair_mode=(
                "equal_length" if query_length == target_length else "cross_length"
            ),
            pose_generator="pca",
            pose_ranking="none",
            pose_budget=0,
            correspondence_budget=0,
            refinement_iterations=16,
            num_threads=int(num_threads),
            diagnostics=False,
            use_band=True,
            correspondence_mode=correspondence_mode,
        )
    )
    status = np.asarray(native_result["status"], dtype=np.uint8)
    if np.any(status != 0):
        failed = [result_indices[index] for index in np.flatnonzero(status != 0)]
        raise RuntimeError(f"native approximate alignment failed for pairs {failed}")
    objective = np.asarray(native_result["objective"], dtype=RMSD_DTYPE)
    rmsd_values = np.asarray(native_result["rmsd"], dtype=RMSD_DTYPE)
    if not detail:
        values = objective if metric == "nrmsd_short" else rmsd_values
        return values
    matched = np.asarray(native_result["matched_length"], dtype=np.int32)
    codes = np.asarray(native_result["correspondence_code"], dtype=np.uint64)
    correspondences = [
        (
            _decode_gapless_correspondence(
                int(codes[local_index]), int(matched[local_index])
            )
            if correspondence_mode == "gapless"
            else _decode_correspondence(
                int(codes[local_index]),
                query_length,
                target_length,
                int(matched[local_index]),
            )
        )
        for local_index in range(len(result_indices))
    ]
    detail_query_nodes = [
        query_nodes[int(pair_nodes[index, 0])]
        for index in range(len(result_indices))
    ]
    detail_target_nodes = [
        target_nodes[int(pair_nodes[index, 1])]
        for index in range(len(result_indices))
    ]
    batch_details = match_details(
        detail_query_nodes,
        detail_target_nodes,
        correspondences,
        num_threads=num_threads,
    )
    results: dict[int, dict[str, Any]] = {}
    for local_index, result_index in enumerate(result_indices):
        correspondence = correspondences[local_index]
        results[result_index] = build_alignment_result(
            metric=metric,
            objective=(
                float(objective[local_index])
                if metric == "nrmsd_short"
                else float(rmsd_values[local_index])
            ),
            details=batch_details[local_index],
            correspondence=correspondence,
            query_length=query_length,
            target_length=target_length,
            scale_mapping=scale_mapping,
            correspondence_mode=correspondence_mode,
            solver="approximate",
            exact=False,
        )
    return results


def align_group(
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
    correspondence_mode: str,
    detail: bool,
) -> np.ndarray | dict[int, dict[str, Any]]:
    native = _native_backend()
    query_length = int(first[indices[0]].shape[0])
    target_length = int(second[indices[0]].shape[0])
    query_coordinates = np.stack([first[index] for index in indices]).astype(
        RMSD_DTYPE, copy=False
    )
    target_coordinates = np.stack([second[index] for index in indices]).astype(
        RMSD_DTYPE, copy=False
    )
    query_bank = _build_bank(
        native, query_coordinates, length=query_length, num_threads=num_threads
    )
    target_bank = _build_bank(
        native, target_coordinates, length=target_length, num_threads=num_threads
    )
    local_indices = np.arange(len(indices), dtype=np.int32)
    pair_nodes = np.column_stack((indices, indices))
    return _run_prepared_group(
        native,
        query_coordinates,
        target_coordinates,
        local_indices,
        local_indices,
        query_bank,
        target_bank,
        first,
        second,
        pair_nodes,
        indices,
        metric=metric,
        coverage=coverage,
        min_matches=min_matches,
        lookup_min=lookup_min,
        lookup=lookup,
        scale_mapping=scale_mapping,
        num_threads=num_threads,
        correspondence_mode=correspondence_mode,
        detail=detail,
    )


def align_sparse_pairs(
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
    correspondence_mode: str,
    detail: bool,
) -> np.ndarray | dict[int, dict[str, Any]]:
    if pairs.shape[0] == 0:
        return {} if detail else np.empty(0, dtype=RMSD_DTYPE)
    native = _native_backend()
    node_ids_by_length: dict[int, list[int]] = {}
    for raw_node_id in np.unique(pairs):
        node_id = int(raw_node_id)
        length = int(nodes[node_id].shape[0])
        if length > 32:
            raise ValueError(
                "approximate alignment requires both chain lengths <= 32"
            )
        node_ids_by_length.setdefault(length, []).append(node_id)

    prepared_inputs: list[tuple[int, np.ndarray, np.ndarray]] = []
    for length, node_id_list in node_ids_by_length.items():
        node_ids = np.asarray(node_id_list, dtype=np.int64)
        coordinates = np.stack([nodes[node_id] for node_id in node_ids]).astype(
            RMSD_DTYPE, copy=False
        )
        prepared_inputs.append((length, coordinates, node_ids))
    bank_tasks = [
        (
            int(coordinates.shape[0]),
            partial(_build_bank, native, coordinates, length=length),
        )
        for length, coordinates, _ in prepared_inputs
    ]
    banks = run_parallel_groups(bank_tasks, num_threads=num_threads)
    prepared = {
        length: (coordinates, bank, node_ids)
        for (length, coordinates, node_ids), bank in zip(
            prepared_inputs, banks, strict=True
        )
    }

    prepared_groups: list[tuple[list[int], Any]] = []
    for (query_length, target_length), result_indices in groups.items():
        query_coordinates, query_bank, query_ids = prepared[query_length]
        target_coordinates, target_bank, target_ids = prepared[target_length]
        pair_nodes = pairs[np.asarray(result_indices, dtype=np.intp)]
        left, right = local_pair_indices(pair_nodes, query_ids, target_ids)
        prepared_groups.append(
            (
                result_indices,
                partial(
                    _run_prepared_group,
                    native,
                    query_coordinates,
                    target_coordinates,
                    left,
                    right,
                    query_bank,
                    target_bank,
                    nodes,
                    nodes,
                    pair_nodes,
                    result_indices,
                    metric=metric,
                    coverage=coverage,
                    min_matches=min_matches,
                    lookup_min=lookup_min,
                    lookup=lookup,
                    scale_mapping=scale_mapping,
                    correspondence_mode=correspondence_mode,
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


__all__ = ["align_group", "align_sparse_pairs"]
