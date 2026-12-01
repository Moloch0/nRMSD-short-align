from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..coverage import Coverage
from ..dtypes import RMSD_DTYPE
from .common import effective_match_range, match_detail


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


def search_group(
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
) -> dict[int, dict[str, Any]]:
    try:
        from .._native.alignment import approximate as native
    except ImportError as exc:
        raise RuntimeError(
            "approximate correspondence search requires the native alignment backend"
        ) from exc

    query_length = int(first[indices[0]].shape[0])
    target_length = int(second[indices[0]].shape[0])
    if query_length > 32 or target_length > 32:
        raise ValueError(
            "approximate correspondence search supports chain lengths <= 32; "
            "use solver='exact' for longer chains"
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
    query_coordinates = np.stack([first[index] for index in indices]).astype(
        RMSD_DTYPE, copy=False
    )
    target_coordinates = np.stack([second[index] for index in indices]).astype(
        RMSD_DTYPE, copy=False
    )
    query_bank = dict(native.build_discrete_spectral_token_bank(
        query_coordinates,
        minimum_window=min(3, query_length),
        token_budget=1,
        strategy="regular",
        regular_stride_fraction=0.5,
        num_threads=int(num_threads),
    ))
    target_bank = dict(native.build_discrete_spectral_token_bank(
        target_coordinates,
        minimum_window=min(3, target_length),
        token_budget=1,
        strategy="regular",
        regular_stride_fraction=0.5,
        num_threads=int(num_threads),
    ))
    scale_vector = np.ones(maximum + 1, dtype=RMSD_DTYPE)
    if metric == "nrmsd_short":
        for length, value in scale_mapping.items():
            if length < scale_vector.size:
                scale_vector[length] = value
    pair_indices = np.arange(len(indices), dtype=np.int32)
    native_result = dict(
        native.align_approximate_cross_batch(
            query_coordinates,
            target_coordinates,
            pair_indices,
            pair_indices,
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
        failed = np.flatnonzero(status != 0).tolist()
        raise RuntimeError(f"native approximate alignment failed for rows {failed}")
    objective = np.asarray(native_result["objective"], dtype=RMSD_DTYPE)
    rmsd_values = np.asarray(native_result["rmsd"], dtype=RMSD_DTYPE)
    matched = np.asarray(native_result["matched_length"], dtype=np.int32)
    codes = np.asarray(native_result["correspondence_code"], dtype=np.uint64)
    results: dict[int, dict[str, Any]] = {}
    for local_index, global_index in enumerate(indices):
        if correspondence_mode == "gapless":
            correspondence = _decode_gapless_correspondence(
                int(codes[local_index]), int(matched[local_index])
            )
        else:
            correspondence = _decode_correspondence(
                int(codes[local_index]),
                query_length,
                target_length,
                int(matched[local_index]),
            )
        details = match_detail(
            first[global_index],
            second[global_index],
            correspondence,
            num_threads=num_threads,
        )
        matched_length = len(correspondence)
        nrmsd_value = (
            details["rmsd"] / scale_mapping[matched_length]
            if matched_length in scale_mapping
            else None
        )
        results[global_index] = {
            metric: (
                float(objective[local_index])
                if metric == "nrmsd_short"
                else float(rmsd_values[local_index])
            ),
            **details,
            "nrmsd_short": nrmsd_value,
            "correspondence": correspondence,
            "matched_length": matched_length,
            "query_coverage": matched_length / query_length,
            "target_coverage": matched_length / target_length,
            "correspondence_mode": correspondence_mode,
            "solver": "approximate",
            "exact": False,
        }
    return results


__all__ = ["search_group"]
