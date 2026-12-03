from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .._common import (
    DEFAULT_NUM_THREADS,
    coordinate_lists,
    group_pair_indices,
    group_sparse_pair_indices,
    sparse_coordinate_nodes,
)
from ..coverage import Coverage, CoverageLike
from ..dtypes import RMSD_DTYPE
from ..metrics.api import metric_names, scale_lookup
from .approximate import align_group as align_approximate_group
from .approximate import align_sparse_pairs as align_approximate_pairs
from .common import pack_alignment_results
from .exact import (
    align_gapless_group,
    align_gapless_pairs,
    align_ordered_pairs,
)


def _resolve_alignment_options(
    *,
    correspondence: str,
    solver: str,
    metric: str,
    detail: bool,
    coverage: CoverageLike,
    min_matches: int,
    short_scales: Mapping[int, float] | None,
    num_threads: int,
) -> tuple[str, Coverage, int, np.ndarray, Mapping[int, float]]:
    metrics = metric_names(metric)
    if len(metrics) != 1:
        raise ValueError("alignment requires exactly one objective metric")
    if correspondence not in {"ordered", "gapless"}:
        raise ValueError("correspondence must be 'ordered' or 'gapless'")
    if solver not in {"approximate", "exact"}:
        raise ValueError("solver must be 'approximate' or 'exact'")
    if not isinstance(detail, bool):
        raise TypeError("detail must be boolean")
    if (
        isinstance(min_matches, bool)
        or not isinstance(min_matches, int)
        or min_matches < 1
    ):
        raise ValueError("min_matches must be a positive integer")
    if (
        isinstance(num_threads, bool)
        or not isinstance(num_threads, int)
        or num_threads < 0
    ):
        raise ValueError("num_threads must be a nonnegative integer")
    lookup_min, lookup, scale_mapping = scale_lookup(short_scales)
    return (
        metrics[0],
        Coverage.parse(coverage),
        lookup_min,
        lookup,
        scale_mapping,
    )


def align(
    coords_a: np.ndarray | list[np.ndarray],
    coords_b: np.ndarray | list[np.ndarray],
    *,
    correspondence: str = "ordered",
    solver: str = "approximate",
    metric: str = "nrmsd_short",
    detail: bool = False,
    coverage: CoverageLike = 0.8,
    min_matches: int = 3,
    short_scales: Mapping[int, float] | None = None,
    num_threads: int = DEFAULT_NUM_THREADS,
) -> Any:
    """Optimize an ordered or gapless residue correspondence."""
    objective, resolved_coverage, lookup_min, lookup, scale_mapping = (
        _resolve_alignment_options(
            correspondence=correspondence,
            solver=solver,
            metric=metric,
            detail=detail,
            coverage=coverage,
            min_matches=min_matches,
            short_scales=short_scales,
            num_threads=num_threads,
        )
    )
    single, first, second = coordinate_lists(coords_a, coords_b)
    values = np.empty(len(first), dtype=RMSD_DTYPE) if not detail else None
    results: list[dict[str, Any] | None] | None = (
        [None] * len(first) if detail else None
    )
    if solver == "exact" and correspondence == "gapless":
        for indices in group_pair_indices(first, second).values():
            grouped = align_gapless_group(
                first,
                second,
                indices,
                metric=objective,
                coverage=resolved_coverage,
                min_matches=min_matches,
                lookup_min=lookup_min,
                lookup=lookup,
                scale_mapping=scale_mapping,
                num_threads=num_threads,
                detail=detail,
            )
            if detail:
                for index, result in grouped.items():
                    results[index] = result
            else:
                values[np.asarray(indices, dtype=np.intp)] = grouped
    elif solver == "exact":
        ordered = align_ordered_pairs(
            first,
            second,
            metric=objective,
            coverage=resolved_coverage,
            min_matches=min_matches,
            lookup_min=lookup_min,
            lookup=lookup,
            scale_mapping=scale_mapping,
            num_threads=num_threads,
            detail=detail,
        )
        if detail:
            for index, result in enumerate(ordered):
                results[index] = result
        else:
            values[:] = ordered
    else:
        for indices in group_pair_indices(first, second).values():
            grouped = align_approximate_group(
                first,
                second,
                indices,
                metric=objective,
                coverage=resolved_coverage,
                min_matches=min_matches,
                lookup_min=lookup_min,
                lookup=lookup,
                scale_mapping=scale_mapping,
                num_threads=num_threads,
                correspondence_mode=correspondence,
                detail=detail,
            )
            if detail:
                for index, result in grouped.items():
                    results[index] = result
            else:
                values[np.asarray(indices, dtype=np.intp)] = grouped
    if not detail:
        return float(values[0]) if single else values
    if any(result is None for result in results):
        raise RuntimeError("correspondence alignment did not produce every requested result")
    return pack_alignment_results(
        [result for result in results if result is not None],
        metric=objective,
        detail=detail,
        single=single,
    )


def align_pairs(
    coordinates: np.ndarray,
    offsets: np.ndarray,
    pairs: np.ndarray,
    *,
    correspondence: str = "ordered",
    solver: str = "approximate",
    metric: str = "nrmsd_short",
    detail: bool = False,
    coverage: CoverageLike = 0.8,
    min_matches: int = 3,
    short_scales: Mapping[int, float] | None = None,
    num_threads: int = DEFAULT_NUM_THREADS,
) -> Any:
    """Align sparse node pairs while preserving the input pair order."""
    objective, resolved_coverage, lookup_min, lookup, scale_mapping = (
        _resolve_alignment_options(
            correspondence=correspondence,
            solver=solver,
            metric=metric,
            detail=detail,
            coverage=coverage,
            min_matches=min_matches,
            short_scales=short_scales,
            num_threads=num_threads,
        )
    )
    _, _, pair_array, nodes = sparse_coordinate_nodes(
        coordinates, offsets, pairs
    )
    results: list[dict[str, Any] | None] | None = (
        [None] * pair_array.shape[0] if detail else None
    )
    if solver == "exact" and correspondence == "gapless":
        groups = group_sparse_pair_indices(nodes, pair_array)
        grouped = align_gapless_pairs(
            nodes,
            pair_array,
            groups,
            metric=objective,
            coverage=resolved_coverage,
            min_matches=min_matches,
            lookup_min=lookup_min,
            lookup=lookup,
            scale_mapping=scale_mapping,
            num_threads=num_threads,
            detail=detail,
        )
        if not detail:
            return grouped
        for index, result in grouped.items():
            results[index] = result
    elif solver == "exact":
        ordered = align_ordered_pairs(
            [nodes[int(query_node)] for query_node in pair_array[:, 0]],
            [nodes[int(target_node)] for target_node in pair_array[:, 1]],
            metric=objective,
            coverage=resolved_coverage,
            min_matches=min_matches,
            lookup_min=lookup_min,
            lookup=lookup,
            scale_mapping=scale_mapping,
            num_threads=num_threads,
            detail=detail,
        )
        if not detail:
            return ordered
        for index, result in enumerate(ordered):
            results[index] = result
    else:
        groups = group_sparse_pair_indices(nodes, pair_array)
        grouped = align_approximate_pairs(
            nodes,
            pair_array,
            groups,
            metric=objective,
            coverage=resolved_coverage,
            min_matches=min_matches,
            lookup_min=lookup_min,
            lookup=lookup,
            scale_mapping=scale_mapping,
            num_threads=num_threads,
            correspondence_mode=correspondence,
            detail=detail,
        )
        if not detail:
            return grouped
        for index, result in grouped.items():
            results[index] = result
    if any(result is None for result in results):
        raise RuntimeError("alignment did not produce every requested pair result")
    return pack_alignment_results(
        [result for result in results if result is not None],
        metric=objective,
        detail=detail,
        single=False,
    )


__all__ = ["align", "align_pairs"]
