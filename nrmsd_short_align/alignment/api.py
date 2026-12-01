from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .._common import coordinate_lists, group_pair_indices
from ..coverage import Coverage, CoverageLike
from ..metrics.api import metric_names, scale_lookup
from .approximate import search_group as search_approximate_group
from .common import pack_search_results
from .exact import search_gapless_group, search_ordered_pair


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
    num_threads: int = 0,
) -> Any:
    """Optimize an ordered or gapless residue correspondence."""
    metrics = metric_names(metric)
    if len(metrics) != 1:
        raise ValueError("alignment requires exactly one objective metric")
    if correspondence not in {"ordered", "gapless"}:
        raise ValueError("correspondence must be 'ordered' or 'gapless'")
    if solver not in {"approximate", "exact"}:
        raise ValueError("solver must be 'approximate' or 'exact'")
    if not isinstance(detail, bool):
        raise TypeError("detail must be boolean")
    if isinstance(min_matches, bool) or not isinstance(min_matches, int) or min_matches < 1:
        raise ValueError("min_matches must be a positive integer")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 0:
        raise ValueError("num_threads must be a nonnegative integer")

    lookup_min, lookup, scale_mapping = scale_lookup(short_scales)
    single, first, second = coordinate_lists(coords_a, coords_b)
    resolved_coverage = Coverage.parse(coverage)
    objective = metrics[0]
    results: list[dict[str, Any] | None] = [None] * len(first)
    if solver == "exact" and correspondence == "gapless":
        for indices in group_pair_indices(first, second).values():
            grouped = search_gapless_group(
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
            )
            for index, result in grouped.items():
                results[index] = result
    elif solver == "exact":
        for index, (coords_query, coords_target) in enumerate(
            zip(first, second, strict=True)
        ):
            results[index] = search_ordered_pair(
                coords_query,
                coords_target,
                metric=objective,
                coverage=resolved_coverage,
                min_matches=min_matches,
                lookup_min=lookup_min,
                lookup=lookup,
                scale_mapping=scale_mapping,
                num_threads=num_threads,
            )
    else:
        for indices in group_pair_indices(first, second).values():
            grouped = search_approximate_group(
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
            )
            for index, result in grouped.items():
                results[index] = result
    if any(result is None for result in results):
        raise RuntimeError("correspondence search did not produce every requested result")
    return pack_search_results(
        [result for result in results if result is not None],
        metric=objective,
        detail=detail,
        single=single,
    )


__all__ = ["align"]
