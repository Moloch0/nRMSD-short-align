from __future__ import annotations

from typing import Any

import numpy as np

from .._common import stack_if_uniform, unwrap_detail
from ..coverage import Coverage
from ..dtypes import RMSD_DTYPE
from ..metrics.backend import compute_details


def effective_match_range(
    query_length: int,
    target_length: int,
    *,
    metric: str,
    coverage: Coverage,
    min_matches: int,
    scale_min: int,
    scale_count: int,
) -> tuple[int, int]:
    minimum = max(
        int(min_matches),
        coverage.minimum_matches(query_length, target_length),
    )
    maximum = min(query_length, target_length)
    if metric == "nrmsd_short":
        minimum = max(minimum, scale_min)
        maximum = min(maximum, scale_min + scale_count - 1)
    if minimum > maximum:
        raise ValueError(
            "no legal correspondence: "
            f"effective min_matches={minimum}, maximum possible length={maximum}"
        )
    return minimum, maximum


def match_detail(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    correspondence: tuple[tuple[int, int], ...],
    *,
    num_threads: int,
) -> dict[str, Any]:
    query_indices = np.fromiter((pair[0] for pair in correspondence), dtype=np.intp)
    target_indices = np.fromiter((pair[1] for pair in correspondence), dtype=np.intp)
    matched_a = np.asarray(coords_a[query_indices], dtype=RMSD_DTYPE, order="C")
    matched_b = np.asarray(coords_b[target_indices], dtype=RMSD_DTYPE, order="C")
    details = compute_details(
        matched_a[None, ...], matched_b[None, ...], num_threads=int(num_threads)
    )
    return {
        "rmsd": float(details["rmsd"][0]),
        "distances": np.asarray(details["distances"][0], dtype=RMSD_DTYPE),
        "rotation": np.asarray(details["rotation"][0], dtype=RMSD_DTYPE),
        "translation": np.asarray(details["translation"][0], dtype=RMSD_DTYPE),
        "radius_a": float(details["radius_a"][0]),
        "radius_b": float(details["radius_b"][0]),
        "aligned_correlation": float(details["aligned_correlation"][0]),
    }


def pack_search_results(
    results: list[dict[str, Any]],
    *,
    metric: str,
    detail: bool,
    single: bool,
) -> Any:
    values = np.asarray([result[metric] for result in results], dtype=RMSD_DTYPE)
    if not detail:
        return float(values[0]) if single else values
    output: dict[str, Any] = {
        metric: values,
        "rmsd": np.asarray([result["rmsd"] for result in results], dtype=RMSD_DTYPE),
        "correspondence": [result["correspondence"] for result in results],
        "matched_length": np.asarray(
            [result["matched_length"] for result in results], dtype=np.int32
        ),
        "query_coverage": np.asarray(
            [result["query_coverage"] for result in results], dtype=np.float64
        ),
        "target_coverage": np.asarray(
            [result["target_coverage"] for result in results], dtype=np.float64
        ),
        "distances": stack_if_uniform([result["distances"] for result in results]),
        "rotation": np.stack([result["rotation"] for result in results]),
        "translation": np.stack([result["translation"] for result in results]),
        "radius_a": np.asarray([result["radius_a"] for result in results]),
        "radius_b": np.asarray([result["radius_b"] for result in results]),
        "aligned_correlation": np.asarray(
            [result["aligned_correlation"] for result in results]
        ),
        "correspondence_mode": np.asarray(
            [result["correspondence_mode"] for result in results], dtype=object
        ),
        "solver": np.asarray([result["solver"] for result in results], dtype=object),
        "exact": np.asarray([result["exact"] for result in results], dtype=np.bool_),
    }
    if all(result["nrmsd_short"] is not None for result in results):
        output["nrmsd_short"] = np.asarray(
            [result["nrmsd_short"] for result in results], dtype=RMSD_DTYPE
        )
    if single:
        return unwrap_detail(output)
    return output


__all__ = ["effective_match_range", "match_detail", "pack_search_results"]
