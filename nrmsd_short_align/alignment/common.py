from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import numpy as np

from .._common import DEFAULT_NUM_THREADS, stack_if_uniform, unwrap_detail
from ..coverage import Coverage
from ..dtypes import RMSD_DTYPE
from ..metrics.backend import backend_info, compute_details_ragged


_Result = TypeVar("_Result")


def local_pair_indices(
    pair_nodes: np.ndarray,
    query_ids: np.ndarray,
    target_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map global sparse node ids to two sorted local node batches."""
    return (
        np.asarray(np.searchsorted(query_ids, pair_nodes[:, 0]), dtype=np.int32),
        np.asarray(np.searchsorted(target_ids, pair_nodes[:, 1]), dtype=np.int32),
    )


def run_parallel_groups(
    tasks: Sequence[tuple[int, Callable[..., _Result]]],
    *,
    num_threads: int,
) -> list[_Result]:
    """Run independent native groups under one shared OpenMP thread budget."""
    if not tasks:
        return []
    requested = DEFAULT_NUM_THREADS if num_threads == 0 else num_threads
    available = int(backend_info()["openmp_max_threads"])
    total_work = sum(max(int(work_items), 1) for work_items, _ in tasks)
    budget = max(1, min(requested, available, total_work))
    if len(tasks) == 1:
        return [tasks[0][1](num_threads=budget)]

    task_count = len(tasks)
    worker_count = min(task_count, budget)
    if worker_count == 1:
        return [task(num_threads=1) for _, task in tasks]
    if task_count > budget:
        allocations = [1] * task_count
    else:
        weights = [max(int(work_items), 1) for work_items, _ in tasks]
        allocations = [1] * task_count
        for _ in range(budget - task_count):
            index = max(
                range(task_count),
                key=lambda item: weights[item] / allocations[item],
            )
            allocations[index] += 1

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(task, num_threads=allocation)
            for (_, task), allocation in zip(tasks, allocations, strict=True)
        ]
        return [future.result() for future in futures]


def run_sparse_groups(
    groups: Sequence[tuple[list[int], Callable[..., _Result]]],
    *,
    pair_count: int,
    num_threads: int,
    detail: bool,
) -> np.ndarray | dict[int, dict[str, Any]]:
    """Run sparse pair groups and restore their original input order."""
    group_results = run_parallel_groups(
        [(len(indices), task) for indices, task in groups],
        num_threads=num_threads,
    )
    if detail:
        results: dict[int, dict[str, Any]] = {}
        for group_result in group_results:
            results.update(group_result)
        return results
    values = np.empty(pair_count, dtype=RMSD_DTYPE)
    for (result_indices, _), group_values in zip(
        groups, group_results, strict=True
    ):
        values[np.asarray(result_indices, dtype=np.intp)] = group_values
    return values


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


def match_details(
    first: list[np.ndarray],
    second: list[np.ndarray],
    correspondences: list[tuple[tuple[int, int], ...]],
    *,
    num_threads: int,
) -> list[dict[str, Any]]:
    """Compute heterogeneous correspondence details in one native OpenMP call."""
    if not (len(first) == len(second) == len(correspondences)):
        raise ValueError("detail inputs must have equal pair counts")
    if not correspondences:
        return []
    matched_a: list[np.ndarray] = []
    matched_b: list[np.ndarray] = []
    offsets = np.empty(len(correspondences) + 1, dtype=np.int64)
    offsets[0] = 0
    for index, (coords_a, coords_b, correspondence) in enumerate(
        zip(first, second, correspondences, strict=True)
    ):
        query_indices = np.fromiter(
            (pair[0] for pair in correspondence), dtype=np.intp
        )
        target_indices = np.fromiter(
            (pair[1] for pair in correspondence), dtype=np.intp
        )
        matched_a.append(
            np.asarray(coords_a[query_indices], dtype=RMSD_DTYPE, order="C")
        )
        matched_b.append(
            np.asarray(coords_b[target_indices], dtype=RMSD_DTYPE, order="C")
        )
        offsets[index + 1] = offsets[index] + len(correspondence)
    details = compute_details_ragged(
        np.ascontiguousarray(np.concatenate(matched_a, axis=0)),
        np.ascontiguousarray(np.concatenate(matched_b, axis=0)),
        offsets,
        num_threads=int(num_threads),
    )
    distances = np.asarray(details["distances"], dtype=RMSD_DTYPE)
    return [
        {
            "rmsd": float(details["rmsd"][index]),
            "distances": distances[offsets[index]:offsets[index + 1]],
            "rotation": np.asarray(details["rotation"][index], dtype=RMSD_DTYPE),
            "translation": np.asarray(
                details["translation"][index], dtype=RMSD_DTYPE
            ),
            "radius_a": float(details["radius_a"][index]),
            "radius_b": float(details["radius_b"][index]),
            "aligned_correlation": float(
                details["aligned_correlation"][index]
            ),
        }
        for index in range(len(correspondences))
    ]


def build_alignment_result(
    *,
    metric: str,
    objective: float,
    details: Mapping[str, Any],
    correspondence: tuple[tuple[int, int], ...],
    query_length: int,
    target_length: int,
    scale_mapping: Mapping[int, float],
    correspondence_mode: str,
    solver: str,
    exact: bool,
) -> dict[str, Any]:
    """Build one detailed alignment result with consistent metadata."""
    matched_length = len(correspondence)
    rmsd_value = float(details["rmsd"])
    return {
        metric: float(objective),
        **details,
        "nrmsd_short": (
            rmsd_value / scale_mapping[matched_length]
            if matched_length in scale_mapping
            else None
        ),
        "correspondence": correspondence,
        "matched_length": matched_length,
        "query_coverage": matched_length / query_length,
        "target_coverage": matched_length / target_length,
        "correspondence_mode": correspondence_mode,
        "solver": solver,
        "exact": exact,
    }


def pack_alignment_results(
    results: list[dict[str, Any]],
    *,
    metric: str,
    detail: bool,
    single: bool,
) -> Any:
    values = np.asarray([result[metric] for result in results], dtype=RMSD_DTYPE)
    if not detail:
        return float(values[0]) if single else values
    if not results:
        return {
            metric: values,
            "rmsd": np.empty(0, dtype=RMSD_DTYPE),
            "nrmsd_short": np.empty(0, dtype=RMSD_DTYPE),
            "correspondence": [],
            "matched_length": np.empty(0, dtype=np.int32),
            "query_coverage": np.empty(0, dtype=np.float64),
            "target_coverage": np.empty(0, dtype=np.float64),
            "distances": [],
            "rotation": np.empty((0, 3, 3), dtype=RMSD_DTYPE),
            "translation": np.empty((0, 3), dtype=RMSD_DTYPE),
            "radius_a": np.empty(0, dtype=np.float64),
            "radius_b": np.empty(0, dtype=np.float64),
            "aligned_correlation": np.empty(0, dtype=np.float64),
            "correspondence_mode": np.empty(0, dtype=object),
            "solver": np.empty(0, dtype=object),
            "exact": np.empty(0, dtype=np.bool_),
        }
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


__all__ = [
    "build_alignment_result",
    "effective_match_range",
    "local_pair_indices",
    "match_details",
    "pack_alignment_results",
    "run_parallel_groups",
    "run_sparse_groups",
]
