"""Coordinate validation and Kabsch helpers used by the public API."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .dtypes import RMSD_DTYPE


def as_single_coords(coords: np.ndarray) -> np.ndarray:
    array = np.asarray(coords, dtype=RMSD_DTYPE, order="C")
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"coords must have shape (n, 3), got {array.shape}")
    return array


def as_batch_coords(coords_batch: np.ndarray | Iterable[np.ndarray]) -> list[np.ndarray]:
    if isinstance(coords_batch, np.ndarray):
        array = np.asarray(coords_batch, dtype=RMSD_DTYPE, order="C")
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"coords batch must have shape (batch, n, 3), got {array.shape}")
        return [array[index] for index in range(array.shape[0])]
    return [as_single_coords(coords) for coords in coords_batch]


def validated_pair(coords_a: np.ndarray, coords_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords_a_arr = as_single_coords(coords_a)
    coords_b_arr = as_single_coords(coords_b)
    if coords_a_arr.shape != coords_b_arr.shape:
        raise ValueError(
            "pair requires equal-length coordinates, "
            f"got {coords_a_arr.shape} vs {coords_b_arr.shape}"
        )
    return coords_a_arr, coords_b_arr


def validated_homogeneous_pair_batch(
    coords_a_batch: np.ndarray | Iterable[np.ndarray],
    coords_b_batch: np.ndarray | Iterable[np.ndarray],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return validated dense batches, or ``None`` for heterogeneous inputs."""
    if not isinstance(coords_a_batch, np.ndarray) or not isinstance(
        coords_b_batch, np.ndarray
    ):
        return None
    batch_a = np.asarray(coords_a_batch, dtype=RMSD_DTYPE, order="C")
    batch_b = np.asarray(coords_b_batch, dtype=RMSD_DTYPE, order="C")
    if batch_a.ndim != 3 or batch_a.shape[2] != 3:
        raise ValueError(f"coords batch must have shape (batch, n, 3), got {batch_a.shape}")
    if batch_b.ndim != 3 or batch_b.shape[2] != 3:
        raise ValueError(f"coords batch must have shape (batch, n, 3), got {batch_b.shape}")
    if batch_a.shape[0] != batch_b.shape[0]:
        raise ValueError(f"batch size mismatch: {batch_a.shape[0]} vs {batch_b.shape[0]}")
    if batch_a.shape[1:] != batch_b.shape[1:]:
        raise ValueError(
            "pair requires equal-length coordinates, "
            f"got {batch_a.shape[1:]} vs {batch_b.shape[1:]}"
        )
    return batch_a, batch_b


def iter_coordinate_pairs(
    coords_a_batch: np.ndarray | Iterable[np.ndarray],
    coords_b_batch: np.ndarray | Iterable[np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray]]:
    batch_a = as_batch_coords(coords_a_batch)
    batch_b = as_batch_coords(coords_b_batch)
    if len(batch_a) != len(batch_b):
        raise ValueError(f"batch size mismatch: {len(batch_a)} vs {len(batch_b)}")
    return [
        validated_pair(coords_a, coords_b)
        for coords_a, coords_b in zip(batch_a, batch_b, strict=True)
    ]


def grouped_coordinate_pairs(
    coords_a_batch: np.ndarray | Iterable[np.ndarray],
    coords_b_batch: np.ndarray | Iterable[np.ndarray],
) -> tuple[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Validate pairs and stack them into homogeneous residue-length groups."""
    homogeneous = validated_homogeneous_pair_batch(coords_a_batch, coords_b_batch)
    if homogeneous is not None:
        batch_a, batch_b = homogeneous
        size = batch_a.shape[0]
        groups = [] if size == 0 else [(np.arange(size), batch_a, batch_b)]
        return size, groups

    pairs = iter_coordinate_pairs(coords_a_batch, coords_b_batch)
    indices_by_length: dict[int, list[int]] = {}
    for pair_index, (coords_a, _) in enumerate(pairs):
        indices_by_length.setdefault(coords_a.shape[0], []).append(pair_index)

    groups = []
    for indices in indices_by_length.values():
        pair_indices = np.asarray(indices, dtype=np.intp)
        groups.append(
            (
                pair_indices,
                np.stack([pairs[index][0] for index in indices]),
                np.stack([pairs[index][1] for index in indices]),
            )
        )
    return len(pairs), groups


def aligned_distances_batch(coords_a: np.ndarray, coords_b: np.ndarray) -> np.ndarray:
    """Kabsch-align a homogeneous coordinate batch and return per-residue errors."""
    if coords_a.shape != coords_b.shape or coords_a.ndim != 3 or coords_a.shape[2] != 3:
        raise ValueError(
            "homogeneous batches must have matching (batch, n, 3) shapes, "
            f"got {coords_a.shape} vs {coords_b.shape}"
        )
    if coords_a.shape[1] == 0:
        return np.empty(coords_a.shape[:2], dtype=RMSD_DTYPE)

    a_centered = coords_a - coords_a.mean(axis=1, keepdims=True)
    b_centered = coords_b - coords_b.mean(axis=1, keepdims=True)
    covariance = np.einsum("bli,blj->bij", a_centered, b_centered)
    u, _, vt = np.linalg.svd(covariance)
    handedness = np.where(np.linalg.det(u @ vt) >= 0.0, 1.0, -1.0)
    u[:, :, -1] *= handedness[:, None]
    rotation = u @ vt
    difference = (a_centered @ rotation) - b_centered
    return np.sqrt(np.sum(difference * difference, axis=2))


def kabsch_details_batch(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return the complete homogeneous-batch Kabsch solution."""
    if coords_a.shape != coords_b.shape or coords_a.ndim != 3 or coords_a.shape[2] != 3:
        raise ValueError(
            "homogeneous batches must have matching (batch, n, 3) shapes, "
            f"got {coords_a.shape} vs {coords_b.shape}"
        )
    if coords_a.shape[1] == 0:
        raise ValueError("Kabsch detail output requires a positive length")

    center_a = coords_a.mean(axis=1)
    center_b = coords_b.mean(axis=1)
    a_centered = coords_a - center_a[:, None, :]
    b_centered = coords_b - center_b[:, None, :]
    covariance = np.einsum("bli,blj->bij", a_centered, b_centered)
    u, _, vt = np.linalg.svd(covariance)
    handedness = np.where(np.linalg.det(u @ vt) >= 0.0, 1.0, -1.0)
    u[:, :, -1] *= handedness[:, None]
    rotation = u @ vt
    aligned_a = a_centered @ rotation
    difference = aligned_a - b_centered
    distances = np.sqrt(np.sum(difference * difference, axis=2))
    rmsd = np.sqrt(np.mean(distances * distances, axis=1))
    translation = center_b - np.einsum("bi,bij->bj", center_a, rotation)
    radius_a = np.sqrt(np.mean(np.sum(a_centered * a_centered, axis=2), axis=1))
    radius_b = np.sqrt(np.mean(np.sum(b_centered * b_centered, axis=2), axis=1))
    numerator = np.sum(aligned_a * b_centered, axis=(1, 2))
    denominator = np.sqrt(
        np.sum(a_centered * a_centered, axis=(1, 2))
        * np.sum(b_centered * b_centered, axis=(1, 2))
    )
    aligned_correlation = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )
    return {
        "rmsd": np.asarray(rmsd, dtype=RMSD_DTYPE),
        "distances": np.asarray(distances, dtype=RMSD_DTYPE),
        "rotation": np.asarray(rotation, dtype=RMSD_DTYPE),
        "translation": np.asarray(translation, dtype=RMSD_DTYPE),
        "radius_a": np.asarray(radius_a, dtype=RMSD_DTYPE),
        "radius_b": np.asarray(radius_b, dtype=RMSD_DTYPE),
        "aligned_correlation": np.asarray(aligned_correlation, dtype=RMSD_DTYPE),
    }


def aligned_distances(coords_a: np.ndarray, coords_b: np.ndarray) -> np.ndarray:
    coords_a_arr, coords_b_arr = validated_pair(coords_a, coords_b)
    return aligned_distances_batch(coords_a_arr[None, ...], coords_b_arr[None, ...])[0]


def cauchy_score(distances: np.ndarray, scale: float, *, axis: int) -> np.ndarray:
    scaled = distances / RMSD_DTYPE.type(scale)
    return np.mean(1.0 / (1.0 + scaled * scaled), axis=axis)


__all__ = [
    "aligned_distances",
    "aligned_distances_batch",
    "kabsch_details_batch",
    "as_batch_coords",
    "as_single_coords",
    "cauchy_score",
    "grouped_coordinate_pairs",
    "iter_coordinate_pairs",
    "validated_homogeneous_pair_batch",
    "validated_pair",
]
