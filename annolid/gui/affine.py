from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

try:
    from qtpy import QtCore
except (ImportError, RuntimeError):  # pragma: no cover - testable without Qt
    QtCore = None


def _hartley_normalization(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = points.mean(axis=0)
    centered = points - mean
    rms = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    if not math.isfinite(rms) or rms <= 1e-12:
        raise ValueError("Landmark configuration is degenerate for affine solving")
    scale = math.sqrt(2.0) / rms
    norm_mat = np.array(
        [
            [scale, 0.0, -scale * float(mean[0])],
            [0.0, scale, -scale * float(mean[1])],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    return centered * scale, norm_mat


def solve_affine_from_landmarks(
    source_points: Sequence[Sequence[float]],
    target_points: Sequence[Sequence[float]],
) -> np.ndarray:
    """Solve a 2D affine transform from paired landmark coordinates."""
    src = np.asarray(source_points, dtype=float)
    dst = np.asarray(target_points, dtype=float)
    if src.shape != dst.shape:
        raise ValueError("source_points and target_points must have the same shape")
    if src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("Expected Nx2 landmark coordinates")
    if src.shape[0] < 3:
        raise ValueError("At least 3 landmark pairs are required for affine solve")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError("Landmark coordinates must be finite")

    src_norm, t_src = _hartley_normalization(src)
    dst_norm, t_dst = _hartley_normalization(dst)

    design = np.concatenate(
        [src_norm, np.ones((src_norm.shape[0], 1), dtype=float)], axis=1
    )
    solution, _, rank, singular_values = np.linalg.lstsq(design, dst_norm, rcond=None)
    if (
        rank < 3
        or singular_values.size < 3
        or singular_values[-1] <= 0.0
        or (singular_values[0] / singular_values[-1]) > 1e8
    ):
        raise ValueError("Landmark configuration is degenerate for affine solving")

    norm_affine = np.eye(3, dtype=float)
    norm_affine[:2, :] = solution.T
    if not np.all(np.isfinite(norm_affine)):
        raise ValueError("Solved affine transform is non-finite")
    norm_det = float(np.linalg.det(norm_affine[:2, :2]))
    if not math.isfinite(norm_det) or abs(norm_det) < 1e-8:
        raise ValueError("Target landmark configuration is degenerate or singular")

    t_dst_inv = np.linalg.inv(t_dst)
    matrix = t_dst_inv @ norm_affine @ t_src
    matrix[2, :] = [0.0, 0.0, 1.0]
    det = float(np.linalg.det(matrix[:2, :2]))
    if not np.all(np.isfinite(matrix)) or not math.isfinite(det) or abs(det) < 1e-12:
        raise ValueError("Solved affine transform is degenerate or non-invertible")
    return matrix


def apply_affine_to_points(
    points: Iterable[Sequence[float]], matrix: np.ndarray
) -> list[tuple[float, float]]:
    """Apply a 3x3 affine matrix to 2D points."""
    affine = np.asarray(matrix, dtype=float)
    if affine.shape != (3, 3):
        raise ValueError("Expected a 3x3 affine matrix")
    if not np.all(np.isfinite(affine)):
        raise ValueError("Affine matrix must contain finite values")
    pts = np.asarray(list(points), dtype=float)
    if pts.size == 0:
        return []
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("Expected Nx2 points")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Input points must contain finite values")
    hom = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=float)], axis=1)
    transformed = hom @ affine.T
    return [(float(x), float(y)) for x, y in transformed[:, :2]]


def apply_affine_to_shape_points(shape, matrix: np.ndarray) -> None:
    """Mutate a Shape-like object's points in place using a 3x3 affine matrix."""
    transformed = apply_affine_to_points(
        [
            (float(point.x()), float(point.y()))
            for point in getattr(shape, "points", [])
        ],
        matrix,
    )
    if QtCore is None:
        shape.points = transformed
        return
    shape.points = [QtCore.QPointF(x, y) for x, y in transformed]


def compose_affine(*matrices: np.ndarray) -> np.ndarray:
    """Compose affine transforms in left-to-right application order."""
    result = np.eye(3, dtype=float)
    for matrix in matrices:
        affine = np.asarray(matrix, dtype=float)
        if affine.shape != (3, 3):
            raise ValueError("Expected a 3x3 affine matrix")
        if not np.all(np.isfinite(affine)):
            raise ValueError("Affine matrix must contain finite values")
        result = affine @ result
    return result
