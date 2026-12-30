"""Planar spatial calibration (uniform scale and perspective homography).

Supports converting pixel coordinates ``(x_px, y_px)`` and pixel areas ``area_px``
into physical arena coordinates ``(X_cm, Y_cm)`` and physical areas ``area_cm2``
under either:

1. Uniform orthographic scale (``px_per_cm``), or
2. Full 3x3 planar perspective homography estimated via Hartley-normalized
   Direct Linear Transform (DLT) from >= 4 arena reference points, a physical
   rectangle specification, a LabelMe/Annolid zone JSON file with physical
   dimensions in ``flags``, or an explicit 3x3 homography matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.utils.atomic_io import atomic_write_json

__all__ = [
    "CalibrationError",
    "PlanarCalibration",
    "resolve_planar_calibration",
]


class CalibrationError(ValueError):
    """Raised when spatial calibration parameters or point correspondences are invalid."""


def _hartley_normalize_2d(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(normalized_pts, T_3x3)`` with zero centroid and mean radius sqrt(2)."""
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
    dists = np.hypot(shifted[:, 0], shifted[:, 1])
    mean_dist = float(np.mean(dists))
    if not math.isfinite(mean_dist) or mean_dist <= 1e-12:
        raise CalibrationError(
            "Calibration points are degenerate (zero spatial spread)."
        )
    scale = math.sqrt(2.0) / mean_dist
    t_mat = np.array(
        [
            [scale, 0.0, -scale * float(centroid[0])],
            [0.0, scale, -scale * float(centroid[1])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    norm_pts = (t_mat @ hom.T).T[:, :2]
    return norm_pts, t_mat


def _check_non_collinear(pts: np.ndarray, label: str) -> None:
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 4:
        raise CalibrationError(
            f"{label} must be an (N, 2) array with at least 4 points."
        )
    if not np.all(np.isfinite(pts)):
        raise CalibrationError(f"{label} contains non-finite coordinates.")
    centered = pts - np.mean(pts, axis=0)
    svals = np.linalg.svd(centered, compute_uv=False)
    if len(svals) < 2 or float(svals[1]) <= 1e-9 * max(1.0, float(svals[0])):
        raise CalibrationError(
            f"{label} points are collinear or degenerate; at least 4 non-collinear points are required."
        )


def _estimate_dlt_homography(src_px: np.ndarray, dst_cm: np.ndarray) -> np.ndarray:
    """Estimate 3x3 planar homography ``H`` mapping ``src_px -> dst_cm`` via normalized DLT."""
    _check_non_collinear(src_px, "src_points_px")
    _check_non_collinear(dst_cm, "dst_points_cm")
    if len(src_px) != len(dst_cm):
        raise CalibrationError(
            f"Point count mismatch: {len(src_px)} image points vs {len(dst_cm)} world points."
        )

    src_norm, t_src = _hartley_normalize_2d(src_px)
    dst_norm, t_dst = _hartley_normalize_2d(dst_cm)

    n_pts = len(src_px)
    a_mat = np.zeros((2 * n_pts, 9), dtype=np.float64)
    for idx in range(n_pts):
        x, y = float(src_norm[idx, 0]), float(src_norm[idx, 1])
        u, v = float(dst_norm[idx, 0]), float(dst_norm[idx, 1])
        a_mat[2 * idx] = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u]
        a_mat[2 * idx + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v]

    _, _, vt = np.linalg.svd(a_mat)
    h_tilde = vt[-1].reshape(3, 3)
    h_mat = np.linalg.inv(t_dst) @ h_tilde @ t_src

    # Orient sign so homogeneous denominator w > 0 at calibration points
    w_vals = h_mat[2, 0] * src_px[:, 0] + h_mat[2, 1] * src_px[:, 1] + h_mat[2, 2]
    if np.all(w_vals < -1e-9):
        h_mat = -h_mat
        w_vals = -w_vals
    if np.any(w_vals <= 1e-9):
        raise CalibrationError(
            "Degenerate perspective homography: calibration polygon is self-intersecting "
            "or crosses the perspective horizon (check corner ordering)."
        )

    if abs(float(h_mat[2, 2])) > 1e-12:
        h_mat = h_mat / float(h_mat[2, 2])
    else:
        norm_h = float(np.linalg.norm(h_mat))
        if norm_h <= 1e-15:
            raise CalibrationError("Estimated homography matrix is zero.")
        h_mat = h_mat / norm_h

    det_h = float(np.linalg.det(h_mat))
    if not math.isfinite(det_h) or abs(det_h) <= 1e-18:
        raise CalibrationError("Estimated homography matrix is singular.")
    return h_mat


def _expand_shape_corners_px(shape: Mapping[str, Any]) -> Optional[np.ndarray]:
    shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
    raw_pts = shape.get("points")
    if not isinstance(raw_pts, Sequence):
        return None
    pts: List[Tuple[float, float]] = []
    for pt in raw_pts:
        if isinstance(pt, Sequence) and len(pt) >= 2:
            try:
                pts.append((float(pt[0]), float(pt[1])))
            except (TypeError, ValueError):
                return None
    if shape_type == "rectangle" and len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        left, right = min(x1, x2), max(x1, x2)
        top, bottom = min(y1, y2), max(y1, y2)
        return np.array(
            [[left, top], [right, top], [right, bottom], [left, bottom]],
            dtype=np.float64,
        )
    if len(pts) >= 4:
        # Drop duplicate closing vertex if polygon repeats first vertex at end
        if (
            len(pts) == 5
            and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-6
        ):
            pts = pts[:4]
        return np.asarray(pts, dtype=np.float64)
    return None


def _undistort_xy_with_intrinsics(
    xs: np.ndarray,
    ys: np.ndarray,
    camera_matrix: Sequence[Sequence[float]],
    dist_coeffs: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy iterative Brown-Conrady lens undistortion into ideal pinhole pixels."""
    d = list(dist_coeffs) + [0.0] * max(0, 5 - len(dist_coeffs))
    k1, k2, p1, p2, k3 = (float(d[i]) for i in range(5))
    if max(abs(k1), abs(k2), abs(p1), abs(p2), abs(k3)) <= 1e-12:
        return xs, ys
    K = np.asarray(camera_matrix, dtype=np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if abs(fx) <= 1e-9 or abs(fy) <= 1e-9:
        return xs, ys
    xd = (xs - cx) / fx
    yd = (ys - cy) / fy
    xu = xd.copy()
    yu = yd.copy()
    for _ in range(10):
        r2 = np.clip(xu * xu + yu * yu, 0.0, 25.0)
        rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu)
        dy = p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu
        safe_rad = np.where(np.abs(rad) > 1e-6, rad, 1.0)
        next_xu = (xd - dx) / safe_rad
        next_yu = (yd - dy) / safe_rad
        valid = (
            np.isfinite(next_xu)
            & np.isfinite(next_yu)
            & (np.abs(next_xu) <= 10.0)
            & (np.abs(next_yu) <= 10.0)
        )
        xu = np.where(valid, next_xu, xu)
        yu = np.where(valid, next_yu, yu)
    return xu * fx + cx, yu * fy + cy


def _distort_xy_with_intrinsics(
    xs: np.ndarray,
    ys: np.ndarray,
    camera_matrix: Sequence[Sequence[float]],
    dist_coeffs: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Forward Brown-Conrady distortion mapping ideal pinhole pixels to distorted pixels."""
    d = list(dist_coeffs) + [0.0] * max(0, 5 - len(dist_coeffs))
    k1, k2, p1, p2, k3 = (float(d[i]) for i in range(5))
    if max(abs(k1), abs(k2), abs(p1), abs(p2), abs(k3)) <= 1e-12:
        return xs, ys
    K = np.asarray(camera_matrix, dtype=np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if abs(fx) <= 1e-9 or abs(fy) <= 1e-9:
        return xs, ys
    xu = (xs - cx) / fx
    yu = (ys - cy) / fy
    r2 = xu * xu + yu * yu
    rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = xu * rad + 2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu)
    yd = yu * rad + p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu
    return xd * fx + cx, yd * fy + cy


@dataclass(frozen=True)
class PlanarCalibration:
    """Immutable planar spatial calibration model (uniform or perspective homography)."""

    mode: str
    homography: Tuple[
        Tuple[float, float, float],
        Tuple[float, float, float],
        Tuple[float, float, float],
    ]
    px_per_cm_nominal: float
    unit: str = "cm"
    reprojection_rmse_cm: Optional[float] = None
    source: Optional[str] = None
    camera_matrix: Optional[
        Tuple[
            Tuple[float, float, float],
            Tuple[float, float, float],
            Tuple[float, float, float],
        ]
    ] = None
    dist_coeffs: Optional[Tuple[float, ...]] = None

    def with_lens_distortion(
        self,
        camera_matrix: Sequence[Sequence[float]],
        dist_coeffs: Sequence[float],
    ) -> "PlanarCalibration":
        """Return a copy with optional Brown-Conrady radial/tangential lens undistortion."""
        k_arr = np.asarray(camera_matrix, dtype=np.float64)
        if k_arr.shape != (3, 3) or not np.all(np.isfinite(k_arr)):
            raise CalibrationError("camera_matrix must be a finite 3x3 array.")
        d_arr = np.asarray(dist_coeffs, dtype=np.float64).ravel()
        if d_arr.size == 0 or not np.all(np.isfinite(d_arr)):
            raise CalibrationError(
                "dist_coeffs must be a non-empty finite 1-D sequence."
            )
        k_tup = (
            (float(k_arr[0, 0]), float(k_arr[0, 1]), float(k_arr[0, 2])),
            (float(k_arr[1, 0]), float(k_arr[1, 1]), float(k_arr[1, 2])),
            (float(k_arr[2, 0]), float(k_arr[2, 1]), float(k_arr[2, 2])),
        )
        return PlanarCalibration(
            mode=self.mode,
            homography=self.homography,
            px_per_cm_nominal=self.px_per_cm_nominal,
            unit=self.unit,
            reprojection_rmse_cm=self.reprojection_rmse_cm,
            source=self.source,
            camera_matrix=k_tup,
            dist_coeffs=tuple(float(v) for v in d_arr.tolist()),
        )

    @property
    def has_lens_distortion(self) -> bool:
        return (
            self.camera_matrix is not None
            and self.dist_coeffs is not None
            and any(abs(float(v)) > 1e-12 for v in self.dist_coeffs)
        )

    def _undistort_xy(
        self, xs: np.ndarray, ys: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Pure-NumPy iterative Brown-Conrady lens undistortion into ideal pinhole pixels."""
        if self.camera_matrix is None or self.dist_coeffs is None:
            return xs, ys
        return _undistort_xy_with_intrinsics(
            xs, ys, self.camera_matrix, self.dist_coeffs
        )

    def _distort_xy(
        self, xs: np.ndarray, ys: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply forward Brown-Conrady lens distortion from ideal pixels to camera pixels."""
        if self.camera_matrix is None or self.dist_coeffs is None:
            return xs, ys
        return _distort_xy_with_intrinsics(xs, ys, self.camera_matrix, self.dist_coeffs)

    @classmethod
    def from_px_per_cm(
        cls,
        px_per_cm: float,
        *,
        unit: str = "cm",
        source: Optional[str] = None,
    ) -> "PlanarCalibration":
        val = float(px_per_cm)
        if not math.isfinite(val) or val <= 0.0:
            raise CalibrationError(
                f"px_per_cm must be a positive finite number, got {px_per_cm!r}."
            )
        inv = 1.0 / val
        return cls(
            mode="uniform",
            homography=(
                (inv, 0.0, 0.0),
                (0.0, inv, 0.0),
                (0.0, 0.0, 1.0),
            ),
            px_per_cm_nominal=val,
            unit=str(unit or "cm"),
            reprojection_rmse_cm=0.0,
            source=source,
        )

    @classmethod
    def from_ruler_points(
        cls,
        p1_px: Sequence[float],
        p2_px: Sequence[float],
        length_cm: float,
        *,
        unit: str = "cm",
        source: Optional[str] = None,
        camera_matrix: Optional[Sequence[Sequence[float]]] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> "PlanarCalibration":
        """Build a uniform planar calibration from two pixel endpoints and known length."""
        if len(p1_px) < 2 or len(p2_px) < 2:
            raise CalibrationError("Ruler calibration requires two 2D pixel points.")
        length = float(length_cm)
        if not math.isfinite(length) or length <= 0.0:
            raise CalibrationError(
                f"Ruler physical length must be positive and finite, got {length_cm!r}."
            )
        x1, y1 = float(p1_px[0]), float(p1_px[1])
        x2, y2 = float(p2_px[0]), float(p2_px[1])
        if camera_matrix is not None and dist_coeffs is not None:
            ux, uy = _undistort_xy_with_intrinsics(
                np.asarray([x1, x2], dtype=np.float64),
                np.asarray([y1, y2], dtype=np.float64),
                camera_matrix,
                dist_coeffs,
            )
            x1, x2 = float(ux[0]), float(ux[1])
            y1, y2 = float(uy[0]), float(uy[1])
        dist_px = math.hypot(x2 - x1, y2 - y1)
        if not math.isfinite(dist_px) or dist_px <= 1e-9:
            raise CalibrationError(
                "Ruler endpoints are identical; select two distinct points."
            )
        cal = cls.from_px_per_cm(dist_px / length, unit=unit, source=source)
        if camera_matrix is not None and dist_coeffs is not None:
            cal = cal.with_lens_distortion(camera_matrix, dist_coeffs)
        return cal

    @classmethod
    def from_homography(
        cls,
        matrix: Sequence[Sequence[float]],
        *,
        reference_point_px: Tuple[float, float] = (0.0, 0.0),
        unit: str = "cm",
        reprojection_rmse_cm: Optional[float] = None,
        source: Optional[str] = None,
    ) -> "PlanarCalibration":
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
            raise CalibrationError("Homography matrix must be a finite 3x3 array.")
        det_h = float(np.linalg.det(arr))
        if not math.isfinite(det_h) or abs(det_h) <= 1e-18:
            raise CalibrationError("Homography matrix must be non-singular.")
        rx, ry = float(reference_point_px[0]), float(reference_point_px[1])
        w_ref = float(arr[2, 0] * rx + arr[2, 1] * ry + arr[2, 2])
        if abs(w_ref) <= 1e-12:
            w_ref = float(arr[2, 2]) if abs(float(arr[2, 2])) > 1e-12 else 1.0
        if w_ref < 0.0:
            arr = -arr
            det_h = float(np.linalg.det(arr))
            w_ref = -w_ref
        jac_det = abs(det_h) / (abs(w_ref) ** 3)
        px_per_cm_eff = (1.0 / math.sqrt(jac_det)) if jac_det > 1e-24 else 1.0
        is_uniform = (
            abs(arr[0, 1]) <= 1e-12
            and abs(arr[1, 0]) <= 1e-12
            and abs(arr[2, 0]) <= 1e-12
            and abs(arr[2, 1]) <= 1e-12
            and abs(arr[0, 2]) <= 1e-12
            and abs(arr[1, 2]) <= 1e-12
            and arr[2, 2] > 1e-12
            and arr[0, 0] > 0.0
            and arr[1, 1] > 0.0
            and abs(arr[0, 0] - arr[1, 1]) <= 1e-12 * max(1.0, abs(arr[0, 0]))
        )
        tup = (
            (float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2])),
            (float(arr[1, 0]), float(arr[1, 1]), float(arr[1, 2])),
            (float(arr[2, 0]), float(arr[2, 1]), float(arr[2, 2])),
        )
        return cls(
            mode="uniform" if is_uniform else "homography",
            homography=tup,
            px_per_cm_nominal=px_per_cm_eff,
            unit=str(unit or "cm"),
            reprojection_rmse_cm=reprojection_rmse_cm,
            source=source,
        )

    @classmethod
    def from_correspondences(
        cls,
        src_points_px: Sequence[Sequence[float]],
        dst_points_cm: Sequence[Sequence[float]],
        *,
        unit: str = "cm",
        source: Optional[str] = None,
        camera_matrix: Optional[Sequence[Sequence[float]]] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> "PlanarCalibration":
        src = np.asarray(src_points_px, dtype=np.float64)
        dst = np.asarray(dst_points_cm, dtype=np.float64)
        fit_src = src
        if camera_matrix is not None and dist_coeffs is not None:
            ux, uy = _undistort_xy_with_intrinsics(
                src[:, 0], src[:, 1], camera_matrix, dist_coeffs
            )
            fit_src = np.column_stack([ux, uy])
        h_mat = _estimate_dlt_homography(fit_src, dst)
        ref_px = (float(np.mean(fit_src[:, 0])), float(np.mean(fit_src[:, 1])))
        prelim = cls.from_homography(
            h_mat,
            reference_point_px=ref_px,
            unit=unit,
            source=source,
        )
        if camera_matrix is not None and dist_coeffs is not None:
            prelim = prelim.with_lens_distortion(camera_matrix, dist_coeffs)
        proj_x, proj_y = prelim.project_points(src[:, 0], src[:, 1])
        err = np.hypot(proj_x - dst[:, 0], proj_y - dst[:, 1])
        rmse = float(np.sqrt(np.mean(err * err)))
        return cls(
            mode="homography",
            homography=prelim.homography,
            px_per_cm_nominal=prelim.px_per_cm_nominal,
            unit=prelim.unit,
            reprojection_rmse_cm=rmse,
            source=source,
            camera_matrix=prelim.camera_matrix,
            dist_coeffs=prelim.dist_coeffs,
        )

    @classmethod
    def from_rectangle_corners(
        cls,
        src_points_px: Sequence[Sequence[float]],
        width_cm: float,
        height_cm: float,
        *,
        origin_cm: Tuple[float, float] = (0.0, 0.0),
        unit: str = "cm",
        source: Optional[str] = None,
        camera_matrix: Optional[Sequence[Sequence[float]]] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> "PlanarCalibration":
        w_cm = float(width_cm)
        h_cm = float(height_cm)
        if (
            not math.isfinite(w_cm)
            or w_cm <= 0.0
            or not math.isfinite(h_cm)
            or h_cm <= 0.0
        ):
            raise CalibrationError(
                f"Rectangle physical dimensions must be positive finite numbers, got width_cm={width_cm!r}, height_cm={height_cm!r}."
            )
        src = np.asarray(src_points_px, dtype=np.float64)
        if src.shape != (4, 2):
            raise CalibrationError(
                "Rectangle corner calibration requires exactly 4 corner points in [TL, TR, BR, BL] order."
            )
        ox, oy = float(origin_cm[0]), float(origin_cm[1])
        dst = np.array(
            [
                [ox, oy],
                [ox + w_cm, oy],
                [ox + w_cm, oy + h_cm],
                [ox, oy + h_cm],
            ],
            dtype=np.float64,
        )
        return cls.from_correspondences(
            src,
            dst,
            unit=unit,
            source=source,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
        )

    @classmethod
    def from_circle_diameter(
        cls,
        center_px: Sequence[float],
        radius_px: float,
        diameter_cm: float,
        *,
        origin_at_center: bool = True,
        unit: str = "cm",
        source: Optional[str] = None,
        camera_matrix: Optional[Sequence[Sequence[float]]] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> "PlanarCalibration":
        """Calibrate a circular arena (e.g., Morris Water Maze, Barnes Maze) from center, radius, and diameter."""
        if len(center_px) < 2:
            raise CalibrationError("center_px must have 2 coordinates (cx, cy).")
        cx, cy = float(center_px[0]), float(center_px[1])
        r_px = float(radius_px)
        d_cm = float(diameter_cm)
        if not (
            math.isfinite(cx)
            and math.isfinite(cy)
            and math.isfinite(r_px)
            and r_px > 1e-6
            and math.isfinite(d_cm)
            and d_cm > 1e-6
        ):
            raise CalibrationError(
                f"Invalid circle calibration parameters: center={center_px!r}, radius_px={radius_px!r}, diameter_cm={diameter_cm!r}."
            )
        r_cm = 0.5 * d_cm
        # 4 cardinal rim correspondences (E, N, W, S) -> exact orthographic/centered homography
        src = np.array(
            [
                [cx + r_px, cy],
                [cx, cy - r_px],
                [cx - r_px, cy],
                [cx, cy + r_px],
            ],
            dtype=np.float64,
        )
        ox, oy = (0.0, 0.0) if origin_at_center else (r_cm, r_cm)
        dst = np.array(
            [
                [ox + r_cm, oy],
                [ox, oy - r_cm],
                [ox - r_cm, oy],
                [ox, oy + r_cm],
            ],
            dtype=np.float64,
        )
        return cls.from_correspondences(
            src,
            dst,
            unit=unit,
            source=source,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
        )

    @classmethod
    def from_circle_rim_points(
        cls,
        rim_points_px: Sequence[Sequence[float]],
        diameter_cm: float,
        *,
        origin_at_center: bool = True,
        unit: str = "cm",
        source: Optional[str] = None,
        camera_matrix: Optional[Sequence[Sequence[float]]] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> "PlanarCalibration":
        """Fit a circle (algebraic Kasa least squares) to ``>= 3`` rim points and calibrate by physical diameter."""
        pts = np.asarray(rim_points_px, dtype=np.float64)
        if (
            pts.ndim != 2
            or pts.shape[1] != 2
            or len(pts) < 3
            or not np.all(np.isfinite(pts))
        ):
            raise CalibrationError(
                "Circle rim calibration requires an (N, 2) finite array with at least 3 rim points."
            )
        xs = pts[:, 0]
        ys = pts[:, 1]
        if camera_matrix is not None and dist_coeffs is not None:
            xs, ys = _undistort_xy_with_intrinsics(xs, ys, camera_matrix, dist_coeffs)
        # Solve 2*cx*x + 2*cy*y + c = x^2 + y^2 in undistorted pinhole coordinates
        a_mat = np.column_stack(
            [2.0 * xs, 2.0 * ys, np.ones(len(pts), dtype=np.float64)]
        )
        rhs = xs * xs + ys * ys
        svals = np.linalg.svd(a_mat - np.mean(a_mat, axis=0), compute_uv=False)
        if len(svals) < 2 or float(svals[1]) <= 1e-9 * max(1.0, float(svals[0])):
            raise CalibrationError(
                "Circle rim points are collinear or degenerate; choose >=3 non-collinear points around the arena rim."
            )
        sol, *_ = np.linalg.lstsq(a_mat, rhs, rcond=None)
        cx, cy, c_val = float(sol[0]), float(sol[1]), float(sol[2])
        r2 = cx * cx + cy * cy + c_val
        if not math.isfinite(r2) or r2 <= 1e-9:
            raise CalibrationError(
                "Fitted circle radius is non-positive or degenerate."
            )
        # Already undistorted above: construct ideal homography first, then attach lens intrinsics
        # so cardinal rim points are not double-undistorted by from_correspondences().
        cal = cls.from_circle_diameter(
            (cx, cy),
            math.sqrt(r2),
            diameter_cm,
            origin_at_center=origin_at_center,
            unit=unit,
            source=source,
        )
        if camera_matrix is not None and dist_coeffs is not None:
            cal = cal.with_lens_distortion(camera_matrix, dist_coeffs)
        return cal

    @classmethod
    def load(
        cls,
        spec: Path | str | Mapping[str, Any],
    ) -> "PlanarCalibration":
        """Load calibration from a dict, calibration JSON file, or LabelMe/Zone JSON file."""
        source_label: Optional[str] = None
        if isinstance(spec, (str, Path)):
            p = Path(spec).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Calibration file not found: {p}")
            source_label = str(p)
            data = json.loads(p.read_text(encoding="utf-8"))
        elif isinstance(spec, Mapping):
            data = dict(spec)
            source_label = str(data.get("source") or "") or None
        else:
            raise CalibrationError(
                f"Unsupported calibration specification type: {type(spec).__name__}"
            )

        if not isinstance(data, Mapping):
            raise CalibrationError("Calibration JSON payload must be an object.")

        unit = str(data.get("unit") or "cm")

        if data.get("homography") is not None:
            ref_pt = data.get("reference_point_px")
            if ref_pt is None:
                raw_src = data.get("src_points_px") or data.get("image_points_px")
                if isinstance(raw_src, Sequence) and len(raw_src) >= 1:
                    try:
                        src_arr = np.asarray(raw_src, dtype=np.float64)
                        if src_arr.ndim == 2 and src_arr.shape[1] >= 2:
                            ref_pt = (
                                float(np.mean(src_arr[:, 0])),
                                float(np.mean(src_arr[:, 1])),
                            )
                    except (TypeError, ValueError):
                        ref_pt = None
            ref_pt = ref_pt or (0.0, 0.0)
            ref_tuple = (
                (float(ref_pt[0]), float(ref_pt[1]))
                if isinstance(ref_pt, Sequence) and len(ref_pt) >= 2
                else (0.0, 0.0)
            )
            cal = cls.from_homography(
                data["homography"],
                reference_point_px=ref_tuple,
                unit=unit,
                reprojection_rmse_cm=(
                    float(data["reprojection_rmse_cm"])
                    if data.get("reprojection_rmse_cm") is not None
                    else None
                ),
                source=source_label,
            )
            if (
                str(data.get("mode") or "").lower() == "homography"
                and cal.mode != "homography"
            ):
                return (
                    cls(
                        mode="homography",
                        homography=cal.homography,
                        px_per_cm_nominal=cal.px_per_cm_nominal,
                        unit=cal.unit,
                        reprojection_rmse_cm=cal.reprojection_rmse_cm,
                        source=source_label,
                    ).with_lens_distortion(data["camera_matrix"], data["dist_coeffs"])
                    if (
                        data.get("camera_matrix") is not None
                        and data.get("dist_coeffs") is not None
                    )
                    else cls(
                        mode="homography",
                        homography=cal.homography,
                        px_per_cm_nominal=cal.px_per_cm_nominal,
                        unit=cal.unit,
                        reprojection_rmse_cm=cal.reprojection_rmse_cm,
                        source=source_label,
                    )
                )
            if (
                data.get("camera_matrix") is not None
                and data.get("dist_coeffs") is not None
            ):
                cal = cal.with_lens_distortion(
                    data["camera_matrix"], data["dist_coeffs"]
                )
            return cal

        src_pts = data.get("src_points_px") or data.get("image_points_px")
        dst_pts = data.get("dst_points_cm") or data.get("world_points_cm")
        cam_mat = data.get("camera_matrix")
        dist_c = data.get("dist_coeffs")
        if src_pts is not None and dst_pts is not None:
            return cls.from_correspondences(
                src_pts,
                dst_pts,
                unit=unit,
                source=source_label,
                camera_matrix=cam_mat,
                dist_coeffs=dist_c,
            )

        width_cm = data.get("width_cm") or data.get("arena_width_cm")
        height_cm = data.get("height_cm") or data.get("arena_height_cm")
        if src_pts is not None and width_cm is not None and height_cm is not None:
            return cls.from_rectangle_corners(
                src_pts,
                float(width_cm),
                float(height_cm),
                unit=unit,
                source=source_label,
                camera_matrix=cam_mat,
                dist_coeffs=dist_c,
            )

        if data.get("px_per_cm") is not None:
            cal = cls.from_px_per_cm(
                float(data["px_per_cm"]), unit=unit, source=source_label
            )
            if cam_mat is not None and dist_c is not None:
                cal = cal.with_lens_distortion(cam_mat, dist_c)
            return cal

        diameter_cm = data.get("diameter_cm") or data.get("arena_diameter_cm")
        if diameter_cm is not None:
            rim_pts = data.get("circle_rim_points_px") or data.get("rim_points_px")
            if rim_pts is not None:
                return cls.from_circle_rim_points(
                    rim_pts,
                    float(diameter_cm),
                    origin_at_center=bool(data.get("origin_at_center", True)),
                    unit=unit,
                    source=source_label,
                    camera_matrix=cam_mat,
                    dist_coeffs=dist_c,
                )
            c_center = data.get("circle_center_px")
            c_radius = data.get("circle_radius_px")
            if c_center is not None and c_radius is not None:
                return cls.from_circle_diameter(
                    c_center,
                    float(c_radius),
                    float(diameter_cm),
                    origin_at_center=bool(data.get("origin_at_center", True)),
                    unit=unit,
                    source=source_label,
                    camera_matrix=cam_mat,
                    dist_coeffs=dist_c,
                )

        # Support LabelMe / Annolid Zone JSON files containing calibrated shapes
        shapes = data.get("shapes")
        if isinstance(shapes, Sequence):
            for shp in shapes:
                if not isinstance(shp, Mapping):
                    continue
                flags = (
                    shp.get("flags") if isinstance(shp.get("flags"), Mapping) else {}
                )
                shp_dst = flags.get("world_points_cm") or flags.get("dst_points_cm")
                corners = _expand_shape_corners_px(shp)
                if corners is not None and shp_dst is not None:
                    return cls.from_correspondences(
                        corners, shp_dst, unit=unit, source=source_label
                    )
                w_flag = (
                    flags.get("width_cm")
                    or flags.get("arena_width_cm")
                    or shp.get("width_cm")
                )
                h_flag = (
                    flags.get("height_cm")
                    or flags.get("arena_height_cm")
                    or shp.get("height_cm")
                )
                if (
                    corners is not None
                    and len(corners) == 4
                    and w_flag is not None
                    and h_flag is not None
                ):
                    return cls.from_rectangle_corners(
                        corners,
                        float(w_flag),
                        float(h_flag),
                        unit=unit,
                        source=source_label,
                    )
                ppc_flag = flags.get("px_per_cm") or shp.get("px_per_cm")
                if ppc_flag is not None:
                    return cls.from_px_per_cm(
                        float(ppc_flag), unit=unit, source=source_label
                    )
                d_flag = (
                    flags.get("diameter_cm")
                    or flags.get("arena_diameter_cm")
                    or shp.get("diameter_cm")
                )
                r_flag = flags.get("radius_cm") or shp.get("radius_cm")
                eff_d = (
                    float(d_flag)
                    if d_flag is not None
                    else (2.0 * float(r_flag) if r_flag is not None else None)
                )
                if eff_d is not None:
                    raw_pts = shp.get("points") or []
                    if (
                        str(shp.get("shape_type") or "").strip().lower() == "circle"
                        and isinstance(raw_pts, Sequence)
                        and len(raw_pts) >= 2
                    ):
                        c0 = (float(raw_pts[0][0]), float(raw_pts[0][1]))
                        c1 = (float(raw_pts[1][0]), float(raw_pts[1][1]))
                        return cls.from_circle_diameter(
                            c0,
                            math.hypot(c1[0] - c0[0], c1[1] - c0[1]),
                            eff_d,
                            unit=unit,
                            source=source_label,
                        )
                    if isinstance(raw_pts, Sequence) and len(raw_pts) >= 3:
                        return cls.from_circle_rim_points(
                            raw_pts, eff_d, unit=unit, source=source_label
                        )

        raise CalibrationError(
            "Calibration JSON must define 'homography', ('src_points_px' + 'dst_points_cm'), "
            "('src_points_px' + 'width_cm' + 'height_cm'), 'px_per_cm', or a LabelMe shape "
            "with physical dimensions in 'flags'."
        )

    def project_points(
        self, x_px: Sequence[float] | np.ndarray, y_px: Sequence[float] | np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project pixel coordinates ``(x_px, y_px)`` into physical world coordinates ``(X_cm, Y_cm)``."""
        xs = np.asarray(x_px, dtype=np.float64)
        ys = np.asarray(y_px, dtype=np.float64)
        if xs.shape != ys.shape:
            raise CalibrationError("x_px and y_px must have matching shapes.")
        if xs.size == 0:
            return xs.copy(), ys.copy()
        xs, ys = self._undistort_xy(xs, ys)
        if self.mode == "uniform":
            inv = 1.0 / self.px_per_cm_nominal
            return xs * inv, ys * inv

        h = np.asarray(self.homography, dtype=np.float64)
        u = h[0, 0] * xs + h[0, 1] * ys + h[0, 2]
        v = h[1, 0] * xs + h[1, 1] * ys + h[1, 2]
        w = h[2, 0] * xs + h[2, 1] * ys + h[2, 2]
        finite_mask = np.isfinite(xs) & np.isfinite(ys)
        if np.any(finite_mask & (np.abs(w) <= 1e-9)):
            raise CalibrationError(
                "Trajectory point lies on the perspective horizon (homogeneous w == 0)."
            )
        safe_w = np.where(np.abs(w) > 1e-9, w, np.nan)
        return u / safe_w, v / safe_w

    def pixel_to_world(self, x_px: float, y_px: float) -> Tuple[float, float]:
        """Project a single pixel coordinate ``(x_px, y_px)`` into ``(X_cm, Y_cm)``."""
        wx, wy = self.project_points([float(x_px)], [float(y_px)])
        return float(wx[0]), float(wy[0])

    def unproject_points(
        self, x_cm: Sequence[float] | np.ndarray, y_cm: Sequence[float] | np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project physical world coordinates ``(X_cm, Y_cm)`` back to pixel ``(x_px, y_px)``."""
        xs = np.asarray(x_cm, dtype=np.float64)
        ys = np.asarray(y_cm, dtype=np.float64)
        if xs.shape != ys.shape:
            raise CalibrationError("x_cm and y_cm must have matching shapes.")
        if xs.size == 0:
            return xs.copy(), ys.copy()
        if self.mode == "uniform":
            px_ideal = xs * self.px_per_cm_nominal
            py_ideal = ys * self.px_per_cm_nominal
        else:
            h_inv = np.linalg.inv(np.asarray(self.homography, dtype=np.float64))
            u = h_inv[0, 0] * xs + h_inv[0, 1] * ys + h_inv[0, 2]
            v = h_inv[1, 0] * xs + h_inv[1, 1] * ys + h_inv[1, 2]
            w = h_inv[2, 0] * xs + h_inv[2, 1] * ys + h_inv[2, 2]
            safe_w = np.where(np.abs(w) > 1e-9, w, np.nan)
            px_ideal = u / safe_w
            py_ideal = v / safe_w
        return self._distort_xy(px_ideal, py_ideal)

    def transform_areas(
        self,
        x_px: Sequence[float] | np.ndarray,
        y_px: Sequence[float] | np.ndarray,
        area_px: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Convert pixel areas ``area_px`` at ``(x_px, y_px)`` to physical ``cm^2`` via local Jacobian determinant."""
        areas = np.asarray(area_px, dtype=np.float64)
        if areas.size == 0:
            return areas.copy()
        xs = np.asarray(x_px, dtype=np.float64)
        ys = np.asarray(y_px, dtype=np.float64)
        if self.has_lens_distortion:
            eps = 1e-3
            x_px_p, y_px_p = self.project_points(xs + eps, ys)
            x_px_m, y_px_m = self.project_points(xs - eps, ys)
            x_py_p, y_py_p = self.project_points(xs, ys + eps)
            x_py_m, y_py_m = self.project_points(xs, ys - eps)
            dX_dx = (x_px_p - x_px_m) / (2.0 * eps)
            dY_dx = (y_px_p - y_px_m) / (2.0 * eps)
            dX_dy = (x_py_p - x_py_m) / (2.0 * eps)
            dY_dy = (y_py_p - y_py_m) / (2.0 * eps)
            jac_det = np.abs(dX_dx * dY_dy - dX_dy * dY_dx)
            return areas * jac_det
        if self.mode == "uniform":
            return areas / (self.px_per_cm_nominal * self.px_per_cm_nominal)

        h = np.asarray(self.homography, dtype=np.float64)
        det_h = abs(float(np.linalg.det(h)))
        w = h[2, 0] * xs + h[2, 1] * ys + h[2, 2]
        safe_w3 = np.where(np.abs(w) > 1e-9, np.abs(w) ** 3, np.nan)
        jac_det = det_h / safe_w3
        return areas * jac_det

    def summary_label(self) -> str:
        if self.mode == "homography":
            rmse_txt = (
                f", rmse={self.reprojection_rmse_cm:.3f} {self.unit}"
                if self.reprojection_rmse_cm is not None
                else ""
            )
            return f"perspective homography (~{self.px_per_cm_nominal:.2f} px/{self.unit}{rmse_txt})"
        return f"{self.px_per_cm_nominal:.2f} px/{self.unit}"

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "mode": self.mode,
            "unit": self.unit,
            "px_per_cm_nominal": round(float(self.px_per_cm_nominal), 6),
            "homography": [
                [round(float(v), 10) for v in row] for row in self.homography
            ],
            "reprojection_rmse_cm": (
                round(float(self.reprojection_rmse_cm), 6)
                if self.reprojection_rmse_cm is not None
                else None
            ),
            "source": self.source,
        }
        if self.camera_matrix is not None and self.dist_coeffs is not None:
            payload["camera_matrix"] = [
                [round(float(v), 8) for v in row] for row in self.camera_matrix
            ]
            payload["dist_coeffs"] = [round(float(v), 8) for v in self.dist_coeffs]
        return payload

    def save(self, path: Path | str) -> Path:
        """Persist this planar calibration atomically to JSON."""
        dst = Path(path).expanduser().resolve()
        atomic_write_json(dst, self.to_dict())
        return dst


def resolve_planar_calibration(
    *,
    calibration: PlanarCalibration | Path | str | Mapping[str, Any] | None = None,
    px_per_cm: Optional[float] = None,
) -> Optional[PlanarCalibration]:
    """Resolve optional homography/JSON calibration or fallback scalar ``px_per_cm``."""
    if isinstance(calibration, PlanarCalibration):
        return calibration
    if calibration is not None and str(calibration).strip() != "":
        return PlanarCalibration.load(calibration)
    if px_per_cm is not None:
        return PlanarCalibration.from_px_per_cm(float(px_per_cm))
    return None
