"""Multi-camera calibration (Anipose ``calibration.toml``), epipolar geometry & 3D pose triangulation.

Pure Python + NumPy core (with optional OpenCV undistortion / checkerboard corner
calibration imported lazily) supporting 2-6 synchronized cameras:

- Reads and writes Anipose-compatible ``calibration.toml`` files (intrinsics ``matrix``,
  ``distortions``, Rodrigues ``rotation``, ``translation``, and image ``size``).
- Computes exact pairwise fundamental matrices $F_{ab}$ and projects a 2D keypoint from
  Camera A onto a clipped epipolar line segment in Camera B for epipolar-guided multi-view
  annotation and cross-camera identity verification.
- Performs DLT and RANSAC robust multi-view 3D triangulation with per-view reprojection
  outlier rejection, optional gap-aware temporal smoothing, and calibrated 3D pose kinematics
  (3D speed, vertical rearing height $z$, 3D head pitch/yaw, and 3D inter-animal distance).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

import numpy as np

from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "MultiCamCalibrationError",
    "CameraCalibration",
    "MultiCameraCalibration",
    "TriangulatedPoint3D",
    "load_anipose_calibration_toml",
    "save_anipose_calibration_toml",
    "rodrigues_to_matrix",
    "matrix_to_rodrigues",
    "compute_fundamental_matrix",
    "project_epipolar_line",
    "epipolar_distance_px",
    "triangulate_point_dlt",
    "triangulate_point_ransac",
    "triangulate_multiview_poses",
    "compute_3d_pose_kinematics",
    "triangulated_poses_to_threejs_skeleton_json",
    "calibrate_camera_from_checkerboard_observations",
    "detect_checkerboard_or_charuco_corners",
    "calibrate_multicam_stereo_rig",
    "write_3d_triangulation_bundle",
]


class MultiCamCalibrationError(ValueError):
    """Raised when multi-camera calibration or triangulation inputs are invalid."""


def rodrigues_to_matrix(rvec: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert a 3-element Rodrigues rotation vector to a 3x3 rotation matrix."""
    v = np.asarray(rvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta <= 1e-12:
        return np.eye(3, dtype=np.float64)
    k = v / theta
    K = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=np.float64,
    )
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(theta) * K
        + (1.0 - math.cos(theta)) * (K @ K)
    )


def matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 orthonormal rotation matrix to a 3-element Rodrigues vector."""
    R_arr = np.asarray(R, dtype=np.float64).reshape(3, 3)
    cos_t = float(np.clip(0.5 * (np.trace(R_arr) - 1.0), -1.0, 1.0))
    theta = math.acos(cos_t)
    if theta <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    if abs(theta - math.pi) <= 1e-6:
        diag = np.maximum(0.0, 0.5 * (np.diag(R_arr) + 1.0))
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        if idx == 0:
            axis[1] = math.copysign(axis[1], R_arr[0, 1])
            axis[2] = math.copysign(axis[2], R_arr[0, 2])
        elif idx == 1:
            axis[0] = math.copysign(axis[0], R_arr[1, 0])
            axis[2] = math.copysign(axis[2], R_arr[1, 2])
        else:
            axis[0] = math.copysign(axis[0], R_arr[2, 0])
            axis[1] = math.copysign(axis[1], R_arr[2, 1])
        norm = float(np.linalg.norm(axis))
        return (axis / max(1e-12, norm)) * theta
    denom = 2.0 * math.sin(theta)
    axis = np.array(
        [
            (R_arr[2, 1] - R_arr[1, 2]) / denom,
            (R_arr[0, 2] - R_arr[2, 0]) / denom,
            (R_arr[1, 0] - R_arr[0, 1]) / denom,
        ],
        dtype=np.float64,
    )
    return axis * theta


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class CameraCalibration:
    """Intrinsic and extrinsic parameters for one calibrated camera view."""

    name: str
    matrix: np.ndarray  # (3, 3) K
    distortions: np.ndarray  # (5,) or (4..14,)
    rotation: np.ndarray  # (3,) Rodrigues rvec
    translation: np.ndarray  # (3,) tvec (world -> camera)
    size: Tuple[int, int]  # (width, height)

    @property
    def R(self) -> np.ndarray:
        return rodrigues_to_matrix(self.rotation)

    @property
    def t(self) -> np.ndarray:
        return np.asarray(self.translation, dtype=np.float64).reshape(3)

    @property
    def projection_matrix(self) -> np.ndarray:
        """3x4 pinhole projection matrix ``P = K [R | t]``."""
        Rt = np.hstack([self.R, self.t.reshape(3, 1)])
        return np.asarray(self.matrix, dtype=np.float64) @ Rt

    @property
    def camera_center(self) -> np.ndarray:
        """Camera optical center in world coordinates ``C = -R^T t``."""
        return -(self.R.T @ self.t)

    def project_point(
        self, point_3d: Sequence[float] | np.ndarray
    ) -> Tuple[float, float]:
        """Project a 3D world point into 2D pinhole pixel coordinates.

        Enforces pinhole cheirality: points on or behind the camera plane
        (``proj[2] <= 1e-9``) return ``(nan, nan)``.
        """
        X = np.asarray(point_3d, dtype=np.float64).reshape(3)
        Xh = np.array([X[0], X[1], X[2], 1.0], dtype=np.float64)
        proj = self.projection_matrix @ Xh
        if not math.isfinite(float(proj[2])) or float(proj[2]) <= 1e-9:
            return float("nan"), float("nan")
        return float(proj[0] / proj[2]), float(proj[1] / proj[2])

    def undistort_point(self, pt_xy: Sequence[float]) -> Tuple[float, float]:
        """Undistort a single 2D pixel coordinate back into ideal pinhole pixel coords."""
        x, y = float(pt_xy[0]), float(pt_xy[1])
        dist = np.asarray(self.distortions, dtype=np.float64).ravel()
        if dist.size == 0 or float(np.max(np.abs(dist))) <= 1e-12:
            return x, y
        try:
            import cv2

            pts = np.array([[[x, y]]], dtype=np.float64)
            und = cv2.undistortPoints(
                pts,
                np.asarray(self.matrix, dtype=np.float64),
                dist,
                P=np.asarray(self.matrix, dtype=np.float64),
            )
            return float(und[0, 0, 0]), float(und[0, 0, 1])
        except ImportError:
            return x, y


@dataclass(frozen=True)
class MultiCameraCalibration:
    """Synchronized multi-camera rig calibration (Anipose-compatible)."""

    cameras: Dict[str, CameraCalibration]
    metadata: Dict[str, Any]

    @property
    def camera_names(self) -> Tuple[str, ...]:
        return tuple(self.cameras.keys())

    def get(self, name: str) -> CameraCalibration:
        if name not in self.cameras:
            raise MultiCamCalibrationError(
                f"Unknown camera '{name}'. Available: {sorted(self.cameras)}"
            )
        return self.cameras[name]


def _parse_simple_toml_fallback(raw_text: str) -> Dict[str, Any]:
    """Minimal fallback parser for Anipose ``calibration.toml`` on Python 3.10 without ``tomli``."""
    root: Dict[str, Any] = {}
    section: Dict[str, Any] = root
    for line in raw_text.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            sec_name = stripped[1:-1].strip().strip('"').strip("'")
            section = {}
            root[sec_name] = section
            continue
        if "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        key = k.strip().strip('"').strip("'")
        val_s = v.strip()
        if val_s.lower() == "true":
            section[key] = True
        elif val_s.lower() == "false":
            section[key] = False
        else:
            section[key] = ast.literal_eval(val_s)
    return root


def load_anipose_calibration_toml(path: Path | str) -> MultiCameraCalibration:
    """Parse an Anipose-compatible ``calibration.toml`` file."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Calibration TOML not found: {src}")
    raw_text = src.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(raw_text)
    else:
        data = _parse_simple_toml_fallback(raw_text)
    cameras: Dict[str, CameraCalibration] = {}
    meta: Dict[str, Any] = {}
    for key, val in data.items():
        if key == "metadata" and isinstance(val, Mapping):
            meta = dict(val)
            continue
        if not isinstance(val, Mapping):
            continue
        if "matrix" not in val or "rotation" not in val or "translation" not in val:
            continue
        cam_name = str(val.get("name") or key).strip()
        K = np.asarray(val["matrix"], dtype=np.float64).reshape(3, 3)
        dist = np.asarray(val.get("distortions") or [0.0] * 5, dtype=np.float64).ravel()
        rvec = np.asarray(val["rotation"], dtype=np.float64).reshape(3)
        tvec = np.asarray(val["translation"], dtype=np.float64).reshape(3)
        raw_size = val.get("size") or [1920, 1080]
        size = (int(raw_size[0]), int(raw_size[1]))
        cameras[cam_name] = CameraCalibration(
            name=cam_name,
            matrix=K,
            distortions=dist,
            rotation=rvec,
            translation=tvec,
            size=size,
        )
    if not cameras:
        raise MultiCamCalibrationError(
            f"No valid camera calibration blocks found in {src}"
        )
    return MultiCameraCalibration(cameras=cameras, metadata=meta)


def save_anipose_calibration_toml(
    calib: MultiCameraCalibration,
    output_path: Path | str,
) -> Path:
    """Write an Anipose-compatible ``calibration.toml`` file atomically."""
    dst = Path(output_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for idx, (cam_name, cam) in enumerate(calib.cameras.items()):
        lines.append(f"[cam_{idx}]")
        lines.append(f'name = "{cam_name}"')
        lines.append(f"size = [{int(cam.size[0])}, {int(cam.size[1])}]")
        k_rows = [
            "[" + ", ".join(f"{float(v):.10g}" for v in row) + "]"
            for row in np.asarray(cam.matrix, dtype=np.float64).reshape(3, 3)
        ]
        lines.append("matrix = [" + ", ".join(k_rows) + "]")
        d_vals = ", ".join(
            f"{float(v):.10g}" for v in np.asarray(cam.distortions).ravel()
        )
        lines.append(f"distortions = [{d_vals}]")
        r_vals = ", ".join(f"{float(v):.10g}" for v in np.asarray(cam.rotation).ravel())
        lines.append(f"rotation = [{r_vals}]")
        t_vals = ", ".join(
            f"{float(v):.10g}" for v in np.asarray(cam.translation).ravel()
        )
        lines.append(f"translation = [{t_vals}]")
        lines.append("fisheye = false")
        lines.append("")
    if calib.metadata:
        lines.append("[metadata]")
        for mk, mv in calib.metadata.items():
            if isinstance(mv, bool):
                lines.append(f"{mk} = {'true' if mv else 'false'}")
            elif isinstance(mv, (int, float)):
                lines.append(f"{mk} = {mv}")
            else:
                lines.append(f'{mk} = "{str(mv)}"')
        lines.append("")
    atomic_write_text(dst, "\n".join(lines) + "\n")
    return dst


def compute_fundamental_matrix(
    cam_a: CameraCalibration,
    cam_b: CameraCalibration,
) -> np.ndarray:
    """Compute exact fundamental matrix ``F_ab`` mapping points in ``cam_a`` to epipolar lines in ``cam_b``."""
    Ra, ta = cam_a.R, cam_a.t
    Rb, tb = cam_b.R, cam_b.t
    R_rel = Rb @ Ra.T
    t_rel = tb - R_rel @ ta
    E = _skew(t_rel) @ R_rel
    Ka_inv = np.linalg.inv(np.asarray(cam_a.matrix, dtype=np.float64))
    Kb_inv = np.linalg.inv(np.asarray(cam_b.matrix, dtype=np.float64))
    F = Kb_inv.T @ E @ Ka_inv
    norm = float(np.linalg.norm(F))
    return F / norm if norm > 1e-12 else F


def project_epipolar_line(
    point_a_xy: Sequence[float],
    cam_a: CameraCalibration,
    cam_b: CameraCalibration,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Project a 2D point from ``cam_a`` onto a clipped epipolar line segment in ``cam_b``."""
    ux, uy = cam_a.undistort_point(point_a_xy)
    F = compute_fundamental_matrix(cam_a, cam_b)
    line = F @ np.array([ux, uy, 1.0], dtype=np.float64)
    a, b, c = float(line[0]), float(line[1]), float(line[2])
    if math.hypot(a, b) <= 1e-12:
        return None
    w, h = float(cam_b.size[0]), float(cam_b.size[1])

    # Intersect a*x + b*y + c = 0 with image rectangle [0, w] x [0, h]
    pts: List[Tuple[float, float]] = []
    eps = 1e-9
    if abs(b) > eps:
        y_left = -c / b
        if -1e-6 <= y_left <= h + 1e-6:
            pts.append((0.0, float(np.clip(y_left, 0.0, h))))
        y_right = -(a * w + c) / b
        if -1e-6 <= y_right <= h + 1e-6:
            pts.append((w, float(np.clip(y_right, 0.0, h))))
    if abs(a) > eps:
        x_top = -c / a
        if -1e-6 <= x_top <= w + 1e-6:
            pts.append((float(np.clip(x_top, 0.0, w)), 0.0))
        x_bot = -(b * h + c) / a
        if -1e-6 <= x_bot <= w + 1e-6:
            pts.append((float(np.clip(x_bot, 0.0, w)), h))

    # Deduplicate corner intersections
    unique: List[Tuple[float, float]] = []
    for p in pts:
        if not any(math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-4 for q in unique):
            unique.append(p)
    if len(unique) < 2:
        return None
    return unique[0], unique[1]


def epipolar_distance_px(
    point_a_xy: Sequence[float],
    point_b_xy: Sequence[float],
    cam_a: CameraCalibration,
    cam_b: CameraCalibration,
) -> float:
    """Symmetric epipolar distance (px) between corresponding detections in ``cam_a`` and ``cam_b``."""
    ax, ay = cam_a.undistort_point(point_a_xy)
    bx, by = cam_b.undistort_point(point_b_xy)
    F = compute_fundamental_matrix(cam_a, cam_b)
    pa = np.array([ax, ay, 1.0], dtype=np.float64)
    pb = np.array([bx, by, 1.0], dtype=np.float64)
    lb = F @ pa
    la = F.T @ pb
    num = abs(float(pb @ lb))
    db = num / max(1e-12, math.hypot(float(lb[0]), float(lb[1])))
    da = num / max(1e-12, math.hypot(float(la[0]), float(la[1])))
    return 0.5 * (da + db)


@dataclass(frozen=True)
class TriangulatedPoint3D:
    """3D triangulated keypoint with per-view reprojection diagnostics."""

    xyz: Tuple[float, float, float]
    reprojection_error_px: float
    inlier_cameras: Tuple[str, ...]
    all_camera_errors_px: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": round(float(self.xyz[0]), 6),
            "y": round(float(self.xyz[1]), 6),
            "z": round(float(self.xyz[2]), 6),
            "reprojection_error_px": round(float(self.reprojection_error_px), 4),
            "inlier_cameras": list(self.inlier_cameras),
            "all_camera_errors_px": {
                k: round(float(v), 4) for k, v in self.all_camera_errors_px.items()
            },
        }


def triangulate_point_dlt(
    observations: Mapping[str, Sequence[float]],
    calib: MultiCameraCalibration,
    *,
    weights: Optional[Mapping[str, float]] = None,
) -> TriangulatedPoint3D:
    """Linear DLT multi-view 3D triangulation from >=2 synchronized camera detections."""
    cam_names = [c for c in observations.keys() if c in calib.cameras]
    if len(cam_names) < 2:
        raise MultiCamCalibrationError(
            "3D triangulation requires observations from at least 2 calibrated cameras."
        )
    rows: List[np.ndarray] = []
    undistorted: Dict[str, Tuple[float, float]] = {}
    for cname in cam_names:
        cam = calib.cameras[cname]
        ux, uy = cam.undistort_point(observations[cname])
        undistorted[cname] = (ux, uy)
        P = cam.projection_matrix
        w = float(weights.get(cname, 1.0)) if weights is not None else 1.0
        w = max(1e-3, w)
        rows.append(w * (ux * P[2] - P[0]))
        rows.append(w * (uy * P[2] - P[1]))

    A = np.vstack(rows)
    _u, _s, vt = np.linalg.svd(A, full_matrices=False)
    Xh = vt[-1]
    if abs(float(Xh[3])) <= 1e-12:
        raise MultiCamCalibrationError("Degenerate triangulation (point at infinity).")
    X = Xh[:3] / Xh[3]

    errs: Dict[str, float] = {}
    for cname in cam_names:
        px, py = calib.cameras[cname].project_point(X)
        ux, uy = undistorted[cname]
        errs[cname] = math.hypot(px - ux, py - uy)
    mean_err = float(np.mean(list(errs.values())))
    return TriangulatedPoint3D(
        xyz=(float(X[0]), float(X[1]), float(X[2])),
        reprojection_error_px=mean_err,
        inlier_cameras=tuple(cam_names),
        all_camera_errors_px=errs,
    )


def triangulate_point_ransac(
    observations: Mapping[str, Sequence[float]],
    calib: MultiCameraCalibration,
    *,
    reproj_threshold_px: float = 8.0,
    weights: Optional[Mapping[str, float]] = None,
) -> TriangulatedPoint3D:
    """Robust pair-consensus RANSAC triangulation rejecting occluded/outlier camera views."""
    cam_names = [c for c in observations.keys() if c in calib.cameras]
    if len(cam_names) < 2:
        raise MultiCamCalibrationError(
            "RANSAC triangulation requires at least 2 calibrated camera views."
        )
    if len(cam_names) == 2:
        return triangulate_point_dlt(observations, calib, weights=weights)

    undistorted = {
        c: calib.cameras[c].undistort_point(observations[c]) for c in cam_names
    }
    best_inliers: List[str] = []
    best_score = float("inf")
    thr = max(0.5, float(reproj_threshold_px))

    for i in range(len(cam_names)):
        for j in range(i + 1, len(cam_names)):
            pair = {
                cam_names[i]: observations[cam_names[i]],
                cam_names[j]: observations[cam_names[j]],
            }
            try:
                cand = triangulate_point_dlt(pair, calib, weights=weights)
            except MultiCamCalibrationError:
                continue
            X = np.asarray(cand.xyz, dtype=np.float64)
            inliers: List[str] = []
            inlier_err = 0.0
            Xh = np.array([X[0], X[1], X[2], 1.0], dtype=np.float64)
            for cname in cam_names:
                proj = calib.cameras[cname].projection_matrix @ Xh
                if not math.isfinite(float(proj[2])) or float(proj[2]) <= 1e-9:
                    continue
                px = float(proj[0] / proj[2])
                py = float(proj[1] / proj[2])
                ux, uy = undistorted[cname]
                err = math.hypot(px - ux, py - uy)
                if math.isfinite(err) and err <= thr:
                    inliers.append(cname)
                    inlier_err += err
            if len(inliers) > len(best_inliers) or (
                len(inliers) == len(best_inliers)
                and len(inliers) > 0
                and (inlier_err / len(inliers)) < best_score
            ):
                best_inliers = inliers
                best_score = inlier_err / max(1, len(inliers))

    if len(best_inliers) < 2:
        return triangulate_point_dlt(observations, calib, weights=weights)

    refit = triangulate_point_dlt(
        {c: observations[c] for c in best_inliers},
        calib,
        weights=weights,
    )
    X_refit = np.asarray(refit.xyz, dtype=np.float64)
    all_errs: Dict[str, float] = {}
    for cname in cam_names:
        px, py = calib.cameras[cname].project_point(X_refit)
        ux, uy = undistorted[cname]
        all_errs[cname] = math.hypot(px - ux, py - uy)
    mean_inlier_err = float(np.mean([all_errs[c] for c in best_inliers]))
    return TriangulatedPoint3D(
        xyz=refit.xyz,
        reprojection_error_px=mean_inlier_err,
        inlier_cameras=tuple(best_inliers),
        all_camera_errors_px=all_errs,
    )


def triangulate_multiview_poses(
    multiview_tracks: Mapping[int, Mapping[str, Mapping[str, Tuple[float, float]]]],
    calib: MultiCameraCalibration,
    *,
    reproj_threshold_px: float = 8.0,
    smooth_window: int = 1,
) -> Dict[str, Any]:
    """Triangulate multi-frame, multi-keypoint 2D observations into 3D trajectories.

    ``multiview_tracks`` maps ``frame -> keypoint_name -> camera_name -> (x, y)``.
    Temporal smoothing (when ``smooth_window >= 3``) strictly splits across non-contiguous
    frame gaps so trajectories are never distorted across dropouts.
    """
    frames_sorted = sorted(int(f) for f in multiview_tracks.keys())
    kp_names = sorted(
        {kp for frame_dict in multiview_tracks.values() for kp in frame_dict.keys()}
    )
    per_kp_series: Dict[str, Dict[int, TriangulatedPoint3D]] = {
        kp: {} for kp in kp_names
    }
    all_errs: List[float] = []

    for f in frames_sorted:
        frame_map = multiview_tracks[f]
        for kp, cam_obs in frame_map.items():
            valid_obs = {
                c: xy
                for c, xy in cam_obs.items()
                if c in calib.cameras
                and len(xy) >= 2
                and math.isfinite(float(xy[0]))
                and math.isfinite(float(xy[1]))
            }
            if len(valid_obs) < 2:
                continue
            try:
                pt3 = triangulate_point_ransac(
                    valid_obs,
                    calib,
                    reproj_threshold_px=reproj_threshold_px,
                )
            except MultiCamCalibrationError:
                continue
            per_kp_series[kp][f] = pt3
            all_errs.append(pt3.reprojection_error_px)

    # Gap-aware temporal smoothing
    win = int(smooth_window)
    if win >= 3:
        half = win // 2
        for kp in kp_names:
            f_map = per_kp_series[kp]
            ks = sorted(f_map.keys())
            if len(ks) < 3:
                continue
            # Split into contiguous segments (gap <= 1)
            segs: List[List[int]] = []
            cur = [ks[0]]
            for kf in ks[1:]:
                if kf - cur[-1] <= 1:
                    cur.append(kf)
                else:
                    segs.append(cur)
                    cur = [kf]
            segs.append(cur)
            for seg in segs:
                if len(seg) < 3:
                    continue
                coords = np.asarray([f_map[kf].xyz for kf in seg], dtype=np.float64)
                smoothed = np.empty_like(coords)
                for idx in range(len(seg)):
                    lo = max(0, idx - half)
                    hi = min(len(seg), idx + half + 1)
                    smoothed[idx] = np.mean(coords[lo:hi], axis=0)
                for idx, kf in enumerate(seg):
                    old = f_map[kf]
                    f_map[kf] = TriangulatedPoint3D(
                        xyz=(
                            float(smoothed[idx, 0]),
                            float(smoothed[idx, 1]),
                            float(smoothed[idx, 2]),
                        ),
                        reprojection_error_px=old.reprojection_error_px,
                        inlier_cameras=old.inlier_cameras,
                        all_camera_errors_px=old.all_camera_errors_px,
                    )

    frames_out: Dict[str, Dict[str, Any]] = {}
    for f in frames_sorted:
        entry: Dict[str, Any] = {}
        for kp in kp_names:
            if f in per_kp_series[kp]:
                entry[kp] = per_kp_series[kp][f].to_dict()
        if entry:
            frames_out[str(f)] = entry

    return {
        "schema": "annolid_3d_pose_triangulation/v1",
        "cameras": list(calib.camera_names),
        "keypoints": kp_names,
        "frames_triangulated": len(frames_out),
        "mean_reprojection_error_px": (
            round(float(np.mean(all_errs)), 4) if all_errs else None
        ),
        "median_reprojection_error_px": (
            round(float(np.median(all_errs)), 4) if all_errs else None
        ),
        "frames": frames_out,
    }


def compute_3d_pose_kinematics(
    triangulated_result: Mapping[str, Any],
    *,
    fps: float = 30.0,
    nose_keypoint: str = "nose",
    body_keypoint: str = "body_center",
    rearing_z_threshold: float = 5.0,
) -> Dict[str, Any]:
    """Compute calibrated 3D speed, vertical rearing height (z), and 3D head pitch/yaw."""
    frames_map = triangulated_result.get("frames") or {}
    sorted_frames = sorted(int(k) for k in frames_map.keys())
    fps_val = float(fps) if float(fps) > 0.0 else 30.0

    # Pick anchor keypoint for 3D locomotor speed
    kps = list(triangulated_result.get("keypoints") or [])
    anchor_kp = (
        body_keypoint
        if body_keypoint in kps
        else (nose_keypoint if nose_keypoint in kps else (kps[0] if kps else ""))
    )

    total_dist_3d = 0.0
    speeds_3d: List[float] = []
    z_vals: List[float] = []
    rearing_frames = 0
    head_pitches_deg: List[float] = []
    head_yaws_deg: List[float] = []

    prev_f: Optional[int] = None
    prev_xyz: Optional[np.ndarray] = None

    for f in sorted_frames:
        fdict = frames_map[str(f)]
        if anchor_kp and anchor_kp in fdict:
            pt = fdict[anchor_kp]
            xyz = np.array([pt["x"], pt["y"], pt["z"]], dtype=np.float64)
            if prev_f is not None and prev_xyz is not None and (f - prev_f) <= 2:
                d = float(np.linalg.norm(xyz - prev_xyz))
                dt = float(f - prev_f) / fps_val
                total_dist_3d += d
                speeds_3d.append(d / dt)
            prev_f = f
            prev_xyz = xyz

        if nose_keypoint in fdict:
            nz = float(fdict[nose_keypoint]["z"])
            z_vals.append(nz)
            if nz >= float(rearing_z_threshold):
                rearing_frames += 1

        if nose_keypoint in fdict and body_keypoint in fdict:
            n_pt = fdict[nose_keypoint]
            b_pt = fdict[body_keypoint]
            v = np.array(
                [n_pt["x"] - b_pt["x"], n_pt["y"] - b_pt["y"], n_pt["z"] - b_pt["z"]],
                dtype=np.float64,
            )
            horiz = math.hypot(float(v[0]), float(v[1]))
            if horiz > 1e-9 or abs(float(v[2])) > 1e-9:
                head_pitches_deg.append(math.degrees(math.atan2(float(v[2]), horiz)))
                head_yaws_deg.append(math.degrees(math.atan2(float(v[1]), float(v[0]))))

    mean_head_yaw_deg: Optional[float] = None
    if head_yaws_deg:
        yaws_rad = np.radians(np.asarray(head_yaws_deg, dtype=np.float64))
        mean_head_yaw_deg = round(
            math.degrees(
                math.atan2(
                    float(np.mean(np.sin(yaws_rad))),
                    float(np.mean(np.cos(yaws_rad))),
                )
            ),
            3,
        )

    return {
        "schema": "annolid_3d_pose_kinematics/v1",
        "fps": fps_val,
        "anchor_keypoint": anchor_kp,
        "frames_evaluated": len(sorted_frames),
        "total_distance_3d": round(total_dist_3d, 4),
        "mean_speed_3d": round(float(np.mean(speeds_3d)), 4) if speeds_3d else 0.0,
        "max_speed_3d": round(float(np.max(speeds_3d)), 4) if speeds_3d else 0.0,
        "max_nose_height_z": round(float(max(z_vals)), 4) if z_vals else None,
        "mean_nose_height_z": round(float(np.mean(z_vals)), 4) if z_vals else None,
        "rearing_z_threshold": float(rearing_z_threshold),
        "rearing_frames": int(rearing_frames),
        "rearing_duration_s": round(float(rearing_frames) / fps_val, 4),
        "mean_head_pitch_deg": (
            round(float(np.mean(head_pitches_deg)), 3) if head_pitches_deg else None
        ),
        "mean_head_yaw_deg": mean_head_yaw_deg,
    }


def calibrate_camera_from_checkerboard_observations(
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    image_size: Tuple[int, int],
    *,
    camera_name: str = "cam0",
) -> Tuple[CameraCalibration, float]:
    """Calibrate intrinsics & distortion for a single camera using OpenCV checkerboard points."""
    import cv2

    if len(object_points) < 3 or len(object_points) != len(image_points):
        raise MultiCamCalibrationError(
            "At least 3 matched checkerboard views are required for camera calibration."
        )
    obj_list = [
        np.asarray(p, dtype=np.float32).reshape(-1, 1, 3) for p in object_points
    ]
    img_list = [np.asarray(p, dtype=np.float32).reshape(-1, 1, 2) for p in image_points]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_list,
        img_list,
        (int(image_size[0]), int(image_size[1])),
        None,
        None,
    )
    calib = CameraCalibration(
        name=camera_name,
        matrix=np.asarray(K, dtype=np.float64).reshape(3, 3),
        distortions=np.asarray(dist, dtype=np.float64).ravel(),
        rotation=np.asarray(rvecs[0], dtype=np.float64).reshape(3),
        translation=np.asarray(tvecs[0], dtype=np.float64).reshape(3),
        size=(int(image_size[0]), int(image_size[1])),
    )
    return calib, float(rms)


def detect_checkerboard_or_charuco_corners(
    image: np.ndarray,
    *,
    board_size: Tuple[int, int] = (7, 5),
    square_size_cm: float = 2.5,
    use_charuco: bool = False,
    marker_length_cm: Optional[float] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Detect checkerboard or ChArUco corners returning ``(object_points_3d, image_points_2d)``."""
    import cv2

    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 3
        else np.asarray(image)
    )
    cols, rows = int(board_size[0]), int(board_size[1])
    sq = float(square_size_cm)

    if use_charuco and hasattr(cv2, "aruco"):
        aruco = cv2.aruco
        aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_250)
        m_len = float(marker_length_cm) if marker_length_cm is not None else sq * 0.75
        board = aruco.CharucoBoard((cols, rows), sq, m_len, aruco_dict)
        if hasattr(aruco, "CharucoDetector"):
            det = aruco.CharucoDetector(board)
            c_corners, c_ids, _mc, _mids = det.detectBoard(gray)
        else:
            corners, ids, _ = aruco.detectMarkers(gray, aruco_dict)
            if ids is None or len(ids) < 2:
                return None
            _ret, c_corners, c_ids = aruco.interpolateCornersCharuco(
                corners, ids, gray, board
            )
        if c_corners is None or c_ids is None or len(c_ids) < 6:
            return None
        if hasattr(board, "matchImagePoints"):
            obj_pts, img_pts = board.matchImagePoints(c_corners, c_ids)
        else:
            all_board_pts = (
                board.getChessboardCorners()
                if hasattr(board, "getChessboardCorners")
                else getattr(board, "chessboardCorners", None)
            )
            if all_board_pts is None:
                return None
            ids_flat = np.asarray(c_ids, dtype=np.int64).reshape(-1)
            obj_pts = np.asarray(all_board_pts, dtype=np.float32)[ids_flat]
            img_pts = np.asarray(c_corners, dtype=np.float32).reshape(-1, 2)
        if obj_pts is None or img_pts is None or len(obj_pts) < 6:
            return None
        return (
            np.asarray(obj_pts, dtype=np.float32).reshape(-1, 3),
            np.asarray(img_pts, dtype=np.float32).reshape(-1, 2),
        )

    ok, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
    if not ok or corners is None:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    refined = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    obj = np.zeros((cols * rows, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj[:, :2] = grid * sq
    return obj, refined.reshape(-1, 2)


def calibrate_multicam_stereo_rig(
    camera_intrinsics: Mapping[str, CameraCalibration],
    shared_board_views: Sequence[Mapping[str, Tuple[np.ndarray, np.ndarray]]],
    *,
    reference_camera: Optional[str] = None,
) -> Tuple[MultiCameraCalibration, Dict[str, float]]:
    """Solve multi-camera extrinsics via pairwise ``cv2.stereoCalibrate`` against a reference view.

    Each element of ``shared_board_views`` is a synchronized snapshot mapping
    ``camera_name -> (object_points_Nx3, image_points_Nx2)`` for the cameras that observed
    the calibration board simultaneously.
    """
    import cv2

    cam_names = list(camera_intrinsics.keys())
    if len(cam_names) < 2:
        raise MultiCamCalibrationError(
            "Multi-camera stereo rig calibration requires at least 2 cameras."
        )
    ref_name = (
        reference_camera
        if (reference_camera and reference_camera in camera_intrinsics)
        else cam_names[0]
    )
    ref_cam = camera_intrinsics[ref_name]
    solved: Dict[str, CameraCalibration] = {
        ref_name: CameraCalibration(
            name=ref_name,
            matrix=np.asarray(ref_cam.matrix, dtype=np.float64),
            distortions=np.asarray(ref_cam.distortions, dtype=np.float64),
            rotation=np.zeros(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
            size=ref_cam.size,
        )
    }
    pair_rms: Dict[str, float] = {}

    remaining = [c for c in cam_names if c != ref_name]
    progress = True
    while remaining and progress:
        progress = False
        for cname in list(remaining):
            cam_b = camera_intrinsics[cname]
            best_anchor: Optional[str] = None
            best_pairs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for anchor_name in list(solved.keys()):
                matched: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                for view in shared_board_views:
                    if anchor_name in view and cname in view:
                        obj_a, img_a = view[anchor_name]
                        obj_b, img_b = view[cname]
                        oa = np.asarray(obj_a, dtype=np.float32).reshape(-1, 3)
                        ia = np.asarray(img_a, dtype=np.float32).reshape(-1, 2)
                        ob = np.asarray(obj_b, dtype=np.float32).reshape(-1, 3)
                        ib = np.asarray(img_b, dtype=np.float32).reshape(-1, 2)
                        if (
                            oa.shape[0] < 4
                            or ob.shape[0] < 4
                            or oa.shape[0] != ia.shape[0]
                            or ob.shape[0] != ib.shape[0]
                        ):
                            continue
                        ob_index: Dict[Tuple[float, float, float], int] = {}
                        for idx_b in range(ob.shape[0]):
                            pt_b = ob[idx_b]
                            if not np.all(np.isfinite(pt_b)):
                                continue
                            key_b = (
                                round(float(pt_b[0]), 4),
                                round(float(pt_b[1]), 4),
                                round(float(pt_b[2]), 4),
                            )
                            if key_b not in ob_index:
                                ob_index[key_b] = idx_b
                        common_obj: List[np.ndarray] = []
                        common_ia: List[np.ndarray] = []
                        common_ib: List[np.ndarray] = []
                        used_keys: set[Tuple[float, float, float]] = set()
                        for idx_a in range(oa.shape[0]):
                            pt_a = oa[idx_a]
                            if not np.all(np.isfinite(pt_a)):
                                continue
                            key_a = (
                                round(float(pt_a[0]), 4),
                                round(float(pt_a[1]), 4),
                                round(float(pt_a[2]), 4),
                            )
                            if key_a in used_keys:
                                continue
                            idx_b = ob_index.get(key_a)
                            if idx_b is None:
                                continue
                            used_keys.add(key_a)
                            common_obj.append(pt_a)
                            common_ia.append(ia[idx_a])
                            common_ib.append(ib[idx_b])
                        if len(common_obj) >= 4:
                            matched.append(
                                (
                                    np.asarray(common_obj, dtype=np.float32),
                                    np.asarray(common_ia, dtype=np.float32),
                                    np.asarray(common_ib, dtype=np.float32),
                                )
                            )
                if len(matched) > len(best_pairs):
                    best_pairs = matched
                    best_anchor = anchor_name
            if best_anchor is None or not best_pairs:
                continue

            anchor_cam = solved[best_anchor]
            obj_list = [p[0] for p in best_pairs]
            img_a_list = [p[1] for p in best_pairs]
            img_b_list = [p[2] for p in best_pairs]
            rms, _Ka, _da, _Kb, _db, R_rel, T_rel, _E, _F = cv2.stereoCalibrate(
                obj_list,
                img_a_list,
                img_b_list,
                np.asarray(anchor_cam.matrix, dtype=np.float64).copy(),
                np.asarray(anchor_cam.distortions, dtype=np.float64).copy(),
                np.asarray(cam_b.matrix, dtype=np.float64).copy(),
                np.asarray(cam_b.distortions, dtype=np.float64).copy(),
                anchor_cam.size,
                flags=cv2.CALIB_FIX_INTRINSIC,
            )
            R_abs = np.asarray(R_rel, dtype=np.float64) @ anchor_cam.R
            t_abs = np.asarray(R_rel, dtype=np.float64) @ anchor_cam.t + np.asarray(
                T_rel, dtype=np.float64
            ).reshape(3)
            solved[cname] = CameraCalibration(
                name=cname,
                matrix=np.asarray(cam_b.matrix, dtype=np.float64),
                distortions=np.asarray(cam_b.distortions, dtype=np.float64),
                rotation=matrix_to_rodrigues(R_abs),
                translation=t_abs,
                size=cam_b.size,
            )
            pair_rms[f"{best_anchor}->{cname}"] = round(float(rms), 6)
            remaining.remove(cname)
            progress = True

    if remaining:
        raise MultiCamCalibrationError(
            f"Could not connect cameras {remaining} to reference '{ref_name}' via shared board views."
        )
    return (
        MultiCameraCalibration(
            cameras=solved,
            metadata={"reference_camera": ref_name, "stereo_pair_rms_px": pair_rms},
        ),
        pair_rms,
    )


def triangulated_poses_to_threejs_skeleton_json(
    triangulated: Mapping[str, Any],
    *,
    edges: Optional[Sequence[Tuple[str, str]]] = None,
    fps: float = 30.0,
) -> Dict[str, Any]:
    """Convert triangulated 3D poses into a Three.js-ready animated skeleton/trajectory payload."""
    frames_map = triangulated.get("frames") or {}
    sorted_frames = sorted(int(k) for k in frames_map.keys())
    keypoints = [str(k) for k in (triangulated.get("keypoints") or ())]
    kp_idx = {k: i for i, k in enumerate(keypoints)}
    edge_pairs: List[List[int]] = []
    for a, b in edges or ():
        if a in kp_idx and b in kp_idx and a != b:
            edge_pairs.append([kp_idx[a], kp_idx[b]])

    frame_records: List[Dict[str, Any]] = []
    all_pts: List[Tuple[float, float, float]] = []
    for f in sorted_frames:
        fdict = frames_map[str(f)]
        coords: List[Optional[List[float]]] = []
        for kp in keypoints:
            entry = fdict.get(kp)
            if entry is not None:
                xyz = [float(entry["x"]), float(entry["y"]), float(entry["z"])]
                coords.append(xyz)
                all_pts.append((xyz[0], xyz[1], xyz[2]))
            else:
                coords.append(None)
        frame_records.append(
            {
                "frame": int(f),
                "time_s": round(float(f) / max(1e-3, float(fps)), 6),
                "points": coords,
            }
        )

    if all_pts:
        arr = np.asarray(all_pts, dtype=np.float64)
        bounds = {
            "min": [round(float(v), 4) for v in np.min(arr, axis=0)],
            "max": [round(float(v), 4) for v in np.max(arr, axis=0)],
            "center": [round(float(v), 4) for v in np.mean(arr, axis=0)],
        }
    else:
        bounds = {
            "min": [0.0, 0.0, 0.0],
            "max": [0.0, 0.0, 0.0],
            "center": [0.0, 0.0, 0.0],
        }

    return {
        "schema": "annolid_threejs_skeleton_3d/v1",
        "fps": float(fps),
        "keypoints": keypoints,
        "edges": edge_pairs,
        "bounds": bounds,
        "frame_count": len(frame_records),
        "frames": frame_records,
    }


def write_3d_triangulation_bundle(
    triangulated: Mapping[str, Any],
    kinematics_3d: Mapping[str, Any],
    output_dir: Path | str,
) -> Dict[str, str]:
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    pose_path = out / "triangulated_3d_poses.json"
    kin_path = out / "kinematics_3d.json"
    atomic_write_json(pose_path, dict(triangulated))
    atomic_write_json(kin_path, dict(kinematics_3d))
    return {"poses_json": str(pose_path), "kinematics_json": str(kin_path)}
