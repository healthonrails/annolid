"""Unified constant-velocity Kalman filter for 2D bounding-box tracking.

Supports both bounding-box state conventions used across Annolid's MOT stack:

* ``"xywh"`` (default, BoT-SORT): ``(cx, cy, w, h, vx, vy, vw, vh)``
* ``"xyah"`` (DeepSORT): ``(cx, cy, aspect_ratio, h, vx, vy, va, vh)``

Dependency invariant:
    Pure NumPy implementation (zero mandatory SciPy dependency) with numerical
    regularization so degenerate or tiny bounding boxes never trigger singular
    Cholesky failures.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from annolid.tracker.association import CHI2_INV_95

__all__ = ["KalmanFilter", "chi2inv95"]

# Backward-compatible module-level table alias.
chi2inv95: dict[int, float] = CHI2_INV_95

_MIN_BOX_SCALE: float = 1e-3
_CHOLESKY_JITTER_STEPS: tuple[float, ...] = (0.0, 1e-9, 1e-6, 1e-3)


def _safe_cholesky(matrix: np.ndarray) -> np.ndarray:
    """Compute lower-triangular Cholesky factor with gentle diagonal fallback."""
    sym = 0.5 * (matrix + matrix.T)
    eye = np.eye(sym.shape[0], dtype=np.float64)
    for jitter in _CHOLESKY_JITTER_STEPS:
        try:
            return np.linalg.cholesky(sym + jitter * eye if jitter > 0.0 else sym)
        except np.linalg.LinAlgError:
            continue
    # Final defensive eigenvalue floor if a degenerate covariance arrives.
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-6)
    repaired = (eigvecs * eigvals) @ eigvecs.T
    return np.linalg.cholesky(repaired)


class KalmanFilter:
    """Constant-velocity 8D Kalman filter for image-space bounding boxes.

    Args:
        state_format: ``"xywh"`` for ``(cx, cy, w, h)`` (BoT-SORT default) or
            ``"xyah"`` for ``(cx, cy, aspect_ratio, h)`` (DeepSORT).
        dt: Time step between consecutive predictions (default ``1.0``).
        std_weight_position: Relative position/size uncertainty scale.
        std_weight_velocity: Relative velocity uncertainty scale.
    """

    chi2inv95: dict[int, float] = CHI2_INV_95

    def __init__(
        self,
        state_format: Literal["xywh", "xyah"] = "xywh",
        *,
        dt: float = 1.0,
        std_weight_position: float = 1.0 / 20.0,
        std_weight_velocity: float = 1.0 / 160.0,
    ) -> None:
        if state_format not in {"xywh", "xyah"}:
            raise ValueError(
                f"Unsupported KalmanFilter state_format={state_format!r}; "
                "expected 'xywh' or 'xyah'."
            )
        self.state_format: Literal["xywh", "xyah"] = state_format
        ndim = 4
        dt_f = float(dt)

        self._motion_mat = np.eye(2 * ndim, dtype=np.float64)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt_f
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float64)

        self._std_weight_position = float(std_weight_position)
        self._std_weight_velocity = float(std_weight_velocity)

    def _state_scales(
        self,
        vec: np.ndarray,
        *,
        pos_mult: float = 1.0,
        vel_mult: float = 1.0,
        include_velocity: bool = True,
        project_mode: bool = False,
    ) -> np.ndarray:
        """Compute diagonal standard deviations for the configured state space."""
        p = self._std_weight_position * pos_mult
        v = self._std_weight_velocity * vel_mult

        if self.state_format == "xyah":
            h = max(abs(float(vec[3])), _MIN_BOX_SCALE)
            a_pos_std = 1e-1 if project_mode else 1e-2
            pos_std = (p * h, p * h, a_pos_std, p * h)
            if not include_velocity:
                return np.asarray(pos_std, dtype=np.float64)
            vel_std = (v * h, v * h, 1e-5, v * h)
            return np.asarray((*pos_std, *vel_std), dtype=np.float64)

        w = max(abs(float(vec[2])), _MIN_BOX_SCALE)
        h = max(abs(float(vec[3])), _MIN_BOX_SCALE)
        pos_std = (p * w, p * h, p * w, p * h)
        if not include_velocity:
            return np.asarray(pos_std, dtype=np.float64)
        vel_std = (v * w, v * h, v * w, v * h)
        return np.asarray((*pos_std, *vel_std), dtype=np.float64)

    def _batch_motion_std(self, mean: np.ndarray) -> np.ndarray:
        """Vectorized ``(N, 8)`` process-noise standard deviations."""
        p = self._std_weight_position
        v = self._std_weight_velocity
        n = mean.shape[0]
        if self.state_format == "xyah":
            h = np.maximum(np.abs(mean[:, 3]), _MIN_BOX_SCALE)
            return np.column_stack(
                (
                    p * h,
                    p * h,
                    np.full(n, 1e-2, dtype=np.float64),
                    p * h,
                    v * h,
                    v * h,
                    np.full(n, 1e-5, dtype=np.float64),
                    v * h,
                )
            )
        w = np.maximum(np.abs(mean[:, 2]), _MIN_BOX_SCALE)
        h = np.maximum(np.abs(mean[:, 3]), _MIN_BOX_SCALE)
        return np.column_stack((p * w, p * h, p * w, p * h, v * w, v * h, v * w, v * h))

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Create initial 8D track state ``(mean, covariance)`` from a 4D box."""
        meas = np.asarray(measurement, dtype=np.float64)
        mean = np.concatenate((meas, np.zeros_like(meas)))
        std = self._state_scales(meas, pos_mult=2.0, vel_mult=10.0)
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propagate a single track state one step forward."""
        mean_arr = np.asarray(mean, dtype=np.float64)
        cov_arr = np.asarray(covariance, dtype=np.float64)
        motion_cov = np.diag(np.square(self._state_scales(mean_arr)))

        next_mean = self._motion_mat @ mean_arr
        next_cov = self._motion_mat @ cov_arr @ self._motion_mat.T + motion_cov
        return next_mean, next_cov

    def multi_predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized Kalman prediction for ``N`` tracks without Python loops."""
        mean_arr = np.asarray(mean, dtype=np.float64)
        cov_arr = np.asarray(covariance, dtype=np.float64)
        if mean_arr.shape[0] == 0:
            return mean_arr.copy(), cov_arr.copy()

        var = np.square(self._batch_motion_std(mean_arr))
        next_mean = mean_arr @ self._motion_mat.T
        next_cov = np.einsum(
            "ij,njk,lk->nil",
            self._motion_mat,
            cov_arr,
            self._motion_mat,
            optimize=True,
        )
        diag_idx = np.arange(8)
        next_cov[:, diag_idx, diag_idx] += var
        return next_mean, next_cov

    def project(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project 8D track state distribution into 4D measurement space."""
        mean_arr = np.asarray(mean, dtype=np.float64)
        cov_arr = np.asarray(covariance, dtype=np.float64)
        std = self._state_scales(mean_arr, include_velocity=False, project_mode=True)
        innovation_cov = np.diag(np.square(std))

        proj_mean = self._update_mat @ mean_arr
        proj_cov = self._update_mat @ cov_arr @ self._update_mat.T + innovation_cov
        return proj_mean, proj_cov

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Perform Kalman measurement correction using Cholesky factorization."""
        mean_arr = np.asarray(mean, dtype=np.float64)
        cov_arr = np.asarray(covariance, dtype=np.float64)
        meas_arr = np.asarray(measurement, dtype=np.float64)

        projected_mean, projected_cov = self.project(mean_arr, cov_arr)
        chol = _safe_cholesky(projected_cov)

        rhs = (cov_arr @ self._update_mat.T).T
        y = np.linalg.solve(chol, rhs)
        kalman_gain = np.linalg.solve(chol.T, y).T

        innovation = meas_arr - projected_mean
        new_mean = mean_arr + kalman_gain @ innovation
        new_covariance = cov_arr - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean, new_covariance

    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
        only_position: bool = False,
        metric: Literal["maha", "gaussian"] = "maha",
    ) -> np.ndarray:
        """Compute squared Mahalanobis or Euclidean gating distances to measurements."""
        proj_mean, proj_cov = self.project(mean, covariance)
        meas_arr = np.asarray(measurements, dtype=np.float64)
        if meas_arr.size == 0:
            return np.empty((0,), dtype=np.float64)
        if meas_arr.ndim == 1:
            meas_arr = meas_arr.reshape(1, -1)

        if only_position:
            proj_mean = proj_mean[:2]
            proj_cov = proj_cov[:2, :2]
            meas_arr = meas_arr[:, :2]

        diff = meas_arr - proj_mean
        if metric == "gaussian":
            return np.sum(diff * diff, axis=1)
        if metric == "maha":
            chol = _safe_cholesky(proj_cov)
            whitened = np.linalg.solve(chol, diff.T)
            return np.sum(whitened * whitened, axis=0)
        raise ValueError(f"Invalid distance metric: {metric!r}")
