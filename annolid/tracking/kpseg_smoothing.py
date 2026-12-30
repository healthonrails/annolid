from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import numpy as np


def _finite_float(value: float, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


class _OneEuroFilter:
    def __init__(
        self,
        *,
        freq: float,
        min_cutoff: float,
        beta: float,
        d_cutoff: float,
    ) -> None:
        self.freq = max(1e-6, _finite_float(freq, 30.0))
        self.min_cutoff = max(1e-6, _finite_float(min_cutoff, 1.0))
        self.beta = max(0.0, _finite_float(beta, 0.0))
        self.d_cutoff = max(1e-6, _finite_float(d_cutoff, 1.0))
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0

    def _alpha(self, cutoff: float, dt: Optional[float] = None) -> float:
        cutoff = max(1e-6, float(cutoff))
        tau = 1.0 / (2.0 * math.pi * cutoff)
        eff_dt = (1.0 / self.freq) if dt is None else max(1e-6, float(dt))
        return 1.0 / (1.0 + tau / eff_dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0

    def update(self, x: float, *, dt: Optional[float] = None) -> float:
        x = float(x)
        if self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            return x

        eff_dt = (1.0 / self.freq) if dt is None else max(1e-6, float(dt))
        dx = (x - self._x_prev) / eff_dt
        a_d = self._alpha(self.d_cutoff, dt=eff_dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt=eff_dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


@dataclass
class _KalmanState:
    state: np.ndarray
    cov: np.ndarray


class KeypointSmoother:
    def __init__(
        self,
        *,
        mode: str = "none",
        fps: float = 30.0,
        ema_alpha: float = 0.7,
        min_score: float = 0.25,
        one_euro_min_cutoff: float = 1.0,
        one_euro_beta: float = 0.0,
        one_euro_d_cutoff: float = 1.0,
        kalman_process_noise: float = 1e-2,
        kalman_measurement_noise: float = 1e-1,
        kalman_gate_sigma: float = 0.0,
        max_jump_px: float = 0.0,
        max_gap_frames: int = 5,
        kalman_miss_velocity_damping: float = 0.85,
    ) -> None:
        self.mode = str(mode or "none").strip().lower()
        self.fps = max(1e-3, _finite_float(fps, 30.0))
        self.ema_alpha = float(np.clip(_finite_float(ema_alpha, 0.7), 0.0, 1.0))
        self.min_score = max(0.0, _finite_float(min_score, 0.25))
        self.one_euro_min_cutoff = max(1e-6, _finite_float(one_euro_min_cutoff, 1.0))
        self.one_euro_beta = max(0.0, _finite_float(one_euro_beta, 0.0))
        self.one_euro_d_cutoff = max(1e-6, _finite_float(one_euro_d_cutoff, 1.0))
        self.kalman_process_noise = max(1e-8, _finite_float(kalman_process_noise, 1e-2))
        self.kalman_measurement_noise = max(
            1e-8, _finite_float(kalman_measurement_noise, 1e-1)
        )
        self.kalman_gate_sigma = max(0.0, _finite_float(kalman_gate_sigma, 0.0))
        self.max_jump_px = max(0.0, _finite_float(max_jump_px, 0.0))
        self.max_gap_frames = max(1, int(max_gap_frames))
        self.kalman_miss_velocity_damping = float(
            np.clip(_finite_float(kalman_miss_velocity_damping, 0.85), 0.0, 1.0)
        )

        self._ema_state: Dict[str, Tuple[float, float]] = {}
        self._one_euro_state: Dict[str, Tuple[_OneEuroFilter, _OneEuroFilter]] = {}
        self._kalman_state: Dict[str, _KalmanState] = {}
        self._last_frame_index: Dict[str, int] = {}
        self._last_valid_frame_index: Dict[str, int] = {}

    def reset(self) -> None:
        self._ema_state.clear()
        for fx, fy in self._one_euro_state.values():
            fx.reset()
            fy.reset()
        self._one_euro_state.clear()
        self._kalman_state.clear()
        self._last_frame_index.clear()
        self._last_valid_frame_index.clear()

    def reset_label(self, label: str) -> None:
        """Reset smoothing state for a single keypoint/channel label."""
        self._ema_state.pop(label, None)
        pair = self._one_euro_state.pop(label, None)
        if pair is not None:
            pair[0].reset()
            pair[1].reset()
        self._kalman_state.pop(label, None)
        self._last_frame_index.pop(label, None)
        self._last_valid_frame_index.pop(label, None)

    def _ensure_one_euro(self, key: str) -> Tuple[_OneEuroFilter, _OneEuroFilter]:
        state = self._one_euro_state.get(key)
        if state is not None:
            return state
        fx = _OneEuroFilter(
            freq=self.fps,
            min_cutoff=self.one_euro_min_cutoff,
            beta=self.one_euro_beta,
            d_cutoff=self.one_euro_d_cutoff,
        )
        fy = _OneEuroFilter(
            freq=self.fps,
            min_cutoff=self.one_euro_min_cutoff,
            beta=self.one_euro_beta,
            d_cutoff=self.one_euro_d_cutoff,
        )
        self._one_euro_state[key] = (fx, fy)
        return fx, fy

    def _ensure_kalman(self, key: str, coord: Tuple[float, float]) -> _KalmanState:
        state = self._kalman_state.get(key)
        if state is not None:
            return state
        x, y = float(coord[0]), float(coord[1])
        vec = np.array([x, y, 0.0, 0.0], dtype=np.float64)
        cov = np.eye(4, dtype=np.float64)
        state = _KalmanState(state=vec, cov=cov)
        self._kalman_state[key] = state
        return state

    @staticmethod
    def _clamp_jump(
        target: Tuple[float, float],
        reference: Optional[Tuple[float, float]],
        max_jump_px: float,
    ) -> Tuple[float, float]:
        if reference is None or max_jump_px <= 0.0:
            return (float(target[0]), float(target[1]))
        dx = float(target[0]) - float(reference[0])
        dy = float(target[1]) - float(reference[1])
        dist = math.hypot(dx, dy)
        if not math.isfinite(dist) or dist <= max_jump_px or dist <= 1e-9:
            return (float(target[0]), float(target[1]))
        scale = float(max_jump_px) / dist
        return (
            float(reference[0]) + dx * scale,
            float(reference[1]) + dy * scale,
        )

    def _kalman_predict(
        self, state: _KalmanState, *, dt: Optional[float] = None
    ) -> Tuple[float, float]:
        eff_dt = (1.0 / max(1e-3, self.fps)) if dt is None else max(1e-6, float(dt))
        f = np.array(
            [
                [1.0, 0.0, eff_dt, 0.0],
                [0.0, 1.0, 0.0, eff_dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q = self.kalman_process_noise * np.eye(4, dtype=np.float64)
        state.state = f @ state.state
        cov = f @ state.cov @ f.T + q
        state.cov = 0.5 * (cov + cov.T)
        return float(state.state[0]), float(state.state[1])

    def _kalman_update(
        self, state: _KalmanState, coord: Tuple[float, float]
    ) -> Tuple[float, float]:
        z = np.array([float(coord[0]), float(coord[1])], dtype=np.float64)
        h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        r = self.kalman_measurement_noise * np.eye(2, dtype=np.float64)
        y = z - (h @ state.state)
        s = h @ state.cov @ h.T + r
        try:
            s_inv_y = np.linalg.solve(s, y)
        except np.linalg.LinAlgError:
            return float(state.state[0]), float(state.state[1])
        if self.kalman_gate_sigma > 0.0:
            mahal_sq = float(y.T @ s_inv_y)
            if not math.isfinite(mahal_sq) or mahal_sq > (
                self.kalman_gate_sigma * self.kalman_gate_sigma
            ):
                return float(state.state[0]), float(state.state[1])
        try:
            k = np.linalg.solve(s.T, h @ state.cov.T).T
        except np.linalg.LinAlgError:
            return float(state.state[0]), float(state.state[1])
        if not np.all(np.isfinite(k)):
            return float(state.state[0]), float(state.state[1])
        state.state = state.state + (k @ y)
        eye4 = np.eye(4, dtype=np.float64)
        ikh = eye4 - (k @ h)
        cov = (ikh @ state.cov @ ikh.T) + (k @ r @ k.T)
        state.cov = 0.5 * (cov + cov.T)
        return float(state.state[0]), float(state.state[1])

    def _resolve_step_dt_and_reset_if_gap(
        self,
        key: str,
        *,
        frame_index: Optional[int],
        dt: Optional[float],
    ) -> Optional[float]:
        """Compute effective ``dt`` and reset label state across large or non-monotonic gaps."""
        base_dt = 1.0 / max(1e-3, self.fps)
        max_gap_dt = float(self.max_gap_frames) * base_dt
        eff_dt: Optional[float] = None

        if dt is not None:
            dt_val = float(dt)
            if not math.isfinite(dt_val) or dt_val <= 0.0 or dt_val > max_gap_dt + 1e-9:
                self.reset_label(key)
            else:
                eff_dt = dt_val

        if frame_index is not None:
            f_idx = int(frame_index)
            prev_f = self._last_frame_index.get(key)
            if prev_f is not None:
                delta_f = f_idx - prev_f
                if delta_f <= 0 or delta_f > self.max_gap_frames:
                    self.reset_label(key)
                elif eff_dt is None:
                    eff_dt = float(delta_f) * base_dt
            self._last_frame_index[key] = f_idx

        return eff_dt

    def smooth(
        self,
        key: str,
        coord: Tuple[float, float],
        *,
        score: float,
        mask_ok: bool,
        frame_index: Optional[int] = None,
        dt: Optional[float] = None,
    ) -> Tuple[float, float]:
        raw_x, raw_y = float(coord[0]), float(coord[1])
        finite_coord = math.isfinite(raw_x) and math.isfinite(raw_y)
        mode = self.mode
        if mode in ("none", ""):
            return (raw_x, raw_y)

        eff_dt = self._resolve_step_dt_and_reset_if_gap(
            key, frame_index=frame_index, dt=dt
        )
        finite_score = float(score) if math.isfinite(float(score)) else 0.0
        gated = finite_coord and bool(mask_ok) and finite_score >= float(self.min_score)

        if gated and frame_index is not None:
            f_idx = int(frame_index)
            prev_valid_f = self._last_valid_frame_index.get(key)
            if prev_valid_f is not None:
                valid_delta = f_idx - prev_valid_f
                if valid_delta <= 0 or valid_delta > self.max_gap_frames:
                    self.reset_label(key)
                    self._last_frame_index[key] = f_idx
                    eff_dt = None
                elif mode == "one_euro" and dt is None:
                    eff_dt = float(valid_delta) * (1.0 / max(1e-3, self.fps))

        if mode == "ema":
            prev = self._ema_state.get(key)
            if not gated:
                if prev is not None:
                    return (float(prev[0]), float(prev[1]))
                return (raw_x, raw_y) if finite_coord else (0.0, 0.0)
            clamped = self._clamp_jump((raw_x, raw_y), prev, self.max_jump_px)
            if prev is None:
                new = clamped
            else:
                alpha = self.ema_alpha
                new = (
                    alpha * float(clamped[0]) + (1.0 - alpha) * float(prev[0]),
                    alpha * float(clamped[1]) + (1.0 - alpha) * float(prev[1]),
                )
            self._ema_state[key] = new
            if frame_index is not None:
                self._last_valid_frame_index[key] = int(frame_index)
            return new

        if mode == "one_euro":
            prev = self._ema_state.get(key)
            if not gated:
                if prev is not None:
                    return (float(prev[0]), float(prev[1]))
                return (raw_x, raw_y) if finite_coord else (0.0, 0.0)
            fx, fy = self._ensure_one_euro(key)
            clamped = self._clamp_jump((raw_x, raw_y), prev, self.max_jump_px)
            x = fx.update(float(clamped[0]), dt=eff_dt)
            y = fy.update(float(clamped[1]), dt=eff_dt)
            self._ema_state[key] = (float(x), float(y))
            if frame_index is not None:
                self._last_valid_frame_index[key] = int(frame_index)
            return (float(x), float(y))

        if mode == "kalman":
            state = self._kalman_state.get(key)
            if state is None:
                if not gated:
                    return (raw_x, raw_y) if finite_coord else (0.0, 0.0)
                self._ensure_kalman(key, (raw_x, raw_y))
                if frame_index is not None:
                    self._last_valid_frame_index[key] = int(frame_index)
                return (raw_x, raw_y)
            prev_xy = (float(state.state[0]), float(state.state[1]))
            pred_x, pred_y = self._kalman_predict(state, dt=eff_dt)
            if not gated:
                clamped_x, clamped_y = self._clamp_jump(
                    (pred_x, pred_y), prev_xy, self.max_jump_px
                )
                state.state[0] = float(clamped_x)
                state.state[1] = float(clamped_y)
                state.state[2] *= float(self.kalman_miss_velocity_damping)
                state.state[3] *= float(self.kalman_miss_velocity_damping)
                return (float(clamped_x), float(clamped_y))
            clamped_meas = self._clamp_jump(
                (raw_x, raw_y), (pred_x, pred_y), self.max_jump_px
            )
            updated = self._kalman_update(state, clamped_meas)
            clamped_upd = self._clamp_jump(updated, prev_xy, self.max_jump_px)
            state.state[0] = float(clamped_upd[0])
            state.state[1] = float(clamped_upd[1])
            if frame_index is not None:
                self._last_valid_frame_index[key] = int(frame_index)
            return clamped_upd

        return (raw_x, raw_y)
