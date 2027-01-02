"""Hardware clock synchronization (LED/TTL/audio) and peri-event time histograms (PETH).

Split out from :mod:`annolid.behavior.external_data` to keep both stream-loading
and synchronization/PETH analytics concise and independently testable. All public
symbols are re-exported by :mod:`annolid.behavior.external_data`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from annolid.behavior.time_budget import BehaviorInterval
from annolid.utils.atomic_io import atomic_write_text

if TYPE_CHECKING:
    from annolid.behavior.external_data import LoadedExternalStream

logger = logging.getLogger(__name__)

__all__ = [
    "ClockSyncFit",
    "SyncLedPulseReport",
    "PeriEventHistogramResult",
    "estimate_sync_offset_and_drift",
    "extract_sync_led_pulses_from_video",
    "estimate_audio_pulse_sync_offset",
    "compute_peri_event_histogram",
    "render_peth_svg",
    "write_peth_svg",
    "write_peth_csv",
]


def _external_data_error(message: str) -> Exception:
    from annolid.behavior.external_data import ExternalDataError

    return ExternalDataError(message)


def _xml_escape(text: object) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


@dataclass(frozen=True)
class ClockSyncFit:
    """Linear clock alignment mapping video timestamps to external hardware clock."""

    offset_s: float
    drift_scale: float
    drift_ppm: float
    matched_events: int
    rmse_ms: float
    max_residual_ms: float

    def video_to_external(self, video_t: np.ndarray | float) -> np.ndarray | float:
        return self.drift_scale * video_t + self.offset_s

    def external_to_video(self, external_t: np.ndarray | float) -> np.ndarray | float:
        if not math.isfinite(float(self.drift_scale)) or float(self.drift_scale) <= 0.0:
            raise _external_data_error(
                f"Invalid clock drift_scale={self.drift_scale!r}; expected positive finite value."
            )
        return (external_t - self.offset_s) / self.drift_scale

    def to_dict(self) -> Dict[str, Any]:
        return {
            "offset_s": round(float(self.offset_s), 6),
            "drift_scale": round(float(self.drift_scale), 9),
            "drift_ppm": round(float(self.drift_ppm), 3),
            "matched_events": int(self.matched_events),
            "rmse_ms": round(float(self.rmse_ms), 4),
            "max_residual_ms": round(float(self.max_residual_ms), 4),
        }


def estimate_sync_offset_and_drift(
    video_event_times_s: Sequence[float],
    external_event_times_s: Sequence[float],
) -> ClockSyncFit:
    """Fit ``t_ext = drift_scale * t_vid + offset_s`` from matched LED/TTL/audio sync pulses."""
    vt = np.asarray(video_event_times_s, dtype=np.float64)
    et = np.asarray(external_event_times_s, dtype=np.float64)
    if vt.ndim != 1 or et.ndim != 1 or vt.size != et.size or vt.size == 0:
        raise _external_data_error(
            "video_event_times_s and external_event_times_s must be non-empty 1-D sequences of equal length."
        )
    if not (np.all(np.isfinite(vt)) and np.all(np.isfinite(et))):
        raise _external_data_error("Sync event times must all be finite.")

    if vt.size == 1 or float(np.ptp(vt)) <= 1e-9:
        offset = float(np.mean(et - vt))
        resid = (vt + offset) - et
        rmse_ms = float(np.sqrt(np.mean(resid * resid))) * 1000.0
        max_ms = float(np.max(np.abs(resid))) * 1000.0
        return ClockSyncFit(
            offset_s=offset,
            drift_scale=1.0,
            drift_ppm=0.0,
            matched_events=int(vt.size),
            rmse_ms=rmse_ms,
            max_residual_ms=max_ms,
        )

    # Mean-center before OLS to prevent catastrophic cancellation on Unix epoch timestamps.
    vt_mean = float(np.mean(vt))
    et_mean = float(np.mean(et))
    vt_c = vt - vt_mean
    et_c = et - et_mean
    denom = float(np.dot(vt_c, vt_c))
    if not math.isfinite(denom) or denom <= 1e-18:
        slope_f = 1.0
        intercept_f = et_mean - vt_mean
    else:
        slope_f = float(np.dot(vt_c, et_c) / denom)
        intercept_f = et_mean - slope_f * vt_mean
    if not math.isfinite(slope_f) or slope_f <= 0.0:
        raise _external_data_error(
            f"Degenerate clock drift fit (slope={slope_f!r}); check pulse ordering."
        )
    pred = slope_f * vt + intercept_f
    resid = pred - et
    rmse_ms = float(np.sqrt(np.mean(resid * resid))) * 1000.0
    max_ms = float(np.max(np.abs(resid))) * 1000.0
    return ClockSyncFit(
        offset_s=intercept_f,
        drift_scale=slope_f,
        drift_ppm=(slope_f - 1.0) * 1_000_000.0,
        matched_events=int(vt.size),
        rmse_ms=rmse_ms,
        max_residual_ms=max_ms,
    )


@dataclass(frozen=True)
class SyncLedPulseReport:
    """Detected optical Sync LED pulse onsets from a video ROI and optional TTL clock fit."""

    video_path: str
    roi_xywh: Tuple[int, int, int, int]
    fps: float
    frames_sampled: int
    threshold_luminance: float
    pulse_frames: Tuple[int, ...]
    pulse_times_s: Tuple[float, ...]
    clock_fit: Optional[ClockSyncFit] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "annolid_sync_led_pulses/v1",
            "video_path": self.video_path,
            "roi_xywh": list(self.roi_xywh),
            "fps": round(float(self.fps), 4),
            "frames_sampled": int(self.frames_sampled),
            "threshold_luminance": round(float(self.threshold_luminance), 3),
            "pulse_count": len(self.pulse_times_s),
            "pulse_frames": list(self.pulse_frames),
            "pulse_times_s": [round(float(t), 6) for t in self.pulse_times_s],
            "clock_fit": self.clock_fit.to_dict()
            if self.clock_fit is not None
            else None,
        }


def extract_sync_led_pulses_from_video(
    video_path: Path | str,
    roi_xywh: Tuple[int, int, int, int],
    *,
    threshold: Optional[float] = None,
    min_refractory_frames: int = 2,
    fps_override: Optional[float] = None,
    max_frames: Optional[int] = None,
    external_ttl_times_s: Optional[Sequence[float]] = None,
) -> SyncLedPulseReport:
    """Extract rising-edge optical Sync LED pulse times from a video ROI (plus optional TTL fit)."""
    import cv2

    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")
    x, y, w, h = (int(v) for v in roi_xywh)
    if w <= 0 or h <= 0:
        raise _external_data_error("Sync LED ROI width and height must be positive.")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise _external_data_error(
            f"Unable to open video for LED pulse detection: {vpath}"
        )

    try:
        fps = (
            float(fps_override)
            if (
                fps_override is not None
                and math.isfinite(float(fps_override))
                and float(fps_override) > 0.0
            )
            else float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        )
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0

        lum_vals: List[float] = []
        frame_idx = 0
        limit = (
            int(max_frames)
            if (max_frames is not None and int(max_frames) > 0)
            else None
        )
        while True:
            if limit is not None and frame_idx >= limit:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            fh, fw = frame.shape[:2]
            if x >= fw or y >= fh or (x + w) <= 0 or (y + h) <= 0:
                raise _external_data_error(
                    f"Sync LED ROI {(x, y, w, h)} lies outside frame bounds ({fw}x{fh})."
                )
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(fw, x + w)
            y1 = min(fh, y + h)
            patch = frame[y0:y1, x0:x1]
            lum_vals.append(float(np.mean(patch)))
            frame_idx += 1
    finally:
        cap.release()

    if not lum_vals:
        raise _external_data_error(f"Video contains no readable frames: {vpath}")

    arr = np.asarray(lum_vals, dtype=np.float64)
    if threshold is not None and math.isfinite(float(threshold)):
        thr = float(threshold)
    else:
        lo = float(np.percentile(arr, 10.0))
        hi = float(np.max(arr))
        if hi - lo < 5.0:
            thr = hi + 1.0
        else:
            thr = 0.5 * (lo + hi)

    high = arr >= thr
    pulse_frames: List[int] = []
    min_gap = max(1, int(min_refractory_frames))
    last_f = -min_gap - 1
    for i in range(arr.size):
        is_rise = bool(high[i]) and (i > 0 and not bool(high[i - 1]))
        if is_rise and (i - last_f) >= min_gap:
            pulse_frames.append(i)
            last_f = i

    pulse_times = tuple(float(f) / fps for f in pulse_frames)
    fit: Optional[ClockSyncFit] = None
    if external_ttl_times_s is not None and len(pulse_times) >= 1:
        ext_list = [float(t) for t in external_ttl_times_s]
        if len(pulse_times) != len(ext_list):
            logger.warning(
                "Detected %d optical LED pulses but received %d external TTL timestamps; "
                "fitting on first %d matched pairs.",
                len(pulse_times),
                len(ext_list),
                min(len(pulse_times), len(ext_list)),
            )
        n_match = min(len(pulse_times), len(ext_list))
        if n_match >= 1:
            fit = estimate_sync_offset_and_drift(
                pulse_times[:n_match], ext_list[:n_match]
            )

    return SyncLedPulseReport(
        video_path=str(vpath),
        roi_xywh=(x, y, w, h),
        fps=fps,
        frames_sampled=int(arr.size),
        threshold_luminance=thr,
        pulse_frames=tuple(pulse_frames),
        pulse_times_s=pulse_times,
        clock_fit=fit,
    )


def _to_mono_signal_1d(signal: np.ndarray) -> np.ndarray:
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=-1)
    elif arr.ndim > 2:
        arr = arr.ravel()
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.reshape(-1)


def estimate_audio_pulse_sync_offset(
    signal_a: np.ndarray,
    sr_a: float,
    signal_b: np.ndarray,
    sr_b: float,
    *,
    envelope_hz: float = 200.0,
    max_lag_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Estimate lag ``offset_s`` (``t_b ≈ t_a + offset_s``) via FFT envelope cross-correlation.

    Designed for aligning camera audio claps, tone bursts, or TTL audio pulses against
    a secondary camera or electrophysiology/photometry audio channel in pure NumPy.
    """
    a = _to_mono_signal_1d(signal_a)
    b = _to_mono_signal_1d(signal_b)
    sra = float(sr_a)
    srb = float(sr_b)
    raw_env_hz = float(envelope_hz)
    if (
        a.size < 4
        or b.size < 4
        or not math.isfinite(sra)
        or not math.isfinite(srb)
        or sra <= 0.0
        or srb <= 0.0
        or not math.isfinite(raw_env_hz)
        or raw_env_hz <= 0.0
    ):
        raise _external_data_error(
            "Both audio signals must be non-empty with positive finite sample rates."
        )

    env_hz = max(10.0, min(raw_env_hz, sra, srb))

    def _to_envelope(x: np.ndarray, sr: float) -> np.ndarray:
        # Compute local RMS over exact fractional bin boundaries (k * sr / env_hz)
        # so mismatched sample rates (e.g. 44.1 kHz vs 48 kHz) share identical env_hz
        # with zero clock drift and never fail on short clips.
        duration_s = float(x.size) / sr
        n_bins = max(2, int(math.floor(duration_s * env_hz)))
        if n_bins > x.size:
            # Very short signal: interpolate magnitude envelope onto exact env_hz grid
            t_src = np.arange(x.size, dtype=np.float64) / sr
            t_dst = np.linspace(0.0, max(t_src[-1], 1.0 / env_hz), n_bins)
            env = np.interp(t_dst, t_src, np.abs(x))
        else:
            edges = np.linspace(0.0, float(n_bins) * (sr / env_hz), n_bins + 1)
            starts = np.clip(np.floor(edges[:-1]).astype(np.int64), 0, x.size - 1)
            ends = np.clip(np.floor(edges[1:]).astype(np.int64), starts + 1, x.size)
            sq = x * x
            csum = np.empty(x.size + 1, dtype=np.float64)
            csum[0] = 0.0
            np.cumsum(sq, out=csum[1:])
            counts = np.maximum(1, ends - starts)
            env = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / counts))
        env = env - float(np.mean(env))
        sd = float(np.std(env))
        return env / sd if sd > 1e-12 else np.zeros_like(env)

    ea = _to_envelope(a, sra)
    eb = _to_envelope(b, srb)
    norm_a = float(np.linalg.norm(ea))
    norm_b = float(np.linalg.norm(eb))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return {
            "schema": "annolid_audio_pulse_sync/v1",
            "offset_s": 0.0,
            "peak_correlation": 0.0,
            "envelope_hz": round(env_hz, 3),
            "lag_bins": 0,
        }

    n_fft = 1 << int(math.ceil(math.log2(max(2, ea.size + eb.size - 1))))
    fa = np.fft.rfft(ea, n=n_fft)
    fb = np.fft.rfft(eb, n=n_fft)
    # Cross-correlation R[lag] = sum_n ea[n] * eb[n + lag]
    cc = np.fft.irfft(np.conj(fa) * fb, n=n_fft)
    # Re-order lags into [-(ea.size-1) .. +(eb.size-1)]
    neg_len = ea.size - 1
    pos_len = eb.size
    cc_ordered = np.concatenate([cc[n_fft - neg_len :], cc[:pos_len]])
    lags = np.arange(-neg_len, pos_len, dtype=np.int64)

    if (
        max_lag_s is not None
        and math.isfinite(float(max_lag_s))
        and float(max_lag_s) > 0.0
    ):
        max_bins = int(round(float(max_lag_s) * env_hz))
        mask = np.abs(lags) <= max_bins
        if np.any(mask):
            cc_ordered = cc_ordered[mask]
            lags = lags[mask]

    best_i = int(np.argmax(cc_ordered))
    best_lag_bins = int(lags[best_i])
    denom = max(1e-12, norm_a * norm_b)
    peak_corr = float(cc_ordered[best_i]) / denom
    # Sub-bin parabolic interpolation around peak
    sub_shift = 0.0
    if 0 < best_i < cc_ordered.size - 1:
        y_l, y_c, y_r = (
            float(cc_ordered[best_i - 1]),
            float(cc_ordered[best_i]),
            float(cc_ordered[best_i + 1]),
        )
        d_parab = y_l - 2.0 * y_c + y_r
        if abs(d_parab) > 1e-12:
            sub_shift = float(np.clip(0.5 * (y_l - y_r) / d_parab, -0.5, 0.5))

    offset_s = (float(best_lag_bins) + sub_shift) / env_hz
    return {
        "schema": "annolid_audio_pulse_sync/v1",
        "offset_s": round(offset_s, 6),
        "peak_correlation": round(float(np.clip(peak_corr, -1.0, 1.0)), 6),
        "envelope_hz": round(env_hz, 3),
        "lag_bins": best_lag_bins,
    }


@dataclass(frozen=True)
class PeriEventHistogramResult:
    """Event-locked peri-event trace statistics, trial matrix, and permutation null band."""

    stream_label: str
    behavior: str
    subject: Optional[str]
    align_to: str
    n_trials: int
    zscore_baseline: bool
    baseline_window_s: Optional[Tuple[float, float]]
    bin_centers_s: np.ndarray
    mean_trace: np.ndarray
    sem_trace: np.ndarray
    trial_matrix: np.ndarray
    trial_anchor_times_s: np.ndarray
    trial_durations_s: np.ndarray
    perm_ci_low: Optional[np.ndarray]
    perm_ci_high: Optional[np.ndarray]
    significant_bins: np.ndarray
    post_auc: float
    peak_value: float
    peak_latency_s: float
    n_permutations: int
    perm_p_values: Optional[np.ndarray] = None
    perm_q_values_bh: Optional[np.ndarray] = None
    significant_bins_fdr: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        def _clean_arr(arr: Optional[np.ndarray]) -> Optional[List[Optional[float]]]:
            if arr is None:
                return None
            return [
                round(float(v), 6) if math.isfinite(float(v)) else None
                for v in arr.tolist()
            ]

        return {
            "schema": "peri_event_histogram/v1",
            "stream_label": self.stream_label,
            "behavior": self.behavior,
            "subject": self.subject,
            "align_to": self.align_to,
            "n_trials": int(self.n_trials),
            "zscore_baseline": bool(self.zscore_baseline),
            "baseline_window_s": (
                [float(self.baseline_window_s[0]), float(self.baseline_window_s[1])]
                if self.baseline_window_s is not None
                else None
            ),
            "n_permutations": int(self.n_permutations),
            "post_auc": round(float(self.post_auc), 6)
            if math.isfinite(self.post_auc)
            else None,
            "peak_value": round(float(self.peak_value), 6)
            if math.isfinite(self.peak_value)
            else None,
            "peak_latency_s": round(float(self.peak_latency_s), 6)
            if math.isfinite(self.peak_latency_s)
            else None,
            "significant_bin_count": int(np.sum(self.significant_bins)),
            "bin_centers_s": _clean_arr(self.bin_centers_s),
            "mean_trace": _clean_arr(self.mean_trace),
            "sem_trace": _clean_arr(self.sem_trace),
            "perm_ci_low": _clean_arr(self.perm_ci_low),
            "perm_ci_high": _clean_arr(self.perm_ci_high),
            "significant_bins": [bool(x) for x in self.significant_bins.tolist()],
            "perm_p_values": _clean_arr(self.perm_p_values),
            "perm_q_values_bh": _clean_arr(self.perm_q_values_bh),
            "significant_bins_fdr": (
                [bool(x) for x in self.significant_bins_fdr.tolist()]
                if self.significant_bins_fdr is not None
                else None
            ),
        }


def compute_peri_event_histogram(
    stream: "LoadedExternalStream",
    intervals: Iterable[BehaviorInterval],
    *,
    behavior: Optional[str] = None,
    subject: Optional[str] = None,
    align_to: str = "onset",
    pre_s: float = 5.0,
    post_s: float = 10.0,
    bin_s: float = 0.1,
    baseline_window: Optional[Tuple[float, float]] = None,
    zscore: bool = True,
    n_permutations: int = 200,
    seed: int = 0,
    clock_fit: Optional[ClockSyncFit] = None,
) -> PeriEventHistogramResult:
    """Compute Bento-style event-locked PETH with baseline z-scoring and circular-shift null CI."""
    align_norm = str(align_to or "onset").strip().lower()
    if align_norm not in {"onset", "offset"}:
        raise _external_data_error(
            f"align_to must be 'onset' or 'offset', got {align_to!r}."
        )
    raw_pre = float(pre_s)
    raw_post = float(post_s)
    if not (math.isfinite(raw_pre) and math.isfinite(raw_post)):
        raise _external_data_error(
            f"pre_s ({pre_s}) and post_s ({post_s}) must be finite."
        )
    pre_v = max(0.0, raw_pre)
    post_v = max(0.0, raw_post)
    step_v = float(bin_s)
    if not math.isfinite(step_v) or step_v <= 0.0:
        raise _external_data_error(f"bin_s must be positive, got {bin_s!r}.")
    if pre_v + post_v <= 0.0:
        raise _external_data_error("PETH window pre_s + post_s must be positive.")
    est_bins = int(round((pre_v + post_v) / step_v)) + 1
    if est_bins > 50_000:
        raise _external_data_error(
            f"PETH bin count ({est_bins}) exceeds safe limit (50000); increase bin_s."
        )

    beh_filter = str(behavior).strip().lower() if behavior else None
    subj_filter = str(subject).strip().lower() if subject else None

    matched: List[BehaviorInterval] = []
    for iv in intervals:
        if beh_filter is not None and str(iv.behavior).strip().lower() != beh_filter:
            continue
        if subj_filter is not None and str(iv.subject).strip().lower() != subj_filter:
            continue
        matched.append(iv)

    if not matched:
        raise _external_data_error(
            f"No behavior events matched filter (behavior={behavior!r}, subject={subject!r})."
        )

    eff_beh = behavior or (
        matched[0].behavior
        if len({iv.behavior for iv in matched}) == 1
        else "all_behaviors"
    )
    if clock_fit is not None:
        eff_t = np.asarray(
            clock_fit.external_to_video(stream.times_raw), dtype=np.float64
        )
    else:
        eff_t = stream.times_raw + float(stream.spec.time_offset_s)
    vals = np.asarray(stream.values, dtype=np.float64)
    if eff_t.size < 2:
        raise _external_data_error(
            "External stream requires at least 2 samples for PETH."
        )

    # Ensure ascending order for np.interp
    order = np.argsort(eff_t, kind="mergesort")
    eff_t = eff_t[order]
    vals = vals[order]
    t_min, t_max = float(eff_t[0]), float(eff_t[-1])

    n_bins = max(2, int(round((pre_v + post_v) / step_v)) + 1)
    bin_centers = np.linspace(-pre_v, post_v, n_bins, dtype=np.float64)

    if baseline_window is not None:
        b0, b1 = float(baseline_window[0]), float(baseline_window[1])
    elif pre_v > 0.0:
        b0, b1 = -pre_v, 0.0
    else:
        b0, b1 = float(bin_centers[0]), float(bin_centers[min(2, n_bins - 1)])
    base_mask = (bin_centers >= min(b0, b1)) & (bin_centers <= max(b0, b1))
    if not np.any(base_mask):
        base_mask[0] = True

    global_std = float(np.nanstd(vals))
    if not math.isfinite(global_std) or global_std <= 1e-12:
        global_std = 1.0

    anchors = np.array(
        [float(iv.start if align_norm == "onset" else iv.end) for iv in matched],
        dtype=np.float64,
    )
    durations = np.array(
        [max(0.0, float(iv.end) - float(iv.start)) for iv in matched],
        dtype=np.float64,
    )

    # Precompute interpolation gather indices once across all trials so circular-shift
    # permutations execute via one vectorized gather instead of O(n_perm * n_trials) binary searches.
    q_grid = anchors[:, None] + bin_centers[None, :]
    in_range_grid = (q_grid >= t_min) & (q_grid <= t_max)
    q_clipped = np.clip(q_grid, t_min, t_max)
    right_idx = np.searchsorted(eff_t, q_clipped, side="left")
    right_idx = np.clip(right_idx, 1, eff_t.size - 1)
    left_idx = right_idx - 1
    t_left = eff_t[left_idx]
    t_right = eff_t[right_idx]
    dt_grid = t_right - t_left
    alpha_grid = np.where(
        dt_grid > 1e-12,
        np.clip(
            (q_clipped - t_left) / np.where(dt_grid > 1e-12, dt_grid, 1.0), 0.0, 1.0
        ),
        0.0,
    )

    def _extract_matrix(
        signal_vals: np.ndarray,
        *,
        l_idx: np.ndarray = left_idx,
        r_idx: np.ndarray = right_idx,
        alpha: np.ndarray = alpha_grid,
        in_rng: np.ndarray = in_range_grid,
    ) -> np.ndarray:
        interp_vals = signal_vals[l_idx] + alpha * (
            signal_vals[r_idx] - signal_vals[l_idx]
        )
        mat = np.where(in_rng, interp_vals, np.nan)
        if zscore:
            b_mat = mat[:, base_mask]
            b_fin = np.isfinite(b_mat)
            b_cnt = np.sum(b_fin, axis=1)
            has_base = b_cnt >= 1
            if np.any(has_base):
                b_sum = np.sum(np.where(b_fin, b_mat, 0.0), axis=1)
                mu = np.where(has_base, b_sum / np.maximum(b_cnt, 1), 0.0)
                b_diff = np.where(b_fin, b_mat - mu[:, None], 0.0)
                sd = np.where(
                    b_cnt >= 2,
                    np.sqrt(np.sum(b_diff * b_diff, axis=1) / np.maximum(b_cnt - 1, 1)),
                    0.0,
                )
                sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, global_std)
                mat[has_base] = (mat[has_base] - mu[has_base, None]) / sd[
                    has_base, None
                ]
        return mat

    trial_mat = _extract_matrix(vals)
    valid_rows = np.any(np.isfinite(trial_mat), axis=1)
    if not np.any(valid_rows):
        raise _external_data_error(
            "None of the matched behavior events overlap the external stream time range."
        )
    trial_mat = trial_mat[valid_rows]
    anchors = anchors[valid_rows]
    durations = durations[valid_rows]
    left_idx = left_idx[valid_rows]
    right_idx = right_idx[valid_rows]
    alpha_grid = alpha_grid[valid_rows]
    in_range_grid = in_range_grid[valid_rows]
    n_trials = int(trial_mat.shape[0])

    # Sort trials by bout duration ascending for readable heatmap visualization
    sort_idx = np.argsort(durations, kind="mergesort")
    trial_mat = trial_mat[sort_idx]
    anchors = anchors[sort_idx]
    durations = durations[sort_idx]
    left_idx = left_idx[sort_idx]
    right_idx = right_idx[sort_idx]
    alpha_grid = alpha_grid[sort_idx]
    in_range_grid = in_range_grid[sort_idx]

    finite_mask = np.isfinite(trial_mat)
    counts = np.sum(finite_mask, axis=0)
    safe_vals = np.where(finite_mask, trial_mat, 0.0)
    mean_trace = np.where(
        counts > 0, np.sum(safe_vals, axis=0) / np.maximum(counts, 1), np.nan
    )
    centered = np.where(
        finite_mask, trial_mat - np.where(counts > 0, mean_trace, 0.0)[None, :], 0.0
    )
    std_trace = np.where(
        counts >= 2,
        np.sqrt(np.sum(centered * centered, axis=0) / np.maximum(counts - 1, 1)),
        0.0,
    )
    sem_trace = np.where(counts >= 2, std_trace / np.sqrt(np.maximum(counts, 1)), 0.0)

    # Circular-shift permutation null envelope (preserves signal autocorrelation)
    n_perm = max(0, int(n_permutations))
    perm_low: Optional[np.ndarray] = None
    perm_high: Optional[np.ndarray] = None
    perm_p_values: Optional[np.ndarray] = None
    perm_q_values_bh: Optional[np.ndarray] = None
    sig_bins = np.zeros(n_bins, dtype=bool)
    sig_bins_fdr: Optional[np.ndarray] = None
    if n_perm >= 10 and vals.size >= 4:
        from annolid.behavior.stats import benjamini_hochberg

        rng = np.random.default_rng(int(seed))
        null_means = np.full((n_perm, n_bins), np.nan, dtype=np.float64)
        min_shift = max(1, vals.size // 20)
        max_shift = max(min_shift + 1, vals.size - min_shift)
        for pi in range(n_perm):
            shift = int(rng.integers(min_shift, max_shift))
            rolled = np.roll(vals, shift)
            p_mat = _extract_matrix(
                rolled,
                l_idx=left_idx,
                r_idx=right_idx,
                alpha=alpha_grid,
                in_rng=in_range_grid,
            )
            p_fin = np.isfinite(p_mat)
            p_cnt = np.sum(p_fin, axis=0)
            p_sum = np.sum(np.where(p_fin, p_mat, 0.0), axis=0)
            null_means[pi] = np.where(p_cnt > 0, p_sum / np.maximum(p_cnt, 1), np.nan)
        perm_low = np.full(n_bins, np.nan, dtype=np.float64)
        perm_high = np.full(n_bins, np.nan, dtype=np.float64)
        perm_p_values = np.full(n_bins, np.nan, dtype=np.float64)
        perm_q_values_bh = np.full(n_bins, np.nan, dtype=np.float64)
        valid_cols = np.any(np.isfinite(null_means), axis=0)
        if np.any(valid_cols):
            perm_low[valid_cols] = np.nanpercentile(
                null_means[:, valid_cols], 2.5, axis=0
            )
            perm_high[valid_cols] = np.nanpercentile(
                null_means[:, valid_cols], 97.5, axis=0
            )
            tested_indices: List[int] = []
            raw_p_list: List[float] = []
            for bi in range(n_bins):
                if not valid_cols[bi] or not math.isfinite(float(mean_trace[bi])):
                    continue
                col_null = null_means[:, bi]
                col_null = col_null[np.isfinite(col_null)]
                if col_null.size == 0:
                    continue
                null_center = float(np.mean(col_null))
                obs_dev = abs(float(mean_trace[bi]) - null_center)
                exceed = int(np.sum(np.abs(col_null - null_center) >= obs_dev - 1e-12))
                p_emp = float(exceed + 1) / float(col_null.size + 1)
                perm_p_values[bi] = p_emp
                tested_indices.append(bi)
                raw_p_list.append(p_emp)
            if tested_indices:
                q_vals = benjamini_hochberg(raw_p_list)
                for bi, qv in zip(tested_indices, q_vals):
                    perm_q_values_bh[bi] = float(qv)
        sig_bins = (
            np.isfinite(mean_trace)
            & np.isfinite(perm_low)
            & np.isfinite(perm_high)
            & ((mean_trace > perm_high) | (mean_trace < perm_low))
        )
        sig_bins_fdr = np.isfinite(perm_q_values_bh) & (perm_q_values_bh < 0.05)

    post_mask = (bin_centers >= 0.0) & np.isfinite(mean_trace)
    if np.any(post_mask):
        post_t = bin_centers[post_mask]
        post_y = mean_trace[post_mask]
        post_auc = (
            float(np.trapezoid(post_y, post_t))
            if hasattr(np, "trapezoid")
            else float(np.trapz(post_y, post_t))
        )
        peak_i = int(np.argmax(np.abs(post_y)))
        peak_val = float(post_y[peak_i])
        peak_lat = float(post_t[peak_i])
    else:
        post_auc = 0.0
        peak_val = 0.0
        peak_lat = 0.0

    return PeriEventHistogramResult(
        stream_label=stream.label,
        behavior=str(eff_beh),
        subject=subject,
        align_to=align_norm,
        n_trials=n_trials,
        zscore_baseline=bool(zscore),
        baseline_window_s=(b0, b1) if zscore else None,
        bin_centers_s=bin_centers,
        mean_trace=mean_trace,
        sem_trace=sem_trace,
        trial_matrix=trial_mat,
        trial_anchor_times_s=anchors,
        trial_durations_s=durations,
        perm_ci_low=perm_low,
        perm_ci_high=perm_high,
        significant_bins=sig_bins,
        post_auc=post_auc,
        peak_value=peak_val,
        peak_latency_s=peak_lat,
        n_permutations=n_perm,
        perm_p_values=perm_p_values,
        perm_q_values_bh=perm_q_values_bh,
        significant_bins_fdr=sig_bins_fdr,
    )


def _diverging_heat_color(norm_val: float) -> str:
    """Map normalized value in [-1, 1] to a clean blue -> white -> red hex color."""
    v = max(-1.0, min(1.0, float(norm_val)))
    if v >= 0.0:
        r = int(round(255 - 35 * v))
        g = int(round(255 - 217 * v))
        b = int(round(255 - 217 * v))
    else:
        u = -v
        r = int(round(255 - 218 * u))
        g = int(round(255 - 156 * u))
        b = int(round(255 - 20 * u))
    return f"#{r:02x}{g:02x}{b:02x}"


def render_peth_svg(
    result: PeriEventHistogramResult,
    *,
    title: Optional[str] = None,
    width: int = 920,
    height: int = 440,
) -> str:
    """Render a deterministic dual-panel SVG (trial heatmap + mean ± SEM & permutation band)."""
    t = result.bin_centers_s
    if t.size == 0:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 120" width="{width}" height="120">'
            f'<rect width="{width}" height="120" fill="#ffffff"/>'
            f'<text x="{width / 2:.1f}" y="65" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#64748b">Empty peri-event histogram.</text>'
            "</svg>"
        )
    y = result.mean_trace
    sem = result.sem_trace
    t0, t1 = float(t[0]), float(t[-1])
    span = max(1e-6, t1 - t0)

    left_pad = 64.0
    right_pad = 24.0
    top_pad = 44.0
    gap = 28.0
    bottom_pad = 38.0
    plot_w = max(120.0, float(width) - left_pad - right_pad)
    avail_h = max(160.0, float(height) - top_pad - gap - bottom_pad)
    heat_h = avail_h * 0.44
    trace_top = top_pad + heat_h + gap
    trace_h = avail_h - heat_h

    def _x_of(tv: float) -> float:
        return left_pad + ((tv - t0) / span) * plot_w

    finite_y = y[np.isfinite(y)]
    y_candidates = [finite_y]
    if finite_y.size > 0:
        y_candidates.append((y + sem)[np.isfinite(y + sem)])
        y_candidates.append((y - sem)[np.isfinite(y - sem)])
    if result.perm_ci_low is not None:
        y_candidates.append(result.perm_ci_low[np.isfinite(result.perm_ci_low)])
    if result.perm_ci_high is not None:
        y_candidates.append(result.perm_ci_high[np.isfinite(result.perm_ci_high)])
    non_empty = [arr for arr in y_candidates if arr.size > 0]
    if non_empty:
        all_y = np.concatenate(non_empty)
        y_min = float(np.min(all_y))
        y_max = float(np.max(all_y))
    else:
        y_min, y_max = -1.0, 1.0
    if abs(y_max - y_min) <= 1e-9:
        y_min -= 1.0
        y_max += 1.0
    pad_y = 0.08 * (y_max - y_min)
    y_min -= pad_y
    y_max += pad_y

    def _y_of(yv: float) -> float:
        return trace_top + (1.0 - (yv - y_min) / (y_max - y_min)) * trace_h

    hdr = (
        title
        or f"PETH: {result.stream_label} aligned to {result.behavior} ({result.align_to}, n={result.n_trials})"
    )
    unit_lbl = "z-score" if result.zscore_baseline else "value"

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left_pad:.1f}" y="24" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="600" fill="#0f172a">{_xml_escape(hdr)}</text>',
        f'<text x="{left_pad + plot_w:.1f}" y="24" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#475569">Post AUC: {result.post_auc:.2f} · Peak: {result.peak_value:.2f} @ {result.peak_latency_s:.2f}s</text>',
        f'<rect x="{left_pad:.1f}" y="{top_pad:.1f}" width="{plot_w:.1f}" height="{heat_h:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    # Top panel: trial-by-trial heatmap (downsample columns if >150 bins for crisp SVG size)
    mat = result.trial_matrix
    n_rows, n_cols = mat.shape
    finite_mat = mat[np.isfinite(mat)]
    v_abs = float(np.percentile(np.abs(finite_mat), 98)) if finite_mat.size > 0 else 1.0
    v_abs = max(v_abs, 1e-6)
    col_step = max(1, n_cols // 140)
    row_step = max(1, n_rows // 200)
    row_indices = list(range(0, n_rows, row_step))
    row_h = heat_h / max(1, len(row_indices))
    col_starts = list(range(0, n_cols, col_step))
    dt_bin = (span / max(1, n_cols - 1)) if n_cols > 1 else span
    for disp_r, r_idx in enumerate(row_indices):
        ry = top_pad + disp_r * row_h
        for c_start in col_starts:
            c_end = min(n_cols, c_start + col_step)
            chunk = mat[r_idx, c_start:c_end]
            fin_chunk = chunk[np.isfinite(chunk)]
            if fin_chunk.size == 0:
                continue
            val = float(np.mean(fin_chunk))
            col_hex = _diverging_heat_color(val / v_abs)
            t_lo = max(t0, float(t[c_start]) - 0.5 * dt_bin)
            t_hi = min(t1, float(t[c_end - 1]) + 0.5 * dt_bin)
            rx = _x_of(t_lo)
            cw = max(1.0, _x_of(t_hi) - rx)
            svg.append(
                f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{cw + 0.4:.1f}" height="{row_h + 0.4:.1f}" fill="{col_hex}"/>'
            )
        # Overlay bout duration tick marker on heatmap row (onset -> +dur, offset -> -dur)
        if r_idx < result.trial_durations_s.size:
            dur_r = float(result.trial_durations_s[r_idx])
            mark_t = dur_r if result.align_to == "onset" else -dur_r
            if t0 <= mark_t <= t1 and dur_r > 0.0:
                mx = _x_of(mark_t)
                svg.append(
                    f'<line x1="{mx:.1f}" y1="{ry:.1f}" x2="{mx:.1f}" y2="{ry + row_h:.1f}" '
                    f'stroke="#0f172a" stroke-width="1.4" opacity="0.85"/>'
                )

    svg.append(
        f'<text x="{left_pad - 6:.1f}" y="{top_pad + heat_h * 0.5:.1f}" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">Trials ({n_rows})</text>'
    )

    # Bottom panel: mean ± SEM and permutation null band
    svg.append(
        f'<rect x="{left_pad:.1f}" y="{trace_top:.1f}" width="{plot_w:.1f}" height="{trace_h:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    if y_min <= 0.0 <= y_max:
        z_y = _y_of(0.0)
        svg.append(
            f'<line x1="{left_pad:.1f}" y1="{z_y:.1f}" x2="{left_pad + plot_w:.1f}" y2="{z_y:.1f}" stroke="#cbd5e1" stroke-width="1"/>'
        )

    if result.perm_ci_low is not None and result.perm_ci_high is not None:
        p_valid = np.isfinite(result.perm_ci_low) & np.isfinite(result.perm_ci_high)
        if np.sum(p_valid) >= 2:
            ts_p = t[p_valid]
            hi_p = result.perm_ci_high[p_valid]
            lo_p = result.perm_ci_low[p_valid]
            poly_pts = " ".join(
                [
                    f"{_x_of(float(tx)):.1f},{_y_of(float(vy)):.1f}"
                    for tx, vy in zip(ts_p, hi_p)
                ]
                + [
                    f"{_x_of(float(tx)):.1f},{_y_of(float(vy)):.1f}"
                    for tx, vy in zip(ts_p[::-1], lo_p[::-1])
                ]
            )
            svg.append(
                f'<polygon points="{poly_pts}" fill="#94a3b8" fill-opacity="0.22"/>'
            )

    valid_m = np.isfinite(y)
    if np.sum(valid_m) >= 2:
        ts_m = t[valid_m]
        ys_m = y[valid_m]
        sems_m = np.where(np.isfinite(sem[valid_m]), sem[valid_m], 0.0)
        ribbon_pts = " ".join(
            [
                f"{_x_of(float(tx)):.1f},{_y_of(float(vy + sv)):.1f}"
                for tx, vy, sv in zip(ts_m, ys_m, sems_m)
            ]
            + [
                f"{_x_of(float(tx)):.1f},{_y_of(float(vy - sv)):.1f}"
                for tx, vy, sv in zip(ts_m[::-1], ys_m[::-1], sems_m[::-1])
            ]
        )
        svg.append(
            f'<polygon points="{ribbon_pts}" fill="#2563eb" fill-opacity="0.24"/>'
        )
        line_pts = " ".join(
            f"{_x_of(float(tx)):.1f},{_y_of(float(vy)):.1f}"
            for tx, vy in zip(ts_m, ys_m)
        )
        svg.append(
            f'<polyline fill="none" stroke="#2563eb" stroke-width="2.0" points="{line_pts}"/>'
        )

    # Highlight statistically significant time bins above the trace
    if np.any(result.significant_bins):
        bin_w = plot_w / max(1, t.size)
        for idx in np.flatnonzero(result.significant_bins).tolist():
            sx = _x_of(float(t[idx])) - bin_w * 0.5
            svg.append(
                f'<rect x="{max(left_pad, sx):.1f}" y="{trace_top + 2.0:.1f}" width="{max(2.0, bin_w):.1f}" height="4.0" fill="#dc2626"/>'
            )

    # Event alignment line at t = 0
    if t0 <= 0.0 <= t1:
        x0 = _x_of(0.0)
        svg.append(
            f'<line x1="{x0:.1f}" y1="{top_pad:.1f}" x2="{x0:.1f}" y2="{top_pad + heat_h:.1f}" stroke="#0f172a" stroke-width="1.4" stroke-dasharray="4,3"/>'
        )
        svg.append(
            f'<line x1="{x0:.1f}" y1="{trace_top:.1f}" x2="{x0:.1f}" y2="{trace_top + trace_h:.1f}" stroke="#0f172a" stroke-width="1.4" stroke-dasharray="4,3"/>'
        )

    # Axis ticks
    for frac in (0.0, 0.5, 1.0):
        vy = trace_top + (1.0 - frac) * trace_h
        v_lbl = y_min + frac * (y_max - y_min)
        svg.append(
            f'<text x="{left_pad - 6:.1f}" y="{vy + 3.5:.1f}" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">{v_lbl:.2f}</text>'
        )
    svg.append(
        f'<text x="14" y="{trace_top + trace_h * 0.5:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">{_xml_escape(unit_lbl)}</text>'
    )
    for ti in range(6):
        frac = ti / 5.0
        tx = left_pad + frac * plot_w
        t_lbl = t0 + frac * span
        svg.append(
            f'<text x="{tx:.1f}" y="{trace_top + trace_h + 16:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">{t_lbl:+.1f}s</text>'
        )
    svg.append("</svg>")
    return "\n".join(svg)


def write_peth_svg(
    result: PeriEventHistogramResult,
    output_path: Path | str,
    **kwargs: Any,
) -> Path:
    dst = Path(output_path)
    atomic_write_text(dst, render_peth_svg(result, **kwargs), encoding="utf-8")
    return dst


def write_peth_csv(
    result: PeriEventHistogramResult,
    output_path: Path | str,
) -> Path:
    """Export PETH time bins, mean, SEM, permutation CI bounds, and significance flags to CSV."""
    import io as _io

    buf = _io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "time_from_event_s",
            "mean",
            "sem",
            "perm_ci_low",
            "perm_ci_high",
            "significant",
        ]
    )
    for idx in range(result.bin_centers_s.size):
        t_v = float(result.bin_centers_s[idx])
        m_v = float(result.mean_trace[idx])
        s_v = float(result.sem_trace[idx])
        lo_v = (
            float(result.perm_ci_low[idx])
            if result.perm_ci_low is not None
            else math.nan
        )
        hi_v = (
            float(result.perm_ci_high[idx])
            if result.perm_ci_high is not None
            else math.nan
        )
        writer.writerow(
            [
                f"{t_v:.4f}",
                f"{m_v:.6f}" if math.isfinite(m_v) else "",
                f"{s_v:.6f}" if math.isfinite(s_v) else "",
                f"{lo_v:.6f}" if math.isfinite(lo_v) else "",
                f"{hi_v:.6f}" if math.isfinite(hi_v) else "",
                int(bool(result.significant_bins[idx])),
            ]
        )
    dst = Path(output_path)
    atomic_write_text(dst, buf.getvalue(), encoding="utf-8")
    return dst
