"""Video timing integrity audit (VFR / dropped frames) and hardware frame-timestamp support.

Pure Python + NumPy implementation (with optional ``ffprobe`` / ``ffmpeg`` subprocesses)
that stays cleanly inside the lean ``annolid[gui]`` dependency boundary.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "VideoTimingError",
    "FrameTimestamps",
    "VideoDecodePreflightReport",
    "VideoTimingReport",
    "load_frame_timestamps_csv",
    "check_video_decode_readability",
    "inspect_video_timing",
    "convert_video_to_cfr",
]


class VideoTimingError(ValueError):
    """Raised when frame timestamps or video timing probes are invalid or unreadable."""


def _parse_iso_timestamp_s(raw: str) -> Optional[float]:
    txt = str(raw or "").strip()
    if not txt or ("-" not in txt and "T" not in txt and ":" not in txt):
        return None
    if txt.endswith("Z") or txt.endswith("z"):
        txt = txt[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(txt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return float(dt.timestamp())
    except ValueError:
        return None


def _parse_rate_fraction(raw: Any) -> Optional[float]:
    txt = str(raw or "").strip()
    if not txt or txt in {"0/0", "N/A", "nan"}:
        return None
    if "/" in txt:
        num_s, den_s = txt.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0 and math.isfinite(num / den) and num > 0:
                return num / den
        except ValueError:
            return None
        return None
    try:
        val = float(txt)
        return val if math.isfinite(val) and val > 0 else None
    except ValueError:
        return None


@dataclass(frozen=True)
class FrameTimestamps:
    """Monotonic mapping from integer video frame index to elapsed seconds."""

    frame_indices: np.ndarray
    timestamps_s: np.ndarray
    source_format: str = "generic_csv"
    source_path: Optional[str] = None

    def __post_init__(self) -> None:
        frames = np.asarray(self.frame_indices, dtype=np.int64)
        times = np.asarray(self.timestamps_s, dtype=np.float64)
        if frames.ndim != 1 or times.ndim != 1 or frames.size != times.size:
            raise VideoTimingError(
                "frame_indices and timestamps_s must be 1-D arrays of equal length."
            )
        if frames.size == 0:
            raise VideoTimingError("FrameTimestamps cannot be empty.")
        if not np.all(np.isfinite(times)):
            raise VideoTimingError("FrameTimestamps contains non-finite timestamps.")
        order = np.argsort(frames, kind="mergesort")
        frames_sorted = frames[order]
        times_sorted = times[order]
        _, unique_idx = np.unique(frames_sorted, return_index=True)
        object.__setattr__(self, "frame_indices", frames_sorted[unique_idx])
        object.__setattr__(self, "timestamps_s", times_sorted[unique_idx])

    @property
    def frame_count(self) -> int:
        return int(self.frame_indices.size)

    def effective_fps(self) -> float:
        """Return median instantaneous frame rate (Hz)."""
        if self.frame_indices.size < 2:
            return 30.0
        df = np.diff(self.frame_indices).astype(np.float64)
        dt = np.diff(self.timestamps_s)
        valid = (df > 0) & (dt > 1e-9) & np.isfinite(dt)
        if not np.any(valid):
            return 30.0
        per_frame_dt = dt[valid] / df[valid]
        med = float(np.median(per_frame_dt))
        return (1.0 / med) if med > 1e-9 else 30.0

    def time_for_frames(
        self,
        frames: Sequence[int] | np.ndarray,
        fallback_fps: float = 30.0,
    ) -> np.ndarray:
        """Return elapsed seconds for arbitrary integer frame numbers."""
        q = np.asarray(frames, dtype=np.float64)
        if q.size == 0:
            return np.empty(0, dtype=np.float64)
        ref_f = self.frame_indices.astype(np.float64)
        ref_t = self.timestamps_s
        eff_fps = max(1e-3, float(fallback_fps or self.effective_fps()))
        if ref_f.size == 1:
            return ref_t[0] + (q - ref_f[0]) / eff_fps

        out = np.interp(q, ref_f, ref_t)
        # Extrapolate linearly outside measured bounds using effective_fps
        below = q < ref_f[0]
        if np.any(below):
            out[below] = ref_t[0] + (q[below] - ref_f[0]) / eff_fps
        above = q > ref_f[-1]
        if np.any(above):
            out[above] = ref_t[-1] + (q[above] - ref_f[-1]) / eff_fps
        return out

    def time_for_frame(self, frame: int, fallback_fps: float = 30.0) -> float:
        """Return elapsed seconds for a single integer frame index."""
        return float(
            self.time_for_frames(
                np.asarray([int(frame)], dtype=np.int64),
                fallback_fps=fallback_fps,
            )[0]
        )

    def dt_for_frames(
        self,
        frames: Sequence[int] | np.ndarray,
        fallback_fps: float = 30.0,
    ) -> np.ndarray:
        """Return strictly positive time steps ``dt`` (seconds) between consecutive frames."""
        q = np.asarray(frames, dtype=np.int64)
        if q.size < 2:
            return np.empty(0, dtype=np.float64)
        eff_fps = max(1e-3, float(fallback_fps or self.effective_fps()))
        min_dt = 1.0 / max(eff_fps * 100.0, 1000.0)
        ts = self.time_for_frames(q, fallback_fps=eff_fps)
        dt = np.diff(ts)
        df = np.diff(q).astype(np.float64)
        fallback_dt = np.maximum(df / eff_fps, 1.0 / eff_fps)
        return np.where(np.isfinite(dt) & (dt > min_dt), dt, fallback_dt)

    def dropped_frame_gaps(self, gap_factor: float = 1.5) -> List[Dict[str, Any]]:
        """Detect frame intervals exceeding ``gap_factor * median_dt``."""
        if self.frame_indices.size < 3:
            return []
        dt = np.diff(self.timestamps_s)
        valid = np.isfinite(dt) & (dt > 1e-9)
        if not np.any(valid):
            return []
        med_dt = float(np.median(dt[valid]))
        if med_dt <= 1e-9:
            return []
        threshold = float(gap_factor) * med_dt
        gaps: List[Dict[str, Any]] = []
        for idx in np.flatnonzero(dt > threshold).tolist():
            gap_s = float(dt[idx])
            est_dropped = max(1, int(round(gap_s / med_dt)) - 1)
            gaps.append(
                {
                    "frame_before": int(self.frame_indices[idx]),
                    "frame_after": int(self.frame_indices[idx + 1]),
                    "time_s": round(float(self.timestamps_s[idx]), 6),
                    "gap_s": round(gap_s, 6),
                    "expected_dt_s": round(med_dt, 6),
                    "estimated_dropped_frames": est_dropped,
                }
            )
        return gaps

    def timing_diagnostics(self) -> Dict[str, Any]:
        """Compute VFR / jitter summary metrics from measured per-frame deltas."""
        if self.frame_indices.size < 3:
            return {
                "is_vfr": False,
                "effective_fps": round(self.effective_fps(), 4),
                "median_dt_s": None,
                "cv_dt": 0.0,
                "max_dt_s": None,
                "dropped_gap_count": 0,
            }
        dt = np.diff(self.timestamps_s)
        pos = dt[np.isfinite(dt) & (dt > 1e-9)]
        if pos.size < 2:
            return {
                "is_vfr": False,
                "effective_fps": round(self.effective_fps(), 4),
                "median_dt_s": None,
                "cv_dt": 0.0,
                "max_dt_s": None,
                "dropped_gap_count": 0,
            }
        med_dt = float(np.median(pos))
        mean_dt = float(np.mean(pos))
        std_dt = float(np.std(pos, ddof=1)) if pos.size >= 2 else 0.0
        cv_dt = (std_dt / mean_dt) if mean_dt > 1e-9 else 0.0
        p99_dt = float(np.percentile(pos, 99))
        p01_dt = float(np.percentile(pos, 1))
        gaps = self.dropped_frame_gaps()
        is_vfr = bool(
            cv_dt > 0.02
            or (med_dt > 1e-9 and (p99_dt / med_dt) > 1.15)
            or (med_dt > 1e-9 and (p01_dt / med_dt) < 0.85)
            or len(gaps) > 0
        )
        return {
            "is_vfr": is_vfr,
            "effective_fps": round(1.0 / med_dt, 4) if med_dt > 1e-9 else 30.0,
            "median_dt_s": round(med_dt, 6),
            "cv_dt": round(cv_dt, 6),
            "max_dt_s": round(float(np.max(pos)), 6),
            "dropped_gap_count": len(gaps),
        }


def _detect_unit_scale(header_name: str, values: np.ndarray) -> float:
    low = str(header_name or "").strip().lower()
    if "(ns)" in low or low.endswith("_ns") or "nanosec" in low:
        return 1e-9
    if "(us)" in low or "(µs)" in low or low.endswith("_us") or "microsec" in low:
        return 1e-6
    if "(ms)" in low or low.endswith("_ms") or "millisec" in low:
        return 1e-3
    if "(s)" in low or low.endswith("_s") or low.endswith("_sec") or "seconds" in low:
        return 1.0
    # Heuristic fallback when column is unlabeled: if median step is 5..200, likely ms
    if values.size >= 3:
        diffs = np.diff(values)
        pos = diffs[np.isfinite(diffs) & (diffs > 0)]
        if pos.size >= 2:
            med = float(np.median(pos))
            if med >= 5e5:
                return 1e-9
            if med >= 5e2:
                return 1e-6
            if med >= 4.0:
                return 1e-3
    return 1.0


def load_frame_timestamps_csv(path: Path | str) -> FrameTimestamps:
    """Load per-frame hardware timestamps from Miniscope, Bonsai, FLIR, or generic CSV/TSV."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Frame timestamps file not found: {src}")
    raw_text = src.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        raise VideoTimingError(f"Frame timestamps file is empty: {src}")

    delimiter = "\t" if ("\t" in lines[0] and "," not in lines[0]) else ","
    rows = list(csv.reader(lines, delimiter=delimiter))
    if not rows:
        raise VideoTimingError(f"No rows parsed from timestamps file: {src}")

    first_row = [cell.strip() for cell in rows[0]]
    has_header = False
    for cell in first_row:
        if not cell:
            continue
        if _parse_iso_timestamp_s(cell) is not None:
            continue
        try:
            float(cell)
        except ValueError:
            has_header = True
            break

    if has_header:
        headers = first_row
        data_rows = rows[1:]
    else:
        headers = [f"col_{i}" for i in range(len(first_row))]
        data_rows = rows

    if not data_rows:
        raise VideoTimingError(f"Timestamps file contains headers but no data: {src}")

    norm_headers = [h.strip().lower() for h in headers]
    frame_col: Optional[int] = None
    time_col: Optional[int] = None
    source_format = "generic_csv"

    for idx, h in enumerate(norm_headers):
        if any(tok in h for tok in ("frame", "index", "idx")) and "buffer" not in h:
            if frame_col is None:
                frame_col = idx
        if any(tok in h for tok in ("time", "pts", "sec", "stamp", "ms", "us")):
            if time_col is None:
                time_col = idx

    if any("time stamp (ms)" in h for h in norm_headers):
        source_format = "miniscope_ms"
    if time_col is None:
        time_col = 1 if len(headers) >= 2 else 0
    if frame_col == time_col:
        frame_col = None

    frames_list: List[int] = []
    times_list: List[float] = []
    saw_iso = False

    for row_idx, r in enumerate(data_rows):
        if len(r) <= time_col:
            continue
        raw_t = r[time_col].strip()
        if not raw_t:
            continue
        iso_t = _parse_iso_timestamp_s(raw_t)
        if iso_t is not None:
            t_val = iso_t
            saw_iso = True
        else:
            try:
                t_val = float(raw_t)
            except ValueError:
                continue
        if not math.isfinite(t_val):
            continue

        if frame_col is not None and len(r) > frame_col and r[frame_col].strip():
            try:
                f_idx = int(round(float(r[frame_col].strip())))
            except ValueError:
                f_idx = row_idx
        else:
            f_idx = row_idx
        frames_list.append(f_idx)
        times_list.append(t_val)

    if not frames_list:
        raise VideoTimingError(
            f"No valid numeric or ISO-8601 timestamps found in {src}."
        )

    times_arr = np.asarray(times_list, dtype=np.float64)
    if saw_iso:
        source_format = "bonsai_iso"
        times_arr = times_arr - float(times_arr[0])
    else:
        scale = _detect_unit_scale(headers[time_col], times_arr)
        times_arr = times_arr * scale
        # Shift large epoch/hardware counters (e.g., Unix epoch or high-offset clocks) to start at 0
        if float(times_arr[0]) > 1e5 or source_format == "miniscope_ms":
            times_arr = times_arr - float(times_arr[0])
        elif float(times_arr[0]) < 0.0:
            times_arr = times_arr - float(times_arr[0])

    return FrameTimestamps(
        frame_indices=np.asarray(frames_list, dtype=np.int64),
        timestamps_s=times_arr,
        source_format=source_format,
        source_path=str(src),
    )


@dataclass(frozen=True)
class VideoDecodePreflightReport:
    """Fast OpenCV frame-decode and random-seek readability audit for legacy/corrupt codecs."""

    video_path: str
    ok: bool
    reported_frame_count: int
    frames_probed: int
    failed_reads: int
    fail_ratio: float
    max_fail_ratio: float
    random_seek_checked: bool
    random_seek_ok: bool
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "video_decode_preflight/v1",
            "video_path": self.video_path,
            "ok": bool(self.ok),
            "reported_frame_count": int(self.reported_frame_count),
            "frames_probed": int(self.frames_probed),
            "failed_reads": int(self.failed_reads),
            "fail_ratio": round(float(self.fail_ratio), 6),
            "max_fail_ratio": round(float(self.max_fail_ratio), 6),
            "random_seek_checked": bool(self.random_seek_checked),
            "random_seek_ok": bool(self.random_seek_ok),
            "warnings": list(self.warnings),
        }


def check_video_decode_readability(
    video_path: Path | str,
    *,
    max_frames: int = 300,
    max_fail_ratio: float = 0.01,
    check_random_seek: bool = True,
) -> VideoDecodePreflightReport:
    """Probe sequential OpenCV decoding and random-seek consistency on a video file.

    Catches unreadable P-frames, blank frames, or broken seek indices (common in
    legacy behavioral-rig ``.wmv``/``.mpg`` recordings) before long tracking runs.
    """
    import cv2

    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    limit = max(1, int(max_frames))
    max_ratio = max(0.0, min(1.0, float(max_fail_ratio)))

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        return VideoDecodePreflightReport(
            video_path=str(src),
            ok=False,
            reported_frame_count=0,
            frames_probed=0,
            failed_reads=1,
            fail_ratio=1.0,
            max_fail_ratio=max_ratio,
            random_seek_checked=False,
            random_seek_ok=False,
            warnings=(f"OpenCV could not open video file: {src.name}",),
        )

    warnings: List[str] = []
    try:
        reported = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        to_probe = min(limit, reported) if reported > 0 else limit
        probed = 0
        failed = 0
        cached_samples: Dict[int, np.ndarray] = {}
        sample_targets = (
            {0, to_probe // 2, max(0, to_probe - 1)} if check_random_seek else set()
        )
        for idx in range(to_probe):
            ret, frame = cap.read()
            probed += 1
            if not ret or frame is None or frame.size == 0:
                failed += 1
            elif idx in sample_targets:
                cached_samples[idx] = frame.copy()

        fail_ratio = (float(failed) / float(probed)) if probed > 0 else 1.0
        if fail_ratio > max_ratio:
            warnings.append(
                f"Decode preflight failed on {failed}/{probed} frame(s) ({fail_ratio * 100.0:.2f}% > "
                f"{max_ratio * 100.0:.2f}% threshold); video may contain unreadable P-frames or "
                "blank frames. Consider transcoding to CFR MP4 via `annolid-run check-timing --to-cfr`."
            )

        seek_checked = False
        seek_ok = True
        if check_random_seek and len(cached_samples) >= 2:
            seek_checked = True
            for target_idx in sorted(cached_samples.keys(), reverse=True):
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                ok_s, seek_frame = cap.read()
                ref_sample = cached_samples[target_idx]
                if (
                    not ok_s
                    or seek_frame is None
                    or seek_frame.shape != ref_sample.shape
                ):
                    seek_ok = False
                    warnings.append(
                        f"Random seek to frame {target_idx} failed or returned mismatched dimensions; "
                        "video index may be unreliable for non-sequential access."
                    )
                    break
                mad = float(
                    np.mean(
                        np.abs(
                            seek_frame.astype(np.float32)
                            - ref_sample.astype(np.float32)
                        )
                    )
                )
                if mad > 25.0:
                    seek_ok = False
                    warnings.append(
                        f"Random seek to frame {target_idx} returned mismatched frame content "
                        f"(MAD={mad:.1f}); seek table may be inaccurate."
                    )
                    break
    finally:
        cap.release()

    ok = (probed > 0) and (fail_ratio <= max_ratio) and (seek_ok or not seek_checked)
    return VideoDecodePreflightReport(
        video_path=str(src),
        ok=ok,
        reported_frame_count=reported,
        frames_probed=probed,
        failed_reads=failed,
        fail_ratio=fail_ratio,
        max_fail_ratio=max_ratio,
        random_seek_checked=seek_checked,
        random_seek_ok=seek_ok,
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class VideoTimingReport:
    """Timing audit result for a video file (CFR vs. VFR and dropped-frame health)."""

    video_path: str
    probe_backend: str
    is_vfr: bool
    nominal_fps: Optional[float]
    average_fps: Optional[float]
    effective_fps: Optional[float]
    probed_frames: int
    duration_s: Optional[float]
    cv_dt: float
    dropped_frame_gaps: Tuple[Dict[str, Any], ...]
    warnings: Tuple[str, ...]
    recommendation: str
    decode_preflight: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema": "video_timing_report/v1",
            "video_path": self.video_path,
            "probe_backend": self.probe_backend,
            "is_vfr": bool(self.is_vfr),
            "nominal_fps": (
                round(float(self.nominal_fps), 4)
                if self.nominal_fps is not None
                else None
            ),
            "average_fps": (
                round(float(self.average_fps), 4)
                if self.average_fps is not None
                else None
            ),
            "effective_fps": (
                round(float(self.effective_fps), 4)
                if self.effective_fps is not None
                else None
            ),
            "probed_frames": int(self.probed_frames),
            "duration_s": (
                round(float(self.duration_s), 4)
                if self.duration_s is not None
                else None
            ),
            "cv_dt": round(float(self.cv_dt), 6),
            "dropped_gap_count": len(self.dropped_frame_gaps),
            "dropped_frame_gaps": list(self.dropped_frame_gaps),
            "warnings": list(self.warnings),
            "recommendation": self.recommendation,
        }
        if self.decode_preflight is not None:
            payload["decode_preflight"] = dict(self.decode_preflight)
        return payload


def inspect_video_timing(
    video_path: Path | str,
    *,
    max_packets: int = 3000,
    timeout: float = 30.0,
    probe_decode: bool = False,
    decode_max_frames: int = 300,
) -> VideoTimingReport:
    """Inspect a video container for Variable Frame Rate (VFR) drift and dropped-frame gaps."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    nominal_fps: Optional[float] = None
    average_fps: Optional[float] = None
    duration_s: Optional[float] = None
    pts_list: List[float] = []
    probe_backend = "ffprobe"
    warnings: List[str] = []

    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            stream_proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=r_frame_rate,avg_frame_rate,duration,nb_frames",
                    "-of",
                    "json",
                    str(src),
                ],
                capture_output=True,
                text=True,
                timeout=float(timeout),
                check=False,
            )
            if stream_proc.returncode == 0 and stream_proc.stdout.strip():
                payload = json.loads(stream_proc.stdout)
                streams = payload.get("streams") or []
                if streams:
                    st = streams[0]
                    nominal_fps = _parse_rate_fraction(st.get("r_frame_rate"))
                    average_fps = _parse_rate_fraction(st.get("avg_frame_rate"))
                    try:
                        dur_v = float(st.get("duration"))
                        if math.isfinite(dur_v) and dur_v > 0:
                            duration_s = dur_v
                    except (TypeError, ValueError):
                        pass

            pkt_proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "packet=pts_time",
                    "-of",
                    "csv=p=0",
                    str(src),
                ],
                capture_output=True,
                text=True,
                timeout=float(timeout),
                check=False,
            )
            if pkt_proc.returncode == 0 and pkt_proc.stdout:
                limit = max(10, int(max_packets))
                for line in pkt_proc.stdout.splitlines():
                    txt = line.strip().rstrip(",")
                    if not txt or txt == "N/A":
                        continue
                    try:
                        val = float(txt)
                    except ValueError:
                        continue
                    if math.isfinite(val):
                        pts_list.append(val)
                        if len(pts_list) >= limit:
                            break
        except Exception as exc:
            warnings.append(f"ffprobe timing inspection fell back: {exc}")
            probe_backend = "opencv_fallback"
    else:
        probe_backend = "opencv_fallback"

    if probe_backend == "opencv_fallback" or (
        not pts_list and nominal_fps is None and average_fps is None
    ):
        try:
            import cv2

            cap = cv2.VideoCapture(str(src))
            try:
                cv_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                cv_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            finally:
                cap.release()
            if math.isfinite(cv_fps) and cv_fps > 0:
                nominal_fps = nominal_fps or cv_fps
                average_fps = average_fps or cv_fps
                if duration_s is None and cv_frames > 0:
                    duration_s = float(cv_frames) / cv_fps
        except Exception as exc:
            warnings.append(f"OpenCV metadata fallback skipped: {exc}")

    effective_fps = average_fps or nominal_fps
    cv_dt = 0.0
    gaps: List[Dict[str, Any]] = []
    is_vfr = False

    if len(pts_list) >= 3:
        pts_arr = np.sort(np.asarray(pts_list, dtype=np.float64))
        pts_arr = pts_arr - float(pts_arr[0])
        ts = FrameTimestamps(
            frame_indices=np.arange(pts_arr.size, dtype=np.int64),
            timestamps_s=pts_arr,
            source_format="ffprobe_pts",
            source_path=str(src),
        )
        diag = ts.timing_diagnostics()
        effective_fps = diag["effective_fps"] or effective_fps
        cv_dt = float(diag["cv_dt"])
        gaps = ts.dropped_frame_gaps()
        is_vfr = bool(diag["is_vfr"])

    if (
        nominal_fps is not None
        and average_fps is not None
        and nominal_fps > 0
        and abs(nominal_fps - average_fps) / nominal_fps > 0.02
    ):
        is_vfr = True
        warnings.append(
            f"Container r_frame_rate ({nominal_fps:.3f} fps) differs from avg_frame_rate ({average_fps:.3f} fps)."
        )

    if gaps:
        warnings.append(
            f"Detected {len(gaps)} inter-frame timing gap(s) > 1.5x median dt (max {max(g['gap_s'] for g in gaps):.3f} s)."
        )
    if is_vfr and not warnings:
        warnings.append(f"Variable frame timing detected (delta-t CV = {cv_dt:.3f}).")

    decode_preflight_dict: Optional[Dict[str, Any]] = None
    if probe_decode:
        preflight = check_video_decode_readability(src, max_frames=decode_max_frames)
        decode_preflight_dict = preflight.to_dict()
        if not preflight.ok:
            warnings.extend(preflight.warnings)

    recommendation = (
        "Variable frame rate or dropped frames detected. Convert to CFR with "
        "`annolid-run check-timing --to-cfr` or pass a hardware `--timestamps-csv` "
        "so velocity, freezing, and neural/audio alignment stay exact."
        if is_vfr
        else (
            "Decode/seek readability issues detected. Transcode to CFR MP4 via "
            "`annolid-run check-timing --to-cfr` before tracking."
            if (
                decode_preflight_dict is not None
                and not decode_preflight_dict.get("ok", True)
            )
            else "Constant frame rate (CFR) timing verified."
        )
    )

    return VideoTimingReport(
        video_path=str(src),
        probe_backend=probe_backend,
        is_vfr=is_vfr,
        nominal_fps=nominal_fps,
        average_fps=average_fps,
        effective_fps=effective_fps,
        probed_frames=len(pts_list),
        duration_s=duration_s,
        cv_dt=cv_dt,
        dropped_frame_gaps=tuple(gaps),
        warnings=tuple(warnings),
        recommendation=recommendation,
        decode_preflight=decode_preflight_dict,
    )


def convert_video_to_cfr(
    src_path: Path | str,
    dst_path: Path | str,
    *,
    target_fps: Optional[float] = None,
    crf: int = 18,
    timeout: float = 600.0,
) -> Path:
    """Transcode a video to Constant Frame Rate (CFR) atomically via ``ffmpeg``."""
    src = Path(src_path).expanduser().resolve()
    dst = Path(dst_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {src}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg is required to convert video to Constant Frame Rate (CFR)."
        )

    fps_val = target_fps
    if fps_val is None or fps_val <= 0:
        report = inspect_video_timing(src)
        fps_val = (
            report.effective_fps or report.average_fps or report.nominal_fps or 30.0
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dst.stem}_cfr_", suffix=dst.suffix or ".mp4", dir=str(dst.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        base_tail = [
            "-r",
            f"{float(fps_val):.6f}",
            "-c:v",
            "libx264",
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            str(tmp_path),
        ]
        proc = subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(src), "-fps_mode", "cfr", *base_tail],
            capture_output=True,
            text=True,
            timeout=float(timeout),
            check=False,
        )
        # Fallback for FFmpeg <5.1 where -fps_mode is unavailable and -vsync is used
        if proc.returncode != 0 and "fps_mode" in (proc.stderr or "").lower():
            proc = subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(src), "-vsync", "cfr", *base_tail],
                capture_output=True,
                text=True,
                timeout=float(timeout),
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg CFR conversion failed (exit {proc.returncode}): {proc.stderr[-400:]}"
            )
        os.replace(tmp_path, dst)
        return dst
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
