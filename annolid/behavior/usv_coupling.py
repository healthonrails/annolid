"""USV-Behavior coupling and DeepSqueak / WhisperSeg call-table interoperability.

Pure Python + NumPy + standalone SVG implementation (zero heavy ML/matplotlib imports):

- Imports ultrasonic vocalization (USV) call tables from **DeepSqueak** (CSV/TSV) and
  **WhisperSeg** (JSON/CSV) as well as Annolid audio segment exports.
- Exports canonical call tables back to DeepSqueak CSV, WhisperSeg JSON, and Annolid
  BORIS-compatible timeline CSVs so vocalizations appear directly on the behavior timeline.
- Computes behavior-conditioned USV statistics (call count, rate Hz, mean duration ms,
  mean principal/peak frequency kHz, mean bandwidth kHz, and enrichment rate ratio
  relative to outside-behavior baseline) and renders a publication-ready inline SVG.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.behavior.event_utils import read_parsed_event_rows
from annolid.behavior.time_budget import (
    BehaviorInterval,
    extract_behavior_intervals,
    merge_overlapping_intervals,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "USVCall",
    "BehaviorUSVRow",
    "USVBehaviorCouplingReport",
    "load_deepsqueak_calls",
    "load_whisperseg_calls",
    "load_usv_calls_auto",
    "load_wav_mono_float",
    "detect_usv_calls_spectral",
    "detect_usv_calls_whisperseg_onnx",
    "detect_usv_calls_from_wav",
    "export_calls_to_whisperseg_json",
    "export_calls_to_timeline_csv",
    "analyze_usv_behavior_coupling",
    "render_usv_coupling_svg",
    "write_usv_coupling_report",
]


@dataclass(frozen=True)
class USVCall:
    """Single ultrasonic vocalization event on recording timeline."""

    start_s: float
    end_s: float
    label: str = "USV"
    peak_freq_khz: Optional[float] = None
    low_freq_khz: Optional[float] = None
    high_freq_khz: Optional[float] = None
    score: Optional[float] = None
    source_format: str = "generic"

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.end_s) - float(self.start_s))

    @property
    def bandwidth_khz(self) -> Optional[float]:
        if self.low_freq_khz is not None and self.high_freq_khz is not None:
            return max(0.0, float(self.high_freq_khz) - float(self.low_freq_khz))
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_s": round(float(self.start_s), 6),
            "end_s": round(float(self.end_s), 6),
            "duration_ms": round(self.duration_s * 1000.0, 3),
            "label": self.label,
            "peak_freq_khz": (
                round(float(self.peak_freq_khz), 3)
                if self.peak_freq_khz is not None
                else None
            ),
            "low_freq_khz": (
                round(float(self.low_freq_khz), 3)
                if self.low_freq_khz is not None
                else None
            ),
            "high_freq_khz": (
                round(float(self.high_freq_khz), 3)
                if self.high_freq_khz is not None
                else None
            ),
            "bandwidth_khz": (
                round(float(self.bandwidth_khz), 3)
                if self.bandwidth_khz is not None
                else None
            ),
            "score": round(float(self.score), 5) if self.score is not None else None,
            "source_format": self.source_format,
        }


def _opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    text = str(val).strip()
    if not text or text.lower() in {"nan", "none", "null", ""}:
        return None
    try:
        num = float(text)
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def _norm_key(name: str) -> str:
    return (
        str(name or "")
        .strip()
        .lower()
        .replace("(", " ")
        .replace(")", " ")
        .replace("_", " ")
        .replace("-", " ")
    )


def _pick_col(row: Mapping[str, Any], candidates: Sequence[str]) -> Any:
    norm_map = {_norm_key(k): v for k, v in row.items()}
    for cand in candidates:
        nc = _norm_key(cand)
        if nc in norm_map and str(norm_map[nc]).strip() != "":
            return norm_map[nc]
    for cand in candidates:
        nc = _norm_key(cand)
        for k, v in norm_map.items():
            if nc in k and str(v).strip() != "":
                return v
    return None


def load_deepsqueak_calls(
    path: Path | str,
    *,
    only_accepted: bool = True,
) -> List[USVCall]:
    """Load DeepSqueak exported CSV/TSV call table."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"DeepSqueak table not found: {src}")
    raw_text = src.read_text(encoding="utf-8-sig")
    raw_lines = raw_text.splitlines()
    if not raw_lines:
        return []
    delim = "\t" if src.suffix.lower() == ".tsv" else ","
    if delim == "," and "\t" in raw_lines[0] and "," not in raw_lines[0]:
        delim = "\t"

    calls: List[USVCall] = []
    reader = csv.DictReader(io.StringIO(raw_text), delimiter=delim)
    for row in reader:
        if only_accepted:
            acc = _pick_col(row, ("Accepted", "accepted"))
            if acc is not None and str(acc).strip().lower() in {"0", "false", "no"}:
                continue
        start_s = _opt_float(
            _pick_col(row, ("Begin Time s", "Begin Time", "start_s", "onset"))
        )
        end_s = _opt_float(
            _pick_col(row, ("End Time s", "End Time", "end_s", "offset"))
        )
        if start_s is None:
            continue
        if end_s is None:
            dur = _opt_float(
                _pick_col(row, ("Call Length s", "Call Length", "duration_s"))
            )
            if dur is None:
                continue
            end_s = start_s + max(0.0, dur)
        if end_s < start_s:
            start_s, end_s = end_s, start_s

        label = (
            str(_pick_col(row, ("Label", "Type", "Cluster", "label")) or "USV").strip()
            or "USV"
        )
        peak_f = _opt_float(
            _pick_col(
                row,
                (
                    "Principal Frequency kHz",
                    "Peak Freq kHz",
                    "Peak Frequency",
                    "peak_freq_khz",
                ),
            )
        )
        low_f = _opt_float(
            _pick_col(row, ("Low Freq kHz", "Low Frequency", "low_freq_khz"))
        )
        high_f = _opt_float(
            _pick_col(row, ("High Freq kHz", "High Frequency", "high_freq_khz"))
        )
        score = _opt_float(_pick_col(row, ("Score", "Confidence", "score")))
        calls.append(
            USVCall(
                start_s=start_s,
                end_s=end_s,
                label=label,
                peak_freq_khz=peak_f,
                low_freq_khz=low_f,
                high_freq_khz=high_f,
                score=score,
                source_format="deepsqueak",
            )
        )
    calls.sort(key=lambda c: (c.start_s, c.end_s))
    return calls


def load_whisperseg_calls(path: Path | str) -> List[USVCall]:
    """Load WhisperSeg prediction JSON (onset/offset/cluster) or CSV table."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"WhisperSeg file not found: {src}")

    calls: List[USVCall] = []
    if src.suffix.lower() == ".json":
        payload = json.loads(src.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            onsets = payload.get("onset") or payload.get("onsets") or []
            offsets = payload.get("offset") or payload.get("offsets") or []
            clusters = payload.get("cluster") or payload.get("clusters") or []
            scores = payload.get("score") or payload.get("scores") or []
            if isinstance(onsets, list) and isinstance(offsets, list):
                for i in range(min(len(onsets), len(offsets))):
                    s = _opt_float(onsets[i])
                    e = _opt_float(offsets[i])
                    if s is None or e is None:
                        continue
                    lbl = (
                        str(clusters[i]).strip()
                        if i < len(clusters) and str(clusters[i]).strip()
                        else "USV"
                    )
                    sc = _opt_float(scores[i]) if i < len(scores) else None
                    calls.append(
                        USVCall(
                            start_s=min(s, e),
                            end_s=max(s, e),
                            label=lbl,
                            score=sc,
                            source_format="whisperseg",
                        )
                    )
            elif isinstance(payload.get("segments"), list):
                for seg in payload["segments"]:
                    if not isinstance(seg, Mapping):
                        continue
                    s = _opt_float(
                        seg.get("onset", seg.get("start_s", seg.get("start")))
                    )
                    e = _opt_float(seg.get("offset", seg.get("end_s", seg.get("end"))))
                    if s is None or e is None:
                        continue
                    calls.append(
                        USVCall(
                            start_s=min(s, e),
                            end_s=max(s, e),
                            label=str(
                                seg.get("cluster") or seg.get("label") or "USV"
                            ).strip(),
                            peak_freq_khz=_opt_float(seg.get("peak_freq_khz")),
                            score=_opt_float(seg.get("score")),
                            source_format="whisperseg",
                        )
                    )
        elif isinstance(payload, list):
            for seg in payload:
                if not isinstance(seg, Mapping):
                    continue
                s = _opt_float(seg.get("onset", seg.get("start_s", seg.get("start"))))
                e = _opt_float(seg.get("offset", seg.get("end_s", seg.get("end"))))
                if s is None or e is None:
                    continue
                calls.append(
                    USVCall(
                        start_s=min(s, e),
                        end_s=max(s, e),
                        label=str(
                            seg.get("cluster") or seg.get("label") or "USV"
                        ).strip(),
                        peak_freq_khz=_opt_float(seg.get("peak_freq_khz")),
                        score=_opt_float(seg.get("score")),
                        source_format="whisperseg",
                    )
                )
    else:
        with src.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                s = _opt_float(_pick_col(row, ("onset", "start_s", "start")))
                e = _opt_float(_pick_col(row, ("offset", "end_s", "end")))
                if s is None or e is None:
                    continue
                calls.append(
                    USVCall(
                        start_s=min(s, e),
                        end_s=max(s, e),
                        label=str(
                            _pick_col(row, ("cluster", "label", "type")) or "USV"
                        ).strip(),
                        peak_freq_khz=_opt_float(
                            _pick_col(row, ("peak_freq_khz", "principal frequency khz"))
                        ),
                        score=_opt_float(_pick_col(row, ("score", "confidence"))),
                        source_format="whisperseg",
                    )
                )
    calls.sort(key=lambda c: (c.start_s, c.end_s))
    return calls


def load_usv_calls_auto(path: Path | str) -> List[USVCall]:
    """Auto-detect DeepSqueak CSV/TSV vs. WhisperSeg JSON/CSV call tables."""
    src = Path(path).expanduser().resolve()
    if src.suffix.lower() == ".json":
        return load_whisperseg_calls(src)
    header = src.read_text(encoding="utf-8-sig").splitlines()[:1]
    h_low = header[0].lower() if header else ""
    if "begin time" in h_low or "principal freq" in h_low or "call length" in h_low:
        return load_deepsqueak_calls(src)
    return load_whisperseg_calls(src)


def export_calls_to_whisperseg_json(
    calls: Sequence[USVCall],
    output_path: Path | str,
) -> Path:
    dst = Path(output_path).expanduser().resolve()
    payload = {
        "onset": [round(float(c.start_s), 6) for c in calls],
        "offset": [round(float(c.end_s), 6) for c in calls],
        "cluster": [str(c.label) for c in calls],
    }
    atomic_write_json(dst, payload)
    return dst


def export_calls_to_timeline_csv(
    calls: Sequence[USVCall],
    output_csv: Path | str,
    *,
    subject: str = "USV",
) -> Path:
    """Export USV calls as standard Annolid/BORIS START/STOP timeline events."""
    dst = Path(output_csv).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["time", "subject", "behavior", "status", "comment"])
    for c in calls:
        meta = (
            f"peak_khz={c.peak_freq_khz:.2f}"
            if c.peak_freq_khz is not None
            else c.source_format
        )
        writer.writerow([f"{c.start_s:.6f}", subject, c.label, "START", meta])
        writer.writerow([f"{c.end_s:.6f}", subject, c.label, "STOP", meta])
    atomic_write_text(dst, buf.getvalue())
    return dst


@dataclass(frozen=True)
class BehaviorUSVRow:
    """Behavior-conditioned USV rate and acoustic profile."""

    behavior: str
    behavior_duration_s: float
    call_count: int
    call_rate_hz: float
    enrichment_ratio: float
    mean_duration_ms: float
    mean_peak_freq_khz: Optional[float]
    mean_bandwidth_khz: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "behavior": self.behavior,
            "behavior_duration_s": round(float(self.behavior_duration_s), 4),
            "call_count": int(self.call_count),
            "call_rate_hz": round(float(self.call_rate_hz), 6),
            "enrichment_ratio": round(float(self.enrichment_ratio), 4),
            "mean_duration_ms": round(float(self.mean_duration_ms), 3),
            "mean_peak_freq_khz": (
                round(float(self.mean_peak_freq_khz), 3)
                if self.mean_peak_freq_khz is not None
                else None
            ),
            "mean_bandwidth_khz": (
                round(float(self.mean_bandwidth_khz), 3)
                if self.mean_bandwidth_khz is not None
                else None
            ),
        }


@dataclass(frozen=True)
class USVBehaviorCouplingReport:
    """Complete USV-to-ethogram coupling summary."""

    total_calls: int
    session_duration_s: float
    overall_call_rate_hz: float
    outside_behavior_call_count: int
    outside_behavior_rate_hz: float
    rows: Tuple[BehaviorUSVRow, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "annolid_usv_behavior_coupling/v1",
            "total_calls": int(self.total_calls),
            "session_duration_s": round(float(self.session_duration_s), 4),
            "overall_call_rate_hz": round(float(self.overall_call_rate_hz), 6),
            "outside_behavior_call_count": int(self.outside_behavior_call_count),
            "outside_behavior_rate_hz": round(float(self.outside_behavior_rate_hz), 6),
            "rows": [r.to_dict() for r in self.rows],
        }


def analyze_usv_behavior_coupling(
    calls: Sequence[USVCall],
    events: Path | str | Sequence[BehaviorInterval],
    *,
    session_duration_s: Optional[float] = None,
    subject: Optional[str] = None,
) -> USVBehaviorCouplingReport:
    """Compute USV rate, duration, and frequency modulation conditioned on ethogram behaviors."""
    if isinstance(events, (str, Path)):
        parsed = read_parsed_event_rows(Path(events).expanduser().resolve())
        intervals, _warnings = extract_behavior_intervals(parsed)
    else:
        intervals = list(events)

    if subject is not None:
        subj_norm = str(subject).strip()
        intervals = [iv for iv in intervals if iv.subject == subj_norm]

    by_beh: Dict[str, List[BehaviorInterval]] = {}
    for iv in intervals:
        by_beh.setdefault(iv.behavior, []).append(iv)

    merged_by_beh: Dict[str, List[Tuple[float, float]]] = {
        beh: merge_overlapping_intervals(ivs) for beh, ivs in sorted(by_beh.items())
    }
    all_merged = merge_overlapping_intervals(intervals)
    any_beh_dur = sum(max(0.0, end - start) for start, end in all_merged)

    max_t = 0.0
    for c in calls:
        max_t = max(max_t, float(c.end_s))
    for iv in intervals:
        max_t = max(max_t, float(iv.end))
    sess_dur = (
        float(session_duration_s)
        if (session_duration_s is not None and float(session_duration_s) > 0.0)
        else max(max_t, 1e-6)
    )
    overall_rate = float(len(calls)) / sess_dur

    def _call_in_intervals(c: USVCall, ivs: Sequence[Tuple[float, float]]) -> bool:
        mid = 0.5 * (float(c.start_s) + float(c.end_s))
        for start, end in ivs:
            if start <= mid <= end:
                return True
        return False

    outside_calls = [c for c in calls if not _call_in_intervals(c, all_merged)]
    outside_dur = max(0.0, sess_dur - any_beh_dur)
    outside_rate = (
        float(len(outside_calls)) / outside_dur if outside_dur > 1e-6 else 0.0
    )

    rows: List[BehaviorUSVRow] = []
    for beh, ivs in merged_by_beh.items():
        beh_dur = sum(max(0.0, end - start) for start, end in ivs)
        matched = [c for c in calls if _call_in_intervals(c, ivs)]
        rate = float(len(matched)) / beh_dur if beh_dur > 1e-6 else 0.0
        enrichment = rate / overall_rate if overall_rate > 1e-9 else 0.0
        durs_ms = [c.duration_s * 1000.0 for c in matched]
        peaks = [c.peak_freq_khz for c in matched if c.peak_freq_khz is not None]
        bws = [c.bandwidth_khz for c in matched if c.bandwidth_khz is not None]
        rows.append(
            BehaviorUSVRow(
                behavior=beh,
                behavior_duration_s=beh_dur,
                call_count=len(matched),
                call_rate_hz=rate,
                enrichment_ratio=enrichment,
                mean_duration_ms=float(np.mean(durs_ms)) if durs_ms else 0.0,
                mean_peak_freq_khz=float(np.mean(peaks)) if peaks else None,
                mean_bandwidth_khz=float(np.mean(bws)) if bws else None,
            )
        )

    rows.sort(key=lambda r: (-r.call_rate_hz, r.behavior))
    return USVBehaviorCouplingReport(
        total_calls=len(calls),
        session_duration_s=sess_dur,
        overall_call_rate_hz=overall_rate,
        outside_behavior_call_count=len(outside_calls),
        outside_behavior_rate_hz=outside_rate,
        rows=tuple(rows),
    )


def render_usv_coupling_svg(
    report: USVBehaviorCouplingReport,
    *,
    width: int = 620,
    height: Optional[int] = None,
) -> str:
    """Render standalone SVG horizontal bar chart of USV call rate (Hz) per behavior."""
    rows = list(report.rows)
    n = max(1, len(rows))
    h = int(height) if height is not None else max(180, 68 + n * 34)
    w = max(360, int(width))
    left_m = 165
    right_m = 80
    plot_w = max(80, w - left_m - right_m)
    max_rate = max([r.call_rate_hz for r in rows] + [report.overall_call_rate_hz, 0.1])

    def _esc(s: str) -> str:
        return (
            str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" class="report-svg">',
        f'<text x="16" y="24" font-size="13" font-weight="700" fill="currentColor">'
        f"Behavior-Conditioned USV Call Rate (Overall: {report.overall_call_rate_hz:.2f} Hz, n={report.total_calls})</text>",
    ]
    # Overall baseline dashed line
    base_x = left_m + (report.overall_call_rate_hz / max_rate) * plot_w
    parts.append(
        f'<line x1="{base_x:.1f}" y1="38" x2="{base_x:.1f}" y2="{h - 20}" '
        f'stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="1.2" />'
    )
    for idx, row in enumerate(rows):
        y = 46 + idx * 32
        bw = max(2.0, (row.call_rate_hz / max_rate) * plot_w)
        color = "#2563eb" if row.enrichment_ratio >= 1.0 else "#64748b"
        parts.append(
            f'<text x="{left_m - 8}" y="{y + 15}" text-anchor="end" font-size="11" fill="currentColor">{_esc(row.behavior[:22])}</text>'
        )
        parts.append(
            f'<rect x="{left_m}" y="{y}" width="{bw:.1f}" height="20" rx="4" fill="{color}" opacity="0.88" />'
        )
        freq_txt = (
            f" · {row.mean_peak_freq_khz:.1f} kHz"
            if row.mean_peak_freq_khz is not None
            else ""
        )
        parts.append(
            f'<text x="{left_m + bw + 6:.1f}" y="{y + 15}" font-size="10.5" fill="currentColor">'
            f"{row.call_rate_hz:.2f} Hz ({row.call_count}){freq_txt}</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts)


def write_usv_coupling_report(
    report: USVBehaviorCouplingReport,
    output_dir: Path | str,
) -> Dict[str, str]:
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "usv_behavior_coupling.json"
    svg_path = out / "usv_behavior_coupling.svg"
    atomic_write_json(json_path, report.to_dict())
    atomic_write_text(svg_path, render_usv_coupling_svg(report))
    return {"json": str(json_path), "svg": str(svg_path)}


def load_wav_mono_float(wav_path: Path | str) -> Tuple[np.ndarray, float]:
    """Read an uncompressed PCM ``.wav`` file into mono ``float32`` in ``[-1, 1]`` using stdlib ``wave``."""
    import wave

    src = Path(wav_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"WAV audio file not found: {src}")
    with wave.open(str(src), "rb") as wf:
        n_channels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        sr = float(wf.getframerate())
        n_frames = int(wf.getnframes())
        raw = wf.readframes(n_frames)
    if n_frames <= 0 or sr <= 0.0:
        return np.zeros(0, dtype=np.float32), max(0.0, sr)
    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr, sr


def _compute_band_stft_chunked(
    sig: np.ndarray,
    sr: float,
    *,
    fmin_hz: float,
    fmax_hz: float,
    win_len: int,
    hop: int,
    chunk_frames: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute bounded-memory chunked Hann-windowed STFT magnitudes over ``[fmin_hz, fmax_hz]``.

    Returns ``(starts, band_freqs_khz, band_spec_float32)`` where ``band_spec_float32`` has
    shape ``(n_frames, n_band_bins)`` without materializing a full ``(n_frames, win_len)`` matrix.
    """
    n_frames = 1 + (sig.size - win_len) // hop
    if n_frames <= 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty((0, 0), dtype=np.float32),
        )
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)
    lo_hz = max(0.0, float(fmin_hz))
    hi_hz = min(0.5 * sr, float(fmax_hz))
    band_mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    if hi_hz <= lo_hz or not np.any(band_mask):
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty((0, 0), dtype=np.float32),
        )
    band_freqs_khz = freqs[band_mask] / 1000.0
    n_bins = int(np.count_nonzero(band_mask))
    starts = np.arange(n_frames, dtype=np.int64) * hop
    window = np.hanning(win_len).astype(np.float64)
    offsets = np.arange(win_len, dtype=np.int64)[None, :]
    out = np.empty((n_frames, n_bins), dtype=np.float32)
    step = max(64, int(chunk_frames))
    for i0 in range(0, n_frames, step):
        i1 = min(n_frames, i0 + step)
        idx = starts[i0:i1, None] + offsets
        frames = sig[idx].astype(np.float64, copy=False) * window[None, :]
        spec = np.abs(np.fft.rfft(frames, axis=1))
        out[i0:i1] = spec[:, band_mask].astype(np.float32)
    return starts, band_freqs_khz, out


def detect_usv_calls_spectral(
    audio: np.ndarray | Sequence[float],
    sample_rate_hz: float,
    *,
    fmin_hz: float = 20000.0,
    fmax_hz: float = 120000.0,
    n_fft: int = 512,
    hop_length: int = 128,
    snr_threshold: float = 5.0,
    min_duration_ms: float = 8.0,
    merge_gap_ms: float = 15.0,
    label: str = "USV",
    chunk_frames: int = 4096,
) -> List[USVCall]:
    """Pure-NumPy ultrasonic vocalization (USV) detector via bounded-memory chunked STFT.

    Uses Hann-windowed STFT frames over ``[fmin_hz, min(fmax_hz, nyquist)]`` and a
    robust median/MAD noise floor estimator so mouse/rat USV syllables (20–120 kHz)
    can be detected directly in lean ``annolid[gui]`` installs without PyTorch/librosa.
    """
    sig = np.asarray(audio, dtype=np.float32)
    if sig.ndim > 1:
        sig = np.mean(sig, axis=1)
    sr = float(sample_rate_hz)
    win_len = max(16, int(n_fft))
    hop = max(4, int(hop_length))
    if sr <= 0.0 or sig.size < win_len:
        return []

    starts, band_freqs_khz, band_spec = _compute_band_stft_chunked(
        sig,
        sr,
        fmin_hz=fmin_hz,
        fmax_hz=fmax_hz,
        win_len=win_len,
        hop=hop,
        chunk_frames=chunk_frames,
    )
    n_frames = int(starts.size)
    if n_frames <= 0 or band_spec.shape[1] == 0:
        return []

    # Per-frame peak magnitude inside ultrasonic band
    frame_peak = np.max(band_spec, axis=1).astype(np.float64)
    med = float(np.median(frame_peak))
    mad = float(np.median(np.abs(frame_peak - med)))
    robust_sigma = max(1e-9, 1.4826 * mad)
    # If signal is almost completely silent except sparse calls, MAD can approach 0
    if mad <= 1e-12:
        nz = frame_peak[frame_peak > 0.0]
        if nz.size == 0:
            return []
        thresh = max(med + 1e-6, 0.2 * float(np.max(nz)))
        z_scores = frame_peak / max(1e-9, thresh)
        active = frame_peak >= thresh
    else:
        z_scores = (frame_peak - med) / robust_sigma
        active = z_scores >= float(snr_threshold)

    if not np.any(active):
        return []

    # Collect raw runs of active frames
    raw_runs: List[Tuple[int, int]] = []
    in_run = False
    run_start = 0
    for i, flag in enumerate(active):
        if flag and not in_run:
            run_start = i
            in_run = True
        elif not flag and in_run:
            raw_runs.append((run_start, i - 1))
            in_run = False
    if in_run:
        raw_runs.append((run_start, n_frames - 1))

    # Merge nearby runs within merge_gap_ms
    merge_gap_s = max(0.0, float(merge_gap_ms)) / 1000.0
    min_dur_s = max(0.0, float(min_duration_ms)) / 1000.0
    frame_times = (starts + 0.5 * win_len) / sr

    merged: List[Tuple[int, int]] = []
    for s_i, e_i in raw_runs:
        if merged:
            prev_s, prev_e = merged[-1]
            gap_s = float(frame_times[s_i] - frame_times[prev_e])
            if gap_s <= merge_gap_s:
                merged[-1] = (prev_s, e_i)
                continue
        merged.append((s_i, e_i))

    calls: List[USVCall] = []
    for s_i, e_i in merged:
        start_s = float(starts[s_i]) / sr
        end_s = float(starts[e_i] + win_len) / sr
        if (end_s - start_s) < min_dur_s:
            continue
        seg_spec = band_spec[s_i : e_i + 1]
        mean_profile = np.mean(seg_spec, axis=0)
        peak_bin = int(np.argmax(mean_profile))
        peak_khz = float(band_freqs_khz[peak_bin])
        peak_val = float(mean_profile[peak_bin])
        above = np.where(mean_profile >= 0.25 * peak_val)[0]
        low_khz = float(band_freqs_khz[int(above[0])]) if above.size else peak_khz
        high_khz = float(band_freqs_khz[int(above[-1])]) if above.size else peak_khz
        score = float(np.max(z_scores[s_i : e_i + 1]))
        calls.append(
            USVCall(
                start_s=start_s,
                end_s=end_s,
                label=label,
                peak_freq_khz=peak_khz,
                low_freq_khz=low_khz,
                high_freq_khz=high_khz,
                score=score,
                source_format="spectral_usv",
            )
        )
    return calls


def detect_usv_calls_whisperseg_onnx(
    audio: np.ndarray | Sequence[float],
    sample_rate_hz: float,
    onnx_model_path: Path | str,
    *,
    fmin_hz: float = 20000.0,
    fmax_hz: float = 120000.0,
    n_fft: int = 512,
    hop_length: int = 128,
    prob_threshold: float = 0.5,
    min_duration_ms: float = 8.0,
    merge_gap_ms: float = 15.0,
    label: str = "USV",
    chunk_frames: int = 4096,
) -> List[USVCall]:
    """Run an exported WhisperSeg / USV frame-probability ONNX model via lazy ``onnxruntime``.

    Expects an ONNX model that accepts a float32 log-magnitude spectrogram tensor of shape
    ``(1, freq_bins, time_steps)`` (or ``(1, 1, freq_bins, time_steps)``) and outputs
    per-frame call probabilities ``(1, time_steps)`` or ``(1, n_classes, time_steps)``.
    Raises ``ImportError`` if ``onnxruntime`` is not installed instead of silently masking it.
    """
    model_file = Path(onnx_model_path).expanduser().resolve()
    if not model_file.is_file():
        raise FileNotFoundError(f"ONNX USV model not found: {model_file}")

    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "WhisperSeg ONNX inference requires `onnxruntime`. "
            "Install `onnxruntime` (or `annolid[onnx]`) or use `detect_usv_calls_spectral`."
        ) from exc

    sig = np.asarray(audio, dtype=np.float32)
    if sig.ndim > 1:
        sig = np.mean(sig, axis=1)
    sr = float(sample_rate_hz)
    win_len = max(16, int(n_fft))
    hop = max(4, int(hop_length))
    if sr <= 0.0 or sig.size < win_len:
        return []

    starts, band_freqs_khz, band_spec = _compute_band_stft_chunked(
        sig,
        sr,
        fmin_hz=fmin_hz,
        fmax_hz=fmax_hz,
        win_len=win_len,
        hop=hop,
        chunk_frames=chunk_frames,
    )
    n_frames = int(starts.size)
    if n_frames <= 0 or band_spec.shape[1] == 0:
        return []

    # Log-magnitude normalized spectrogram (freq_bins, time_steps)
    log_spec = np.log1p(band_spec.T).astype(np.float32)
    std = float(np.std(log_spec))
    if std > 1e-6:
        log_spec = (log_spec - float(np.mean(log_spec))) / std

    session = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    inp_shape = list(inp.shape or [])
    tensor = log_spec[None, :, :]
    if len(inp_shape) == 4:
        tensor = tensor[:, None, :, :]

    outputs = session.run(None, {inp.name: tensor})
    raw_out = np.asarray(outputs[0], dtype=np.float64)
    if raw_out.ndim == 3:
        sample_out = raw_out[0]
        # Disambiguate (n_classes, time) vs (time, n_classes) layouts.
        # Class 0 is background in multiclass vocalization models; aggregate foreground classes only.
        if sample_out.shape[0] <= sample_out.shape[1]:
            fg = sample_out[1:] if sample_out.shape[0] > 1 else sample_out
            probs = np.max(fg, axis=0)
        else:
            fg = sample_out[:, 1:] if sample_out.shape[1] > 1 else sample_out
            probs = np.max(fg, axis=1)
    elif raw_out.ndim == 2:
        probs = raw_out[0]
    else:
        probs = raw_out.reshape(-1)

    # Align output timeline length back to STFT frames if model downsampled in time
    if probs.size == 0:
        return []
    if probs.size != n_frames:
        probs = np.interp(
            np.linspace(0.0, float(probs.size - 1), n_frames),
            np.arange(probs.size, dtype=np.float64),
            probs,
        )

    active = probs >= float(prob_threshold)
    if not np.any(active):
        return []

    raw_runs: List[Tuple[int, int]] = []
    in_run = False
    run_start = 0
    for i, flag in enumerate(active):
        if flag and not in_run:
            run_start = i
            in_run = True
        elif not flag and in_run:
            raw_runs.append((run_start, i - 1))
            in_run = False
    if in_run:
        raw_runs.append((run_start, n_frames - 1))

    merge_gap_s = max(0.0, float(merge_gap_ms)) / 1000.0
    min_dur_s = max(0.0, float(min_duration_ms)) / 1000.0
    frame_times = (starts + 0.5 * win_len) / sr
    merged: List[Tuple[int, int]] = []
    for s_i, e_i in raw_runs:
        if (
            merged
            and float(frame_times[s_i] - frame_times[merged[-1][1]]) <= merge_gap_s
        ):
            merged[-1] = (merged[-1][0], e_i)
        else:
            merged.append((s_i, e_i))

    calls: List[USVCall] = []
    for s_i, e_i in merged:
        start_s = float(starts[s_i]) / sr
        end_s = float(starts[e_i] + win_len) / sr
        if (end_s - start_s) < min_dur_s:
            continue
        seg_spec = band_spec[s_i : e_i + 1]
        mean_profile = np.mean(seg_spec, axis=0)
        peak_bin = int(np.argmax(mean_profile))
        peak_khz = float(band_freqs_khz[peak_bin])
        peak_val = float(mean_profile[peak_bin])
        above = np.where(mean_profile >= 0.25 * peak_val)[0]
        low_khz = float(band_freqs_khz[int(above[0])]) if above.size else peak_khz
        high_khz = float(band_freqs_khz[int(above[-1])]) if above.size else peak_khz
        calls.append(
            USVCall(
                start_s=start_s,
                end_s=end_s,
                label=label,
                peak_freq_khz=peak_khz,
                low_freq_khz=low_khz,
                high_freq_khz=high_khz,
                score=float(np.mean(probs[s_i : e_i + 1])),
                source_format="whisperseg_onnx",
            )
        )
    return calls


def detect_usv_calls_from_wav(
    wav_path: Path | str,
    *,
    onnx_model_path: Optional[Path | str] = None,
    fmin_hz: float = 20000.0,
    fmax_hz: float = 120000.0,
    n_fft: int = 512,
    hop_length: int = 128,
    min_duration_ms: float = 8.0,
    merge_gap_ms: float = 15.0,
    label: str = "USV",
) -> List[USVCall]:
    """Detect ultrasonic vocalizations directly from an uncompressed PCM ``.wav`` file."""
    audio, sr = load_wav_mono_float(wav_path)
    if onnx_model_path is not None:
        return detect_usv_calls_whisperseg_onnx(
            audio,
            sr,
            onnx_model_path,
            fmin_hz=fmin_hz,
            fmax_hz=fmax_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            min_duration_ms=min_duration_ms,
            merge_gap_ms=merge_gap_ms,
            label=label,
        )
    return detect_usv_calls_spectral(
        audio,
        sr,
        fmin_hz=fmin_hz,
        fmax_hz=fmax_hz,
        n_fft=n_fft,
        hop_length=hop_length,
        min_duration_ms=min_duration_ms,
        merge_gap_ms=merge_gap_ms,
        label=label,
    )
