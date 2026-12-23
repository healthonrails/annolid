"""Guardrailed video preflight checks, FFmpeg quality gates, and verifiable video receipts.

Provides KinoCut-inspired local-first production safety across Annolid's tutorial,
explainer, cinema, and post-production workflows:

1. **Preflight Guardrails** (:func:`preflight_check_video_operation`):
   Validates inputs, even H.264 dimensions, FPS/CRF/LUFS bounds, trim windows,
   FFmpeg/FFprobe availability, and fail-closed non-overwrite protections *before*
   invoking FFmpeg.
2. **Automated FFmpeg Quality Gates** (:func:`run_video_quality_gates`):
   Inspects rendered media using native FFmpeg filters (``ffprobe``, ``volumedetect``,
   ``ebur128``, ``blackdetect``, ``freezedetect``, ``silencedetect``) plus A/V
   duration drift and platform compliance scoring (0–100).
3. **Verifiable Video Receipts** (:func:`build_video_receipt`, :func:`write_video_receipt`,
   :func:`verify_video_receipt`, :func:`approve_video_receipt`):
   Writes atomic ``video_receipt.json`` provenance trails with SHA-256 digests,
   operation logs, quality gate scores, and an explicit ``human_review.status == "pending"``
   checkpoint.

Uses only Python stdlib + ``annolid.domain.video_production`` + ``atomic_io`` so
lean ``annolid[gui]`` installs import cleanly with zero heavy extras.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping, Sequence
import uuid

from annolid.domain.video_production import (
    ArtifactDigest,
    MediaInterval,
    PreflightIssue,
    PreflightResult,
    QualityGateCheck,
    QualityGateProfile,
    VIDEO_RECEIPT_SCHEMA_VERSION,
    VideoReceipt,
    get_quality_profile,
)
from annolid.utils.atomic_io import atomic_write_json

_VOL_MEAN_RE = re.compile(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")
_VOL_MAX_RE = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")

# FFmpeg ebur128 summary block lines:
#   Integrated loudness:
#     I:         -16.2 LUFS
#   Loudness range:
#     LRA:         5.1 LU
#   True peak:
#     Peak:       -1.5 dBFS
_EBUR_I_RE = re.compile(r"^\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS\b", re.MULTILINE)
_EBUR_LRA_RE = re.compile(r"^\s*LRA:\s*(-?\d+(?:\.\d+)?)\s*LU\b", re.MULTILINE)
_EBUR_TP_RE = re.compile(r"^\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS\b", re.MULTILINE)

_BLACK_RE = re.compile(
    r"black_start:(-?\d+(?:\.\d+)?)\s+black_end:(-?\d+(?:\.\d+)?)\s+black_duration:(-?\d+(?:\.\d+)?)"
)
_FREEZE_START_RE = re.compile(r"freeze_start:\s*(-?\d+(?:\.\d+)?)")
_FREEZE_DURATION_RE = re.compile(r"freeze_duration:\s*(-?\d+(?:\.\d+)?)")
_FREEZE_END_ONLY_RE = re.compile(r"freeze_end:\s*(-?\d+(?:\.\d+)?)")
_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*(-?\d+(?:\.\d+)?)\s*\|\s*silence_duration:\s*(-?\d+(?:\.\d+)?)"
)

_FFMPEG_FILTER_CACHE: dict[str, set[str]] = {}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        text = str(val or "").strip()
        if not text or text.upper() == "N/A":
            return default
        num = float(text)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        text = str(val or "").strip()
        if not text or text.upper() == "N/A":
            return default
        return int(float(text))
    except (TypeError, ValueError):
        return default


def ffmpeg_available_filters(ffmpeg_bin: str | None = None) -> set[str]:
    """Return cached set of filter names compiled into the local ``ffmpeg`` binary."""
    resolved = ffmpeg_bin or shutil.which("ffmpeg") or ""
    if not resolved:
        return set()
    cached = _FFMPEG_FILTER_CACHE.get(resolved)
    if cached is not None:
        return set(cached)
    try:
        proc = subprocess.run(
            [resolved, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return set()
    found: set[str] = set()
    for line in (proc.stdout or "").splitlines():
        parts = line.strip().split()
        # Filter rows look like: "TS blackdetect V->V Detect video intervals..."
        if len(parts) >= 3 and "->" in parts[2]:
            found.add(parts[1].strip())
    _FFMPEG_FILTER_CACHE[resolved] = found
    return set(found)


def ffmpeg_has_filter(filter_name: str, ffmpeg_bin: str | None = None) -> bool:
    """Return True when the local ``ffmpeg`` binary supports ``filter_name``."""
    return str(filter_name or "").strip() in ffmpeg_available_filters(ffmpeg_bin)


def probe_media_streams(
    media_path: str | Path,
    *,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Run ``ffprobe`` and return normalized container, video, and audio stream facts."""
    target = Path(media_path).expanduser().resolve()
    info: dict[str, Any] = {
        "ok": False,
        "path": str(target),
        "size_bytes": 0,
        "duration_s": 0.0,
        "video_codec": "",
        "width": 0,
        "height": 0,
        "pix_fmt": "",
        "fps": 0.0,
        "video_bitrate": 0,
        "video_duration_s": None,
        "audio_codec": "",
        "sample_rate": 0,
        "channels": 0,
        "audio_bitrate": 0,
        "audio_duration_s": None,
        "subtitle_streams": 0,
        "errors": [],
    }
    if not target.is_file():
        info["errors"].append(f"Media file does not exist: {target}")
        return info
    size_bytes = target.stat().st_size
    info["size_bytes"] = size_bytes
    if size_bytes <= 0:
        info["errors"].append("Media file is empty (0 bytes).")
        return info

    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        info["errors"].append("ffprobe not found on PATH.")
        return info

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(target),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        info["errors"].append(f"ffprobe timed out after {timeout_s}s.")
        return info
    if proc.returncode != 0:
        info["errors"].append(f"ffprobe failed: {(proc.stderr or '').strip()}")
        return info

    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        info["errors"].append(f"ffprobe emitted invalid JSON: {exc}")
        return info

    fmt = data.get("format") or {}
    info["duration_s"] = _safe_float(fmt.get("duration"), 0.0)
    for st in data.get("streams") or []:
        stype = str(st.get("codec_type") or "")
        if stype == "video" and not info["video_codec"]:
            info["video_codec"] = str(st.get("codec_name") or "")
            info["width"] = _safe_int(st.get("width"), 0)
            info["height"] = _safe_int(st.get("height"), 0)
            info["pix_fmt"] = str(st.get("pix_fmt") or "")
            info["video_bitrate"] = _safe_int(st.get("bit_rate"), 0)
            v_dur = _safe_float(st.get("duration"), -1.0)
            if v_dur >= 0.0:
                info["video_duration_s"] = v_dur
            rate = str(st.get("r_frame_rate") or "0/1")
            if "/" in rate:
                num, den = rate.split("/", 1)
                den_val = _safe_float(den, 0.0)
                if den_val > 0:
                    info["fps"] = _safe_float(num, 0.0) / den_val
            else:
                info["fps"] = _safe_float(rate, 0.0)
        elif stype == "audio" and not info["audio_codec"]:
            info["audio_codec"] = str(st.get("codec_name") or "")
            info["sample_rate"] = _safe_int(st.get("sample_rate"), 0)
            info["channels"] = _safe_int(st.get("channels"), 0)
            info["audio_bitrate"] = _safe_int(st.get("bit_rate"), 0)
            a_dur = _safe_float(st.get("duration"), -1.0)
            if a_dur >= 0.0:
                info["audio_duration_s"] = a_dur
        elif stype == "subtitle":
            info["subtitle_streams"] += 1

    info["ok"] = len(info["errors"]) == 0
    return info


# ---------------------------------------------------------------------------
# Preflight Guardrails
# ---------------------------------------------------------------------------


def preflight_check_video_operation(
    operation: str,
    *,
    inputs: Sequence[str | Path] = (),
    output_path: str | Path | None = None,
    overwrite: bool = False,
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
    crf: int | None = None,
    target_lufs: float | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    require_ffmpeg: bool = True,
    require_ffprobe: bool = False,
    required_filters: Sequence[str] = (),
    probe_inputs: bool = False,
) -> PreflightResult:
    """Validate media operation parameters before invoking FFmpeg (fail-closed)."""
    errors: list[PreflightIssue] = []
    warnings: list[PreflightIssue] = []
    passed: list[str] = []

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if require_ffmpeg:
        if not ffmpeg_bin:
            errors.append(
                PreflightIssue(
                    code="MISSING_FFMPEG",
                    severity="error",
                    message="ffmpeg binary not found on PATH.",
                    suggestion="Install FFmpeg and ensure it is available on PATH.",
                )
            )
        else:
            passed.append("ffmpeg_available")
    if require_ffprobe:
        if not ffprobe_bin:
            errors.append(
                PreflightIssue(
                    code="MISSING_FFPROBE",
                    severity="error",
                    message="ffprobe binary not found on PATH.",
                    suggestion="Install FFmpeg/FFprobe and ensure ffprobe is on PATH.",
                )
            )
        else:
            passed.append("ffprobe_available")

    if required_filters and ffmpeg_bin:
        avail = ffmpeg_available_filters(ffmpeg_bin)
        for flt in required_filters:
            if flt not in avail:
                errors.append(
                    PreflightIssue(
                        code="MISSING_FFMPEG_FILTER",
                        severity="error",
                        message=f"Required FFmpeg filter '{flt}' is not supported by this FFmpeg build.",
                        suggestion="Use a build with that filter or select the built-in Qt fallback.",
                    )
                )
            else:
                passed.append(f"filter:{flt}")

    resolved_inputs: list[Path] = []
    for raw_in in inputs:
        p = Path(raw_in).expanduser().resolve()
        resolved_inputs.append(p)
        if not p.exists():
            errors.append(
                PreflightIssue(
                    code="INPUT_NOT_FOUND",
                    severity="error",
                    message=f"Input media does not exist: {p}",
                )
            )
        elif not p.is_file():
            errors.append(
                PreflightIssue(
                    code="INPUT_NOT_FILE",
                    severity="error",
                    message=f"Input path is not a regular file: {p}",
                )
            )
        elif p.stat().st_size <= 0:
            errors.append(
                PreflightIssue(
                    code="INPUT_EMPTY",
                    severity="error",
                    message=f"Input media is empty (0 bytes): {p}",
                )
            )
    if resolved_inputs and not any(e.code.startswith("INPUT_") for e in errors):
        passed.append(f"inputs_valid:{len(resolved_inputs)}")

    if output_path is not None:
        out_p = Path(output_path).expanduser().resolve()
        if any(out_p == inp for inp in resolved_inputs):
            errors.append(
                PreflightIssue(
                    code="OUTPUT_MATCHES_INPUT",
                    severity="error",
                    message=f"Output path cannot overwrite its own input file in place: {out_p}",
                    suggestion="Write to a separate output filename.",
                )
            )
        elif out_p.exists() and not overwrite:
            errors.append(
                PreflightIssue(
                    code="OUTPUT_EXISTS",
                    severity="error",
                    message=f"Output file already exists: {out_p}",
                    suggestion="Pass overwrite=True / --overwrite to replace an existing file.",
                )
            )
        else:
            passed.append("output_path_safe")

    if width is not None:
        w = int(width)
        if w < 16:
            errors.append(
                PreflightIssue(
                    code="INVALID_DIMENSIONS",
                    severity="error",
                    message=f"Output width {w} is too small (minimum 16).",
                )
            )
        elif w % 2 != 0:
            errors.append(
                PreflightIssue(
                    code="ODD_DIMENSIONS",
                    severity="error",
                    message=f"Output width {w} must be even for yuv420p H.264 compatibility.",
                    suggestion=f"Round width to {(w // 2) * 2}.",
                )
            )
        else:
            passed.append(f"width:{w}")

    if height is not None:
        h = int(height)
        if h < 16:
            errors.append(
                PreflightIssue(
                    code="INVALID_DIMENSIONS",
                    severity="error",
                    message=f"Output height {h} is too small (minimum 16).",
                )
            )
        elif h % 2 != 0:
            errors.append(
                PreflightIssue(
                    code="ODD_DIMENSIONS",
                    severity="error",
                    message=f"Output height {h} must be even for yuv420p H.264 compatibility.",
                    suggestion=f"Round height to {(h // 2) * 2}.",
                )
            )
        else:
            passed.append(f"height:{h}")

    if fps is not None:
        fps_v = float(fps)
        if not math.isfinite(fps_v) or fps_v <= 0.0 or fps_v > 240.0:
            errors.append(
                PreflightIssue(
                    code="INVALID_FPS",
                    severity="error",
                    message=f"FPS {fps!r} must be in (0, 240].",
                )
            )
        else:
            passed.append(f"fps:{fps_v:g}")

    if crf is not None:
        crf_v = int(crf)
        if crf_v < 0 or crf_v > 51:
            errors.append(
                PreflightIssue(
                    code="INVALID_CRF",
                    severity="error",
                    message=f"H.264 CRF {crf_v} must be between 0 and 51.",
                )
            )
        else:
            passed.append(f"crf:{crf_v}")

    if target_lufs is not None:
        lufs_v = float(target_lufs)
        if not math.isfinite(lufs_v) or lufs_v < -36.0 or lufs_v > -5.0:
            errors.append(
                PreflightIssue(
                    code="INVALID_TARGET_LUFS",
                    severity="error",
                    message=f"target_lufs {lufs_v} is outside safe broadcast range [-36, -5] LUFS.",
                    suggestion="Use -14.0 LUFS for YouTube/Shorts/Social or -16.0 LUFS for lectures/podcasts.",
                )
            )
        else:
            passed.append(f"target_lufs:{lufs_v:.1f}")

    if start_s is not None and float(start_s) < 0.0:
        errors.append(
            PreflightIssue(
                code="INVALID_START_TIME",
                severity="error",
                message=f"start_s ({start_s}) cannot be negative.",
            )
        )
    if end_s is not None and float(end_s) <= 0.0:
        errors.append(
            PreflightIssue(
                code="INVALID_END_TIME",
                severity="error",
                message=f"end_s ({end_s}) must be positive.",
            )
        )
    if (
        start_s is not None
        and end_s is not None
        and float(end_s) <= float(start_s) + 0.05
    ):
        errors.append(
            PreflightIssue(
                code="INVALID_TIME_RANGE",
                severity="error",
                message=f"end_s ({end_s}) must be greater than start_s ({start_s}).",
            )
        )

    if probe_inputs and ffprobe_bin and resolved_inputs and not errors:
        probed = [probe_media_streams(p) for p in resolved_inputs]
        for p_info in probed:
            if not p_info["ok"]:
                errors.append(
                    PreflightIssue(
                        code="PROBE_FAILED",
                        severity="error",
                        message=f"Failed to probe {p_info['path']}: {'; '.join(p_info['errors'])}",
                    )
                )
            elif not p_info["video_codec"]:
                errors.append(
                    PreflightIssue(
                        code="NO_VIDEO_STREAM",
                        severity="error",
                        message=f"Input has no video stream: {p_info['path']}",
                    )
                )
        if not errors and len(probed) == 1 and probed[0]["duration_s"] > 0:
            dur = float(probed[0]["duration_s"])
            if start_s is not None and float(start_s) >= dur:
                errors.append(
                    PreflightIssue(
                        code="START_PAST_EOF",
                        severity="error",
                        message=f"start_s ({start_s:.2f}s) exceeds media duration ({dur:.2f}s).",
                    )
                )
            if end_s is not None and float(end_s) > dur + 0.25:
                warnings.append(
                    PreflightIssue(
                        code="END_CLAMPED_TO_EOF",
                        severity="warning",
                        message=f"end_s ({end_s:.2f}s) exceeds media duration ({dur:.2f}s); will clamp to EOF.",
                    )
                )
        if not errors and len(probed) > 1:
            dims = {(p["width"], p["height"]) for p in probed}
            fps_vals = {round(float(p["fps"]), 2) for p in probed}
            audio_flags = {bool(p["audio_codec"]) for p in probed}
            if len(dims) > 1:
                warnings.append(
                    PreflightIssue(
                        code="RESOLUTION_MISMATCH",
                        severity="warning",
                        message=f"Input clips have differing resolutions ({sorted(dims)}); will normalize during merge.",
                    )
                )
            if len(fps_vals) > 1:
                warnings.append(
                    PreflightIssue(
                        code="FPS_MISMATCH",
                        severity="warning",
                        message=f"Input clips have differing frame rates ({sorted(fps_vals)}); will normalize FPS.",
                    )
                )
            if len(audio_flags) > 1:
                warnings.append(
                    PreflightIssue(
                        code="AUDIO_STREAM_MISMATCH",
                        severity="warning",
                        message="Some merge inputs lack an audio stream; silent stereo tracks will be synthesized for video-only clips.",
                    )
                )

    return PreflightResult(
        ok=len(errors) == 0,
        operation=operation,
        errors=errors,
        warnings=warnings,
        checks_passed=passed,
    )


# ---------------------------------------------------------------------------
# Deep FFmpeg Quality Gates
# ---------------------------------------------------------------------------


@dataclass
class DeepVideoQualityReport:
    """Comprehensive FFmpeg quality-gate audit (stream, EBU R128, black, freeze, silence, drift)."""

    ok: bool
    video_path: Path
    profile: str = "youtube_standard"
    quality_score: int = 100
    video_codec: str = ""
    width: int = 0
    height: int = 0
    pix_fmt: str = ""
    fps: float = 0.0
    video_bitrate: int = 0
    audio_codec: str = ""
    sample_rate: int = 0
    channels: int = 0
    audio_bitrate: int = 0
    duration_s: float = 0.0
    size_bytes: int = 0
    mean_volume_db: float | None = None
    max_volume_db: float | None = None
    clipping_warning: bool = False
    integrated_lufs: float | None = None
    loudness_range_lu: float | None = None
    true_peak_dbtp: float | None = None
    av_drift_s: float | None = None
    black_segments: list[MediaInterval] = field(default_factory=list)
    freeze_segments: list[MediaInterval] = field(default_factory=list)
    silence_segments: list[MediaInterval] = field(default_factory=list)
    gates: list[QualityGateCheck] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "video_path": str(self.video_path),
            "profile": self.profile,
            "quality_score": int(self.quality_score),
            "video_codec": self.video_codec,
            "width": self.width,
            "height": self.height,
            "pix_fmt": self.pix_fmt,
            "fps": round(float(self.fps), 3),
            "video_bitrate": self.video_bitrate,
            "audio_codec": self.audio_codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "audio_bitrate": self.audio_bitrate,
            "duration_s": round(float(self.duration_s), 3),
            "size_bytes": self.size_bytes,
            "size_mb": round(self.size_bytes / (1024.0 * 1024.0), 2),
            "mean_volume_db": self.mean_volume_db,
            "max_volume_db": self.max_volume_db,
            "clipping_warning": bool(self.clipping_warning),
            "integrated_lufs": self.integrated_lufs,
            "loudness_range_lu": self.loudness_range_lu,
            "true_peak_dbtp": self.true_peak_dbtp,
            "av_drift_s": (
                round(float(self.av_drift_s), 3)
                if self.av_drift_s is not None
                else None
            ),
            "black_segments": [s.to_dict() for s in self.black_segments],
            "freeze_segments": [s.to_dict() for s in self.freeze_segments],
            "silence_segments": [s.to_dict() for s in self.silence_segments],
            "gates": [g.to_dict() for g in self.gates],
            "warnings": list(self.warnings),
            "recommendations": list(self.recommendations),
            "errors": list(self.errors),
        }


def _parse_black_segments(
    stderr_text: str,
    *,
    duration_s: float,
    fade_edge_grace_s: float,
) -> list[MediaInterval]:
    out: list[MediaInterval] = []
    for m in _BLACK_RE.finditer(stderr_text):
        s0 = float(m.group(1))
        s1 = float(m.group(2))
        dur = float(m.group(3))
        # Ignore intentional short fade-in at video start or fade-out at video end.
        if s0 <= 0.15 and s1 <= fade_edge_grace_s:
            continue
        if duration_s > 0 and s1 >= duration_s - 0.15 and dur <= fade_edge_grace_s:
            continue
        out.append(MediaInterval(start_s=s0, end_s=s1, duration_s=dur))
    return out


def _parse_freeze_segments(
    stderr_text: str, *, duration_s: float
) -> list[MediaInterval]:
    out: list[MediaInterval] = []
    pending_start: float | None = None
    pending_duration: float | None = None
    for line in stderr_text.splitlines():
        if "lavfi.freezedetect" not in line and "freeze_" not in line:
            continue
        ms = _FREEZE_START_RE.search(line)
        md = _FREEZE_DURATION_RE.search(line)
        me = _FREEZE_END_ONLY_RE.search(line)
        if ms:
            pending_start = float(ms.group(1))
            if not md and not me:
                pending_duration = None
                continue
        if md:
            pending_duration = float(md.group(1))
            if not me:
                continue
        if me:
            end_s = float(me.group(1))
            if pending_duration is not None:
                dur = pending_duration
            elif pending_start is not None:
                dur = max(0.0, end_s - pending_start)
            else:
                dur = 0.0
            start_s = (
                pending_start if pending_start is not None else max(0.0, end_s - dur)
            )
            out.append(MediaInterval(start_s=start_s, end_s=end_s, duration_s=dur))
            pending_start = None
            pending_duration = None
    if pending_start is not None and duration_s > pending_start:
        dur = (
            pending_duration
            if pending_duration is not None
            else (duration_s - pending_start)
        )
        end_s = (
            min(duration_s, pending_start + dur)
            if pending_duration is not None
            else duration_s
        )
        out.append(MediaInterval(start_s=pending_start, end_s=end_s, duration_s=dur))
    return out


def parse_silence_segments(
    stderr_text: str, *, duration_s: float = 0.0
) -> list[MediaInterval]:
    """Parse ``ffmpeg -af silencedetect`` log lines into :class:`MediaInterval` spans."""
    out: list[MediaInterval] = []
    pending_start: float | None = None
    for line in stderr_text.splitlines():
        ms = _SILENCE_START_RE.search(line)
        if ms:
            pending_start = max(0.0, float(ms.group(1)))
            continue
        me = _SILENCE_END_RE.search(line)
        if me:
            end_s = float(me.group(1))
            dur = float(me.group(2))
            start_s = (
                pending_start if pending_start is not None else max(0.0, end_s - dur)
            )
            out.append(MediaInterval(start_s=start_s, end_s=end_s, duration_s=dur))
            pending_start = None
    if pending_start is not None and duration_s > pending_start + 0.05:
        out.append(
            MediaInterval(
                start_s=pending_start,
                end_s=duration_s,
                duration_s=duration_s - pending_start,
            )
        )
    return out


def _run_audio_quality_gates(
    target: Path,
    ffmpeg_bin: str,
    avail_filters: set[str],
    prof: QualityGateProfile,
    report: DeepVideoQualityReport,
    *,
    timeout_s: int,
) -> int:
    """Execute volumedetect, ebur128, and silencedetect in one audio pass; return score delta."""
    if not prof.check_audio:
        report.gates.append(
            QualityGateCheck(
                name="loudness_ebur128",
                status="skipped",
                detail=f"Skipped by quality profile '{prof.name}'.",
            )
        )
        return 0

    if not report.audio_codec:
        msg = "No audio stream present in video."
        report.warnings.append(msg)
        report.gates.append(
            QualityGateCheck(name="loudness_ebur128", status="warn", detail=msg)
        )
        return -15

    a_filters: list[str] = ["volumedetect"]
    if "ebur128" in avail_filters:
        a_filters.append("ebur128=peak=true")
    if prof.check_silence and "silencedetect" in avail_filters:
        a_filters.append(
            f"silencedetect=noise={prof.silence_noise_db:g}dB:d={prof.silence_min_duration_s:g}"
        )
    audio_cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(target),
        "-vn",
        "-af",
        ",".join(a_filters),
        "-f",
        "null",
        "-",
    ]
    try:
        a_proc = subprocess.run(
            audio_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        report.errors.append(f"Audio quality-gate pass timed out after {timeout_s}s.")
        return -25

    a_log = f"{a_proc.stdout}\n{a_proc.stderr}"
    if a_proc.returncode != 0:
        err_msg = (
            f"Audio quality-gate pass failed (rc={a_proc.returncode}): "
            f"{(a_proc.stderr or '').strip()[-400:]}"
        )
        report.errors.append(err_msg)
        report.gates.append(
            QualityGateCheck(name="loudness_ebur128", status="fail", detail=err_msg)
        )
        return -30

    delta = 0
    m_mean = _VOL_MEAN_RE.search(a_log)
    m_max = _VOL_MAX_RE.search(a_log)
    if m_mean:
        report.mean_volume_db = float(m_mean.group(1))
    if m_max:
        report.max_volume_db = float(m_max.group(1))
        if report.max_volume_db >= -0.05:
            report.clipping_warning = True

    i_matches = _EBUR_I_RE.findall(a_log)
    lra_matches = _EBUR_LRA_RE.findall(a_log)
    tp_matches = _EBUR_TP_RE.findall(a_log)
    if i_matches:
        report.integrated_lufs = float(i_matches[-1])
    if lra_matches:
        report.loudness_range_lu = float(lra_matches[-1])
    if tp_matches:
        report.true_peak_dbtp = float(tp_matches[-1])

    if report.integrated_lufs is not None:
        diff = abs(report.integrated_lufs - prof.target_lufs)
        tp_exceeded = (
            report.true_peak_dbtp is not None
            and report.true_peak_dbtp > prof.max_true_peak_dbtp
        )
        if report.integrated_lufs <= -65.0:
            delta -= 20
            msg = f"Audio track appears nearly silent ({report.integrated_lufs:.1f} LUFS)."
            report.warnings.append(msg)
            report.recommendations.append(
                "Verify narration synthesis or use quality_profile='silent_preview' for dry runs."
            )
            report.gates.append(
                QualityGateCheck(
                    name="loudness_ebur128",
                    status="warn",
                    detail=msg,
                    measured={
                        "integrated_lufs": report.integrated_lufs,
                        "true_peak_dbtp": report.true_peak_dbtp,
                    },
                )
            )
        elif diff > prof.lufs_tolerance or tp_exceeded:
            delta -= 10
            parts: list[str] = []
            if diff > prof.lufs_tolerance:
                parts.append(
                    f"integrated loudness {report.integrated_lufs:.1f} LUFS differs from "
                    f"target {prof.target_lufs:.1f} ± {prof.lufs_tolerance:.1f} LUFS"
                )
            if tp_exceeded:
                parts.append(
                    f"true peak {report.true_peak_dbtp:.1f} dBTP > {prof.max_true_peak_dbtp:.1f} dBTP"
                )
            msg = "; ".join(parts)
            report.warnings.append(msg)
            report.recommendations.append(
                f"Normalize with FFmpeg loudnorm=I={prof.target_lufs:.1f}:TP=-1.5:LRA=11."
            )
            report.gates.append(
                QualityGateCheck(
                    name="loudness_ebur128",
                    status="warn",
                    detail=msg,
                    measured={
                        "integrated_lufs": report.integrated_lufs,
                        "loudness_range_lu": report.loudness_range_lu,
                        "true_peak_dbtp": report.true_peak_dbtp,
                    },
                )
            )
        else:
            report.gates.append(
                QualityGateCheck(
                    name="loudness_ebur128",
                    status="pass",
                    detail=(
                        f"Integrated {report.integrated_lufs:.1f} LUFS "
                        f"(target {prof.target_lufs:.1f} LUFS), "
                        f"TP={report.true_peak_dbtp} dBTP"
                    ),
                    measured={
                        "integrated_lufs": report.integrated_lufs,
                        "loudness_range_lu": report.loudness_range_lu,
                        "true_peak_dbtp": report.true_peak_dbtp,
                    },
                )
            )
    elif report.clipping_warning:
        delta -= 10
        report.warnings.append(
            f"Audio peak reached {report.max_volume_db:.2f} dB (clipping risk)."
        )

    if prof.check_silence and "silencedetect" in avail_filters:
        raw_silences = parse_silence_segments(a_log, duration_s=report.duration_s)
        interior_silences = [
            s
            for s in raw_silences
            if not (
                (s.start_s <= 0.1 and s.end_s <= 1.5)
                or (
                    report.duration_s > 0
                    and s.end_s >= report.duration_s - 0.1
                    and s.duration_s <= 1.5
                )
            )
        ]
        report.silence_segments = interior_silences
        if interior_silences:
            longest = max(s.duration_s for s in interior_silences)
            delta -= min(15, 5 * len(interior_silences))
            msg = (
                f"Detected {len(interior_silences)} long silence span(s) "
                f"(longest {longest:.2f}s >= {prof.silence_min_duration_s:.1f}s)."
            )
            report.warnings.append(msg)
            report.recommendations.append(
                "Inspect audio gaps or run 'annolid-run video-studio trim-silence'."
            )
            report.gates.append(
                QualityGateCheck(
                    name="silence_detect",
                    status="warn",
                    detail=msg,
                    measured={
                        "count": len(interior_silences),
                        "longest_s": round(longest, 3),
                    },
                )
            )
        else:
            report.gates.append(
                QualityGateCheck(
                    name="silence_detect",
                    status="pass",
                    detail=f"No dead-air gaps >= {prof.silence_min_duration_s:.1f}s detected.",
                    measured={"count": 0},
                )
            )
    return delta


def _run_visual_quality_gates(
    target: Path,
    ffmpeg_bin: str,
    avail_filters: set[str],
    prof: QualityGateProfile,
    report: DeepVideoQualityReport,
    *,
    timeout_s: int,
) -> int:
    """Execute blackdetect and freezedetect in one visual pass; return score delta."""
    v_filters: list[str] = []
    if prof.check_black and "blackdetect" in avail_filters:
        v_filters.append(
            f"blackdetect=d={prof.black_min_duration_s:g}"
            f":pix_th={prof.black_pix_threshold:g}"
            f":pic_th={prof.black_pic_threshold:g}"
        )
    if prof.check_freeze and "freezedetect" in avail_filters:
        v_filters.append(
            f"freezedetect=n={prof.freeze_noise_db:g}dB:d={prof.freeze_min_duration_s:g}"
        )
    if not v_filters:
        return 0

    video_cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(target),
        "-an",
        "-vf",
        ",".join(v_filters),
        "-f",
        "null",
        "-",
    ]
    try:
        v_proc = subprocess.run(
            video_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        report.errors.append(
            f"Video visual quality-gate pass timed out after {timeout_s}s."
        )
        return -25

    v_log = f"{v_proc.stdout}\n{v_proc.stderr}"
    if v_proc.returncode != 0:
        err_msg = (
            f"Video visual quality-gate pass failed (rc={v_proc.returncode}): "
            f"{(v_proc.stderr or '').strip()[-400:]}"
        )
        report.errors.append(err_msg)
        report.gates.append(
            QualityGateCheck(name="visual_decode", status="fail", detail=err_msg)
        )
        return -30

    delta = 0
    if prof.check_black and "blackdetect" in avail_filters:
        blacks = _parse_black_segments(
            v_log,
            duration_s=report.duration_s,
            fade_edge_grace_s=prof.fade_edge_grace_s,
        )
        report.black_segments = blacks
        if blacks:
            longest_b = max(b.duration_s for b in blacks)
            delta -= min(20, 8 * len(blacks))
            msg = (
                f"Detected {len(blacks)} unexpected black-frame span(s) "
                f"(longest {longest_b:.2f}s)."
            )
            report.warnings.append(msg)
            report.recommendations.append(
                "Check scene transitions or render with profile='dark_lecture' for intentional dark scenes."
            )
            report.gates.append(
                QualityGateCheck(
                    name="black_frames",
                    status="warn",
                    detail=msg,
                    measured={
                        "count": len(blacks),
                        "longest_s": round(longest_b, 3),
                    },
                )
            )
        else:
            report.gates.append(
                QualityGateCheck(
                    name="black_frames",
                    status="pass",
                    detail="No unexpected black-frame spans detected.",
                    measured={"count": 0},
                )
            )

    if prof.check_freeze and "freezedetect" in avail_filters:
        freezes = _parse_freeze_segments(v_log, duration_s=report.duration_s)
        report.freeze_segments = freezes
        if freezes:
            longest_f = max(f.duration_s for f in freezes)
            delta -= min(15, 6 * len(freezes))
            msg = (
                f"Detected {len(freezes)} frozen-frame span(s) >= {prof.freeze_min_duration_s:.1f}s "
                f"(longest {longest_f:.2f}s)."
            )
            report.warnings.append(msg)
            report.recommendations.append(
                "Add progressive reveals, camera motion, or ValueTracker animation to break long static holds."
            )
            report.gates.append(
                QualityGateCheck(
                    name="freeze_frames",
                    status="warn",
                    detail=msg,
                    measured={
                        "count": len(freezes),
                        "longest_s": round(longest_f, 3),
                    },
                )
            )
        else:
            report.gates.append(
                QualityGateCheck(
                    name="freeze_frames",
                    status="pass",
                    detail=f"No static freezes >= {prof.freeze_min_duration_s:.1f}s detected.",
                    measured={"count": 0},
                )
            )
    return delta


def run_video_quality_gates(
    video_path: str | Path,
    *,
    profile: str | QualityGateProfile = "youtube_standard",
    timeout_s: int = 90,
) -> DeepVideoQualityReport:
    """Run KinoCut-inspired FFmpeg quality gates on a rendered or edited MP4."""
    prof = (
        profile
        if isinstance(profile, QualityGateProfile)
        else get_quality_profile(profile)
    )
    target = Path(video_path).expanduser().resolve()
    report = DeepVideoQualityReport(
        ok=False,
        video_path=target,
        profile=prof.name,
        quality_score=100,
    )

    probed = probe_media_streams(target, timeout_s=min(30, timeout_s))
    report.size_bytes = int(probed["size_bytes"])
    report.duration_s = float(probed["duration_s"])
    report.video_codec = str(probed["video_codec"])
    report.width = int(probed["width"])
    report.height = int(probed["height"])
    report.pix_fmt = str(probed["pix_fmt"])
    report.fps = float(probed["fps"])
    report.video_bitrate = int(probed["video_bitrate"])
    report.audio_codec = str(probed["audio_codec"])
    report.sample_rate = int(probed["sample_rate"])
    report.channels = int(probed["channels"])
    report.audio_bitrate = int(probed["audio_bitrate"])
    report.errors.extend(probed["errors"])

    if not report.errors:
        if not report.video_codec:
            report.errors.append("No video stream detected.")
        if report.width <= 0 or report.height <= 0:
            report.errors.append(
                f"Invalid video dimensions: {report.width}x{report.height}."
            )
        if report.duration_s <= 0.0:
            report.errors.append("Reported duration is 0s.")

    if report.errors:
        report.quality_score = 0
        report.gates.append(
            QualityGateCheck(
                name="container_streams",
                status="fail",
                detail="; ".join(report.errors),
            )
        )
        return report

    report.gates.append(
        QualityGateCheck(
            name="container_streams",
            status="pass",
            detail=(
                f"{report.video_codec} {report.width}x{report.height} ({report.pix_fmt}) "
                f"@ {report.fps:.2f} fps, duration={report.duration_s:.2f}s"
            ),
            measured={
                "width": report.width,
                "height": report.height,
                "fps": round(report.fps, 3),
                "duration_s": round(report.duration_s, 3),
                "pix_fmt": report.pix_fmt,
            },
        )
    )

    score = 100
    if report.pix_fmt and report.pix_fmt != "yuv420p":
        score -= 8
        report.warnings.append(
            f"Pixel format is '{report.pix_fmt}' instead of 'yuv420p'; some browsers/players may fail to decode."
        )
        report.recommendations.append("Re-encode with -pix_fmt yuv420p.")

    if prof.max_duration_s is not None and report.duration_s > prof.max_duration_s:
        score -= 12
        msg = (
            f"Duration {report.duration_s:.1f}s exceeds '{prof.name}' target limit "
            f"({prof.max_duration_s:.0f}s)."
        )
        report.warnings.append(msg)
        report.recommendations.append(
            f"Trim or repurpose a highlight slice <= {prof.max_duration_s:.0f}s."
        )
        report.gates.append(
            QualityGateCheck(
                name="duration_limit",
                status="warn",
                detail=msg,
                measured={
                    "duration_s": round(report.duration_s, 3),
                    "max_duration_s": prof.max_duration_s,
                },
            )
        )

    v_dur = probed.get("video_duration_s")
    a_dur = probed.get("audio_duration_s")
    if v_dur is not None and a_dur is not None:
        drift = abs(float(v_dur) - float(a_dur))
        report.av_drift_s = drift
        if drift > prof.max_av_drift_s:
            score -= 10
            msg = f"Audio/video stream duration drift is {drift:.2f}s (> {prof.max_av_drift_s:.2f}s)."
            report.warnings.append(msg)
            report.recommendations.append(
                "Check voiceover timeline or re-mux with -shortest."
            )
            report.gates.append(
                QualityGateCheck(
                    name="av_sync_drift",
                    status="warn",
                    detail=msg,
                    measured={"av_drift_s": round(drift, 3)},
                )
            )
        else:
            report.gates.append(
                QualityGateCheck(
                    name="av_sync_drift",
                    status="pass",
                    detail=f"A/V duration drift {drift:.3f}s within {prof.max_av_drift_s:.2f}s limit.",
                    measured={"av_drift_s": round(drift, 3)},
                )
            )

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        report.warnings.append(
            "ffmpeg binary not found; skipped loudness, black-frame, freeze, and silence gates."
        )
        report.quality_score = max(0, score)
        report.ok = True
        return report

    avail_filters = ffmpeg_available_filters(ffmpeg_bin)
    score += _run_audio_quality_gates(
        target, ffmpeg_bin, avail_filters, prof, report, timeout_s=timeout_s
    )
    score += _run_visual_quality_gates(
        target, ffmpeg_bin, avail_filters, prof, report, timeout_s=timeout_s
    )

    report.quality_score = max(0, min(100, int(score)))
    report.ok = len(report.errors) == 0
    return report


# ---------------------------------------------------------------------------
# Verifiable Video Receipts (video_receipt.json)
# ---------------------------------------------------------------------------


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def build_artifact_digest(
    role: str,
    path: str | Path,
    *,
    relative_to: Path | None = None,
) -> ArtifactDigest:
    """Build an :class:`ArtifactDigest` for an existing or missing file."""
    resolved = Path(path).expanduser().resolve()
    display = str(resolved)
    if relative_to is not None:
        try:
            display = str(resolved.relative_to(relative_to.expanduser().resolve()))
        except ValueError:
            display = str(resolved)
    if not resolved.is_file():
        return ArtifactDigest(
            role=role, path=display, size_bytes=0, sha256="", exists=False
        )
    return ArtifactDigest(
        role=role,
        path=display,
        size_bytes=resolved.stat().st_size,
        sha256=sha256_file(resolved),
        exists=True,
    )


def build_video_receipt(
    *,
    workflow: str,
    intent: str,
    base_dir: str | Path | None = None,
    inputs: Sequence[tuple[str, str | Path]] = (),
    outputs: Sequence[tuple[str, str | Path]] = (),
    operations: Sequence[Mapping[str, Any]] = (),
    guardrails: Mapping[str, Any] | None = None,
    quality: Mapping[str, Any] | None = None,
    review_artifacts: Mapping[str, Any] | None = None,
) -> VideoReceipt:
    """Construct a structured :class:`VideoReceipt` with SHA-256 digests and pending review."""
    rel_root = Path(base_dir).expanduser().resolve() if base_dir is not None else None
    in_digests = [
        build_artifact_digest(role, p, relative_to=rel_root)
        for role, p in inputs
        if p is not None and str(p).strip()
    ]
    out_digests = [
        build_artifact_digest(role, p, relative_to=rel_root)
        for role, p in outputs
        if p is not None and str(p).strip()
    ]
    return VideoReceipt(
        schema_version=VIDEO_RECEIPT_SCHEMA_VERSION,
        receipt_id=uuid.uuid4().hex[:16],
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        workflow=str(workflow),
        intent=str(intent),
        inputs=in_digests,
        outputs=out_digests,
        operations=[dict(op) for op in operations],
        guardrails=dict(guardrails or {}),
        quality=dict(quality) if quality is not None else None,
        review_artifacts=dict(review_artifacts or {}),
        human_review={
            "status": "pending",
            "reviewed_by": None,
            "reviewed_at_utc": None,
            "notes": "",
        },
    )


def write_video_receipt(receipt: VideoReceipt, receipt_path: str | Path) -> Path:
    """Atomically write ``video_receipt.json`` to disk."""
    target = Path(receipt_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target, receipt.to_dict())
    return target


def verify_video_receipt(
    receipt_path: str | Path,
    *,
    check_inputs: bool = False,
) -> dict[str, Any]:
    """Re-hash recorded outputs (and optionally inputs) to verify provenance integrity."""
    rpath = Path(receipt_path).expanduser().resolve()
    if not rpath.is_file():
        return {
            "ok": False,
            "receipt_path": str(rpath),
            "error": f"Receipt file does not exist: {rpath}",
            "verified_outputs": [],
            "mismatches": [],
            "human_review": {"status": "unknown"},
        }
    try:
        data = json.loads(rpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "receipt_path": str(rpath),
            "error": f"Failed to parse receipt JSON: {exc}",
            "verified_outputs": [],
            "mismatches": [],
            "human_review": {"status": "unknown"},
            "ready_to_publish": False,
        }
    if not isinstance(data, dict):
        return {
            "ok": False,
            "receipt_path": str(rpath),
            "error": "Receipt JSON root must be an object.",
            "verified_outputs": [],
            "mismatches": [],
            "human_review": {"status": "unknown"},
            "ready_to_publish": False,
        }
    receipt = VideoReceipt.from_dict(data)
    base_dir = rpath.parent

    def _resolve_entry_path(raw: str) -> Path:
        p = Path(raw).expanduser()
        return p.resolve() if p.is_absolute() else (base_dir / p).resolve()

    verified_outputs: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []

    def _check_group(items: Sequence[ArtifactDigest], group: str) -> None:
        for item in items:
            resolved = _resolve_entry_path(item.path)
            if not item.exists:
                continue
            if not item.sha256:
                mismatches.append(
                    {
                        "group": group,
                        "role": item.role,
                        "path": item.path,
                        "reason": "missing_sha256",
                    }
                )
                continue
            if not resolved.is_file():
                mismatches.append(
                    {
                        "group": group,
                        "role": item.role,
                        "path": item.path,
                        "reason": "missing_on_disk",
                    }
                )
                continue
            actual_hash = sha256_file(resolved)
            actual_size = resolved.stat().st_size
            if actual_hash != item.sha256:
                mismatches.append(
                    {
                        "group": group,
                        "role": item.role,
                        "path": item.path,
                        "reason": "sha256_mismatch",
                        "expected_sha256": item.sha256,
                        "actual_sha256": actual_hash,
                    }
                )
            else:
                if group == "outputs":
                    verified_outputs.append(
                        {
                            "role": item.role,
                            "path": item.path,
                            "size_bytes": actual_size,
                            "sha256": actual_hash,
                        }
                    )

    _check_group(receipt.outputs, "outputs")
    if check_inputs:
        _check_group(receipt.inputs, "inputs")
    if not verified_outputs and not mismatches:
        mismatches.append(
            {
                "group": "outputs",
                "role": "",
                "path": "",
                "reason": "no_outputs_recorded",
            }
        )

    review_status = str(receipt.human_review.get("status") or "pending")
    return {
        "ok": len(mismatches) == 0,
        "receipt_path": str(rpath),
        "receipt_id": receipt.receipt_id,
        "workflow": receipt.workflow,
        "intent": receipt.intent,
        "verified_outputs_count": len(verified_outputs),
        "verified_outputs": verified_outputs,
        "mismatches": mismatches,
        "human_review": dict(receipt.human_review),
        "ready_to_publish": len(mismatches) == 0 and review_status == "approved",
    }


def approve_video_receipt(
    receipt_path: str | Path,
    *,
    reviewer: str,
    notes: str = "",
    status: str = "approved",
) -> dict[str, Any]:
    """Record a human-in-the-loop review decision in ``video_receipt.json``."""
    norm_status = str(status or "approved").strip().lower()
    if norm_status not in {"approved", "rejected", "pending"}:
        raise ValueError(
            f"Unsupported review status {status!r}; expected 'approved', 'rejected', or 'pending'."
        )
    rpath = Path(receipt_path).expanduser().resolve()
    if not rpath.is_file():
        raise FileNotFoundError(f"Video receipt not found: {rpath}")
    data = json.loads(rpath.read_text(encoding="utf-8"))
    receipt = VideoReceipt.from_dict(data)
    receipt.human_review = {
        "status": norm_status,
        "reviewed_by": str(reviewer or "").strip() or None,
        "reviewed_at_utc": (
            datetime.now(timezone.utc).isoformat()
            if norm_status in {"approved", "rejected"}
            else None
        ),
        "notes": str(notes or "").strip(),
    }
    write_video_receipt(receipt, rpath)
    return {
        "ok": True,
        "receipt_path": str(rpath),
        "receipt_id": receipt.receipt_id,
        "human_review": dict(receipt.human_review),
    }


__all__ = (
    "DeepVideoQualityReport",
    "approve_video_receipt",
    "build_artifact_digest",
    "build_video_receipt",
    "ffmpeg_available_filters",
    "ffmpeg_has_filter",
    "parse_silence_segments",
    "preflight_check_video_operation",
    "probe_media_streams",
    "run_video_quality_gates",
    "sha256_file",
    "verify_video_receipt",
    "write_video_receipt",
)
