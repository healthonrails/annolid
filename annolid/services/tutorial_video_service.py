"""Shared end-to-end orchestration service for Annolid tutorial video production.

Combines:
- Declarative storyboards (``annolid.domain.tutorial_video``)
- Annolid's shared Voice Service (``annolid.services.voice_service.narrate_scenes``)
  plus deterministic silent preview mode for fast layout iteration
- Offscreen Qt/QPainter + FFmpeg studio rendering (``tutorial_video_renderer``)
- Automated ``ffprobe`` stream and ``ffmpeg volumedetect`` audio verification
- Reproducible YouTube (with exact ``MM:SS`` chapters), X post, and README bundles
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Callable, Sequence
import wave

from annolid.domain.tutorial_video import (
    LAYOUT_DESCRIPTIONS,
    SUPPORTED_LAYOUTS,
    SUPPORTED_THEMES,
    TutorialVideoSpec,
    build_starter_tutorial_spec,
    estimate_narration_duration_s,
    load_tutorial_spec,
    resolve_spec_asset_path,
    sanitize_output_filename,
    save_tutorial_spec,
    scaffold_tutorial_spec_from_markdown,
    validate_tutorial_spec,
)
from annolid.services.tutorial_video_renderer import (
    THEMES,
    SceneHook,
    compose_tutorial_video,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

_VOL_MEAN_RE = re.compile(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")
_VOL_MAX_RE = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")


@dataclass
class VideoVerificationReport:
    """Structured ``ffprobe`` + audio loudness audit for a rendered tutorial MP4."""

    ok: bool
    video_path: Path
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
    quality_profile: str | None = None
    quality_score: int | None = None
    integrated_lufs: float | None = None
    loudness_range_lu: float | None = None
    true_peak_dbtp: float | None = None
    av_drift_s: float | None = None
    black_segments: list[dict[str, float]] = field(default_factory=list)
    freeze_segments: list[dict[str, float]] = field(default_factory=list)
    silence_segments: list[dict[str, float]] = field(default_factory=list)
    gates: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": bool(self.ok),
            "video_path": str(self.video_path),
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
            "errors": list(self.errors),
        }
        if self.quality_profile is not None or self.gates:
            payload.update(
                {
                    "quality_profile": self.quality_profile,
                    "quality_score": self.quality_score,
                    "integrated_lufs": self.integrated_lufs,
                    "loudness_range_lu": self.loudness_range_lu,
                    "true_peak_dbtp": self.true_peak_dbtp,
                    "av_drift_s": self.av_drift_s,
                    "black_segments": list(self.black_segments),
                    "freeze_segments": list(self.freeze_segments),
                    "silence_segments": list(self.silence_segments),
                    "gates": list(self.gates),
                    "warnings": list(self.warnings),
                    "recommendations": list(self.recommendations),
                }
            )
        return payload


@dataclass
class VoiceoverPrepared:
    """Resolved voiceover artifacts and per-scene ``(start_s, end_s)`` timings."""

    voiceover_dir: Path
    manifest_path: Path
    master_audio_path: Path
    srt_path: Path | None
    timings: list[tuple[float, float]]
    total_duration_s: float
    voice_description: str
    manifest: dict[str, Any]


@dataclass
class PublishBundleResult:
    """Generated YouTube, X post, and README metadata files."""

    youtube_description_path: Path
    x_post_path: Path
    readme_path: Path
    chapters: list[dict[str, Any]]


@dataclass
class TutorialVideoBuildResult:
    """Complete output inventory for ``render_tutorial_video``."""

    output_dir: Path
    spec_path: Path | None
    video_path: Path
    thumbnail_path: Path
    captions_path: Path | None
    voiceover_dir: Path
    voiceover_manifest_path: Path
    voice_description: str
    qa_stills: list[Path]
    timings: list[tuple[float, float]]
    duration_s: float
    size_bytes: int
    youtube_description_path: Path | None = None
    x_post_path: Path | None = None
    readme_path: Path | None = None
    verification: VideoVerificationReport | None = None
    receipt_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True if self.verification is None else bool(self.verification.ok),
            "output_dir": str(self.output_dir),
            "spec_path": str(self.spec_path) if self.spec_path else None,
            "video_path": str(self.video_path),
            "thumbnail_path": str(self.thumbnail_path),
            "captions_path": str(self.captions_path) if self.captions_path else None,
            "voiceover_dir": str(self.voiceover_dir),
            "voiceover_manifest_path": str(self.voiceover_manifest_path),
            "voice_description": self.voice_description,
            "qa_stills": [str(p) for p in self.qa_stills],
            "duration_s": round(float(self.duration_s), 2),
            "size_bytes": self.size_bytes,
            "size_mb": round(self.size_bytes / (1024.0 * 1024.0), 2),
            "youtube_description_path": str(self.youtube_description_path)
            if self.youtube_description_path
            else None,
            "x_post_path": str(self.x_post_path) if self.x_post_path else None,
            "readme_path": str(self.readme_path) if self.readme_path else None,
            "receipt_path": str(self.receipt_path) if self.receipt_path else None,
            "verification": self.verification.to_dict() if self.verification else None,
        }


def list_tutorial_layouts() -> list[dict[str, str]]:
    """Return all built-in declarative scene layouts and descriptions."""
    return [
        {"name": name, "description": LAYOUT_DESCRIPTIONS.get(name, "")}
        for name in SUPPORTED_LAYOUTS
    ]


def list_tutorial_themes() -> list[dict[str, str]]:
    """Return all built-in studio color themes."""
    return [
        {
            "name": name,
            "accent": THEMES[name].accent,
            "highlight_secondary": THEMES[name].highlight_secondary,
        }
        for name in SUPPORTED_THEMES
    ]


def format_chapter_timestamp(seconds: float) -> str:
    """Format ``seconds`` as ``MM:SS`` (or ``H:MM:SS`` when >= 1 hour)."""
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _write_silent_wav(
    path: Path, duration_s: float, *, sample_rate: int = 44100
) -> None:
    """Write a clean 16-bit stereo PCM silent WAV file without external deps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(max(0.1, float(duration_s)) * sample_rate)))
    chunk = b"\x00\x00\x00\x00" * min(n_frames, sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        remaining = n_frames
        while remaining > 0:
            take = min(remaining, sample_rate)
            wf.writeframes(chunk[: take * 4])
            remaining -= take


def _resolve_manifest_relative_path(
    vo_dir: Path, raw_rel: str, field_name: str
) -> Path:
    """Resolve a path from ``voiceover_manifest.json`` strictly inside ``vo_dir``."""
    raw = str(raw_rel or "").strip()
    if not raw or "\x00" in raw:
        raise ValueError(
            f"Voiceover manifest field '{field_name}' contains an invalid path: {raw_rel!r}"
        )
    normalized = raw.replace("\\", "/")
    rel_path = Path(normalized)
    if rel_path.is_absolute() or rel_path.drive or ".." in rel_path.parts:
        raise ValueError(
            f"Voiceover manifest field '{field_name}' must be a relative path inside voiceover directory: {raw_rel!r}"
        )
    vo_root = vo_dir.resolve()
    resolved = (vo_root / rel_path).resolve()
    if resolved != vo_root and vo_root not in resolved.parents:
        raise ValueError(
            f"Voiceover manifest field '{field_name}' escapes voiceover directory: {raw_rel!r}"
        )
    return resolved


def _load_existing_voiceover_manifest(
    manifest_path: Path,
    spec: TutorialVideoSpec,
) -> VoiceoverPrepared:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    vo_dir = manifest_path.parent
    clips = list(manifest.get("clips") or [])
    by_id = {str(c.get("id") or ""): c for c in clips}

    timings: list[tuple[float, float]] = []
    if len(clips) == len(spec.scenes) and all(s.id in by_id for s in spec.scenes):
        ordered = [by_id[s.id] for s in spec.scenes]
    elif len(clips) == len(spec.scenes):
        ordered = clips
    else:
        raise ValueError(
            f"Voiceover manifest {manifest_path} defines {len(clips)} clip(s), "
            f"but storyboard defines {len(spec.scenes)} scene(s). "
            "Re-synthesize narration without --reuse-voiceover."
        )

    for clip in ordered:
        timings.append((float(clip["start_s"]), float(clip["end_s"])))

    master_rel = str(manifest.get("master_audio") or "master_audio.wav")
    master_path = _resolve_manifest_relative_path(vo_dir, master_rel, "master_audio")
    if not master_path.is_file():
        raise FileNotFoundError(
            f"Master audio referenced by {manifest_path} not found: {master_path}"
        )

    srt_rel = manifest.get("srt_file")
    srt_path = (
        _resolve_manifest_relative_path(vo_dir, str(srt_rel), "srt_file")
        if srt_rel
        else None
    )
    if srt_path is not None and not srt_path.is_file():
        srt_path = None

    total_dur = float(manifest.get("total_duration_s") or timings[-1][1])
    return VoiceoverPrepared(
        voiceover_dir=vo_dir,
        manifest_path=manifest_path,
        master_audio_path=master_path,
        srt_path=srt_path,
        timings=timings,
        total_duration_s=total_dur,
        voice_description=str(manifest.get("description") or "Reused voiceover"),
        manifest=manifest,
    )


def synthesize_tutorial_voiceover(
    spec: TutorialVideoSpec,
    out_dir: str | Path,
    *,
    base_dir: Path | None = None,
    reuse_existing: bool = False,
    silent: bool = False,
    silent_scene_duration_s: float | None = None,
    profile: str | None = None,
    engine: str | None = None,
    voice: str | None = None,
    prompt_path: str | None = None,
    speed: float | None = None,
    lang: str | None = None,
    add_chimes: bool | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> VoiceoverPrepared:
    """Prepare per-scene narration clips, master WAV, SRT captions, and timings.

    Uses ``annolid.services.voice_service.narrate_scenes`` by default (inheriting
    the user's active Annolid PDF Speech voice unless overridden). Pass
    ``reuse_existing=True`` to skip TTS after editing visual layout/spotlights,
    or ``silent=True`` to render deterministic silent previews without TTS.
    """
    out_root = Path(out_dir).expanduser().resolve()
    vo_dir = out_root / "voiceover"
    vo_dir.mkdir(parents=True, exist_ok=True)

    # 1. Explicit manifest_path or --reuse-voiceover shortcut
    if spec.voice.manifest_path:
        explicit_manifest = resolve_spec_asset_path(spec.voice.manifest_path, base_dir)
        return _load_existing_voiceover_manifest(explicit_manifest, spec)

    default_manifest = vo_dir / "voiceover_manifest.json"
    if reuse_existing and default_manifest.is_file():
        return _load_existing_voiceover_manifest(default_manifest, spec)

    # 2. Deterministic silent preview mode (no TTS dependencies or downloads)
    if silent:
        cursor = 0.0
        clips_meta: list[dict[str, Any]] = []
        timings: list[tuple[float, float]] = []
        srt_blocks: list[str] = []
        for idx, sc in enumerate(spec.scenes, start=1):
            if silent_scene_duration_s is not None:
                dur = max(0.5, float(silent_scene_duration_s))
            elif sc.duration_s is not None:
                dur = max(0.5, float(sc.duration_s))
            else:
                dur = estimate_narration_duration_s(sc.narration or sc.title)
            start_s = round(cursor, 3)
            end_s = round(cursor + dur, 3)
            timings.append((start_s, end_s))
            clip_text = sc.narration or sc.subtitle or sc.title
            clips_meta.append(
                {
                    "id": sc.id,
                    "file": None,
                    "duration_s": round(dur, 3),
                    "sample_rate": 44100,
                    "start_s": start_s,
                    "end_s": end_s,
                    "text": clip_text,
                }
            )
            srt_blocks.append(
                f"{idx}\n"
                f"{_format_srt_timestamp(start_s)} --> {_format_srt_timestamp(end_s)}\n"
                f"{clip_text}\n"
            )
            cursor = end_s
            if progress_callback:
                progress_callback(idx, len(spec.scenes), f"Timed silent scene {sc.id}")

        total_dur = round(cursor, 3)
        master_wav = vo_dir / "master_audio.wav"
        _write_silent_wav(master_wav, total_dur)

        srt_path = vo_dir / "captions.srt"
        atomic_write_text(srt_path, "\n".join(srt_blocks))

        manifest = {
            "engine": "silent",
            "description": "Silent preview track (44.1 kHz stereo)",
            "total_duration_s": total_dur,
            "master_audio": master_wav.name,
            "srt_file": srt_path.name,
            "clips": clips_meta,
        }
        atomic_write_json(default_manifest, manifest)
        return VoiceoverPrepared(
            voiceover_dir=vo_dir,
            manifest_path=default_manifest,
            master_audio_path=master_wav,
            srt_path=srt_path,
            timings=timings,
            total_duration_s=total_dur,
            voice_description=manifest["description"],
            manifest=manifest,
        )

    # 3. Real voiceover synthesis via Annolid's shared Voice Service
    from annolid.services.tts_pronunciation import (
        detect_document_language,
        normalize_tts_text,
    )
    from annolid.services.voice_service import NarrationScene, narrate_scenes

    explicit_lang = lang if lang is not None else spec.voice.lang
    captions = [
        sc.narration or sc.subtitle or sc.title or f"Scene {idx}."
        for idx, sc in enumerate(spec.scenes, start=1)
    ]
    if explicit_lang and str(explicit_lang).strip().lower() != "auto":
        effective_lang = str(explicit_lang).strip()
    else:
        effective_lang, _conf = detect_document_language(captions, fallback_lang="en")

    extra_pron = spec.voice.extra_pronunciations or None
    do_normalize = bool(spec.voice.normalize_pronunciations)

    narration_scenes = []
    for idx, (sc, cap) in enumerate(zip(spec.scenes, captions), start=1):
        if sc.tts is not None and str(sc.tts).strip():
            spoken = str(sc.tts).strip()
        elif do_normalize:
            spoken = normalize_tts_text(
                cap,
                lang=effective_lang,
                extra_pronunciations=extra_pron,
            )
        else:
            spoken = cap
        narration_scenes.append(
            NarrationScene(
                id=sc.id,
                filename=f"vo_{idx:02d}.wav",
                text=spoken,
                caption=cap,
                subtitle=cap,
            )
        )

    resolved_prompt = prompt_path or spec.voice.prompt_path
    if resolved_prompt:
        resolved_prompt = str(resolve_spec_asset_path(resolved_prompt, base_dir))

    batch = narrate_scenes(
        narration_scenes,
        vo_dir,
        profile=profile if profile is not None else spec.voice.profile,
        engine=engine if engine is not None else spec.voice.engine,
        voice=voice if voice is not None else spec.voice.voice,
        prompt_path=resolved_prompt,
        speed=speed if speed is not None else spec.voice.speed,
        lang=lang if lang is not None else spec.voice.lang,
        sentence_pause_s=float(spec.voice.sentence_pause_s),
        write_master_wav=True,
        write_srt=True,
        add_chimes=spec.voice.add_chimes if add_chimes is None else bool(add_chimes),
        lock_document_language=True,
        progress_callback=progress_callback,
    )
    return _load_existing_voiceover_manifest(batch.manifest_path, spec)


def verify_tutorial_video(
    video_path: str | Path,
    *,
    timeout_s: int = 45,
    quality_profile: str | None = None,
    deep_checks: bool = False,
) -> VideoVerificationReport:
    """Verify rendered MP4 streams with ``ffprobe`` and loudness (plus optional deep quality gates)."""
    if deep_checks or quality_profile is not None:
        from annolid.services.video_quality import run_video_quality_gates

        deep = run_video_quality_gates(
            video_path,
            profile=quality_profile or "youtube_standard",
            timeout_s=max(45, int(timeout_s)),
        )
        return VideoVerificationReport(
            ok=deep.ok,
            video_path=deep.video_path,
            video_codec=deep.video_codec,
            width=deep.width,
            height=deep.height,
            pix_fmt=deep.pix_fmt,
            fps=deep.fps,
            video_bitrate=deep.video_bitrate,
            audio_codec=deep.audio_codec,
            sample_rate=deep.sample_rate,
            channels=deep.channels,
            audio_bitrate=deep.audio_bitrate,
            duration_s=deep.duration_s,
            size_bytes=deep.size_bytes,
            mean_volume_db=deep.mean_volume_db,
            max_volume_db=deep.max_volume_db,
            clipping_warning=deep.clipping_warning,
            quality_profile=deep.profile,
            quality_score=deep.quality_score,
            integrated_lufs=deep.integrated_lufs,
            loudness_range_lu=deep.loudness_range_lu,
            true_peak_dbtp=deep.true_peak_dbtp,
            av_drift_s=(
                round(float(deep.av_drift_s), 3)
                if deep.av_drift_s is not None
                else None
            ),
            black_segments=[s.to_dict() for s in deep.black_segments],
            freeze_segments=[s.to_dict() for s in deep.freeze_segments],
            silence_segments=[s.to_dict() for s in deep.silence_segments],
            gates=[g.to_dict() for g in deep.gates],
            warnings=list(deep.warnings),
            recommendations=list(deep.recommendations),
            errors=list(deep.errors),
        )

    target = Path(video_path).expanduser().resolve()
    report = VideoVerificationReport(ok=False, video_path=target)
    if not target.is_file():
        report.errors.append(f"Video file does not exist: {target}")
        return report

    report.size_bytes = target.stat().st_size
    if report.size_bytes <= 0:
        report.errors.append("Video file is empty (0 bytes).")
        return report

    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        report.errors.append("ffprobe not found on PATH.")
        return report

    probe_cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(target),
    ]

    def _safe_float(val: Any, default: float = 0.0) -> float:
        try:
            text = str(val or "").strip()
            if not text or text.upper() == "N/A":
                return default
            num = float(text)
            return num if num == num else default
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

    try:
        proc = subprocess.run(
            probe_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        report.errors.append(f"ffprobe timed out after {timeout_s}s.")
        return report
    if proc.returncode != 0:
        report.errors.append(f"ffprobe failed: {proc.stderr.strip()}")
        return report

    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        report.errors.append(f"ffprobe emitted invalid JSON: {exc}")
        return report
    fmt = data.get("format") or {}
    report.duration_s = _safe_float(fmt.get("duration"), 0.0)

    for st in data.get("streams") or []:
        stype = str(st.get("codec_type") or "")
        if stype == "video" and not report.video_codec:
            report.video_codec = str(st.get("codec_name") or "")
            report.width = _safe_int(st.get("width"), 0)
            report.height = _safe_int(st.get("height"), 0)
            report.pix_fmt = str(st.get("pix_fmt") or "")
            report.video_bitrate = _safe_int(st.get("bit_rate"), 0)
            rate = str(st.get("r_frame_rate") or "0/1")
            if "/" in rate:
                num, den = rate.split("/", 1)
                den_val = _safe_float(den, 0.0)
                if den_val > 0:
                    report.fps = _safe_float(num, 0.0) / den_val
            else:
                report.fps = _safe_float(rate, 0.0)
        elif stype == "audio" and not report.audio_codec:
            report.audio_codec = str(st.get("codec_name") or "")
            report.sample_rate = _safe_int(st.get("sample_rate"), 0)
            report.channels = _safe_int(st.get("channels"), 0)
            report.audio_bitrate = _safe_int(st.get("bit_rate"), 0)

    if not report.video_codec:
        report.errors.append("No video stream detected.")
    if report.width <= 0 or report.height <= 0:
        report.errors.append(
            f"Invalid video dimensions: {report.width}x{report.height}."
        )
    if report.duration_s <= 0.0:
        report.errors.append("Reported duration is 0s.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and report.audio_codec:
        vol_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-i",
            str(target),
            "-vn",
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ]
        try:
            vol_proc = subprocess.run(
                vol_cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            combined = f"{vol_proc.stdout}\n{vol_proc.stderr}"
            m_mean = _VOL_MEAN_RE.search(combined)
            m_max = _VOL_MAX_RE.search(combined)
            if m_mean:
                report.mean_volume_db = float(m_mean.group(1))
            if m_max:
                report.max_volume_db = float(m_max.group(1))
                if report.max_volume_db >= -0.05:
                    report.clipping_warning = True
        except subprocess.TimeoutExpired:
            report.errors.append(f"ffmpeg volumedetect timed out after {timeout_s}s.")

    report.ok = len(report.errors) == 0
    return report


def generate_publish_assets(
    spec: TutorialVideoSpec,
    timings: Sequence[tuple[float, float]],
    out_dir: str | Path,
    *,
    voice_description: str = "",
    spec_filename: str = "storyboard.json",
    video_size_bytes: int | None = None,
) -> PublishBundleResult:
    """Write ``youtube_description.txt``, ``x_post.txt``, and ``README.txt`` atomically."""
    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    chapters: list[dict[str, Any]] = []
    chapter_lines: list[str] = []
    for sc, (t0, t1) in zip(spec.scenes, timings):
        ts = format_chapter_timestamp(t0)
        ch_title = sc.effective_chapter_title()
        chapters.append(
            {
                "scene_id": sc.id,
                "timestamp": ts,
                "start_s": round(float(t0), 2),
                "end_s": round(float(t1), 2),
                "title": ch_title,
            }
        )
        chapter_lines.append(f"{ts} {ch_title}")

    total_dur = float(timings[-1][1]) if timings else 0.0
    pub = spec.publish
    yt_titles = pub.youtube_titles or [
        f"{spec.title} (Step-by-Step Annolid Tutorial)",
        f"How to Run {spec.title} in Annolid — GUI & CLI Walkthrough",
    ]
    summary = pub.summary or f"Step-by-step walkthrough of {spec.title} in Annolid."
    bullets = pub.bullets or [sc.effective_chapter_title() for sc in spec.scenes[:5]]
    resources = pub.resources or [
        "Annolid Repository: https://github.com/healthonrails/annolid",
    ]
    tags = pub.tags or ["annolid", "tutorial", "open source", "computer vision"]
    hashtags = pub.x_hashtags or ["#Annolid", "#OpenSource"]

    yt_text = (
        "YouTube Title Options\n"
        "=====================\n"
        + "\n".join(f"{i}. {t}" for i, t in enumerate(yt_titles, start=1))
        + "\n\nYouTube Description\n"
        "===================\n"
        f"{summary}\n\n"
        "In this walkthrough, we cover:\n"
        + "\n".join(f"• {b}" for b in bullets)
        + "\n\nChapters\n"
        "--------\n" + "\n".join(chapter_lines) + "\n\nResources\n"
        "---------\n" + "\n".join(f"• {r}" for r in resources) + "\n\nTags\n"
        "----\n" + ", ".join(tags) + "\n"
    )
    yt_path = out_root / "youtube_description.txt"
    atomic_write_text(yt_path, yt_text)

    dur_label = (
        f"{total_dur / 60.0:.1f}-min"
        if total_dur >= 90.0
        else f"{int(round(total_dur))}-sec"
    )
    x_text = (
        "X / Twitter Post Options\n"
        "========================\n\n"
        "Option 1 (Launch Post):\n"
        f"{spec.title} — {dur_label} step-by-step walkthrough in @annolid:\n\n"
        + "\n".join(f"{i}. {b}" for i, b in enumerate(bullets[:4], start=1))
        + "\n\n"
        + " ".join(hashtags)
        + "\n\nOption 2 (Short Thread Opener):\n"
        f"{summary}\n\n"
        "Chapters:\n" + "\n".join(f"• {ln}" for ln in chapter_lines[:5]) + "\n"
    )
    x_path = out_root / "x_post.txt"
    atomic_write_text(x_path, x_text)

    video_name = sanitize_output_filename(spec.output_filename)
    size_note = (
        f", {video_size_bytes / (1024.0 * 1024.0):.2f} MB"
        if video_size_bytes is not None
        else ""
    )
    readme_text = (
        f"{spec.title} ({spec.width}x{spec.height} @ {spec.fps} FPS)\n\n"
        f"Voiceover: {voice_description or 'Annolid Voice Service'}\n"
        f"Duration : {total_dur:.1f}s{size_note}\n\n"
        "Reproduce with Annolid CLI:\n"
        f"  annolid-run tutorial-video render --spec {spec_filename} --out-dir .\n"
        "Re-render visuals quickly after tweaking spotlights or text (skip TTS):\n"
        f"  annolid-run tutorial-video render --spec {spec_filename} --out-dir . --reuse-voiceover\n\n"
        "Outputs:\n"
        f"  - {video_name}\n"
        "  - thumbnail.jpg (1280x720)\n"
        "  - captions.srt\n"
        "  - qa_stills/qa_*.jpg\n"
        "  - voiceover/voiceover_manifest.json + master_audio.wav\n"
        "  - youtube_description.txt & x_post.txt\n"
    )
    readme_path = out_root / "README.txt"
    atomic_write_text(readme_path, readme_text)

    return PublishBundleResult(
        youtube_description_path=yt_path,
        x_post_path=x_path,
        readme_path=readme_path,
        chapters=chapters,
    )


def render_tutorial_video(
    spec_or_path: TutorialVideoSpec | str | Path,
    out_dir: str | Path,
    *,
    base_dir: Path | None = None,
    reuse_voiceover: bool = False,
    silent: bool = False,
    silent_scene_duration_s: float | None = None,
    profile: str | None = None,
    engine: str | None = None,
    voice: str | None = None,
    prompt_path: str | None = None,
    speed: float | None = None,
    lang: str | None = None,
    add_chimes: bool | None = None,
    verify: bool = True,
    deep_verify: bool = False,
    overwrite: bool = True,
    write_receipt: bool = True,
    write_publish_copy: bool = True,
    save_resolved_spec: bool = True,
    scene_hook: SceneHook | None = None,
    progress_callback: Callable[[str, int, int, str], None] | None = None,
) -> TutorialVideoBuildResult:
    """Run the complete tutorial video production workflow end to end."""
    spec_path: Path | None = None
    if isinstance(spec_or_path, TutorialVideoSpec):
        spec = spec_or_path
        resolved_base = base_dir
    else:
        spec_path = Path(spec_or_path).expanduser().resolve()
        spec = load_tutorial_spec(spec_path)
        resolved_base = base_dir if base_dir is not None else spec_path.parent

    errors = validate_tutorial_spec(spec, base_dir=resolved_base, check_assets=True)
    if errors:
        raise ValueError("Invalid tutorial video storyboard:\n- " + "\n- ".join(errors))

    out_root = Path(out_dir).expanduser().resolve()
    target_mp4 = out_root / sanitize_output_filename(spec.output_filename)
    if not overwrite and target_mp4.exists():
        raise FileExistsError(
            f"Output video already exists: {target_mp4}. "
            "Pass overwrite=True / --overwrite to replace."
        )
    out_root.mkdir(parents=True, exist_ok=True)

    saved_spec_path = spec_path
    if save_resolved_spec:
        dest_spec = (out_root / "storyboard.json").resolve()
        if spec_path is None or spec_path.resolve() != dest_spec:
            spec_to_save = TutorialVideoSpec.from_dict(spec.to_dict())
            if resolved_base is not None:
                for sc in spec_to_save.scenes:
                    for media in sc.media:
                        if (
                            media.path
                            and not Path(media.path).expanduser().is_absolute()
                        ):
                            abs_media = resolve_spec_asset_path(
                                media.path, resolved_base
                            )
                            try:
                                media.path = os.path.relpath(abs_media, out_root)
                            except ValueError:
                                media.path = str(abs_media)
            saved_spec_path = save_tutorial_spec(spec_to_save, dest_spec)

    def _vo_cb(step: int, total: int, msg: str) -> None:
        if progress_callback:
            progress_callback("voiceover", step, total, msg)

    def _render_cb(step: int, total: int, msg: str) -> None:
        if progress_callback:
            progress_callback("render", step, total, msg)

    vo = synthesize_tutorial_voiceover(
        spec,
        out_root,
        base_dir=resolved_base,
        reuse_existing=reuse_voiceover,
        silent=silent,
        silent_scene_duration_s=silent_scene_duration_s,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
        add_chimes=add_chimes,
        progress_callback=_vo_cb,
    )

    captions_dest: Path | None = None
    if vo.srt_path is not None and vo.srt_path.is_file():
        captions_dest = out_root / "captions.srt"
        if vo.srt_path.resolve() != captions_dest.resolve():
            shutil.copy2(vo.srt_path, captions_dest)

    composed = compose_tutorial_video(
        spec,
        vo.timings,
        vo.master_audio_path,
        out_root,
        base_dir=resolved_base,
        scene_hook=scene_hook,
        progress_callback=_render_cb,
    )

    verification: VideoVerificationReport | None = None
    if verify:
        verification = verify_tutorial_video(
            composed.video_path,
            quality_profile=("silent_preview" if silent else "youtube_standard")
            if deep_verify
            else None,
            deep_checks=deep_verify,
        )

    publish_res: PublishBundleResult | None = None
    if write_publish_copy:
        publish_res = generate_publish_assets(
            spec,
            vo.timings,
            out_root,
            voice_description=vo.voice_description,
            spec_filename=(
                saved_spec_path.name if saved_spec_path else "storyboard.json"
            ),
            video_size_bytes=composed.size_bytes,
        )

    receipt_path: Path | None = None
    if write_receipt:
        from annolid.services.video_quality import (
            build_video_receipt,
            write_video_receipt,
        )

        receipt_inputs: list[tuple[str, str | Path]] = []
        if saved_spec_path is not None and saved_spec_path.is_file():
            receipt_inputs.append(("storyboard", saved_spec_path))
        receipt_inputs.append(("master_audio", vo.master_audio_path))
        receipt_outputs: list[tuple[str, str | Path]] = [
            ("rendered_video", composed.video_path),
            ("thumbnail", composed.thumbnail_path),
        ]
        if captions_dest is not None and captions_dest.is_file():
            receipt_outputs.append(("captions_srt", captions_dest))
        receipt = build_video_receipt(
            workflow="tutorial_video",
            intent=f"Render tutorial video '{spec.title}' ({len(spec.scenes)} scenes)",
            base_dir=out_root,
            inputs=receipt_inputs,
            outputs=receipt_outputs,
            operations=[
                {
                    "op": "voiceover",
                    "silent": bool(silent),
                    "reuse_voiceover": bool(reuse_voiceover),
                    "voice_description": vo.voice_description,
                },
                {
                    "op": "compose_tutorial_video",
                    "width": spec.width,
                    "height": spec.height,
                    "fps": spec.fps,
                    "theme": spec.theme,
                    "scenes_count": len(spec.scenes),
                },
            ],
            guardrails={
                "overwrite": bool(overwrite),
                "deep_verify": bool(deep_verify),
                "storyboard_validated": True,
            },
            quality=verification.to_dict() if verification is not None else None,
            review_artifacts={
                "thumbnail": str(composed.thumbnail_path),
                "qa_stills": [str(p) for p in composed.qa_stills],
                "captions_srt": str(captions_dest) if captions_dest else None,
            },
        )
        receipt_path = write_video_receipt(receipt, out_root / "video_receipt.json")

    return TutorialVideoBuildResult(
        output_dir=out_root,
        spec_path=saved_spec_path,
        video_path=composed.video_path,
        thumbnail_path=composed.thumbnail_path,
        captions_path=captions_dest,
        voiceover_dir=vo.voiceover_dir,
        voiceover_manifest_path=vo.manifest_path,
        voice_description=vo.voice_description,
        qa_stills=composed.qa_stills,
        timings=vo.timings,
        duration_s=composed.duration_s,
        size_bytes=composed.size_bytes,
        youtube_description_path=publish_res.youtube_description_path
        if publish_res
        else None,
        x_post_path=publish_res.x_post_path if publish_res else None,
        readme_path=publish_res.readme_path if publish_res else None,
        verification=verification,
        receipt_path=receipt_path,
    )


__all__ = (
    "PublishBundleResult",
    "TutorialVideoBuildResult",
    "VideoVerificationReport",
    "VoiceoverPrepared",
    "build_starter_tutorial_spec",
    "format_chapter_timestamp",
    "generate_publish_assets",
    "list_tutorial_layouts",
    "list_tutorial_themes",
    "load_tutorial_spec",
    "render_tutorial_video",
    "save_tutorial_spec",
    "scaffold_tutorial_spec_from_markdown",
    "synthesize_tutorial_voiceover",
    "validate_tutorial_spec",
    "verify_tutorial_video",
)
