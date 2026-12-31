"""Shared framework-agnostic voice, TTS synthesis, audio export, and narration service.

Used across Annolid's desktop GUI (PDF Speech, AI Chat, Web Reader, Caption Reader,
Voice Studio), the ``annolid-run voice`` CLI, and headless video narration scripts.

Kept strictly free of GUI imports and eager optional ML/audio imports so lean
``annolid[gui]`` installations import cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)
import wave

import numpy as np

from annolid.utils.atomic_io import atomic_write_json, atomic_write_text
from annolid.utils.logger import logger
from annolid.utils.tts_settings import (
    describe_tts_settings,
    extract_voice_settings,
    get_tts_settings_snapshot,
    list_voice_profiles,
    validate_prompt_paths,
)

DEFAULT_TEST_SAMPLE_TEXT = (
    "Hello from Annolid. Your voice settings are ready for reading and narration."
)

_CHIME_FREQS_HZ: tuple[float, ...] = (
    523.25,
    587.33,
    659.25,
    698.46,
    783.99,
    659.25,
    587.33,
    523.25,
)


@dataclass(frozen=True)
class NarrationScene:
    """Single narrated scene definition for batch voiceover and SRT generation.

    ``text`` is synthesized by TTS; ``caption`` (or ``subtitle``) holds clean
    viewer-facing display text written to ``captions.srt`` when distinct from
    phonetically normalized ``text``.
    """

    id: str
    text: str
    filename: str = ""
    lead_in_s: float = 0.45
    tail_pad_s: float = 0.65
    subtitle: str = ""
    caption: str = ""


@dataclass
class SpeechSynthesisResult:
    """Synthesized PCM waveform + metadata produced by ``synthesize_text``."""

    samples: np.ndarray
    sample_rate: int
    duration_s: float
    settings_used: Dict[str, Any]
    chunks_count: int = 1
    output_path: Optional[Path] = None


@dataclass(frozen=True)
class NarrationClipResult:
    """Per-scene rendered audio artifact and synchronized timeline window."""

    scene_id: str
    audio_path: Path
    duration_s: float
    sample_rate: int
    text: str
    start_s: float
    end_s: float
    subtitle: str = ""


@dataclass(frozen=True)
class NarrationBatchResult:
    """Bundle returned by ``narrate_scenes`` (clips, manifest, master WAV, SRT)."""

    output_dir: Path
    clips: tuple[NarrationClipResult, ...]
    manifest_path: Path
    total_duration_s: float
    master_audio_path: Optional[Path] = None
    srt_path: Optional[Path] = None
    settings_used: Dict[str, Any] = field(default_factory=dict)


_ABBREV_DOT_RE = re.compile(
    r"\b(?:Dr|Prof|Mr|Mrs|Ms|St|vs|Fig|Figs|No|Eq|Ch|Sec|Vol|Inc|Ltd|Jr|Sr|e\.g|i\.e|et\s+al)\.",
    re.IGNORECASE,
)
_ABBREV_SENTINEL = "\u0001"


def chunk_text_for_speech(
    text: str,
    *,
    max_chunk_chars: int = 700,
    fallback_chunk_chars: int = 300,
) -> List[str]:
    """Split arbitrary text into robust sentence-aware chunks for TTS synthesis.

    Preserves sentence boundaries (both Latin ``. ! ?`` and CJK ``。 ！ ？``)
    without breaking after common abbreviations (``Dr.``, ``vs.``, ``e.g.``),
    then falls back to clause punctuation and bounded word-safe slices.
    """
    cleaned = " ".join(str(text or "").strip().split())
    if not cleaned:
        return []

    protected = _ABBREV_DOT_RE.sub(
        lambda m: m.group(0).replace(".", _ABBREV_SENTINEL), cleaned
    )
    sentence_parts = re.split(r"(?<=[.!?])\s+|(?<=[。！？])\s*|\n+", protected)
    sentence_parts = [
        part.replace(_ABBREV_SENTINEL, ".").strip()
        for part in sentence_parts
        if part.strip()
    ]
    if not sentence_parts:
        sentence_parts = [cleaned]

    chunks: List[str] = []
    for sentence in sentence_parts:
        if len(sentence) <= max_chunk_chars:
            chunks.append(sentence)
            continue

        sub_parts = re.split(r"(?<=[,;:])\s+|(?<=[，；：])\s*", sentence)
        sub_parts = [part.strip() for part in sub_parts if part.strip()]
        if not sub_parts:
            sub_parts = [sentence]

        for sub in sub_parts:
            if len(sub) <= max_chunk_chars:
                chunks.append(sub)
                continue

            words = sub.split()
            if len(words) <= 1:
                # CJK or unspaced long clause: split cleanly by character budget.
                for start in range(0, len(sub), fallback_chunk_chars):
                    piece = sub[start : start + fallback_chunk_chars].strip()
                    if piece:
                        chunks.append(piece)
                continue

            current: List[str] = []
            current_len = 0
            for word in words:
                add_len = len(word) + (1 if current else 0)
                if current and current_len + add_len > fallback_chunk_chars:
                    chunks.append(" ".join(current))
                    current = [word]
                    current_len = len(word)
                else:
                    current.append(word)
                    current_len += add_len
            if current:
                chunks.append(" ".join(current))
    return chunks


def resolve_voice_settings(
    *,
    settings: Optional[Mapping[str, Any]] = None,
    profile: Optional[str] = None,
    engine: Optional[str] = None,
    voice: Optional[str] = None,
    prompt_path: Optional[str] = None,
    speed: Optional[float] = None,
    lang: Optional[str] = None,
    fallback_on_missing_prompt: bool = True,
) -> Dict[str, Any]:
    """Resolve effective TTS settings from persisted config, named profile, and overrides.

    Generic overrides (``voice``, ``prompt_path``, ``speed``, ``lang``) are mapped
    automatically to the active engine's fields (e.g. ``pocket_voice``,
    ``pocket_prompt_path``, ``pocket_speed`` when using Pocket/Kyutai).
    """
    if settings is not None:
        resolved = extract_voice_settings(settings)
    else:
        resolved = get_tts_settings_snapshot(profile=profile)

    if engine is not None and str(engine).strip():
        resolved["engine"] = str(engine).strip().lower()

    active_engine = str(resolved.get("engine", "kokoro") or "kokoro").strip().lower()

    if voice is not None and str(voice).strip():
        v = str(voice).strip()
        if active_engine == "pocket":
            resolved["pocket_voice"] = v
            # Explicit built-in voice override takes precedence unless prompt_path was also given.
            if prompt_path is None:
                resolved["pocket_prompt_path"] = ""
        elif active_engine == "neutts":
            resolved["neutts_speaker"] = v
            if prompt_path is None:
                resolved["neutts_ref_audio_path"] = ""
        else:
            resolved["voice"] = v

    if prompt_path is not None:
        p_val = str(prompt_path).strip()
        if active_engine == "neutts":
            resolved["neutts_ref_audio_path"] = p_val
        else:
            resolved["pocket_prompt_path"] = p_val

    if speed is not None:
        sp = float(speed)
        if active_engine == "pocket":
            resolved["pocket_speed"] = sp
        elif active_engine == "neutts":
            resolved["neutts_speed"] = sp
        else:
            resolved["speed"] = sp

    if lang is not None and str(lang).strip():
        lang_val = str(lang).strip()
        if lang_val.lower() == "auto":
            resolved["neutts_auto_detect_language"] = True
        else:
            resolved["lang"] = lang_val
            if active_engine == "neutts":
                resolved["neutts_auto_detect_language"] = False

    if fallback_on_missing_prompt:
        pocket_prompt = str(resolved.get("pocket_prompt_path", "") or "").strip()
        if (
            pocket_prompt
            and not pocket_prompt.lower().startswith(
                ("http://", "https://", "hf://", "ftp://")
            )
            and not Path(pocket_prompt).expanduser().is_file()
        ):
            logger.warning(
                "Configured Pocket prompt file %s was not found; falling back to built-in voice '%s'.",
                pocket_prompt,
                resolved.get("pocket_voice", "alba"),
            )
            resolved["pocket_prompt_path"] = ""

    return extract_voice_settings(resolved)


def _normalize_mono_float32(
    samples: np.ndarray, *, normalize_peak: Optional[float] = 0.90
) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    arr = arr.reshape(-1)
    if arr.size == 0:
        return arr
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    if normalize_peak is not None and normalize_peak > 0.0:
        peak = float(np.max(np.abs(arr)))
        if peak > 1e-6:
            arr = arr * (float(normalize_peak) / peak)
    return np.clip(arr, -0.98, 0.98).astype(np.float32, copy=False)


def _resample_audio(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if src_sr <= 0 or dst_sr <= 0 or src_sr == dst_sr or arr.size == 0:
        return arr
    n_in = arr.shape[0]
    n_out = max(1, int(round(n_in * float(dst_sr) / float(src_sr))))
    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(int(src_sr), int(dst_sr))
        up = int(dst_sr) // gcd
        down = int(src_sr) // gcd
        if arr.ndim == 1:
            return np.asarray(resample_poly(arr, up, down), dtype=np.float32)
        cols = [resample_poly(arr[:, c], up, down) for c in range(arr.shape[1])]
        return np.stack(cols, axis=-1).astype(np.float32)
    except Exception:
        x_old = np.linspace(0.0, 1.0, n_in, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        if arr.ndim == 1:
            return np.interp(x_new, x_old, arr).astype(np.float32)
        cols = [np.interp(x_new, x_old, arr[:, c]) for c in range(arr.shape[1])]
        return np.stack(cols, axis=-1).astype(np.float32)


def write_wav_file(
    path: Union[str, Path],
    samples: np.ndarray,
    sample_rate: int,
    *,
    channels: Optional[int] = None,
    normalize_peak: Optional[float] = 0.90,
) -> float:
    """Atomically write PCM-16 WAV audio to ``path`` and return its duration in seconds."""
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate}")

    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Cannot write empty audio buffer to WAV.")
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

    if arr.ndim == 1:
        n_ch = int(channels or 1)
        if n_ch == 2:
            arr = np.stack([arr, arr], axis=-1)
    elif arr.ndim == 2:
        n_ch = int(channels or arr.shape[1])
        if n_ch == 1 and arr.shape[1] > 1:
            arr = arr.mean(axis=1)
        elif n_ch == 2 and arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
    else:
        arr = arr.reshape(-1)
        n_ch = 1

    if normalize_peak is not None and normalize_peak > 0.0:
        peak = float(np.max(np.abs(arr)))
        if peak > 1e-6:
            arr = arr * (float(normalize_peak) / peak)
    arr = np.clip(arr, -0.98, 0.98)
    pcm16 = (arr * 32767.0).astype(np.int16)

    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1 if pcm16.ndim == 1 else int(pcm16.shape[1]))
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    n_frames = pcm16.shape[0]
    return float(n_frames) / float(sr)


def synthesize_text(
    text: str,
    *,
    settings: Optional[Mapping[str, Any]] = None,
    profile: Optional[str] = None,
    engine: Optional[str] = None,
    voice: Optional[str] = None,
    prompt_path: Optional[str] = None,
    speed: Optional[float] = None,
    lang: Optional[str] = None,
    sentence_pause_s: float = 0.18,
    normalize_peak: Optional[float] = 0.90,
    max_chunk_chars: int = 500,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> SpeechSynthesisResult:
    """Synthesize arbitrary text to a continuous float32 waveform using Annolid TTS."""
    chunks = chunk_text_for_speech(text, max_chunk_chars=max_chunk_chars)
    if not chunks:
        raise ValueError("Input text is empty; nothing to synthesize.")

    resolved = resolve_voice_settings(
        settings=settings,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
    )

    from annolid.agents.tts_router import get_last_tts_error, synthesize_tts

    segments: List[np.ndarray] = []
    out_sr: Optional[int] = None

    for idx, chunk in enumerate(chunks, start=1):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Voice synthesis cancelled.")
        if progress_callback is not None:
            progress_callback(
                idx, len(chunks), f"Synthesizing chunk {idx}/{len(chunks)}…"
            )
        audio = synthesize_tts(chunk, resolved)
        if not audio:
            detail = get_last_tts_error()
            suffix = f" ({detail})" if detail else ""
            raise RuntimeError(
                f"TTS engine '{resolved['engine']}' returned no audio for chunk {idx}/{len(chunks)}.{suffix}"
            )
        raw_samples, sr = audio
        sr_int = int(sr)
        arr = _normalize_mono_float32(raw_samples, normalize_peak=None)
        if arr.size == 0:
            continue
        if out_sr is None:
            out_sr = sr_int
        elif sr_int != out_sr:
            arr = _resample_audio(arr, sr_int, out_sr)
        segments.append(arr)
        if idx < len(chunks) and sentence_pause_s > 0.0:
            segments.append(
                np.zeros(int(round(out_sr * float(sentence_pause_s))), dtype=np.float32)
            )

    if not segments or out_sr is None:
        raise RuntimeError(
            f"TTS engine '{resolved['engine']}' produced empty audio output."
        )

    merged = _normalize_mono_float32(
        np.concatenate(segments, axis=0),
        normalize_peak=normalize_peak,
    )
    dur_s = float(merged.shape[0]) / float(out_sr)
    return SpeechSynthesisResult(
        samples=merged,
        sample_rate=out_sr,
        duration_s=dur_s,
        settings_used=resolved,
        chunks_count=len(chunks),
    )


def speak_text(
    text: str,
    *,
    blocking: bool = False,
    settings: Optional[Mapping[str, Any]] = None,
    profile: Optional[str] = None,
    engine: Optional[str] = None,
    voice: Optional[str] = None,
    prompt_path: Optional[str] = None,
    speed: Optional[float] = None,
    lang: Optional[str] = None,
    sentence_pause_s: float = 0.16,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> SpeechSynthesisResult:
    """Synthesize ``text`` and play it immediately via Annolid's safe audio playback."""
    result = synthesize_text(
        text,
        settings=settings,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
        sentence_pause_s=sentence_pause_s,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
    )
    from annolid.utils.audio_playback import play_audio_buffer

    played = play_audio_buffer(result.samples, result.sample_rate, blocking=blocking)
    if not played:
        raise RuntimeError("No usable audio output device is available for playback.")
    return result


def export_speech_audio(
    text: str,
    output_path: Union[str, Path],
    *,
    settings: Optional[Mapping[str, Any]] = None,
    profile: Optional[str] = None,
    engine: Optional[str] = None,
    voice: Optional[str] = None,
    prompt_path: Optional[str] = None,
    speed: Optional[float] = None,
    lang: Optional[str] = None,
    sentence_pause_s: float = 0.18,
    normalize_peak: Optional[float] = 0.90,
    channels: int = 1,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> SpeechSynthesisResult:
    """Synthesize ``text`` and export it to ``.wav`` (native) or ``.mp3``/``.m4a``/``.flac``/``.ogg`` (via ffmpeg)."""
    result = synthesize_text(
        text,
        settings=settings,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
        sentence_pause_s=sentence_pause_s,
        normalize_peak=normalize_peak,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
    )
    target = Path(output_path).expanduser()
    ext = target.suffix.lower() or ".wav"
    allowed_exts = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac"}
    if ext not in allowed_exts:
        raise ValueError(
            f"Unsupported audio export extension '{ext}'. "
            f"Supported formats: {', '.join(sorted(allowed_exts))}."
        )
    if ext == ".wav":
        write_wav_file(
            target,
            result.samples,
            result.sample_rate,
            channels=channels,
            normalize_peak=None,
        )
        result.output_path = target
        return result

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Exporting to '{ext}' requires ffmpeg on PATH (or export directly to '.wav')."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="annolid_voice_export_") as tmpdir:
        tmp_wav = Path(tmpdir) / "speech.wav"
        write_wav_file(
            tmp_wav,
            result.samples,
            result.sample_rate,
            channels=channels,
            normalize_peak=None,
        )
        tmp_fd, tmp_out_str = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=f".{target.stem}.",
            suffix=f".tmp{ext}",
        )
        os.close(tmp_fd)
        tmp_out = Path(tmp_out_str)
        try:
            cmd = [ffmpeg_bin, "-y", "-v", "error", "-i", str(tmp_wav)]
            if ext == ".mp3":
                cmd += ["-c:a", "libmp3lame", "-b:a", "192k"]
            elif ext == ".m4a":
                cmd += ["-c:a", "aac", "-b:a", "160k"]
            cmd.append(str(tmp_out))
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(
                    f"ffmpeg failed to export '{ext}' (exit {proc.returncode})"
                    + (f": {detail[-400:]}" if detail else ".")
                )
            os.replace(str(tmp_out), str(target))
        except Exception:
            try:
                tmp_out.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    result.output_path = target
    return result


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp ``HH:MM:SS,mmm``."""
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hours = ms_total // 3_600_000
    minutes = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    millis = ms_total % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt_content(clips: Sequence[NarrationClipResult]) -> str:
    """Build standard SubRip (``.srt``) caption content from timed narration clips."""
    lines: List[str] = []
    for idx, clip in enumerate(clips, start=1):
        start_s = clip.start_s + min(0.30, max(0.0, (clip.end_s - clip.start_s) * 0.1))
        end_s = max(start_s + 0.4, clip.end_s - 0.25)
        caption = (clip.subtitle or clip.text).strip()
        lines.append(str(idx))
        lines.append(
            f"{format_srt_timestamp(start_s)} --> {format_srt_timestamp(end_s)}"
        )
        lines.append(caption)
        lines.append("")
    return "\n".join(lines)


def _soft_transition_chime(
    sample_rate: int, freq_hz: float, dur_s: float = 0.35, gain: float = 0.042
) -> np.ndarray:
    n = max(1, int(round(sample_rate * dur_s)))
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    env = np.exp(-t * 9.0) * (1.0 - np.exp(-t * 90.0))
    sig = (
        (
            0.65 * np.sin(2.0 * math.pi * freq_hz * t)
            + 0.35 * np.sin(2.0 * math.pi * (freq_hz * 1.5) * t)
        )
        * env
        * gain
    )
    return np.stack([sig, sig], axis=-1).astype(np.float32)


def _normalize_scene_item(item: Any, index: int) -> NarrationScene:
    if isinstance(item, NarrationScene):
        return item
    if isinstance(item, str):
        return NarrationScene(id=f"scene_{index:02d}", text=item.strip())
    if isinstance(item, Mapping):
        scene_id = str(item.get("id") or f"scene_{index:02d}").strip()
        text = str(item.get("text") or item.get("narration") or "").strip()
        filename = str(item.get("filename") or item.get("file") or "").strip()
        lead_in_s = float(item.get("lead_in_s", 0.45))
        tail_pad_s = float(item.get("tail_pad_s", 0.65))
        subtitle = str(item.get("subtitle") or "").strip()
        caption = str(item.get("caption") or "").strip()
        return NarrationScene(
            id=scene_id,
            text=text,
            filename=filename,
            lead_in_s=max(0.0, lead_in_s),
            tail_pad_s=max(0.0, tail_pad_s),
            subtitle=subtitle,
            caption=caption,
        )
    raise ValueError(
        f"Unsupported narration scene entry at index {index}: {type(item).__name__}"
    )


def parse_narration_script_text(raw_text: str) -> List[NarrationScene]:
    """Parse plain text or Markdown into ``NarrationScene`` items.

    Supports ``## Scene Heading`` sections as well as blank-line-separated paragraphs.
    """
    text = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    heading_pattern = re.compile(r"(?m)^#{1,3}\s+(.+?)\s*$")
    matches = list(heading_pattern.finditer(text))
    scenes: List[NarrationScene] = []
    if matches:
        for idx, match in enumerate(matches, start=1):
            title = match.group(1).strip()
            body_start = match.end()
            body_end = matches[idx].start() if idx < len(matches) else len(text)
            body = " ".join(text[body_start:body_end].strip().split())
            if not body:
                continue
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", title.lower()).strip("_")[:40]
            scenes.append(
                NarrationScene(
                    id=slug or f"scene_{idx:02d}",
                    text=body,
                    filename=f"vo_{len(scenes) + 1:02d}.wav",
                )
            )
        if scenes:
            return scenes

    paragraphs = [
        " ".join(block.strip().split())
        for block in re.split(r"\n\s*\n+", text)
        if block.strip()
    ]
    return [
        NarrationScene(
            id=f"scene_{idx:02d}",
            text=para,
            filename=f"vo_{idx:02d}.wav",
        )
        for idx, para in enumerate(paragraphs, start=1)
    ]


def load_narration_script(script_path: Union[str, Path]) -> List[NarrationScene]:
    """Load scenes from a ``.json``, ``.md``, or ``.txt`` narration script."""
    path = Path(script_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Narration script not found: {path}")

    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if isinstance(data, dict):
            entries = data.get("scenes") or data.get("clips") or []
        elif isinstance(data, list):
            entries = data
        else:
            raise ValueError(
                "JSON narration script must be a list or contain a 'scenes' list."
            )
        scenes = [
            _normalize_scene_item(item, idx)
            for idx, item in enumerate(entries, start=1)
        ]
        return [s for s in scenes if s.text]

    return parse_narration_script_text(raw)


def narrate_scenes(
    scenes: Iterable[Union[NarrationScene, Mapping[str, Any], str]],
    output_dir: Union[str, Path],
    *,
    settings: Optional[Mapping[str, Any]] = None,
    profile: Optional[str] = None,
    engine: Optional[str] = None,
    voice: Optional[str] = None,
    prompt_path: Optional[str] = None,
    speed: Optional[float] = None,
    lang: Optional[str] = None,
    sentence_pause_s: float = 0.22,
    normalize_peak: Optional[float] = 0.90,
    write_master_wav: bool = True,
    write_srt: bool = True,
    add_chimes: bool = False,
    master_sample_rate: int = 44100,
    normalize_pronunciations: bool = False,
    extra_pronunciations: Optional[Mapping[str, str]] = None,
    lock_document_language: bool = True,
    max_retries: int = 0,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> NarrationBatchResult:
    """Batch-synthesize multi-scene voiceovers + manifest JSON + optional master WAV & SRT."""
    scene_list = [
        _normalize_scene_item(item, idx) for idx, item in enumerate(scenes, start=1)
    ]
    scene_list = [s for s in scene_list if s.text]
    if not scene_list:
        raise ValueError("No non-empty narration scenes were provided.")

    resolved = resolve_voice_settings(
        settings=settings,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
    )

    from annolid.services.tts_pronunciation import (
        detect_document_language,
        normalize_tts_text,
    )

    # Lock one consistent language across the whole video script when auto-detect
    # is active so a single sentence mentioning a European surname or acronym
    # never flips a multilingual TTS engine into a different accent mid-video.
    explicit_lang_requested = bool(lang and str(lang).strip().lower() != "auto")
    effective_lang = str(resolved.get("lang", "en-us") or "en-us")
    doc_lang, doc_conf = detect_document_language(
        [s.caption or s.subtitle or s.text for s in scene_list],
        fallback_lang=effective_lang,
    )
    norm_lang = (
        doc_lang if (not explicit_lang_requested and doc_conf > 0.0) else effective_lang
    )
    if (
        lock_document_language
        and not explicit_lang_requested
        and (
            str(resolved.get("engine", "")).strip().lower() == "neutts"
            and bool(resolved.get("neutts_auto_detect_language", True))
        )
    ):
        locked_lang = doc_lang if doc_conf > 0.0 else effective_lang
        resolved = dict(resolved)
        resolved["lang"] = locked_lang
        resolved["neutts_auto_detect_language"] = False
        effective_lang = locked_lang

    out_root = Path(output_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    clip_results: List[NarrationClipResult] = []
    master_chunks: List[np.ndarray] = []
    cur_t = 0.0
    total_scenes = len(scene_list)
    attempts = max(1, int(max_retries) + 1)

    for idx, scene in enumerate(scene_list):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Batch narration cancelled.")
        if progress_callback is not None:
            progress_callback(
                idx + 1,
                total_scenes,
                f"Synthesizing scene {idx + 1}/{total_scenes} ({scene.id})…",
            )
        display_caption = scene.subtitle or scene.caption or scene.text
        spoken_text = (
            normalize_tts_text(
                scene.text,
                lang=norm_lang,
                extra_pronunciations=extra_pronunciations,
            )
            if normalize_pronunciations
            else scene.text
        )
        last_exc: Optional[Exception] = None
        synth: Optional[SpeechSynthesisResult] = None
        for attempt in range(attempts):
            try:
                synth = synthesize_text(
                    spoken_text,
                    settings=resolved,
                    sentence_pause_s=sentence_pause_s,
                    normalize_peak=normalize_peak,
                    cancel_check=cancel_check,
                )
                break
            except (
                ValueError,
                TypeError,
                KeyError,
                ImportError,
                ModuleNotFoundError,
            ):
                raise
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= attempts or (
                    cancel_check is not None and cancel_check()
                ):
                    raise
                logger.warning(
                    "Transient TTS error on scene %s (attempt %d/%d): %s; retrying",
                    scene.id,
                    attempt + 1,
                    attempts,
                    exc,
                )
        assert synth is not None or last_exc is not None
        if synth is None:
            raise last_exc  # pragma: no cover

        fname = scene.filename.strip() or f"vo_{idx + 1:02d}.wav"
        if not fname.lower().endswith(".wav"):
            fname = f"{fname}.wav"
        fname = Path(fname.replace("\\", "/")).name
        wav_path = out_root / fname
        dur_clip = write_wav_file(
            wav_path,
            synth.samples,
            synth.sample_rate,
            channels=1,
            normalize_peak=None,
        )

        lead_in = max(0.0, float(scene.lead_in_s))
        tail_pad = max(
            0.0,
            float(
                scene.tail_pad_s
                if idx < total_scenes - 1
                else max(scene.tail_pad_s, 1.0)
            ),
        )
        scene_dur = lead_in + dur_clip + tail_pad
        start_s = cur_t
        end_s = cur_t + scene_dur
        cur_t = end_s

        clip_results.append(
            NarrationClipResult(
                scene_id=scene.id,
                audio_path=wav_path,
                duration_s=round(dur_clip, 3),
                sample_rate=synth.sample_rate,
                text=spoken_text,
                start_s=round(start_s, 3),
                end_s=round(end_s, 3),
                subtitle=display_caption,
            )
        )

        if write_master_wav:
            resampled = _resample_audio(
                synth.samples, synth.sample_rate, int(master_sample_rate)
            )
            stereo = np.stack([resampled, resampled], axis=-1).astype(np.float32)
            n_lead = int(round(master_sample_rate * lead_in))
            n_tail = int(round(master_sample_rate * tail_pad))
            padded = np.zeros((n_lead + stereo.shape[0] + n_tail, 2), dtype=np.float32)
            padded[n_lead : n_lead + stereo.shape[0]] = stereo * 0.94
            if add_chimes:
                chime = _soft_transition_chime(
                    master_sample_rate,
                    _CHIME_FREQS_HZ[idx % len(_CHIME_FREQS_HZ)],
                )
                n_ch = min(chime.shape[0], padded.shape[0])
                padded[:n_ch] += chime[:n_ch]
            master_chunks.append(padded)

    master_path: Optional[Path] = None
    if write_master_wav and master_chunks:
        master_path = out_root / "master_audio.wav"
        full_master = np.concatenate(master_chunks, axis=0)
        write_wav_file(
            master_path,
            full_master,
            int(master_sample_rate),
            channels=2,
            normalize_peak=None,
        )

    srt_path: Optional[Path] = None
    if write_srt:
        srt_path = out_root / "captions.srt"
        atomic_write_text(srt_path, build_srt_content(clip_results))

    manifest_path = out_root / "voiceover_manifest.json"
    manifest_payload: Dict[str, Any] = {
        "engine": resolved.get("engine"),
        "description": describe_tts_settings(resolved),
        "pocket_voice": resolved.get("pocket_voice"),
        "pocket_prompt_used": bool(str(resolved.get("pocket_prompt_path", "")).strip()),
        "pocket_speed": resolved.get("pocket_speed"),
        "total_duration_s": round(cur_t, 3),
        "master_audio": master_path.name if master_path else None,
        "srt_file": srt_path.name if srt_path else None,
        "clips": [
            {
                "id": c.scene_id,
                "file": c.audio_path.name,
                "duration_s": c.duration_s,
                "sample_rate": c.sample_rate,
                "start_s": c.start_s,
                "end_s": c.end_s,
                "text": c.subtitle or c.text,
                "spoken_text": c.text,
            }
            for c in clip_results
        ],
    }
    atomic_write_json(manifest_path, manifest_payload, indent=2)

    return NarrationBatchResult(
        output_dir=out_root,
        clips=tuple(clip_results),
        manifest_path=manifest_path,
        total_duration_s=round(cur_t, 3),
        master_audio_path=master_path,
        srt_path=srt_path,
        settings_used=resolved,
    )


def list_available_engines() -> Dict[str, Dict[str, Any]]:
    """Report availability of Annolid's optional TTS engines without heavy imports."""
    has_pocket = importlib.util.find_spec("pocket_tts") is not None
    has_kokoro = importlib.util.find_spec("kokoro_onnx") is not None
    has_neutts = (
        importlib.util.find_spec("neutts") is not None
        or importlib.util.find_spec("neuttsair") is not None
    )
    has_gtts = importlib.util.find_spec("gtts") is not None
    has_sounddevice = importlib.util.find_spec("sounddevice") is not None
    has_ffmpeg = shutil.which("ffmpeg") is not None

    return {
        "pocket": {
            "label": "Pocket (Kyutai)",
            "available": has_pocket,
            "install_hint": "pip install pocket-tts",
        },
        "kokoro": {
            "label": "Kokoro (local ONNX)",
            "available": has_kokoro,
            "install_hint": "pip install kokoro-onnx",
        },
        "neutts": {
            "label": "NeuTTS (Neuphonic)",
            "available": has_neutts,
            "install_hint": "pip install neutts",
        },
        "gtts": {
            "label": "gTTS (online)",
            "available": has_gtts,
            "install_hint": "pip install gtts pydub",
        },
        "playback": {
            "label": "Local Speaker Playback (sounddevice)",
            "available": has_sounddevice,
            "install_hint": "pip install sounddevice",
        },
        "ffmpeg": {
            "label": "FFmpeg Audio Format Export (mp3/m4a)",
            "available": has_ffmpeg,
            "install_hint": "Install ffmpeg on PATH",
        },
    }


def transcribe_neutts_reference_audio(
    ref_audio_path: str,
    *,
    use_cache: bool = True,
) -> str:
    """Transcribe a NeuTTS reference audio clip locally and cache its transcript."""
    from annolid.agents.neutts_tts import transcribe_reference_audio

    return transcribe_reference_audio(ref_audio_path, use_cache=use_cache)


def list_neutts_voices(
    *,
    model: Optional[str] = None,
    language: str = "",
) -> list[Dict[str, Any]]:
    """Return selectable NeuTTS voices with local readiness metadata."""
    from annolid.agents.neutts_tts import DEFAULT_MODEL, get_voice_catalog

    target_model = str(model or "").strip()
    if not target_model:
        target_model = str(
            get_tts_settings_snapshot().get("neutts_model", DEFAULT_MODEL)
            or DEFAULT_MODEL
        )
    return [
        v.to_dict() for v in get_voice_catalog(model=target_model, language=language)
    ]


def download_neutts_voice_pack(
    voice_id: str = "",
    *,
    model: Optional[str] = None,
    language: str = "",
    codec_repo: Optional[str] = None,
    device: Optional[str] = None,
    auto_install: bool = True,
    activate: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Ensure NeuTTS is installed and download/prepare the requested model & voice."""
    from annolid.agents.neutts_tts import (
        DEFAULT_CODEC_REPO,
        DEFAULT_DEVICE,
        DEFAULT_MODEL,
        download_neutts_voice,
    )
    from annolid.utils.tts_settings import save_tts_settings

    snap = get_tts_settings_snapshot()
    target_model = (
        str(model or snap.get("neutts_model", DEFAULT_MODEL) or DEFAULT_MODEL).strip()
        or DEFAULT_MODEL
    )
    target_codec = (
        str(
            codec_repo
            or snap.get("neutts_codec_repo", DEFAULT_CODEC_REPO)
            or DEFAULT_CODEC_REPO
        ).strip()
        or DEFAULT_CODEC_REPO
    )
    target_device = (
        str(
            device or snap.get("neutts_device", DEFAULT_DEVICE) or DEFAULT_DEVICE
        ).strip()
        or DEFAULT_DEVICE
    )
    result = download_neutts_voice(
        voice_id,
        model=target_model,
        language=language,
        codec_repo=target_codec,
        device=target_device,
        auto_install=auto_install,
        progress_callback=progress_callback,
    )
    if activate and result.get("ok"):
        updates: Dict[str, Any] = {
            "engine": "neutts",
            "neutts_model": target_model,
            "neutts_codec_repo": target_codec,
            "neutts_device": target_device,
            "neutts_speaker": str(result.get("voice", "") or ""),
        }
        if result.get("ref_audio_path"):
            updates["neutts_ref_audio_path"] = str(result["ref_audio_path"])
        if result.get("ref_text"):
            updates["neutts_ref_text"] = str(result["ref_text"])
        if language and str(language).strip().lower() != "auto":
            updates["lang"] = str(language).strip()
        save_tts_settings(updates)
        result["activated"] = True
    return result


def voice_status_summary() -> Dict[str, Any]:
    """Return a structured summary of current voice settings, engines, and profiles."""
    settings = get_tts_settings_snapshot()
    profiles = list_voice_profiles()
    return {
        "active_summary": describe_tts_settings(settings),
        "settings": settings,
        "warnings": validate_prompt_paths(settings),
        "engines": list_available_engines(),
        "profiles": {
            name: {
                "description": p.get("description", ""),
                "summary": describe_tts_settings(p["settings"]),
                "updated_at": p.get("updated_at", ""),
            }
            for name, p in profiles.items()
        },
    }


def build_voice_cli_command(
    settings: Optional[Mapping[str, Any]] = None,
    *,
    profile: Optional[str] = None,
    sample_text: str = DEFAULT_TEST_SAMPLE_TEXT,
    out_path: Optional[str] = "speech.wav",
) -> str:
    """Format a ready-to-copy ``annolid-run voice speak`` command for sharing/automation."""
    parts = ["annolid-run", "voice", "speak", sample_text]
    if profile:
        parts += ["--profile", str(profile)]
    else:
        snap = extract_voice_settings(
            settings if settings is not None else get_tts_settings_snapshot()
        )
        engine = str(snap["engine"])
        parts += ["--engine", engine]
        if engine == "pocket":
            if snap.get("pocket_prompt_path"):
                parts += ["--prompt", str(snap["pocket_prompt_path"])]
            else:
                parts += ["--voice", str(snap["pocket_voice"])]
            if abs(float(snap.get("pocket_speed", 1.0)) - 1.0) > 1e-3:
                parts += ["--speed", f"{float(snap['pocket_speed']):.2f}"]
        elif engine == "kokoro":
            parts += ["--voice", str(snap["voice"]), "--lang", str(snap["lang"])]
            if abs(float(snap.get("speed", 1.0)) - 1.0) > 1e-3:
                parts += ["--speed", f"{float(snap['speed']):.2f}"]
        elif engine == "neutts":
            if snap.get("neutts_ref_audio_path"):
                parts += ["--prompt", str(snap["neutts_ref_audio_path"])]
            elif snap.get("neutts_speaker"):
                parts += ["--voice", str(snap["neutts_speaker"])]
            if abs(float(snap.get("neutts_speed", 1.0)) - 1.0) > 1e-3:
                parts += ["--speed", f"{float(snap['neutts_speed']):.2f}"]
        elif engine == "gtts":
            parts += ["--lang", str(snap["lang"])]
    if out_path:
        parts += ["--out", str(out_path)]
    else:
        parts.append("--play")
    return " ".join(shlex.quote(tok) for tok in parts)
