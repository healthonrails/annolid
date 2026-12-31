"""Beat-level TTS narration synthesis, acronym normalization, and voice settings.

Extracted from :mod:`annolid.services.explainer_video_kit` so audio timeline
synthesis and TTS pronunciation rules live in a dedicated lean module.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence
import wave

from annolid.domain.tutorial_video import estimate_narration_duration_s
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

_DEFAULT_CHIME_FREQS: tuple[float, ...] = (
    523.25,
    587.33,
    659.25,
    698.46,
    783.99,
    659.25,
    587.33,
    659.25,
    523.25,
)


@dataclass(frozen=True)
class BeatSpec:
    """Single spoken beat inside an explainer scene.

    ``caption`` holds clean human-readable display text written to ``captions.srt``.
    ``tts`` is optional; when omitted, ``normalize_tts_acronyms(caption)`` is used.
    """

    id: str
    caption: str
    tts: str | None = None
    pause_after_s: float = 0.30
    focus: str | None = None


@dataclass(frozen=True)
class ExplainerSceneSpec:
    """Declarative chapter/scene definition composed of timed spoken beats."""

    id: str
    chapter_title: str
    short_tab: str
    beats: tuple[BeatSpec, ...] | list[BeatSpec]
    lead_in_s: float = 0.45
    tail_pad_s: float = 0.75
    chime_freq: float | None = None
    step_kind: str = ""
    concept_goal: str = ""
    act: str = ""
    transition: str = "crossfade"


@dataclass
class BeatNarrationResult:
    """Synthesized beat-level voiceover artifacts and timeline metadata."""

    output_dir: Path
    voiceover_dir: Path
    timeline_path: Path
    master_audio_path: Path
    captions_path: Path
    voice_description: str
    settings_used: dict[str, Any]
    total_duration_s: float
    timeline: dict[str, Any]


# ---------------------------------------------------------------------------
# Pronunciation normalization for TTS (clean display captions stay untouched)
# ---------------------------------------------------------------------------
_DIGIT_WORDS: dict[str, str] = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

# Ordered longest/most-specific patterns first. Word boundaries protect ordinary
# English words (e.g., lowercase "map", "mapping", "capable").
_DEFAULT_TTS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\bmAP@0\.5:0\.95\b"),
        "M A-P at zero point five to zero point nine five",
    ),
    (re.compile(r"\bmAP@0\.50\b"), "M A-P at zero point five zero"),
    (re.compile(r"\bmAP@0\.5\b"), "M A-P at zero point five"),
    (re.compile(r"\bmAP\b"), "M A-P"),
    (re.compile(r"\bIoU\b"), "I O U"),
    (re.compile(r"\bPASCAL VOC\b"), "PASCAL V O C"),
    (re.compile(r"\bR-CNN\b"), "R C N N"),
    (re.compile(r"\bPR\s+curve\b"), "P R curve"),
    (re.compile(r"\bAUROC\b"), "A U R O C"),
    (re.compile(r"\bROC\b"), "R O C"),
    (re.compile(r"\bAUC\b"), "A U C"),
    (re.compile(r"\bOKS\b"), "O K S"),
    (re.compile(r"\bNMS\b"), "N M S"),
    (re.compile(r"\bAP\b"), "A-P"),
    (re.compile(r"\bTP\b"), "T P"),
    (re.compile(r"\bFP\b"), "F P"),
    (re.compile(r"\bFN\b"), "F N"),
    (re.compile(r"\bTN\b"), "T N"),
    (re.compile(r"\bFPS\b"), "F P S"),
    (re.compile(r"\bGPU\b"), "G P U"),
    (re.compile(r"\bCPU\b"), "C P U"),
    (re.compile(r"\bCNN\b"), "C N N"),
    (re.compile(r"\bRNN\b"), "R N N"),
    (re.compile(r"\bMLP\b"), "M L P"),
    (re.compile(r"\bLLM\b"), "L L M"),
    (re.compile(r"\bLLMs\b"), "L L Ms"),
    (re.compile(r"\bVLM\b"), "V L M"),
    (re.compile(r"\bVLMs\b"), "V L Ms"),
    (re.compile(r"\bSGD\b"), "S G D"),
    (re.compile(r"\bRGB\b"), "R G B"),
    (re.compile(r"\bPDE\b"), "P D E"),
    (re.compile(r"\bODE\b"), "O D E"),
    (re.compile(r"\bPCA\b"), "P C A"),
    (re.compile(r"\bSVD\b"), "S V D"),
    (re.compile(r"\bFFT\b"), "F F T"),
    (re.compile(r"\bDFT\b"), "D F T"),
    (re.compile(r"\bKL\b"), "K L"),
    (re.compile(r"\bGQA\b"), "G Q A"),
    (re.compile(r"\bMHA\b"), "M H A"),
    (re.compile(r"\bKV\b"), "K V"),
    (re.compile(r"\bRoPE\b"), "rope"),
    (re.compile(r"\bReLU\b"), "ray-loo"),
    (re.compile(r"\bGELU\b"), "jay-loo"),
    (re.compile(r"\bLoRA\b"), "low-rah"),
    (re.compile(r"\bRLHF\b"), "R L H F"),
    (re.compile(r"\bDPO\b"), "D P O"),
    (re.compile(r"\bPPO\b"), "P P O"),
    (re.compile(r"\bSFT\b"), "S F T"),
    (re.compile(r"\bMCMC\b"), "M C M C"),
    (re.compile(r"\bHMAC\b"), "H-mac"),
    (re.compile(r"\bECDSA\b"), "E C D S A"),
    (re.compile(r"\bAES\b"), "A E S"),
    (re.compile(r"\bRSA\b"), "R S A"),
    (re.compile(r"\bSHA\b"), "shah"),
    (re.compile(r"\bPKI\b"), "P K I"),
    (re.compile(r"\bCBC\b"), "C B C"),
    (re.compile(r"\bGCM\b"), "G C M"),
    (re.compile(r"\bECB\b"), "E C B"),
    (re.compile(r"\bFP32\b"), "F P thirty two"),
    (re.compile(r"\bFP16\b"), "F P sixteen"),
    (re.compile(r"\bBF16\b"), "B F sixteen"),
    (re.compile(r"\bINT8\b"), "int eight"),
    (re.compile(r"\bNaN\b"), "not a number"),
    (re.compile(r"\bNaNs\b"), "not a numbers"),
    (re.compile(r"\bSRAM\b"), "S ram"),
    (re.compile(r"\bHBM\b"), "H B M"),
    (re.compile(r"\bLogSumExp\b"), "log sum exp"),
    (re.compile(r"\bargmax\b"), "arg max"),
    (re.compile(r"\bargmin\b"), "arg min"),
    (re.compile(r"\bPyTorch\b"), "Pie Torch"),
    (re.compile(r"\bAPI\b"), "A P I"),
    (re.compile(r"\bCLI\b"), "C L I"),
    (re.compile(r"\bJSON\b"), "jay-son"),
    (re.compile(r"\bYAML\b"), "yammel"),
    (re.compile(r"\bTCP\b"), "T C P"),
    (re.compile(r"\bUDP\b"), "U D P"),
    (re.compile(r"\bHTTP\b"), "H T T P"),
    (re.compile(r"\bWi-Fi\b"), "Why Fie"),
    (re.compile(r"\bMRI\b"), "M R I"),
    (re.compile(r"\bEM\b"), "E M"),
    (re.compile(r"\bRF\b"), "R F"),
    (re.compile(r"\bAC\b"), "A C"),
    (re.compile(r"\bDC\b"), "D C"),
    (re.compile(r"\bGHz\b"), "gigahertz"),
    (re.compile(r"\bMHz\b"), "megahertz"),
    (re.compile(r"\bkHz\b"), "kilohertz"),
    (re.compile(r"\bHz\b"), "hertz"),
    (re.compile(r"\bm/s\b"), "meters per second"),
    (re.compile(r"\b3D\b"), "three D"),
    (re.compile(r"\b2D\b"), "two D"),
    (re.compile(r"\b1D\b"), "one D"),
    (re.compile(r"\bCT\b"), "C T"),
    (re.compile(r"\bFBP\b"), "F B P"),
    (re.compile(r"\bSART\b"), "S A R T"),
    (re.compile(r"\bSIRT\b"), "S I R T"),
    (re.compile(r"\bMBIR\b"), "M B I R"),
    (re.compile(r"\bFDK\b"), "F D K"),
    (re.compile(r"\bPCCT\b"), "P C C T"),
    (re.compile(r"\bPSF\b"), "P S F"),
    (re.compile(r"\bSNR\b"), "S N R"),
    (re.compile(r"\bCNR\b"), "C N R"),
    (re.compile(r"\bHU\b"), "Hounsfield units"),
    (re.compile(r"\bkVp\b"), "kilovolts peak"),
    (re.compile(r"\bmAs\b"), "milliampere seconds"),
    (re.compile(r"\bmSv\b"), "millisieverts"),
    (re.compile(r"\bCSIRO\b"), "C S I R O"),
    (re.compile(r"\bPNAS\b"), "P N A S"),
    (re.compile(r"\bX-rays\b"), "X rays"),
    (re.compile(r"\bX-ray\b"), "X ray"),
    (re.compile(r"\bEMI\b"), "E M I"),
    (re.compile(r"\bRAF\b"), "R A F"),
    (re.compile(r"\bDHSS\b"), "D H S S"),
    (re.compile(r"(?<![\d.])1\s*°"), "1 degree"),
    (re.compile(r"(?<=\d)\s*°"), " degrees"),
    (re.compile(r"\bUV-Vis\b"), "U V Vis"),
    (re.compile(r"\bNIR\b"), "near infrared"),
    (re.compile(r"\bUV\b"), "U V"),
    (re.compile(r"\bIR\b"), "infrared"),
    (re.compile(r"\bLEDs\b"), "L E Dees"),
    (re.compile(r"\bLED\b"), "L E D"),
    (re.compile(r"\bSpO2\b"), "S P O two"),
    (re.compile(r"\bHbO2\b"), "H B O two"),
    (re.compile(r"\bCO2\b"), "C O two"),
    (re.compile(r"\bDNA\b"), "D N A"),
    (re.compile(r"\bRNA\b"), "R N A"),
    (re.compile(r"\bpH\b"), "P H"),
    (re.compile(r"\bOD600\b"), "O D six hundred"),
    (re.compile(r"\bmol/L\b"), "moles per liter"),
    (re.compile(r"(?<![\d.])1\s*nm\b"), "1 nanometer"),
    (re.compile(r"(?<![\d.])1\s*cm\b"), "1 centimeter"),
    (re.compile(r"(?<![\d.])1\s*mm\b"), "1 millimeter"),
    (re.compile(r"(?<=\d)\s*nm\b"), " nanometers"),
    (re.compile(r"(?<=\d)\s*cm\b"), " centimeters"),
    (re.compile(r"(?<=\d)\s*mm\b"), " millimeters"),
    (re.compile(r"(?<=\d)\s*mM\b"), " millimolar"),
    (re.compile(r"(?<=\d)\s*μM\b"), " micromolar"),
    (re.compile(r"(?<=\d)\s*%"), " percent"),
    (re.compile(r"\blog10\b"), "log base ten"),
    (re.compile(r"\bGT\b"), "ground truth"),
    (re.compile(r"\s*[—–]\s*"), ", "),
)

_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+)\.(\d+)(?![A-Za-z0-9]|\.\d)")


def _speak_decimal(match: re.Match[str]) -> str:
    whole, frac = match.group(1), match.group(2)
    whole_spoken = _DIGIT_WORDS.get(whole, whole)
    frac_spoken = " ".join(_DIGIT_WORDS.get(ch, ch) for ch in frac)
    return f"{whole_spoken} point {frac_spoken}"


def normalize_tts_acronyms(
    text: str,
    *,
    extra_pronunciations: Mapping[str, str] | None = None,
    spell_decimals: bool = True,
) -> str:
    """Convert clean technical caption text into phonemizer-friendly spoken text.

    Leaves ``captions.srt`` untouched while preventing common Kokoro/espeak
    mispronunciations such as ``mAP`` -> "em app", ``IoU`` -> "ee-oh-you", or
    bare ``A`` reducing to a schwa.
    """
    out = str(text or "").strip()
    if not out:
        return ""
    if extra_pronunciations:
        for src, dst in extra_pronunciations.items():
            if not src:
                continue
            pat = re.compile(rf"(?<!\w){re.escape(str(src))}(?!\w)")
            out = pat.sub(str(dst), out)
    for pat, repl in _DEFAULT_TTS_PATTERNS:
        out = pat.sub(repl, out)
    if spell_decimals:
        out = _DECIMAL_RE.sub(_speak_decimal, out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


# ---------------------------------------------------------------------------
# Annolid default Voice / PDF Speech settings integration
# ---------------------------------------------------------------------------
def resolve_explainer_voice_settings(
    *,
    settings: Mapping[str, Any] | None = None,
    profile: str | None = None,
    engine: str | None = None,
    voice: str | None = None,
    prompt_path: str | None = None,
    speed: float | None = None,
    lang: str | None = None,
) -> dict[str, Any]:
    """Resolve effective TTS settings inheriting Annolid's active PDF Speech config.

    Reads ``~/.annolid/tts_settings.json`` (and optional named profile in
    ``~/.annolid/voice_profiles.json``) via ``annolid.services.voice_service``,
    applying only explicitly supplied overrides.
    """
    from annolid.services.voice_service import resolve_voice_settings

    return resolve_voice_settings(
        settings=settings,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
    )


def describe_explainer_voice(settings: Mapping[str, Any]) -> str:
    """Return a concise human-readable summary of active Annolid voice settings."""
    from annolid.utils.tts_settings import describe_tts_settings

    return describe_tts_settings(settings)


def _format_srt_ts(seconds: float) -> str:
    ms = max(0, int(round(float(seconds) * 1000.0)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _make_chime_array(freq_hz: float, sr: int, dur_s: float = 0.42):
    import numpy as np

    n = int(round(sr * dur_s))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.exp(-t * 9.5) * (1.0 - np.exp(-t * 140.0))
    sig = (
        0.55 * np.sin(2.0 * math.pi * freq_hz * t)
        + 0.30 * np.sin(2.0 * math.pi * (freq_hz * 1.5) * t)
        + 0.15 * np.sin(2.0 * math.pi * (freq_hz * 2.0) * t)
    )
    return (sig * env * 0.055).astype(np.float32)


def _trim_and_fade_clip(samples, sr: int, thresh: float = 0.004):
    import numpy as np

    wav = np.asarray(samples, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return wav
    pad = max(1, int(round(sr * 0.033)))
    idx = np.where(np.abs(wav) > thresh)[0]
    if idx.size > 0:
        s = max(0, int(idx[0]) - pad)
        e = min(wav.size, int(idx[-1]) + pad)
        wav = wav[s:e]
    out = wav.copy()
    fade_n = min(int(round(sr * 0.010)), out.size // 2)
    if fade_n > 0:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        out[:fade_n] *= ramp
        out[-fade_n:] *= ramp[::-1]
    return out


def _coerce_scene_specs(
    scenes: Sequence[ExplainerSceneSpec | Mapping[str, Any]],
) -> list[ExplainerSceneSpec]:
    out: list[ExplainerSceneSpec] = []
    for raw in scenes:
        if isinstance(raw, ExplainerSceneSpec):
            out.append(raw)
            continue
        beats: list[BeatSpec] = []
        for b in raw.get("beats", ()):
            if isinstance(b, BeatSpec):
                beats.append(b)
            else:
                beats.append(
                    BeatSpec(
                        id=str(b["id"]),
                        caption=str(b["caption"]),
                        tts=str(b["tts"]) if b.get("tts") is not None else None,
                        pause_after_s=float(b.get("pause_after_s", 0.30)),
                        focus=str(b["focus"]) if b.get("focus") is not None else None,
                    )
                )
        out.append(
            ExplainerSceneSpec(
                id=str(raw["id"]),
                chapter_title=str(raw["chapter_title"]),
                short_tab=str(raw.get("short_tab") or raw["id"]),
                beats=tuple(beats),
                lead_in_s=float(raw.get("lead_in_s", 0.45)),
                tail_pad_s=float(raw.get("tail_pad_s", 0.75)),
                chime_freq=(
                    float(raw["chime_freq"])
                    if raw.get("chime_freq") is not None
                    else None
                ),
                step_kind=str(raw.get("step_kind") or ""),
                concept_goal=str(raw.get("concept_goal") or ""),
                act=str(raw.get("act") or ""),
                transition=str(raw.get("transition") or "crossfade").strip().lower(),
            )
        )
    return out


def _safe_filename_component(raw: str, fallback: str) -> str:
    """Sanitize a scene or beat ID for safe single-segment filenames inside ``out_dir``."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "").strip())
    cleaned = re.sub(r"\.{2,}", "_", cleaned).strip("._")
    return cleaned or fallback


def _normalize_beat_peak(samples, target_peak: float = 0.90):
    import numpy as np

    wav = np.asarray(samples, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        return (wav * (float(target_peak) / peak)).astype(np.float32)
    return wav


def _effective_voice_signature(
    resolved_settings: Mapping[str, Any],
    *,
    silent: bool,
) -> dict[str, Any]:
    """Canonical effective TTS voice settings fingerprint for cache validation."""
    if silent:
        return {"silent": True, "engine": "silent"}
    return {
        "silent": False,
        "engine": str(resolved_settings.get("engine", "")),
        "voice": str(resolved_settings.get("voice", "")),
        "pocket_voice": str(resolved_settings.get("pocket_voice", "")),
        "pocket_prompt_path": str(resolved_settings.get("pocket_prompt_path", "")),
        "neutts_model": str(resolved_settings.get("neutts_model", "")),
        "neutts_speaker": str(resolved_settings.get("neutts_speaker", "")),
        "neutts_emotion": str(resolved_settings.get("neutts_emotion", "")),
        "neutts_ref_audio_path": str(
            resolved_settings.get("neutts_ref_audio_path", "")
        ),
        "neutts_ref_text": str(resolved_settings.get("neutts_ref_text", "")),
        "neutts_codec_repo": str(resolved_settings.get("neutts_codec_repo", "")),
        "neutts_auto_detect_language": bool(
            resolved_settings.get("neutts_auto_detect_language", True)
        ),
        "speed": resolved_settings.get("speed"),
        "pocket_speed": resolved_settings.get("pocket_speed"),
        "neutts_speed": resolved_settings.get("neutts_speed"),
        "lang": str(resolved_settings.get("lang", "")),
    }


def _beat_audio_hash(
    spoken: str,
    resolved_settings: Mapping[str, Any],
    *,
    silent: bool,
) -> str:
    """Stable content hash for per-beat TTS audio caching."""
    payload = {
        "spoken": str(spoken),
        **_effective_voice_signature(resolved_settings, silent=silent),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def _read_mono_wav_float32(path: Path) -> tuple[Any, int] | None:
    """Read a 16-bit PCM WAV clip as float32 mono samples + sample rate."""
    import numpy as np

    if not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            sr = int(wf.getframerate())
            n_ch = int(wf.getnchannels())
            sw = int(wf.getsampwidth())
            frames = wf.readframes(wf.getnframes())
        if sw != 2 or sr <= 0 or not frames:
            return None
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        return arr, sr
    except (OSError, wave.Error, ValueError):
        return None


def _load_cached_beat_map(out_root: Path) -> dict[str, Path]:
    """Index cached beat WAV files by ``beat_hash`` from both incremental index and timeline.

    Scanning ``voiceover/beat_cache_index.json`` in addition to ``timeline.json``
    ensures that a long 40+ beat synthesis interrupted mid-run resumes immediately
    without losing already-synthesized beats.
    """
    out: dict[str, Path] = {}
    out_resolved = out_root.resolve()

    def _register(bhash: str, rel: str) -> None:
        if not bhash or not rel:
            return
        cand = (out_root / rel).resolve()
        try:
            cand.relative_to(out_resolved)
        except ValueError:
            return
        if cand.is_file():
            out[bhash] = cand

    timeline_path = out_root / "voiceover" / "timeline.json"
    if timeline_path.is_file():
        try:
            timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            timeline = {}
        for sc in timeline.get("scenes") or []:
            for beat in sc.get("beats") or []:
                _register(
                    str(beat.get("beat_hash") or "").strip(),
                    str(beat.get("file") or "").strip(),
                )

    index_path = out_root / "voiceover" / "beat_cache_index.json"
    if index_path.is_file():
        try:
            raw_idx = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw_idx = {}
        if isinstance(raw_idx, Mapping):
            for bhash, rel in raw_idx.items():
                _register(str(bhash or "").strip(), str(rel or "").strip())
    return out


def _synthesize_with_retry(
    synthesize_fn: Callable[..., Any],
    spoken: str,
    *,
    settings: Mapping[str, Any],
    max_retries: int = 2,
) -> Any:
    """Call TTS synthesis with bounded retry on transient failures."""
    attempts = max(1, int(max_retries) + 1)
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return synthesize_fn(
                spoken,
                settings=settings,
                normalize_peak=None,
                sentence_pause_s=0.14,
            )
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= attempts:
                raise
            time.sleep(0.20 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _load_existing_timeline(
    scenes: list[ExplainerSceneSpec],
    out_root: Path,
    *,
    expected_spoken: Mapping[tuple[str, str], str] | None = None,
    expected_beat_hashes: Mapping[tuple[str, str], str] | None = None,
    expected_silent: bool | None = None,
    expected_add_chimes: bool | None = None,
    expected_voice_settings: Mapping[str, Any] | None = None,
) -> BeatNarrationResult | None:
    vo_dir = out_root / "voiceover"
    timeline_path = vo_dir / "timeline.json"
    if not timeline_path.is_file():
        return None
    try:
        timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    is_stored_silent = str(timeline.get("engine") or "").strip().lower() == "silent"
    if expected_silent is not None and is_stored_silent != bool(expected_silent):
        return None

    if expected_add_chimes is not None:
        stored_chimes = timeline.get("add_chimes")
        if stored_chimes is None or bool(stored_chimes) != bool(expected_add_chimes):
            return None

    if expected_voice_settings is not None:
        exp_sig = _effective_voice_signature(
            expected_voice_settings, silent=bool(expected_silent)
        )
        stored_sig = _effective_voice_signature(
            dict(timeline.get("settings_used") or {}), silent=is_stored_silent
        )
        if exp_sig != stored_sig:
            return None

    t_scenes = list(timeline.get("scenes") or [])
    if len(t_scenes) != len(scenes):
        return None
    for sc_spec, sc_data in zip(scenes, t_scenes):
        if sc_data.get("id") != sc_spec.id:
            return None
        if str(sc_data.get("chapter_title") or "") != str(sc_spec.chapter_title):
            return None
        if str(sc_data.get("short_tab") or "") != str(sc_spec.short_tab):
            return None
        if str(sc_data.get("act") or "") != str(sc_spec.act or ""):
            return None
        if (
            str(sc_data.get("transition") or "crossfade").strip().lower()
            != str(sc_spec.transition or "crossfade").strip().lower()
        ):
            return None
        stored_lead = sc_data.get("lead_in_s")
        if (
            stored_lead is None
            or abs(float(stored_lead) - float(sc_spec.lead_in_s)) > 1e-3
        ):
            return None
        stored_tail = sc_data.get("tail_pad_s")
        if (
            stored_tail is None
            or abs(float(stored_tail) - float(sc_spec.tail_pad_s)) > 1e-3
        ):
            return None
        stored_chime_freq = sc_data.get("chime_freq")
        if (stored_chime_freq is None) != (sc_spec.chime_freq is None):
            return None
        if (
            stored_chime_freq is not None
            and sc_spec.chime_freq is not None
            and abs(float(stored_chime_freq) - float(sc_spec.chime_freq)) > 1e-3
        ):
            return None
        t_beats = list(sc_data.get("beats") or [])
        b_ids = [b.get("id") for b in t_beats]
        if b_ids != [b.id for b in sc_spec.beats]:
            return None
        for b_spec, b_data in zip(sc_spec.beats, t_beats):
            if str(b_data.get("caption") or "") != str(b_spec.caption):
                return None
            stored_pause = b_data.get("pause_after_s")
            if (
                stored_pause is None
                or abs(float(stored_pause) - float(b_spec.pause_after_s)) > 1e-3
            ):
                return None
            if expected_spoken is not None:
                exp_tts = expected_spoken.get((sc_spec.id, b_spec.id))
                stored_tts = b_data.get("tts")
                if exp_tts is not None and (
                    stored_tts is None or str(stored_tts) != exp_tts
                ):
                    return None
            if expected_beat_hashes is not None:
                stored_hash = str(b_data.get("beat_hash") or "").strip()
                exp_hash = expected_beat_hashes.get((sc_spec.id, b_spec.id))
                if exp_hash and stored_hash != exp_hash:
                    return None

    master_rel = str(timeline.get("master_audio") or "voiceover/master_audio.wav")
    master_path = (out_root / master_rel).resolve()
    if not master_path.is_file():
        return None
    captions_path = out_root / "captions.srt"
    if not captions_path.is_file():
        return None

    return BeatNarrationResult(
        output_dir=out_root,
        voiceover_dir=vo_dir,
        timeline_path=timeline_path,
        master_audio_path=master_path,
        captions_path=captions_path,
        voice_description=str(
            timeline.get("voice_description")
            or f"{timeline.get('engine', 'annolid')} · {timeline.get('voice', 'default')}"
        ),
        settings_used=dict(timeline.get("settings_used") or {}),
        total_duration_s=float(timeline.get("total_duration_s") or 0.0),
        timeline=timeline,
    )


def synthesize_beat_narration(
    scenes: Sequence[ExplainerSceneSpec | Mapping[str, Any]],
    out_dir: str | Path,
    *,
    reuse_existing: bool = False,
    incremental_cache: bool = False,
    silent: bool = False,
    settings: Mapping[str, Any] | None = None,
    profile: str | None = None,
    engine: str | None = None,
    voice: str | None = None,
    prompt_path: str | None = None,
    speed: float | None = None,
    lang: str | None = None,
    normalize_acronyms: bool = True,
    extra_pronunciations: Mapping[str, str] | None = None,
    add_chimes: bool = True,
    max_retries: int = 2,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> BeatNarrationResult:
    """Synthesize beat-synchronized narration using Annolid's active Voice Service.

    Inherits the user's configured Annolid PDF Speech / Voice Studio settings
    (``~/.annolid/tts_settings.json`` and profiles) whenever overrides are omitted.
    Writes ``voiceover/beats/*.wav``, ``voiceover/master_audio.wav``,
    ``voiceover/timeline.json``, and ``captions.srt``.

    When ``reuse_existing=True`` (or ``incremental_cache=True``), unchanged beats
    are reused via per-beat content hashes so editing one beat only synthesizes
    that single beat instead of rebuilding the entire narration track.
    """
    scene_specs = _coerce_scene_specs(scenes)
    if not scene_specs:
        raise ValueError("At least one scene is required for beat narration.")

    out_root = Path(out_dir).expanduser().resolve()
    vo_dir = out_root / "voiceover"
    beats_dir = vo_dir / "beats"
    beats_dir.mkdir(parents=True, exist_ok=True)

    # Precompute spoken strings first so reuse_existing=True can hit an existing
    # timeline cleanly even in sandboxed environments where ~/.annolid is unreachable.
    spoken_only_map: dict[tuple[str, str], str] = {}
    for sc in scene_specs:
        for beat in sc.beats:
            spoken = (
                beat.tts
                if beat.tts is not None
                else (
                    normalize_tts_acronyms(
                        beat.caption, extra_pronunciations=extra_pronunciations
                    )
                    if normalize_acronyms
                    else beat.caption
                )
            )
            spoken_only_map[(sc.id, beat.id)] = spoken

    has_explicit_voice_override = any(
        val is not None
        for val in (settings, profile, engine, voice, prompt_path, speed, lang)
    )
    if reuse_existing and not has_explicit_voice_override:
        existing = _load_existing_timeline(
            scene_specs,
            out_root,
            expected_spoken=spoken_only_map,
            expected_silent=silent,
            expected_add_chimes=add_chimes,
        )
        if existing is not None:
            return existing

    if silent:
        resolved_settings: dict[str, Any] = {"engine": "silent"}
        voice_desc = "Silent preview track (24 kHz mono)"
    else:
        resolved_settings = resolve_explainer_voice_settings(
            settings=settings,
            profile=profile,
            engine=engine,
            voice=voice,
            prompt_path=prompt_path,
            speed=speed,
            lang=lang,
        )
        voice_desc = describe_explainer_voice(resolved_settings)

    beat_spoken_map: dict[tuple[str, str], tuple[str, str]] = {}
    expected_hashes: dict[tuple[str, str], str] = {}
    for sc in scene_specs:
        for beat in sc.beats:
            spoken = spoken_only_map[(sc.id, beat.id)]
            bhash = _beat_audio_hash(spoken, resolved_settings, silent=silent)
            beat_spoken_map[(sc.id, beat.id)] = (spoken, bhash)
            expected_hashes[(sc.id, beat.id)] = bhash

    if reuse_existing:
        existing = _load_existing_timeline(
            scene_specs,
            out_root,
            expected_spoken=spoken_only_map,
            expected_beat_hashes=expected_hashes,
            expected_silent=silent,
            expected_add_chimes=add_chimes,
            expected_voice_settings=resolved_settings,
        )
        if existing is not None:
            return existing

    import numpy as np
    from annolid.services.voice_service import (
        _resample_audio,
        synthesize_text,
        write_wav_file,
    )

    cached_beats = (
        _load_cached_beat_map(out_root) if (reuse_existing or incremental_cache) else {}
    )
    cache_index_path = vo_dir / "beat_cache_index.json"
    cache_index: dict[str, str] = {}
    for bh, path_obj in cached_beats.items():
        try:
            cache_index[bh] = str(path_obj.relative_to(out_root))
        except ValueError:
            pass
    total_beats = sum(len(sc.beats) for sc in scene_specs)
    beat_counter = 0

    # Pass A: Reuse cached beat WAVs where hash matches, or synthesize changed beats.
    # Each newly synthesized beat is persisted atomically right away so long 20-minute
    # runs are 100% resumable if interrupted mid-synthesis.
    scene_waveforms: list[list[tuple[BeatSpec, str, str, np.ndarray, int]]] = []
    master_sr: int | None = None

    for sc_idx, sc in enumerate(scene_specs):
        sc_beats_audio: list[tuple[BeatSpec, str, str, np.ndarray, int]] = []
        safe_sc_id = _safe_filename_component(sc.id, f"scene_{sc_idx + 1:02d}")
        for b_idx, beat in enumerate(sc.beats):
            beat_counter += 1
            spoken, bhash = beat_spoken_map[(sc.id, beat.id)]
            loaded = (
                _read_mono_wav_float32(cached_beats[bhash])
                if bhash in cached_beats
                else None
            )
            if loaded is not None:
                wav, sr = loaded
                if progress_callback is not None:
                    progress_callback(
                        beat_counter, total_beats, f"Cached {sc.id}/{beat.id}"
                    )
            else:
                if progress_callback is not None:
                    progress_callback(
                        beat_counter, total_beats, f"Synthesizing {sc.id}/{beat.id}"
                    )
                if silent:
                    sr = 24000
                    dur_s = max(1.2, estimate_narration_duration_s(beat.caption))
                    wav = np.zeros(int(round(dur_s * sr)), dtype=np.float32)
                else:
                    res = _synthesize_with_retry(
                        synthesize_text,
                        spoken,
                        settings=resolved_settings,
                        max_retries=max_retries,
                    )
                    sr = int(res.sample_rate)
                    wav = _normalize_beat_peak(
                        _trim_and_fade_clip(res.samples, sr), target_peak=0.90
                    )
                    # Persist immediately for crash-resilient resume across long scripts
                    safe_beat_id = _safe_filename_component(beat.id, f"b{b_idx + 1}")
                    checkpoint_path = beats_dir / f"{safe_sc_id}_{safe_beat_id}.wav"
                    write_wav_file(
                        checkpoint_path,
                        wav,
                        sr,
                        channels=1,
                        normalize_peak=None,
                    )
                    cached_beats[bhash] = checkpoint_path
                    cache_index[bhash] = str(checkpoint_path.relative_to(out_root))
                    atomic_write_json(cache_index_path, cache_index, indent=2)
            if master_sr is None:
                master_sr = sr
            elif sr != master_sr:
                wav = _resample_audio(wav, sr, master_sr)
                sr = master_sr
            sc_beats_audio.append((beat, spoken, bhash, wav, sr))
        scene_waveforms.append(sc_beats_audio)

    sr = master_sr or 24000
    master_chunks: list[np.ndarray] = []
    timeline_scenes: list[dict[str, Any]] = []
    srt_entries: list[str] = []
    srt_idx = 1
    cursor_samples = 0

    for sc_idx, (sc, sc_beats_audio) in enumerate(zip(scene_specs, scene_waveforms)):
        sc_start_s = cursor_samples / float(sr)
        lead_n = max(0, int(round(sc.lead_in_s * sr)))
        lead_buf = np.zeros(lead_n, dtype=np.float32)
        if add_chimes and not silent and sc_idx > 0 and lead_n > 0:
            freq = (
                sc.chime_freq
                if sc.chime_freq is not None
                else _DEFAULT_CHIME_FREQS[sc_idx % len(_DEFAULT_CHIME_FREQS)]
            )
            chime = _make_chime_array(freq, sr)
            m = min(lead_buf.size, chime.size)
            lead_buf[:m] += chime[:m]
        if lead_n > 0:
            master_chunks.append(lead_buf)
            cursor_samples += lead_n

        beat_records: list[dict[str, Any]] = []
        safe_sc_id = _safe_filename_component(sc.id, f"scene_{sc_idx + 1:02d}")
        for b_idx, (beat, spoken, bhash, wav, _bsr) in enumerate(sc_beats_audio):
            safe_beat_id = _safe_filename_component(beat.id, f"b{b_idx + 1}")
            beat_path = beats_dir / f"{safe_sc_id}_{safe_beat_id}.wav"
            if not silent:
                wav = _normalize_beat_peak(wav, target_peak=0.90)
            write_wav_file(
                beat_path,
                wav,
                sr,
                channels=1,
                normalize_peak=None,
            )

            b_start_s = cursor_samples / float(sr)
            master_chunks.append(wav)
            cursor_samples += int(wav.size)
            b_end_s = cursor_samples / float(sr)

            beat_rec: dict[str, Any] = {
                "id": beat.id,
                "file": str(beat_path.relative_to(out_root)),
                "beat_hash": bhash,
                "start_s": round(b_start_s, 4),
                "end_s": round(b_end_s, 4),
                "local_start_s": round(b_start_s - sc_start_s, 4),
                "local_end_s": round(b_end_s - sc_start_s, 4),
                "duration_s": round(b_end_s - b_start_s, 4),
                "pause_after_s": round(float(beat.pause_after_s), 4),
                "caption": beat.caption,
                "tts": spoken,
            }
            if beat.focus:
                beat_rec["focus"] = beat.focus
            beat_records.append(beat_rec)
            srt_entries.append(
                f"{srt_idx}\n{_format_srt_ts(b_start_s)} --> {_format_srt_ts(b_end_s)}\n{beat.caption}\n"
            )
            srt_idx += 1

            if b_idx < len(sc_beats_audio) - 1 and beat.pause_after_s > 0.0:
                pause_n = int(round(beat.pause_after_s * sr))
                master_chunks.append(np.zeros(pause_n, dtype=np.float32))
                cursor_samples += pause_n

        tail_n = max(0, int(round(sc.tail_pad_s * sr)))
        if tail_n > 0:
            master_chunks.append(np.zeros(tail_n, dtype=np.float32))
            cursor_samples += tail_n

        sc_end_s = cursor_samples / float(sr)
        sc_rec: dict[str, Any] = {
            "id": sc.id,
            "chapter_title": sc.chapter_title,
            "short_tab": sc.short_tab,
            "lead_in_s": round(float(sc.lead_in_s), 4),
            "tail_pad_s": round(float(sc.tail_pad_s), 4),
            "chime_freq": (float(sc.chime_freq) if sc.chime_freq is not None else None),
            "start_s": round(sc_start_s, 4),
            "end_s": round(sc_end_s, 4),
            "duration_s": round(sc_end_s - sc_start_s, 4),
            "beats": beat_records,
        }
        if sc.step_kind:
            sc_rec["step_kind"] = sc.step_kind
        if sc.concept_goal:
            sc_rec["concept_goal"] = sc.concept_goal
        if str(sc.act or "").strip():
            sc_rec["act"] = str(sc.act).strip()
        trans_clean = str(sc.transition or "crossfade").strip().lower()
        if trans_clean and trans_clean != "crossfade":
            sc_rec["transition"] = trans_clean
        timeline_scenes.append(sc_rec)

    master = (
        np.concatenate(master_chunks, axis=0)
        if master_chunks
        else np.zeros(sr, dtype=np.float32)
    )
    if not silent:
        active = master[np.abs(master) > 0.01]
        if active.size > 0:
            rms = float(np.sqrt(np.mean(active**2)))
            target_rms = 10.0 ** (-17.5 / 20.0)
            peak = max(float(np.max(np.abs(master))), 1e-6)
            gain = min(target_rms / max(rms, 1e-6), 0.88 / peak)
            master = master * gain

    master_path = vo_dir / "master_audio.wav"
    write_wav_file(master_path, master, sr, channels=1, normalize_peak=None)

    total_s = float(master.size) / float(sr)
    timeline_path = vo_dir / "timeline.json"
    captions_path = out_root / "captions.srt"

    active_engine = str(resolved_settings.get("engine", "kokoro"))
    active_voice = (
        resolved_settings.get("pocket_voice")
        if active_engine == "pocket"
        else resolved_settings.get("voice", "")
    )
    active_speed = (
        resolved_settings.get("pocket_speed", 1.0)
        if active_engine == "pocket"
        else resolved_settings.get("speed", 1.0)
    )
    timeline: dict[str, Any] = {
        "schema_version": "1.0",
        "engine": active_engine,
        "voice": active_voice,
        "speed": active_speed,
        "lang": resolved_settings.get("lang", "en-us"),
        "add_chimes": bool(add_chimes),
        "voice_description": voice_desc,
        "settings_used": resolved_settings,
        "sample_rate": sr,
        "total_duration_s": round(total_s, 4),
        "master_audio": str(master_path.relative_to(out_root)),
        "captions_srt": str(captions_path.relative_to(out_root)),
        "scenes": timeline_scenes,
    }
    atomic_write_json(timeline_path, timeline, indent=2)
    atomic_write_text(captions_path, "\n".join(srt_entries))

    return BeatNarrationResult(
        output_dir=out_root,
        voiceover_dir=vo_dir,
        timeline_path=timeline_path,
        master_audio_path=master_path,
        captions_path=captions_path,
        voice_description=voice_desc,
        settings_used=resolved_settings,
        total_duration_s=total_s,
        timeline=timeline,
    )


__all__ = [
    "BeatNarrationResult",
    "BeatSpec",
    "ExplainerSceneSpec",
    "describe_explainer_voice",
    "normalize_tts_acronyms",
    "resolve_explainer_voice_settings",
    "synthesize_beat_narration",
]
