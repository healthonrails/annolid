"""Reusable beat-synchronized explainer video production kit for Annolid.

Centralizes the common building blocks for 1920x1080 animated pedagogical /
whiteboard lecture videos so every new explainer video automatically reuses:

1. **Active Annolid PDF Speech / Voice Studio settings** (``~/.annolid/tts_settings.json``
   and named profiles in ``~/.annolid/voice_profiles.json`` via
   ``annolid.services.voice_service``) — supporting Kokoro, Pocket TTS (built-in
   voices or custom voice prompt WAVs), and Chatterbox with zero hardcoded paths.
2. **Pronunciation normalization for ML/scientific acronyms** (``mAP``, ``IoU``,
   ``AP``, ``TP/FP/FN``, ``PASCAL VOC``, ``mAP@0.5:0.95``, etc.) while keeping
   clean technical notation in ``captions.srt``.
3. **Beat-level narration timing** (``timeline.json`` with exact per-beat
   ``start_s`` / ``end_s`` / ``local_start_s`` / ``local_end_s``) + deterministic
   ``silent=True`` and ``reuse_voiceover=True`` modes.
4. **Offscreen Qt/QPainter studio board primitives** (cached dark lecture board,
   chapter stepper ribbon, scene header, soft-shadow cards, auto-sized pills,
   stacked math fractions, progressive tablet-stylus underlines/ovals/arrows,
   bounding boxes with exact IoU, and Precision–Recall axes).
5. **Deadlock-free two-pass FFmpeg encoding** (Pass 1 raw RGB24 + master WAV;
   Pass 2 lossless video copy + EBU R128 ``loudnorm`` + embedded soft English
   ``mov_text`` captions + ``+faststart``) plus QA stills, YouTube chapters,
   X/Twitter post drafts (``x_post.txt``), README generation, and
   ``ffprobe``/``volumedetect`` verification.

Heavy optional dependencies (``qtpy``, ``numpy``, TTS engines) are imported
lazily inside functions so lean ``annolid[gui]`` installs import this module
cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence
import wave

from annolid.domain.tutorial_video import (
    estimate_narration_duration_s,
    sanitize_output_filename,
)
from annolid.services.explainer_motion import (
    Camera2D,
    CameraState,
    DerivationStep,
    EquationTerm,
    HistoryMilestone,
    NumberPlane,
    RATE_FUNCTIONS,
    RateFn,
    ValueKeyframe,
    ValueTracker,
    array_to_colormap_qimage,
    beat_pulse,
    beat_window,
    camera_focus_rect,
    compute_backprojection,
    compute_radon_sinogram,
    double_smooth,
    draw_1d_signal_card,
    draw_archival_plate,
    draw_beat_stepper,
    draw_callout_banner,
    draw_ct_gantry_and_sinogram,
    draw_curl_loop,
    draw_curly_brace,
    draw_dual_signal_compare_card,
    draw_em_wave_3d,
    draw_equation_anatomy,
    draw_equation_derivation,
    draw_flow_node,
    draw_focus_dimmer,
    draw_function_graph,
    draw_gaussian_surface,
    draw_heatmap_panel,
    draw_history_timeline,
    draw_light_beam_cuvette,
    draw_morphing_bars,
    draw_number_line,
    draw_parameter_slider,
    draw_polar_jacobian_diagram,
    draw_portrait_medallion,
    draw_quote_ribbon,
    draw_scatter_with_fit,
    draw_scene_header_with_cameo,
    draw_signal_flow,
    draw_spectrum_bar,
    draw_story_cameo,
    draw_surrounding_rect,
    draw_text_box,
    draw_vector_2d,
    draw_vector_field_2d,
    draw_write_latex,
    filter_sinogram_1d,
    get_fbp_filter_curve,
    get_rate_function,
    lagged_progress,
    lerp,
    linear,
    make_point_phantom,
    make_shepp_logan_phantom,
    overshoot,
    rush_from,
    rush_into,
    smooth,
    smootherstep,
    spring,
    there_and_back,
    there_and_back_with_pause,
    wavelength_to_hex,
    wiggle,
)
from annolid.services.tutorial_video_service import (
    VideoVerificationReport,
    format_chapter_timestamp,
    verify_tutorial_video,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

CANVAS_W = 1920
CANVAS_H = 1080
DEFAULT_FPS = 30
DEFAULT_XFADE_S = 0.40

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
class ExplainerPalette:
    """Semantic color & typography palette for animated lecture boards."""

    name: str
    bg_top: str
    bg_mid: str
    bg_bot: str
    panel: str
    panel_alt: str
    border: str
    text: str
    subtext: str
    muted: str
    green: str
    cyan: str
    amber: str
    red: str
    violet: str
    teal: str
    font_ui: str = "Avenir Next"
    font_mono: str = "Menlo"
    font_note: str = "Georgia"


DARK_LECTURE_PALETTE = ExplainerPalette(
    name="dark_lecture",
    bg_top="#0B1221",
    bg_mid="#111B2E",
    bg_bot="#0D1526",
    panel="#152036",
    panel_alt="#1A2742",
    border="#2B3D5E",
    text="#F8FAFC",
    subtext="#CBD5E1",
    muted="#8EA0BC",
    green="#34D399",
    cyan="#38BDF8",
    amber="#FBBF24",
    red="#F87171",
    violet="#A78BFA",
    teal="#2DD4BF",
)

ANNOLID_TEAL_BOARD_PALETTE = ExplainerPalette(
    name="annolid_teal_board",
    bg_top="#09151E",
    bg_mid="#0E212D",
    bg_bot="#0B1B24",
    panel="#122736",
    panel_alt="#183244",
    border="#244B5F",
    text="#F8FAFC",
    subtext="#CBD5E1",
    muted="#8DA9B9",
    green="#34D399",
    cyan="#2DD4BF",
    amber="#F59E0B",
    red="#F87171",
    violet="#A78BFA",
    teal="#5EEAD4",
)

THREE_BLUE_ONE_BROWN_PALETTE = ExplainerPalette(
    name="3b1b_classic",
    bg_top="#070B12",
    bg_mid="#0D121D",
    bg_bot="#080C14",
    panel="#121A2B",
    panel_alt="#18233A",
    border="#293A57",
    text="#F8FAFC",
    subtext="#CBD5E1",
    muted="#8A9BB5",
    green="#83C167",
    cyan="#58C4DD",
    amber="#F7D060",
    red="#FC6255",
    violet="#9A72AC",
    teal="#5CD0B3",
)

CHALKBOARD_WARM_PALETTE = ExplainerPalette(
    name="chalkboard_warm",
    bg_top="#0E1714",
    bg_mid="#13211C",
    bg_bot="#0C1411",
    panel="#182A24",
    panel_alt="#1F362E",
    border="#2E4F43",
    text="#F7F5EE",
    subtext="#D6D3C7",
    muted="#94A89F",
    green="#7ED987",
    cyan="#6AD4E5",
    amber="#F6C95E",
    red="#F47A70",
    violet="#C39BF5",
    teal="#5EEAD4",
)

PALETTES: dict[str, ExplainerPalette] = {
    DARK_LECTURE_PALETTE.name: DARK_LECTURE_PALETTE,
    ANNOLID_TEAL_BOARD_PALETTE.name: ANNOLID_TEAL_BOARD_PALETTE,
    THREE_BLUE_ONE_BROWN_PALETTE.name: THREE_BLUE_ONE_BROWN_PALETTE,
    CHALKBOARD_WARM_PALETTE.name: CHALKBOARD_WARM_PALETTE,
}


def get_explainer_palette(name: str = "dark_lecture") -> ExplainerPalette:
    """Resolve a named explainer board palette."""
    key = str(name or "dark_lecture").strip().lower()
    return PALETTES.get(key, DARK_LECTURE_PALETTE)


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


class ExplainerPublishBundle(tuple):
    """Generated publishing drafts from ``write_explainer_publish_bundle``.

    Subclasses ``tuple`` as ``(youtube_description_path, readme_path)`` so legacy
    2-tuple unpacking stays backwards-compatible while exposing explicit
    ``.youtube_description_path``, ``.x_post_path``, and ``.readme_path``
    attributes.
    """

    youtube_description_path: Path
    x_post_path: Path
    readme_path: Path

    def __new__(
        cls,
        youtube_description_path: Path,
        x_post_path: Path,
        readme_path: Path,
    ) -> ExplainerPublishBundle:
        obj = super().__new__(cls, (youtube_description_path, readme_path))
        obj.youtube_description_path = youtube_description_path
        obj.x_post_path = x_post_path
        obj.readme_path = readme_path
        return obj

    def to_dict(self) -> dict[str, str]:
        return {
            "youtube_description_path": str(self.youtube_description_path),
            "x_post_path": str(self.x_post_path),
            "readme_path": str(self.readme_path),
        }


@dataclass
class ExplainerVideoResult:
    """Complete verified output bundle from ``render_explainer_video``."""

    output_dir: Path
    video_path: Path | None
    thumbnail_path: Path | None
    captions_path: Path
    timeline_path: Path
    master_audio_path: Path
    qa_stills: list[Path]
    voice_description: str
    duration_s: float
    youtube_description_path: Path
    readme_path: Path
    x_post_path: Path | None = None
    verification: VideoVerificationReport | None = None
    beat_qa_stills: list[Path] = field(default_factory=list)
    contact_sheets: list[Path] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True if self.verification is None else bool(self.verification.ok),
            "output_dir": str(self.output_dir),
            "video_path": str(self.video_path) if self.video_path else None,
            "thumbnail_path": str(self.thumbnail_path) if self.thumbnail_path else None,
            "captions_path": str(self.captions_path),
            "timeline_path": str(self.timeline_path),
            "master_audio_path": str(self.master_audio_path),
            "qa_stills": [str(p) for p in self.qa_stills],
            "beat_qa_stills": [str(p) for p in self.beat_qa_stills],
            "contact_sheets": [str(p) for p in self.contact_sheets],
            "voice_description": self.voice_description,
            "duration_s": round(float(self.duration_s), 2),
            "youtube_description_path": str(self.youtube_description_path),
            "x_post_path": str(self.x_post_path) if self.x_post_path else None,
            "readme_path": str(self.readme_path),
            "verification": self.verification.to_dict() if self.verification else None,
        }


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
    (re.compile(r"\bPSF\b"), "P S F"),
    (re.compile(r"\bSNR\b"), "S N R"),
    (re.compile(r"\bCNR\b"), "C N R"),
    (re.compile(r"\bHU\b"), "Hounsfield units"),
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
            )
        )
    return out


def _safe_filename_component(raw: str, fallback: str) -> str:
    """Sanitize a scene or beat ID for safe single-segment filenames inside ``out_dir``."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "").strip())
    cleaned = re.sub(r"\.{2,}", "_", cleaned).strip("._")
    return cleaned or fallback


def _beat_audio_hash(
    spoken: str,
    resolved_settings: Mapping[str, Any],
    *,
    silent: bool,
) -> str:
    """Stable content hash for per-beat TTS audio caching."""
    payload = {
        "spoken": str(spoken),
        "silent": bool(silent),
        "engine": str(resolved_settings.get("engine", "")),
        "voice": str(resolved_settings.get("voice", "")),
        "pocket_voice": str(resolved_settings.get("pocket_voice", "")),
        "pocket_prompt_path": str(resolved_settings.get("pocket_prompt_path", "")),
        "chatterbox_prompt_path": str(
            resolved_settings.get("chatterbox_prompt_path", "")
        ),
        "speed": resolved_settings.get("speed"),
        "pocket_speed": resolved_settings.get("pocket_speed"),
        "lang": str(resolved_settings.get("lang", "")),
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
    """Index existing ``voiceover/timeline.json`` beat WAV files by ``beat_hash``."""
    timeline_path = out_root / "voiceover" / "timeline.json"
    if not timeline_path.is_file():
        return {}
    try:
        timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, Path] = {}
    out_resolved = out_root.resolve()
    for sc in timeline.get("scenes") or []:
        for beat in sc.get("beats") or []:
            bhash = str(beat.get("beat_hash") or "").strip()
            rel = str(beat.get("file") or "").strip()
            if not bhash or not rel:
                continue
            cand = (out_root / rel).resolve()
            try:
                cand.relative_to(out_resolved)
            except ValueError:
                continue
            if cand.is_file():
                out[bhash] = cand
    return out


def _load_existing_timeline(
    scenes: list[ExplainerSceneSpec],
    out_root: Path,
    *,
    expected_spoken: Mapping[tuple[str, str], str] | None = None,
    expected_beat_hashes: Mapping[tuple[str, str], str] | None = None,
    expected_silent: bool | None = None,
) -> BeatNarrationResult | None:
    vo_dir = out_root / "voiceover"
    timeline_path = vo_dir / "timeline.json"
    if not timeline_path.is_file():
        return None
    try:
        timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if expected_silent is not None:
        is_stored_silent = str(timeline.get("engine") or "").strip().lower() == "silent"
        if is_stored_silent != bool(expected_silent):
            return None

    t_scenes = list(timeline.get("scenes") or [])
    if len(t_scenes) != len(scenes):
        return None
    for sc_spec, sc_data in zip(scenes, t_scenes):
        if sc_data.get("id") != sc_spec.id:
            return None
        t_beats = list(sc_data.get("beats") or [])
        b_ids = [b.get("id") for b in t_beats]
        if b_ids != [b.id for b in sc_spec.beats]:
            return None
        for b_spec, b_data in zip(sc_spec.beats, t_beats):
            if expected_spoken is not None:
                exp_tts = expected_spoken.get((sc_spec.id, b_spec.id))
                stored_tts = b_data.get("tts")
                if (
                    exp_tts is not None
                    and stored_tts is not None
                    and str(stored_tts) != exp_tts
                ):
                    return None
            if expected_beat_hashes is not None:
                stored_hash = str(b_data.get("beat_hash") or "").strip()
                exp_hash = expected_beat_hashes.get((sc_spec.id, b_spec.id))
                if stored_hash and exp_hash and stored_hash != exp_hash:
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
    total_beats = sum(len(sc.beats) for sc in scene_specs)
    beat_counter = 0

    # Pass A: Reuse cached beat WAVs where hash matches, or synthesize changed beats.
    scene_waveforms: list[list[tuple[BeatSpec, str, str, np.ndarray, int]]] = []
    master_sr: int | None = None

    for sc in scene_specs:
        sc_beats_audio: list[tuple[BeatSpec, str, str, np.ndarray, int]] = []
        for beat in sc.beats:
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
                    res = synthesize_text(
                        spoken,
                        settings=resolved_settings,
                        normalize_peak=None,
                        sentence_pause_s=0.14,
                    )
                    sr = int(res.sample_rate)
                    wav = _trim_and_fade_clip(res.samples, sr)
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
            write_wav_file(
                beat_path,
                wav,
                sr,
                channels=1,
                normalize_peak=None if silent else 0.90,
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
            "start_s": round(sc_start_s, 4),
            "end_s": round(sc_end_s, 4),
            "duration_s": round(sc_end_s - sc_start_s, 4),
            "beats": beat_records,
        }
        if sc.step_kind:
            sc_rec["step_kind"] = sc.step_kind
        if sc.concept_goal:
            sc_rec["concept_goal"] = sc.concept_goal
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


# ---------------------------------------------------------------------------
# Easing, beat progress, and pure geometry helpers (zero Qt deps)
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def ease_out(t: float) -> float:
    u = 1.0 - clamp01(t)
    return 1.0 - u * u * u


def ease_in_out(t: float) -> float:
    u = clamp01(t)
    return u * u * (3.0 - 2.0 * u)


def beat_prog(
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    key: str,
    ramp_s: float = 0.55,
) -> float:
    """Return eased 0->1 animation progress starting at beat ``key``'s start."""
    b = beats[key]
    return ease_out((float(t_local) - float(b["local_start_s"])) / max(ramp_s, 0.05))


def beat_span(
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    key: str,
    frac_start: float = 0.0,
    frac_end: float = 1.0,
) -> float:
    """Return eased 0->1 progress across a fractional window of beat ``key``."""
    b = beats[key]
    t0 = float(b["local_start_s"]) + float(b["duration_s"]) * float(frac_start)
    t1 = float(b["local_start_s"]) + float(b["duration_s"]) * float(frac_end)
    return ease_in_out((float(t_local) - t0) / max(t1 - t0, 0.05))


def compute_box_iou_xywh(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> tuple[float, tuple[float, float, float, float]]:
    """Compute exact Intersection-over-Union and intersection ``(x, y, w, h)``."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter_area = iw * ih
    union_area = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter_area
    iou = inter_area / union_area if union_area > 1e-6 else 0.0
    return iou, (ix0, iy0, iw, ih)


# ---------------------------------------------------------------------------
# Offscreen Qt/QPainter studio board primitives (lazy qtpy / matplotlib imports)
# ---------------------------------------------------------------------------
_BG_CACHE: dict[tuple[int, int, str], Any] = {}
_LATEX_CACHE: dict[tuple[str, int, str, int], Any] = {}


_TEX_UNICODE_FALLBACK: tuple[tuple[str, str], ...] = (
    (r"\Rightarrow", "⇒"),
    (r"\rightarrow", "→"),
    (r"\leftarrow", "←"),
    (r"\to", "→"),
    (r"\approx", "≈"),
    (r"\neq", "≠"),
    (r"\leq", "≤"),
    (r"\geq", "≥"),
    (r"\le", "≤"),
    (r"\ge", "≥"),
    (r"\pm", "±"),
    (r"\times", "×"),
    (r"\cdot", "·"),
    (r"\partial", "∂"),
    (r"\nabla", "∇"),
    (r"\infty", "∞"),
    (r"\sum", "∑"),
    (r"\int", "∫"),
    (r"\sqrt", "√"),
    (r"\Theta", "Θ"),
    (r"\theta", "θ"),
    (r"\Gamma", "Γ"),
    (r"\Delta", "Δ"),
    (r"\Sigma", "Σ"),
    (r"\sigma", "σ"),
    (r"\lambda", "λ"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\mu", "μ"),
    (r"\pi", "π"),
    (r"\tau", "τ"),
    (r"\epsilon", "ε"),
    (r"\qquad", "   "),
    (r"\quad", "  "),
    (r"\;", " "),
    (r"\,", " "),
    (r"\!", ""),
)


def _replace_arrow_cmd(tex: str, cmd: str, replacement: str) -> str:
    """Replace LaTeX extensible arrow commands (e.g. ``\\xrightarrow{...}``) safely."""
    out: list[str] = []
    i = 0
    n = len(tex)
    token = "\\" + cmd
    while i < n:
        if tex.startswith(token, i) and (
            i + len(token) == n or not tex[i + len(token)].isalpha()
        ):
            j = i + len(token)
            while j < n and tex[j].isspace():
                j += 1
            if j < n and tex[j] == "[":
                depth = 0
                while j < n:
                    if tex[j] == "[":
                        depth += 1
                    elif tex[j] == "]":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                    j += 1
            while j < n and tex[j].isspace():
                j += 1
            if j < n and tex[j] == "{":
                depth = 0
                while j < n:
                    if tex[j] == "{":
                        depth += 1
                    elif tex[j] == "}":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                    j += 1
            out.append(replacement)
            i = j
        else:
            out.append(tex[i])
            i += 1
    return "".join(out)


def _normalize_mathtext_for_mpl(tex: str) -> str:
    """Normalize common LaTeX shorthands so Matplotlib mathtext parses cleanly."""
    clean = str(tex or "").strip()
    clean = re.sub(r"\\(?:Bigg|Big|bigg|big)[lr]?(?![A-Za-z])", "", clean)
    clean = re.sub(r"\\le(?![A-Za-z])", r"\\leq", clean)
    clean = re.sub(r"\\ge(?![A-Za-z])", r"\\geq", clean)
    clean = _replace_arrow_cmd(clean, "xrightarrow", r"\longrightarrow")
    clean = _replace_arrow_cmd(clean, "xleftarrow", r"\longleftarrow")
    clean = _replace_arrow_cmd(clean, "xleftrightarrow", r"\longleftrightarrow")
    clean = re.sub(
        r"\\text\{([^}]*)\}",
        lambda m: r"\mathrm{" + re.sub(r"\s+", r"\\ ", m.group(1)) + "}",
        clean,
    )
    if not (clean.startswith("$") and clean.endswith("$")):
        clean = f"${clean}$"
    return clean


def _tex_to_unicode_fallback(tex: str) -> str:
    txt = str(tex or "").strip().strip("$")
    txt = re.sub(r"\\(?:Bigg|Big|bigg|big)[lr]?(?![A-Za-z])", "", txt)
    txt = re.sub(r"\\(?:mathrm|mathbf|mathit|text)\{([^}]*)\}", r"\1", txt)
    txt = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1) / (\2)", txt)
    for src, dst in _TEX_UNICODE_FALLBACK:
        txt = re.sub(re.escape(src) + r"(?![A-Za-z])", dst, txt)
    txt = (
        txt.replace("{", "")
        .replace("}", "")
        .replace(r"\left", "")
        .replace(r"\right", "")
    )
    return re.sub(r"\s{2,}", " ", txt).strip() or " "


def _render_latex_qt_fallback(tex: str, *, font_size: int, color: str, dpi: int):
    from qtpy import QtCore, QtGui

    pretty = _tex_to_unicode_fallback(tex)
    px_size = max(14, int(round(font_size * (dpi / 72.0) * 0.72)))
    font = make_font(DARK_LECTURE_PALETTE.font_note, px_size, bold=False, italic=True)
    fm = QtGui.QFontMetricsF(font)
    w = max(24, int(math.ceil(fm.horizontalAdvance(pretty) + 28)))
    h = max(24, int(math.ceil(fm.height() + 20)))
    img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(img)
    painter.setRenderHint(QtGui.QPainter.TextAntialiasing)
    painter.setFont(font)
    painter.setPen(QtGui.QColor(color))
    painter.drawText(QtCore.QRectF(0, 0, w, h), QtCore.Qt.AlignCenter, pretty)
    painter.end()
    return img


def render_latex_qimage(
    tex: str,
    *,
    font_size: int = 26,
    color: str = DARK_LECTURE_PALETTE.text,
    dpi: int = 200,
):
    """Render a LaTeX mathtext string into a cached transparent ARGB ``QImage``.

    Imports ``matplotlib`` lazily and points ``MPLCONFIGDIR`` to a writable temp
    cache so lean installs and sandboxed runs remain clean and fast. Falls back
    gracefully to pure-Qt Unicode math typography if ``matplotlib`` is absent.
    """
    key = (str(tex), int(font_size), str(color), int(dpi))
    cached = _LATEX_CACHE.get(key)
    if cached is not None:
        return cached

    import io
    from qtpy import QtGui

    try:
        mpl_dir = Path(tempfile.gettempdir()) / "annolid_mpl_cache"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        img = _render_latex_qt_fallback(tex, font_size=font_size, color=color, dpi=dpi)
        _LATEX_CACHE[key] = img
        return img

    plt.rcParams["mathtext.fontset"] = "stix"
    clean_tex = _normalize_mathtext_for_mpl(tex)

    fig = plt.figure(figsize=(0.1, 0.1), dpi=dpi)
    fig.patch.set_alpha(0.0)
    fig.text(
        0.5, 0.5, clean_tex, color=color, fontsize=font_size, ha="center", va="center"
    )
    buf = io.BytesIO()
    try:
        fig.savefig(
            buf,
            format="png",
            dpi=dpi,
            transparent=True,
            bbox_inches="tight",
            pad_inches=0.05,
        )
    except Exception:
        plt.close(fig)
        img = _render_latex_qt_fallback(tex, font_size=font_size, color=color, dpi=dpi)
        _LATEX_CACHE[key] = img
        return img
    else:
        plt.close(fig)

    img = QtGui.QImage.fromData(buf.getvalue(), "PNG")
    if img.isNull():
        img = _render_latex_qt_fallback(tex, font_size=font_size, color=color, dpi=dpi)
    else:
        img = img.convertToFormat(QtGui.QImage.Format_ARGB32_Premultiplied)
    _LATEX_CACHE[key] = img
    return img


def draw_latex(
    p,
    x: float,
    y: float,
    tex: str,
    *,
    font_size: int = 24,
    color: str = DARK_LECTURE_PALETTE.text,
    dpi: int = 200,
    align: str = "center",
    alpha: float = 1.0,
    max_width: float | None = None,
    scale: float = 0.60,
):
    """Draw a cached publication-grade LaTeX equation centered/aligned at ``(x, y)``."""
    from qtpy import QtCore

    if alpha <= 0.01:
        return QtCore.QRectF(x, y, 0.0, 0.0)
    img = render_latex_qimage(tex, font_size=font_size, color=color, dpi=dpi)
    dw = float(img.width()) * float(scale)
    dh = float(img.height()) * float(scale)
    if max_width is not None and dw > float(max_width) and dw > 1e-3:
        ratio = float(max_width) / dw
        dw *= ratio
        dh *= ratio

    if align == "left":
        rx = float(x)
    elif align == "right":
        rx = float(x) - dw
    else:
        rx = float(x) - dw * 0.5
    ry = float(y) - dh * 0.5
    target = QtCore.QRectF(rx, ry, dw, dh)
    p.save()
    p.setOpacity(p.opacity() * clamp01(alpha))
    p.drawImage(target, img)
    p.restore()
    return target


def draw_latex_matrix(
    p,
    cx: float,
    cy: float,
    rows: Sequence[Sequence[str | tuple[str, str]]],
    *,
    font_size: int = 22,
    color: str = DARK_LECTURE_PALETTE.text,
    bracket_color: str = DARK_LECTURE_PALETTE.subtext,
    col_gap: float = 28.0,
    row_gap: float = 14.0,
    alpha: float = 1.0,
    scale: float = 0.58,
):
    """Draw a crisp 2D matrix with vector square brackets and LaTeX cells."""
    from qtpy import QtCore, QtGui

    if alpha <= 0.01 or not rows:
        return QtCore.QRectF(cx, cy, 0.0, 0.0)
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    imgs: list[list[tuple[Any, float, float]]] = []
    col_w = [0.0] * n_cols
    row_h = [0.0] * n_rows

    for r_i, row in enumerate(rows):
        row_imgs: list[tuple[Any, float, float]] = []
        for c_i, cell in enumerate(row):
            if isinstance(cell, tuple):
                c_tex, c_col = cell[0], cell[1]
            else:
                c_tex, c_col = str(cell), color
            im = render_latex_qimage(c_tex, font_size=font_size, color=c_col)
            w = float(im.width()) * scale
            h = float(im.height()) * scale
            row_imgs.append((im, w, h))
            col_w[c_i] = max(col_w[c_i], w)
            row_h[r_i] = max(row_h[r_i], h)
        imgs.append(row_imgs)

    inner_w = sum(col_w) + col_gap * max(0, n_cols - 1)
    inner_h = sum(row_h) + row_gap * max(0, n_rows - 1)
    pad_x, pad_y = 18.0, 10.0
    total_w = inner_w + pad_x * 2.0
    total_h = inner_h + pad_y * 2.0
    x0 = cx - total_w * 0.5
    y0 = cy - total_h * 0.5

    p.save()
    p.setOpacity(clamp01(alpha))
    # Crisp vector square brackets
    pen = QtGui.QPen(
        QtGui.QColor(bracket_color),
        2.8,
        QtCore.Qt.SolidLine,
        QtCore.Qt.RoundCap,
        QtCore.Qt.RoundJoin,
    )
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)
    hook = 11.0
    # Left bracket
    lp = QtGui.QPainterPath()
    lp.moveTo(x0 + hook, y0)
    lp.lineTo(x0, y0)
    lp.lineTo(x0, y0 + total_h)
    lp.lineTo(x0 + hook, y0 + total_h)
    p.drawPath(lp)
    # Right bracket
    rp = QtGui.QPainterPath()
    rp.moveTo(x0 + total_w - hook, y0)
    rp.lineTo(x0 + total_w, y0)
    rp.lineTo(x0 + total_w, y0 + total_h)
    rp.lineTo(x0 + total_w - hook, y0 + total_h)
    p.drawPath(rp)

    # Cells
    ry = y0 + pad_y
    for r_i, row_imgs in enumerate(imgs):
        rx = x0 + pad_x
        for c_i, (im, w, h) in enumerate(row_imgs):
            cell_x = rx + (col_w[c_i] - w) * 0.5
            cell_y = ry + (row_h[r_i] - h) * 0.5
            p.drawImage(QtCore.QRectF(cell_x, cell_y, w, h), im)
            rx += col_w[c_i] + col_gap
        ry += row_h[r_i] + row_gap
    p.restore()
    return QtCore.QRectF(x0, y0, total_w, total_h)


def ensure_offscreen_qt_app():
    """Create or return an offscreen ``QApplication`` safe for headless renders."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")
    from annolid.infrastructure.runtime import configure_qt_runtime

    configure_qt_runtime()
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(["annolid-explainer"])
    return app


def qcol(hex_str: str, alpha: float = 1.0):
    from qtpy import QtGui

    c = QtGui.QColor(hex_str)
    c.setAlphaF(clamp01(alpha))
    return c


def make_font(
    family: str,
    size: int,
    *,
    bold: bool = False,
    italic: bool = False,
):
    from qtpy import QtGui

    f = QtGui.QFont(family)
    f.setPixelSize(int(size))
    f.setBold(bool(bold))
    f.setItalic(bool(italic))
    return f


def compute_iou(r1, r2):
    """Compute IoU and intersected ``QRectF`` for two ``QRectF`` bounding boxes."""
    inter = r1.intersected(r2)
    ia = max(0.0, float(inter.width())) * max(0.0, float(inter.height()))
    a1 = max(0.0, float(r1.width())) * max(0.0, float(r1.height()))
    a2 = max(0.0, float(r2.width())) * max(0.0, float(r2.height()))
    ua = a1 + a2 - ia
    return (ia / ua if ua > 1e-6 else 0.0), inter


def draw_board_background(
    p,
    *,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Blit a cached 1080p dark lecture board with subtle studio glow and dot grid."""
    from qtpy import QtCore, QtGui

    key = (int(width), int(height), palette.name)
    cached = _BG_CACHE.get(key)
    if cached is None:
        bg = QtGui.QImage(width, height, QtGui.QImage.Format_RGB888)
        bp = QtGui.QPainter(bg)
        bp.setRenderHint(QtGui.QPainter.Antialiasing)
        grad = QtGui.QLinearGradient(0, 0, width * 0.35, height)
        grad.setColorAt(0.0, QtGui.QColor(palette.bg_top))
        grad.setColorAt(0.55, QtGui.QColor(palette.bg_mid))
        grad.setColorAt(1.0, QtGui.QColor(palette.bg_bot))
        bp.fillRect(0, 0, width, height, grad)

        rad = QtGui.QRadialGradient(width * 0.5, height * 0.25, width * 0.65)
        rad.setColorAt(0.0, qcol(palette.cyan, 0.07))
        rad.setColorAt(0.6, qcol(palette.violet, 0.03))
        rad.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
        bp.fillRect(0, 0, width, height, rad)

        bp.setPen(QtCore.Qt.NoPen)
        bp.setBrush(QtGui.QColor(148, 163, 184, 18))
        for gx in range(40, width, 48):
            for gy in range(96, height - 30, 48):
                bp.drawEllipse(QtCore.QPointF(gx, gy), 1.2, 1.2)
        bp.end()
        _BG_CACHE[key] = bg
        cached = bg
    p.drawImage(0, 0, cached)


def draw_top_ribbon(
    p,
    scenes_meta: Sequence[Mapping[str, Any]],
    active_idx: int,
    global_progress: float,
    *,
    brand_label: str = "EXPLAINER · STEP BY STEP",
    width: int = CANVAS_W,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Draw persistent top chapter stepper bar with overall lecture progress line."""
    from qtpy import QtCore, QtGui

    p.save()
    p.fillRect(0, 0, width, 74, QtGui.QColor(11, 18, 33, 224))
    p.setPen(QtGui.QPen(QtGui.QColor(148, 163, 184, 34), 1))
    p.drawLine(0, 74, width, 74)

    prog_w = int(round(width * clamp01(global_progress)))
    if prog_w > 0:
        pg = QtGui.QLinearGradient(0, 0, width, 0)
        pg.setColorAt(0.0, QtGui.QColor(palette.cyan))
        pg.setColorAt(0.5, QtGui.QColor(palette.teal))
        pg.setColorAt(1.0, QtGui.QColor(palette.amber))
        p.fillRect(0, 72, prog_w, 3, pg)

    brand_rect = QtCore.QRectF(48, 17, 250, 40)
    p.setPen(QtGui.QPen(qcol(palette.cyan, 0.55), 1.4))
    p.setBrush(qcol(palette.cyan, 0.12))
    p.drawRoundedRect(brand_rect, 20, 20)
    p.setFont(make_font(palette.font_ui, 15, bold=True))
    p.setPen(QtGui.QColor(palette.text))
    p.drawText(brand_rect, QtCore.Qt.AlignCenter, brand_label)

    n = max(1, len(scenes_meta))
    tab_x0 = 330
    avail_w = width - tab_x0 - 48
    gap = 10
    tab_w = (avail_w - gap * (n - 1)) / n

    for idx, sm in enumerate(scenes_meta):
        tx = tab_x0 + idx * (tab_w + gap)
        rect = QtCore.QRectF(tx, 19, tab_w, 36)
        is_active = idx == active_idx
        is_done = idx < active_idx
        if is_active:
            p.setBrush(qcol(palette.cyan, 0.22))
            p.setPen(QtGui.QPen(qcol(palette.cyan, 0.90), 1.6))
            txt_col = QtGui.QColor(palette.text)
        elif is_done:
            p.setBrush(qcol(palette.green, 0.12))
            p.setPen(QtGui.QPen(qcol(palette.green, 0.45), 1.1))
            txt_col = qcol(palette.green, 0.92)
        else:
            p.setBrush(QtGui.QColor(30, 41, 59, 95))
            p.setPen(QtGui.QPen(QtGui.QColor(100, 116, 139, 55), 1.0))
            txt_col = qcol(palette.muted, 0.85)
        p.drawRoundedRect(rect, 18, 18)
        p.setFont(make_font(palette.font_ui, 14, bold=is_active))
        p.setPen(txt_col)
        short_lbl = str(sm.get("short_tab") or sm.get("id") or f"{idx + 1}")
        label = f"✓ {short_lbl}" if is_done else short_lbl
        p.drawText(rect, QtCore.Qt.AlignCenter, label)
    p.restore()


def draw_scene_header(
    p,
    eyebrow: str,
    title: str,
    accent: str | None = None,
    *,
    alpha: float = 1.0,
    max_width: float = 1768.0,
    title_size: int = 38,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    from qtpy import QtCore, QtGui

    acc = accent or palette.cyan
    mw = max(320.0, float(max_width))
    p.save()
    p.setOpacity(p.opacity() * clamp01(alpha))
    p.setFont(make_font(palette.font_ui, 16, bold=True))
    p.setPen(QtGui.QColor(acc))
    p.drawText(
        QtCore.QRectF(76, 94, mw, 26),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        eyebrow.upper(),
    )
    # Auto-fit title font cleanly if constrained by a top-right story cameo!
    tsize = int(title_size)
    tfont = make_font(palette.font_ui, tsize, bold=True)
    fm = QtGui.QFontMetricsF(tfont)
    while tsize > 24 and fm.horizontalAdvance(title) > mw:
        tsize -= 2
        tfont = make_font(palette.font_ui, tsize, bold=True)
        fm = QtGui.QFontMetricsF(tfont)
    p.setFont(tfont)
    p.setPen(QtGui.QColor(palette.text))
    p.drawText(
        QtCore.QRectF(76, 122, mw, 54),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        title,
    )
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol(acc, 0.85))
    p.drawRoundedRect(QtCore.QRectF(76, 182, 88, 4), 2, 2)
    p.restore()


def draw_card(
    p,
    rect,
    *,
    fill: str | None = None,
    fill_alpha: float = 0.92,
    border: str | None = None,
    border_alpha: float = 0.85,
    border_w: float = 1.6,
    radius: float = 18.0,
    glow: str | None = None,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    from qtpy import QtCore, QtGui

    p.save()
    if glow:
        for i, a in [(8, 0.08), (4, 0.14)]:
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(qcol(glow, a))
            p.drawRoundedRect(
                rect.adjusted(-i, -i, i, i), radius + i * 0.5, radius + i * 0.5
            )
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(QtGui.QColor(2, 6, 16, 110))
    p.drawRoundedRect(rect.translated(0, 6), radius, radius)

    p.setBrush(qcol(fill or palette.panel, fill_alpha))
    p.setPen(QtGui.QPen(qcol(border or palette.border, border_alpha), border_w))
    p.drawRoundedRect(rect, radius, radius)
    p.restore()


def draw_pill(
    p,
    cx: float,
    cy: float,
    text: str,
    *,
    bg: str | None = None,
    bg_alpha: float = 0.22,
    border: str | None = None,
    fg: str | None = None,
    font_size: int = 18,
    pad_x: float = 18.0,
    pad_y: float = 8.0,
    bold: bool = True,
    align_left: bool = False,
    align_right: bool = False,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
):
    from qtpy import QtCore, QtGui

    p.save()
    font = make_font(palette.font_ui, font_size, bold=bold)
    p.setFont(font)
    fm = QtGui.QFontMetricsF(font)
    tw = fm.horizontalAdvance(text)
    th = fm.height()
    w = tw + pad_x * 2.0
    h = th + pad_y * 2.0
    if align_left:
        x = cx
    elif align_right:
        x = cx - w
    else:
        x = cx - w * 0.5
    y = cy - h * 0.5
    rect = QtCore.QRectF(x, y, w, h)
    p.setBrush(qcol(bg or palette.cyan, bg_alpha))
    p.setPen(QtGui.QPen(qcol(border or palette.cyan, 0.90), 1.6))
    p.drawRoundedRect(rect, h * 0.5, h * 0.5)
    p.setPen(QtGui.QColor(fg or palette.text))
    p.drawText(rect, QtCore.Qt.AlignCenter, text)
    p.restore()
    return rect


def draw_fraction(
    p,
    cx: float,
    cy: float,
    num: str,
    den: str,
    *,
    font_size: int = 24,
    num_color: str | None = None,
    den_color: str | None = None,
    bar_color: str | None = None,
    family: str | None = None,
    bold: bool = True,
    min_bar_w: float = 90.0,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> float:
    from qtpy import QtCore, QtGui

    p.save()
    f = make_font(family or palette.font_ui, font_size, bold=bold)
    p.setFont(f)
    fm = QtGui.QFontMetricsF(f)
    nw = fm.horizontalAdvance(num)
    dw = fm.horizontalAdvance(den)
    bar_w = max(min_bar_w, max(nw, dw) + 24.0)
    h = fm.height()

    p.setPen(QtGui.QColor(num_color or palette.text))
    p.drawText(
        QtCore.QRectF(cx - bar_w * 0.5, cy - h - 7, bar_w, h),
        QtCore.Qt.AlignCenter,
        num,
    )
    p.setPen(
        QtGui.QPen(
            QtGui.QColor(bar_color or palette.subtext),
            2.4,
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
        )
    )
    p.drawLine(
        QtCore.QPointF(cx - bar_w * 0.5, cy),
        QtCore.QPointF(cx + bar_w * 0.5, cy),
    )
    p.setPen(QtGui.QColor(den_color or palette.subtext))
    p.drawText(
        QtCore.QRectF(cx - bar_w * 0.5, cy + 7, bar_w, h),
        QtCore.Qt.AlignCenter,
        den,
    )
    p.restore()
    return bar_w


def draw_hand_underline(
    p,
    x0: float,
    x1: float,
    y: float,
    progress: float,
    color: str = DARK_LECTURE_PALETTE.amber,
    width: float = 4.5,
) -> None:
    from qtpy import QtCore, QtGui

    u = clamp01(progress)
    if u <= 0.001:
        return
    p.save()
    path = QtGui.QPainterPath()
    steps = 36
    n = max(2, int(round(steps * u)))
    for i in range(n + 1):
        s = min(u, i / steps)
        px = x0 + (x1 - x0) * s
        py = y + math.sin(s * math.pi) * (-4.0) + math.sin(s * math.pi * 2.3) * 1.4
        if i == 0:
            path.moveTo(px, py)
        else:
            path.lineTo(px, py)
    p.setPen(
        QtGui.QPen(qcol(color, 0.92), width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)
    p.restore()


def draw_hand_oval(
    p,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    progress: float,
    color: str = DARK_LECTURE_PALETTE.amber,
    width: float = 3.8,
) -> None:
    from qtpy import QtCore, QtGui

    u = clamp01(progress)
    if u <= 0.001:
        return
    p.save()
    path = QtGui.QPainterPath()
    steps = 64
    total_ang = 2.08 * math.pi * u
    for i in range(steps + 1):
        ang = -0.35 + total_ang * (i / steps)
        wobble = 1.0 + 0.035 * math.sin(ang * 2.0 + 0.7)
        px = cx + rx * wobble * math.cos(ang)
        py = cy + ry * wobble * math.sin(ang)
        if i == 0:
            path.moveTo(px, py)
        else:
            path.lineTo(px, py)
    p.setPen(
        QtGui.QPen(qcol(color, 0.92), width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)
    p.restore()


def draw_arrow(
    p,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = DARK_LECTURE_PALETTE.amber,
    width: float = 3.0,
    head: float = 12.0,
    progress: float = 1.0,
) -> None:
    from qtpy import QtCore, QtGui

    u = clamp01(progress)
    if u <= 0.01:
        return
    xe = x0 + (x1 - x0) * u
    ye = y0 + (y1 - y0) * u
    p.save()
    p.setPen(
        QtGui.QPen(qcol(color, 0.92), width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(xe, ye))
    if u > 0.75:
        ang = math.atan2(y1 - y0, x1 - x0)
        p1 = QtCore.QPointF(
            xe - head * math.cos(ang - 0.45), ye - head * math.sin(ang - 0.45)
        )
        p2 = QtCore.QPointF(
            xe - head * math.cos(ang + 0.45), ye - head * math.sin(ang + 0.45)
        )
        p.drawLine(QtCore.QPointF(xe, ye), p1)
        p.drawLine(QtCore.QPointF(xe, ye), p2)
    p.restore()


def draw_bbox(
    p,
    rect,
    color: str,
    *,
    dashed: bool = False,
    width: float = 3.2,
    fill_alpha: float = 0.08,
    label: str = "",
    label_pos: str = "top",
    alpha: float = 1.0,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    from qtpy import QtCore, QtGui

    if alpha <= 0.01:
        return
    p.save()
    p.setOpacity(clamp01(alpha))
    p.setBrush(qcol(color, fill_alpha))
    pen = QtGui.QPen(QtGui.QColor(color), width)
    if dashed:
        pen.setStyle(QtCore.Qt.DashLine)
        pen.setDashPattern([7, 5])
    p.setPen(pen)
    p.drawRoundedRect(rect, 6, 6)

    if label:
        font = make_font(palette.font_ui, 15, bold=True)
        p.setFont(font)
        fm = QtGui.QFontMetricsF(font)
        lw = fm.horizontalAdvance(label) + 18
        lh = fm.height() + 8
        lx = rect.left()
        ly = (rect.top() - lh - 4) if label_pos == "top" else (rect.bottom() + 4)
        lrect = QtCore.QRectF(lx, ly, lw, lh)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(color))
        p.drawRoundedRect(lrect, 6, 6)
        p.setPen(QtGui.QColor("#07101D"))
        p.drawText(lrect, QtCore.Qt.AlignCenter, label)
    p.restore()


def draw_pr_axes(
    p,
    plot_rect,
    *,
    title: str = "Precision–Recall Curve",
    x_label: str = "Recall  (TP / Total GT)",
    y_label: str = "Precision  (TP / Predicted)",
    compact: bool = False,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> tuple[Callable[[float], float], Callable[[float], float]]:
    """Draw clean normalized [0, 1] x [0, 1] coordinate axes and return (to_x, to_y)."""
    from qtpy import QtCore, QtGui

    x0 = float(plot_rect.x())
    y0 = float(plot_rect.y())
    w = float(plot_rect.width())
    h = float(plot_rect.height())
    x1, y1 = x0 + w, y0 + h

    def to_x(val: float) -> float:
        return x0 + clamp01(val) * w

    def to_y(val: float) -> float:
        return y1 - clamp01(val) * h

    p.save()
    ticks = [0.0, 0.25, 0.50, 0.75, 1.00] if not compact else [0.0, 0.5, 1.0]
    p.setFont(make_font(palette.font_mono, 13 if compact else 15))
    for tv in ticks:
        gx = to_x(tv)
        gy = to_y(tv)
        p.setPen(QtGui.QPen(QtGui.QColor(148, 163, 184, 34 if tv > 0 else 80), 1.0))
        p.drawLine(QtCore.QPointF(gx, y0), QtCore.QPointF(gx, y1))
        p.drawLine(QtCore.QPointF(x0, gy), QtCore.QPointF(x1, gy))

        p.setPen(QtGui.QColor(palette.muted))
        lbl = f"{tv:.2f}" if not compact else f"{tv:.1f}"
        p.drawText(QtCore.QRectF(gx - 28, y1 + 8, 56, 22), QtCore.Qt.AlignCenter, lbl)
        p.drawText(
            QtCore.QRectF(x0 - 58, gy - 11, 50, 22),
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
            lbl,
        )

    p.setPen(QtGui.QPen(QtGui.QColor(palette.subtext), 2.0))
    p.drawLine(QtCore.QPointF(x0, y1), QtCore.QPointF(x1 + 6, y1))
    p.drawLine(QtCore.QPointF(x0, y1), QtCore.QPointF(x0, y0 - 6))

    if not compact:
        p.setFont(make_font(palette.font_ui, 18, bold=True))
        p.setPen(QtGui.QColor(palette.violet))
        p.drawText(QtCore.QRectF(x0, y1 + 36, w, 26), QtCore.Qt.AlignCenter, x_label)

        p.save()
        p.translate(x0 - 68, y0 + h * 0.5)
        p.rotate(-90)
        p.setPen(QtGui.QColor(palette.cyan))
        p.drawText(QtCore.QRectF(-160, -14, 320, 28), QtCore.Qt.AlignCenter, y_label)
        p.restore()

    if title:
        p.setFont(make_font(palette.font_ui, 19 if compact else 22, bold=True))
        p.setPen(QtGui.QColor(palette.text))
        p.drawText(
            QtCore.QRectF(x0, y0 - (44 if compact else 68), w, 32),
            QtCore.Qt.AlignCenter,
            title,
        )

    p.restore()
    return to_x, to_y


# ---------------------------------------------------------------------------
# End-to-end two-pass FFmpeg composer, publish bundle, and verification
# ---------------------------------------------------------------------------
SceneRenderFn = Callable[[Any, float, Mapping[str, Mapping[str, Any]]], None]
ThumbnailRenderFn = Callable[[Any, Sequence[Mapping[str, Any]]], None]


def _qimage_to_rgb_bytes(img, width: int, height: int) -> bytes:
    import numpy as np

    bpl = img.bytesPerLine()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=height * bpl).reshape((height, bpl))
    return arr[:, : width * 3].tobytes()


def format_explainer_x_post(
    *,
    title: str,
    duration_s: float = 0.0,
    chapter_lines: Sequence[str] = (),
    description_summary: str = "",
    key_takeaways: Sequence[str] = (),
    x_hashtags: Sequence[str] = (),
) -> str:
    """Format ready-to-share X / Twitter post options for an explainer or cinema video."""
    dur_val = max(0.0, float(duration_s))
    if dur_val >= 90.0:
        dur_label = f"{dur_val / 60.0:.1f}-min"
    elif dur_val > 0.0:
        dur_label = f"{int(round(dur_val))}-sec"
    else:
        dur_label = "step-by-step"

    normalized_tags: list[str] = []
    for raw in x_hashtags:
        cleaned = str(raw or "").strip()
        if not cleaned:
            continue
        if not cleaned.startswith("#"):
            cleaned = f"#{cleaned.lstrip('#')}"
        if cleaned not in normalized_tags:
            normalized_tags.append(cleaned)
    if not normalized_tags:
        normalized_tags = ["#Annolid", "#MachineLearning", "#OpenSource"]

    bullets = [str(item).strip() for item in key_takeaways if str(item or "").strip()][
        :4
    ]
    if not bullets:
        bullets = [
            re.sub(r"^\d{1,2}:\d{2}(?::\d{2})?\s+", "", str(ln)).strip()
            for ln in chapter_lines[:4]
            if str(ln or "").strip()
        ]

    summary_clean = description_summary.strip() or (
        f"Visual step-by-step walkthrough of {title}."
    )

    lines = [
        "X / Twitter Post Options",
        "========================",
        "",
        "Option 1 (Launch Post):",
        f"{title} — {dur_label} visual walkthrough:",
        "",
    ]
    if bullets:
        lines.extend(f"{idx}. {item}" for idx, item in enumerate(bullets, start=1))
        lines.append("")
    lines.append(" ".join(normalized_tags))
    lines.extend(
        [
            "",
            "Option 2 (Short Thread Opener):",
            summary_clean,
        ]
    )
    if chapter_lines:
        lines.extend(["", "Chapters:"])
        lines.extend(f"• {ln}" for ln in chapter_lines[:6])
    lines.extend(["", " ".join(normalized_tags)])
    return "\n".join(lines) + "\n"


def write_explainer_publish_bundle(
    *,
    out_dir: Path,
    title: str,
    timeline: Mapping[str, Any],
    output_filename: str,
    description_summary: str = "",
    key_takeaways: Sequence[str] = (),
    reproduce_commands: Sequence[str] = (),
    x_hashtags: Sequence[str] = (),
    x_post_text: str = "",
) -> ExplainerPublishBundle:
    """Write ``youtube_description.txt`` (with ``MM:SS`` chapters), ``x_post.txt``, and ``README.txt``."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    scenes = list(timeline.get("scenes") or [])
    chapter_lines = [
        f"{format_chapter_timestamp(float(sc.get('start_s', 0.0)))} {sc.get('chapter_title', sc.get('id', ''))}"
        for sc in scenes
    ]

    yt_parts = [title, ""]
    if description_summary:
        yt_parts.extend([description_summary.strip(), ""])
    yt_parts.append("Chapters:")
    yt_parts.extend(chapter_lines)
    if key_takeaways:
        yt_parts.extend(["", "Key Takeaways:"])
        yt_parts.extend(f"- {item}" for item in key_takeaways)
    yt_path = out_root / "youtube_description.txt"
    atomic_write_text(yt_path, "\n".join(yt_parts) + "\n")

    dur_s = float(timeline.get("total_duration_s") or 0.0)
    x_body = (
        x_post_text.rstrip() + "\n"
        if str(x_post_text or "").strip()
        else format_explainer_x_post(
            title=title,
            duration_s=dur_s,
            chapter_lines=chapter_lines,
            description_summary=description_summary,
            key_takeaways=key_takeaways,
            x_hashtags=x_hashtags,
        )
    )
    x_post_path = out_root / "x_post.txt"
    atomic_write_text(x_post_path, x_body)

    voice_desc = str(timeline.get("voice_description") or "Annolid default voice")
    readme_lines = [
        f"{title} ({CANVAS_W}x{CANVAS_H} @ {DEFAULT_FPS} FPS)",
        "",
        f"Voiceover : {voice_desc}",
        f"Duration  : {dur_s:.1f}s",
    ]
    if reproduce_commands:
        readme_lines.extend(["", "Reproduce:"])
        readme_lines.extend(f"  {cmd}" for cmd in reproduce_commands)
    readme_lines.extend(
        [
            "",
            "Outputs:",
            f"  - {output_filename} (H.264 1080p30 + AAC stereo loudnorm + soft mov_text captions)",
            "  - thumbnail.jpg (1280x720)",
            "  - captions.srt",
            "  - qa_stills/scene_*.jpg",
            "  - voiceover/timeline.json + voiceover/master_audio.wav",
            "  - youtube_description.txt & x_post.txt",
        ]
    )
    readme_path = out_root / "README.txt"
    atomic_write_text(readme_path, "\n".join(readme_lines) + "\n")
    return ExplainerPublishBundle(yt_path, x_post_path, readme_path)


def _write_explainer_qa_and_thumbnail(
    out_root: Path,
    t_scenes: Sequence[Mapping[str, Any]],
    total_s: float,
    render_scene_frame: Callable[[int, float, float], Any],
    *,
    palette: ExplainerPalette,
    qa_frac: float,
    qa_per_beat: bool,
    qa_beat_frac: float,
    thumbnail_renderer: ThumbnailRenderFn | None,
) -> tuple[list[Path], list[Path], list[Path], Path | None]:
    """Render per-scene QA stills, optional per-beat contact sheets, and 1280x720 thumbnail."""
    from qtpy import QtCore, QtGui

    qa_dir = out_root / "qa_stills"
    qa_dir.mkdir(parents=True, exist_ok=True)
    qa_paths: list[Path] = []
    beat_qa_paths: list[Path] = []
    contact_sheets: list[Path] = []
    beats_qa_dir = qa_dir / "beats"
    if qa_per_beat:
        beats_qa_dir.mkdir(parents=True, exist_ok=True)

    for idx, sc in enumerate(t_scenes):
        safe_sc_id = _safe_filename_component(str(sc["id"]), f"scene_{idx + 1:02d}")
        t_qa = float(sc["duration_s"]) * clamp01(qa_frac)
        gprog = (float(sc["start_s"]) + t_qa) / max(total_s, 1e-3)
        img = render_scene_frame(idx, t_qa, gprog)
        qa_path = qa_dir / f"scene_{idx + 1:02d}_{safe_sc_id}.jpg"
        img.save(str(qa_path), "JPG", 92)
        qa_paths.append(qa_path)

        if qa_per_beat and sc.get("beats"):
            beat_imgs: list[tuple[str, Any]] = []
            for b_idx, beat in enumerate(sc["beats"]):
                safe_beat_id = _safe_filename_component(
                    str(beat["id"]), f"b{b_idx + 1}"
                )
                t_beat = float(beat["local_start_s"]) + float(
                    beat["duration_s"]
                ) * clamp01(qa_beat_frac)
                bgprog = (float(sc["start_s"]) + t_beat) / max(total_s, 1e-3)
                b_img = render_scene_frame(idx, t_beat, bgprog)
                b_path = (
                    beats_qa_dir
                    / f"scene_{idx + 1:02d}_{safe_sc_id}_{safe_beat_id}.jpg"
                )
                b_img.save(str(b_path), "JPG", 90)
                beat_qa_paths.append(b_path)
                beat_imgs.append((str(beat["id"]), b_img))

            cols = 2 if len(beat_imgs) > 1 else 1
            rows = int(math.ceil(len(beat_imgs) / float(cols)))
            tile_w, tile_h = 920, 518
            pad = 24
            sheet_w = cols * tile_w + (cols + 1) * pad
            sheet_h = rows * tile_h + (rows + 1) * pad + 44
            sheet = QtGui.QImage(sheet_w, sheet_h, QtGui.QImage.Format_RGB888)
            sheet.fill(QtGui.QColor(palette.bg_top))
            sp = QtGui.QPainter(sheet)
            try:
                sp.setRenderHints(
                    QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform
                )
                sp.setFont(make_font(palette.font_ui, 20, bold=True))
                sp.setPen(QtGui.QColor(palette.text))
                sp.drawText(
                    QtCore.QRectF(pad, 10, sheet_w - 2 * pad, 30),
                    QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                    f"Scene {idx + 1:02d} · {sc.get('chapter_title', sc['id'])} ({len(beat_imgs)} beats)",
                )
                for b_pos, (bid, b_img) in enumerate(beat_imgs):
                    r_i, c_i = divmod(b_pos, cols)
                    tx = pad + c_i * (tile_w + pad)
                    ty = 48 + pad + r_i * (tile_h + pad)
                    sp.drawImage(
                        QtCore.QRectF(tx, ty, tile_w, tile_h),
                        b_img,
                    )
                    sp.setPen(QtGui.QPen(qcol(palette.cyan, 0.85), 2.0))
                    sp.setBrush(QtCore.Qt.NoBrush)
                    sp.drawRect(QtCore.QRectF(tx, ty, tile_w, tile_h))
                    draw_pill(
                        sp,
                        tx + tile_w - 14.0,
                        ty + 22.0,
                        f"BEAT {bid}",
                        bg=palette.cyan,
                        bg_alpha=0.92,
                        border=palette.cyan,
                        fg="#07101D",
                        font_size=13,
                        pad_x=10.0,
                        pad_y=3.0,
                        align_right=True,
                        palette=palette,
                    )
            finally:
                sp.end()
            sheet_path = qa_dir / f"contact_sheet_{idx + 1:02d}_{safe_sc_id}.jpg"
            sheet.save(str(sheet_path), "JPG", 90)
            contact_sheets.append(sheet_path)

    thumb_path: Path | None = None
    if thumbnail_renderer is not None:
        t_img = QtGui.QImage(CANVAS_W, CANVAS_H, QtGui.QImage.Format_RGB888)
        tp = QtGui.QPainter(t_img)
        try:
            tp.setRenderHints(
                QtGui.QPainter.Antialiasing
                | QtGui.QPainter.TextAntialiasing
                | QtGui.QPainter.SmoothPixmapTransform
            )
            draw_board_background(tp, palette=palette)
            thumbnail_renderer(tp, t_scenes)
        finally:
            tp.end()
        thumb_path = out_root / "thumbnail.jpg"
        t_img.scaled(
            1280,
            720,
            QtCore.Qt.IgnoreAspectRatio,
            QtCore.Qt.SmoothTransformation,
        ).save(str(thumb_path), "JPG", 93)
    elif qa_paths:
        thumb_path = out_root / "thumbnail.jpg"
        QtGui.QImage(str(qa_paths[0])).scaled(
            1280,
            720,
            QtCore.Qt.IgnoreAspectRatio,
            QtCore.Qt.SmoothTransformation,
        ).save(str(thumb_path), "JPG", 93)

    return qa_paths, beat_qa_paths, contact_sheets, thumb_path


def render_explainer_video(
    scenes: Sequence[ExplainerSceneSpec | Mapping[str, Any]],
    scene_renderers: Mapping[str, SceneRenderFn],
    out_dir: str | Path,
    *,
    title: str,
    output_filename: str,
    brand_label: str = "EXPLAINER · STEP BY STEP",
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
    thumbnail_renderer: ThumbnailRenderFn | None = None,
    description_summary: str = "",
    key_takeaways: Sequence[str] = (),
    reproduce_commands: Sequence[str] = (),
    x_hashtags: Sequence[str] = (),
    x_post_text: str = "",
    qa_only: bool = False,
    qa_frac: float = 0.94,
    qa_per_beat: bool = False,
    qa_beat_frac: float = 0.85,
    reuse_voiceover: bool = False,
    incremental_cache: bool = False,
    silent: bool = False,
    voice_settings: Mapping[str, Any] | None = None,
    profile: str | None = None,
    engine: str | None = None,
    voice: str | None = None,
    prompt_path: str | None = None,
    speed: float | None = None,
    lang: str | None = None,
    normalize_acronyms: bool = True,
    extra_pronunciations: Mapping[str, str] | None = None,
    add_chimes: bool = True,
    fps: int = DEFAULT_FPS,
    crf: int = 18,
    preset: str = "medium",
    xfade_s: float = DEFAULT_XFADE_S,
    target_lufs: float | None = -16.0,
    verify: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> ExplainerVideoResult:
    """End-to-end beat-synced explainer video render inheriting Annolid voice defaults."""
    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_output_filename(output_filename)
    out_mp4 = out_root / safe_name

    scene_specs = _coerce_scene_specs(scenes)
    missing_renderers = [sc.id for sc in scene_specs if sc.id not in scene_renderers]
    if missing_renderers:
        raise ValueError(
            f"Missing scene renderer(s) for scene id(s): {', '.join(missing_renderers)}"
        )

    narration = synthesize_beat_narration(
        scene_specs,
        out_root,
        reuse_existing=reuse_voiceover,
        incremental_cache=incremental_cache,
        silent=silent,
        settings=voice_settings,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
        normalize_acronyms=normalize_acronyms,
        extra_pronunciations=extra_pronunciations,
        add_chimes=add_chimes,
    )

    ensure_offscreen_qt_app()
    from qtpy import QtGui

    timeline = narration.timeline
    t_scenes: list[dict[str, Any]] = list(timeline["scenes"])
    total_s = float(timeline["total_duration_s"])

    def _render_scene_frame(scene_idx: int, t_local: float, global_progress: float):
        img = QtGui.QImage(CANVAS_W, CANVAS_H, QtGui.QImage.Format_RGB888)
        painter = QtGui.QPainter(img)
        try:
            painter.setRenderHints(
                QtGui.QPainter.Antialiasing
                | QtGui.QPainter.TextAntialiasing
                | QtGui.QPainter.SmoothPixmapTransform
            )
            draw_board_background(painter, palette=palette)
            draw_top_ribbon(
                painter,
                t_scenes,
                scene_idx,
                global_progress,
                brand_label=brand_label,
                palette=palette,
            )
            sc = t_scenes[scene_idx]
            beats_map = {b["id"]: b for b in sc["beats"]}
            scene_renderers[sc["id"]](painter, t_local, beats_map)
        finally:
            painter.end()
        return img

    # 1 & 2. Per-scene QA stills, optional per-beat contact sheets, and 1280x720 thumbnail
    qa_paths, beat_qa_paths, contact_sheets, thumb_path = (
        _write_explainer_qa_and_thumbnail(
            out_root,
            t_scenes,
            total_s,
            _render_scene_frame,
            palette=palette,
            qa_frac=qa_frac,
            qa_per_beat=qa_per_beat,
            qa_beat_frac=qa_beat_frac,
            thumbnail_renderer=thumbnail_renderer,
        )
    )

    # 3. Publish metadata bundle (youtube_description.txt, x_post.txt, README.txt)
    pub = write_explainer_publish_bundle(
        out_dir=out_root,
        title=title,
        timeline=timeline,
        output_filename=safe_name,
        description_summary=description_summary,
        key_takeaways=key_takeaways,
        reproduce_commands=reproduce_commands,
        x_hashtags=x_hashtags,
        x_post_text=x_post_text,
    )

    if qa_only:
        return ExplainerVideoResult(
            output_dir=out_root,
            video_path=None,
            thumbnail_path=thumb_path,
            captions_path=narration.captions_path,
            timeline_path=narration.timeline_path,
            master_audio_path=narration.master_audio_path,
            qa_stills=qa_paths,
            voice_description=narration.voice_description,
            duration_s=total_s,
            youtube_description_path=pub.youtube_description_path,
            x_post_path=pub.x_post_path,
            readme_path=pub.readme_path,
            verification=None,
            beat_qa_stills=beat_qa_paths,
            contact_sheets=contact_sheets,
        )

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH; cannot encode MP4.")

    # Pass 1: Raw RGB24 frames + master WAV only (avoids FFmpeg rawvideo+mov_text -shortest EOF hangs)
    total_frames = max(1, int(math.ceil(total_s * fps)))
    tmp_mp4 = out_root / f".{out_mp4.stem}.pass1.part.mp4"
    pass1_cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{CANVAS_W}x{CANVAS_H}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-i",
        str(narration.master_audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        str(preset),
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-shortest",
        str(tmp_mp4),
    ]

    t0 = time.time()
    bg_rgb = QtGui.QColor(palette.bg_top)
    with tempfile.TemporaryFile(mode="w+b") as stderr_file:
        proc = subprocess.Popen(
            pass1_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
        )
        assert proc.stdin is not None
        sc_idx = 0
        cached_prev_idx = -1
        cached_prev_img = None
        try:
            for f_idx in range(total_frames):
                t_glob = f_idx / float(fps)
                while sc_idx + 1 < len(t_scenes) and t_glob >= float(
                    t_scenes[sc_idx]["end_s"]
                ):
                    sc_idx += 1

                sc = t_scenes[sc_idx]
                t_loc = t_glob - float(sc["start_s"])
                gprog = t_glob / max(total_s, 1e-3)
                img = _render_scene_frame(sc_idx, t_loc, gprog)

                if sc_idx > 0 and xfade_s > 0.0 and t_loc < xfade_s:
                    if cached_prev_idx != sc_idx - 1 or cached_prev_img is None:
                        prev_sc = t_scenes[sc_idx - 1]
                        prev_gprog = float(prev_sc["end_s"]) / max(total_s, 1e-3)
                        cached_prev_img = _render_scene_frame(
                            sc_idx - 1, float(prev_sc["duration_s"]), prev_gprog
                        )
                        cached_prev_idx = sc_idx - 1
                    alpha = ease_in_out(t_loc / xfade_s)
                    blended = QtGui.QImage(cached_prev_img)
                    bp = QtGui.QPainter(blended)
                    bp.setOpacity(alpha)
                    bp.drawImage(0, 0, img)
                    bp.end()
                    img = blended

                if t_glob < 0.45:
                    a = 1.0 - ease_out(t_glob / 0.45)
                    fp = QtGui.QPainter(img)
                    fp.fillRect(
                        0,
                        0,
                        CANVAS_W,
                        CANVAS_H,
                        QtGui.QColor(
                            bg_rgb.red(),
                            bg_rgb.green(),
                            bg_rgb.blue(),
                            int(round(255 * a)),
                        ),
                    )
                    fp.end()
                elif total_s - t_glob < 0.70:
                    a = ease_in_out(1.0 - max(0.0, total_s - t_glob) / 0.70)
                    fp = QtGui.QPainter(img)
                    fp.fillRect(
                        0,
                        0,
                        CANVAS_W,
                        CANVAS_H,
                        QtGui.QColor(
                            bg_rgb.red(),
                            bg_rgb.green(),
                            bg_rgb.blue(),
                            int(round(255 * a)),
                        ),
                    )
                    fp.end()

                proc.stdin.write(_qimage_to_rgb_bytes(img, CANVAS_W, CANVAS_H))
                if progress_callback and (
                    (f_idx + 1) % (fps * 30) == 0 or f_idx + 1 == total_frames
                ):
                    progress_callback(
                        f"Encoded {f_idx + 1}/{total_frames} frames "
                        f"({100.0 * (f_idx + 1) / total_frames:.1f}%) in {time.time() - t0:.1f}s"
                    )
        finally:
            proc.stdin.close()
            rc = proc.wait()
        if rc != 0:
            stderr_file.seek(0)
            err = stderr_file.read().decode("utf-8", errors="replace")
            tmp_mp4.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg Pass 1 encode failed (rc={rc}):\n{err[-1500:]}")

    # Pass 2: Lossless video copy + optional EBU R128 loudness norm + embedded soft mov_text captions
    pass2_cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-i",
        str(tmp_mp4),
        "-i",
        str(narration.captions_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-map",
        "1:s:0",
        "-c:v",
        "copy",
    ]
    if target_lufs is not None and not silent:
        pass2_cmd.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-af",
                f"loudnorm=I={float(target_lufs):.1f}:TP=-1.5:LRA=11",
            ]
        )
    else:
        pass2_cmd.extend(["-c:a", "copy"])
    pass2_cmd.extend(
        [
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            "language=eng",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )
    try:
        res = subprocess.run(
            pass2_cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"FFmpeg Pass 2 mux failed (rc={res.returncode}):\n{res.stderr[-1500:]}"
            )
    finally:
        tmp_mp4.unlink(missing_ok=True)

    verification = verify_tutorial_video(out_mp4) if verify else None
    return ExplainerVideoResult(
        output_dir=out_root,
        video_path=out_mp4,
        thumbnail_path=thumb_path,
        captions_path=narration.captions_path,
        timeline_path=narration.timeline_path,
        master_audio_path=narration.master_audio_path,
        qa_stills=qa_paths,
        voice_description=narration.voice_description,
        duration_s=total_s,
        youtube_description_path=pub.youtube_description_path,
        x_post_path=pub.x_post_path,
        readme_path=pub.readme_path,
        verification=verification,
        beat_qa_stills=beat_qa_paths,
        contact_sheets=contact_sheets,
    )


_DRY_OPENER_RE = re.compile(
    r"^\s*(?:hello\s+everyone|hi\s+everyone|welcome\s+back|in\s+this\s+video\s+we\s+(?:will|are\s+going\s+to)|today\s+we\s+(?:will|are\s+going\s+to))",
    re.IGNORECASE,
)


def audit_scene_beats(
    scenes: Sequence[ExplainerSceneSpec | Mapping[str, Any]],
    *,
    max_words_per_beat: int = 55,
    max_beats_per_scene: int = 6,
) -> dict[str, Any]:
    """Run a 1-concept-per-step pacing & storytelling craft audit on bespoke scenes."""
    specs = _coerce_scene_specs(scenes)
    warnings: list[str] = []
    story_notes: list[str] = []
    total_beats = 0
    total_words = 0
    question_beats = 0
    for s_idx, sc in enumerate(specs):
        if len(sc.beats) > max_beats_per_scene:
            warnings.append(
                f"Scene '{sc.id}' has {len(sc.beats)} beats (>{max_beats_per_scene}); consider splitting."
            )
        for b_idx, b in enumerate(sc.beats):
            total_beats += 1
            cap = str(b.caption or "").strip()
            words = len(cap.split())
            total_words += words
            if "?" in cap:
                question_beats += 1
            if s_idx == 0 and b_idx == 0 and _DRY_OPENER_RE.search(cap):
                story_notes.append(
                    "Opening beat starts with a generic lecture opener — hook viewers immediately with a concrete human puzzle, paradox, or historical scene."
                )
            if words > max_words_per_beat:
                warnings.append(
                    f"Scene '{sc.id}' beat '{b.id}' has {words} words (>{max_words_per_beat}); consider splitting for calmer pacing."
                )
    if len(specs) >= 3 and question_beats == 0:
        story_notes.append(
            "No curiosity questions detected in narration — posing 1–3 crisp questions pulls viewers actively through the discovery arc."
        )
    return {
        "scenes": len(specs),
        "beats": total_beats,
        "words": total_words,
        "estimated_duration_s": round(total_words / 2.6 + len(specs) * 1.4, 1),
        "question_beats": question_beats,
        "warnings": warnings,
        "story_notes": story_notes,
    }


def run_explainer_cli_script(
    scenes: Sequence[ExplainerSceneSpec | Mapping[str, Any]],
    scene_renderers: Mapping[str, SceneRenderFn],
    out_dir: str | Path,
    *,
    title: str,
    output_filename: str,
    brand_label: str = "EXPLAINER · STEP BY STEP",
    palette: ExplainerPalette = THREE_BLUE_ONE_BROWN_PALETTE,
    thumbnail_renderer: ThumbnailRenderFn | None = None,
    description_summary: str = "",
    key_takeaways: Sequence[str] = (),
    reproduce_commands: Sequence[str] = (),
    x_hashtags: Sequence[str] = (),
    x_post_text: str = "",
    extra_pronunciations: Mapping[str, str] | None = None,
    argv: Sequence[str] | None = None,
) -> int:
    """Drop-in standard CLI runner for bespoke explainer ``build_video.py`` scripts.

    Eliminates repetitive ``argparse`` boilerplate while supporting:
    ``--audit-only``, ``--qa-only``, ``--qa-per-beat``, ``--synthesize-only``,
    ``--reuse-voiceover``, ``--no-cache``, ``--silent``, ``--profile``,
    ``--engine``, ``--voice``, ``--speed``, ``--fps``, ``--preset``.
    """
    import argparse

    parser = argparse.ArgumentParser(description=f"Build explainer video: {title}")
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Print scene/beat pacing audit and exit.",
    )
    parser.add_argument(
        "--check-tts",
        action="store_true",
        help="Print caption vs normalized TTS spoken string for every beat and exit.",
    )
    parser.add_argument(
        "--qa-only",
        action="store_true",
        help="Render QA stills and thumbnail only (skip MP4 encoding).",
    )
    parser.add_argument(
        "--qa-per-beat",
        action="store_true",
        help="Also save per-beat QA stills and scene contact sheets.",
    )
    parser.add_argument(
        "--synthesize-only",
        action="store_true",
        help="Synthesize beat narration & timeline.json only.",
    )
    parser.add_argument(
        "--reuse-voiceover",
        action="store_true",
        help="Reuse cached timeline / unchanged beat WAVs via content hash.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable incremental per-beat cache and force fresh TTS.",
    )
    parser.add_argument(
        "--silent",
        action="store_true",
        help="Use deterministic silent audio timing.",
    )
    parser.add_argument(
        "--profile", default=None, help="Optional Annolid voice profile."
    )
    parser.add_argument("--engine", default=None, help="Optional TTS engine override.")
    parser.add_argument("--voice", default=None, help="Optional voice ID override.")
    parser.add_argument(
        "--speed", type=float, default=None, help="Optional speech speed."
    )
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Video FPS.")
    parser.add_argument("--crf", type=int, default=18, help="H.264 CRF quality.")
    parser.add_argument("--preset", default="medium", help="FFmpeg x264 preset.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    audit = audit_scene_beats(scenes)
    if args.audit_only:
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        return 0
    if args.check_tts:
        specs = _coerce_scene_specs(scenes)
        rows = []
        for sc in specs:
            for b in sc.beats:
                spoken = (
                    b.tts
                    if b.tts is not None
                    else normalize_tts_acronyms(
                        b.caption, extra_pronunciations=extra_pronunciations
                    )
                )
                rows.append(
                    {
                        "scene": sc.id,
                        "beat": b.id,
                        "words": len(b.caption.split()),
                        "caption": b.caption,
                        "spoken": spoken,
                    }
                )
        print(json.dumps({"beats": rows, "audit": audit}, indent=2, ensure_ascii=False))
        return 0
    for warn in audit["warnings"]:
        print(f"[pacing tip] {warn}", flush=True)

    if args.synthesize_only:
        nar = synthesize_beat_narration(
            scenes,
            out_dir,
            reuse_existing=bool(args.reuse_voiceover) and not bool(args.no_cache),
            incremental_cache=not bool(args.no_cache),
            silent=bool(args.silent),
            profile=args.profile,
            engine=args.engine,
            voice=args.voice,
            speed=args.speed,
            extra_pronunciations=extra_pronunciations,
            progress_callback=lambda i, n, msg: print(f"[{i}/{n}] {msg}", flush=True),
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "voice_description": nar.voice_description,
                    "total_duration_s": round(nar.total_duration_s, 2),
                    "timeline_path": str(nar.timeline_path),
                    "master_audio_path": str(nar.master_audio_path),
                    "captions_path": str(nar.captions_path),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    result = render_explainer_video(
        scenes,
        scene_renderers,
        out_dir,
        title=title,
        output_filename=output_filename,
        brand_label=brand_label,
        palette=palette,
        thumbnail_renderer=thumbnail_renderer,
        description_summary=description_summary,
        key_takeaways=key_takeaways,
        reproduce_commands=reproduce_commands,
        x_hashtags=x_hashtags,
        x_post_text=x_post_text,
        qa_only=bool(args.qa_only),
        qa_per_beat=bool(args.qa_per_beat),
        reuse_voiceover=bool(args.reuse_voiceover) and not bool(args.no_cache),
        incremental_cache=not bool(args.no_cache),
        silent=bool(args.silent),
        profile=args.profile,
        engine=args.engine,
        voice=args.voice,
        speed=args.speed,
        extra_pronunciations=extra_pronunciations,
        fps=int(args.fps),
        crf=int(args.crf),
        preset=str(args.preset),
        progress_callback=lambda msg: print(msg, flush=True),
    )
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    if result.verification is not None and not result.verification.ok:
        return 1
    return 0


__all__ = [
    "ANNOLID_TEAL_BOARD_PALETTE",
    "BeatNarrationResult",
    "BeatSpec",
    "CANVAS_H",
    "CANVAS_W",
    "CHALKBOARD_WARM_PALETTE",
    "Camera2D",
    "CameraState",
    "DARK_LECTURE_PALETTE",
    "DEFAULT_FPS",
    "DEFAULT_XFADE_S",
    "DerivationStep",
    "EquationTerm",
    "ExplainerPalette",
    "ExplainerPublishBundle",
    "ExplainerSceneSpec",
    "ExplainerVideoResult",
    "HistoryMilestone",
    "NumberPlane",
    "PALETTES",
    "RATE_FUNCTIONS",
    "RateFn",
    "THREE_BLUE_ONE_BROWN_PALETTE",
    "ValueKeyframe",
    "ValueTracker",
    "array_to_colormap_qimage",
    "audit_scene_beats",
    "beat_prog",
    "beat_pulse",
    "beat_span",
    "beat_window",
    "camera_focus_rect",
    "clamp01",
    "compute_backprojection",
    "compute_box_iou_xywh",
    "compute_iou",
    "compute_radon_sinogram",
    "describe_explainer_voice",
    "double_smooth",
    "draw_1d_signal_card",
    "draw_archival_plate",
    "draw_arrow",
    "draw_bbox",
    "draw_beat_stepper",
    "draw_board_background",
    "draw_callout_banner",
    "draw_card",
    "draw_ct_gantry_and_sinogram",
    "draw_curl_loop",
    "draw_curly_brace",
    "draw_dual_signal_compare_card",
    "draw_em_wave_3d",
    "draw_equation_anatomy",
    "draw_equation_derivation",
    "draw_flow_node",
    "draw_focus_dimmer",
    "draw_fraction",
    "draw_function_graph",
    "draw_gaussian_surface",
    "draw_hand_oval",
    "draw_hand_underline",
    "draw_heatmap_panel",
    "draw_history_timeline",
    "draw_latex",
    "draw_latex_matrix",
    "draw_light_beam_cuvette",
    "draw_morphing_bars",
    "draw_number_line",
    "draw_parameter_slider",
    "draw_pill",
    "draw_polar_jacobian_diagram",
    "draw_portrait_medallion",
    "draw_pr_axes",
    "draw_quote_ribbon",
    "draw_scatter_with_fit",
    "draw_scene_header",
    "draw_scene_header_with_cameo",
    "draw_signal_flow",
    "draw_spectrum_bar",
    "draw_story_cameo",
    "draw_surrounding_rect",
    "draw_text_box",
    "draw_top_ribbon",
    "draw_vector_2d",
    "draw_vector_field_2d",
    "draw_write_latex",
    "ease_in_out",
    "ease_out",
    "ensure_offscreen_qt_app",
    "filter_sinogram_1d",
    "format_explainer_x_post",
    "get_explainer_palette",
    "get_fbp_filter_curve",
    "get_rate_function",
    "lagged_progress",
    "lerp",
    "linear",
    "make_font",
    "make_point_phantom",
    "make_shepp_logan_phantom",
    "normalize_tts_acronyms",
    "overshoot",
    "qcol",
    "render_explainer_video",
    "render_latex_qimage",
    "resolve_explainer_voice_settings",
    "run_explainer_cli_script",
    "rush_from",
    "rush_into",
    "smooth",
    "smootherstep",
    "spring",
    "synthesize_beat_narration",
    "there_and_back",
    "there_and_back_with_pause",
    "wavelength_to_hex",
    "wiggle",
    "write_explainer_publish_bundle",
]
