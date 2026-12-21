"""Framework-agnostic domain models for Annolid's guardrailed video production workflow.

Defines reusable, dependency-free schemas and presets for:
- Multi-platform repurposing specs & UI safe areas (16:9 YouTube, 9:16 Shorts/TikTok/Reels, 1:1 X Square)
- Quality-gate profiles (EBU R128 loudness, true peak, black/freeze/silence & A/V drift thresholds)
- Preflight validation results (fail-closed parameter & overwrite guardrails)
- Verifiable ``video_receipt.json`` provenance records with SHA-256 digests and human-review checkpoints
- SRT parsing, chapter time-slicing, and caption styling presets
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Any, Mapping, Sequence

VIDEO_RECEIPT_SCHEMA_VERSION = "1.0"


# ---------------------------------------------------------------------------
# Platform Presets & UI Safe Areas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafeAreaRect:
    """Normalized [0, 1] safe margins avoiding platform UI overlays."""

    left_frac: float
    top_frac: float
    right_frac: float
    bottom_frac: float

    def to_pixel_box(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Return ``(x, y, w, h)`` safe rectangle in pixels."""
        x0 = int(round(self.left_frac * width))
        y0 = int(round(self.top_frac * height))
        x1 = int(round((1.0 - self.right_frac) * width))
        y1 = int(round((1.0 - self.bottom_frac) * height))
        return (x0, y0, max(16, x1 - x0), max(16, y1 - y0))

    def to_dict(self) -> dict[str, float]:
        return {
            "left_frac": round(float(self.left_frac), 4),
            "top_frac": round(float(self.top_frac), 4),
            "right_frac": round(float(self.right_frac), 4),
            "bottom_frac": round(float(self.bottom_frac), 4),
        }


@dataclass(frozen=True)
class PlatformPreset:
    """Target delivery specification for multi-format video repurposing."""

    name: str
    display_name: str
    width: int
    height: int
    fps: int = 30
    max_duration_s: float | None = None
    target_lufs: float = -14.0
    max_true_peak_dbtp: float = -1.0
    default_framing: str = "letterbox_blur"
    safe_area: SafeAreaRect = field(
        default_factory=lambda: SafeAreaRect(0.05, 0.06, 0.05, 0.08)
    )
    description: str = ""

    @property
    def aspect_label(self) -> str:
        if self.width == self.height:
            return "1:1"
        if self.height > self.width:
            return "9:16"
        return "16:9"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "width": self.width,
            "height": self.height,
            "aspect": self.aspect_label,
            "fps": self.fps,
            "max_duration_s": self.max_duration_s,
            "target_lufs": self.target_lufs,
            "max_true_peak_dbtp": self.max_true_peak_dbtp,
            "default_framing": self.default_framing,
            "safe_area": self.safe_area.to_dict(),
            "description": self.description,
        }


PLATFORM_PRESETS: dict[str, PlatformPreset] = {
    "youtube_1080p": PlatformPreset(
        name="youtube_1080p",
        display_name="YouTube 1080p (16:9)",
        width=1920,
        height=1080,
        fps=30,
        max_duration_s=None,
        target_lufs=-14.0,
        max_true_peak_dbtp=-1.0,
        default_framing="center_crop",
        safe_area=SafeAreaRect(0.05, 0.05, 0.05, 0.11),
        description="Standard 16:9 1080p landscape YouTube delivery with lower-third player chrome margin.",
    ),
    "youtube_shorts": PlatformPreset(
        name="youtube_shorts",
        display_name="YouTube Shorts (9:16)",
        width=1080,
        height=1920,
        fps=30,
        max_duration_s=60.0,
        target_lufs=-14.0,
        max_true_peak_dbtp=-1.0,
        default_framing="letterbox_blur",
        safe_area=SafeAreaRect(0.06, 0.12, 0.15, 0.22),
        description="Vertical 9:16 Shorts avoiding right-hand action buttons and bottom channel/title overlay.",
    ),
    "tiktok": PlatformPreset(
        name="tiktok",
        display_name="TikTok (9:16)",
        width=1080,
        height=1920,
        fps=30,
        max_duration_s=60.0,
        target_lufs=-14.0,
        max_true_peak_dbtp=-1.0,
        default_framing="letterbox_blur",
        safe_area=SafeAreaRect(0.06, 0.13, 0.16, 0.24),
        description="Vertical 9:16 TikTok clip respecting top tabs, right action rail, and bottom caption chrome.",
    ),
    "instagram_reels": PlatformPreset(
        name="instagram_reels",
        display_name="Instagram Reels (9:16)",
        width=1080,
        height=1920,
        fps=30,
        max_duration_s=90.0,
        target_lufs=-14.0,
        max_true_peak_dbtp=-1.0,
        default_framing="letterbox_blur",
        safe_area=SafeAreaRect(0.06, 0.14, 0.14, 0.23),
        description="Vertical 9:16 Reels clip keeping visuals and captions inside Instagram's safe zone.",
    ),
    "x_square": PlatformPreset(
        name="x_square",
        display_name="X / LinkedIn Square (1:1)",
        width=1080,
        height=1080,
        fps=30,
        max_duration_s=140.0,
        target_lufs=-14.0,
        max_true_peak_dbtp=-1.0,
        default_framing="letterbox_blur",
        safe_area=SafeAreaRect(0.06, 0.08, 0.06, 0.14),
        description="High-feed-visibility 1:1 square clip for X, LinkedIn, and social previews.",
    ),
}

SUPPORTED_FRAMING_MODES: tuple[str, ...] = (
    "letterbox_blur",
    "center_crop",
    "motion_track",
)

SUPPORTED_CAPTION_STYLES: tuple[str, ...] = (
    "pill",
    "minimal",
    "karaoke",
)


def get_platform_preset(name: str) -> PlatformPreset:
    key = str(name or "").strip().lower()
    if key not in PLATFORM_PRESETS:
        raise ValueError(
            f"Unknown platform preset {name!r}. Supported: {', '.join(sorted(PLATFORM_PRESETS))}"
        )
    return PLATFORM_PRESETS[key]


# ---------------------------------------------------------------------------
# Quality Gate Profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityGateProfile:
    """Thresholds for automated FFmpeg post-render quality gates."""

    name: str
    description: str
    target_lufs: float = -16.0
    lufs_tolerance: float = 4.0
    max_true_peak_dbtp: float = -0.5
    check_audio: bool = True
    check_black: bool = True
    black_min_duration_s: float = 0.8
    black_pix_threshold: float = 0.08
    black_pic_threshold: float = 0.98
    fade_edge_grace_s: float = 1.0
    check_freeze: bool = True
    freeze_min_duration_s: float = 8.0
    freeze_noise_db: float = -60.0
    check_silence: bool = True
    silence_noise_db: float = -45.0
    silence_min_duration_s: float = 3.5
    max_av_drift_s: float = 0.5
    max_duration_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "target_lufs": self.target_lufs,
            "lufs_tolerance": self.lufs_tolerance,
            "max_true_peak_dbtp": self.max_true_peak_dbtp,
            "check_audio": self.check_audio,
            "check_black": self.check_black,
            "black_min_duration_s": self.black_min_duration_s,
            "black_pix_threshold": self.black_pix_threshold,
            "black_pic_threshold": self.black_pic_threshold,
            "fade_edge_grace_s": self.fade_edge_grace_s,
            "check_freeze": self.check_freeze,
            "freeze_min_duration_s": self.freeze_min_duration_s,
            "check_silence": self.check_silence,
            "silence_noise_db": self.silence_noise_db,
            "silence_min_duration_s": self.silence_min_duration_s,
            "max_av_drift_s": self.max_av_drift_s,
            "max_duration_s": self.max_duration_s,
        }


QUALITY_PROFILES: dict[str, QualityGateProfile] = {
    "youtube_standard": QualityGateProfile(
        name="youtube_standard",
        description="General narrated 16:9 tutorial or YouTube video (-14 to -16 LUFS).",
        target_lufs=-15.0,
        lufs_tolerance=4.0,
        max_true_peak_dbtp=-0.5,
        black_min_duration_s=0.8,
        black_pix_threshold=0.08,
        freeze_min_duration_s=10.0,
        silence_min_duration_s=4.0,
    ),
    "dark_lecture": QualityGateProfile(
        name="dark_lecture",
        description="Dark-obsidian 3Blue1Brown / whiteboard lectures (prevents dark-board black-frame false positives).",
        target_lufs=-16.0,
        lufs_tolerance=4.0,
        max_true_peak_dbtp=-0.5,
        black_min_duration_s=1.2,
        black_pix_threshold=0.03,
        black_pic_threshold=0.995,
        fade_edge_grace_s=1.2,
        freeze_min_duration_s=12.0,
        silence_min_duration_s=4.5,
    ),
    "shorts_social": QualityGateProfile(
        name="shorts_social",
        description="Short-form vertical/square clips for Shorts, TikTok, and Reels (-14 LUFS, tighter pacing).",
        target_lufs=-14.0,
        lufs_tolerance=3.5,
        max_true_peak_dbtp=-0.5,
        black_min_duration_s=0.5,
        black_pix_threshold=0.06,
        freeze_min_duration_s=5.0,
        silence_min_duration_s=2.5,
        max_duration_s=60.5,
    ),
    "cinema": QualityGateProfile(
        name="cinema",
        description="Cinematic showcase or sizzle reel with dark transitions and music bed (-16 LUFS).",
        target_lufs=-16.0,
        lufs_tolerance=4.5,
        max_true_peak_dbtp=-0.5,
        black_min_duration_s=1.2,
        black_pix_threshold=0.04,
        black_pic_threshold=0.99,
        fade_edge_grace_s=1.5,
        freeze_min_duration_s=8.0,
        silence_min_duration_s=5.0,
    ),
    "silent_preview": QualityGateProfile(
        name="silent_preview",
        description="Silent layout/QA preview render (skips loudness and silence gates).",
        check_audio=False,
        check_silence=False,
        black_min_duration_s=1.0,
        black_pix_threshold=0.04,
        black_pic_threshold=0.995,
        freeze_min_duration_s=15.0,
    ),
}


def get_quality_profile(name: str) -> QualityGateProfile:
    key = str(name or "").strip().lower()
    if key not in QUALITY_PROFILES:
        raise ValueError(
            f"Unknown quality profile {name!r}. Supported: {', '.join(sorted(QUALITY_PROFILES))}"
        )
    return QUALITY_PROFILES[key]


# ---------------------------------------------------------------------------
# Preflight Guardrail Models
# ---------------------------------------------------------------------------


@dataclass
class PreflightIssue:
    """Single preflight validation error or warning with machine-readable code."""

    code: str
    severity: str  # "error" | "warning"
    message: str
    suggestion: str = ""

    def to_dict(self) -> dict[str, str]:
        out = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        if self.suggestion:
            out["suggestion"] = self.suggestion
        return out


@dataclass
class PreflightResult:
    """Aggregated fail-closed preflight validation report."""

    ok: bool
    operation: str
    errors: list[PreflightIssue] = field(default_factory=list)
    warnings: list[PreflightIssue] = field(default_factory=list)
    checks_passed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "operation": self.operation,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "checks_passed": list(self.checks_passed),
        }

    def format_errors(self) -> str:
        lines: list[str] = []
        for item in self.errors:
            suffix = f" ({item.suggestion})" if item.suggestion else ""
            lines.append(f"[{item.code}] {item.message}{suffix}")
        return "; ".join(lines)


# ---------------------------------------------------------------------------
# Quality Gate & Receipt Models
# ---------------------------------------------------------------------------


@dataclass
class MediaInterval:
    """Detected time interval in seconds (e.g., black, freeze, or silence span)."""

    start_s: float
    end_s: float
    duration_s: float

    def to_dict(self) -> dict[str, float]:
        return {
            "start_s": round(float(self.start_s), 3),
            "end_s": round(float(self.end_s), 3),
            "duration_s": round(float(self.duration_s), 3),
        }


@dataclass
class QualityGateCheck:
    """Outcome of a single automated quality gate."""

    name: str
    status: str  # "pass" | "warn" | "fail" | "skipped"
    detail: str
    measured: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "measured": dict(self.measured),
        }


@dataclass
class ArtifactDigest:
    """Provenance record with SHA-256 hash and byte size for a media or spec artifact."""

    role: str
    path: str
    size_bytes: int = 0
    sha256: str = ""
    exists: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "path": self.path,
            "size_bytes": int(self.size_bytes),
            "sha256": self.sha256,
            "exists": bool(self.exists),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactDigest:
        return cls(
            role=str(data.get("role") or ""),
            path=str(data.get("path") or ""),
            size_bytes=int(data.get("size_bytes") or 0),
            sha256=str(data.get("sha256") or ""),
            exists=bool(data.get("exists", True)),
        )


@dataclass
class VideoReceipt:
    """Verifiable ``video_receipt.json`` provenance and human-review checkpoint."""

    schema_version: str = VIDEO_RECEIPT_SCHEMA_VERSION
    receipt_id: str = ""
    created_at_utc: str = ""
    workflow: str = ""
    intent: str = ""
    inputs: list[ArtifactDigest] = field(default_factory=list)
    outputs: list[ArtifactDigest] = field(default_factory=list)
    operations: list[dict[str, Any]] = field(default_factory=list)
    guardrails: dict[str, Any] = field(default_factory=dict)
    quality: dict[str, Any] | None = None
    review_artifacts: dict[str, Any] = field(default_factory=dict)
    human_review: dict[str, Any] = field(
        default_factory=lambda: {
            "status": "pending",
            "reviewed_by": None,
            "reviewed_at_utc": None,
            "notes": "",
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "receipt_id": self.receipt_id,
            "created_at_utc": self.created_at_utc
            or datetime.now(timezone.utc).isoformat(),
            "workflow": self.workflow,
            "intent": self.intent,
            "inputs": [item.to_dict() for item in self.inputs],
            "outputs": [item.to_dict() for item in self.outputs],
            "operations": list(self.operations),
            "guardrails": dict(self.guardrails),
            "quality": self.quality,
            "review_artifacts": dict(self.review_artifacts),
            "human_review": dict(self.human_review),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VideoReceipt:
        return cls(
            schema_version=str(
                data.get("schema_version") or VIDEO_RECEIPT_SCHEMA_VERSION
            ),
            receipt_id=str(data.get("receipt_id") or ""),
            created_at_utc=str(data.get("created_at_utc") or ""),
            workflow=str(data.get("workflow") or ""),
            intent=str(data.get("intent") or ""),
            inputs=[
                ArtifactDigest.from_dict(x)
                for x in (data.get("inputs") or ())
                if isinstance(x, Mapping)
            ],
            outputs=[
                ArtifactDigest.from_dict(x)
                for x in (data.get("outputs") or ())
                if isinstance(x, Mapping)
            ],
            operations=[
                dict(x)
                for x in (data.get("operations") or ())
                if isinstance(x, Mapping)
            ],
            guardrails=dict(data.get("guardrails") or {}),
            quality=(
                dict(data["quality"])
                if isinstance(data.get("quality"), Mapping)
                else None
            ),
            review_artifacts=dict(data.get("review_artifacts") or {}),
            human_review=dict(
                data.get("human_review")
                or {
                    "status": "pending",
                    "reviewed_by": None,
                    "reviewed_at_utc": None,
                    "notes": "",
                }
            ),
        )


# ---------------------------------------------------------------------------
# SRT Parsing, Slicing & Formatting Helpers
# ---------------------------------------------------------------------------

_SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


@dataclass(frozen=True)
class SrtCue:
    """Single timed caption cue."""

    index: int
    start_s: float
    end_s: float
    text: str


def _hmsm_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    ms_padded = ms.ljust(3, "0")[:3]
    return int(h) * 3600.0 + int(m) * 60.0 + int(s) + int(ms_padded) / 1000.0


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_ass_timestamp(seconds: float) -> str:
    cs_total = max(0, int(round(float(seconds) * 100.0)))
    hours, rem = divmod(cs_total, 360_000)
    mins, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours:d}:{mins:02d}:{secs:02d}.{cs:02d}"


def parse_srt_text(raw_text: str) -> list[SrtCue]:
    """Parse standard ``.srt`` subtitle text into ordered :class:`SrtCue` objects."""
    normalized = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    blocks = re.split(r"\n{2,}", normalized)
    cues: list[SrtCue] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        ts_idx = -1
        match = None
        for idx, ln in enumerate(lines):
            m = _SRT_TIME_RE.search(ln)
            if m:
                ts_idx = idx
                match = m
                break
        if match is None or ts_idx < 0:
            continue
        start_s = _hmsm_to_seconds(*match.groups()[:4])
        end_s = _hmsm_to_seconds(*match.groups()[4:])
        text = " ".join(lines[ts_idx + 1 :]).strip()
        if not text or end_s <= start_s:
            continue
        cues.append(
            SrtCue(
                index=len(cues) + 1,
                start_s=round(start_s, 3),
                end_s=round(end_s, 3),
                text=text,
            )
        )
    return cues


def slice_srt_cues(
    cues: Sequence[SrtCue],
    start_s: float = 0.0,
    end_s: float | None = None,
) -> list[SrtCue]:
    """Slice and rebase cues into ``[0, end_s - start_s]`` for a trimmed clip."""
    t0 = max(0.0, float(start_s))
    t1 = float(end_s) if end_s is not None else None
    sliced: list[SrtCue] = []
    for cue in cues:
        if cue.end_s <= t0:
            continue
        if t1 is not None and cue.start_s >= t1:
            continue
        ns = max(0.0, cue.start_s - t0)
        ne = (min(cue.end_s, t1) - t0) if t1 is not None else (cue.end_s - t0)
        if ne - ns < 0.05:
            continue
        sliced.append(
            SrtCue(
                index=len(sliced) + 1,
                start_s=round(ns, 3),
                end_s=round(ne, 3),
                text=cue.text,
            )
        )
    return sliced


def render_srt_text(cues: Sequence[SrtCue]) -> str:
    """Serialize :class:`SrtCue` objects back into valid ``.srt`` text."""
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        blocks.append(
            f"{idx}\n"
            f"{format_srt_timestamp(cue.start_s)} --> {format_srt_timestamp(cue.end_s)}\n"
            f"{cue.text}\n"
        )
    return "\n".join(blocks)


def list_platform_presets() -> list[dict[str, Any]]:
    return [PLATFORM_PRESETS[k].to_dict() for k in PLATFORM_PRESETS]


def list_quality_profiles() -> list[dict[str, Any]]:
    return [QUALITY_PROFILES[k].to_dict() for k in QUALITY_PROFILES]


__all__ = (
    "ArtifactDigest",
    "MediaInterval",
    "PLATFORM_PRESETS",
    "PlatformPreset",
    "PreflightIssue",
    "PreflightResult",
    "QUALITY_PROFILES",
    "QualityGateCheck",
    "QualityGateProfile",
    "SUPPORTED_CAPTION_STYLES",
    "SUPPORTED_FRAMING_MODES",
    "SafeAreaRect",
    "SrtCue",
    "VIDEO_RECEIPT_SCHEMA_VERSION",
    "VideoReceipt",
    "format_ass_timestamp",
    "format_srt_timestamp",
    "get_platform_preset",
    "get_quality_profile",
    "list_platform_presets",
    "list_quality_profiles",
    "parse_srt_text",
    "render_srt_text",
    "slice_srt_cues",
)
