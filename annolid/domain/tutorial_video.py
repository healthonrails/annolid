"""Framework-agnostic storyboard schema, validation, and scaffolding for Annolid tutorial videos.

This module belongs to the domain layer and stays free of Qt, OpenCV, FFmpeg,
and optional ML dependencies so storyboards can be authored, validated, and
serialized from any CLI, Python script, Annolid Bot tool, or coding agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from annolid.utils.atomic_io import atomic_write_text

TUTORIAL_VIDEO_SCHEMA_VERSION = "1.0"

SUPPORTED_LAYOUTS: tuple[str, ...] = (
    "hero_intro",
    "spotlight_walkthrough",
    "dual_media_stack",
    "triptych_showcase",
    "pipeline_with_media",
    "code_and_cli_outro",
    "full_media",
)

SUPPORTED_THEMES: tuple[str, ...] = (
    "annolid_teal",
    "slate_indigo",
    "dark_studio",
)

SUPPORTED_TAG_POSITIONS: tuple[str, ...] = (
    "top-left",
    "top-right",
    "bottom-left",
    "bottom-right",
    "inside-top-right",
    "inside-bottom-left",
    "inside-bottom-right",
)

SUPPORTED_MEDIA_KINDS: tuple[str, ...] = (
    "auto",
    "image",
    "sequence",
    "video",
)

SUPPORTED_MEDIA_FITS: tuple[str, ...] = (
    "contain",
    "cover",
)

LAYOUT_DESCRIPTIONS: dict[str, str] = {
    "hero_intro": (
        "Dark studio title splash with pill badge, bold title/subtitle, "
        "1-3 showcase media cards (static, animated sequence, or video), "
        "and up to 4 bottom KPI highlight tiles."
    ),
    "spotlight_walkthrough": (
        "Primary GUI screenshot or animated media on the left with timed "
        "animated spotlight callout boxes + right-hand KPI side callout card."
    ),
    "dual_media_stack": (
        "Two stacked media cards (or 2-up top + 1 bottom when 3 media items "
        "are supplied) with auto-sized corner pills + right-hand KPI side card."
    ),
    "triptych_showcase": (
        "Three side-by-side captioned media cards on top + optional animated "
        "comparison/footfall panels or pipeline strip below + right KPI side card."
    ),
    "pipeline_with_media": (
        "Top 3-5 stage arrow workflow diagram + bottom GUI dialog or media card "
        "with optional animated spotlight callouts + right-hand KPI side card."
    ),
    "code_and_cli_outro": (
        "Dark studio two-column capstone with Python/API code + metrics card on "
        "the left and headless CLI commands + documentation links on the right."
    ),
    "full_media": (
        "Large centered full-frame rounded media card (image, sequence, or video) "
        "with optional animated spotlight boxes and bottom caption bar."
    ),
}

_SCENE_ID_RE = re.compile(r"[^a-z0-9_-]+")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_-]*)\n(.*?)```", re.DOTALL)


def sanitize_scene_id(raw: str, fallback: str = "scene") -> str:
    """Return a filesystem-safe lowercase scene slug."""
    cleaned = _SCENE_ID_RE.sub("_", str(raw or "").strip().lower()).strip("_-")
    if not cleaned:
        cleaned = _SCENE_ID_RE.sub("_", str(fallback or "scene").strip().lower()).strip(
            "_-"
        )
    return (cleaned or "scene")[:48]


def sanitize_output_filename(raw: str, default: str = "tutorial_video.mp4") -> str:
    """Return a single-segment ``.mp4`` filename free of path traversal."""
    text = str(raw or "").strip().replace("\\", "/")
    name = Path(text).name if text else ""
    if not name or name in {".", ".."}:
        name = default
    # Strip any unsafe control/path characters.
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    if not safe:
        safe = default
    if not safe.lower().endswith(".mp4"):
        safe = f"{safe}.mp4"
    return safe


def _strip_markdown(text: str) -> str:
    """Convert inline Markdown prose into clean human/TTS-readable text."""
    s = str(text or "")
    s = _MD_IMAGE_RE.sub("", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"[*_~]+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def estimate_narration_duration_s(text: str, *, words_per_second: float = 2.6) -> float:
    """Estimate natural spoken duration for silent previews or draft storyboards."""
    words = len(re.findall(r"\S+", str(text or "")))
    if words <= 0:
        return 5.0
    return round(max(4.0, words / max(1.0, float(words_per_second)) + 0.8), 2)


@dataclass
class VoiceConfig:
    """Narration voice configuration delegating to ``annolid.services.voice_service``."""

    profile: str | None = None
    engine: str | None = None
    voice: str | None = None
    prompt_path: str | None = None
    speed: float | None = None
    lang: str | None = None
    add_chimes: bool = True
    sentence_pause_s: float = 0.25
    manifest_path: str | None = None
    normalize_pronunciations: bool = True
    extra_pronunciations: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "add_chimes": bool(self.add_chimes),
            "sentence_pause_s": float(self.sentence_pause_s),
        }
        if not bool(self.normalize_pronunciations):
            out["normalize_pronunciations"] = False
        if self.extra_pronunciations:
            out["extra_pronunciations"] = dict(self.extra_pronunciations)
        for key in (
            "profile",
            "engine",
            "voice",
            "prompt_path",
            "speed",
            "lang",
            "manifest_path",
        ):
            val = getattr(self, key)
            if val is not None and str(val).strip() != "":
                out[key] = val
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "VoiceConfig":
        raw = dict(data or {})
        speed_raw = raw.get("speed")
        speed_val = (
            float(speed_raw)
            if speed_raw is not None and str(speed_raw).strip() != ""
            else None
        )
        raw_extra = raw.get("extra_pronunciations") or {}
        extra_map = (
            {str(k): str(v) for k, v in raw_extra.items() if str(k).strip()}
            if isinstance(raw_extra, Mapping)
            else {}
        )
        return cls(
            profile=_opt_str(raw.get("profile")),
            engine=_opt_str(raw.get("engine")),
            voice=_opt_str(raw.get("voice")),
            prompt_path=_opt_str(raw.get("prompt_path")),
            speed=speed_val,
            lang=_opt_str(raw.get("lang")),
            add_chimes=bool(raw.get("add_chimes", True)),
            sentence_pause_s=float(raw.get("sentence_pause_s", 0.25)),
            manifest_path=_opt_str(raw.get("manifest_path")),
            normalize_pronunciations=bool(raw.get("normalize_pronunciations", True)),
            extra_pronunciations=extra_map,
        )


@dataclass
class MediaAsset:
    """Static image, animated frame directory, or video clip attached to a scene."""

    path: str
    label: str = ""
    kind: str = "auto"
    fps: float = 14.0
    fit: str = "contain"
    step: int = 1
    max_frames: int = 180

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": str(self.path)}
        if self.label:
            out["label"] = str(self.label)
        if self.kind != "auto":
            out["kind"] = str(self.kind)
        if abs(float(self.fps) - 14.0) > 1e-6:
            out["fps"] = float(self.fps)
        if self.fit != "contain":
            out["fit"] = str(self.fit)
        if int(self.step) != 1:
            out["step"] = int(self.step)
        if int(self.max_frames) != 180:
            out["max_frames"] = int(self.max_frames)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | str) -> "MediaAsset":
        if isinstance(data, str):
            return cls(path=data)
        return cls(
            path=str(data.get("path") or "").strip(),
            label=str(data.get("label") or "").strip(),
            kind=str(data.get("kind") or "auto").strip().lower(),
            fps=float(data.get("fps", 14.0)),
            fit=str(data.get("fit") or "contain").strip().lower(),
            step=max(1, int(data.get("step", 1))),
            max_frames=max(1, int(data.get("max_frames", 180))),
        )


@dataclass
class SpotlightCallout:
    """Animated highlight box in normalized ``[0, 1]`` coordinates of a rendered card."""

    nx: float
    ny: float
    nw: float
    nh: float
    label: str = ""
    start_frac: float = 0.05
    end_frac: float = 1.0
    fade_frac: float = 0.10
    tag_pos: str = "top-right"
    accent: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "nx": round(float(self.nx), 4),
            "ny": round(float(self.ny), 4),
            "nw": round(float(self.nw), 4),
            "nh": round(float(self.nh), 4),
            "label": str(self.label),
            "start_frac": round(float(self.start_frac), 4),
            "end_frac": round(float(self.end_frac), 4),
            "fade_frac": round(float(self.fade_frac), 4),
            "tag_pos": str(self.tag_pos),
        }
        if self.accent:
            out["accent"] = str(self.accent)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SpotlightCallout":
        return cls(
            nx=float(data.get("nx", 0.05)),
            ny=float(data.get("ny", 0.05)),
            nw=float(data.get("nw", 0.3)),
            nh=float(data.get("nh", 0.2)),
            label=str(data.get("label") or "").strip(),
            start_frac=float(data.get("start_frac", 0.05)),
            end_frac=float(data.get("end_frac", 1.0)),
            fade_frac=float(data.get("fade_frac", 0.10)),
            tag_pos=str(data.get("tag_pos") or "top-right").strip().lower(),
            accent=_opt_str(data.get("accent")),
        )


@dataclass
class SideCallout:
    """Right-hand studio KPI & bulleted summary card."""

    heading: str
    bullets: list[str] = field(default_factory=list)
    kpi_big: str = ""
    kpi_sub: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "heading": str(self.heading),
            "bullets": [str(b) for b in self.bullets],
            "kpi_big": str(self.kpi_big),
            "kpi_sub": str(self.kpi_sub),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "SideCallout | None":
        if not data:
            return None
        return cls(
            heading=str(data.get("heading") or "").strip(),
            bullets=[
                str(b).strip() for b in (data.get("bullets") or []) if str(b).strip()
            ],
            kpi_big=str(data.get("kpi_big") or "").strip(),
            kpi_sub=str(data.get("kpi_sub") or "").strip(),
        )


@dataclass
class PipelineStage:
    """One node inside a horizontal multi-stage workflow diagram."""

    title: str
    body: str

    def to_dict(self) -> dict[str, Any]:
        return {"title": str(self.title), "body": str(self.body)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PipelineStage":
        return cls(
            title=str(data.get("title") or "").strip(),
            body=str(data.get("body") or "").strip(),
        )


@dataclass
class HighlightMetric:
    """One bottom KPI tile on a ``hero_intro`` splash slide."""

    title: str
    subtitle: str

    def to_dict(self) -> dict[str, Any]:
        return {"title": str(self.title), "subtitle": str(self.subtitle)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HighlightMetric":
        return cls(
            title=str(data.get("title") or "").strip(),
            subtitle=str(data.get("subtitle") or "").strip(),
        )


@dataclass
class ComparisonBar:
    """One horizontal bar or scrolling phase trace inside a ``ComparisonPanel``."""

    label: str
    phase_start: float = 0.0
    duty: float = 0.5
    animated: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": str(self.label),
            "phase_start": round(float(self.phase_start), 4),
            "duty": round(float(self.duty), 4),
            "animated": bool(self.animated),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ComparisonBar":
        return cls(
            label=str(data.get("label") or "").strip(),
            phase_start=float(data.get("phase_start", 0.0)),
            duty=float(data.get("duty", 0.5)),
            animated=bool(data.get("animated", True)),
        )


@dataclass
class ComparisonPanel:
    """Side-by-side animated comparison box (e.g., gait traces, ablations, metrics)."""

    title: str
    subtitle: str = ""
    accent: str = "#0D9488"
    active_after_frac: float = 0.0
    active_before_frac: float = 1.0
    bars: list[ComparisonBar] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": str(self.title),
            "subtitle": str(self.subtitle),
            "accent": str(self.accent),
            "active_after_frac": round(float(self.active_after_frac), 4),
            "active_before_frac": round(float(self.active_before_frac), 4),
            "bars": [b.to_dict() for b in self.bars],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ComparisonPanel":
        return cls(
            title=str(data.get("title") or "").strip(),
            subtitle=str(data.get("subtitle") or "").strip(),
            accent=str(data.get("accent") or "#0D9488").strip(),
            active_after_frac=float(data.get("active_after_frac", 0.0)),
            active_before_frac=float(data.get("active_before_frac", 1.0)),
            bars=[ComparisonBar.from_dict(b) for b in (data.get("bars") or [])],
        )


@dataclass
class CodeCard:
    """Monospace code or CLI card + bottom highlight box for ``code_and_cli_outro``."""

    title: str
    code: str
    footer_title: str = ""
    footer_lines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": str(self.title),
            "code": str(self.code),
            "footer_title": str(self.footer_title),
            "footer_lines": [str(line) for line in self.footer_lines],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "CodeCard | None":
        if not data:
            return None
        return cls(
            title=str(data.get("title") or "").strip(),
            code=str(data.get("code") or ""),
            footer_title=str(data.get("footer_title") or "").strip(),
            footer_lines=[str(line) for line in (data.get("footer_lines") or [])],
        )


@dataclass
class TutorialSceneSpec:
    """Declarative specification for one tutorial scene."""

    id: str
    layout: str = "spotlight_walkthrough"
    badge: str = ""
    title: str = ""
    subtitle: str = ""
    narration: str = ""
    tts: str | None = None
    chapter_title: str = ""
    dark: bool | None = None
    duration_s: float | None = None
    media: list[MediaAsset] = field(default_factory=list)
    spotlights: list[SpotlightCallout] = field(default_factory=list)
    side_callout: SideCallout | None = None
    pipeline_title: str = ""
    pipeline_stages: list[PipelineStage] = field(default_factory=list)
    highlights: list[HighlightMetric] = field(default_factory=list)
    comparison_title: str = ""
    comparison_panels: list[ComparisonPanel] = field(default_factory=list)
    left_code: CodeCard | None = None
    right_code: CodeCard | None = None

    def effective_dark(self) -> bool:
        if self.dark is not None:
            return bool(self.dark)
        return self.layout in {"hero_intro", "code_and_cli_outro"}

    def effective_chapter_title(self) -> str:
        return (
            str(self.chapter_title).strip()
            or str(self.title).strip()
            or str(self.badge).strip()
            or self.id
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": str(self.id),
            "layout": str(self.layout),
            "badge": str(self.badge),
            "title": str(self.title),
            "subtitle": str(self.subtitle),
            "narration": str(self.narration),
        }
        if self.tts is not None and str(self.tts).strip():
            out["tts"] = str(self.tts).strip()
        if self.chapter_title:
            out["chapter_title"] = str(self.chapter_title)
        if self.dark is not None:
            out["dark"] = bool(self.dark)
        if self.duration_s is not None:
            out["duration_s"] = float(self.duration_s)
        if self.media:
            out["media"] = [m.to_dict() for m in self.media]
        if self.spotlights:
            out["spotlights"] = [s.to_dict() for s in self.spotlights]
        if self.side_callout is not None:
            out["side_callout"] = self.side_callout.to_dict()
        if self.pipeline_title:
            out["pipeline_title"] = str(self.pipeline_title)
        if self.pipeline_stages:
            out["pipeline_stages"] = [s.to_dict() for s in self.pipeline_stages]
        if self.highlights:
            out["highlights"] = [h.to_dict() for h in self.highlights]
        if self.comparison_title:
            out["comparison_title"] = str(self.comparison_title)
        if self.comparison_panels:
            out["comparison_panels"] = [p.to_dict() for p in self.comparison_panels]
        if self.left_code is not None:
            out["left_code"] = self.left_code.to_dict()
        if self.right_code is not None:
            out["right_code"] = self.right_code.to_dict()
        return out

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, index: int = 1
    ) -> "TutorialSceneSpec":
        raw_id = str(data.get("id") or f"scene_{index:02d}")
        dur_raw = data.get("duration_s")
        dark_raw = data.get("dark")
        return cls(
            id=sanitize_scene_id(raw_id, fallback=f"scene_{index:02d}"),
            layout=str(data.get("layout") or "spotlight_walkthrough").strip().lower(),
            badge=str(data.get("badge") or "").strip(),
            title=str(data.get("title") or "").strip(),
            subtitle=str(data.get("subtitle") or "").strip(),
            narration=str(data.get("narration") or "").strip(),
            tts=_opt_str(data.get("tts")),
            chapter_title=str(data.get("chapter_title") or "").strip(),
            dark=None if dark_raw is None else bool(dark_raw),
            duration_s=None
            if dur_raw is None or str(dur_raw).strip() == ""
            else float(dur_raw),
            media=[MediaAsset.from_dict(m) for m in (data.get("media") or [])],
            spotlights=[
                SpotlightCallout.from_dict(s) for s in (data.get("spotlights") or [])
            ],
            side_callout=SideCallout.from_dict(data.get("side_callout")),
            pipeline_title=str(data.get("pipeline_title") or "").strip(),
            pipeline_stages=[
                PipelineStage.from_dict(s) for s in (data.get("pipeline_stages") or [])
            ],
            highlights=[
                HighlightMetric.from_dict(h) for h in (data.get("highlights") or [])
            ],
            comparison_title=str(data.get("comparison_title") or "").strip(),
            comparison_panels=[
                ComparisonPanel.from_dict(p)
                for p in (data.get("comparison_panels") or [])
            ],
            left_code=CodeCard.from_dict(data.get("left_code")),
            right_code=CodeCard.from_dict(data.get("right_code")),
        )


@dataclass
class PublishConfig:
    """Metadata for generating YouTube descriptions, chapters, and X posts."""

    youtube_titles: list[str] = field(default_factory=list)
    summary: str = ""
    bullets: list[str] = field(default_factory=list)
    resources: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    x_hashtags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "youtube_titles": [str(t) for t in self.youtube_titles],
            "summary": str(self.summary),
            "bullets": [str(b) for b in self.bullets],
            "resources": [str(r) for r in self.resources],
            "tags": [str(t) for t in self.tags],
            "x_hashtags": [str(h) for h in self.x_hashtags],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "PublishConfig":
        raw = dict(data or {})
        return cls(
            youtube_titles=[
                str(t).strip()
                for t in (raw.get("youtube_titles") or [])
                if str(t).strip()
            ],
            summary=str(raw.get("summary") or "").strip(),
            bullets=[
                str(b).strip() for b in (raw.get("bullets") or []) if str(b).strip()
            ],
            resources=[
                str(r).strip() for r in (raw.get("resources") or []) if str(r).strip()
            ],
            tags=[str(t).strip() for t in (raw.get("tags") or []) if str(t).strip()],
            x_hashtags=[
                str(h).strip() for h in (raw.get("x_hashtags") or []) if str(h).strip()
            ],
        )


@dataclass
class TutorialVideoSpec:
    """Top-level declarative specification for a complete Annolid tutorial video."""

    title: str
    scenes: list[TutorialSceneSpec]
    brand: str = "Annolid Tutorial"
    output_filename: str = "tutorial_video.mp4"
    width: int = 1920
    height: int = 1080
    fps: int = 30
    crf: int = 20
    preset: str = "medium"
    fade_s: float = 0.30
    theme: str = "annolid_teal"
    schema_version: str = TUTORIAL_VIDEO_SCHEMA_VERSION
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    publish: PublishConfig = field(default_factory=PublishConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": str(self.schema_version),
            "title": str(self.title),
            "brand": str(self.brand),
            "output_filename": sanitize_output_filename(self.output_filename),
            "width": int(self.width),
            "height": int(self.height),
            "fps": int(self.fps),
            "crf": int(self.crf),
            "preset": str(self.preset),
            "fade_s": float(self.fade_s),
            "theme": str(self.theme),
            "voice": self.voice.to_dict(),
            "scenes": [s.to_dict() for s in self.scenes],
            "publish": self.publish.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TutorialVideoSpec":
        raw_scenes = data.get("scenes") or []
        scenes = [
            TutorialSceneSpec.from_dict(item, index=i)
            for i, item in enumerate(raw_scenes, start=1)
        ]
        voice_cfg = VoiceConfig.from_dict(data.get("voice"))
        top_extra = data.get("extra_pronunciations")
        if isinstance(top_extra, Mapping) and top_extra:
            merged_extra = {
                str(k): str(v) for k, v in top_extra.items() if str(k).strip()
            }
            merged_extra.update(voice_cfg.extra_pronunciations)
            voice_cfg.extra_pronunciations = merged_extra
        return cls(
            schema_version=str(
                data.get("schema_version") or TUTORIAL_VIDEO_SCHEMA_VERSION
            ),
            title=str(data.get("title") or "Annolid Tutorial").strip(),
            brand=str(data.get("brand") or "Annolid Tutorial").strip(),
            output_filename=sanitize_output_filename(
                str(data.get("output_filename") or "tutorial_video.mp4")
            ),
            width=int(data.get("width", 1920)),
            height=int(data.get("height", 1080)),
            fps=int(data.get("fps", 30)),
            crf=int(data.get("crf", 20)),
            preset=str(data.get("preset") or "medium").strip(),
            fade_s=float(data.get("fade_s", 0.30)),
            theme=str(data.get("theme") or "annolid_teal").strip().lower(),
            voice=voice_cfg,
            scenes=scenes,
            publish=PublishConfig.from_dict(data.get("publish")),
        )


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    text = str(val).strip()
    return text or None


def resolve_spec_asset_path(raw_path: str, base_dir: Path | None = None) -> Path:
    """Resolve a path referenced inside a storyboard relative to ``base_dir``."""
    p = Path(str(raw_path)).expanduser()
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p.resolve()


def collect_referenced_paths(
    spec: TutorialVideoSpec,
    *,
    base_dir: Path | None = None,
) -> list[tuple[str, Path]]:
    """Collect every filesystem path referenced inside ``spec`` for validation or sandboxing."""
    refs: list[tuple[str, Path]] = []
    if spec.voice.prompt_path:
        refs.append(
            (
                "voice.prompt_path",
                resolve_spec_asset_path(spec.voice.prompt_path, base_dir),
            )
        )
    if spec.voice.manifest_path:
        refs.append(
            (
                "voice.manifest_path",
                resolve_spec_asset_path(spec.voice.manifest_path, base_dir),
            )
        )
    for scene in spec.scenes:
        for idx, media in enumerate(scene.media):
            if media.path:
                refs.append(
                    (
                        f"scenes[{scene.id}].media[{idx}].path",
                        resolve_spec_asset_path(media.path, base_dir),
                    )
                )
    return refs


def validate_tutorial_spec(
    spec: TutorialVideoSpec,
    *,
    base_dir: Path | None = None,
    check_assets: bool = True,
) -> list[str]:
    """Return a list of human-readable validation errors (empty means valid)."""
    errors: list[str] = []
    if not str(spec.title or "").strip():
        errors.append("Storyboard 'title' must not be empty.")
    if spec.width < 320 or spec.height < 240:
        errors.append(
            f"Resolution {spec.width}x{spec.height} is too small (minimum 320x240)."
        )
    if spec.width > 7680 or spec.height > 4320:
        errors.append(
            f"Resolution {spec.width}x{spec.height} exceeds maximum supported 7680x4320."
        )
    if spec.width % 2 != 0 or spec.height % 2 != 0:
        errors.append(
            f"Resolution {spec.width}x{spec.height} must use even dimensions for H.264 yuv420p."
        )
    if not (0 <= int(spec.crf) <= 51):
        errors.append(f"CRF must be between 0 and 51 (got {spec.crf}).")
    allowed_presets = {
        "ultrafast",
        "superfast",
        "veryfast",
        "faster",
        "fast",
        "medium",
        "slow",
        "slower",
        "veryslow",
        "placebo",
    }
    if str(spec.preset or "medium").strip().lower() not in allowed_presets:
        errors.append(
            f"Unsupported x264 preset {spec.preset!r}; expected one of {sorted(allowed_presets)}."
        )
    if not (1 <= spec.fps <= 120):
        errors.append(f"FPS must be between 1 and 120 (got {spec.fps}).")
    if spec.theme not in SUPPORTED_THEMES:
        errors.append(
            f"Unsupported theme {spec.theme!r}; expected one of {SUPPORTED_THEMES}."
        )
    if spec.fade_s < 0.0 or spec.fade_s > 3.0:
        errors.append(f"fade_s must be in [0.0, 3.0] (got {spec.fade_s}).")
    if not spec.scenes:
        errors.append("Storyboard must define at least one scene.")

    seen_ids: set[str] = set()
    for idx, scene in enumerate(spec.scenes, start=1):
        label = f"Scene #{idx} ({scene.id!r})"
        if not scene.id:
            errors.append(f"Scene #{idx} has an empty id.")
        elif scene.id in seen_ids:
            errors.append(f"Duplicate scene id {scene.id!r}.")
        else:
            seen_ids.add(scene.id)

        if scene.layout not in SUPPORTED_LAYOUTS:
            errors.append(
                f"{label}: unsupported layout {scene.layout!r}; "
                f"expected one of {SUPPORTED_LAYOUTS}."
            )
        if scene.duration_s is not None and scene.duration_s <= 0.2:
            errors.append(f"{label}: duration_s must be > 0.2s.")

        for m_idx, media in enumerate(scene.media):
            if not media.path:
                errors.append(f"{label}: media[{m_idx}].path is empty.")
            if media.kind not in SUPPORTED_MEDIA_KINDS:
                errors.append(
                    f"{label}: media[{m_idx}].kind {media.kind!r} must be one of {SUPPORTED_MEDIA_KINDS}."
                )
            if media.fit not in SUPPORTED_MEDIA_FITS:
                errors.append(
                    f"{label}: media[{m_idx}].fit {media.fit!r} must be one of {SUPPORTED_MEDIA_FITS}."
                )
            if check_assets and media.path:
                resolved = resolve_spec_asset_path(media.path, base_dir)
                if not resolved.exists():
                    errors.append(
                        f"{label}: media[{m_idx}] path does not exist: {resolved}"
                    )

        for sp_idx, sp in enumerate(scene.spotlights):
            if not (0.0 <= sp.nx <= 1.0 and 0.0 <= sp.ny <= 1.0):
                errors.append(
                    f"{label}: spotlight[{sp_idx}] origin ({sp.nx}, {sp.ny}) must be within [0, 1]."
                )
            if not (0.0 < sp.nw <= 1.0 and 0.0 < sp.nh <= 1.0):
                errors.append(
                    f"{label}: spotlight[{sp_idx}] size ({sp.nw}, {sp.nh}) must be in (0, 1]."
                )
            if sp.start_frac > sp.end_frac:
                errors.append(
                    f"{label}: spotlight[{sp_idx}] start_frac ({sp.start_frac}) > end_frac ({sp.end_frac})."
                )
            if sp.tag_pos not in SUPPORTED_TAG_POSITIONS:
                errors.append(
                    f"{label}: spotlight[{sp_idx}] tag_pos {sp.tag_pos!r} must be one of {SUPPORTED_TAG_POSITIONS}."
                )

    if check_assets and spec.voice.prompt_path:
        prompt_resolved = resolve_spec_asset_path(spec.voice.prompt_path, base_dir)
        if not prompt_resolved.is_file():
            errors.append(f"voice.prompt_path does not exist: {prompt_resolved}")
    if check_assets and spec.voice.manifest_path:
        manifest_resolved = resolve_spec_asset_path(spec.voice.manifest_path, base_dir)
        if not manifest_resolved.is_file():
            errors.append(f"voice.manifest_path does not exist: {manifest_resolved}")

    return errors


def load_tutorial_spec(path: str | Path) -> TutorialVideoSpec:
    """Load a ``TutorialVideoSpec`` from JSON or YAML."""
    src = Path(path).expanduser().resolve()
    raw_text = src.read_text(encoding="utf-8")
    suffix = src.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to load .yaml/.yml tutorial storyboards; "
                "use .json or install pyyaml."
            ) from exc
        parsed = yaml.safe_load(raw_text)
    else:
        parsed = json.loads(raw_text)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Storyboard root in {src} must be a JSON/YAML object.")
    return TutorialVideoSpec.from_dict(parsed)


def save_tutorial_spec(spec: TutorialVideoSpec, path: str | Path) -> Path:
    """Atomically write ``spec`` as JSON (or YAML if suffix is ``.yaml``/``.yml``)."""
    dst = Path(path).expanduser().resolve()
    payload = spec.to_dict()
    if dst.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to save .yaml/.yml tutorial storyboards; "
                "use .json or install pyyaml."
            ) from exc
        text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    else:
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(dst, text)
    return dst


def build_starter_tutorial_spec(
    title: str = "Annolid Step-by-Step Walkthrough",
    *,
    brand: str = "Annolid Tutorial",
    output_filename: str | None = None,
    doc_ref: str | None = None,
) -> TutorialVideoSpec:
    """Generate a clean, ready-to-edit 4-scene starter tutorial storyboard."""
    slug = sanitize_scene_id(title, fallback="annolid_tutorial")
    filename = sanitize_output_filename(output_filename or f"annolid_{slug}.mp4")
    doc_line = doc_ref or "docs/tutorials.md"
    scenes = [
        TutorialSceneSpec(
            id="intro",
            layout="hero_intro",
            badge="ANNOLID STEP-BY-STEP TUTORIAL",
            title=title,
            subtitle="Configure, run, and verify your workflow in Annolid — GUI, CLI, and Python.",
            chapter_title=f"Introduction: {title}",
            narration=(
                f"Welcome to this step-by-step guide to {title}. "
                "In the next few minutes, you will learn how to launch the workflow, "
                "inspect intermediate results, and reproduce everything from the terminal."
            ),
            highlights=[
                HighlightMetric("GUI + CLI", "Point-and-click or headless"),
                HighlightMetric("Reproducible", "Declarative storyboard JSON"),
                HighlightMetric("Voice Studio", "Pocket, Kokoro, or NeuTTS"),
                HighlightMetric("Auto QA", "Per-scene stills + ffprobe check"),
            ],
        ),
        TutorialSceneSpec(
            id="step1_setup",
            layout="spotlight_walkthrough",
            badge="STEP 1 · SETUP",
            title="Open the Workflow & Select Inputs",
            subtitle="Add media paths in storyboard.json and highlight key UI controls with spotlights.",
            chapter_title="Step 1: Open the Workflow & Select Inputs",
            narration=(
                "Step One: open the workspace in Annolid, load your video or dataset, "
                "and verify the input parameters before starting."
            ),
            side_callout=SideCallout(
                heading="Configure Your Inputs",
                kpi_big="Step 1",
                kpi_sub="Attach GUI screenshots or clips in media[]",
                bullets=[
                    "Replace media[] paths with PNG screenshots, frame folders, or MP4 clips.",
                    "Add normalized [0, 1] spotlight boxes to highlight buttons and dialogs.",
                    "Re-render visuals anytime with --reuse-voiceover after tweaking layout.",
                ],
            ),
        ),
        TutorialSceneSpec(
            id="step2_pipeline",
            layout="pipeline_with_media",
            badge="STEP 2 · PIPELINE",
            title="Run End-to-End Processing & Quality Checks",
            subtitle="Inspect outputs at each stage before exporting final results.",
            chapter_title="Step 2: End-to-End Pipeline & Quality Checks",
            narration=(
                "Step Two runs the core Annolid pipeline end to end, automatically checking "
                "data integrity and writing reproducible reports."
            ),
            pipeline_title="End-to-End Annolid Workflow",
            pipeline_stages=[
                PipelineStage(
                    "1. Prepare Inputs", "Load video, annotations,\nor project config"
                ),
                PipelineStage(
                    "2. Run Model / Sim", "Execute locally or\non Google Colab"
                ),
                PipelineStage(
                    "3. Verify Outputs", "Inspect metrics, plots,\nand visual QA"
                ),
                PipelineStage(
                    "4. Export & Share", "Save reproducible\nreports & media"
                ),
            ],
            side_callout=SideCallout(
                heading="Verify Every Stage",
                kpi_big="4 Stages",
                kpi_sub="Automated checks & reproducible artifacts",
                bullets=[
                    "Inspect intermediate previews before running batch jobs.",
                    "Export standard JSON, NDJSON, CSV, and MP4 deliverables.",
                ],
            ),
        ),
        TutorialSceneSpec(
            id="step3_cli_outro",
            layout="code_and_cli_outro",
            badge="STEP 3 · AUTOMATION",
            title="Automate in Python & the Terminal",
            subtitle="Use annolid-run CLI commands and Python services to reproduce every step.",
            chapter_title="Step 3: Automate in Python & CLI",
            narration=(
                "Finally, automate the entire workflow from Python or the terminal with annolid-run. "
                "Check the linked written documentation to get started today."
            ),
            left_code=CodeCard(
                title="Python Service API",
                code=(
                    "from annolid.services.tutorial_video_service import (\n"
                    "    render_tutorial_video,\n"
                    ")\n\n"
                    "result = render_tutorial_video(\n"
                    "    'storyboard.json',\n"
                    "    'output/videos/my_tutorial',\n"
                    ")\n"
                    "print(result.video_path, result.verification.ok)"
                ),
                footer_title="Built-In Verification",
                footer_lines=[
                    "• 1920x1080 30 FPS H.264 + AAC stereo (+faststart)",
                    "• Automatic thumbnail.jpg, captions.srt, and per-scene QA stills",
                    "• Automated ffprobe stream & volumedetect loudness audit",
                ],
            ),
            right_code=CodeCard(
                title="Headless CLI & Documentation",
                code=(
                    "# 1. Scaffold from any Markdown guide\n"
                    f"annolid-run tutorial-video scaffold --from-doc {doc_line} \\\n"
                    "  --out storyboard.json\n\n"
                    "# 2. Render narrated 1080p video + captions + QA stills\n"
                    "annolid-run tutorial-video render \\\n"
                    "  --spec storyboard.json --out-dir output/videos/my_tutorial\n\n"
                    "# 3. Re-render quickly after layout edits (skip TTS)\n"
                    "annolid-run tutorial-video render \\\n"
                    "  --spec storyboard.json --out-dir output/videos/my_tutorial \\\n"
                    "  --reuse-voiceover"
                ),
                footer_title="Follow the Written Guide",
                footer_lines=[
                    doc_line,
                    "docs/tutorial_video_studio.md",
                    "docs/voice_and_narration.md",
                ],
            ),
        ),
    ]
    return TutorialVideoSpec(
        title=title,
        brand=brand,
        output_filename=filename,
        scenes=scenes,
        publish=PublishConfig(
            youtube_titles=[
                f"{title} — Step-by-Step Annolid Tutorial",
                f"How to Run {title} in Annolid (GUI + CLI Walkthrough)",
            ],
            summary=f"Step-by-step walkthrough of {title} in Annolid.",
            bullets=[
                "Guided desktop GUI and headless CLI workflow.",
                "Reproducible configuration and automated quality checks.",
            ],
            resources=[
                f"Written Guide: {doc_line}",
                "Tutorial Video Studio Docs: docs/tutorial_video_studio.md",
                "Annolid Repository: https://github.com/healthonrails/annolid",
            ],
            tags=[
                "annolid",
                "tutorial",
                "behavioral neuroscience",
                "computer vision",
                "open source",
            ],
            x_hashtags=["#Annolid", "#Neuroscience", "#OpenSource"],
        ),
    )


def scaffold_tutorial_spec_from_markdown(
    md_path: str | Path,
    *,
    title: str | None = None,
    brand: str = "Annolid Tutorial",
    output_filename: str | None = None,
    max_scenes: int = 8,
    asset_relative_to: Path | None = None,
) -> TutorialVideoSpec:
    """Parse a Markdown tutorial guide into a ready-to-edit ``TutorialVideoSpec``.

    Extracts the document title, ``##`` sections, referenced local images
    (``![alt](path)``), bullet points, and fenced code blocks so users, Annolid
    Bot, or coding agents can turn written tutorials into narrated videos fast.
    """
    src = Path(md_path).expanduser().resolve()
    text = src.read_text(encoding="utf-8")

    # Strip optional YAML frontmatter.
    if text.startswith("---\n"):
        end_fm = text.find("\n---\n", 4)
        if end_fm != -1:
            text = text[end_fm + 5 :]

    doc_title = str(title or "").strip()
    if not doc_title:
        m_h1 = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        doc_title = (
            _strip_markdown(m_h1.group(1))
            if m_h1
            else src.stem.replace("_", " ").title()
        )

    # Split into intro + ## sections (ignoring fences).
    sections: list[tuple[str, str]] = []
    cur_heading = ""
    cur_lines: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            cur_lines.append(line)
            continue
        if not in_fence and re.match(r"^##\s+", line):
            if cur_heading or cur_lines:
                sections.append((cur_heading, "\n".join(cur_lines)))
            cur_heading = _strip_markdown(re.sub(r"^##\s+", "", line))
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_heading or cur_lines:
        sections.append((cur_heading, "\n".join(cur_lines)))

    def _extract_images(body: str) -> list[MediaAsset]:
        assets: list[MediaAsset] = []
        seen: set[str] = set()
        for alt, raw_target in _MD_IMAGE_RE.findall(body):
            if raw_target.startswith(("http://", "https://", "data:")):
                continue
            resolved = (src.parent / raw_target).resolve()
            if not resolved.exists():
                continue
            key = str(resolved)
            if key in seen:
                continue
            seen.add(key)
            if asset_relative_to is not None:
                try:
                    stored = str(resolved.relative_to(asset_relative_to.resolve()))
                except ValueError:
                    stored = str(resolved)
            else:
                stored = str(resolved)
            assets.append(MediaAsset(path=stored, label=_strip_markdown(alt)[:60]))
        return assets

    def _extract_bullets(body: str, limit: int = 4) -> list[str]:
        no_code = _MD_CODE_FENCE_RE.sub("", body)
        bullets: list[str] = []
        for raw_line in no_code.splitlines():
            m = re.match(r"^\s*(?:[-*+]|\d+\.)\s+(.+)$", raw_line)
            if m:
                cleaned = _strip_markdown(m.group(1))
                if cleaned and len(cleaned) >= 8:
                    bullets.append(cleaned[:140])
                    if len(bullets) >= limit:
                        break
        return bullets

    def _extract_narration(heading: str, body: str) -> str:
        no_code = _MD_CODE_FENCE_RE.sub("", body)
        paras: list[str] = []
        for block in re.split(r"\n\s*\n", no_code):
            lines = [
                ln.strip()
                for ln in block.splitlines()
                if ln.strip()
                and not ln.strip().startswith(("#", "|", "```", "![", ">", "---"))
            ]
            if not lines:
                continue
            cleaned = _strip_markdown(" ".join(lines))
            if cleaned and len(cleaned) >= 20:
                paras.append(cleaned)
            if len(" ".join(paras)) >= 260:
                break
        joined = " ".join(paras).strip()
        if not joined:
            joined = f"In this section we cover {heading or doc_title}."
        if len(joined) > 360:
            cut = joined[:360].rsplit(".", 1)[0].strip()
            joined = (
                (cut + ".")
                if len(cut) >= 80
                else (joined[:357].rsplit(" ", 1)[0] + ".")
            )
        return joined

    all_images = _extract_images(text)
    all_code_blocks = _MD_CODE_FENCE_RE.findall(text)
    python_code = next(
        (
            code.strip()
            for lang, code in all_code_blocks
            if lang.lower() in {"python", "py"} and code.strip()
        ),
        "",
    )
    cli_code = next(
        (
            code.strip()
            for lang, code in all_code_blocks
            if lang.lower() in {"bash", "sh", "zsh", "shell", ""} and "annolid" in code
        ),
        "",
    )

    intro_body = sections[0][1] if sections and not sections[0][0] else ""
    intro_narration = (
        f"Welcome to Annolid's step-by-step tutorial on {doc_title}. "
        + _extract_narration(doc_title, intro_body)
    )
    scenes: list[TutorialSceneSpec] = [
        TutorialSceneSpec(
            id="intro",
            layout="hero_intro",
            badge="ANNOLID STEP-BY-STEP TUTORIAL",
            title=doc_title,
            subtitle=f"Illustrated walkthrough grounded in {src.name}",
            chapter_title=f"Introduction: {doc_title}",
            narration=intro_narration[:420],
            media=all_images[:3],
            highlights=[
                HighlightMetric(
                    f"{min(max_scenes, max(2, len(sections)))} Scenes",
                    "Step-by-step walkthrough",
                ),
                HighlightMetric("GUI + CLI", "End-to-end workflow"),
                HighlightMetric("Voice Studio", "Active Annolid TTS voice"),
                HighlightMetric("Reproducible", "JSON storyboard + QA stills"),
            ],
        )
    ]

    content_sections = [(h, b) for h, b in sections if h]
    # Reserve 1 slot for intro and 1 slot for outro if code blocks exist.
    has_outro = bool(python_code or cli_code)
    max_middle = max(1, int(max_scenes) - (2 if has_outro else 1))

    for step_idx, (heading, body) in enumerate(content_sections[:max_middle], start=1):
        sec_images = _extract_images(body)
        bullets = _extract_bullets(body, limit=4)
        narration = _extract_narration(heading, body)
        if not bullets:
            bullets = [narration[:140]]

        if len(sec_images) >= 3:
            layout = "triptych_showcase"
            chosen_media = sec_images[:3]
        elif len(sec_images) == 2:
            layout = "dual_media_stack"
            chosen_media = sec_images[:2]
        elif len(sec_images) == 1:
            layout = "spotlight_walkthrough"
            chosen_media = sec_images[:1]
        else:
            layout = "pipeline_with_media"
            chosen_media = []

        stages: list[PipelineStage] = []
        if layout == "pipeline_with_media":
            for b_idx, b_txt in enumerate(bullets[:4], start=1):
                stages.append(
                    PipelineStage(
                        title=f"{b_idx}. Step {step_idx}.{b_idx}",
                        body=b_txt[:72],
                    )
                )

        scenes.append(
            TutorialSceneSpec(
                id=sanitize_scene_id(
                    f"step{step_idx}_{heading}", fallback=f"step_{step_idx}"
                ),
                layout=layout,
                badge=f"STEP {step_idx}",
                title=heading[:64],
                subtitle=bullets[0][:110],
                chapter_title=f"Step {step_idx}: {heading[:64]}",
                narration=narration,
                media=chosen_media,
                pipeline_title=heading[:64] if stages else "",
                pipeline_stages=stages,
                side_callout=SideCallout(
                    heading=heading[:42],
                    kpi_big=f"Step {step_idx}",
                    kpi_sub=f"{len(chosen_media)} visual(s)"
                    if chosen_media
                    else "Guided workflow",
                    bullets=bullets,
                ),
            )
        )

    if has_outro:
        scenes.append(
            TutorialSceneSpec(
                id="outro_automation",
                layout="code_and_cli_outro",
                badge="AUTOMATE & NEXT STEPS",
                title="Reproduce in Python & the Terminal",
                subtitle=f"Follow the full illustrated guide in {src.name}.",
                chapter_title="Automate in Python & CLI + Next Steps",
                narration=(
                    "Finally, you can reproduce and automate this workflow in Python or from the terminal "
                    f"with annolid-run. Check out the full written guide in {src.name} to try it yourself!"
                ),
                left_code=CodeCard(
                    title="Python Workflow",
                    code=python_code[:900]
                    or "# Import Annolid services directly in Python\nimport annolid\n",
                    footer_title="Key Highlights",
                    footer_lines=[f"• {h}" for h, _ in content_sections[:3]],
                ),
                right_code=CodeCard(
                    title="CLI Commands & Guide",
                    code=cli_code[:900]
                    or "# Run headlessly with annolid-run\nannolid-run --help\n",
                    footer_title="Written Documentation",
                    footer_lines=[
                        str(src.name),
                        "docs/tutorial_video_studio.md",
                        "Narrated via Annolid Voice Service",
                    ],
                ),
            )
        )

    slug = sanitize_scene_id(doc_title, fallback=src.stem)
    return TutorialVideoSpec(
        title=doc_title,
        brand=brand,
        output_filename=sanitize_output_filename(
            output_filename or f"annolid_{slug}_tutorial.mp4"
        ),
        scenes=scenes,
        publish=PublishConfig(
            youtube_titles=[
                f"{doc_title} (Step-by-Step Annolid Tutorial)",
                f"How to Use {doc_title} in Annolid — GUI & CLI Walkthrough",
            ],
            summary=_extract_narration(doc_title, intro_body),
            bullets=[h for h, _ in content_sections[:5]],
            resources=[
                f"Written Guide: {src.name}",
                "Annolid Repository: https://github.com/healthonrails/annolid",
            ],
            tags=[
                "annolid",
                "tutorial",
                "neuroscience",
                "computer vision",
                "open source",
            ],
            x_hashtags=["#Annolid", "#Neuroscience", "#OpenSource"],
        ),
    )


__all__: Sequence[str] = (
    "CodeCard",
    "ComparisonBar",
    "ComparisonPanel",
    "HighlightMetric",
    "LAYOUT_DESCRIPTIONS",
    "MediaAsset",
    "PipelineStage",
    "PublishConfig",
    "SUPPORTED_LAYOUTS",
    "SUPPORTED_MEDIA_FITS",
    "SUPPORTED_MEDIA_KINDS",
    "SUPPORTED_TAG_POSITIONS",
    "SUPPORTED_THEMES",
    "SideCallout",
    "SpotlightCallout",
    "TUTORIAL_VIDEO_SCHEMA_VERSION",
    "TutorialSceneSpec",
    "TutorialVideoSpec",
    "VoiceConfig",
    "build_starter_tutorial_spec",
    "collect_referenced_paths",
    "estimate_narration_duration_s",
    "load_tutorial_spec",
    "resolve_spec_asset_path",
    "sanitize_output_filename",
    "sanitize_scene_id",
    "save_tutorial_spec",
    "scaffold_tutorial_spec_from_markdown",
    "validate_tutorial_spec",
)
