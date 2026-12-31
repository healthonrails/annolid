"""Annolid Bot function tool for 3Blue1Brown / Andrew Ng concept explainer videos.

Enforces ``allowed_dir`` / ``allowed_read_roots`` on all storyboard, output, and
optional voice prompt paths before executing any read, preview, or render.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

from annolid.domain.explainer_video import (
    ExplainerStoryboardSpec,
    SUPPORTED_EXPLAINER_PALETTES,
    SUPPORTED_RIBBON_STYLES,
    TEMPLATE_DESCRIPTIONS,
    build_explainer_preset,
    collect_explainer_latex_expressions,
    collect_explainer_referenced_paths,
    generate_explainer_script,
    list_explainer_presets,
    load_explainer_storyboard,
    save_explainer_storyboard,
    validate_explainer_storyboard,
)
from annolid.services.explainer_storyboard import render_explainer_storyboard
from annolid.utils.atomic_io import atomic_write_text

from .common import _resolve_read_path, _resolve_write_path
from .function_base import FunctionTool


class AnnolidExplainerVideoTool(FunctionTool):
    """Scaffold, audit, preview, and render 3Blue1Brown / Andrew Ng explainer videos."""

    def __init__(
        self,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = tuple(allowed_read_roots or ())

    @property
    def name(self) -> str:
        return "annolid_explainer_video"

    @property
    def description(self) -> str:
        return (
            "Scaffold, audit (1-concept-per-step pedagogy + safe math syntax), "
            "preview (1s per-beat QA stills & contact sheets), and render 1080p "
            "3Blue1Brown / Andrew Ng concept explainer videos with equation anatomy, "
            "historical timelines, and live ValueTracker dynamics. "
            "Actions: 'list_templates', 'scaffold', 'validate', 'preview', 'render'."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "list_templates",
                        "scaffold",
                        "validate",
                        "preview",
                        "render",
                    ],
                    "description": "Operation to perform.",
                },
                "spec_path": {
                    "type": "string",
                    "description": "Path to explainer storyboard JSON/YAML.",
                },
                "out_path": {
                    "type": "string",
                    "description": "Destination storyboard path (for scaffold).",
                },
                "out_dir": {
                    "type": "string",
                    "description": "Output directory (for preview, render).",
                },
                "preset": {
                    "type": "string",
                    "enum": [
                        "softmax_3b1b",
                        "linear_transform",
                        "gradient_descent",
                        "concept_starter",
                    ],
                    "description": "Built-in pedagogical preset (for scaffold).",
                },
                "topic": {
                    "type": "string",
                    "description": "Optional topic title override (for scaffold).",
                },
                "palette": {
                    "type": "string",
                    "enum": list(SUPPORTED_EXPLAINER_PALETTES),
                    "description": "Board color palette (for scaffold).",
                },
                "write_script": {
                    "type": "boolean",
                    "description": "Also write a clean build_video.py driver next to storyboard (for scaffold).",
                },
                "per_beat": {
                    "type": "boolean",
                    "description": "Generate per-beat QA stills and scene contact sheets.",
                },
                "scenes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of scene IDs or 1-based indices for fast QA preview.",
                },
                "ribbon_style": {
                    "type": "string",
                    "enum": list(SUPPORTED_RIBBON_STYLES),
                    "description": "Top navigation style ('auto', 'tabs', 'chapters', 'acts', 'minimal').",
                },
                "ambient_motion": {
                    "type": "boolean",
                    "description": "Enable subtle drifting studio ambient lighting.",
                },
                "show_beat_rail": {
                    "type": "boolean",
                    "description": "Enable optional hairline spoken-beat progress rail along bottom edge (default: false).",
                },
                "include_intro": {
                    "type": "boolean",
                    "description": "Include shared animated opening title segment (default: true).",
                },
                "include_outro": {
                    "type": "boolean",
                    "description": "Include shared closing takeaways & YouTube end-screen segment (default: true).",
                },
                "bookend_music": {
                    "type": "boolean",
                    "description": "Play studio bumper music on shared intro/outro while keeping main content dry by default (default: true).",
                },
                "background_music": {
                    "type": "string",
                    "description": "Optional sidechain-ducked soundtrack ('documentary', 'sizzle', or WAV path).",
                },
                "video_encoder": {
                    "type": "string",
                    "enum": ["libx264", "videotoolbox", "auto"],
                    "description": "H.264 video encoder backend (default: libx264).",
                },
                "qa_only": {
                    "type": "boolean",
                    "description": "Generate QA stills & thumbnail only without encoding MP4.",
                },
                "reuse_voiceover": {
                    "type": "boolean",
                    "description": "Reuse cached per-beat WAVs and timeline when re-rendering.",
                },
                "silent": {
                    "type": "boolean",
                    "description": "Use deterministic silent audio timing.",
                },
                "profile": {
                    "type": "string",
                    "description": "Optional saved Annolid voice profile override.",
                },
                "engine": {
                    "type": "string",
                    "enum": ["auto", "pocket", "kokoro", "neutts", "gtts"],
                    "description": "Optional TTS engine override.",
                },
                "voice": {
                    "type": "string",
                    "description": "Optional voice ID override.",
                },
                "prompt_path": {
                    "type": "string",
                    "description": "Optional reference voice prompt WAV path override.",
                },
                "speed": {
                    "type": "number",
                    "minimum": 0.5,
                    "maximum": 2.0,
                    "description": "Optional narration speed multiplier.",
                },
                "lang": {
                    "type": "string",
                    "description": "Optional language code override (e.g. 'en-us', 'zh', 'ja', 'fr', 'de', 'es').",
                },
                "fps": {
                    "type": "integer",
                    "minimum": 10,
                    "maximum": 60,
                    "description": "Optional FPS override.",
                },
                "deep_verify": {
                    "type": "boolean",
                    "description": "Run deep FFmpeg quality gates (EBU R128, black/freeze/silence, A/V drift).",
                },
                "check_latex": {
                    "type": "boolean",
                    "description": "Verify every LaTeX expression parses cleanly in STIX mathtext (for validate).",
                },
                "check_tts": {
                    "type": "boolean",
                    "description": "Audit caption vs spoken TTS text, language lock, and pronunciation hazards (for validate).",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "Allow replacing an existing output MP4 (default: true for render).",
                },
            },
            "required": ["action"],
        }

    def _check_read(self, raw_path: str) -> Path:
        return _resolve_read_path(
            raw_path,
            allowed_dir=self._allowed_dir,
            allowed_read_roots=self._allowed_read_roots,
        )

    def _check_write(self, raw_path: str) -> Path:
        return _resolve_write_path(raw_path, allowed_dir=self._allowed_dir)

    def _validate_spec_read_boundaries(
        self, spec: ExplainerStoryboardSpec, *, base_dir: Path | None
    ) -> None:
        for field_name, resolved_path in collect_explainer_referenced_paths(
            spec, base_dir=base_dir
        ):
            try:
                self._check_read(str(resolved_path))
            except PermissionError as exc:
                raise PermissionError(
                    f"Storyboard field '{field_name}' references blocked path: {exc}"
                ) from exc

    async def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action") or "").strip().lower()
        try:
            if action == "list_templates":
                return json.dumps(
                    {
                        "ok": True,
                        "templates": [
                            {"name": k, "description": v}
                            for k, v in TEMPLATE_DESCRIPTIONS.items()
                        ],
                        "palettes": list(SUPPORTED_EXPLAINER_PALETTES),
                        "presets": list_explainer_presets(),
                    },
                    indent=2,
                    ensure_ascii=False,
                )

            if action == "scaffold":
                raw_out = str(kwargs.get("out_path") or "").strip()
                if not raw_out:
                    return json.dumps(
                        {"ok": False, "error": "out_path is required for scaffold."}
                    )
                out_path = self._check_write(raw_out)
                spec = build_explainer_preset(
                    preset=str(kwargs.get("preset") or "softmax_3b1b"),
                    topic=kwargs.get("topic"),
                    palette=str(kwargs.get("palette") or "3b1b_classic"),
                )
                written = save_explainer_storyboard(spec, out_path)
                script_path: Path | None = None
                if bool(kwargs.get("write_script", False)):
                    script_path = self._check_write(
                        str(out_path.parent / "build_video.py")
                    )
                    atomic_write_text(
                        script_path,
                        generate_explainer_script(written.name, title=spec.title),
                    )
                return json.dumps(
                    {
                        "ok": True,
                        "spec_path": str(written),
                        "script_path": str(script_path) if script_path else None,
                        "title": spec.title,
                        "palette": spec.palette,
                        "scenes_count": len(spec.scenes),
                        "scene_ids": [s.id for s in spec.scenes],
                    },
                    indent=2,
                    ensure_ascii=False,
                )

            if action == "validate":
                raw_spec = str(kwargs.get("spec_path") or "").strip()
                if not raw_spec:
                    return json.dumps(
                        {"ok": False, "error": "spec_path is required for validate."}
                    )
                spec_path = self._check_read(raw_spec)
                spec = load_explainer_storyboard(spec_path)
                self._validate_spec_read_boundaries(spec, base_dir=spec_path.parent)
                audit = validate_explainer_storyboard(spec)
                payload = {
                    "spec_path": str(spec_path),
                    "title": spec.title,
                    **audit.to_dict(),
                }
                if bool(kwargs.get("check_latex", False)):
                    from annolid.services.explainer_latex import (
                        check_latex_expression,
                    )

                    latex_issues: list[dict[str, str]] = []
                    for loc, tex in collect_explainer_latex_expressions(spec):
                        chk = check_latex_expression(tex)
                        if not chk["ok"]:
                            latex_issues.append(
                                {
                                    "location": loc,
                                    "tex": tex,
                                    "error": str(chk["error"]),
                                }
                            )
                    payload["latex_issues"] = latex_issues
                    payload["ok"] = bool(audit.ok) and not latex_issues
                if bool(kwargs.get("check_tts", False)):
                    from annolid.services.tts_pronunciation import (
                        audit_narration_pronunciation,
                    )

                    items = [
                        {
                            "id": f"{sc.id}/{b.id}",
                            "caption": b.caption,
                            "tts": b.tts,
                        }
                        for sc in spec.scenes
                        for b in sc.beats
                    ]
                    payload["tts_audit"] = audit_narration_pronunciation(
                        items,
                        lang=kwargs.get("lang"),
                        extra_pronunciations=spec.extra_pronunciations or None,
                    )
                return json.dumps(payload, indent=2, ensure_ascii=False)

            if action in ("preview", "render"):
                raw_spec = str(kwargs.get("spec_path") or "").strip()
                raw_out = str(kwargs.get("out_dir") or "").strip()
                if not raw_spec or not raw_out:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": f"spec_path and out_dir are required for {action}.",
                        }
                    )
                spec_path = self._check_read(raw_spec)
                out_dir = self._check_write(raw_out)
                spec = load_explainer_storyboard(spec_path)
                self._validate_spec_read_boundaries(spec, base_dir=spec_path.parent)
                prompt_raw = kwargs.get("prompt_path")
                prompt_checked = (
                    str(self._check_read(str(prompt_raw))) if prompt_raw else None
                )
                bgm_raw = kwargs.get("background_music")
                bgm_checked: str | None = None
                if bgm_raw is not None and str(bgm_raw).strip():
                    bgm_txt = str(bgm_raw).strip()
                    if bgm_txt.lower() in {"documentary", "sizzle", "none", "off"}:
                        bgm_checked = bgm_txt
                    else:
                        bgm_checked = str(self._check_read(bgm_txt))
                qa_only = action == "preview" or bool(kwargs.get("qa_only", False))
                silent = action == "preview" or bool(kwargs.get("silent", False))
                per_beat = bool(kwargs.get("per_beat", action == "preview"))
                raw_scenes = kwargs.get("scenes")
                qa_scenes = (
                    [str(s).strip() for s in raw_scenes if str(s).strip()]
                    if isinstance(raw_scenes, Sequence)
                    and not isinstance(raw_scenes, (str, bytes))
                    else None
                )

                res = await asyncio.to_thread(
                    render_explainer_storyboard,
                    spec_path,
                    out_dir,
                    qa_only=qa_only,
                    qa_per_beat=per_beat,
                    qa_scenes=qa_scenes,
                    reuse_voiceover=bool(kwargs.get("reuse_voiceover", False)),
                    silent=silent,
                    profile=kwargs.get("profile"),
                    engine=kwargs.get("engine"),
                    voice=kwargs.get("voice"),
                    prompt_path=prompt_checked,
                    speed=(
                        float(kwargs["speed"])
                        if kwargs.get("speed") is not None
                        else None
                    ),
                    lang=kwargs.get("lang"),
                    ribbon_style=kwargs.get("ribbon_style"),
                    ambient_motion=(
                        bool(kwargs["ambient_motion"])
                        if kwargs.get("ambient_motion") is not None
                        else None
                    ),
                    show_beat_rail=bool(kwargs.get("show_beat_rail", False)),
                    include_intro=(
                        bool(kwargs["include_intro"])
                        if kwargs.get("include_intro") is not None
                        else None
                    ),
                    include_outro=(
                        bool(kwargs["include_outro"])
                        if kwargs.get("include_outro") is not None
                        else None
                    ),
                    bookend_music=(
                        bool(kwargs["bookend_music"])
                        if kwargs.get("bookend_music") is not None
                        else None
                    ),
                    background_music=bgm_checked,
                    video_encoder=str(kwargs.get("video_encoder") or "libx264"),
                    fps=int(kwargs["fps"]) if kwargs.get("fps") is not None else None,
                    deep_verify=bool(kwargs.get("deep_verify", False)),
                    overwrite=bool(kwargs.get("overwrite", True)),
                )
                return json.dumps(res.to_dict(), indent=2, ensure_ascii=False)

            return json.dumps({"ok": False, "error": f"Unsupported action: {action!r}"})
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)})


__all__ = ["AnnolidExplainerVideoTool"]
