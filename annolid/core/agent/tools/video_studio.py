"""Annolid Bot function tool for guardrailed video QC, receipts, repurposing, and post-production.

Enforces ``allowed_dir`` / ``allowed_read_roots`` on every input video, captions
sidecar, bundle directory, receipt path, and destination output path before
invoking any FFmpeg operation.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

from annolid.domain.video_production import (
    PLATFORM_PRESETS,
    QUALITY_PROFILES,
    SUPPORTED_CAPTION_STYLES,
    SUPPORTED_FRAMING_MODES,
    list_platform_presets,
    list_quality_profiles,
)
from annolid.services.video_postprocess import (
    burn_captions,
    merge_videos,
    repurpose_chapters,
    repurpose_video,
    trim_silence,
)
from annolid.services.video_quality import (
    approve_video_receipt,
    run_video_quality_gates,
    verify_video_receipt,
)

from .common import _resolve_read_path, _resolve_write_path
from .function_base import FunctionTool


class AnnolidVideoStudioTool(FunctionTool):
    """Run guardrailed FFmpeg quality gates, verifiable receipts, repurposing, captions, silence trim, and clip merges."""

    def __init__(
        self,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = tuple(allowed_read_roots or ())

    @property
    def name(self) -> str:
        return "annolid_video_studio"

    @property
    def description(self) -> str:
        return (
            "Guardrailed post-production bench for Annolid videos: run deep FFmpeg quality "
            "gates (EBU R128 loudness, black/freeze/silence, A/V drift), repurpose videos or "
            "chapters to Shorts/TikTok/Reels/Square with platform safe-area previews and "
            "burned-in captions, trim dead-air silence, preflight-merge clips, and verify "
            "or approve SHA-256 video_receipt.json provenance files. "
            "Actions: 'list_presets', 'qc', 'repurpose', 'repurpose_chapters', "
            "'burn_captions', 'trim_silence', 'merge', 'verify_receipt', 'approve_receipt'."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "list_presets",
                        "qc",
                        "repurpose",
                        "repurpose_chapters",
                        "burn_captions",
                        "trim_silence",
                        "merge",
                        "verify_receipt",
                        "approve_receipt",
                    ],
                    "description": "Post-production or verification action to perform.",
                },
                "video_path": {
                    "type": "string",
                    "description": "Input video path (for qc, repurpose, burn_captions, trim_silence, optional for repurpose_chapters).",
                },
                "input_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered list of 2+ input video paths (for merge).",
                },
                "bundle_dir": {
                    "type": "string",
                    "description": "Tutorial/explainer output bundle directory (for repurpose_chapters).",
                },
                "output_path": {
                    "type": "string",
                    "description": "Destination MP4 path (for repurpose, burn_captions, trim_silence, merge).",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Destination directory (for repurpose_chapters).",
                },
                "captions_path": {
                    "type": "string",
                    "description": "Source .srt captions path (for burn_captions or optional for repurpose).",
                },
                "receipt_path": {
                    "type": "string",
                    "description": "Path to video_receipt.json (for verify_receipt, approve_receipt).",
                },
                "quality_profile": {
                    "type": "string",
                    "enum": sorted(QUALITY_PROFILES),
                    "description": "Quality gate profile (for qc).",
                },
                "platform": {
                    "type": "string",
                    "enum": sorted(PLATFORM_PRESETS),
                    "description": "Target platform preset (youtube_shorts, tiktok, instagram_reels, x_square, youtube_1080p).",
                },
                "framing": {
                    "type": "string",
                    "enum": list(SUPPORTED_FRAMING_MODES),
                    "description": "Reframing mode: letterbox_blur, center_crop, or motion_track.",
                },
                "start_s": {
                    "type": "number",
                    "minimum": 0,
                    "description": "Clip start timestamp in seconds (for repurpose).",
                },
                "end_s": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "description": "Clip end timestamp in seconds (for repurpose).",
                },
                "enforce_max_duration": {
                    "type": "boolean",
                    "description": "Clamp clip to platform max duration (default: true).",
                },
                "burn_captions": {
                    "type": "boolean",
                    "description": "Burn captions into platform safe area during repurpose.",
                },
                "caption_style": {
                    "type": "string",
                    "enum": list(SUPPORTED_CAPTION_STYLES),
                    "description": "Caption visual style: pill, minimal, or karaoke.",
                },
                "renderer": {
                    "type": "string",
                    "enum": ["auto", "pillow", "qt", "ffmpeg"],
                    "description": "Caption renderer (for burn_captions; thread-safe Pillow fallback when libass is unavailable).",
                },
                "title_banner": {
                    "type": "string",
                    "description": "Optional top title pill inside safe area (for repurpose).",
                },
                "scene_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific scene/chapter IDs (for repurpose_chapters).",
                },
                "max_clips": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum chapter clips when scene_ids is omitted.",
                },
                "noise_db": {
                    "type": "number",
                    "description": "Silence noise floor in dB (for trim_silence, default: -40).",
                },
                "min_silence_s": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "description": "Minimum silence span to cut in seconds (for trim_silence, default: 1.2).",
                },
                "pad_s": {
                    "type": "number",
                    "minimum": 0,
                    "description": "Speech padding around cuts in seconds (for trim_silence, default: 0.18).",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Preview silence cuts without encoding (for trim_silence).",
                },
                "transition": {
                    "type": "string",
                    "enum": ["none", "fade"],
                    "description": "Clip transition mode (for merge).",
                },
                "transition_s": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 5,
                    "description": "Crossfade duration in seconds (for merge).",
                },
                "width": {"type": "integer", "minimum": 16},
                "height": {"type": "integer", "minimum": 16},
                "fps": {"type": "number", "exclusiveMinimum": 0},
                "overwrite": {
                    "type": "boolean",
                    "description": "Allow replacing an existing output file (default: false — fail closed).",
                },
                "verify": {
                    "type": "boolean",
                    "description": "Run post-render FFmpeg quality gates (default: true).",
                },
                "check_inputs": {
                    "type": "boolean",
                    "description": "Also verify input SHA-256 digests (for verify_receipt).",
                },
                "reviewer": {
                    "type": "string",
                    "description": "Reviewer name/handle (for approve_receipt).",
                },
                "notes": {
                    "type": "string",
                    "description": "Human review notes (for approve_receipt).",
                },
                "status": {
                    "type": "string",
                    "enum": ["approved", "rejected", "pending"],
                    "description": "Review status (for approve_receipt).",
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

    async def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action") or "").strip().lower()
        try:
            if action == "list_presets":
                return json.dumps(
                    {
                        "ok": True,
                        "platforms": list_platform_presets(),
                        "quality_profiles": list_quality_profiles(),
                        "framing_modes": list(SUPPORTED_FRAMING_MODES),
                        "caption_styles": list(SUPPORTED_CAPTION_STYLES),
                    },
                    indent=2,
                    ensure_ascii=False,
                )

            if action == "qc":
                raw_vid = str(kwargs.get("video_path") or "").strip()
                if not raw_vid:
                    return json.dumps(
                        {"ok": False, "error": "video_path is required for qc."}
                    )
                vid = self._check_read(raw_vid)
                report = await asyncio.to_thread(
                    run_video_quality_gates,
                    vid,
                    profile=str(kwargs.get("quality_profile") or "youtube_standard"),
                )
                return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)

            if action == "repurpose":
                raw_vid = str(kwargs.get("video_path") or "").strip()
                raw_out = str(kwargs.get("output_path") or "").strip()
                if not raw_vid or not raw_out:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "video_path and output_path are required for repurpose.",
                        }
                    )
                vid = self._check_read(raw_vid)
                out = self._check_write(raw_out)
                raw_cap = str(kwargs.get("captions_path") or "").strip()
                cap = self._check_read(raw_cap) if raw_cap else None
                res = await asyncio.to_thread(
                    repurpose_video,
                    vid,
                    out,
                    platform=str(kwargs.get("platform") or "youtube_shorts"),
                    framing=kwargs.get("framing"),
                    start_s=float(kwargs.get("start_s") or 0.0),
                    end_s=(
                        float(kwargs["end_s"])
                        if kwargs.get("end_s") is not None
                        else None
                    ),
                    enforce_max_duration=bool(kwargs.get("enforce_max_duration", True)),
                    captions_srt_path=cap,
                    burn_captions=bool(kwargs.get("burn_captions", False)),
                    caption_style=str(kwargs.get("caption_style") or "pill"),
                    title_banner=str(kwargs.get("title_banner") or ""),
                    fps=int(kwargs["fps"]) if kwargs.get("fps") is not None else None,
                    overwrite=bool(kwargs.get("overwrite", False)),
                    verify=bool(kwargs.get("verify", True)),
                )
                return json.dumps(res, indent=2, ensure_ascii=False)

            if action == "repurpose_chapters":
                raw_bundle = str(kwargs.get("bundle_dir") or "").strip()
                if not raw_bundle:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "bundle_dir is required for repurpose_chapters.",
                        }
                    )
                bundle = self._check_read(raw_bundle)
                # Guard against symlinks inside bundle_dir escaping allowed read roots.
                for cand in (
                    bundle / "voiceover" / "timeline.json",
                    bundle / "voiceover" / "voiceover_manifest.json",
                    bundle / "captions.srt",
                    bundle / "voiceover" / "captions.srt",
                    *(
                        p
                        for p in sorted(bundle.glob("*.mp4"))
                        if not p.name.startswith(".")
                    ),
                ):
                    if cand.exists() or cand.is_symlink():
                        self._check_read(str(cand))
                raw_out_dir = str(kwargs.get("output_dir") or "").strip()
                out_dir = (
                    self._check_write(raw_out_dir)
                    if raw_out_dir
                    else self._check_write(
                        str(
                            bundle
                            / "repurposed"
                            / str(kwargs.get("platform") or "youtube_shorts")
                        )
                    )
                )
                raw_vid = str(kwargs.get("video_path") or "").strip()
                vid = self._check_read(raw_vid) if raw_vid else None
                res = await asyncio.to_thread(
                    repurpose_chapters,
                    bundle,
                    output_dir=out_dir,
                    video_path=vid,
                    platform=str(kwargs.get("platform") or "youtube_shorts"),
                    framing=kwargs.get("framing"),
                    scene_ids=list(kwargs.get("scene_ids") or ()),
                    max_clips=int(kwargs.get("max_clips") or 3),
                    burn_captions=bool(kwargs.get("burn_captions", True)),
                    caption_style=str(kwargs.get("caption_style") or "pill"),
                    overwrite=bool(kwargs.get("overwrite", False)),
                    verify=bool(kwargs.get("verify", True)),
                )
                return json.dumps(res, indent=2, ensure_ascii=False)

            if action == "burn_captions":
                raw_vid = str(kwargs.get("video_path") or "").strip()
                raw_cap = str(kwargs.get("captions_path") or "").strip()
                raw_out = str(kwargs.get("output_path") or "").strip()
                if not raw_vid or not raw_cap or not raw_out:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "video_path, captions_path, and output_path are required for burn_captions.",
                        }
                    )
                vid = self._check_read(raw_vid)
                cap = self._check_read(raw_cap)
                out = self._check_write(raw_out)
                res = await asyncio.to_thread(
                    burn_captions,
                    vid,
                    cap,
                    out,
                    platform=str(kwargs.get("platform") or "youtube_1080p"),
                    style=str(kwargs.get("caption_style") or "pill"),
                    renderer=str(kwargs.get("renderer") or "auto"),
                    overwrite=bool(kwargs.get("overwrite", False)),
                    verify=bool(kwargs.get("verify", True)),
                )
                return json.dumps(res, indent=2, ensure_ascii=False)

            if action == "trim_silence":
                raw_vid = str(kwargs.get("video_path") or "").strip()
                if not raw_vid:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "video_path is required for trim_silence.",
                        }
                    )
                vid = self._check_read(raw_vid)
                dry_run = bool(kwargs.get("dry_run", False))
                raw_out = str(kwargs.get("output_path") or "").strip()
                out = self._check_write(raw_out) if raw_out else None
                if not dry_run and out is None:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "output_path is required for trim_silence unless dry_run=true.",
                        }
                    )
                res = await asyncio.to_thread(
                    trim_silence,
                    vid,
                    out,
                    noise_db=float(kwargs.get("noise_db", -40.0)),
                    min_silence_s=float(kwargs.get("min_silence_s", 1.2)),
                    pad_s=float(kwargs.get("pad_s", 0.18)),
                    dry_run=dry_run,
                    overwrite=bool(kwargs.get("overwrite", False)),
                    verify=bool(kwargs.get("verify", True)),
                )
                return json.dumps(res, indent=2, ensure_ascii=False)

            if action == "merge":
                raw_inputs = list(kwargs.get("input_paths") or ())
                raw_out = str(kwargs.get("output_path") or "").strip()
                if len(raw_inputs) < 2 or not raw_out:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "At least 2 input_paths and output_path are required for merge.",
                        }
                    )
                checked_inputs = [self._check_read(str(p)) for p in raw_inputs]
                out = self._check_write(raw_out)
                res = await asyncio.to_thread(
                    merge_videos,
                    checked_inputs,
                    out,
                    width=int(kwargs["width"])
                    if kwargs.get("width") is not None
                    else None,
                    height=int(kwargs["height"])
                    if kwargs.get("height") is not None
                    else None,
                    fps=float(kwargs["fps"]) if kwargs.get("fps") is not None else None,
                    transition=str(kwargs.get("transition") or "none"),
                    transition_s=float(kwargs.get("transition_s", 0.4)),
                    overwrite=bool(kwargs.get("overwrite", False)),
                    verify=bool(kwargs.get("verify", True)),
                )
                return json.dumps(res, indent=2, ensure_ascii=False)

            if action == "verify_receipt":
                raw_rec = str(kwargs.get("receipt_path") or "").strip()
                if not raw_rec:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "receipt_path is required for verify_receipt.",
                        }
                    )
                rec = self._check_read(raw_rec)
                check_in = bool(kwargs.get("check_inputs", False))
                # Ensure all referenced receipt paths stay inside allowed roots.
                if rec.is_file():
                    rec_data = json.loads(rec.read_text(encoding="utf-8"))
                    groups = ("outputs", "inputs") if check_in else ("outputs",)
                    for group in groups:
                        for entry in rec_data.get(group) or ():
                            ep = str((entry or {}).get("path") or "").strip()
                            if not ep:
                                continue
                            cand = Path(ep).expanduser()
                            full = (
                                cand.resolve()
                                if cand.is_absolute()
                                else (rec.parent / cand).resolve()
                            )
                            self._check_read(str(full))
                res = await asyncio.to_thread(
                    verify_video_receipt,
                    rec,
                    check_inputs=check_in,
                )
                return json.dumps(res, indent=2, ensure_ascii=False)

            if action == "approve_receipt":
                raw_rec = str(kwargs.get("receipt_path") or "").strip()
                reviewer = str(kwargs.get("reviewer") or "").strip()
                if not raw_rec or not reviewer:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "receipt_path and reviewer are required for approve_receipt.",
                        }
                    )
                rec = self._check_write(raw_rec)
                res = await asyncio.to_thread(
                    approve_video_receipt,
                    rec,
                    reviewer=reviewer,
                    notes=str(kwargs.get("notes") or ""),
                    status=str(kwargs.get("status") or "approved"),
                )
                return json.dumps(res, indent=2, ensure_ascii=False)

            return json.dumps({"ok": False, "error": f"Unsupported action: {action!r}"})
        except PermissionError as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


__all__ = ["AnnolidVideoStudioTool"]
