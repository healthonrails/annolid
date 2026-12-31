"""Annolid Bot function tool for creating, validating, rendering, and verifying tutorial videos.

Enforces ``allowed_dir`` / ``allowed_read_roots`` on both direct path arguments
and every indirect path referenced inside a storyboard JSON/YAML file
(``media[].path``, ``voice.prompt_path``, ``voice.manifest_path``).
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

from annolid.domain.tutorial_video import (
    SUPPORTED_THEMES,
    TutorialVideoSpec,
    build_starter_tutorial_spec,
    collect_referenced_paths,
    load_tutorial_spec,
    save_tutorial_spec,
    scaffold_tutorial_spec_from_markdown,
    validate_tutorial_spec,
)
from annolid.services.tutorial_video_service import (
    _resolve_manifest_relative_path,
    generate_publish_assets,
    list_tutorial_layouts,
    list_tutorial_themes,
    render_tutorial_video,
    verify_tutorial_video,
)

from .common import _resolve_read_path, _resolve_write_path
from .function_base import FunctionTool

_DEFAULT_RENDER_TUTORIAL_VIDEO = render_tutorial_video
_SEQUENCE_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})


class AnnolidTutorialVideoTool(FunctionTool):
    """Create, validate, render, verify, and package 1080p tutorial videos."""

    def __init__(
        self,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = tuple(allowed_read_roots or ())

    @property
    def name(self) -> str:
        return "annolid_tutorial_video"

    @property
    def description(self) -> str:
        return (
            "Scaffold, validate, render, verify, and publish narrated 1080p step-by-step "
            "tutorial videos using Annolid's shared Tutorial Video Studio and active Voice "
            "Service (Pocket/Kokoro/NeuTTS/gTTS). Actions: 'list_layouts', 'scaffold', "
            "'validate', 'render', 'verify', 'publish'."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "list_layouts",
                        "scaffold",
                        "validate",
                        "render",
                        "verify",
                        "publish",
                    ],
                    "description": "Operation to perform.",
                },
                "spec_path": {
                    "type": "string",
                    "description": "Path to storyboard JSON/YAML (for validate, render, publish).",
                },
                "out_path": {
                    "type": "string",
                    "description": "Destination storyboard path (for scaffold).",
                },
                "out_dir": {
                    "type": "string",
                    "description": "Output bundle directory (for render, publish).",
                },
                "from_doc": {
                    "type": "string",
                    "description": "Optional Markdown tutorial path to scaffold scenes/images/code from.",
                },
                "video_path": {
                    "type": "string",
                    "description": "Rendered MP4 video path (for verify).",
                },
                "manifest_path": {
                    "type": "string",
                    "description": "Optional explicit voiceover_manifest.json path (for publish).",
                },
                "title": {
                    "type": "string",
                    "description": "Tutorial title override (for scaffold).",
                },
                "brand": {
                    "type": "string",
                    "description": "Header brand watermark (for scaffold).",
                },
                "output_filename": {
                    "type": "string",
                    "description": "Single-segment output .mp4 filename (for scaffold).",
                },
                "theme": {
                    "type": "string",
                    "enum": list(SUPPORTED_THEMES),
                    "description": "Studio color theme (for scaffold).",
                },
                "max_scenes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum scenes extracted from Markdown (for scaffold).",
                },
                "reuse_voiceover": {
                    "type": "boolean",
                    "description": "Skip TTS and reuse existing voiceover/voiceover_manifest.json when re-rendering.",
                },
                "silent": {
                    "type": "boolean",
                    "description": "Render with deterministic silent stereo audio (fast layout dry-run).",
                },
                "silent_duration_s": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "description": "Fixed per-scene duration in seconds when silent=true.",
                },
                "profile": {
                    "type": "string",
                    "description": "Saved Annolid voice profile name.",
                },
                "engine": {
                    "type": "string",
                    "enum": ["auto", "pocket", "kokoro", "neutts", "gtts"],
                    "description": "TTS engine override (default: active Annolid PDF Speech setting).",
                },
                "voice": {
                    "type": "string",
                    "description": "Built-in voice ID override (e.g. 'marius', 'alba', 'af_sarah').",
                },
                "prompt_path": {
                    "type": "string",
                    "description": "Optional reference voice prompt WAV path override.",
                },
                "speed": {
                    "type": "number",
                    "minimum": 0.5,
                    "maximum": 2.0,
                    "description": "Narration speed multiplier override.",
                },
                "lang": {
                    "type": "string",
                    "description": "Language code override (e.g. 'en-us').",
                },
                "add_chimes": {
                    "type": "boolean",
                    "description": "Whether to add subtle scene transition chimes.",
                },
                "verify": {
                    "type": "boolean",
                    "description": "Run ffprobe + volumedetect verification after render (default: true).",
                },
                "deep_verify": {
                    "type": "boolean",
                    "description": "Run deep FFmpeg quality gates (EBU R128, black/freeze/silence, A/V drift).",
                },
                "quality_profile": {
                    "type": "string",
                    "enum": [
                        "youtube_standard",
                        "dark_lecture",
                        "shorts_social",
                        "cinema",
                        "silent_preview",
                    ],
                    "description": "Optional quality gate profile (for verify).",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "Allow replacing an existing output MP4 (default: true for render).",
                },
                "write_publish_copy": {
                    "type": "boolean",
                    "description": "Write youtube_description.txt, x_post.txt, and README.txt (default: true).",
                },
                "check_assets": {
                    "type": "boolean",
                    "description": "Verify referenced media files exist on disk during validate (default: true).",
                },
                "check_tts": {
                    "type": "boolean",
                    "description": "Audit caption vs spoken TTS text, language lock, and pronunciation hazards during validate.",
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

    def _validate_voiceover_manifest_boundaries(self, manifest_path: Path) -> None:
        resolved_manifest = self._check_read(str(manifest_path))
        if not resolved_manifest.is_file():
            return
        try:
            manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(manifest, dict):
            return
        vo_dir = resolved_manifest.parent
        for key in ("master_audio", "srt_file"):
            raw_rel = manifest.get(key)
            if not raw_rel:
                continue
            try:
                resolved_asset = _resolve_manifest_relative_path(
                    vo_dir, str(raw_rel), key
                )
            except ValueError as exc:
                raise PermissionError(
                    f"Voiceover manifest field '{key}' references blocked path: {exc}"
                ) from exc
            try:
                self._check_read(str(resolved_asset))
            except PermissionError as exc:
                raise PermissionError(
                    f"Voiceover manifest field '{key}' references blocked path: {exc}"
                ) from exc

    def _validate_spec_read_boundaries(
        self, spec: TutorialVideoSpec, *, base_dir: Path | None
    ) -> None:
        for field_name, resolved_path in collect_referenced_paths(
            spec, base_dir=base_dir
        ):
            try:
                checked = self._check_read(str(resolved_path))
            except PermissionError as exc:
                raise PermissionError(
                    f"Storyboard field '{field_name}' references blocked path: {exc}"
                ) from exc
            if field_name == "voice.manifest_path" and checked.is_file():
                self._validate_voiceover_manifest_boundaries(checked)
            elif checked.is_dir():
                for child in sorted(checked.iterdir()):
                    if child.suffix.lower() not in _SEQUENCE_IMAGE_EXTS:
                        continue
                    try:
                        self._check_read(str(child.resolve()))
                    except PermissionError as exc:
                        raise PermissionError(
                            f"Storyboard field '{field_name}' contains symlink/file outside allowed roots: {exc}"
                        ) from exc

    @staticmethod
    def _render_in_subprocess(
        spec_path: Path,
        out_dir: Path,
        *,
        reuse_voiceover: bool,
        silent: bool,
        silent_duration_s: float | None,
        profile: str | None,
        engine: str | None,
        voice: str | None,
        prompt_path: str | None,
        speed: float | None,
        lang: str | None,
        add_chimes: bool | None,
        verify: bool,
        deep_verify: bool,
        overwrite: bool,
        write_publish_copy: bool,
    ) -> str:
        cmd = [
            sys.executable,
            "-m",
            "annolid.engine.cli",
            "tutorial-video",
            "render",
            "--spec",
            str(spec_path),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
        if reuse_voiceover:
            cmd.append("--reuse-voiceover")
        if silent:
            cmd.append("--silent")
        if silent_duration_s is not None:
            cmd.extend(["--silent-duration", str(float(silent_duration_s))])
        if profile:
            cmd.extend(["--profile", str(profile)])
        if engine:
            cmd.extend(["--engine", str(engine)])
        if voice:
            cmd.extend(["--voice", str(voice)])
        if prompt_path:
            cmd.extend(["--prompt", str(prompt_path)])
        if speed is not None:
            cmd.extend(["--speed", str(float(speed))])
        if lang:
            cmd.extend(["--lang", str(lang)])
        if add_chimes is False:
            cmd.append("--no-chimes")
        if not verify:
            cmd.append("--no-verify")
        if deep_verify:
            cmd.append("--deep-verify")
        if not overwrite:
            cmd.append("--no-overwrite")
        if not write_publish_copy:
            cmd.append("--no-publish")

        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=1800,
            check=False,
        )
        stdout_text = (proc.stdout or "").strip()
        if proc.returncode != 0:
            err = (proc.stderr or stdout_text or f"exit code {proc.returncode}").strip()
            raise RuntimeError(f"Tutorial video render subprocess failed: {err}")
        if stdout_text:
            # CLI --json prints a JSON object as the final output block.
            json.loads(stdout_text)
            return stdout_text
        raise RuntimeError("Tutorial video render subprocess produced empty output.")

    async def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action") or "").strip().lower()
        try:
            if action == "list_layouts":
                return json.dumps(
                    {
                        "ok": True,
                        "layouts": list_tutorial_layouts(),
                        "themes": list_tutorial_themes(),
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
                raw_doc = str(kwargs.get("from_doc") or "").strip()
                if raw_doc:
                    doc_path = self._check_read(raw_doc)
                    spec = scaffold_tutorial_spec_from_markdown(
                        doc_path,
                        title=kwargs.get("title"),
                        brand=str(kwargs.get("brand") or "Annolid Tutorial"),
                        output_filename=kwargs.get("output_filename"),
                        max_scenes=int(kwargs.get("max_scenes", 8)),
                        asset_relative_to=out_path.parent,
                    )
                    self._validate_spec_read_boundaries(spec, base_dir=out_path.parent)
                else:
                    spec = build_starter_tutorial_spec(
                        title=str(
                            kwargs.get("title") or "Annolid Step-by-Step Walkthrough"
                        ),
                        brand=str(kwargs.get("brand") or "Annolid Tutorial"),
                        output_filename=kwargs.get("output_filename"),
                    )
                if kwargs.get("theme"):
                    spec.theme = str(kwargs["theme"])
                written = save_tutorial_spec(spec, out_path)
                return json.dumps(
                    {
                        "ok": True,
                        "spec_path": str(written),
                        "title": spec.title,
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
                spec = load_tutorial_spec(spec_path)
                self._validate_spec_read_boundaries(spec, base_dir=spec_path.parent)
                errors = validate_tutorial_spec(
                    spec,
                    base_dir=spec_path.parent,
                    check_assets=bool(kwargs.get("check_assets", True)),
                )
                payload: dict[str, Any] = {
                    "ok": len(errors) == 0,
                    "spec_path": str(spec_path),
                    "title": spec.title,
                    "scenes_count": len(spec.scenes),
                    "errors": errors,
                }
                if bool(kwargs.get("check_tts", False)):
                    from annolid.services.tts_pronunciation import (
                        audit_narration_pronunciation,
                    )

                    items = [
                        {
                            "id": sc.id,
                            "caption": sc.narration or sc.subtitle or sc.title,
                            "tts": sc.tts,
                        }
                        for sc in spec.scenes
                    ]
                    payload["tts_audit"] = audit_narration_pronunciation(
                        items,
                        lang=kwargs.get("lang") or spec.voice.lang,
                        extra_pronunciations=spec.voice.extra_pronunciations or None,
                        normalize=bool(spec.voice.normalize_pronunciations),
                    )
                return json.dumps(payload, indent=2, ensure_ascii=False)

            if action == "render":
                raw_spec = str(kwargs.get("spec_path") or "").strip()
                raw_out_dir = str(kwargs.get("out_dir") or "").strip()
                if not raw_spec or not raw_out_dir:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "spec_path and out_dir are required for render.",
                        }
                    )
                spec_path = self._check_read(raw_spec)
                out_dir = self._check_write(raw_out_dir)
                spec = load_tutorial_spec(spec_path)
                self._validate_spec_read_boundaries(spec, base_dir=spec_path.parent)

                reuse_vo = bool(kwargs.get("reuse_voiceover", False))
                if reuse_vo:
                    default_manifest = out_dir / "voiceover" / "voiceover_manifest.json"
                    if default_manifest.is_file():
                        self._validate_voiceover_manifest_boundaries(default_manifest)

                prompt_override = kwargs.get("prompt_path")
                if prompt_override:
                    prompt_override = str(self._check_read(str(prompt_override)))

                if (
                    render_tutorial_video is _DEFAULT_RENDER_TUTORIAL_VIDEO
                    and not getattr(sys, "frozen", False)
                ):
                    return await asyncio.to_thread(
                        self._render_in_subprocess,
                        spec_path,
                        out_dir,
                        reuse_voiceover=reuse_vo,
                        silent=bool(kwargs.get("silent", False)),
                        silent_duration_s=kwargs.get("silent_duration_s"),
                        profile=kwargs.get("profile"),
                        engine=kwargs.get("engine"),
                        voice=kwargs.get("voice"),
                        prompt_path=prompt_override,
                        speed=kwargs.get("speed"),
                        lang=kwargs.get("lang"),
                        add_chimes=kwargs.get("add_chimes"),
                        verify=bool(kwargs.get("verify", True)),
                        deep_verify=bool(kwargs.get("deep_verify", False)),
                        overwrite=bool(kwargs.get("overwrite", True)),
                        write_publish_copy=bool(kwargs.get("write_publish_copy", True)),
                    )

                res = await asyncio.to_thread(
                    render_tutorial_video,
                    spec_path,
                    out_dir,
                    reuse_voiceover=reuse_vo,
                    silent=bool(kwargs.get("silent", False)),
                    silent_scene_duration_s=kwargs.get("silent_duration_s"),
                    profile=kwargs.get("profile"),
                    engine=kwargs.get("engine"),
                    voice=kwargs.get("voice"),
                    prompt_path=prompt_override,
                    speed=kwargs.get("speed"),
                    lang=kwargs.get("lang"),
                    add_chimes=kwargs.get("add_chimes"),
                    verify=bool(kwargs.get("verify", True)),
                    deep_verify=bool(kwargs.get("deep_verify", False)),
                    overwrite=bool(kwargs.get("overwrite", True)),
                    write_publish_copy=bool(kwargs.get("write_publish_copy", True)),
                )
                return json.dumps(res.to_dict(), indent=2, ensure_ascii=False)

            if action == "verify":
                raw_video = str(kwargs.get("video_path") or "").strip()
                if not raw_video:
                    return json.dumps(
                        {"ok": False, "error": "video_path is required for verify."}
                    )
                video_path = self._check_read(raw_video)
                q_profile = kwargs.get("quality_profile")
                deep = bool(kwargs.get("deep_verify", False)) or bool(q_profile)
                report = await asyncio.to_thread(
                    verify_tutorial_video,
                    video_path,
                    quality_profile=q_profile,
                    deep_checks=deep,
                )
                return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)

            if action == "publish":
                raw_spec = str(kwargs.get("spec_path") or "").strip()
                raw_out_dir = str(kwargs.get("out_dir") or "").strip()
                if not raw_spec or not raw_out_dir:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "spec_path and out_dir are required for publish.",
                        }
                    )
                spec_path = self._check_read(raw_spec)
                out_dir = self._check_write(raw_out_dir)
                spec = load_tutorial_spec(spec_path)
                self._validate_spec_read_boundaries(spec, base_dir=spec_path.parent)

                raw_manifest = str(kwargs.get("manifest_path") or "").strip()
                manifest_path = (
                    self._check_read(raw_manifest)
                    if raw_manifest
                    else (out_dir / "voiceover" / "voiceover_manifest.json")
                )
                if manifest_path.is_file():
                    self._check_read(str(manifest_path))
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    timings = [
                        (float(c["start_s"]), float(c["end_s"]))
                        for c in manifest.get("clips") or []
                    ]
                    voice_desc = str(manifest.get("description") or "")
                else:
                    cursor = 0.0
                    timings = []
                    for sc in spec.scenes:
                        dur = float(sc.duration_s) if sc.duration_s else 8.0
                        timings.append((cursor, cursor + dur))
                        cursor += dur
                    voice_desc = ""

                pub = generate_publish_assets(
                    spec,
                    timings,
                    out_dir,
                    voice_description=voice_desc,
                    spec_filename=spec_path.name,
                )
                return json.dumps(
                    {
                        "ok": True,
                        "youtube_description_path": str(pub.youtube_description_path),
                        "x_post_path": str(pub.x_post_path),
                        "readme_path": str(pub.readme_path),
                        "chapters": pub.chapters,
                    },
                    indent=2,
                    ensure_ascii=False,
                )

            return json.dumps({"ok": False, "error": f"Unknown action: {action!r}"})
        except PermissionError as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
