"""Annolid Bot function tool for zero-shot VLM keypoint drafting & selective review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

from annolid.annotation.pose_schema import PoseSchema, get_pose_schema_preset
from annolid.services.vlm_keypoint_draft import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DISAGREEMENT_CUTOFF,
    KeypointDefinition,
    KeypointDraftConfig,
    TargetAnimalSpec,
    VLMModelSpec,
    evaluate_vlm_draft_against_reference,
    export_keypoint_draft_dataset,
    load_keypoint_definitions_from_schema,
    run_vlm_keypoint_draft_batch,
)
from annolid.utils.llm_settings import load_llm_settings, resolve_llm_config

from .common import _resolve_read_path, _resolve_write_path
from .function_base import FunctionTool


class VLMKeypointDraftTool(FunctionTool):
    """Draft animal pose keypoints zero-shot using VLMs with confidence & consensus review."""

    def __init__(
        self,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
        vlm_callable: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = tuple(allowed_read_roots or ())
        self._vlm_callable = vlm_callable

    @property
    def name(self) -> str:
        return "vlm_keypoint_draft"

    @property
    def description(self) -> str:
        return (
            "Draft anatomical animal pose keypoints zero-shot from plain-language descriptions "
            "using a Vision-Language Model (Kawakita 2026 / Keypoint Draft workflow), with "
            "calibrated PCK@10% confidence flagging, optional multi-model consensus, resumable "
            "batching, manual-edit preservation, reference calibration audit, and DeepLabCut / "
            "SLEAP / COCO export."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["draft", "audit", "export"],
                    "description": "Operation to perform: draft keypoints, audit against reference labels, or export drafted labels.",
                },
                "source_path": {
                    "type": "string",
                    "description": "Image file, image directory, video file (for draft), or drafted LabelMe directory (for audit/export).",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Output directory for drafted LabelMe JSONs / session manifest, or export destination path.",
                },
                "reference_dir": {
                    "type": "string",
                    "description": "Reference human-labeled LabelMe directory (required when action='audit').",
                },
                "preset": {
                    "type": "string",
                    "description": "Built-in PoseSchema preset name (e.g. 'Mouse CalMS21 / MARS (7 keypoints)', 'Mouse Mirror-Mouse Dual-View (14 keypoints)', 'Quadruped AP-10K (17 keypoints)').",
                },
                "pose_schema_path": {
                    "type": "string",
                    "description": "Optional path to a custom pose_schema.json / .yaml file.",
                },
                "keypoint_descriptions": {
                    "type": "object",
                    "description": "Optional mapping of keypoint name -> plain-language anatomical description.",
                    "additionalProperties": {"type": "string"},
                },
                "target_animal": {
                    "type": "string",
                    "description": "Optional plain-language description of the target animal (e.g. 'black-coated mouse').",
                },
                "instance_label": {
                    "type": "string",
                    "description": "Target instance name (default: 'animal').",
                },
                "provider": {
                    "type": "string",
                    "description": "Primary VLM provider (e.g. 'gemini', 'openai', 'anthropic', 'openrouter', 'ollama', 'antigravity_cli').",
                },
                "model": {
                    "type": "string",
                    "description": "Primary VLM model name (e.g. 'gemini-4-neon').",
                },
                "verifiers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional secondary verifier specs ('provider:model') for multi-model disagreement flagging.",
                },
                "confidence_threshold": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "description": "Flag keypoints below this self-reported confidence (default 0.70).",
                },
                "disagreement_cutoff": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "description": "Normalized diagonal distance cutoff for multi-model disagreement flagging (default 0.05).",
                },
                "coord_scale": {
                    "type": "string",
                    "enum": ["auto", "norm_1000", "pixels"],
                },
                "occlusion_policy": {
                    "type": "string",
                    "enum": [
                        "estimate_occluded",
                        "visible_or_out_of_frame",
                        "visible_occluded_unknown",
                    ],
                },
                "crop_from_shapes": {
                    "type": "boolean",
                    "description": "Crop around existing LabelMe polygon/box animal annotations before prompting.",
                },
                "sample_frames": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Number of frames to sample when source_path is a video (default 20).",
                },
                "pilot_limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional cap on number of frames for an early prompt-inspection pilot.",
                },
                "resume": {
                    "type": "boolean",
                    "description": "Resume an interrupted batch session (default true).",
                },
                "preserve_manual_edits": {
                    "type": "boolean",
                    "description": "Preserve human/manually verified keypoints on re-runs (default true).",
                },
                "export_format": {
                    "type": "string",
                    "enum": [
                        "deeplabcut_project",
                        "deeplabcut_csv",
                        "deeplabcut_h5",
                        "sleap_slp",
                        "coco_json",
                    ],
                },
                "exclude_unverified_flagged": {
                    "type": "boolean",
                },
            },
            "required": ["source_path"],
        }

    async def execute(
        self,
        source_path: str,
        action: str = "draft",
        output_dir: str | None = None,
        reference_dir: str | None = None,
        preset: str | None = None,
        pose_schema_path: str | None = None,
        keypoint_descriptions: dict[str, str] | None = None,
        target_animal: str = "",
        instance_label: str = "animal",
        provider: str | None = None,
        model: str | None = None,
        verifiers: list[str] | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        disagreement_cutoff: float = DEFAULT_DISAGREEMENT_CUTOFF,
        coord_scale: str = "auto",
        occlusion_policy: str = "estimate_occluded",
        crop_from_shapes: bool = False,
        sample_frames: int = 20,
        pilot_limit: int | None = None,
        resume: bool = True,
        preserve_manual_edits: bool = True,
        export_format: str = "deeplabcut_project",
        exclude_unverified_flagged: bool = False,
        **kwargs: Any,
    ) -> str:
        del kwargs
        try:
            act = str(action or "draft").strip().lower()
            src = _resolve_read_path(
                source_path,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )

            schema_obj: Optional[PoseSchema] = None
            resolved_schema: Optional[Path] = None
            if pose_schema_path:
                resolved_schema = _resolve_read_path(
                    pose_schema_path,
                    allowed_dir=self._allowed_dir,
                    allowed_read_roots=self._allowed_read_roots,
                )
                schema_obj = PoseSchema.load(resolved_schema)

            if act == "audit":
                if not reference_dir:
                    return json.dumps(
                        {"error": "reference_dir is required when action='audit'."},
                        ensure_ascii=False,
                    )
                ref = _resolve_read_path(
                    reference_dir,
                    allowed_dir=self._allowed_dir,
                    allowed_read_roots=self._allowed_read_roots,
                )
                report = evaluate_vlm_draft_against_reference(
                    src, ref, pose_schema=schema_obj
                )
                return json.dumps(report, ensure_ascii=False)

            if act == "export":
                if not output_dir:
                    return json.dumps(
                        {"error": "output_dir is required when action='export'."},
                        ensure_ascii=False,
                    )
                dst = _resolve_write_path(output_dir, allowed_dir=self._allowed_dir)
                res = export_keypoint_draft_dataset(
                    src,
                    dst,
                    target_format=export_format,
                    pose_schema_path=resolved_schema,
                    exclude_unverified_flagged=bool(exclude_unverified_flagged),
                )
                return json.dumps(res, ensure_ascii=False)

            # Default: action == "draft"
            out_path: Optional[Path] = None
            if output_dir:
                out_path = _resolve_write_path(
                    output_dir, allowed_dir=self._allowed_dir
                )
            elif self._allowed_dir is not None:
                # Ensure default output path stays within writable allowed_dir.
                default_out = (
                    src
                    if src.is_dir()
                    else src.parent / f"{src.stem}_vlm_keypoint_draft"
                )
                out_path = _resolve_write_path(
                    str(default_out), allowed_dir=self._allowed_dir
                )

            kp_defs: List[KeypointDefinition] = []
            if schema_obj is not None:
                kp_defs, schema_obj = load_keypoint_definitions_from_schema(schema_obj)
            elif preset:
                kp_defs, schema_obj = load_keypoint_definitions_from_schema(
                    get_pose_schema_preset(preset)
                )
            elif isinstance(keypoint_descriptions, dict) and keypoint_descriptions:
                kp_defs = [
                    KeypointDefinition(
                        name=str(k).strip(), description=str(v or "").strip()
                    )
                    for k, v in keypoint_descriptions.items()
                    if str(k).strip()
                ]
            else:
                kp_defs, schema_obj = load_keypoint_definitions_from_schema(
                    get_pose_schema_preset("Mouse CalMS21 / MARS (7 keypoints)")
                )

            if isinstance(keypoint_descriptions, dict) and keypoint_descriptions:
                overrides = {
                    str(k).strip(): str(v or "").strip()
                    for k, v in keypoint_descriptions.items()
                    if str(k).strip()
                }
                existing_names = {d.name for d in kp_defs}
                kp_defs = [
                    KeypointDefinition(
                        name=d.name,
                        description=overrides.get(d.name, d.description),
                    )
                    for d in kp_defs
                ]
                for k, v in overrides.items():
                    if k not in existing_names:
                        kp_defs.append(KeypointDefinition(name=k, description=v))

            settings = load_llm_settings()
            resolved_llm = resolve_llm_config(
                provider=provider, model=model, persist=False
            )
            prim_spec = VLMModelSpec(
                provider=str(provider or resolved_llm.provider or "gemini")
                .strip()
                .lower(),
                model=str(model or resolved_llm.model or "gemini-4-neon").strip(),
                coord_scale=str(coord_scale or "auto"),
            )
            ver_specs = [
                VLMModelSpec.parse(v, default_provider=prim_spec.provider)
                for v in (verifiers or ())
                if str(v or "").strip()
            ]
            targets = [
                TargetAnimalSpec(
                    instance_label=str(instance_label or "animal").strip() or "animal",
                    description=str(target_animal or "").strip(),
                )
            ]

            cfg = KeypointDraftConfig(
                keypoints=kp_defs,
                primary_model=prim_spec,
                verifiers=ver_specs,
                targets=targets,
                occlusion_policy=str(occlusion_policy or "estimate_occluded"),
                coord_scale=str(coord_scale or "auto"),
                confidence_threshold=float(confidence_threshold),
                disagreement_cutoff=float(disagreement_cutoff),
                crop_from_shapes=bool(crop_from_shapes),
                preserve_manual_edits=bool(preserve_manual_edits),
            )
            session = run_vlm_keypoint_draft_batch(
                src,
                cfg,
                output_dir=out_path,
                resume=bool(resume),
                pilot_limit=int(pilot_limit) if pilot_limit is not None else None,
                sample_frames=int(sample_frames),
                pose_schema=schema_obj,
                settings=settings,
                vlm_callable=self._vlm_callable,
            )
            review_items = session.review_queue(only_flagged=True)
            return json.dumps(
                {
                    "output_dir": session.output_dir,
                    "pose_schema_path": session.pose_schema_path,
                    "summary": session.summary_stats(),
                    "flagged_review_top20": [
                        item.to_dict() for item in review_items[:20]
                    ],
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)


__all__ = ["VLMKeypointDraftTool"]
