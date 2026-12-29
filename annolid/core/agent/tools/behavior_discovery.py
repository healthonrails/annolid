"""Annolid Bot tools for paradigm discovery, morphological state discovery, and timeline refinement."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from annolid.domain.behavior_agent import TrackArtifact
from annolid.services.behavior_agent.boundary_refinement import (
    build_ethogram_hierarchy,
    load_behavior_segments_from_file,
    parse_behavior_segment_dicts,
    refine_segment_boundaries,
)
from annolid.services.behavior_agent.model_policy import (
    DEFAULT_POLICY,
    PRIVACY_POLICY,
)
from annolid.services.behavior_agent.visual_paradigm import discover_visual_paradigm
from annolid.services.behavior_agent.vlm_adapters import (
    build_configured_boundary_vlm_callable,
    build_configured_morphology_vlm_consolidator,
    build_configured_paradigm_vlm_callable,
    build_video_boundary_frame_loader,
)
from annolid.services.morphology_state_discovery import (
    EntityFrameObservation,
    discover_morphology_states_multi,
    load_entity_observations_from_source,
)
from annolid.utils.atomic_io import atomic_write_json

from .common import _resolve_read_path, _resolve_write_path
from .function_base import FunctionTool


def _parse_bounded_int(
    raw: Any,
    *,
    default: int,
    lo: int,
    hi: int,
    name: str,
) -> int:
    if raw is None:
        return default
    try:
        val = int(raw)
    except Exception as exc:
        raise ValueError(
            f"Parameter '{name}' must be an integer, got {raw!r}."
        ) from exc
    return max(lo, min(hi, val))


def _parse_finite_float(
    raw: Any,
    *,
    default: float,
    name: str,
    min_val: float | None = None,
) -> float:
    if raw is None:
        return default
    try:
        val = float(raw)
    except Exception as exc:
        raise ValueError(f"Parameter '{name}' must be a number, got {raw!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Parameter '{name}' must be finite, got {raw!r}.")
    if min_val is not None and val < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {val}.")
    return val


class BehaviorParadigmDiscoverTool(FunctionTool):
    """Discover behavioral paradigm, motion telemetry, and Q1-Q4 perception plan."""

    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = tuple(allowed_read_roots or ())

    @property
    def name(self) -> str:
        return "discover_behavior_paradigm"

    @property
    def description(self) -> str:
        return (
            "Run motion-stratified visual paradigm discovery on a behavioral video or "
            "context metadata, returning a typed cross-species ParadigmSpec with "
            "abstention checks and a Q1-Q4 Dual-System Perception Router plan."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "video_path": {
                    "type": "string",
                    "description": "Optional path to video file for motion-stratified keyframe sampling.",
                },
                "prompt": {
                    "type": "string",
                    "description": "Optional experimental description or user hint.",
                },
                "assay": {
                    "type": "string",
                    "description": "Optional explicit assay override or hint.",
                },
                "fps": {"type": "number"},
                "total_frames": {"type": "integer"},
                "max_samples": {"type": "integer", "minimum": 1, "maximum": 16},
                "manual_label_budget": {"type": "integer", "minimum": 0},
                "coat_identical": {"type": "boolean"},
                "has_cranial_implant_or_tether": {"type": "boolean"},
                "use_vlm": {
                    "type": "boolean",
                    "description": "If true, inspect the single contact sheet with Annolid's configured VLM.",
                },
                "llm_provider": {"type": "string"},
                "llm_model": {"type": "string"},
                "llm_profile": {"type": "string"},
                "privacy_sensitive": {"type": "boolean"},
                "output_json": {
                    "type": "string",
                    "description": "Optional path to write the ParadigmSpec JSON atomically.",
                },
            },
        }

    async def execute(self, **kwargs: Any) -> str:
        video_arg = str(kwargs.get("video_path") or "").strip()
        resolved_video: Path | None = None
        if video_arg:
            resolved_video = _resolve_read_path(
                video_arg,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )

        out_path_raw = str(kwargs.get("output_json") or "").strip()
        out_path: Path | None = None
        if out_path_raw:
            out_path = _resolve_write_path(out_path_raw, allowed_dir=self._allowed_dir)

        try:
            max_samples = _parse_bounded_int(
                kwargs.get("max_samples"), default=6, lo=1, hi=16, name="max_samples"
            )
            context: dict[str, Any] = {}
            for key in (
                "prompt",
                "assay",
                "coat_identical",
                "has_cranial_implant_or_tether",
            ):
                if kwargs.get(key) is not None:
                    context[key] = kwargs[key]
            if kwargs.get("fps") is not None:
                context["fps"] = _parse_finite_float(
                    kwargs.get("fps"), default=30.0, name="fps", min_val=0.0
                )
            if kwargs.get("total_frames") is not None:
                context["total_frames"] = _parse_bounded_int(
                    kwargs.get("total_frames"),
                    default=0,
                    lo=0,
                    hi=10_000_000,
                    name="total_frames",
                )
            if kwargs.get("manual_label_budget") is not None:
                context["manual_label_budget"] = _parse_bounded_int(
                    kwargs.get("manual_label_budget"),
                    default=0,
                    lo=0,
                    hi=1_000_000,
                    name="manual_label_budget",
                )

            vlm_cb = None
            if bool(kwargs.get("use_vlm", False)):
                policy = (
                    PRIVACY_POLICY
                    if bool(kwargs.get("privacy_sensitive", False))
                    else DEFAULT_POLICY
                )
                vlm_cb = build_configured_paradigm_vlm_callable(
                    provider=(
                        str(kwargs["llm_provider"]).strip()
                        if kwargs.get("llm_provider")
                        else None
                    ),
                    model=(
                        str(kwargs["llm_model"]).strip()
                        if kwargs.get("llm_model")
                        else None
                    ),
                    profile=(
                        str(kwargs["llm_profile"]).strip()
                        if kwargs.get("llm_profile")
                        else None
                    ),
                    policy=policy,
                )

            spec = discover_visual_paradigm(
                resolved_video,
                context=context,
                max_samples=max_samples,
                vlm_callable=vlm_cb,
            )
        except ValueError as exc:
            return json.dumps({"error": str(exc)})

        payload = spec.to_dict()
        if out_path is not None:
            atomic_write_json(out_path, payload, indent=2, ensure_ascii=False)
            payload["written_to"] = str(out_path)

        return json.dumps(payload, indent=2)


class MorphologyStateDiscoveryTool(FunctionTool):
    """Discover temporal morphological and deformation states from tracked shapes."""

    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = tuple(allowed_read_roots or ())

    @property
    def name(self) -> str:
        return "discover_morphology_states"

    @property
    def description(self) -> str:
        return (
            "Discover temporal morphological/deformation states per tracked entity "
            "using invariant 10-D shape-dynamics descriptors, exact SVD PCA, a "
            "statistical static-null gate, and BIC/Silhouette state selection."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source_path": {
                    "type": "string",
                    "description": "Path to a LabelMe JSON directory, *_annotations.ndjson store, or tracks NDJSON file.",
                },
                "observations": {
                    "type": "array",
                    "description": "Optional inline list of {entity_id, frame_index, polygon|bbox_xyxy} dicts.",
                    "items": {"type": "object"},
                },
                "include_zones": {
                    "type": "boolean",
                    "description": "Include static arena zone shapes when reading LabelMe annotations (default: false).",
                },
                "max_states": {"type": "integer", "minimum": 1, "maximum": 12},
                "static_null_threshold": {"type": "number", "minimum": 0.0},
                "min_silhouette": {"type": "number"},
                "min_dwell_frames": {"type": "integer", "minimum": 1},
                "use_vlm": {
                    "type": "boolean",
                    "description": "If true, consolidate discovered clusters with Annolid's configured LLM/VLM.",
                },
                "llm_provider": {"type": "string"},
                "llm_model": {"type": "string"},
                "llm_profile": {"type": "string"},
                "privacy_sensitive": {"type": "boolean"},
                "output_json": {
                    "type": "string",
                    "description": "Optional path to save discovered states JSON atomically.",
                },
            },
        }

    async def execute(self, **kwargs: Any) -> str:
        source_raw = str(kwargs.get("source_path") or "").strip()
        inline_obs = kwargs.get("observations")

        resolved_source: Path | None = None
        if source_raw:
            resolved_source = _resolve_read_path(
                source_raw,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )

        out_path_raw = str(kwargs.get("output_json") or "").strip()
        out_path: Path | None = None
        if out_path_raw:
            out_path = _resolve_write_path(out_path_raw, allowed_dir=self._allowed_dir)

        try:
            max_states = _parse_bounded_int(
                kwargs.get("max_states"), default=6, lo=1, hi=12, name="max_states"
            )
            static_null = _parse_finite_float(
                kwargs.get("static_null_threshold"),
                default=0.08,
                name="static_null_threshold",
                min_val=0.0,
            )
            min_sil = _parse_finite_float(
                kwargs.get("min_silhouette"), default=0.22, name="min_silhouette"
            )
            min_dwell = _parse_bounded_int(
                kwargs.get("min_dwell_frames"),
                default=3,
                lo=1,
                hi=1000,
                name="min_dwell_frames",
            )

            obs_by_entity: dict[str, list[EntityFrameObservation]] = {}
            if resolved_source is not None:
                obs_by_entity = load_entity_observations_from_source(
                    resolved_source,
                    include_zones=bool(kwargs.get("include_zones", False)),
                )
            elif isinstance(inline_obs, list) and inline_obs:
                for item in inline_obs:
                    if not isinstance(item, dict):
                        continue
                    eid = str(
                        item.get("entity_id") or item.get("label") or "entity"
                    ).strip()
                    try:
                        fidx = int(item.get("frame_index", item.get("frame", 0)))
                    except Exception:
                        continue
                    raw_poly = item.get("polygon") or item.get("points")
                    poly: tuple[tuple[float, float], ...] = ()
                    if isinstance(raw_poly, list) and len(raw_poly) >= 3:
                        pts: list[tuple[float, float]] = []
                        for p in raw_poly:
                            if isinstance(p, (list, tuple)) and len(p) >= 2:
                                try:
                                    x_v, y_v = float(p[0]), float(p[1])
                                    if math.isfinite(x_v) and math.isfinite(y_v):
                                        pts.append((x_v, y_v))
                                except Exception:
                                    continue
                        if len(pts) >= 3:
                            poly = tuple(pts)
                    raw_bbox = item.get("bbox_xyxy")
                    bbox = None
                    if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
                        try:
                            vals = [float(v) for v in raw_bbox]
                            if all(math.isfinite(v) for v in vals):
                                bbox = (vals[0], vals[1], vals[2], vals[3])
                        except Exception:
                            bbox = None
                    if not poly and bbox is None:
                        continue
                    obs_by_entity.setdefault(eid, []).append(
                        EntityFrameObservation(
                            entity_id=eid,
                            frame_index=fidx,
                            polygon=poly,
                            bbox_xyxy=bbox,
                        )
                    )
            else:
                return json.dumps(
                    {
                        "error": "Provide either 'source_path' or non-empty 'observations'."
                    }
                )

            vlm_cons = None
            if bool(kwargs.get("use_vlm", False)):
                policy = (
                    PRIVACY_POLICY
                    if bool(kwargs.get("privacy_sensitive", False))
                    else DEFAULT_POLICY
                )
                vlm_cons = build_configured_morphology_vlm_consolidator(
                    provider=(
                        str(kwargs["llm_provider"]).strip()
                        if kwargs.get("llm_provider")
                        else None
                    ),
                    model=(
                        str(kwargs["llm_model"]).strip()
                        if kwargs.get("llm_model")
                        else None
                    ),
                    profile=(
                        str(kwargs["llm_profile"]).strip()
                        if kwargs.get("llm_profile")
                        else None
                    ),
                    policy=policy,
                )

            results = discover_morphology_states_multi(
                obs_by_entity,
                max_states=max_states,
                static_null_threshold=static_null,
                min_silhouette=min_sil,
                min_dwell_frames=min_dwell,
                vlm_consolidator=vlm_cons,
            )
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            return json.dumps({"error": str(exc)})

        payload: dict[str, Any] = {
            "entity_count": len(results),
            "entities": {k: v.to_dict() for k, v in results.items()},
        }
        if out_path is not None:
            atomic_write_json(out_path, payload, indent=2, ensure_ascii=False)
            payload["written_to"] = str(out_path)

        return json.dumps(payload, indent=2)


class RefineBehaviorTimelineTool(FunctionTool):
    """Adaptively refine behavior bout boundaries and build a lossless ethogram hierarchy."""

    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = tuple(allowed_read_roots or ())

    @property
    def name(self) -> str:
        return "refine_behavior_timeline"

    @property
    def description(self) -> str:
        return (
            "Adaptively refine behavior segment onset/offset boundaries using "
            "timescale-scaled step-contrast gating and construct a lossless "
            "two-level ethogram hierarchy with biological contrast guardrails."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "segments": {
                    "type": "array",
                    "description": "List of {segment_id?, label, start_frame, end_frame, confidence?} dicts.",
                    "items": {"type": "object"},
                },
                "segments_path": {
                    "type": "string",
                    "description": "Optional JSON or NDJSON file containing segments.",
                },
                "artifacts_ndjson": {
                    "type": "string",
                    "description": "Optional TrackArtifact NDJSON path to compute kinematic step-contrast signal.",
                },
                "video_path": {
                    "type": "string",
                    "description": "Optional video path for zoomed VLM transition filmstrips when use_vlm=true.",
                },
                "frame_signal": {
                    "type": "object",
                    "description": "Optional {frame_index: activity_value} mapping.",
                },
                "assay_type": {"type": "string"},
                "fps": {"type": "number"},
                "temporal_regime": {
                    "type": "string",
                    "enum": [
                        "fast_kinematic",
                        "episodic_behavioral",
                        "slow_morphological",
                    ],
                },
                "enforce_protected_contrasts": {"type": "boolean"},
                "custom_mapping": {
                    "type": "object",
                    "description": "Optional fine_label -> coarse_category overrides.",
                },
                "use_vlm": {
                    "type": "boolean",
                    "description": "If true, escalate low-sharpness/low-confidence transitions to Annolid's VLM.",
                },
                "llm_provider": {"type": "string"},
                "llm_model": {"type": "string"},
                "llm_profile": {"type": "string"},
                "privacy_sensitive": {"type": "boolean"},
                "output_json": {
                    "type": "string",
                    "description": "Optional output path to save refined segments + hierarchy atomically.",
                },
            },
        }

    async def execute(self, **kwargs: Any) -> str:
        seg_path: Path | None = None
        if not isinstance(kwargs.get("segments"), list) and kwargs.get("segments_path"):
            seg_path = _resolve_read_path(
                str(kwargs["segments_path"]),
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )

        art_path: Path | None = None
        if kwargs.get("artifacts_ndjson"):
            art_path = _resolve_read_path(
                str(kwargs["artifacts_ndjson"]),
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )

        video_path: Path | None = None
        if kwargs.get("video_path"):
            video_path = _resolve_read_path(
                str(kwargs["video_path"]),
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )

        out_path_raw = str(kwargs.get("output_json") or "").strip()
        out_path: Path | None = None
        if out_path_raw:
            out_path = _resolve_write_path(out_path_raw, allowed_dir=self._allowed_dir)

        try:
            if isinstance(kwargs.get("segments"), list):
                raw_rows = [s for s in kwargs["segments"] if isinstance(s, dict)]
                segments = parse_behavior_segment_dicts(raw_rows)
            elif seg_path is not None:
                segments = load_behavior_segments_from_file(seg_path)
            else:
                return json.dumps(
                    {"error": "Provide non-empty 'segments' or 'segments_path'."}
                )

            if not segments:
                return json.dumps(
                    {"error": "Provide non-empty 'segments' or 'segments_path'."}
                )

            artifacts: list[TrackArtifact] = []
            if art_path is not None:
                from annolid.domain.behavior_agent import TaskPlan
                from annolid.services.behavior_agent.defaults import (
                    NDJSONPerceptionAdapter,
                )

                artifacts = NDJSONPerceptionAdapter(art_path).run(
                    art_path,
                    TaskPlan(assay_type=str(kwargs.get("assay_type") or "unknown")),
                )

            frame_signal = None
            if isinstance(kwargs.get("frame_signal"), dict):
                parsed_sig: dict[int, float] = {}
                for k, v in kwargs["frame_signal"].items():
                    f_val = _parse_finite_float(
                        v, default=0.0, name=f"frame_signal[{k}]"
                    )
                    parsed_sig[int(k)] = f_val
                frame_signal = parsed_sig

            fps = _parse_finite_float(
                kwargs.get("fps"), default=30.0, name="fps", min_val=0.001
            )

            vlm_cb = None
            frame_loader = (
                build_video_boundary_frame_loader(video_path)
                if video_path is not None
                else None
            )
            if bool(kwargs.get("use_vlm", False)):
                policy = (
                    PRIVACY_POLICY
                    if bool(kwargs.get("privacy_sensitive", False))
                    else DEFAULT_POLICY
                )
                vlm_cb = build_configured_boundary_vlm_callable(
                    provider=(
                        str(kwargs["llm_provider"]).strip()
                        if kwargs.get("llm_provider")
                        else None
                    ),
                    model=(
                        str(kwargs["llm_model"]).strip()
                        if kwargs.get("llm_model")
                        else None
                    ),
                    profile=(
                        str(kwargs["llm_profile"]).strip()
                        if kwargs.get("llm_profile")
                        else None
                    ),
                    policy=policy,
                )

            ref_res = refine_segment_boundaries(
                segments,
                artifacts=artifacts,
                frame_signal=frame_signal,
                fps=fps,
                temporal_regime=str(
                    kwargs.get("temporal_regime") or "episodic_behavioral"
                ),
                vlm_boundary_callable=vlm_cb,
                boundary_frame_loader=frame_loader,
            )
            hier_segments, hierarchy = build_ethogram_hierarchy(
                ref_res.segments,
                assay_type=str(kwargs.get("assay_type") or "unknown"),
                custom_mapping=(
                    kwargs.get("custom_mapping")
                    if isinstance(kwargs.get("custom_mapping"), dict)
                    else None
                ),
                enforce_protected_contrasts=bool(
                    kwargs.get("enforce_protected_contrasts", True)
                ),
            )
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            return json.dumps({"error": str(exc)})

        payload: dict[str, Any] = {
            "adaptive_half_window_frames": ref_res.adaptive_half_window_frames,
            "refined_boundary_count": ref_res.refined_boundary_count,
            "escalated_count": ref_res.escalated_count,
            "segments": [s.to_dict() for s in hier_segments],
            "refinement_records": [r.to_dict() for r in ref_res.records],
            "hierarchy": hierarchy.to_dict(),
        }
        if out_path is not None:
            atomic_write_json(out_path, payload, indent=2, ensure_ascii=False)
            payload["written_to"] = str(out_path)

        return json.dumps(payload, indent=2)


__all__ = [
    "BehaviorParadigmDiscoverTool",
    "MorphologyStateDiscoveryTool",
    "RefineBehaviorTimelineTool",
]
