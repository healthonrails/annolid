from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from annolid.postprocessing._identity_common import (
    TRACK_ID_KEYS,
    FolderInspectionSummary,
    coerce_id_like,
    compute_shape_geometry,
    distance,
    frame_number_from_name,
    inspect_annotation_folder,
    is_truthy,
    is_whole_instance_shape,
    load_annotation_frames,
    normalize_frame_bounds,
    normalize_id,
    normalize_text,
    partition_parent_remaps,
    persist_updated_frames,
    polygon_area,
    remap_child_shapes,
    safe_float,
    shape_instance_label,
    shape_track_id,
    write_json_atomic,
)
from annolid.postprocessing.zone_schema import (
    ZoneShapeSpec,
    load_zone_shapes,
    zone_shape_covers_points_xy,
    zone_shape_distances_to_points_xy,
)
from annolid.utils.annotation_store import AnnotationStore


SUPPORTED_OPERATORS: frozenset[str] = frozenset(
    {
        "eq",
        "==",
        "ne",
        "!=",
        "gt",
        ">",
        "gte",
        ">=",
        "lt",
        "<",
        "lte",
        "<=",
        "in",
        "not_in",
    }
)

_BUILTIN_METRIC_ALIASES: Mapping[str, str] = {
    "centroid_x": "x",
    "centroid_y": "y",
}

_KNOWN_AGGREGATE_ZONE_METRICS: frozenset[str] = frozenset(
    {
        "zone.inside.neutral_transit",
        "zone.distance.neutral_transit",
        "zone.inside.stim_chamber",
        "zone.distance.stim_chamber",
    }
)


# Backward-compatible aliases for internal helpers referenced by legacy callers.
_normalize_text = normalize_text
_is_truthy = is_truthy
_frame_number_from_name = frame_number_from_name
_safe_float = safe_float
_normalize_id = normalize_id
_shape_track_id = shape_track_id
_shape_instance_label = shape_instance_label
_polygon_area = polygon_area
_write_json_atomic = write_json_atomic
_distance = distance


def _zone_kind_token(zone: ZoneShapeSpec) -> str:
    token = normalize_text(zone.zone_kind).lower()
    return token or "custom"


def _zone_role_token(zone: ZoneShapeSpec) -> str:
    token = normalize_text(zone.occupant_role).lower()
    return token or "unknown"


def _zone_tags(zone: ZoneShapeSpec) -> set[str]:
    flags = dict(zone.flags or {})
    tags = flags.get("tags")
    if isinstance(tags, str):
        return {part.strip().lower() for part in tags.split(",") if part.strip()}
    if isinstance(tags, (list, tuple, set)):
        return {
            normalize_text(item).lower()
            for item in tags
            if normalize_text(item).strip()
        }
    return set()


def _zone_is_neutral_transit(zone: ZoneShapeSpec) -> bool:
    flags = dict(zone.flags or {})
    if is_truthy(flags.get("neutral_zone")):
        return True
    kind = _zone_kind_token(zone)
    role = _zone_role_token(zone)
    tags = _zone_tags(zone)
    if role == "neutral":
        return True
    if kind in {"connector_tube", "tube", "tunnel", "passage"}:
        return True
    return bool({"neutral", "tube", "connector_tube", "transit"} & tags)


def _zone_is_stim_chamber(zone: ZoneShapeSpec) -> bool:
    return _zone_kind_token(zone) == "chamber" and _zone_role_token(zone) == "stim"


def _shape_centroid_and_area(
    shape: Mapping[str, Any],
) -> tuple[tuple[float, float] | None, float]:
    geom = compute_shape_geometry(shape)
    return geom.centroid, float(geom.area)


@dataclass(frozen=True)
class MetricCondition:
    metric: str
    op: str
    value: Any

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MetricCondition":
        return cls(
            metric=normalize_text(payload.get("metric")),
            op=normalize_text(payload.get("op")).lower(),
            value=payload.get("value"),
        )


@dataclass(frozen=True)
class EvidenceRule:
    name: str
    assign_label: str
    conditions: tuple[MetricCondition, ...]
    min_streak_frames: int = 1
    priority: int = 0
    apply_to_labels: tuple[str, ...] = ()
    apply_to_track_ids: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EvidenceRule":
        conditions_payload = payload.get("conditions") or []
        conditions: list[MetricCondition] = []
        if isinstance(conditions_payload, Sequence) and not isinstance(
            conditions_payload, (str, bytes)
        ):
            for item in conditions_payload:
                if isinstance(item, Mapping):
                    conditions.append(MetricCondition.from_dict(item))
        return cls(
            name=normalize_text(payload.get("name"))
            or normalize_text(payload.get("assign_label"))
            or "rule",
            assign_label=normalize_text(payload.get("assign_label")),
            conditions=tuple(conditions),
            min_streak_frames=max(1, int(payload.get("min_streak_frames", 1))),
            priority=int(payload.get("priority", 0)),
            apply_to_labels=tuple(
                normalize_text(item)
                for item in (payload.get("apply_to_labels") or [])
                if normalize_text(item)
            ),
            apply_to_track_ids=tuple(
                normalize_id(item)
                for item in (payload.get("apply_to_track_ids") or [])
                if normalize_id(item)
            ),
        )


@dataclass(frozen=True)
class GovernorPolicy:
    rules: tuple[EvidenceRule, ...]
    metric_aliases: dict[str, str] = field(default_factory=dict)
    ambiguity_conditions: tuple[MetricCondition, ...] = ()
    interesting_labels: tuple[str, ...] = ()
    interesting_track_ids: tuple[str, ...] = ()
    max_backtrack_frames: int = 500
    max_forward_gap_frames: int = 1
    min_correction_span_frames: int = 1
    canonical_track_ids: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GovernorPolicy":
        rules_payload = payload.get("rules") or []
        if not isinstance(rules_payload, Sequence) or isinstance(
            rules_payload, (str, bytes)
        ):
            raise ValueError("'rules' must be a list of rule objects.")
        rules: list[EvidenceRule] = []
        for item in rules_payload:
            if isinstance(item, Mapping):
                rule = EvidenceRule.from_dict(item)
                if rule.assign_label and rule.conditions:
                    rules.append(rule)
        raw_aliases = payload.get("metric_aliases") or {}
        if not isinstance(raw_aliases, Mapping):
            raise ValueError("'metric_aliases' must be a JSON object.")
        aliases = {
            normalize_text(key): normalize_text(value)
            for key, value in raw_aliases.items()
            if normalize_text(key) and normalize_text(value)
        }
        ambiguity_payload = payload.get("ambiguity_conditions") or []
        if not isinstance(ambiguity_payload, Sequence) or isinstance(
            ambiguity_payload, (str, bytes)
        ):
            raise ValueError("'ambiguity_conditions' must be a list of conditions.")
        ambiguity_conditions: list[MetricCondition] = []
        for item in ambiguity_payload:
            if isinstance(item, Mapping):
                ambiguity_conditions.append(MetricCondition.from_dict(item))
        raw_canonical = payload.get("canonical_track_ids") or {}
        if not isinstance(raw_canonical, Mapping):
            raise ValueError("'canonical_track_ids' must be a JSON object.")
        canonical_track_ids = {
            normalize_text(label): normalize_id(track_id)
            for label, track_id in raw_canonical.items()
            if normalize_text(label) and normalize_id(track_id)
        }
        return cls(
            rules=tuple(rules),
            metric_aliases=aliases,
            ambiguity_conditions=tuple(ambiguity_conditions),
            interesting_labels=tuple(
                normalize_text(item)
                for item in (payload.get("interesting_labels") or [])
                if normalize_text(item)
            ),
            interesting_track_ids=tuple(
                normalize_id(item)
                for item in (payload.get("interesting_track_ids") or [])
                if normalize_id(item)
            ),
            max_backtrack_frames=max(0, int(payload.get("max_backtrack_frames", 500))),
            max_forward_gap_frames=max(
                0, int(payload.get("max_forward_gap_frames", 1))
            ),
            min_correction_span_frames=max(
                1, int(payload.get("min_correction_span_frames", 1))
            ),
            canonical_track_ids=canonical_track_ids,
        )


@dataclass(frozen=True)
class PolicyValidationReport:
    """Validation errors and advisory warnings for a GovernorPolicy."""

    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.errors


def _resolve_metric_alias(
    metric: str,
    aliases: Mapping[str, str],
) -> tuple[str, bool]:
    """Follow alias chains with cycle detection; return ``(resolved, has_cycle)``."""
    token = normalize_text(metric)
    if not token:
        return "", False
    visited: set[str] = {token}
    while token in aliases:
        target = normalize_text(aliases[token])
        if not target or target == token:
            break
        if target in visited:
            return token, True
        visited.add(target)
        token = target
    return _BUILTIN_METRIC_ALIASES.get(token, token), False


def validate_governor_policy(
    policy: GovernorPolicy | Mapping[str, Any],
    *,
    zone_specs: Sequence[ZoneShapeSpec] | None = None,
    zone_file_provided: bool | None = None,
) -> PolicyValidationReport:
    """Validate a governor policy dict or ``GovernorPolicy`` before execution."""
    errors: list[str] = []
    warnings: list[str] = []

    raw_mapping: Mapping[str, Any] | None = None
    if isinstance(policy, GovernorPolicy):
        parsed = policy
    elif isinstance(policy, Mapping):
        raw_mapping = policy
        raw_rules = policy.get("rules")
        if not isinstance(raw_rules, Sequence) or isinstance(raw_rules, (str, bytes)):
            return PolicyValidationReport(
                errors=("Policy 'rules' must be a non-empty list of rule objects.",)
            )
        for idx, item in enumerate(raw_rules):
            if not isinstance(item, Mapping):
                errors.append(f"Rule #{idx + 1} must be a JSON object.")
                continue
            r_name = normalize_text(item.get("name")) or f"rule #{idx + 1}"
            if not normalize_text(item.get("assign_label")):
                errors.append(f"Rule '{r_name}' is missing 'assign_label'.")
            conds = item.get("conditions")
            if (
                not isinstance(conds, Sequence)
                or isinstance(conds, (str, bytes))
                or not conds
            ):
                errors.append(f"Rule '{r_name}' must define at least one condition.")
        try:
            parsed = GovernorPolicy.from_dict(policy)
        except Exception as exc:
            errors.append(str(exc))
            return PolicyValidationReport(
                errors=tuple(errors), warnings=tuple(warnings)
            )
    else:
        return PolicyValidationReport(
            errors=("Policy must be a GovernorPolicy or mapping.",)
        )

    if not parsed.rules and not errors:
        errors.append("Governor policy has no valid rules.")

    # Check alias cycles.
    for alias_name in sorted(parsed.metric_aliases):
        _, cyclic = _resolve_metric_alias(alias_name, parsed.metric_aliases)
        if cyclic:
            errors.append(f"Metric alias '{alias_name}' contains a cycle.")

    zone_names = {z.display_label for z in (zone_specs or ())}
    zone_kinds = {_zone_kind_token(z) for z in (zone_specs or ())}
    zone_roles = {_zone_role_token(z) for z in (zone_specs or ())}
    has_zones = bool(zone_specs) if zone_specs is not None else bool(zone_file_provided)
    referenced_zone_metrics: set[str] = set()
    seen_rule_names: set[str] = set()

    def _validate_condition(cond: MetricCondition, context: str) -> None:
        if not cond.metric:
            errors.append(f"{context} has a condition with an empty metric name.")
            return
        if cond.op not in SUPPORTED_OPERATORS:
            errors.append(
                f"{context} uses unsupported operator '{cond.op}' for metric "
                f"'{cond.metric}'. Supported: {', '.join(sorted(SUPPORTED_OPERATORS))}."
            )
        if cond.op in {"in", "not_in"} and (
            not isinstance(cond.value, (list, tuple, set, frozenset))
        ):
            errors.append(
                f"{context} operator '{cond.op}' for metric '{cond.metric}' "
                "requires a list value."
            )
        resolved, cyclic = _resolve_metric_alias(cond.metric, parsed.metric_aliases)
        if cyclic:
            errors.append(
                f"{context} metric '{cond.metric}' resolves through a cyclic alias."
            )
            return
        if resolved.startswith("zone."):
            referenced_zone_metrics.add(resolved)
            if zone_specs is not None:
                if resolved in _KNOWN_AGGREGATE_ZONE_METRICS:
                    pass
                elif resolved.startswith("zone.inside.") or resolved.startswith(
                    "zone.distance."
                ):
                    zname = resolved.split(".", 2)[2]
                    if zname not in zone_names:
                        warnings.append(
                            f"{context} references zone '{zname}' which was not found "
                            f"in the loaded zone file (available: {sorted(zone_names) or 'none'})."
                        )
                elif resolved.startswith("zone.inside_kind.") or resolved.startswith(
                    "zone.distance_kind."
                ):
                    zkind = resolved.split(".", 2)[2]
                    if zkind not in zone_kinds:
                        warnings.append(
                            f"{context} references zone kind '{zkind}' not present in loaded zones."
                        )
                elif resolved.startswith("zone.inside_role.") or resolved.startswith(
                    "zone.distance_role."
                ):
                    zrole = resolved.split(".", 2)[2]
                    if zrole not in zone_roles:
                        warnings.append(
                            f"{context} references zone role '{zrole}' not present in loaded zones."
                        )

    for idx, rule in enumerate(parsed.rules):
        context = f"Rule '{rule.name}'"
        if rule.name in seen_rule_names:
            warnings.append(
                f"Duplicate rule name '{rule.name}' (rule #{idx + 1}); consider unique names for clearer reports."
            )
        seen_rule_names.add(rule.name)
        if not rule.assign_label:
            errors.append(f"{context} is missing 'assign_label'.")
        if not rule.conditions:
            errors.append(f"{context} must define at least one condition.")
        if (
            rule.apply_to_labels
            and len(rule.apply_to_labels) == 1
            and rule.apply_to_labels[0] == rule.assign_label
        ):
            warnings.append(
                f"{context} only applies to label '{rule.assign_label}' which equals "
                "its assign_label, so it can never propose a relabel."
            )
        for cond in rule.conditions:
            _validate_condition(cond, context)

    for cond in parsed.ambiguity_conditions:
        _validate_condition(cond, "ambiguity_conditions")

    if referenced_zone_metrics and not has_zones:
        warnings.append(
            "Policy references zone metrics "
            f"({', '.join(sorted(referenced_zone_metrics)[:4])}) "
            "but no zone file is loaded."
        )

    if raw_mapping is not None:
        known_keys = {
            "rules",
            "metric_aliases",
            "ambiguity_conditions",
            "interesting_labels",
            "interesting_track_ids",
            "max_backtrack_frames",
            "max_forward_gap_frames",
            "min_correction_span_frames",
            "canonical_track_ids",
        }
        unknown_keys = sorted(set(raw_mapping.keys()) - known_keys)
        if unknown_keys:
            warnings.append(
                f"Unrecognized top-level policy key(s): {', '.join(unknown_keys)}."
            )

    return PolicyValidationReport(errors=tuple(errors), warnings=tuple(warnings))


@dataclass
class _Observation:
    frame_number: int
    json_path: Path
    shape_index: int
    track_id: str
    observed_label: str
    centroid: tuple[float, float] | None
    area: float
    width: float = 0.0
    height: float = 0.0
    aspect_ratio: float | None = None
    features: dict[str, Any] = field(default_factory=dict)
    evidence_label: str = ""
    evidence_rule: str = ""
    evidence_min_streak: int = 1


@dataclass(frozen=True)
class IdentityCorrection:
    track_id: str
    frame_start: int
    frame_end: int
    observed_label: str
    corrected_label: str
    rule_name: str
    rule_frame_start: int
    rule_frame_end: int
    observation_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "frame_start": int(self.frame_start),
            "frame_end": int(self.frame_end),
            "observed_label": self.observed_label,
            "corrected_label": self.corrected_label,
            "rule_name": self.rule_name,
            "rule_frame_start": int(self.rule_frame_start),
            "rule_frame_end": int(self.rule_frame_end),
            "observation_count": int(self.observation_count),
        }


def correction_to_dict(correction: IdentityCorrection) -> dict[str, Any]:
    """Serialize an ``IdentityCorrection`` into its canonical JSON dict shape."""
    return correction.to_dict()


def merge_contiguous_corrections(
    corrections: Sequence[IdentityCorrection],
) -> list[IdentityCorrection]:
    """Coalesce adjacent single-frame/span corrections with identical repair semantics."""
    if not corrections:
        return []
    ordered = sorted(
        corrections,
        key=lambda c: (
            c.track_id,
            c.rule_name,
            c.observed_label,
            c.corrected_label,
            int(c.frame_start),
            int(c.frame_end),
        ),
    )
    merged: list[IdentityCorrection] = []
    for corr in ordered:
        if (
            merged
            and merged[-1].track_id == corr.track_id
            and merged[-1].observed_label == corr.observed_label
            and merged[-1].corrected_label == corr.corrected_label
            and merged[-1].rule_name == corr.rule_name
            and int(corr.frame_start) <= int(merged[-1].frame_end) + 1
        ):
            prev = merged[-1]
            merged[-1] = IdentityCorrection(
                track_id=prev.track_id,
                frame_start=min(int(prev.frame_start), int(corr.frame_start)),
                frame_end=max(int(prev.frame_end), int(corr.frame_end)),
                observed_label=prev.observed_label,
                corrected_label=prev.corrected_label,
                rule_name=prev.rule_name,
                rule_frame_start=min(
                    int(prev.rule_frame_start), int(corr.rule_frame_start)
                ),
                rule_frame_end=max(int(prev.rule_frame_end), int(corr.rule_frame_end)),
                observation_count=int(prev.observation_count)
                + int(corr.observation_count),
            )
        else:
            merged.append(corr)
    merged.sort(key=lambda c: (int(c.frame_start), c.track_id, c.rule_name))
    return merged


@dataclass(frozen=True)
class IdentityGovernorResult:
    annotation_dir: Path
    dry_run: bool
    scanned_files: int
    scanned_observations: int
    proposed_corrections: tuple[IdentityCorrection, ...]
    updated_files: int
    updated_shapes: int
    report_path: Path
    mode: str = "governor"
    warnings: tuple[str, ...] = ()
    quality_event_counts: Mapping[str, int] = field(default_factory=dict)
    quality_events: tuple[Mapping[str, Any], ...] = ()
    stats: Mapping[str, int] = field(default_factory=dict)


class IdentityGovernor:
    """Policy-driven identity correction over LabelMe JSON and AnnotationStore frames."""

    def __init__(
        self,
        annotation_dir: str | Path,
        policy: GovernorPolicy | Mapping[str, Any],
        *,
        zone_file: str | Path | None = None,
    ) -> None:
        self.annotation_dir = Path(annotation_dir).expanduser().resolve()
        has_zone_file = zone_file is not None and bool(str(zone_file).strip())
        self.zone_specs = self._load_zone_specs(zone_file if has_zone_file else None)
        validation = validate_governor_policy(
            policy,
            zone_specs=self.zone_specs if has_zone_file else None,
            zone_file_provided=has_zone_file,
        )
        if not validation.is_valid:
            raise ValueError("; ".join(validation.errors))
        self.policy = (
            policy
            if isinstance(policy, GovernorPolicy)
            else GovernorPolicy.from_dict(policy)
        )
        self._policy_warnings: tuple[str, ...] = validation.warnings
        self._store_backed_frames: dict[
            Path, tuple[AnnotationStore, int, dict[str, Any]]
        ] = {}

    def _load_zone_specs(self, zone_file: str | Path | None) -> list[ZoneShapeSpec]:
        if zone_file is None or not str(zone_file).strip():
            return []
        zone_path = Path(zone_file).expanduser().resolve()
        if not zone_path.exists() or not zone_path.is_file():
            raise FileNotFoundError(f"Zone file not found: {zone_path}")
        try:
            payload = json.loads(zone_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid zone JSON '{zone_path}': {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ValueError(f"Zone file '{zone_path}' must contain a JSON object.")
        return load_zone_shapes(payload)

    def _load_observations(
        self,
        *,
        start_frame: int | None = None,
        end_frame: int | None = None,
    ) -> tuple[dict[int, list[_Observation]], dict[Path, dict[str, Any]], int]:
        records, store_backed = load_annotation_frames(
            self.annotation_dir,
            start_frame=start_frame,
            end_frame=end_frame,
        )
        self._store_backed_frames = store_backed

        by_frame: dict[int, list[_Observation]] = {}
        payloads: dict[Path, dict[str, Any]] = {}
        count = 0

        for rec in records:
            shapes = rec.payload.get("shapes")
            if not isinstance(shapes, list):
                continue
            payloads[rec.json_path] = rec.payload
            frame_rows: list[_Observation] = []
            for shape_index, shape in enumerate(shapes):
                if not is_whole_instance_shape(shape):
                    continue
                label = shape_instance_label(shape)
                if not label:
                    continue
                track_id = shape_track_id(shape, fallback_to_label=True)
                if not track_id:
                    continue
                geom = compute_shape_geometry(shape)
                frame_rows.append(
                    _Observation(
                        frame_number=int(rec.frame_number),
                        json_path=rec.json_path,
                        shape_index=int(shape_index),
                        track_id=track_id,
                        observed_label=label,
                        centroid=geom.centroid,
                        area=float(geom.area),
                        width=float(geom.width),
                        height=float(geom.height),
                        aspect_ratio=geom.aspect_ratio,
                    )
                )
                count += 1
            if frame_rows:
                by_frame[int(rec.frame_number)] = frame_rows

        return by_frame, payloads, count

    def _populate_features(self, by_frame: dict[int, list[_Observation]]) -> None:
        all_rows: list[_Observation] = []
        ordered_frames = sorted(by_frame)
        prev_centroid_by_track: dict[str, tuple[int, tuple[float, float]]] = {}

        for frame_number in ordered_frames:
            frame_rows = by_frame[frame_number]
            track_counts: dict[str, int] = {}
            for row in frame_rows:
                track_counts[row.track_id] = track_counts.get(row.track_id, 0) + 1

            for row in frame_rows:
                all_rows.append(row)
                row.features["area"] = float(row.area)
                row.features["width"] = float(row.width)
                row.features["height"] = float(row.height)
                if row.aspect_ratio is not None:
                    row.features["aspect_ratio"] = float(row.aspect_ratio)
                row.features["frame_number"] = int(row.frame_number)
                row.features["track_id"] = row.track_id
                row.features["label"] = row.observed_label
                if row.centroid is not None:
                    row.features["x"] = float(row.centroid[0])
                    row.features["y"] = float(row.centroid[1])
                    row.features["centroid_x"] = float(row.centroid[0])
                    row.features["centroid_y"] = float(row.centroid[1])
                    prev_entry = prev_centroid_by_track.get(row.track_id)
                    if prev_entry is not None and frame_number > prev_entry[0]:
                        step_dist = distance(row.centroid, prev_entry[1])
                        if step_dist is not None:
                            row.features["speed"] = float(
                                step_dist / float(frame_number - prev_entry[0])
                            )
                row.features["zone.inside.neutral_transit"] = False
                row.features["zone.inside.stim_chamber"] = False

            for row in frame_rows:
                if row.centroid is not None and track_counts.get(row.track_id, 0) == 1:
                    prev_centroid_by_track[row.track_id] = (frame_number, row.centroid)

            # Pairwise inter-object distances within this frame.
            for row in frame_rows:
                nearest: float | None = None
                by_label: dict[str, float] = {}
                by_track_dist: dict[str, float] = {}
                for other in frame_rows:
                    if other is row:
                        continue
                    d = distance(row.centroid, other.centroid)
                    if d is None:
                        continue
                    if nearest is None or d < nearest:
                        nearest = d
                    cur_label = by_label.get(other.observed_label)
                    if cur_label is None or d < cur_label:
                        by_label[other.observed_label] = float(d)
                    cur_track = by_track_dist.get(other.track_id)
                    if cur_track is None or d < cur_track:
                        by_track_dist[other.track_id] = float(d)
                if nearest is not None:
                    row.features["distance.nearest"] = float(nearest)
                for label, d in by_label.items():
                    row.features[f"distance.to_label.{label}"] = float(d)
                for other_tid, d in by_track_dist.items():
                    row.features[f"distance.to_track.{other_tid}"] = float(d)

        if not self.zone_specs or not all_rows:
            return

        zone_names = sorted({zone.display_label for zone in self.zone_specs})
        zone_kind_tokens = sorted({_zone_kind_token(zone) for zone in self.zone_specs})
        zone_role_tokens = sorted({_zone_role_token(zone) for zone in self.zone_specs})

        # Initialize per-zone and aggregate zone booleans once for every observation.
        for row in all_rows:
            for name in zone_names:
                row.features[f"zone.inside.{name}"] = False
            for kind in zone_kind_tokens:
                row.features[f"zone.inside_kind.{kind}"] = False
            for role in zone_role_tokens:
                row.features[f"zone.inside_role.{role}"] = False

        # Batch-evaluate zone containment and distances using NumPy/Shapely.
        valid_indices = [
            idx for idx, row in enumerate(all_rows) if row.centroid is not None
        ]
        if not valid_indices:
            return

        xs = np.array(
            [all_rows[idx].centroid[0] for idx in valid_indices], dtype=np.float64
        )
        ys = np.array(
            [all_rows[idx].centroid[1] for idx in valid_indices], dtype=np.float64
        )

        # Precompute per-zone flags/tokens once.
        for zone in self.zone_specs:
            name = zone.display_label
            kind = _zone_kind_token(zone)
            role = _zone_role_token(zone)
            is_neutral = _zone_is_neutral_transit(zone)
            is_stim = _zone_is_stim_chamber(zone)

            inside_arr = zone_shape_covers_points_xy(zone, xs, ys)
            distances_arr = np.zeros(len(valid_indices), dtype=np.float64)
            outside_mask = ~inside_arr
            if np.any(outside_mask):
                distances_arr[outside_mask] = zone_shape_distances_to_points_xy(
                    zone, xs[outside_mask], ys[outside_mask]
                )

            kind_inside_key = f"zone.inside_kind.{kind}"
            kind_dist_key = f"zone.distance_kind.{kind}"
            role_inside_key = f"zone.inside_role.{role}"
            role_dist_key = f"zone.distance_role.{role}"
            zone_inside_key = f"zone.inside.{name}"
            zone_dist_key = f"zone.distance.{name}"

            for arr_idx, row_idx in enumerate(valid_indices):
                row = all_rows[row_idx]
                inside = bool(inside_arr[arr_idx])
                dist_val = float(distances_arr[arr_idx])
                has_dist = bool(np.isfinite(dist_val))

                if inside:
                    row.features[zone_inside_key] = True
                    row.features[kind_inside_key] = True
                    row.features[role_inside_key] = True
                if has_dist:
                    prev_zone_dist = row.features.get(zone_dist_key)
                    if prev_zone_dist is None or dist_val < prev_zone_dist:
                        row.features[zone_dist_key] = dist_val
                    prev_kind = row.features.get(kind_dist_key)
                    if prev_kind is None or dist_val < prev_kind:
                        row.features[kind_dist_key] = dist_val
                    prev_role = row.features.get(role_dist_key)
                    if prev_role is None or dist_val < prev_role:
                        row.features[role_dist_key] = dist_val

                if is_neutral:
                    if inside:
                        row.features["zone.inside.neutral_transit"] = True
                    if has_dist:
                        prev_nt = row.features.get("zone.distance.neutral_transit")
                        if prev_nt is None or dist_val < prev_nt:
                            row.features["zone.distance.neutral_transit"] = dist_val

                if is_stim:
                    if inside:
                        row.features["zone.inside.stim_chamber"] = True
                    if has_dist:
                        prev_sc = row.features.get("zone.distance.stim_chamber")
                        if prev_sc is None or dist_val < prev_sc:
                            row.features["zone.distance.stim_chamber"] = dist_val

    def _resolve_metric(self, metric: str) -> str:
        resolved, _cyclic = _resolve_metric_alias(metric, self.policy.metric_aliases)
        return resolved

    def _compare(self, left: Any, op: str, right: Any) -> bool:
        if op in {"eq", "=="}:
            return left == right
        if op in {"ne", "!="}:
            return left != right
        if op in {"gt", ">"}:
            return bool(left > right)
        if op in {"gte", ">="}:
            return bool(left >= right)
        if op in {"lt", "<"}:
            return bool(left < right)
        if op in {"lte", "<="}:
            return bool(left <= right)
        if op == "in":
            return left in right
        if op == "not_in":
            return left not in right
        return False

    def _condition_matches(
        self, features: Mapping[str, Any], condition: MetricCondition
    ) -> bool:
        metric = self._resolve_metric(condition.metric)
        if metric not in features:
            return False
        left = features.get(metric)
        right = condition.value
        op = condition.op

        if op in {"in", "not_in"}:
            if not isinstance(right, (list, tuple, set, frozenset)):
                return False
            if isinstance(left, bool):
                matched = False
                for item in right:
                    if isinstance(item, bool):
                        if item == left:
                            matched = True
                            break
                    elif isinstance(item, str):
                        token = item.strip().lower()
                        if token in {"1", "true", "yes", "on"} and left is True:
                            matched = True
                            break
                        if token in {"0", "false", "no", "off"} and left is False:
                            matched = True
                            break
                return matched if op == "in" else not matched
            if isinstance(left, str):
                normalized_right = {
                    normalize_text(item)
                    if isinstance(item, int) and not isinstance(item, bool)
                    else item
                    for item in right
                }
                matched = left in normalized_right
                return matched if op == "in" else not matched
            if isinstance(left, (int, float)) and not isinstance(left, bool):
                coerced_right = []
                for item in right:
                    if isinstance(item, bool):
                        continue
                    if isinstance(item, str):
                        parsed = safe_float(item)
                        if parsed is not None:
                            coerced_right.append(parsed)
                    elif isinstance(item, (int, float)):
                        coerced_right.append(item)
                matched = left in coerced_right
                return matched if op == "in" else not matched
            try:
                return self._compare(left, op, right)
            except Exception:
                return False

        if isinstance(left, bool):
            if isinstance(right, str):
                token = right.strip().lower()
                if token in {"1", "true", "yes", "on"}:
                    right = True
                elif token in {"0", "false", "no", "off"}:
                    right = False
                else:
                    return op in {"ne", "!="}
            elif not isinstance(right, bool):
                return op in {"ne", "!="}
        elif isinstance(left, (int, float)):
            if isinstance(right, bool):
                return False
            if isinstance(right, str):
                parsed = safe_float(right)
                if parsed is None:
                    return False
                right = parsed
        elif isinstance(left, str):
            if (
                isinstance(right, int)
                and not isinstance(right, bool)
                and op in {"eq", "==", "ne", "!="}
            ):
                right = str(right)

        try:
            return self._compare(left, op, right)
        except Exception:
            return False

    def _targeted(self, row: _Observation) -> bool:
        if (
            self.policy.interesting_labels
            and row.observed_label not in self.policy.interesting_labels
        ):
            return False
        if (
            self.policy.interesting_track_ids
            and row.track_id not in self.policy.interesting_track_ids
        ):
            return False
        return True

    def _rule_applies_to_row(self, rule: EvidenceRule, row: _Observation) -> bool:
        if rule.apply_to_labels and row.observed_label not in rule.apply_to_labels:
            return False
        if rule.apply_to_track_ids and row.track_id not in rule.apply_to_track_ids:
            return False
        return True

    def _assign_evidence(self, by_frame: dict[int, list[_Observation]]) -> None:
        for frame_number in sorted(by_frame):
            for row in by_frame[frame_number]:
                if not self._targeted(row):
                    continue
                matched: list[EvidenceRule] = []
                for rule in self.policy.rules:
                    if not self._rule_applies_to_row(rule, row):
                        continue
                    if all(
                        self._condition_matches(row.features, condition)
                        for condition in rule.conditions
                    ):
                        matched.append(rule)
                if not matched:
                    continue
                best = max(
                    matched,
                    key=lambda item: (item.priority, len(item.conditions)),
                )
                row.evidence_label = best.assign_label
                row.evidence_rule = best.name
                row.evidence_min_streak = max(1, int(best.min_streak_frames))

    def _collect_track_rows(
        self, by_frame: dict[int, list[_Observation]]
    ) -> dict[str, list[_Observation]]:
        out: dict[str, list[_Observation]] = {}
        for frame in sorted(by_frame):
            for row in by_frame[frame]:
                out.setdefault(row.track_id, []).append(row)
        for track_rows in out.values():
            track_rows.sort(key=lambda item: (item.frame_number, item.shape_index))
        return out

    def _ambiguity_true(self, row: _Observation) -> bool:
        if not self.policy.ambiguity_conditions:
            return False
        return all(
            self._condition_matches(row.features, condition)
            for condition in self.policy.ambiguity_conditions
        )

    def _min_rule_streak(self, label: str) -> int:
        streaks = [
            int(rule.min_streak_frames)
            for rule in self.policy.rules
            if rule.assign_label == label
        ]
        if not streaks:
            return 1
        return max(1, min(streaks))

    def _build_track_corrections(
        self, rows: list[_Observation]
    ) -> list[IdentityCorrection]:
        mismatches = [
            row
            for row in rows
            if row.evidence_label and row.evidence_label != row.observed_label
        ]
        if not mismatches:
            return []

        segments: list[list[_Observation]] = []
        current: list[_Observation] = []
        for row in mismatches:
            if not current:
                current = [row]
                continue
            prev = current[-1]
            contiguous = row.frame_number <= prev.frame_number + 1
            same_label = row.evidence_label == prev.evidence_label
            if contiguous and same_label:
                current.append(row)
            else:
                segments.append(current)
                current = [row]
        if current:
            segments.append(current)

        rows_by_frame: dict[int, list[_Observation]] = {}
        for row in rows:
            rows_by_frame.setdefault(row.frame_number, []).append(row)

        corrections: list[IdentityCorrection] = []
        for segment in segments:
            first = segment[0]
            last = segment[-1]
            evidence_label = first.evidence_label
            distinct_evidence_frames = {row.frame_number for row in segment}
            required_streak = max(
                1,
                min(int(row.evidence_min_streak) for row in segment),
            )
            if len(distinct_evidence_frames) < required_streak:
                continue

            frame_start = first.frame_number
            frame_end = last.frame_number
            original_start = frame_start
            original_end = frame_end

            # Bound backtracking so it never crosses into a prior correction with a different label.
            prior_different_end: int | None = None
            for existing in corrections:
                if (
                    existing.corrected_label != evidence_label
                    and existing.frame_end < original_start
                ):
                    if (
                        prior_different_end is None
                        or existing.frame_end > prior_different_end
                    ):
                        prior_different_end = existing.frame_end

            steps = 0
            while steps < self.policy.max_backtrack_frames:
                prev_frame = frame_start - 1
                if (
                    prior_different_end is not None
                    and prev_frame <= prior_different_end
                ):
                    break
                prev_rows = rows_by_frame.get(prev_frame)
                if not prev_rows:
                    break
                if any(
                    r.evidence_label and r.evidence_label != evidence_label
                    for r in prev_rows
                ):
                    break
                if not any(self._ambiguity_true(r) for r in prev_rows):
                    break
                frame_start = prev_frame
                steps += 1

            probe_frame = frame_end
            gap_count = 0
            while gap_count <= self.policy.max_forward_gap_frames:
                probe_frame += 1
                next_rows = rows_by_frame.get(probe_frame)
                if not next_rows:
                    gap_count += 1
                    continue
                if any(
                    r.evidence_label and r.evidence_label != evidence_label
                    for r in next_rows
                ):
                    break
                if all(r.observed_label == evidence_label for r in next_rows):
                    break
                frame_end = probe_frame
                gap_count = 0

            # Clip against prior conflicting span if needed, or merge with overlapping same-label span.
            if corrections and corrections[-1].corrected_label == evidence_label:
                prev_corr = corrections[-1]
                if frame_start <= prev_corr.frame_end + 1:
                    merged_start = min(prev_corr.frame_start, frame_start)
                    merged_end = max(prev_corr.frame_end, frame_end)
                    merged_affected = [
                        row
                        for row in rows
                        if merged_start <= row.frame_number <= merged_end
                        and row.observed_label != evidence_label
                    ]
                    merged_frames = {r.frame_number for r in merged_affected}
                    if (
                        merged_affected
                        and len(merged_frames) >= self.policy.min_correction_span_frames
                    ):
                        corrections[-1] = IdentityCorrection(
                            track_id=prev_corr.track_id,
                            frame_start=int(merged_start),
                            frame_end=int(merged_end),
                            observed_label=str(merged_affected[0].observed_label),
                            corrected_label=str(evidence_label),
                            rule_name=str(prev_corr.rule_name),
                            rule_frame_start=min(
                                prev_corr.rule_frame_start, int(original_start)
                            ),
                            rule_frame_end=max(
                                prev_corr.rule_frame_end, int(original_end)
                            ),
                            observation_count=len(merged_affected),
                        )
                    continue
            elif corrections and frame_start <= corrections[-1].frame_end:
                frame_start = corrections[-1].frame_end + 1
                if frame_start > frame_end:
                    continue

            affected = [
                row
                for row in rows
                if frame_start <= row.frame_number <= frame_end
                and row.observed_label != evidence_label
            ]
            affected_frames = {r.frame_number for r in affected}
            if len(affected_frames) < self.policy.min_correction_span_frames:
                continue
            if not affected:
                continue
            corrections.append(
                IdentityCorrection(
                    track_id=first.track_id,
                    frame_start=int(frame_start),
                    frame_end=int(frame_end),
                    observed_label=str(affected[0].observed_label),
                    corrected_label=str(evidence_label),
                    rule_name=str(first.evidence_rule),
                    rule_frame_start=int(original_start),
                    rule_frame_end=int(original_end),
                    observation_count=len(affected),
                )
            )
        return corrections

    def _audit_post_repair_conflicts(
        self,
        by_frame: Mapping[int, Sequence[_Observation]],
        corrections: Sequence[IdentityCorrection],
    ) -> list[dict[str, Any]]:
        """Detect frames where applying ``corrections`` produces duplicate labels across tracks."""
        if not corrections:
            return []
        by_track: dict[str, list[IdentityCorrection]] = {}
        for corr in corrections:
            by_track.setdefault(corr.track_id, []).append(corr)

        conflicts: list[dict[str, Any]] = []
        for frame_number in sorted(by_frame):
            label_tracks: dict[str, list[str]] = {}
            for row in by_frame[frame_number]:
                effective_label = row.observed_label
                for corr in by_track.get(row.track_id, ()):
                    if not (corr.frame_start <= frame_number <= corr.frame_end):
                        continue
                    if row.observed_label == corr.corrected_label:
                        continue
                    if (
                        row.evidence_label
                        and row.evidence_label != corr.corrected_label
                    ):
                        continue
                    effective_label = corr.corrected_label
                    break
                label_tracks.setdefault(effective_label, []).append(row.track_id)
            for label, tids in sorted(label_tracks.items()):
                unique_tids = sorted(set(tids))
                if len(unique_tids) > 1:
                    conflicts.append(
                        {
                            "frame": int(frame_number),
                            "issue": "post_repair_duplicate_label",
                            "label": label,
                            "track_ids": unique_tids,
                        }
                    )
        return conflicts

    def _relabel_text(self, current_label: str, corrected_label: str) -> str:
        text = str(current_label or "")
        if ":" in text:
            _, suffix = text.split(":", 1)
            suffix = suffix.strip()
            if suffix:
                return f"{corrected_label}:{suffix}"
        return corrected_label

    def _apply_shape_identity(
        self,
        shape: dict[str, Any],
        corrected_label: str,
    ) -> bool:
        changed = False
        label = normalize_text(shape.get("label"))
        new_label_text = self._relabel_text(label, corrected_label)
        if label and new_label_text != label:
            shape["label"] = new_label_text
            changed = True
        if normalize_text(shape.get("instance_label")) != corrected_label:
            if "instance_label" in shape or "instance_name" not in shape:
                shape["instance_label"] = corrected_label
                changed = True
        if (
            normalize_text(shape.get("instance_name"))
            and normalize_text(shape.get("instance_name")) != corrected_label
        ):
            shape["instance_name"] = corrected_label
            changed = True
        flags = shape.get("flags")
        if isinstance(flags, dict):
            if normalize_text(flags.get("instance_label")) != corrected_label:
                flags["instance_label"] = corrected_label
                changed = True
            if normalize_text(flags.get("instance_name")):
                if normalize_text(flags.get("instance_name")) != corrected_label:
                    flags["instance_name"] = corrected_label
                    changed = True

        canonical = self.policy.canonical_track_ids.get(corrected_label)
        if canonical:
            for key in TRACK_ID_KEYS:
                raw_val = shape.get(key)
                current = normalize_id(raw_val)
                if current and current != canonical:
                    shape[key] = coerce_id_like(raw_val, canonical)
                    changed = True
            if isinstance(flags, dict):
                for key in TRACK_ID_KEYS:
                    raw_val = flags.get(key)
                    current = normalize_id(raw_val)
                    if current and current != canonical:
                        flags[key] = coerce_id_like(raw_val, canonical)
                        changed = True
        return changed

    def _apply_child_body_part_remaps(
        self,
        shapes: list[Any],
        label_remap: Mapping[str, str],
        *,
        id_to_parent_remap: Mapping[str, str] | None = None,
        ambiguous_parent_shapes: Mapping[str, Sequence[tuple[str, Mapping[str, Any]]]]
        | None = None,
    ) -> int:
        return remap_child_shapes(
            shapes,
            label_remap=label_remap,
            id_to_parent_remap=id_to_parent_remap,
            ambiguous_parent_shapes=ambiguous_parent_shapes,
            canonical_track_ids=self.policy.canonical_track_ids,
        )

    def _serialize_report(
        self,
        *,
        report_path: Path,
        corrections: Sequence[IdentityCorrection],
        dry_run: bool,
        scanned_files: int,
        scanned_observations: int,
        updated_files: int,
        updated_shapes: int,
        warnings: Sequence[str] = (),
        quality_events: Sequence[Mapping[str, Any]] = (),
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        quality_counts: dict[str, int] = {}
        frames_by_issue: dict[str, set[int]] = {}
        for event in quality_events:
            issue = normalize_text(event.get("issue"))
            if not issue:
                continue
            try:
                frame = int(event.get("frame", -1))
            except (TypeError, ValueError):
                continue
            frames_by_issue.setdefault(issue, set()).add(frame)
        for issue, frames in sorted(frames_by_issue.items()):
            quality_counts[issue] = len(frames)

        payload: dict[str, Any] = {
            "annotation_dir": str(self.annotation_dir),
            "mode": "governor",
            "dry_run": bool(dry_run),
            "scanned_files": int(scanned_files),
            "scanned_observations": int(scanned_observations),
            "updated_files": int(updated_files),
            "updated_shapes": int(updated_shapes),
            "warnings": list(warnings),
            "quality_event_counts": quality_counts,
            "quality_events": [dict(event) for event in quality_events],
            "corrections": [correction.to_dict() for correction in corrections],
        }
        if provenance is not None:
            payload["provenance"] = dict(provenance)
        write_json_atomic(report_path, payload)

    def run(
        self,
        *,
        apply_changes: bool = False,
        report_path: str | Path | None = None,
        start_frame: int | None = None,
        end_frame: int | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> IdentityGovernorResult:
        norm_start, norm_end = normalize_frame_bounds(start_frame, end_frame)

        by_frame, payloads, scanned_observations = self._load_observations(
            start_frame=norm_start,
            end_frame=norm_end,
        )
        self._populate_features(by_frame)
        self._assign_evidence(by_frame)

        corrections: list[IdentityCorrection] = []
        by_track = self._collect_track_rows(by_frame)
        for rows in by_track.values():
            corrections.extend(self._build_track_corrections(rows))
        corrections.sort(key=lambda c: (int(c.frame_start), c.track_id, c.rule_name))

        conflict_events = self._audit_post_repair_conflicts(by_frame, corrections)
        warnings_list = list(self._policy_warnings)
        if conflict_events:
            conflict_frames = sorted({int(ev["frame"]) for ev in conflict_events})
            preview_frames = ", ".join(str(f) for f in conflict_frames[:5])
            suffix = " ..." if len(conflict_frames) > 5 else ""
            warnings_list.append(
                f"Post-repair duplicate labels detected on {len(conflict_frames)} frame(s) "
                f"({preview_frames}{suffix}); review rule thresholds before applying."
            )

        updated_files: set[Path] = set()
        updated_shapes = 0
        if corrections and apply_changes:
            corrections_by_track: dict[str, list[IdentityCorrection]] = {}
            for correction in corrections:
                corrections_by_track.setdefault(correction.track_id, []).append(
                    correction
                )
            applied_keys: set[tuple[Path, int]] = set()
            frame_transitions: dict[
                Path, list[tuple[str, str, str, str, Mapping[str, Any]]]
            ] = {}

            for frame_rows in by_frame.values():
                for row in frame_rows:
                    payload = payloads.get(row.json_path)
                    if payload is None:
                        continue
                    shapes = payload.get("shapes")
                    if not isinstance(shapes, list):
                        continue
                    if row.shape_index < 0 or row.shape_index >= len(shapes):
                        continue
                    shape = shapes[row.shape_index]
                    if not isinstance(shape, dict):
                        continue

                    old_explicit_tid = shape_track_id(shape, fallback_to_label=False)
                    new_label = row.observed_label
                    new_explicit_tid = old_explicit_tid
                    key = (row.json_path, row.shape_index)
                    if key not in applied_keys:
                        for correction in corrections_by_track.get(row.track_id, ()):
                            if not (
                                correction.frame_start
                                <= row.frame_number
                                <= correction.frame_end
                            ):
                                continue
                            if row.observed_label == correction.corrected_label:
                                continue
                            # Do not overwrite a duplicate-ID shape on the same frame that
                            # carries explicit contradicting evidence of its own.
                            if (
                                row.evidence_label
                                and row.evidence_label != correction.corrected_label
                            ):
                                continue
                            if self._apply_shape_identity(
                                shape, correction.corrected_label
                            ):
                                applied_keys.add(key)
                                updated_shapes += 1
                                updated_files.add(row.json_path)
                                new_label = correction.corrected_label
                                new_explicit_tid = shape_track_id(
                                    shape, fallback_to_label=False
                                )
                            break
                    frame_transitions.setdefault(row.json_path, []).append(
                        (
                            row.observed_label,
                            new_label,
                            old_explicit_tid,
                            new_explicit_tid,
                            shape,
                        )
                    )

            for path in sorted(updated_files):
                payload = payloads.get(path)
                shapes = payload.get("shapes") if isinstance(payload, dict) else None
                transitions = frame_transitions.get(path)
                if isinstance(shapes, list) and transitions:
                    lbl_remap, id_remap, amb_shapes = partition_parent_remaps(
                        transitions
                    )
                    updated_shapes += self._apply_child_body_part_remaps(
                        shapes,
                        lbl_remap,
                        id_to_parent_remap=id_remap,
                        ambiguous_parent_shapes=amb_shapes,
                    )

            persist_updated_frames(
                {path: payloads[path] for path in updated_files if path in payloads},
                self._store_backed_frames,
            )

        if report_path is None or not str(report_path).strip():
            report_path = self.annotation_dir / "identity_governor_report.json"
        resolved_report = Path(report_path).expanduser().resolve()
        self._serialize_report(
            report_path=resolved_report,
            corrections=corrections,
            dry_run=not apply_changes,
            scanned_files=len(payloads),
            scanned_observations=scanned_observations,
            updated_files=len(updated_files),
            updated_shapes=updated_shapes,
            warnings=warnings_list,
            quality_events=conflict_events,
            provenance=provenance,
        )

        quality_counts: dict[str, int] = {}
        if conflict_events:
            quality_counts["post_repair_duplicate_label"] = len(
                {int(ev["frame"]) for ev in conflict_events}
            )
        return IdentityGovernorResult(
            annotation_dir=self.annotation_dir,
            dry_run=not apply_changes,
            scanned_files=len(payloads),
            scanned_observations=int(scanned_observations),
            proposed_corrections=tuple(corrections),
            updated_files=len(updated_files),
            updated_shapes=int(updated_shapes),
            report_path=resolved_report,
            mode="governor",
            warnings=tuple(warnings_list),
            quality_event_counts=quality_counts,
            quality_events=tuple(conflict_events),
            stats={
                "post_repair_conflict_frames": len(
                    {int(ev["frame"]) for ev in conflict_events}
                ),
            },
        )


def run_identity_governor(
    annotation_dir: str | Path,
    policy: GovernorPolicy | Mapping[str, Any],
    *,
    zone_file: str | Path | None = None,
    apply_changes: bool = False,
    report_path: str | Path | None = None,
    start_frame: int | None = None,
    end_frame: int | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> IdentityGovernorResult:
    governor = IdentityGovernor(
        annotation_dir=annotation_dir,
        policy=policy,
        zone_file=zone_file,
    )
    return governor.run(
        apply_changes=apply_changes,
        report_path=report_path,
        start_frame=start_frame,
        end_frame=end_frame,
        provenance=provenance,
    )


__all__ = [
    "SUPPORTED_OPERATORS",
    "EvidenceRule",
    "FolderInspectionSummary",
    "GovernorPolicy",
    "IdentityCorrection",
    "IdentityGovernor",
    "IdentityGovernorResult",
    "MetricCondition",
    "PolicyValidationReport",
    "correction_to_dict",
    "inspect_annotation_folder",
    "merge_contiguous_corrections",
    "run_identity_governor",
    "validate_governor_policy",
]
