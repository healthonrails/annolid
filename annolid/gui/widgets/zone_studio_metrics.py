"""Pure-Python zone health diagnostics, geometry stats, and metric preview helpers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from annolid.postprocessing.zone_assay_profiles import (
    available_assay_profiles,
)
from annolid.postprocessing.zone_schema import (
    ZoneShapeSpec,
    normalize_zone_shape,
    zone_shape_area,
    zone_shape_centroid,
)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        fval = float(value)
        return math.isfinite(fval) and fval != 0.0
    return str(value or "").strip().lower() in {"1", "1.0", "true", "yes", "on"}


def shape_to_schema_payload(shape: Any) -> dict[str, Any]:
    if isinstance(shape, Mapping):
        raw_points = shape.get("points") or []
        points = [
            [float(pt[0]), float(pt[1])]
            for pt in raw_points
            if isinstance(pt, (list, tuple)) and len(pt) >= 2
        ]
        return {
            "label": str(shape.get("label") or ""),
            "description": str(shape.get("description") or ""),
            "shape_type": str(shape.get("shape_type") or "polygon"),
            "points": points,
            "flags": dict(shape.get("flags") or {}),
            "group_id": shape.get("group_id"),
            "visible": bool(shape.get("visible", True)),
        }
    points = []
    for point in list(getattr(shape, "points", []) or []):
        x = point.x() if hasattr(point, "x") else point[0]
        y = point.y() if hasattr(point, "y") else point[1]
        points.append([float(x), float(y)])
    return {
        "label": str(getattr(shape, "label", "") or ""),
        "description": str(getattr(shape, "description", "") or ""),
        "shape_type": str(getattr(shape, "shape_type", "polygon") or "polygon"),
        "points": points,
        "flags": dict(getattr(shape, "flags", {}) or {}),
        "group_id": getattr(shape, "group_id", None),
        "visible": bool(getattr(shape, "visible", True)),
    }


def shape_zone_spec(shape: Any) -> ZoneShapeSpec | None:
    try:
        return normalize_zone_shape(shape_to_schema_payload(shape))
    except (TypeError, ValueError):
        return None


def shape_zone_state(shape: Any) -> str:
    spec = shape_zone_spec(shape)
    if spec is None:
        return "shape"
    if spec.is_zone and spec.inferred_from_legacy:
        return "zone (keyword)"
    if spec.is_zone:
        return "zone"
    return "shape"


def is_barrier_adjacent_spec(
    spec: ZoneShapeSpec | None, flags: Mapping[str, Any]
) -> bool:
    if (
        _truthy(flags.get("barrier_adjacent"))
        or _truthy(flags.get("adjacent_to_barrier"))
        or _truthy(flags.get("mesh_adjacent"))
    ):
        return True
    zone_kind = (
        str((spec.zone_kind if spec is not None else flags.get("zone_kind")) or "")
        .strip()
        .lower()
    )
    return zone_kind in {"barrier_edge", "barrier", "doorway", "passage"}


def is_neutral_transit_spec(
    spec: ZoneShapeSpec | None, flags: Mapping[str, Any]
) -> bool:
    if _truthy(flags.get("neutral_zone")):
        return True
    role = (
        str(
            (spec.occupant_role if spec is not None else flags.get("occupant_role"))
            or ""
        )
        .strip()
        .lower()
    )
    if role == "neutral":
        return True
    kind = (
        str((spec.zone_kind if spec is not None else flags.get("zone_kind")) or "")
        .strip()
        .lower()
    )
    if kind in {"connector_tube", "tube", "tunnel", "passage"}:
        return True
    tags = flags.get("tags")
    if isinstance(tags, str):
        tokens = {part.strip().lower() for part in tags.split(",") if part.strip()}
    elif isinstance(tags, (list, tuple, set)):
        tokens = {str(t or "").strip().lower() for t in tags if str(t or "").strip()}
    else:
        tokens = set()
    return bool({"neutral", "tube", "connector_tube", "transit"} & tokens)


@dataclass(frozen=True)
class ShapeGeometryStats:
    area_px2: float
    perimeter_px: float
    centroid_xy: tuple[float, float] | None
    is_valid: bool


def compute_shape_geometry_stats(shape: Any) -> ShapeGeometryStats:
    """Compute area, perimeter, and centroid for polygon, rectangle, and circle shapes."""
    payload = shape_to_schema_payload(shape)
    coords = [(float(pt[0]), float(pt[1])) for pt in payload["points"]]
    shape_type = str(payload.get("shape_type") or "polygon").strip().lower()

    if len(coords) < 2:
        return ShapeGeometryStats(0.0, 0.0, None, False)

    if shape_type == "rectangle" and len(coords) >= 2:
        width = abs(coords[1][0] - coords[0][0])
        height = abs(coords[1][1] - coords[0][1])
        area = float(width * height)
        perimeter = float(2.0 * (width + height))
        cx = (coords[0][0] + coords[1][0]) * 0.5
        cy = (coords[0][1] + coords[1][1]) * 0.5
        return ShapeGeometryStats(
            area,
            perimeter,
            (cx, cy),
            math.isfinite(area) and area > 0.0,
        )

    if shape_type == "circle" and len(coords) >= 2:
        radius = math.hypot(
            coords[1][0] - coords[0][0],
            coords[1][1] - coords[0][1],
        )
        area = float(math.pi * radius * radius)
        perimeter = float(2.0 * math.pi * radius)
        return ShapeGeometryStats(
            area,
            perimeter,
            (coords[0][0], coords[0][1]),
            math.isfinite(area) and area > 0.0,
        )

    if len(coords) < 3:
        return ShapeGeometryStats(0.0, 0.0, None, False)

    perimeter = 0.0
    for idx, (x1, y1) in enumerate(coords):
        x2, y2 = coords[(idx + 1) % len(coords)]
        perimeter += math.hypot(x2 - x1, y2 - y1)

    spec = shape_zone_spec(payload)
    compiled_area = zone_shape_area(spec) if spec is not None else None
    compiled_centroid = zone_shape_centroid(spec) if spec is not None else None

    if compiled_area is not None and math.isfinite(compiled_area):
        area = float(compiled_area)
    else:
        signed = 0.0
        for idx, (x1, y1) in enumerate(coords):
            x2, y2 = coords[(idx + 1) % len(coords)]
            signed += x1 * y2 - x2 * y1
        area = abs(signed) * 0.5

    if compiled_centroid is None:
        cx = sum(pt[0] for pt in coords) / float(len(coords))
        cy = sum(pt[1] for pt in coords) / float(len(coords))
        compiled_centroid = (cx, cy)

    return ShapeGeometryStats(
        area,
        perimeter,
        compiled_centroid,
        math.isfinite(area) and area > 0.0,
    )


def format_area_text(area_px2: float, *, px_per_cm: float | None = None) -> str:
    base = f"{float(area_px2):.1f} px²"
    if px_per_cm is not None and math.isfinite(px_per_cm) and px_per_cm > 0.0:
        cm2 = float(area_px2) / (float(px_per_cm) ** 2)
        return f"{base} ({cm2:.2f} cm²)"
    return base


def format_perimeter_text(
    perimeter_px: float, *, px_per_cm: float | None = None
) -> str:
    base = f"{float(perimeter_px):.1f} px"
    if px_per_cm is not None and math.isfinite(px_per_cm) and px_per_cm > 0.0:
        cm = float(perimeter_px) / float(px_per_cm)
        return f"{base} ({cm:.2f} cm)"
    return base


@dataclass(frozen=True)
class ZoneValidationSummary:
    warnings: tuple[str, ...]
    duplicate_labels: tuple[str, ...]
    keyword_only_count: int
    invalid_geometry_labels: tuple[str, ...]
    unknown_policy_zones: tuple[str, ...]

    @property
    def warning_count(self) -> int:
        return len(self.warnings)


def audit_zone_shapes(
    shapes: Sequence[Any],
    *,
    policy_rules: Sequence[Mapping[str, Any]] | None = None,
) -> ZoneValidationSummary:
    """Audit canvas zone shapes and optional policy rules for common scientific mistakes."""
    label_counts: Counter[str] = Counter()
    keyword_only_count = 0
    invalid_geom: list[str] = []
    zone_labels: set[str] = set()
    unnamed_count = 0

    for shape in shapes:
        state = shape_zone_state(shape)
        if state not in {"zone", "zone (keyword)"}:
            continue
        if state == "zone (keyword)":
            keyword_only_count += 1
        label = str(getattr(shape, "label", "") or "").strip()
        if not label:
            unnamed_count += 1
            display = "(unnamed)"
        else:
            label_counts[label] += 1
            zone_labels.add(label)
            display = label
        stats = compute_shape_geometry_stats(shape)
        if not stats.is_valid:
            invalid_geom.append(display)

    duplicates = tuple(sorted(lbl for lbl, cnt in label_counts.items() if cnt > 1))
    unknown_policy: list[str] = []
    if policy_rules:
        seen_unknown: set[str] = set()
        for rule in policy_rules:
            for zname in rule.get("zones") or []:
                cleaned = str(zname or "").strip()
                if (
                    cleaned
                    and cleaned not in zone_labels
                    and cleaned not in seen_unknown
                ):
                    seen_unknown.add(cleaned)
                    unknown_policy.append(cleaned)

    warnings: list[str] = []
    if duplicates:
        warnings.append(
            f"Duplicate zone label(s): {', '.join(duplicates)} (downstream exports auto-suffix duplicates)."
        )
    if unnamed_count:
        warnings.append(f"{unnamed_count} zone(s) have an empty label.")
    if invalid_geom:
        warnings.append(
            f"Zero-area or incomplete zone geometry: {', '.join(invalid_geom[:5])}."
        )
    if keyword_only_count:
        warnings.append(
            f"{keyword_only_count} keyword-detected zone(s) lack explicit metadata (use 'Promote Keyword Zones')."
        )
    if unknown_policy:
        warnings.append(
            f"Policy rule(s) reference zone(s) not on canvas: {', '.join(unknown_policy[:5])}."
        )

    return ZoneValidationSummary(
        warnings=tuple(warnings),
        duplicate_labels=duplicates,
        keyword_only_count=keyword_only_count,
        invalid_geometry_labels=tuple(invalid_geom),
        unknown_policy_zones=tuple(unknown_policy),
    )


def profile_compatibility_text(spec: ZoneShapeSpec | None) -> str:
    """Summarize which key assay profiles include or exclude this zone."""
    if spec is None or not spec.is_zone:
        return "Excluded from all assay profiles until classified as a zone."
    included: list[str] = []
    excluded: list[str] = []
    for profile in available_assay_profiles():
        if profile.name in {"generic", "phase_1", "phase_2"}:
            if profile.includes(spec):
                included.append(profile.title)
            else:
                excluded.append(profile.title)
    if excluded:
        return (
            f"Included in {', '.join(included) or 'none'}; "
            f"excluded from {', '.join(excluded)}."
        )
    return f"Included in {', '.join(included)} (and assay-specific profiles)."


def build_metric_rows_for_shape(shape: Any) -> list[tuple[str, str, str]]:
    """Build (metric, computation, selected-zone impact) preview rows for the Metrics tab."""
    spec = shape_zone_spec(shape) if shape is not None else None
    is_zone = bool(spec is not None and spec.is_zone)
    flags = dict(getattr(shape, "flags", {}) or {}) if shape is not None else {}
    zone_kind = (
        str(
            flags.get("zone_kind") or (spec.zone_kind if spec is not None else "custom")
        )
        .strip()
        .lower()
    )
    phase = (
        str(
            flags.get("phase") or (spec.phase if spec is not None else "custom")
        ).strip()
        or "custom"
    )
    occupant_role = (
        str(
            flags.get("occupant_role")
            or (spec.occupant_role if spec is not None else "unknown")
        ).strip()
        or "unknown"
    )
    access_state = (
        str(
            flags.get("access_state")
            or (spec.access_state if spec is not None else "unknown")
        ).strip()
        or "unknown"
    )
    barrier_enabled = is_barrier_adjacent_spec(spec, flags)
    neutral_transit = is_neutral_transit_spec(spec, flags)
    include_social = _truthy(flags.get("include_in_social"))

    if shape is None:
        return [
            (
                "Occupancy + dwell",
                "Counts how many frames a tracked point stays inside each zone.",
                "Select a zone to preview its contribution.",
            ),
            (
                "Entries + first entry",
                "Starts a new visit when a subject enters a zone from outside or from another zone.",
                "Select a zone to preview its contribution.",
            ),
            (
                "Transitions",
                "Counts moves between consecutive resolved zones.",
                "Select a zone to preview its contribution.",
            ),
            (
                "Barrier-adjacent",
                "Enabled for barrier-edge, doorway, or explicitly flagged zones.",
                "Select a zone to preview its contribution.",
            ),
        ]
    if not is_zone:
        return [
            (
                "Not yet a zone",
                "This shape will not appear in zone metrics until it is marked as a zone.",
                "Click 'Use as Zone' in Zone Details.",
            ),
            (
                "Zone metrics",
                "Occupancy, dwell, entry, transition, and latency are computed only for zone-tagged shapes.",
                "After classification, apply zone kind/phase/role/access metadata.",
            ),
        ]

    barrier_text = (
        "Enabled for this zone."
        if barrier_enabled
        else "Not enabled unless you mark it barrier-adjacent."
    )
    if neutral_transit and not include_social:
        social_text = (
            "Neutral transit zone: aggregated under neutral_transit_zones; "
            "excluded from social summaries unless 'Include in social summaries' is checked."
        )
    elif include_social or zone_kind == "interaction_zone":
        social_text = (
            "Included in social summary latency, dwell, and proximity metrics."
        )
    else:
        social_text = (
            "Included in generic/assay metrics; mark as interaction_zone or check "
            "'Include in social summaries' to score in social reports."
        )

    return [
        (
            "Occupancy + dwell",
            "Counts per-zone presence over time, mean/max visit duration, and total dwell.",
            f"Included as '{getattr(shape, 'label', '') or zone_kind}'.",
        ),
        (
            "Entries + first entry",
            "Tracks zone visits and latency to first arrival.",
            f"Uses this zone boundary and label for visit segments in {phase}.",
        ),
        (
            "Transitions",
            "Counts movement from one zone label to the next resolved zone.",
            f"Transitions into or out of this zone are tracked whenever access is '{access_state}'.",
        ),
        (
            "Profile filters",
            "Assay summaries include or exclude zones by access state, kind, and phase.",
            f"{profile_compatibility_text(spec)} (role='{occupant_role}', access='{access_state}').",
        ),
        (
            "Barrier-adjacent",
            "Special summary for barrier-edge, doorway, or explicitly flagged regions.",
            barrier_text,
        ),
        (
            "Social / transit",
            "Controls whether this region counts in neutral-transit aggregates or social summaries.",
            social_text,
        ),
    ]


__all__ = [
    "ShapeGeometryStats",
    "ZoneValidationSummary",
    "shape_to_schema_payload",
    "shape_zone_spec",
    "shape_zone_state",
    "is_barrier_adjacent_spec",
    "is_neutral_transit_spec",
    "compute_shape_geometry_stats",
    "format_area_text",
    "format_perimeter_text",
    "audit_zone_shapes",
    "profile_compatibility_text",
    "build_metric_rows_for_shape",
]
