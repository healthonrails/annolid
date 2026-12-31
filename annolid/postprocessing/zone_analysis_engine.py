from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from annolid.postprocessing.zone_assay_profiles import (
    compute_assay_indices,
    compute_nor_nose_oriented_exploration,
    resolve_assay_profile,
)
from annolid.postprocessing.zone_schema import (
    ZoneShapeSpec,
    zone_shape_area,
    zone_shape_covers_point,
    zone_shape_covers_points_xy,
    zone_shape_polygon,
)
from annolid.utils.body_part_shapes import (
    format_body_part_csv_instance_name,
    split_body_part_csv_instance_name,
)


OUTSIDE_ZONE_LABEL = "__outside__"


def _normalize_token(value: Any) -> str:
    return str(value or "").strip().lower()


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        try:
            fval = float(value)
            return math.isfinite(fval) and fval != 0.0
        except Exception:
            return False
    return _normalize_token(value) in {"1", "1.0", "true", "yes", "on"}


def _optional_finite_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        numeric = float(value)
    except Exception:
        return None
    return numeric if math.isfinite(numeric) else None


def _safe_float(value: Any) -> float:
    parsed = _optional_finite_float(value)
    return parsed if parsed is not None else 0.0


def _safe_int(value: Any) -> int:
    from annolid.utils.coerce import safe_int as _coerce_safe_int

    return _coerce_safe_int(value, 0, allow_float_str=True, reject_bool=False)


def _zone_area(spec: ZoneShapeSpec) -> float:
    area = zone_shape_area(spec)
    return float(area) if area is not None and math.isfinite(area) else float("inf")


def _series_truthy_mask(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series):
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        return np.isfinite(arr) & (arr != 0.0)
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    return normalized.isin({"1", "1.0", "true", "yes", "on"}).to_numpy(dtype=bool)


def _is_barrier_adjacent_zone(spec: ZoneShapeSpec) -> bool:
    kind = _normalize_token(spec.zone_kind)
    flags = dict(spec.flags or {})
    if _is_truthy(flags.get("barrier_adjacent")):
        return True
    if _is_truthy(flags.get("adjacent_to_barrier")):
        return True
    if _is_truthy(flags.get("mesh_adjacent")):
        return True
    return kind in {"barrier_edge", "barrier", "doorway", "passage"}


def _is_chamber_zone(spec: ZoneShapeSpec) -> bool:
    return _normalize_token(spec.zone_kind) == "chamber"


def _is_stim_chamber_zone(spec: ZoneShapeSpec) -> bool:
    return _is_chamber_zone(spec) and _normalize_token(spec.occupant_role) == "stim"


def _is_neutral_transit_zone(spec: ZoneShapeSpec) -> bool:
    kind = _normalize_token(spec.zone_kind)
    role = _normalize_token(spec.occupant_role)
    flags = dict(spec.flags or {})
    tags = flags.get("tags")
    tag_tokens: set[str] = set()
    if isinstance(tags, str):
        tag_tokens = {part.strip().lower() for part in tags.split(",") if part.strip()}
    elif isinstance(tags, (list, tuple, set)):
        tag_tokens = {_normalize_token(tag) for tag in tags if _normalize_token(tag)}
    if _is_truthy(flags.get("neutral_zone")):
        return True
    if role == "neutral":
        return True
    if kind in {"connector_tube", "tube", "tunnel", "passage"}:
        return True
    return bool({"neutral", "tube", "connector_tube", "transit"} & tag_tokens)


def _frame_column(dataframe: pd.DataFrame) -> str | None:
    for candidate in ("frame_number", "frame", "frame_idx"):
        if candidate in dataframe.columns:
            return candidate
    return None


def _shape_point_columns(dataframe: pd.DataFrame) -> tuple[str, str]:
    candidates = [
        ("cx_tracked", "cy_tracked"),
        ("cx_tracking", "cy_tracking"),
        ("cx", "cy"),
        ("x", "y"),
    ]
    for x_col, y_col in candidates:
        if x_col in dataframe.columns and y_col in dataframe.columns:
            return x_col, y_col
    raise KeyError(
        "Could not resolve centroid columns. Expected one of "
        "cx_tracked/cy_tracked, cx_tracking/cy_tracking, cx/cy, or x/y."
    )


@dataclass(frozen=True)
class ZoneVisit:
    zone_label: str
    start_frame: int
    end_frame: int
    frame_count: int


@dataclass
class ZoneAnalysisResult:
    instance_name: str
    frame_count: int
    assay_profile: str = "generic"
    occupancy_frames: dict[str, int] = field(default_factory=dict)
    dwell_frames: dict[str, int] = field(default_factory=dict)
    entry_counts: dict[str, int] = field(default_factory=dict)
    first_entry_frames: dict[str, int] = field(default_factory=dict)
    barrier_adjacent_frames: int = 0
    transition_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    segments: list[ZoneVisit] = field(default_factory=list)
    outside_frames: int = 0
    aggregate_occupancy_frames: dict[str, int] = field(default_factory=dict)
    aggregate_entry_counts: dict[str, int] = field(default_factory=dict)
    assay_indices: dict[str, float | int | None] = field(default_factory=dict)

    def _seconds(self, fps: float | None, frames: int) -> float:
        if fps and fps > 0:
            return float(frames) / float(fps)
        return float(frames)

    def occupancy_seconds(self, fps: float | None) -> dict[str, float]:
        return {
            zone_label: self._seconds(fps, frames)
            for zone_label, frames in self.occupancy_frames.items()
        }

    def dwell_seconds(self, fps: float | None) -> dict[str, float]:
        return {
            zone_label: self._seconds(fps, frames)
            for zone_label, frames in self.dwell_frames.items()
        }

    def first_entry_seconds(self, fps: float | None) -> dict[str, float | None]:
        return {
            zone_label: (
                self._seconds(fps, frame) if frame is not None and frame >= 0 else None
            )
            for zone_label, frame in self.first_entry_frames.items()
        }

    def barrier_adjacent_seconds(self, fps: float | None) -> float:
        return self._seconds(fps, self.barrier_adjacent_frames)

    def total_transitions(self) -> int:
        return sum(sum(targets.values()) for targets in self.transition_counts.values())

    def to_summary_row(
        self,
        *,
        fps: float | None = None,
        include_transition_columns: bool = False,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "instance_name": self.instance_name,
            "assay_profile": self.assay_profile,
            "frame_count": self.frame_count,
            "outside_frames": self.outside_frames,
            "outside_seconds": self._seconds(fps, self.outside_frames),
            "barrier_adjacent_frames": self.barrier_adjacent_frames,
            "barrier_adjacent_seconds": self.barrier_adjacent_seconds(fps),
            "total_transitions": self.total_transitions(),
        }
        visit_lengths_by_zone: dict[str, list[int]] = defaultdict(list)
        for visit in self.segments:
            visit_lengths_by_zone[visit.zone_label].append(int(visit.frame_count))

        for zone_label in sorted(set(self.occupancy_frames) | set(self.entry_counts)):
            row[f"occupancy_frames__{zone_label}"] = self.occupancy_frames.get(
                zone_label, 0
            )
            row[f"occupancy_seconds__{zone_label}"] = self._seconds(
                fps, self.occupancy_frames.get(zone_label, 0)
            )
            row[f"dwell_frames__{zone_label}"] = self.dwell_frames.get(zone_label, 0)
            row[f"dwell_seconds__{zone_label}"] = self._seconds(
                fps, self.dwell_frames.get(zone_label, 0)
            )
            v_lens = visit_lengths_by_zone.get(zone_label, [])
            mean_v = (float(sum(v_lens)) / float(len(v_lens))) if v_lens else 0.0
            max_v = int(max(v_lens)) if v_lens else 0
            row[f"mean_visit_frames__{zone_label}"] = round(mean_v, 4)
            row[f"mean_visit_seconds__{zone_label}"] = (
                round(mean_v / float(fps), 6) if fps and fps > 0 else round(mean_v, 4)
            )
            row[f"max_visit_seconds__{zone_label}"] = self._seconds(fps, max_v)
            row[f"entry_count__{zone_label}"] = self.entry_counts.get(zone_label, 0)
            first_entry_frame = self.first_entry_frames.get(zone_label)
            row[f"first_entry_frame__{zone_label}"] = (
                int(first_entry_frame) if first_entry_frame is not None else None
            )
            row[f"first_entry_seconds__{zone_label}"] = (
                self._seconds(fps, first_entry_frame)
                if first_entry_frame is not None and first_entry_frame >= 0
                else None
            )
        for aggregate_key in sorted(
            set(self.aggregate_occupancy_frames) | set(self.aggregate_entry_counts)
        ):
            row[f"aggregate_occupancy_frames__{aggregate_key}"] = (
                self.aggregate_occupancy_frames.get(aggregate_key, 0)
            )
            row[f"aggregate_occupancy_seconds__{aggregate_key}"] = self._seconds(
                fps, self.aggregate_occupancy_frames.get(aggregate_key, 0)
            )
            row[f"aggregate_entry_count__{aggregate_key}"] = (
                self.aggregate_entry_counts.get(aggregate_key, 0)
            )

        if include_transition_columns:
            for source_label in sorted(self.transition_counts.keys()):
                targets = self.transition_counts[source_label]
                for target_label in sorted(targets.keys()):
                    row[f"transition_count__{source_label}__{target_label}"] = targets[
                        target_label
                    ]
        for idx_key in sorted(self.assay_indices.keys()):
            row[f"assay__{idx_key}"] = self.assay_indices[idx_key]
        return row


class GenericZoneEngine:
    """Generic zone analysis engine for arbitrary saved zone shapes."""

    def __init__(
        self,
        zone_specs: Sequence[ZoneShapeSpec],
        *,
        fps: float | None = None,
        point_columns: tuple[str, str] | None = None,
        include_body_parts: bool = False,
        anchor_part: str | None = None,
        allow_overlapping_point_zones: bool = False,
        assay_profile: str = "generic",
        min_body_overlap_fraction: float | None = None,
    ) -> None:
        self.zone_specs = [
            spec
            for spec in zone_specs
            if spec.is_zone and not getattr(spec, "is_exclusion_mask", False)
        ]
        self.fps = fps
        self.point_columns = point_columns
        self.include_body_parts = bool(include_body_parts)
        self.anchor_part = str(anchor_part).strip() if anchor_part else None
        self.allow_overlapping_point_zones = bool(allow_overlapping_point_zones)
        self.assay_profile = resolve_assay_profile(assay_profile).name
        if min_body_overlap_fraction is not None:
            frac = float(min_body_overlap_fraction)
            if not math.isfinite(frac) or frac <= 0.0 or frac > 1.0:
                raise ValueError(
                    "min_body_overlap_fraction must be in the interval (0, 1]."
                )
            self.min_body_overlap_fraction: float | None = frac
        else:
            self.min_body_overlap_fraction = None
        self._ordered_zone_specs = sorted(
            enumerate(self.zone_specs),
            key=lambda item: (_zone_area(item[1]), item[0]),
        )
        self._barrier_zone_labels = {
            spec.display_label
            for spec in self.zone_specs
            if _is_barrier_adjacent_zone(spec)
        }
        self._aggregate_zone_groups: dict[str, set[str]] = {
            "all_chambers": {
                spec.display_label for spec in self.zone_specs if _is_chamber_zone(spec)
            },
            "stim_chambers": {
                spec.display_label
                for spec in self.zone_specs
                if _is_stim_chamber_zone(spec)
            },
            "neutral_transit_zones": {
                spec.display_label
                for spec in self.zone_specs
                if _is_neutral_transit_zone(spec)
            },
        }

    def _resolve_zone_label(self, x: Any, y: Any) -> str | None:
        px = _optional_finite_float(x)
        py = _optional_finite_float(y)
        if px is None or py is None:
            return None
        point = (px, py)
        for _order, spec in self._ordered_zone_specs:
            try:
                if zone_shape_covers_point(spec, point):
                    return spec.display_label
            except Exception:
                continue
        return None

    def _zone_columns_for_dataframe(self, dataframe: pd.DataFrame) -> dict[str, str]:
        columns = {str(column) for column in dataframe.columns}
        mapping: dict[str, str] = {}
        seen: dict[str, int] = {}
        for spec in self.zone_specs:
            base = str(spec.display_label or spec.label or "zone").strip() or "zone"
            count = seen.get(base, 0) + 1
            seen[base] = count
            candidate = base if count == 1 else f"{base}_{count}"
            if candidate in columns:
                mapping[spec.display_label] = candidate
        return mapping

    def _primary_zone_label(self, zone_labels: set[str]) -> str | None:
        if not zone_labels:
            return None
        for _, spec in self._ordered_zone_specs:
            if spec.display_label in zone_labels:
                return spec.display_label
        return sorted(zone_labels)[0]

    def _aggregate_parent_body_parts(
        self,
        dataframe: pd.DataFrame,
        parent_label: str,
        covered_frames: set[Any],
    ) -> pd.DataFrame:
        prefix = f"{parent_label}:"
        inst_str = dataframe["instance_name"].fillna("").astype(str)
        part_mask = inst_str.str.startswith(prefix)
        if not part_mask.any():
            return dataframe.iloc[0:0].copy()
        sub = dataframe.loc[part_mask].copy()
        frame_col = _frame_column(sub)
        if frame_col is not None and covered_frames:
            sub = sub[~sub[frame_col].isin(covered_frames)]
        if sub.empty or frame_col is None:
            return sub
        agg_spec: dict[str, str] = {"instance_name": "first"}
        zone_cols = set(self._zone_columns_for_dataframe(sub).values())
        for col in sub.columns:
            if col in {frame_col, "instance_name"}:
                continue
            if col in zone_cols:
                sub[col] = _series_truthy_mask(sub[col]).astype(int)
                agg_spec[col] = "max"
            elif pd.api.types.is_numeric_dtype(sub[col]):
                agg_spec[col] = "mean"
            else:
                agg_spec[col] = "first"
        grouped = sub.groupby(frame_col, as_index=False, sort=False).agg(agg_spec)
        grouped["instance_name"] = parent_label
        return grouped

    def _prepare_instance_dataframe(
        self, dataframe: pd.DataFrame, instance_label: str
    ) -> pd.DataFrame:
        if dataframe.empty or "instance_name" not in dataframe.columns:
            return dataframe.iloc[0:0].copy()

        # For parent animal labels (no ':'), prefer '<instance>:<anchor_part>' when
        # anchor_part is configured, fall back to whole-animal '<instance>' rows, and
        # finally synthesize uncovered frames from '<instance>:<part>' body-part rows.
        if ":" not in str(instance_label):
            frame_col = _frame_column(dataframe)
            pieces: list[pd.DataFrame] = []
            covered_frames: set[Any] = set()

            if self.anchor_part:
                part_key = format_body_part_csv_instance_name(
                    str(instance_label), self.anchor_part
                )
                part_df = dataframe[dataframe["instance_name"] == part_key].copy()
                if not part_df.empty:
                    pieces.append(part_df)
                    if frame_col is not None:
                        covered_frames.update(part_df[frame_col].tolist())

            whole_df = dataframe[dataframe["instance_name"] == instance_label].copy()
            if not whole_df.empty:
                if frame_col is not None and covered_frames:
                    whole_df = whole_df[~whole_df[frame_col].isin(covered_frames)]
                if not whole_df.empty:
                    pieces.append(whole_df)
                    if frame_col is not None:
                        covered_frames.update(whole_df[frame_col].tolist())

            agg_parts_df = self._aggregate_parent_body_parts(
                dataframe, str(instance_label), covered_frames
            )
            if not agg_parts_df.empty:
                pieces.append(agg_parts_df)

            instance_df = (
                pd.concat(pieces, ignore_index=True)
                if pieces
                else dataframe.iloc[0:0].copy()
            )
        else:
            instance_df = dataframe[dataframe["instance_name"] == instance_label].copy()

        if instance_df.empty:
            return instance_df

        frame_col = _frame_column(instance_df)
        if frame_col is not None:
            instance_df = instance_df.sort_values(frame_col)
            instance_df = instance_df.drop_duplicates(subset=[frame_col], keep="last")
        else:
            instance_df = instance_df.sort_index()
        return instance_df

    def _iter_observations(
        self, dataframe: pd.DataFrame, instance_label: str
    ) -> Iterable[tuple[int, set[str]]]:
        instance_df = self._prepare_instance_dataframe(dataframe, instance_label)
        if instance_df.empty:
            return []
        frame_col = _frame_column(instance_df)
        if frame_col:
            frames = (
                pd.to_numeric(instance_df[frame_col], errors="coerce")
                .fillna(0)
                .astype(np.int64)
                .tolist()
            )
        else:
            frames = [_safe_int(idx) for idx in instance_df.index]

        n_rows = len(frames)
        zone_columns = self._zone_columns_for_dataframe(instance_df)
        if zone_columns:
            row_sets: list[set[str]] = [set() for _ in range(n_rows)]
            for label, column in zone_columns.items():
                if column not in instance_df.columns:
                    continue
                active_idx = np.flatnonzero(_series_truthy_mask(instance_df[column]))
                for pos in active_idx.tolist():
                    row_sets[pos].add(label)
            return list(zip(frames, row_sets))

        if self.min_body_overlap_fraction is not None and {
            "x1",
            "y1",
            "x2",
            "y2",
        }.issubset(instance_df.columns):
            from shapely.geometry import box as shapely_box

            x1s = pd.to_numeric(instance_df["x1"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            y1s = pd.to_numeric(instance_df["y1"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            x2s = pd.to_numeric(instance_df["x2"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            y2s = pd.to_numeric(instance_df["y2"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            zone_polys = [
                (spec.display_label, zone_shape_polygon(spec))
                for _order, spec in self._ordered_zone_specs
            ]
            row_sets_box: list[set[str]] = [set() for _ in range(n_rows)]
            thresh = float(self.min_body_overlap_fraction)
            for pos in range(n_rows):
                bx1, by1, bx2, by2 = x1s[pos], y1s[pos], x2s[pos], y2s[pos]
                if not (
                    math.isfinite(bx1)
                    and math.isfinite(by1)
                    and math.isfinite(bx2)
                    and math.isfinite(by2)
                ):
                    continue
                lo_x, hi_x = (bx1, bx2) if bx1 <= bx2 else (bx2, bx1)
                lo_y, hi_y = (by1, by2) if by1 <= by2 else (by2, by1)
                if hi_x - lo_x <= 0.0 or hi_y - lo_y <= 0.0:
                    continue
                body_geom = shapely_box(lo_x, lo_y, hi_x, hi_y)
                body_area = float(body_geom.area)
                if body_area <= 0.0:
                    continue
                for z_label, z_poly in zone_polys:
                    if z_poly is None or z_poly.is_empty:
                        continue
                    inter_area = float(body_geom.intersection(z_poly).area)
                    if (inter_area / body_area) >= thresh:
                        row_sets_box[pos].add(z_label)
                        if not self.allow_overlapping_point_zones:
                            break
            return list(zip(frames, row_sets_box))

        if self.point_columns is not None:
            x_col, y_col = self.point_columns
            if x_col not in instance_df.columns or y_col not in instance_df.columns:
                x_col, y_col = _shape_point_columns(instance_df)
        else:
            x_col, y_col = _shape_point_columns(instance_df)

        xs = pd.to_numeric(instance_df[x_col], errors="coerce").to_numpy(
            dtype=np.float64
        )
        ys = pd.to_numeric(instance_df[y_col], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if self.allow_overlapping_point_zones:
            row_sets_xy: list[set[str]] = [set() for _ in range(n_rows)]
            finite_idx = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
            if finite_idx.size > 0:
                finite_xs = xs[finite_idx]
                finite_ys = ys[finite_idx]
                for _order, spec in self._ordered_zone_specs:
                    covered = zone_shape_covers_points_xy(spec, finite_xs, finite_ys)
                    if np.any(covered):
                        hit_idx = finite_idx[covered]
                        disp = spec.display_label
                        for pos in hit_idx.tolist():
                            row_sets_xy[pos].add(disp)
            return list(zip(frames, row_sets_xy))

        assigned: list[str | None] = [None] * n_rows
        unassigned = np.isfinite(xs) & np.isfinite(ys)
        for _order, spec in self._ordered_zone_specs:
            if not np.any(unassigned):
                break
            unassigned_idx = np.flatnonzero(unassigned)
            covered = zone_shape_covers_points_xy(
                spec, xs[unassigned_idx], ys[unassigned_idx]
            )
            if np.any(covered):
                hit_idx = unassigned_idx[covered]
                disp = spec.display_label
                for pos in hit_idx.tolist():
                    assigned[pos] = disp
                unassigned[hit_idx] = False

        return [
            (frame, {lbl} if lbl is not None else set())
            for frame, lbl in zip(frames, assigned)
        ]

    def analyze_instance(
        self, dataframe: pd.DataFrame, instance_label: str
    ) -> ZoneAnalysisResult:
        observations = list(self._iter_observations(dataframe, instance_label))
        occupancy_frames: Counter[str] = Counter()
        dwell_frames: Counter[str] = Counter()
        entry_counts: Counter[str] = Counter()
        first_entry_frames: dict[str, int] = {}
        transition_counts: dict[str, Counter[str]] = defaultdict(Counter)
        segments: list[ZoneVisit] = []
        barrier_adjacent_frames = 0
        outside_frames = 0
        aggregate_occupancy_frames: Counter[str] = Counter()
        aggregate_entry_counts: Counter[str] = Counter()

        active_zone_segments: dict[str, tuple[int, int, int]] = {}
        last_valid_zone: str | None = None
        outside_gap_frames = 0
        prev_frame: int | None = None

        def finalize_zone_segment(zone_label: str) -> None:
            segment = active_zone_segments.pop(zone_label, None)
            if segment is None:
                return
            start_frame, end_frame, frame_count = segment
            segments.append(
                ZoneVisit(
                    zone_label=zone_label,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    frame_count=frame_count,
                )
            )
            dwell_frames[zone_label] += frame_count

        def finalize_all_segments() -> None:
            for zone_label in list(active_zone_segments.keys()):
                finalize_zone_segment(zone_label)

        for frame, zone_labels in observations:
            if not zone_labels:
                outside_frames += 1
            else:
                for zone_label in sorted(zone_labels):
                    occupancy_frames[zone_label] += 1
                if zone_labels & self._barrier_zone_labels:
                    barrier_adjacent_frames += 1
                for key, labels in self._aggregate_zone_groups.items():
                    if zone_labels & labels:
                        aggregate_occupancy_frames[key] += 1

            gap_break = prev_frame is not None and frame - prev_frame > 1
            if gap_break:
                finalize_all_segments()

            for zone_label in list(active_zone_segments.keys()):
                if zone_label not in zone_labels:
                    finalize_zone_segment(zone_label)

            entered_aggregate_groups: set[str] = set()
            for zone_label in sorted(zone_labels):
                if zone_label not in active_zone_segments:
                    active_zone_segments[zone_label] = (frame, frame, 1)
                    entry_counts[zone_label] += 1
                    for key, labels in self._aggregate_zone_groups.items():
                        if zone_label in labels and key not in entered_aggregate_groups:
                            entered_aggregate_groups.add(key)
                            aggregate_entry_counts[key] += 1
                    if zone_label not in first_entry_frames:
                        first_entry_frames[zone_label] = frame
                else:
                    start_frame, _, frame_count = active_zone_segments[zone_label]
                    active_zone_segments[zone_label] = (
                        start_frame,
                        frame,
                        frame_count + 1,
                    )

            primary_zone = self._primary_zone_label(zone_labels)
            if gap_break:
                last_valid_zone = primary_zone
                outside_gap_frames = 0
            elif primary_zone is None:
                outside_gap_frames += 1
            else:
                if (
                    last_valid_zone is not None
                    and primary_zone != last_valid_zone
                    and outside_gap_frames <= 1
                ):
                    transition_counts[last_valid_zone][primary_zone] += 1
                last_valid_zone = primary_zone
                outside_gap_frames = 0

            prev_frame = frame

        finalize_all_segments()

        result = ZoneAnalysisResult(
            instance_name=instance_label,
            frame_count=len(observations),
            assay_profile=self.assay_profile,
            occupancy_frames=dict(occupancy_frames),
            dwell_frames=dict(dwell_frames),
            entry_counts=dict(entry_counts),
            first_entry_frames=first_entry_frames,
            barrier_adjacent_frames=barrier_adjacent_frames,
            transition_counts={
                src: dict(targets) for src, targets in transition_counts.items()
            },
            segments=segments,
            outside_frames=outside_frames,
            aggregate_occupancy_frames=dict(aggregate_occupancy_frames),
            aggregate_entry_counts=dict(aggregate_entry_counts),
        )
        result.assay_indices = compute_assay_indices(
            result,
            assay_profile=self.assay_profile,
            fps=self.fps,
        )
        return result

    def analyze_dataframe(
        self,
        dataframe: pd.DataFrame,
        *,
        include_body_parts: bool | None = None,
    ) -> dict[str, ZoneAnalysisResult]:
        if dataframe.empty or "instance_name" not in dataframe.columns:
            return {}
        keep_parts = (
            self.include_body_parts
            if include_body_parts is None
            else bool(include_body_parts)
        )
        unique_names = [
            str(x) for x in dataframe["instance_name"].dropna().astype(str).unique()
        ]
        base_parents = {n for n in unique_names if ":" not in n}
        known_parents = base_parents if base_parents else None
        target_subjects: list[str] = []
        seen_subjects: set[str] = set()
        for instance_label in unique_names:
            if keep_parts:
                if instance_label not in seen_subjects:
                    seen_subjects.add(instance_label)
                    target_subjects.append(instance_label)
                continue
            parent, part = split_body_part_csv_instance_name(
                instance_label,
                known_parents=known_parents,
            )
            subject = parent if part else instance_label
            if subject and subject not in seen_subjects:
                seen_subjects.add(subject)
                target_subjects.append(subject)

        results: dict[str, ZoneAnalysisResult] = {}
        for subject_label in target_subjects:
            sub_res = self.analyze_instance(dataframe, subject_label)
            if self.assay_profile == "novel_object_recognition":
                self._enrich_nor_nose_orientation(dataframe, subject_label, sub_res)
            results[subject_label] = sub_res
        return results

    def _enrich_nor_nose_orientation(
        self,
        dataframe: pd.DataFrame,
        subject: str,
        result: ZoneAnalysisResult,
    ) -> None:
        """Attach nose-oriented NOR exploration indices when nose+body tracks and object zones exist."""
        import math

        novel_spec = None
        fam_spec = None
        for spec in self.zone_specs:
            low = str(spec.label or "").strip().lower()
            if "novel" in low and novel_spec is None:
                novel_spec = spec
            elif "familiar" in low and fam_spec is None:
                fam_spec = spec
        if novel_spec is None or fam_spec is None:
            return

        frame_col = _frame_column(dataframe)
        if frame_col is None:
            return
        if self.point_columns is not None and set(self.point_columns).issubset(
            dataframe.columns
        ):
            x_col, y_col = self.point_columns
        else:
            try:
                x_col, y_col = _shape_point_columns(dataframe)
            except KeyError:
                return

        inst_str = dataframe["instance_name"].astype(str)
        body_df = dataframe[inst_str == subject]
        nose_canonical = format_body_part_csv_instance_name(subject, "nose").lower()
        nose_candidates = {
            nose_canonical,
            f"{subject.lower()}:nose",
            f"{subject.lower()}_nose",
        }
        nose_df = dataframe[inst_str.str.lower().isin(nose_candidates)]
        if body_df.empty or nose_df.empty:
            return

        body_map = {
            int(float(r[frame_col])): (float(r[x_col]), float(r[y_col]))
            for _, r in body_df.dropna(subset=[frame_col, x_col, y_col]).iterrows()
        }
        nose_map = {
            int(float(r[frame_col])): (float(r[x_col]), float(r[y_col]))
            for _, r in nose_df.dropna(subset=[frame_col, x_col, y_col]).iterrows()
        }
        shared = sorted(set(body_map.keys()) & set(nose_map.keys()))
        if not shared:
            return

        nov_poly = zone_shape_polygon(novel_spec)
        fam_poly = zone_shape_polygon(fam_spec)
        if nov_poly is None or fam_poly is None:
            return
        nov_c = (float(nov_poly.centroid.x), float(nov_poly.centroid.y))
        fam_c = (float(fam_poly.centroid.x), float(fam_poly.centroid.y))
        inter_r = max(
            math.sqrt(max(1.0, float(nov_poly.area)) / math.pi),
            math.sqrt(max(1.0, float(fam_poly.area)) / math.pi),
        )
        obj_r = inter_r * 0.55

        fps_val = (
            float(self.fps)
            if (self.fps is not None and float(self.fps) > 0.0)
            else 30.0
        )
        oriented = compute_nor_nose_oriented_exploration(
            [nose_map[f] for f in shared],
            [body_map[f] for f in shared],
            novel_center_xy=nov_c,
            familiar_center_xy=fam_c,
            object_radius=obj_r,
            interaction_radius=inter_r,
            fps=fps_val,
        )
        for k, v in oriented.items():
            if not k.endswith("_frames"):
                result.assay_indices[k] = v

    def occupancy_seconds_for_instance(
        self, dataframe: pd.DataFrame, instance_label: str
    ) -> dict[str, float]:
        return self.analyze_instance(dataframe, instance_label).occupancy_seconds(
            self.fps
        )

    def occupancy_frames_for_instance(
        self, dataframe: pd.DataFrame, instance_label: str
    ) -> dict[str, int]:
        return self.analyze_instance(dataframe, instance_label).occupancy_frames

    def transition_counts_for_instance(
        self, dataframe: pd.DataFrame, instance_label: str
    ) -> dict[str, dict[str, int]]:
        return self.analyze_instance(dataframe, instance_label).transition_counts

    def entry_counts_for_instance(
        self, dataframe: pd.DataFrame, instance_label: str
    ) -> dict[str, int]:
        return self.analyze_instance(dataframe, instance_label).entry_counts

    def dwell_frames_for_instance(
        self, dataframe: pd.DataFrame, instance_label: str
    ) -> dict[str, int]:
        return self.analyze_instance(dataframe, instance_label).dwell_frames

    def barrier_adjacent_frames_for_instance(
        self, dataframe: pd.DataFrame, instance_label: str
    ) -> int:
        return self.analyze_instance(dataframe, instance_label).barrier_adjacent_frames

    def summary_dataframe(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        results = self.analyze_dataframe(dataframe)
        rows = [
            result.to_summary_row(fps=self.fps, include_transition_columns=True)
            for result in results.values()
        ]
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).set_index("instance_name")


@dataclass(frozen=True)
class ContestedZoneDisplacement:
    """Directed resource-zone displacement event (challenger enters and incumbent exits)."""

    zone_label: str
    winner: str
    loser: str
    frame_number: int
    timestamp_s: float
    behavior: str = "zone_displacement"

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_label": self.zone_label,
            "winner": self.winner,
            "loser": self.loser,
            "frame_number": int(self.frame_number),
            "timestamp_s": round(float(self.timestamp_s), 6),
            "behavior": self.behavior,
        }


@dataclass(frozen=True)
class ContestedZoneSummaryRow:
    """Per-(zone, instance) solo vs. contested resource occupancy and displacement stats."""

    zone_label: str
    instance_name: str
    solo_frames: int
    solo_seconds: float
    contested_frames: int
    contested_seconds: float
    total_frames: int
    total_seconds: float
    displacements_won: int
    displacements_lost: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_label": self.zone_label,
            "instance_name": self.instance_name,
            "solo_frames": int(self.solo_frames),
            "solo_seconds": round(float(self.solo_seconds), 6),
            "contested_frames": int(self.contested_frames),
            "contested_seconds": round(float(self.contested_seconds), 6),
            "total_frames": int(self.total_frames),
            "total_seconds": round(float(self.total_seconds), 6),
            "displacements_won": int(self.displacements_won),
            "displacements_lost": int(self.displacements_lost),
        }


def analyze_contested_zones(
    dataframe: pd.DataFrame,
    zone_specs: Sequence[ZoneShapeSpec],
    *,
    target_zones: Sequence[str] | None = None,
    fps: float = 30.0,
    point_columns: tuple[str, str] | None = None,
    anchor_part: str | None = None,
    displacement_window_frames: int = 15,
    min_retain_frames: int = 2,
) -> dict[str, Any]:
    """Analyze multi-animal exclusive vs. contested zone occupancy and directed displacements.

    Ideal for resource-competition paradigms such as the Warm Spot Test (WST) and
    Food Pellet Competition Test (FPCT) where multiple animals compete for a small
    target zone.
    """
    fps_val = float(fps) if float(fps) > 0.0 else 30.0
    engine = GenericZoneEngine(
        zone_specs,
        fps=fps_val,
        point_columns=point_columns,
        anchor_part=anchor_part,
        allow_overlapping_point_zones=True,
    )
    if dataframe.empty or "instance_name" not in dataframe.columns:
        return {"summaries": [], "displacements": []}

    target_filter = (
        {str(z).strip() for z in target_zones if str(z).strip()}
        if target_zones is not None
        else {spec.display_label for spec in engine.zone_specs}
    )

    unique_names = [
        str(x) for x in dataframe["instance_name"].dropna().astype(str).unique()
    ]
    base_parents = {n for n in unique_names if ":" not in n}
    known_parents = base_parents if base_parents else None
    subjects: list[str] = []
    for inst in unique_names:
        parent, part = split_body_part_csv_instance_name(
            inst, known_parents=known_parents
        )
        subj = parent if part else inst
        if subj and subj not in subjects:
            subjects.append(subj)
    subjects.sort()

    # occupants_by_zone[zone][frame] = set of subject names inside zone
    occupants_by_zone: dict[str, dict[int, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    all_frames_by_zone: dict[str, set[int]] = defaultdict(set)
    for subj in subjects:
        for frame, zset in engine._iter_observations(dataframe, subj):
            for z in zset:
                if z in target_filter:
                    occupants_by_zone[z][int(frame)].add(subj)
                    all_frames_by_zone[z].add(int(frame))

    solo_counts: dict[tuple[str, str], int] = Counter()
    contested_counts: dict[tuple[str, str], int] = Counter()
    won_counts: dict[tuple[str, str], int] = Counter()
    lost_counts: dict[tuple[str, str], int] = Counter()
    displacements: list[ContestedZoneDisplacement] = []

    win_f = max(1, int(displacement_window_frames))
    retain_f = max(1, int(min_retain_frames))

    for z_label in sorted(target_filter):
        f_map = occupants_by_zone.get(z_label)
        if not f_map:
            continue
        sorted_frames = sorted(f_map.keys())
        for f in sorted_frames:
            occ_set = f_map[f]
            if len(occ_set) == 1:
                only = next(iter(occ_set))
                solo_counts[(z_label, only)] += 1
            elif len(occ_set) >= 2:
                for subj in occ_set:
                    contested_counts[(z_label, subj)] += 1

        # Detect displacement: incumbent B is in zone at frame f-1, challenger A enters
        # (not in zone at f-1, present at f), and within displacement_window_frames B exits
        # while A remains inside for at least min_retain_frames consecutive frames.
        f_min, f_max = sorted_frames[0], sorted_frames[-1]
        recent_events: set[tuple[str, str, int]] = set()
        for f in sorted_frames:
            cur_set = f_map.get(f, set())
            prev_set = f_map.get(f - 1, set()) if f > f_min else set()
            entrants = cur_set - prev_set
            incumbents = prev_set & cur_set
            if not entrants or not incumbents:
                continue
            for challenger in sorted(entrants):
                for incumbent in sorted(incumbents):
                    if challenger == incumbent:
                        continue
                    # Look ahead up to win_f frames for incumbent exit while challenger stays
                    displaced_frame: int | None = None
                    for fwd in range(f + 1, min(f_max + 1, f + win_f + 1)):
                        fwd_set = f_map.get(fwd, set())
                        if incumbent not in fwd_set and challenger in fwd_set:
                            # Verify challenger retains zone for min_retain_frames
                            retained = all(
                                challenger in f_map.get(fwd + r, set())
                                for r in range(retain_f)
                            )
                            if retained:
                                displaced_frame = fwd
                                break
                    if displaced_frame is not None:
                        dedup_key = (
                            challenger,
                            incumbent,
                            displaced_frame // max(1, win_f),
                        )
                        if dedup_key in recent_events:
                            continue
                        recent_events.add(dedup_key)
                        won_counts[(z_label, challenger)] += 1
                        lost_counts[(z_label, incumbent)] += 1
                        displacements.append(
                            ContestedZoneDisplacement(
                                zone_label=z_label,
                                winner=challenger,
                                loser=incumbent,
                                frame_number=displaced_frame,
                                timestamp_s=float(displaced_frame) / fps_val,
                            )
                        )

    summaries: list[ContestedZoneSummaryRow] = []
    for z_label in sorted(target_filter):
        for subj in subjects:
            s_f = int(solo_counts.get((z_label, subj), 0))
            c_f = int(contested_counts.get((z_label, subj), 0))
            tot_f = s_f + c_f
            if (
                tot_f == 0
                and won_counts.get((z_label, subj), 0) == 0
                and lost_counts.get((z_label, subj), 0) == 0
            ):
                continue
            summaries.append(
                ContestedZoneSummaryRow(
                    zone_label=z_label,
                    instance_name=subj,
                    solo_frames=s_f,
                    solo_seconds=float(s_f) / fps_val,
                    contested_frames=c_f,
                    contested_seconds=float(c_f) / fps_val,
                    total_frames=tot_f,
                    total_seconds=float(tot_f) / fps_val,
                    displacements_won=int(won_counts.get((z_label, subj), 0)),
                    displacements_lost=int(lost_counts.get((z_label, subj), 0)),
                )
            )
    displacements.sort(key=lambda d: (d.frame_number, d.zone_label, d.winner, d.loser))
    return {
        "summaries": summaries,
        "displacements": displacements,
    }


def compute_multi_keypoint_entry_events(
    pose_source: Any,
    zone_specs: Sequence[ZoneShapeSpec],
    *,
    entry_rule: str = "all_paws_inside",
    required_keypoints: Sequence[str] | None = None,
    fps: float = 30.0,
    min_confidence: float | None = None,
    source_format: str = "auto",
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute anatomical multi-keypoint zone entry triggers (e.g. ``all_paws_inside``).

    Operationalizes ethological entry standards such as FPCT (eLife 103748 Fig. 1—fig.
    supp. 4, where latency starts when all four legs have entered the chamber), EPM, and
    Y-Maze. Returns ``results[instance_name][zone_label]`` with ``first_entry_frame``,
    ``first_entry_seconds``, ``occupancy_frames``, ``occupancy_seconds``, and ``entry_count``.
    """
    from annolid.annotation.pose_interop.converters import read_pose_dataset
    from annolid.annotation.pose_interop.model import PoseDataset

    dataset = (
        pose_source
        if isinstance(pose_source, PoseDataset)
        else read_pose_dataset(pose_source, source_format=source_format)
    )
    fps_val = float(fps) if float(fps) > 0.0 else 30.0
    zones = [spec for spec in zone_specs if spec.is_zone]
    rule = str(entry_rule or "all_paws_inside").strip().lower()

    paw_sets = (
        ("left_forepaw", "right_forepaw", "left_hindpaw", "right_hindpaw"),
        ("near_forepaw", "far_forepaw", "near_hindpaw", "far_hindpaw"),
        ("left_front_paw", "right_front_paw", "left_hind_paw", "right_hind_paw"),
    )
    req_norm = (
        [str(k).strip().lower() for k in required_keypoints if str(k).strip()]
        if required_keypoints
        else None
    )

    # Track per-(instance, zone) active state across ordered frames
    active: dict[tuple[str, str], bool] = {}
    prev_frame: dict[str, int] = {}
    occ: dict[tuple[str, str], int] = Counter()
    entries: dict[tuple[str, str], int] = Counter()
    first_entry: dict[tuple[str, str], int] = {}
    seen_instances: set[str] = set()

    for frame in sorted(dataset.frames, key=lambda f: int(f.frame_index)):
        fidx = int(frame.frame_index)
        for inst in frame.instances:
            inst_name = str(inst.instance_name or "").strip()
            if not inst_name:
                continue
            seen_instances.add(inst_name)
            pts: dict[str, tuple[float, float]] = {}
            for kp_name, pt in inst.keypoints.items():
                if not pt.is_valid or int(pt.visibility) <= 0:
                    continue
                if min_confidence is not None and pt.score is not None:
                    if float(pt.score) < float(min_confidence):
                        continue
                pts[kp_name.lower()] = (float(pt.x), float(pt.y))

            # Determine required keypoint coordinates for this frame
            if req_norm is not None:
                if not all(k in pts for k in req_norm):
                    selected_pts: list[tuple[float, float]] = []
                else:
                    selected_pts = [pts[k] for k in req_norm]
            elif rule == "all_visible":
                selected_pts = list(pts.values())
            elif rule == "all_paws_inside":
                matched_set = next(
                    (pset for pset in paw_sets if all(k in pts for k in pset)),
                    None,
                )
                if matched_set is not None:
                    selected_pts = [pts[k] for k in matched_set]
                else:
                    # Fallback to any paw/limb keypoints if >= 2 are present, else empty
                    paw_like = [
                        v
                        for k, v in pts.items()
                        if any(tok in k for tok in ("paw", "foot", "claw", "limb"))
                    ]
                    selected_pts = paw_like if len(paw_like) >= 2 else []
            else:
                raise ValueError(
                    f"Unsupported entry_rule {entry_rule!r}; expected 'all_paws_inside' or 'all_visible'."
                )

            gap = inst_name in prev_frame and (fidx - prev_frame[inst_name] > 1)
            prev_frame[inst_name] = fidx

            for spec in zones:
                z_lbl = spec.display_label
                key = (inst_name, z_lbl)
                is_inside = bool(selected_pts) and all(
                    zone_shape_covers_point(spec, pt) for pt in selected_pts
                )
                was_inside = False if gap else active.get(key, False)
                if is_inside:
                    occ[key] += 1
                    if not was_inside:
                        entries[key] += 1
                        if key not in first_entry:
                            first_entry[key] = fidx
                active[key] = is_inside

    output: dict[str, dict[str, dict[str, Any]]] = {}
    for inst_name in sorted(seen_instances):
        inst_dict: dict[str, dict[str, Any]] = {}
        for spec in zones:
            z_lbl = spec.display_label
            key = (inst_name, z_lbl)
            fe = first_entry.get(key)
            o_f = int(occ.get(key, 0))
            inst_dict[z_lbl] = {
                "entry_rule": rule,
                "first_entry_frame": int(fe) if fe is not None else None,
                "first_entry_seconds": (
                    round(float(fe) / fps_val, 6) if fe is not None else None
                ),
                "occupancy_frames": o_f,
                "occupancy_seconds": round(float(o_f) / fps_val, 6),
                "entry_count": int(entries.get(key, 0)),
            }
        output[inst_name] = inst_dict
    return output


def summarize_zone_analysis_by_epochs(
    engine: GenericZoneEngine,
    dataframe: pd.DataFrame,
    instance_name: str,
    epochs: Sequence[Any],
    *,
    fps: float | None = None,
    timestamps: Any = None,
    include_transition_columns: bool = False,
) -> list[dict[str, Any]]:
    """Run ``engine.analyze_instance`` over each named experimental epoch window.

    Returns one tidy summary dict per epoch (with ``epoch``, ``start_frame``,
    ``end_frame``, ``start_s``, ``end_s``, ``duration_s`` plus all standard
    ``ZoneAnalysisResult.to_summary_row`` metrics).
    """
    from annolid.domain.epochs import parse_epoch_specs, resolve_epoch_bounds

    specs = parse_epoch_specs(epochs)
    if not specs or dataframe is None or dataframe.empty:
        return []

    frame_col = _frame_column(dataframe)
    if frame_col is None:
        return []

    frame_vals = pd.to_numeric(dataframe[frame_col], errors="coerce")
    valid_frames = frame_vals.dropna()
    if valid_frames.empty:
        return []
    total_frames = int(valid_frames.max()) + 1
    eff_fps = fps if (fps is not None and float(fps) > 0.0) else engine.fps
    resolved_epochs = resolve_epoch_bounds(
        specs,
        fps=eff_fps,
        timestamps=timestamps,
        total_frames=total_frames,
    )

    rows: list[dict[str, Any]] = []
    for ep in resolved_epochs:
        mask = (
            frame_vals.notna()
            & (frame_vals >= ep.start_frame)
            & (frame_vals < ep.end_frame)
        )
        ep_df = dataframe.loc[mask]
        res = engine.analyze_instance(ep_df, instance_name)
        row: dict[str, Any] = {
            "epoch": ep.name,
            "epoch_start_frame": ep.start_frame,
            "epoch_end_frame": ep.end_frame,
            "epoch_start_s": round(ep.start_s, 6),
            "epoch_end_s": round(ep.end_s, 6),
            "epoch_duration_s": round(ep.duration_s, 6),
        }
        row.update(
            res.to_summary_row(
                fps=eff_fps,
                include_transition_columns=include_transition_columns,
            )
        )
        for z_spec in engine.zone_specs:
            z_lbl = z_spec.display_label
            row.setdefault(f"occupancy_frames__{z_lbl}", 0)
            row.setdefault(f"occupancy_seconds__{z_lbl}", 0.0)
            row.setdefault(f"dwell_frames__{z_lbl}", 0)
            row.setdefault(f"dwell_seconds__{z_lbl}", 0.0)
            row.setdefault(f"entry_count__{z_lbl}", 0)
        rows.append(row)
    return rows
