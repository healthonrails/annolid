"""Track QC report models, review-queue ranking, formatting, and atomic writers.

Provides the immutable report/issue dataclasses, contiguous review-bout
clustering, human-readable summary table formatting, and atomic JSON/CSV
report serialization used by :mod:`annolid.postprocessing.track_qc`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import io
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "InstanceTrackSummary",
    "ReviewBout",
    "TrackQCIssue",
    "TrackQCReport",
    "build_review_queue",
    "format_track_qc_report_table",
    "write_review_queue_csv",
    "write_track_qc_issues_csv",
    "write_track_qc_report_json",
]

_SEVERITY_RANK = {"error": 3, "warning": 2, "info": 1}

_RECOMMENDED_ACTION_BY_CODE = {
    "identity_swap_suspect": "verify_identity_or_swap",
    "duplicate_instance": "deduplicate_or_relabel_instance",
    "ambiguous_keypoint_ownership": "assign_keypoint_group_or_instance",
    "body_part_missing_parent": "link_or_relabel_body_part_parent",
    "body_part_outside_instance": "clamp_or_resegment_body_part",
    "body_part_overlap": "resolve_sibling_body_part_overlap",
    "spatial_overlap": "inspect_close_contact_masks",
    "anatomical_edge_outlier": "check_keypoint_outlier",
    "keypoint_velocity_spike": "check_keypoint_outlier",
    "velocity_spike": "verify_jump_or_id_switch",
    "area_jump": "inspect_merged_or_fragmented_mask",
    "missing_instance_gap": "fill_or_repropagate_occlusion_gap",
    "count_mismatch": "verify_missing_or_extra_animal",
    "low_confidence": "confirm_low_confidence_prediction",
}


@dataclass(frozen=True)
class TrackQCIssue:
    """Single tracking anomaly or quality-control finding."""

    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    frame_start: int
    frame_end: int
    anchor_frame: int
    instances: Tuple[str, ...] = ()
    score: float = 1.0
    metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "frame_start": int(self.frame_start),
            "frame_end": int(self.frame_end),
            "anchor_frame": int(self.anchor_frame),
            "instances": list(self.instances),
            "score": round(float(self.score), 6),
            "metrics": {
                str(k): round(float(v), 6)
                for k, v in sorted(self.metrics.items())
                if math.isfinite(float(v))
            },
        }


@dataclass(frozen=True)
class InstanceTrackSummary:
    """Per-instance coverage, motion, and confidence summary across the recording."""

    instance: str
    observed_frames: int
    missing_frames: int
    coverage_ratio: float
    duplicate_frames: int
    median_speed_px_per_frame: float
    max_speed_px_per_frame: float
    median_area_px: float
    mean_score: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instance": self.instance,
            "observed_frames": int(self.observed_frames),
            "missing_frames": int(self.missing_frames),
            "coverage_ratio": round(float(self.coverage_ratio), 6),
            "duplicate_frames": int(self.duplicate_frames),
            "median_speed_px_per_frame": round(
                float(self.median_speed_px_per_frame), 6
            ),
            "max_speed_px_per_frame": round(float(self.max_speed_px_per_frame), 6),
            "median_area_px": round(float(self.median_area_px), 6),
            "mean_score": (
                round(float(self.mean_score), 6)
                if self.mean_score is not None
                else None
            ),
        }


@dataclass(frozen=True)
class ReviewBout:
    """Ranked contiguous window of anomalous frames for active-learning review."""

    rank: int
    frame_start: int
    frame_end: int
    anchor_frame: int
    risk_score: float
    max_severity: str
    instances: Tuple[str, ...]
    issue_codes: Tuple[str, ...]
    issue_count: int
    recommended_action: str
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": int(self.rank),
            "frame_start": int(self.frame_start),
            "frame_end": int(self.frame_end),
            "anchor_frame": int(self.anchor_frame),
            "risk_score": round(float(self.risk_score), 6),
            "max_severity": self.max_severity,
            "instances": list(self.instances),
            "issue_codes": list(self.issue_codes),
            "issue_count": int(self.issue_count),
            "recommended_action": self.recommended_action,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class TrackQCReport:
    """Complete tracking quality-control report and prioritized review queue."""

    source_path: str
    source_kind: str  # "labelme_dir" | "tracking_csv"
    frame_min: Optional[int]
    frame_max: Optional[int]
    total_frame_span: int
    observed_frame_count: int
    expected_instances: int
    fps: Optional[float]
    instances: Tuple[InstanceTrackSummary, ...]
    issues: Tuple[TrackQCIssue, ...]
    review_queue: Tuple[ReviewBout, ...]

    @property
    def error_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "warning")

    @property
    def info_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "info")

    @property
    def has_errors(self) -> bool:
        return self.error_count > 0

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    @property
    def issue_counts(self) -> Dict[str, int]:
        return dict(Counter(item.code for item in self.issues))

    def is_clean(self, *, strict: bool = False) -> bool:
        if strict:
            return self.error_count == 0 and self.warning_count == 0
        return self.error_count == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_kind": self.source_kind,
            "frame_min": self.frame_min,
            "frame_max": self.frame_max,
            "total_frame_span": int(self.total_frame_span),
            "observed_frame_count": int(self.observed_frame_count),
            "expected_instances": int(self.expected_instances),
            "fps": round(float(self.fps), 6) if self.fps is not None else None,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "has_errors": self.has_errors,
            "instances": [item.to_dict() for item in self.instances],
            "issues": [item.to_dict() for item in self.issues],
            "review_queue": [item.to_dict() for item in self.review_queue],
        }


def build_review_queue(
    issues: Sequence[TrackQCIssue],
    *,
    merge_gap_frames: int,
    top_k: Optional[int],
) -> Tuple[ReviewBout, ...]:
    """Cluster temporally nearby issues into ranked active-learning review bouts."""
    if not issues:
        return ()

    sorted_issues = sorted(
        issues,
        key=lambda item: (item.frame_start, item.frame_end, -item.score),
    )
    clusters: List[List[TrackQCIssue]] = []
    current_cluster: List[TrackQCIssue] = [sorted_issues[0]]
    current_end = sorted_issues[0].frame_end

    for issue in sorted_issues[1:]:
        if issue.frame_start <= current_end + max(0, int(merge_gap_frames)):
            current_cluster.append(issue)
            current_end = max(current_end, issue.frame_end)
        else:
            clusters.append(current_cluster)
            current_cluster = [issue]
            current_end = issue.frame_end
    clusters.append(current_cluster)

    unranked: List[Tuple[float, int, Dict[str, Any]]] = []
    for cluster in clusters:
        f_start = min(item.frame_start for item in cluster)
        f_end = max(item.frame_end for item in cluster)

        # Pick the exact anchor frame inside the bout with highest concentrated risk.
        anchor_weights: Dict[int, float] = defaultdict(float)
        for item in cluster:
            anchor_weights[item.anchor_frame] += float(item.score) * (
                1.0 + 0.5 * _SEVERITY_RANK.get(item.severity, 1)
            )
        anchor_frame = max(
            sorted(anchor_weights),
            key=lambda frame_idx: anchor_weights[frame_idx],
        )

        max_sev = max(
            (item.severity for item in cluster),
            key=lambda sev: _SEVERITY_RANK.get(sev, 0),
        )
        # Rank bouts by peak issue severity + log-damped cumulative evidence so a
        # 200-frame missing-gap warning doesn't drown out a sharp 2-frame ID swap.
        peak_score = max(float(item.score) for item in cluster)
        extra_score = sum(float(item.score) for item in cluster) - peak_score
        risk_score = peak_score + 0.35 * math.log1p(max(0.0, extra_score))

        # Order issue codes by their highest contribution in the bout.
        code_peak: Dict[str, float] = defaultdict(float)
        for item in cluster:
            code_peak[item.code] = max(code_peak[item.code], float(item.score))
        ordered_codes = tuple(
            sorted(
                code_peak,
                key=lambda c: (-code_peak[c], c),
            )
        )
        primary_code = ordered_codes[0]
        recommended_action = _RECOMMENDED_ACTION_BY_CODE.get(
            primary_code, "inspect_frame_window"
        )
        instances = tuple(
            sorted({inst for item in cluster for inst in item.instances if inst})
        )
        primary_issue = max(cluster, key=lambda item: (item.score, -item.anchor_frame))
        unranked.append(
            (
                risk_score,
                f_start,
                {
                    "frame_start": f_start,
                    "frame_end": f_end,
                    "anchor_frame": anchor_frame,
                    "risk_score": risk_score,
                    "max_severity": max_sev,
                    "instances": instances,
                    "issue_codes": ordered_codes,
                    "issue_count": len(cluster),
                    "recommended_action": recommended_action,
                    "summary": primary_issue.message,
                },
            )
        )

    unranked.sort(key=lambda entry: (-entry[0], entry[1]))
    if top_k is not None and int(top_k) > 0:
        unranked = unranked[: int(top_k)]

    bouts: List[ReviewBout] = []
    for idx, (_score, _start, data) in enumerate(unranked, start=1):
        bouts.append(
            ReviewBout(
                rank=idx,
                frame_start=int(data["frame_start"]),
                frame_end=int(data["frame_end"]),
                anchor_frame=int(data["anchor_frame"]),
                risk_score=float(data["risk_score"]),
                max_severity=str(data["max_severity"]),
                instances=data["instances"],
                issue_codes=data["issue_codes"],
                issue_count=int(data["issue_count"]),
                recommended_action=str(data["recommended_action"]),
                summary=str(data["summary"]),
            )
        )
    return tuple(bouts)


def format_track_qc_report_table(report: TrackQCReport) -> str:
    """Format a human-readable summary of track QC metrics and the review queue."""
    lines: List[str] = [
        f"Source: {report.source_path} ({report.source_kind})",
        (
            f"Frames: {report.frame_min}..{report.frame_max} "
            f"(span={report.total_frame_span}, observed={report.observed_frame_count}) | "
            f"Instances: {len(report.instances)} (expected={report.expected_instances})"
        ),
        (
            f"Issues: {report.error_count} error(s), "
            f"{report.warning_count} warning(s), {report.info_count} info"
        ),
    ]

    if report.instances:
        lines.append("")
        lines.append(
            f"{'Instance':<18} {'Observed':>8} {'Missing':>8} {'Coverage':>9} "
            f"{'MedSpeed':>9} {'MaxSpeed':>9} {'MedArea':>10}"
        )
        lines.append("-" * 78)
        for inst in report.instances:
            lines.append(
                f"{inst.instance:<18} {inst.observed_frames:>8d} {inst.missing_frames:>8d} "
                f"{inst.coverage_ratio * 100.0:>8.1f}% "
                f"{inst.median_speed_px_per_frame:>9.2f} "
                f"{inst.max_speed_px_per_frame:>9.2f} "
                f"{inst.median_area_px:>10.1f}"
            )

    if report.review_queue:
        lines.append("")
        lines.append("Prioritized Active-Learning Review Queue:")
        lines.append(
            f"{'Rank':>4} {'Anchor':>7} {'Window':<15} {'Severity':<8} "
            f"{'Risk':>6} {'Action':<28} {'Codes'}"
        )
        lines.append("-" * 92)
        for bout in report.review_queue:
            window = f"{bout.frame_start}..{bout.frame_end}"
            codes = ",".join(bout.issue_codes)
            lines.append(
                f"{bout.rank:>4d} {bout.anchor_frame:>7d} {window:<15} "
                f"{bout.max_severity:<8} {bout.risk_score:>6.2f} "
                f"{bout.recommended_action:<28} {codes}"
            )
    else:
        lines.append("")
        lines.append("No tracking anomalies detected.")

    return "\n".join(lines)


def write_track_qc_report_json(
    report: TrackQCReport,
    output_path: Path | str,
    *,
    provenance: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically write ``report`` (and optional provenance block) to JSON."""
    dst = Path(output_path)
    payload = report.to_dict()
    if provenance:
        payload["provenance"] = dict(provenance)
    atomic_write_json(dst, payload, indent=2, ensure_ascii=False)
    return dst


def write_track_qc_issues_csv(
    issues: Iterable[TrackQCIssue], output_path: Path | str
) -> Path:
    """Atomically write detected ``TrackQCIssue`` rows to CSV."""
    dst = Path(output_path)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Severity",
            "Code",
            "AnchorFrame",
            "FrameStart",
            "FrameEnd",
            "Instances",
            "Score",
            "Message",
        ]
    )
    for item in issues:
        writer.writerow(
            [
                item.severity,
                item.code,
                item.anchor_frame,
                item.frame_start,
                item.frame_end,
                ";".join(item.instances),
                f"{item.score:.6f}",
                item.message,
            ]
        )
    atomic_write_text(dst, buf.getvalue(), encoding="utf-8")
    return dst


def write_review_queue_csv(
    review_queue: Iterable[ReviewBout], output_path: Path | str
) -> Path:
    """Atomically write prioritized ``ReviewBout`` rows to CSV."""
    dst = Path(output_path)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Rank",
            "AnchorFrame",
            "FrameStart",
            "FrameEnd",
            "MaxSeverity",
            "RiskScore",
            "RecommendedAction",
            "Instances",
            "IssueCodes",
            "IssueCount",
            "Summary",
        ]
    )
    for bout in review_queue:
        writer.writerow(
            [
                bout.rank,
                bout.anchor_frame,
                bout.frame_start,
                bout.frame_end,
                bout.max_severity,
                f"{bout.risk_score:.6f}",
                bout.recommended_action,
                ";".join(bout.instances),
                ";".join(bout.issue_codes),
                bout.issue_count,
                bout.summary,
            ]
        )
    atomic_write_text(dst, buf.getvalue(), encoding="utf-8")
    return dst


# Backward-compatible underscore alias used by track_qc.py and callers.
_build_review_queue = build_review_queue
