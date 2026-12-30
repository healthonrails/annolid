"""Bidirectional VOS / multi-animal tracking disagreement verification and targeted review triage.

Implements the bidirectional forward-vs-reverse segmentation verification workflow
(Wang, Quine, Jordan, Dasari, Manoli & Kirst, bioRxiv 2025, DOI 10.1101/2025.09.22.677949):
compare forward-propagated and reverse-propagated masks across a segment, auto-verify
high-agreement frames, isolate identity swaps / mask divergences into contiguous spans,
and quantify the exact ``review_burden_pct`` requiring human adjudication.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from shapely.geometry import Polygon
from shapely.validation import make_valid

from annolid.postprocessing._identity_common import (
    bbox_iou,
    coerce_id_like,
    compute_shape_geometry,
    is_whole_instance_shape,
    load_annotation_frames,
    normalize_frame_bounds,
    shape_instance_label,
    shape_points,
    shape_track_id,
    write_json_atomic,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger

__all__ = [
    "BidirectionalVerificationError",
    "FrameBidirectionalCheck",
    "DisagreementSpan",
    "BidirectionalVerificationResult",
    "compare_bidirectional_tracks",
    "resolve_disagreement_span",
    "swap_span_identities",
    "format_bidirectional_summary",
]


class BidirectionalVerificationError(ValueError):
    """Raised when bidirectional annotation directories cannot be compared."""


@dataclass(frozen=True)
class FrameBidirectionalCheck:
    """Per-frame comparison between forward and backward tracking passes."""

    frame_number: int
    status: str  # "agreed" | "identity_swap" | "mask_divergence" | "missing_instance"
    min_same_label_iou: float
    mean_same_label_iou: float
    swapped_pairs: Tuple[Tuple[str, str], ...] = ()
    missing_in_forward: Tuple[str, ...] = ()
    missing_in_backward: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_number": int(self.frame_number),
            "status": self.status,
            "min_same_label_iou": round(float(self.min_same_label_iou), 4),
            "mean_same_label_iou": round(float(self.mean_same_label_iou), 4),
            "swapped_pairs": [list(p) for p in self.swapped_pairs],
            "missing_in_forward": list(self.missing_in_forward),
            "missing_in_backward": list(self.missing_in_backward),
        }


@dataclass(frozen=True)
class DisagreementSpan:
    """Contiguous frame range where forward and reverse tracking passes disagree."""

    rank: int
    frame_start: int
    frame_end: int
    midpoint_frame: int
    frame_count: int
    kind: str  # "identity_swap" | "missing_instance" | "mask_divergence"
    min_iou: float
    affected_instances: Tuple[str, ...]
    swapped_pairs: Tuple[Tuple[str, str], ...]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": int(self.rank),
            "frame_start": int(self.frame_start),
            "frame_end": int(self.frame_end),
            "midpoint_frame": int(self.midpoint_frame),
            "frame_count": int(self.frame_count),
            "kind": self.kind,
            "min_iou": round(float(self.min_iou), 4),
            "affected_instances": list(self.affected_instances),
            "swapped_pairs": [list(p) for p in self.swapped_pairs],
            "summary": self.summary,
        }


@dataclass(frozen=True)
class BidirectionalVerificationResult:
    """Summary metrics, flagged review spans, and optional merged output directory."""

    forward_dir: str
    backward_dir: str
    iou_threshold: float
    total_frames: int
    agreed_frames: int
    disagreement_frames: int
    identity_swap_frames: int
    mask_divergence_frames: int
    missing_instance_frames: int
    verified_frame_pct: float
    review_burden_pct: float
    spans: Tuple[DisagreementSpan, ...]
    frame_checks: Tuple[FrameBidirectionalCheck, ...]
    merged_output_dir: Optional[str] = None
    report_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "bidirectional_verification/v1",
            "forward_dir": self.forward_dir,
            "backward_dir": self.backward_dir,
            "iou_threshold": round(float(self.iou_threshold), 4),
            "total_frames": int(self.total_frames),
            "agreed_frames": int(self.agreed_frames),
            "disagreement_frames": int(self.disagreement_frames),
            "identity_swap_frames": int(self.identity_swap_frames),
            "mask_divergence_frames": int(self.mask_divergence_frames),
            "missing_instance_frames": int(self.missing_instance_frames),
            "verified_frame_pct": round(float(self.verified_frame_pct), 4),
            "review_burden_pct": round(float(self.review_burden_pct), 4),
            "span_count": len(self.spans),
            "spans": [s.to_dict() for s in self.spans],
            "merged_output_dir": self.merged_output_dir,
            "report_path": self.report_path,
        }


def _shape_to_polygon(shape: Mapping[str, Any]) -> Optional[Polygon]:
    pts = shape_points(shape)
    if len(pts) < 3:
        return None
    try:
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = make_valid(poly)
        if poly.is_empty:
            return None
        if isinstance(poly, Polygon):
            return poly if poly.area > 0.0 else None
        polys = [
            g
            for g in getattr(poly, "geoms", ())
            if isinstance(g, Polygon) and g.area > 0.0
        ]
        if not polys:
            return None
        return max(polys, key=lambda g: g.area)
    except Exception:
        return None


def _shape_mask_iou(shape_a: Mapping[str, Any], shape_b: Mapping[str, Any]) -> float:
    poly_a = _shape_to_polygon(shape_a)
    poly_b = _shape_to_polygon(shape_b)
    if poly_a is not None and poly_b is not None:
        try:
            inter = float(poly_a.intersection(poly_b).area)
            union = float(poly_a.area + poly_b.area - inter)
            if union > 1e-9:
                return max(0.0, min(1.0, inter / union))
        except Exception as exc:
            logger.debug("Polygon IoU failed; falling back to bbox IoU: %s", exc)
    geom_a = compute_shape_geometry(shape_a)
    geom_b = compute_shape_geometry(shape_b)
    return float(bbox_iou(geom_a.bbox, geom_b.bbox))


def _extract_whole_instance_map(
    payload: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    shapes = payload.get("shapes")
    if not isinstance(shapes, list):
        return {}
    whole_shapes: List[Tuple[str, str, Mapping[str, Any]]] = []
    label_counts: Dict[str, int] = {}
    for shp in shapes:
        if not isinstance(shp, Mapping) or not is_whole_instance_shape(shp):
            continue
        lbl = shape_instance_label(shp)
        if not lbl:
            continue
        tid = shape_track_id(shp)
        whole_shapes.append((lbl, tid, shp))
        label_counts[lbl] = label_counts.get(lbl, 0) + 1

    by_label: Dict[str, Dict[str, Any]] = {}
    for lbl, tid, shp in whole_shapes:
        # When multiple instances share a class label (e.g., two "mouse" shapes
        # distinguished by group_id/track_id), preserve each as "<label>#<id>"
        # so multi-animal bidirectional verification does not drop duplicates.
        key = f"{lbl}#{tid}" if (label_counts.get(lbl, 0) > 1 and tid) else lbl
        if key in by_label:
            prev_a = compute_shape_geometry(by_label[key]).area
            cur_a = compute_shape_geometry(shp).area
            if cur_a <= prev_a:
                continue
        by_label[key] = dict(shp)
    return by_label


def _kind_priority(kind: str) -> int:
    return {
        "identity_swap": 3,
        "missing_instance": 2,
        "mask_divergence": 1,
    }.get(kind, 0)


def compare_bidirectional_tracks(
    forward_dir: Path | str,
    backward_dir: Path | str,
    *,
    iou_threshold: float = 0.5,
    swap_cross_iou_threshold: Optional[float] = None,
    merge_gap_frames: int = 2,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    merged_output_dir: Optional[Path | str] = None,
    report_path: Optional[Path | str] = None,
) -> BidirectionalVerificationResult:
    """Compare forward and reverse tracking folders (JSON or AnnotationStore) and isolate swaps."""
    fwd_root = Path(forward_dir).expanduser().resolve()
    bwd_root = Path(backward_dir).expanduser().resolve()
    if not fwd_root.is_dir():
        raise FileNotFoundError(f"Forward tracking directory not found: {fwd_root}")
    if not bwd_root.is_dir():
        raise FileNotFoundError(f"Backward tracking directory not found: {bwd_root}")

    s_frame, e_frame = normalize_frame_bounds(start_frame, end_frame)
    fwd_records, _ = load_annotation_frames(
        fwd_root, start_frame=s_frame, end_frame=e_frame
    )
    bwd_records, _ = load_annotation_frames(
        bwd_root, start_frame=s_frame, end_frame=e_frame
    )
    if not fwd_records and not bwd_records:
        raise BidirectionalVerificationError(
            "No annotation frames found in forward or backward directories."
        )

    fwd_by_frame = {rec.frame_number: rec for rec in fwd_records}
    bwd_by_frame = {rec.frame_number: rec for rec in bwd_records}
    all_frames = sorted(set(fwd_by_frame) | set(bwd_by_frame))

    iou_thresh = float(iou_threshold)
    cross_thresh = (
        float(swap_cross_iou_threshold)
        if swap_cross_iou_threshold is not None
        else max(0.35, iou_thresh * 0.85)
    )

    checks: List[FrameBidirectionalCheck] = []
    for fnum in all_frames:
        f_rec = fwd_by_frame.get(fnum)
        b_rec = bwd_by_frame.get(fnum)
        f_map = _extract_whole_instance_map(f_rec.payload) if f_rec else {}
        b_map = _extract_whole_instance_map(b_rec.payload) if b_rec else {}

        f_labels = set(f_map.keys())
        b_labels = set(b_map.keys())
        shared = sorted(f_labels & b_labels)
        missing_fwd = tuple(sorted(b_labels - f_labels))
        missing_bwd = tuple(sorted(f_labels - b_labels))

        same_ious: Dict[str, float] = {
            lbl: _shape_mask_iou(f_map[lbl], b_map[lbl]) for lbl in shared
        }
        swapped_pairs_set: set[Tuple[str, str]] = set()
        # Detect cross-identity swaps: forward[A] overlaps backward[B] and vice versa
        if len(shared) >= 2:
            for i in range(len(shared)):
                for j in range(i + 1, len(shared)):
                    la, lb = shared[i], shared[j]
                    if same_ious[la] >= iou_thresh and same_ious[lb] >= iou_thresh:
                        continue
                    iou_ab = _shape_mask_iou(f_map[la], b_map[lb])
                    iou_ba = _shape_mask_iou(f_map[lb], b_map[la])
                    if (
                        iou_ab >= cross_thresh
                        and iou_ba >= cross_thresh
                        and iou_ab > same_ious[la] + 0.1
                        and iou_ba > same_ious[lb] + 0.1
                    ):
                        swapped_pairs_set.add((la, lb))

        if same_ious:
            min_iou = min(same_ious.values())
            mean_iou = sum(same_ious.values()) / float(len(same_ious))
        else:
            min_iou = 0.0 if (missing_fwd or missing_bwd) else 1.0
            mean_iou = min_iou

        swapped_pairs = tuple(sorted(swapped_pairs_set))
        if swapped_pairs:
            status = "identity_swap"
        elif missing_fwd or missing_bwd:
            status = "missing_instance"
        elif min_iou < iou_thresh:
            status = "mask_divergence"
        else:
            status = "agreed"

        checks.append(
            FrameBidirectionalCheck(
                frame_number=fnum,
                status=status,
                min_same_label_iou=min_iou,
                mean_same_label_iou=mean_iou,
                swapped_pairs=swapped_pairs,
                missing_in_forward=missing_fwd,
                missing_in_backward=missing_bwd,
            )
        )

    # Group contiguous disagreement frames into ranked review spans
    max_gap = max(0, int(merge_gap_frames))
    raw_spans: List[List[FrameBidirectionalCheck]] = []
    for chk in checks:
        if chk.status == "agreed":
            continue
        if raw_spans and (chk.frame_number - raw_spans[-1][-1].frame_number) <= (
            max_gap + 1
        ):
            raw_spans[-1].append(chk)
        else:
            raw_spans.append([chk])

    unsorted_spans: List[Tuple[Tuple[int, int, float], Dict[str, Any]]] = []
    for grp in raw_spans:
        f_start = grp[0].frame_number
        f_end = grp[-1].frame_number
        mid = grp[len(grp) // 2].frame_number
        dom_kind = max((c.status for c in grp), key=_kind_priority)
        min_iou_span = min(c.min_same_label_iou for c in grp)
        swap_set = sorted({p for c in grp for p in c.swapped_pairs})
        affected_set: set[str] = set()
        for c in grp:
            for a, b in c.swapped_pairs:
                affected_set.add(a)
                affected_set.add(b)
            affected_set.update(c.missing_in_forward)
            affected_set.update(c.missing_in_backward)
        if not affected_set:
            f_rec = fwd_by_frame.get(mid)
            if f_rec:
                affected_set.update(_extract_whole_instance_map(f_rec.payload).keys())
        affected = tuple(sorted(affected_set))
        if dom_kind == "identity_swap" and swap_set:
            pairs_txt = ", ".join(f"{a}<->{b}" for a, b in swap_set)
            summary = (
                f"Probable identity swap ({pairs_txt}) across frames {f_start}-{f_end}"
            )
        elif dom_kind == "missing_instance":
            summary = f"Forward/backward instance count mismatch across frames {f_start}-{f_end}"
        else:
            summary = f"Mask divergence (min IoU={min_iou_span:.2f} < {iou_thresh:.2f}) across frames {f_start}-{f_end}"

        sort_key = (_kind_priority(dom_kind), len(grp), -min_iou_span)
        unsorted_spans.append(
            (
                sort_key,
                {
                    "frame_start": f_start,
                    "frame_end": f_end,
                    "midpoint_frame": mid,
                    "frame_count": len(grp),
                    "kind": dom_kind,
                    "min_iou": min_iou_span,
                    "affected_instances": affected,
                    "swapped_pairs": tuple(swap_set),
                    "summary": summary,
                },
            )
        )

    unsorted_spans.sort(key=lambda item: item[0], reverse=True)
    spans = tuple(
        DisagreementSpan(rank=idx, **payload_dict)
        for idx, (_, payload_dict) in enumerate(unsorted_spans, start=1)
    )

    total = len(checks)
    agreed = sum(1 for c in checks if c.status == "agreed")
    disagree = total - agreed
    swap_cnt = sum(1 for c in checks if c.status == "identity_swap")
    div_cnt = sum(1 for c in checks if c.status == "mask_divergence")
    miss_cnt = sum(1 for c in checks if c.status == "missing_instance")
    verified_pct = (100.0 * agreed / float(total)) if total > 0 else 100.0
    burden_pct = (100.0 * disagree / float(total)) if total > 0 else 0.0

    # Optional merged output folder writing forward-verified frames with provenance flags
    resolved_merged: Optional[str] = None
    if merged_output_dir is not None and str(merged_output_dir).strip() != "":
        m_dir = Path(merged_output_dir).expanduser().resolve()
        m_dir.mkdir(parents=True, exist_ok=True)
        resolved_merged = str(m_dir)
        for chk in checks:
            f_rec = fwd_by_frame.get(chk.frame_number)
            b_rec = bwd_by_frame.get(chk.frame_number)
            chosen = f_rec if f_rec is not None else b_rec
            if chosen is None:
                continue
            out_payload = copy.deepcopy(chosen.payload)
            flags = dict(out_payload.get("flags") or {})
            flags["bidirectional_verified"] = bool(chk.status == "agreed")
            flags["bidirectional_status"] = chk.status
            out_payload["flags"] = flags
            fname = (
                chosen.json_path.name
                if chosen.json_path is not None
                else f"frame_{chk.frame_number:09d}.json"
            )
            write_json_atomic(m_dir / fname, out_payload)

    resolved_report: Optional[str] = None
    result = BidirectionalVerificationResult(
        forward_dir=str(fwd_root),
        backward_dir=str(bwd_root),
        iou_threshold=iou_thresh,
        total_frames=total,
        agreed_frames=agreed,
        disagreement_frames=disagree,
        identity_swap_frames=swap_cnt,
        mask_divergence_frames=div_cnt,
        missing_instance_frames=miss_cnt,
        verified_frame_pct=verified_pct,
        review_burden_pct=burden_pct,
        spans=spans,
        frame_checks=tuple(checks),
        merged_output_dir=resolved_merged,
        report_path=None,
    )
    if report_path is not None and str(report_path).strip() != "":
        rp = Path(report_path).expanduser().resolve()
        resolved_report = str(rp)
        result = BidirectionalVerificationResult(
            **{
                **asdict(result),
                "spans": spans,
                "frame_checks": tuple(checks),
                "report_path": resolved_report,
            }
        )
        atomic_write_json(rp, result.to_dict())
    return result


def resolve_disagreement_span(
    merged_dir: Path | str,
    forward_dir: Path | str,
    backward_dir: Path | str,
    *,
    frame_start: int,
    frame_end: int,
    choice: str = "forward",
) -> int:
    """Resolve a flagged disagreement span by copying either forward or backward annotations."""
    choice_norm = str(choice or "forward").strip().lower()
    if choice_norm not in {"forward", "backward"}:
        raise BidirectionalVerificationError(
            f"choice must be 'forward' or 'backward', got {choice!r}."
        )
    src_dir = (
        Path(forward_dir if choice_norm == "forward" else backward_dir)
        .expanduser()
        .resolve()
    )
    dst_dir = Path(merged_dir).expanduser().resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    records, _ = load_annotation_frames(
        src_dir, start_frame=int(frame_start), end_frame=int(frame_end)
    )
    updated = 0
    for rec in records:
        out_payload = copy.deepcopy(rec.payload)
        flags = dict(out_payload.get("flags") or {})
        flags["bidirectional_verified"] = True
        flags["bidirectional_status"] = f"resolved_{choice_norm}"
        out_payload["flags"] = flags
        fname = (
            rec.json_path.name
            if rec.json_path is not None
            else f"frame_{rec.frame_number:09d}.json"
        )
        write_json_atomic(dst_dir / fname, out_payload)
        updated += 1
    return updated


def swap_span_identities(
    merged_dir: Path | str,
    source_dir: Path | str,
    *,
    frame_start: int,
    frame_end: int,
    label_a: str,
    label_b: str,
) -> int:
    """Swap two instance labels (``label_a <-> label_b``) across ``[frame_start, frame_end]``."""
    la = str(label_a or "").strip()
    lb = str(label_b or "").strip()
    if not la or not lb or la == lb:
        raise BidirectionalVerificationError(
            "Swapping span identities requires two distinct non-empty instance labels."
        )
    src_root = Path(source_dir).expanduser().resolve()
    dst_root = Path(merged_dir).expanduser().resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    records, _ = load_annotation_frames(
        src_root, start_frame=int(frame_start), end_frame=int(frame_end)
    )

    def _parse_composite_key(token: str) -> Tuple[str, str]:
        if "#" in token:
            base, tid = token.rsplit("#", 1)
            if base.strip() and tid.strip():
                return base.strip(), tid.strip()
        return token, ""

    base_a, tid_a = _parse_composite_key(la)
    base_b, tid_b = _parse_composite_key(lb)
    same_class_gid_swap = bool(tid_a and tid_b and base_a == base_b)

    def _swap_label_text(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        cur = value.strip()
        if cur == la:
            return lb
        if cur == lb:
            return la
        if cur.startswith(f"{la}:"):
            return f"{lb}:{cur[len(la) + 1 :]}"
        if cur.startswith(f"{lb}:"):
            return f"{la}:{cur[len(lb) + 1 :]}"
        return value

    updated = 0
    for rec in records:
        out_payload = copy.deepcopy(rec.payload)
        shapes = out_payload.get("shapes") or ()
        if same_class_gid_swap:
            for sh in shapes:
                if not isinstance(sh, dict):
                    continue
                cur_tid = shape_track_id(sh)
                if cur_tid not in {tid_a, tid_b}:
                    continue
                target_tid = tid_b if cur_tid == tid_a else tid_a
                for key in ("group_id", "track_id", "tracking_id", "instance_id"):
                    if key in sh and sh[key] is not None:
                        sh[key] = coerce_id_like(sh[key], target_tid)
                sh_flags = sh.get("flags")
                if isinstance(sh_flags, dict):
                    for key in ("group_id", "track_id", "tracking_id", "instance_id"):
                        if key in sh_flags and sh_flags[key] is not None:
                            sh_flags[key] = coerce_id_like(sh_flags[key], target_tid)
        else:
            # Discover per-identity group_id / track_id values on this frame so
            # swapping identities also swaps instance metadata consistently.
            id_meta: Dict[str, Dict[str, Any]] = {}
            for sh in shapes:
                if not isinstance(sh, dict):
                    continue
                inst = shape_instance_label(sh)
                if inst in {la, lb} and inst not in id_meta:
                    id_meta[inst] = {
                        "group_id": sh.get("group_id"),
                        "track_id": sh.get("track_id"),
                    }
            for sh in shapes:
                if not isinstance(sh, dict):
                    continue
                orig_inst = shape_instance_label(sh)
                if "label" in sh:
                    sh["label"] = _swap_label_text(sh.get("label"))
                for key in ("instance_label", "instance_name"):
                    if key in sh:
                        sh[key] = _swap_label_text(sh.get(key))
                sh_flags = sh.get("flags")
                if isinstance(sh_flags, dict):
                    for key in ("instance_label", "instance_name"):
                        if key in sh_flags:
                            sh_flags[key] = _swap_label_text(sh_flags.get(key))
                if orig_inst in {la, lb}:
                    other_inst = lb if orig_inst == la else la
                    other_meta = id_meta.get(other_inst)
                    if other_meta is not None:
                        if "group_id" in sh:
                            sh["group_id"] = other_meta["group_id"]
                        if "track_id" in sh:
                            sh["track_id"] = other_meta["track_id"]
        flags = dict(out_payload.get("flags") or {})
        flags["bidirectional_verified"] = True
        flags["bidirectional_status"] = f"swapped_{la}_{lb}"
        out_payload["flags"] = flags
        fname = (
            rec.json_path.name
            if rec.json_path is not None
            else f"frame_{rec.frame_number:09d}.json"
        )
        write_json_atomic(dst_root / fname, out_payload)
        updated += 1
    return updated


def format_bidirectional_summary(result: BidirectionalVerificationResult) -> str:
    """Format a concise CLI summary of bidirectional verification results."""
    lines = [
        f"Bidirectional Verification: {result.agreed_frames}/{result.total_frames} frames verified "
        f"({result.verified_frame_pct:.2f}%), review burden = {result.review_burden_pct:.2f}%",
        f"Disagreements: {result.disagreement_frames} frame(s) across {len(result.spans)} span(s) "
        f"[swaps={result.identity_swap_frames}, divergence={result.mask_divergence_frames}, missing={result.missing_instance_frames}]",
    ]
    for sp in result.spans[:15]:
        lines.append(
            f"  #{sp.rank} [{sp.frame_start}-{sp.frame_end}] ({sp.frame_count}f, {sp.kind}, min_iou={sp.min_iou:.2f}): {sp.summary}"
        )
    if result.merged_output_dir:
        lines.append(f"Merged output: {result.merged_output_dir}")
    if result.report_path:
        lines.append(f"Report JSON:   {result.report_path}")
    return "\n".join(lines)
