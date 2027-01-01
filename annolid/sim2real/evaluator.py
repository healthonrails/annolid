from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np

from annolid.colab.monitor import load_metrics_from_results_csv
from annolid.utils.bbox import bbox_area_xyxy, bbox_iou_xyxy

from .models import (
    FLY_BEHAVIORS,
    MOUSE_FINE_PART_NAMES,
    MOUSE_SCENARIOS,
    MOUSE_SEMANTIC_PART_NAMES,
    RAT_SCENARIOS,
    Sim2RealIterationRecord,
    SimDatasetConfig,
    SimIterationAdjustment,
    SimIterationEvaluation,
    VideoEnvironmentProfile,
    get_mouse_pose_schema_spec,
)

_FRAME_NUM_RE = re.compile(r"(\d+)(?!.*\d)")

_COARSE_PART_CLASSES: frozenset[str] = frozenset({"head", "torso", "limbs", "tail"})
_FLY_PART_CLASSES: frozenset[str] = frozenset(
    {"head", "thorax", "abdomen", "wings", "legs"}
)
_PARENT_INSTANCE_CLASSES: frozenset[str] = frozenset(
    {"mouse", "resident", "intruder", "rat", "fly"}
)


def _expected_parts_for_export_level(
    export_level: str, species: str = "mouse"
) -> tuple[str, ...]:
    lvl = str(export_level or "").strip().lower()
    if lvl == "fine_parts" and species == "mouse":
        return MOUSE_FINE_PART_NAMES
    if lvl in {"semantic_parts", "hierarchical_parts"} and species == "mouse":
        return MOUSE_SEMANTIC_PART_NAMES
    if lvl == "parts":
        return (
            ("head", "thorax", "abdomen", "wings", "legs")
            if species == "fly"
            else ("head", "torso", "limbs", "tail")
        )
    return ()


def _canonical_kp_name(shape: Mapping[str, Any]) -> str:
    disp = str(shape.get("display_label") or "").strip()
    if disp:
        return disp
    raw = str(shape.get("label") or "").strip()
    inst_lbl = str(shape.get("instance_label") or "").strip()
    if inst_lbl and raw.startswith(f"{inst_lbl}_") and len(raw) > len(inst_lbl) + 1:
        return raw[len(inst_lbl) + 1 :]
    for prefix in ("mouse_", "rat_", "fly_", "animal_"):
        if raw.startswith(prefix):
            parts = raw.split("_", 2)
            if len(parts) == 3 and parts[1].isdigit():
                return parts[2]
    return raw


def _group_pose_instances(
    shapes: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, tuple[float, float]]]:
    """Group point shapes into `{instance_key: {kp_name: (x, y)}}`."""
    grouped: dict[str, dict[str, tuple[float, float]]] = {}
    for sh in shapes:
        if str(sh.get("shape_type") or "").lower() != "point":
            continue
        pts = sh.get("points") or []
        if not pts or len(pts[0]) < 2:
            continue
        gid = sh.get("group_id")
        inst_lbl = str(sh.get("instance_label") or "").strip()
        key = str(gid) if gid is not None else (inst_lbl or "0")
        kp_name = _canonical_kp_name(sh)
        if not kp_name:
            continue
        grouped.setdefault(key, {})[kp_name] = (float(pts[0][0]), float(pts[0][1]))
    return grouped


def _bbox_from_keypoints(
    kps: Mapping[str, tuple[float, float]], *, pad: float = 10.0
) -> tuple[float, float, float, float] | None:
    if not kps:
        return None
    xs = [pt[0] for pt in kps.values()]
    ys = [pt[1] for pt in kps.values()]
    x0 = max(0.0, min(xs) - pad)
    y0 = max(0.0, min(ys) - pad)
    x1 = max(xs) + pad
    y1 = max(ys) + pad
    if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
        return None
    return x0, y0, x1, y1


def _shape_bbox(shape: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    pts = shape.get("points") or []
    if not pts:
        return None
    stype = str(shape.get("shape_type") or "polygon").lower()
    if stype == "point":
        return None
    xs = [float(p[0]) for p in pts if len(p) >= 2]
    ys = [float(p[1]) for p in pts if len(p) >= 2]
    if not xs or not ys:
        return None
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
        return None
    return x0, y0, x1, y1


def _bbox_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    return bbox_iou_xyxy(a, b)


def _bbox_area(b: tuple[float, float, float, float]) -> float:
    return bbox_area_xyxy(b)


def _extract_frame_index(path: Path, fallback: int) -> int:
    m = _FRAME_NUM_RE.search(path.stem)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    return fallback


def _extract_shape_score(shape: Mapping[str, Any]) -> Optional[float]:
    for key in ("score", "confidence", "conf"):
        val = shape.get(key)
        if val is not None:
            try:
                f = float(val)
                if 0.0 <= f <= 1.0:
                    return f
            except (TypeError, ValueError):
                pass
    flags = shape.get("flags") or {}
    if isinstance(flags, Mapping):
        for key in ("score", "confidence", "conf"):
            val = flags.get(key)
            if val is not None:
                try:
                    f = float(val)
                    if 0.0 <= f <= 1.0:
                        return f
                except (TypeError, ValueError):
                    pass
    return None


_SIM2REAL_NON_LABELME_NAMES = frozenset(
    {
        "dataset_manifest.json",
        "sim2real_state.json",
        "sim2real_report.json",
        "evaluation_summary.json",
    }
)


def _collect_labelme_jsons(pred_dir: Path) -> list[Path]:
    if not pred_dir.exists():
        return []
    if pred_dir.is_file() and pred_dir.suffix.lower() == ".json":
        return [pred_dir]
    jsons = sorted(
        p
        for p in pred_dir.rglob("*.json")
        if p.is_file() and p.name not in _SIM2REAL_NON_LABELME_NAMES
    )
    # Filter to files that look like LabelMe payloads (have "shapes" list).
    valid: list[Path] = []
    for jf in jsons:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("shapes"), list):
                valid.append(jf)
        except Exception:
            continue
    return valid


def _collect_labelme_records(pred_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Collect ``(virtual_path, payload)`` pairs from both ``.json`` and ``*_annotations.ndjson``."""
    from annolid.infrastructure import AnnotationStore, iter_dual_source_frame_records

    if not pred_dir.exists():
        return []
    if pred_dir.is_file():
        if pred_dir.suffix.lower() == ".json":
            try:
                data = json.loads(pred_dir.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("shapes"), list):
                    return [(pred_dir, data)]
            except Exception:
                return []
            return []
        if (
            pred_dir.name.endswith("_annotations.ndjson")
            or pred_dir.suffix.lower() == ".ndjson"
        ):
            prefix = pred_dir.name.removesuffix("_annotations.ndjson").removesuffix(
                ".ndjson"
            )
            records = AnnotationStore(pred_dir).iter_records()
            items = records.items() if isinstance(records, Mapping) else records
            out: list[tuple[Path, dict[str, Any]]] = []
            for fkey, payload in items:
                if isinstance(payload, dict) and isinstance(
                    payload.get("shapes"), list
                ):
                    try:
                        fnum = int(fkey)
                    except (TypeError, ValueError):
                        continue
                    vpath = pred_dir.parent / f"{prefix}_{fnum:09d}.json"
                    out.append((vpath, payload))
            out.sort(key=lambda item: (_extract_frame_index(item[0], 0), item[0].name))
            return out
        return []

    records_out: list[tuple[Path, dict[str, Any]]] = []
    for vpath, _fnum, payload, _stat_path in iter_dual_source_frame_records(
        pred_dir, recursive=True
    ):
        if vpath.name in _SIM2REAL_NON_LABELME_NAMES:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("shapes"), list):
            records_out.append((vpath, payload))
    records_out.sort(key=lambda item: (_extract_frame_index(item[0], 0), item[0].name))
    return records_out


def _find_results_csv(training_output_dir: Optional[str | Path]) -> Optional[Path]:
    if not training_output_dir:
        return None
    root = Path(training_output_dir).expanduser()
    if not root.exists():
        return None
    candidates = sorted(root.rglob("results.csv"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def _read_video_frame(video_path: Path, frame_idx: int) -> Optional[np.ndarray]:
    if not video_path.is_file():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _render_prediction_overlay_sheet(
    sample_items: Sequence[tuple[np.ndarray, list[dict[str, Any]], str]],
    output_path: Path,
) -> str:
    if not sample_items:
        return ""
    palette = [
        (72, 195, 255),
        (90, 230, 130),
        (255, 165, 80),
        (235, 120, 255),
    ]
    tiles: list[np.ndarray] = []
    tw, th = 360, 270
    for bgr, shapes, caption in sample_items[:4]:
        vis = bgr.copy()
        overlay = bgr.copy()
        pose_groups = _group_pose_instances(shapes)
        # Draw skeleton edges between grouped keypoints when present.
        default_edges = [
            ("nose", "left_ear"),
            ("nose", "right_ear"),
            ("left_ear", "neck"),
            ("right_ear", "neck"),
            ("nose", "neck"),
            ("neck", "spine_1"),
            ("spine_1", "spine_2"),
            ("spine_2", "tail_base"),
            ("neck", "left_hip"),
            ("neck", "right_hip"),
            ("left_hip", "tail_base"),
            ("right_hip", "tail_base"),
            ("tail_base", "tail_mid"),
            ("tail_mid", "tail_tip"),
            ("neck", "left_forepaw"),
            ("neck", "right_forepaw"),
            ("spine_2", "left_hindpaw"),
            ("spine_2", "right_hindpaw"),
        ]
        for g_idx, kmap in enumerate(pose_groups.values()):
            edge_col = palette[g_idx % len(palette)]
            for a, b in default_edges:
                if a in kmap and b in kmap:
                    pa = (int(round(kmap[a][0])), int(round(kmap[a][1])))
                    pb = (int(round(kmap[b][0])), int(round(kmap[b][1])))
                    cv2.line(vis, pa, pb, edge_col, 2, cv2.LINE_AA)
        for idx, sh in enumerate(shapes):
            color = palette[idx % len(palette)]
            pts = sh.get("points") or []
            stype = str(sh.get("shape_type") or "polygon").lower()
            if stype == "polygon" and len(pts) >= 3:
                arr = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(overlay, [arr], color)
                cv2.polylines(vis, [arr], True, color, 2, cv2.LINE_AA)
            elif stype == "rectangle" and len(pts) >= 2:
                p0 = (int(round(pts[0][0])), int(round(pts[0][1])))
                p1 = (int(round(pts[1][0])), int(round(pts[1][1])))
                cv2.rectangle(vis, p0, p1, color, 2)
            elif stype == "point" and len(pts) >= 1:
                cv2.circle(
                    vis,
                    (int(round(pts[0][0])), int(round(pts[0][1]))),
                    4,
                    color,
                    -1,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    vis,
                    (int(round(pts[0][0])), int(round(pts[0][1]))),
                    4,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            lbl = str(sh.get("label") or "")
            sc = _extract_shape_score(sh)
            if pts and lbl and stype != "point":
                tag = f"{lbl} {sc:.2f}" if sc is not None else lbl
                cv2.putText(
                    vis,
                    tag,
                    (int(round(pts[0][0])), max(16, int(round(pts[0][1])) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        blended = cv2.addWeighted(overlay, 0.28, vis, 0.72, 0.0)
        tile = cv2.resize(blended, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (tw, 26), (18, 22, 30), -1)
        cv2.putText(
            tile,
            caption[:46],
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 244, 252),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    if len(tiles) == 1:
        sheet = tiles[0]
    elif len(tiles) == 2:
        sheet = np.concatenate(tiles, axis=1)
    else:
        while len(tiles) < 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.concatenate(
            [
                np.concatenate(tiles[:2], axis=1),
                np.concatenate(tiles[2:4], axis=1),
            ],
            axis=0,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)
    return str(output_path)


def _canonical_eval_label(shape: Mapping[str, Any]) -> str:
    raw = str(shape.get("display_label") or shape.get("label") or "").strip().lower()
    if "_" in raw:
        head, tail = raw.rsplit("_", 1)
        if tail.isdigit() and head:
            return head
    return raw


def _evaluate_supervised_pair(
    pred_shapes_by_stem: Mapping[str, list[dict[str, Any]]],
    gt_dir: Path,
    *,
    require_class_match: bool = False,
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    gt_records = _collect_labelme_records(gt_dir)
    if not gt_records:
        return None, None, None, None
    if not require_class_match:
        distinct_gt_labels = {
            _canonical_eval_label(sh)
            for _jf, gt_data in gt_records
            for sh in (gt_data.get("shapes") or [])
            if isinstance(sh, Mapping) and _shape_bbox(sh) is not None
        }
        distinct_gt_labels.discard("")
        if len(distinct_gt_labels) > 1:
            require_class_match = True
    matched_ious: list[float] = []
    tp = 0
    fp = 0
    fn = 0
    for jf, gt_data in gt_records:
        gt_items = [
            (_canonical_eval_label(sh), b)
            for sh in (gt_data.get("shapes") or [])
            if isinstance(sh, Mapping) and (b := _shape_bbox(sh)) is not None
        ]
        pred_shapes = pred_shapes_by_stem.get(jf.stem) or []
        pred_items = [
            (_canonical_eval_label(sh), b)
            for sh in pred_shapes
            if isinstance(sh, Mapping) and (b := _shape_bbox(sh)) is not None
        ]
        if not gt_items and not pred_items:
            continue
        used_pred: set[int] = set()
        for gt_lbl, gb in gt_items:
            best_iou = 0.0
            best_j = -1
            for j, (pred_lbl, pb) in enumerate(pred_items):
                if j in used_pred:
                    continue
                if require_class_match and gt_lbl and pred_lbl and gt_lbl != pred_lbl:
                    continue
                iou = _bbox_iou(gb, pb)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0 and best_iou >= 0.5:
                used_pred.add(best_j)
                matched_ious.append(best_iou)
                tp += 1
            else:
                fn += 1
        fp += max(0, len(pred_items) - len(used_pred))

    if tp + fp + fn == 0:
        return None, None, None, None
    prec = tp / float(max(1, tp + fp))
    rec = tp / float(max(1, tp + fn))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    miou = float(np.mean(matched_ious)) if matched_ious else 0.0
    return round(miou, 4), round(prec, 4), round(rec, 4), round(f1, 4)


def _evaluate_supervised_keypoints(
    pred_shapes_by_stem: Mapping[str, list[dict[str, Any]]],
    gt_dir: Path,
) -> tuple[Optional[float], Optional[float]]:
    """Compute supervised OKS and PCK@0.15-diag when GT LabelMe files contain keypoints."""
    gt_records = _collect_labelme_records(gt_dir)
    if not gt_records:
        return None, None

    oks_scores: list[float] = []
    pck_hits = 0
    pck_total = 0

    for jf, gt_data in gt_records:
        gt_shapes = [
            sh for sh in (gt_data.get("shapes") or []) if isinstance(sh, Mapping)
        ]
        gt_groups = _group_pose_instances(gt_shapes)
        if not gt_groups:
            continue
        pred_groups = _group_pose_instances(pred_shapes_by_stem.get(jf.stem) or [])
        pred_list = list(pred_groups.values())
        used_pred: set[int] = set()

        for gt_kps in gt_groups.values():
            gt_box = _bbox_from_keypoints(gt_kps, pad=4.0)
            if gt_box is None:
                continue
            bw = max(1.0, gt_box[2] - gt_box[0])
            bh = max(1.0, gt_box[3] - gt_box[1])
            box_area = max(1.0, bw * bh)
            pck_thr = max(4.0, 0.15 * float(np.hypot(bw, bh)))

            best_oks = 0.0
            best_j = -1
            for j, pkps in enumerate(pred_list):
                if j in used_pred:
                    continue
                common = [k for k in gt_kps if k in pkps]
                if not common:
                    continue
                oks_sum = 0.0
                for k in gt_kps:
                    if k not in pkps:
                        continue
                    dx = gt_kps[k][0] - pkps[k][0]
                    dy = gt_kps[k][1] - pkps[k][1]
                    oks_sum += float(
                        np.exp(
                            -(dx * dx + dy * dy) / (2.0 * box_area * (0.10**2) + 1e-9)
                        )
                    )
                oks_val = oks_sum / float(max(1, len(gt_kps)))
                if oks_val > best_oks:
                    best_oks = oks_val
                    best_j = j

            oks_scores.append(best_oks)
            pck_total += len(gt_kps)
            if best_j >= 0:
                used_pred.add(best_j)
                matched = pred_list[best_j]
                for k, (gx, gy) in gt_kps.items():
                    if k in matched:
                        px, py = matched[k]
                        if float(np.hypot(gx - px, gy - py)) <= pck_thr:
                            pck_hits += 1

    if not oks_scores:
        return None, None
    mean_oks = round(float(np.mean(oks_scores)), 4)
    pck = (
        round(float(pck_hits) / float(max(1, pck_total)), 4) if pck_total > 0 else None
    )
    return mean_oks, pck


def evaluate_iteration_outputs(
    *,
    example_videos: Sequence[str | Path],
    prediction_dirs: Sequence[str | Path],
    eval_video_paths: Optional[Sequence[str | Path]] = None,
    profile: Optional[VideoEnvironmentProfile] = None,
    training_output_dir: Optional[str | Path] = None,
    ground_truth_labelme_dir: Optional[str | Path] = None,
    overlay_output_path: Optional[str | Path] = None,
    expected_subject_count: Optional[int] = None,
    task: Optional[str] = None,
    export_level: Optional[str] = None,
    expected_keypoints: Optional[Sequence[str]] = None,
    expected_parts: Optional[Sequence[str]] = None,
) -> SimIterationEvaluation:
    """Evaluate a trained iteration using training metrics + real example video predictions."""
    ev = SimIterationEvaluation()
    task_norm = str(task or "").strip().lower()
    level_norm = str(export_level or "").strip().lower()
    ev.task = task_norm
    ev.export_level = level_norm
    species_name = (
        str(profile.species if profile is not None else "mouse").strip().lower()
    )
    exp_count = int(
        expected_subject_count
        if expected_subject_count is not None
        else (profile.estimated_subject_count if profile is not None else 1)
    )
    ev.expected_subject_count = max(1, exp_count)

    expected_kp_list = [str(k) for k in (expected_keypoints or ())]
    if not expected_kp_list and task_norm == "yolo_pose":
        from annolid.sim2real.exporters import resolve_species_pose_spec

        try:
            expected_kp_list = list(
                resolve_species_pose_spec(species_name, "auto")["keypoints"]
            )
        except Exception:
            expected_kp_list = list(get_mouse_pose_schema_spec("mouse13")["keypoints"])
    expected_part_list = [str(p) for p in (expected_parts or ())]
    if not expected_part_list and level_norm in {
        "parts",
        "semantic_parts",
        "fine_parts",
        "hierarchical_parts",
    }:
        expected_part_list = list(
            _expected_parts_for_export_level(level_norm, species_name)
        )

    # 1. Extract training validation metrics from results.csv if available.
    results_csv = _find_results_csv(training_output_dir)
    if results_csv is not None:
        pts = load_metrics_from_results_csv(results_csv)
        if pts:
            best_pt = max(
                pts,
                key=lambda p: (
                    p.mask_map50
                    if p.mask_map50 is not None
                    else (
                        p.pose_map50
                        if p.pose_map50 is not None
                        else (p.map50 if p.map50 is not None else -1.0)
                    )
                ),
            )
            ev.best_train_epoch = int(best_pt.step)
            ev.val_box_map50 = (
                round(float(best_pt.map50), 4) if best_pt.map50 is not None else None
            )
            ev.val_mask_map50 = (
                round(float(best_pt.mask_map50), 4)
                if best_pt.mask_map50 is not None
                else None
            )
            ev.val_pose_map50 = (
                round(float(best_pt.pose_map50), 4)
                if best_pt.pose_map50 is not None
                else None
            )
            last_pt = pts[-1]
            ev.final_train_loss = (
                round(float(last_pt.train_loss), 4)
                if last_pt.train_loss is not None
                else None
            )
            ev.final_val_loss = (
                round(float(last_pt.val_loss), 4)
                if last_pt.val_loss is not None
                else None
            )

    # 2. Evaluate real-video LabelMe predictions.
    all_scores: list[float] = []
    det_counts: list[int] = []
    temporal_ious: list[float] = []
    area_series: list[float] = []
    class_counts: dict[str, int] = {}
    pred_shapes_by_stem: dict[str, list[dict[str, Any]]] = {}
    overlay_samples: list[tuple[np.ndarray, list[dict[str, Any]], str]] = []
    per_video: list[dict[str, Any]] = []

    pose_kps_per_inst: list[int] = []
    kp_present_counts: dict[str, int] = {}
    total_pose_instances = 0
    part_frame_hits: dict[str, int] = {p: 0 for p in expected_part_list}
    is_part_mode = bool(expected_part_list)
    is_pose_mode = task_norm == "yolo_pose"

    resolved_videos = [Path(v).expanduser().resolve() for v in example_videos]
    resolved_eval_videos = (
        [Path(v).expanduser().resolve() for v in eval_video_paths]
        if eval_video_paths
        else []
    )
    resolved_pred_dirs = [Path(d).expanduser().resolve() for d in prediction_dirs]

    for v_idx, pred_dir in enumerate(resolved_pred_dirs):
        src_video = resolved_videos[v_idx] if v_idx < len(resolved_videos) else None
        overlay_video = (
            resolved_eval_videos[v_idx]
            if v_idx < len(resolved_eval_videos)
            else src_video
        )
        frame_records = _collect_labelme_records(pred_dir)

        prev_boxes: list[tuple[float, float, float, float]] = []
        vid_frames = 0
        vid_nonempty = 0
        vid_scores: list[float] = []
        vid_counts: list[int] = []

        sample_pick = set(
            np.linspace(
                0,
                max(0, len(frame_records) - 1),
                num=min(2, len(frame_records)),
                dtype=int,
            ).tolist()
            if frame_records
            else []
        )

        for j_idx, (jf, payload) in enumerate(frame_records):
            shapes = [
                sh for sh in (payload.get("shapes") or []) if isinstance(sh, Mapping)
            ]
            pred_shapes_by_stem[jf.stem] = shapes
            boxes: list[tuple[float, float, float, float]] = []
            frame_scores: list[float] = []
            frame_labels_lower: list[str] = []
            for sh in shapes:
                lbl = str(sh.get("label") or "object")
                class_counts[lbl] = class_counts.get(lbl, 0) + 1
                frame_labels_lower.append(lbl.lower())
                box = _shape_bbox(sh)
                if box is not None:
                    boxes.append(box)
                sc = _extract_shape_score(sh)
                if sc is not None:
                    frame_scores.append(sc)
                    all_scores.append(sc)
                    vid_scores.append(sc)

            pose_groups = _group_pose_instances(shapes)
            if pose_groups:
                is_pose_mode = True
                for kmap in pose_groups.values():
                    total_pose_instances += 1
                    pose_kps_per_inst.append(len(kmap))
                    for k_name in kmap:
                        kp_present_counts[k_name] = kp_present_counts.get(k_name, 0) + 1
                if not boxes:
                    for kmap in pose_groups.values():
                        kb = _bbox_from_keypoints(kmap)
                        if kb is not None:
                            boxes.append(kb)

            f_num = _extract_frame_index(jf, j_idx)
            vid_frames += 1
            ev.evaluated_frames += 1

            # Subject counting tailored to pose, body-part, or instance mode.
            if pose_groups:
                n_det = len(pose_groups)
            elif is_part_mode:
                if level_norm == "hierarchical_parts":
                    parent_hits = sum(
                        1
                        for lbl in frame_labels_lower
                        if lbl in _PARENT_INSTANCE_CLASSES
                        or lbl.startswith(("mouse_", "rat_", "fly_"))
                    )
                    if parent_hits > 0:
                        n_det = parent_hits
                    else:
                        n_det = max(
                            frame_labels_lower.count("torso"),
                            frame_labels_lower.count("head"),
                            1 if boxes else 0,
                        )
                else:
                    anchor_count = max(
                        frame_labels_lower.count("torso"),
                        frame_labels_lower.count("thorax"),
                        frame_labels_lower.count("head"),
                    )
                    n_det = anchor_count if anchor_count > 0 else (1 if boxes else 0)
            else:
                n_det = len(boxes) if boxes else len(shapes)

            det_counts.append(n_det)
            vid_counts.append(n_det)

            if n_det > 0:
                vid_nonempty += 1
                ev.frames_with_detections += 1
                if boxes:
                    area_series.append(
                        sum(_bbox_area(b) for b in boxes) / max(1, len(boxes))
                    )
                if is_part_mode:
                    present_set = set(frame_labels_lower)
                    for pname in expected_part_list:
                        if pname in present_set or any(
                            lbl.endswith(f"_{pname}") for lbl in present_set
                        ):
                            part_frame_hits[pname] = part_frame_hits.get(pname, 0) + 1
            else:
                ev.empty_frames.append(f_num)

            if frame_scores and float(np.mean(frame_scores)) < 0.45:
                ev.low_confidence_frames.append(f_num)

            # Frame-to-frame temporal continuity via greedy box IoU matching.
            if prev_boxes and boxes:
                best_matches: list[float] = []
                for cur in boxes:
                    best_matches.append(max(_bbox_iou(cur, prv) for prv in prev_boxes))
                if best_matches:
                    temporal_ious.append(float(np.mean(best_matches)))
            prev_boxes = boxes

            # Collect overlay samples for the report contact sheet.
            if j_idx in sample_pick and len(overlay_samples) < 4:
                img_bgr = None
                img_name = str(payload.get("imagePath") or "")
                if img_name:
                    cand = jf.parent / Path(img_name).name
                    if cand.is_file():
                        img_bgr = cv2.imread(str(cand), cv2.IMREAD_COLOR)
                if img_bgr is None and overlay_video is not None:
                    img_bgr = _read_video_frame(overlay_video, f_num)
                if img_bgr is not None:
                    caption = f"{src_video.name if src_video else pred_dir.name} | f{f_num} ({n_det} det)"
                    overlay_samples.append((img_bgr, shapes, caption))

        per_video.append(
            {
                "video": str(src_video) if src_video else str(pred_dir),
                "prediction_dir": str(pred_dir),
                "evaluated_frames": vid_frames,
                "detection_coverage": round(
                    vid_nonempty / float(max(1, vid_frames)), 4
                ),
                "mean_confidence": round(float(np.mean(vid_scores)), 4)
                if vid_scores
                else 0.0,
                "mean_detections_per_frame": round(float(np.mean(vid_counts)), 3)
                if vid_counts
                else 0.0,
            }
        )

    ev.per_video_summaries = per_video
    ev.class_detection_counts = class_counts

    if ev.evaluated_frames > 0:
        ev.detection_coverage = round(
            ev.frames_with_detections / float(ev.evaluated_frames), 4
        )
        ev.mean_detections_per_frame = round(float(np.mean(det_counts)), 3)
        # Match rate allows exact count or within +/-1 when expected_subject_count >= 3.
        tol = 0 if ev.expected_subject_count <= 2 else 1
        matches = sum(
            1 for c in det_counts if abs(c - ev.expected_subject_count) <= tol
        )
        ev.subject_count_match_rate = round(matches / float(len(det_counts)), 4)

    if is_pose_mode and total_pose_instances > 0:
        mean_kps = float(np.mean(pose_kps_per_inst))
        ev.mean_keypoints_per_instance = round(mean_kps, 3)
        exp_kp_count = max(
            1, len(expected_kp_list) or int(round(max(pose_kps_per_inst)))
        )
        ev.keypoint_completeness = round(min(1.0, mean_kps / float(exp_kp_count)), 4)
        kp_keys = list(
            dict.fromkeys(expected_kp_list + sorted(kp_present_counts.keys()))
        )
        ev.per_keypoint_detection_rate = {
            k: round(kp_present_counts.get(k, 0) / float(total_pose_instances), 4)
            for k in kp_keys
        }
    elif is_pose_mode and ev.evaluated_frames > 0:
        ev.mean_keypoints_per_instance = 0.0
        ev.keypoint_completeness = 0.0

    if is_part_mode and ev.frames_with_detections > 0:
        ev.per_part_coverage = {
            pname: round(
                part_frame_hits.get(pname, 0) / float(ev.frames_with_detections), 4
            )
            for pname in expected_part_list
        }
        ev.body_part_completeness = round(
            float(np.mean(list(ev.per_part_coverage.values()))), 4
        )
    elif is_part_mode and ev.evaluated_frames > 0:
        ev.per_part_coverage = {pname: 0.0 for pname in expected_part_list}
        ev.body_part_completeness = 0.0

    if all_scores:
        ev.mean_confidence = round(float(np.mean(all_scores)), 4)
        ev.p10_confidence = round(float(np.percentile(all_scores, 10)), 4)
    elif ev.frames_with_detections > 0:
        # Prediction JSONs without per-shape scores get neutral confidence proxy.
        ev.mean_confidence = 0.65
        ev.p10_confidence = 0.55
        ev.notes.append(
            "Prediction LabelMe JSONs did not include per-shape `score` fields; used neutral confidence proxy."
        )

    if temporal_ious:
        ev.temporal_iou_stability = round(float(np.mean(temporal_ious)), 4)
    if len(area_series) >= 2 and float(np.mean(area_series)) > 1.0:
        cv_area = float(np.std(area_series) / np.mean(area_series))
        ev.area_stability = round(float(np.clip(1.0 - min(1.0, cv_area), 0.0, 1.0)), 4)
    elif area_series:
        ev.area_stability = 1.0

    # 3. Optional supervised metrics if labeled validation LabelMe frames exist.
    if ground_truth_labelme_dir:
        gt_path = Path(ground_truth_labelme_dir).expanduser().resolve()
        miou, prec, rec, f1 = _evaluate_supervised_pair(pred_shapes_by_stem, gt_path)
        ev.supervised_miou = miou
        ev.supervised_precision = prec
        ev.supervised_recall = rec
        ev.supervised_f1 = f1
        sup_oks, sup_pck = _evaluate_supervised_keypoints(pred_shapes_by_stem, gt_path)
        ev.supervised_oks = sup_oks
        ev.supervised_pck = sup_pck

    # 4. Transparent composite Sim-to-Real score in [0, 1].
    val_metric = (
        ev.val_mask_map50
        if ev.val_mask_map50 is not None
        else (
            ev.val_pose_map50
            if ev.val_pose_map50 is not None
            else (ev.val_box_map50 if ev.val_box_map50 is not None else 0.0)
        )
    )
    if ev.supervised_oks is not None and ev.supervised_pck is not None:
        score = (
            0.35 * ev.supervised_oks
            + 0.25 * ev.supervised_pck
            + 0.20 * ev.detection_coverage
            + 0.10 * (ev.keypoint_completeness or 0.0)
            + 0.10 * val_metric
        )
    elif ev.supervised_f1 is not None and ev.supervised_miou is not None:
        score = (
            0.35 * ev.supervised_f1
            + 0.25 * ev.supervised_miou
            + 0.20 * ev.detection_coverage
            + 0.10 * ev.temporal_iou_stability
            + 0.10 * val_metric
        )
    elif ev.evaluated_frames > 0 and ev.keypoint_completeness is not None:
        score = (
            0.25 * ev.detection_coverage
            + 0.25 * ev.keypoint_completeness
            + 0.20 * ev.subject_count_match_rate
            + 0.15 * ev.mean_confidence
            + 0.10 * ev.temporal_iou_stability
            + 0.05 * val_metric
        )
    elif ev.evaluated_frames > 0 and ev.body_part_completeness is not None:
        score = (
            0.25 * ev.detection_coverage
            + 0.25 * ev.body_part_completeness
            + 0.20 * ev.subject_count_match_rate
            + 0.15 * ev.mean_confidence
            + 0.10 * ev.temporal_iou_stability
            + 0.05 * val_metric
        )
    elif ev.evaluated_frames > 0:
        score = (
            0.30 * ev.detection_coverage
            + 0.25 * ev.subject_count_match_rate
            + 0.20 * ev.mean_confidence
            + 0.15 * ev.temporal_iou_stability
            + 0.10 * val_metric
        )
    else:
        score = float(val_metric)
    ev.sim2real_score = round(float(np.clip(score, 0.0, 1.0)), 4)

    if overlay_output_path is not None and overlay_samples:
        ev.overlay_contact_sheet_path = _render_prediction_overlay_sheet(
            overlay_samples, Path(overlay_output_path)
        )

    return ev


def suggest_next_iteration(
    *,
    current_config: SimDatasetConfig,
    evaluation: SimIterationEvaluation,
    profile: Optional[VideoEnvironmentProfile] = None,
    previous_iterations: Sequence[Sim2RealIterationRecord] = (),
    current_best_weights: str = "",
    current_epochs: int = 20,
    current_imgsz: int = 640,
    target_score: float = 0.88,
) -> SimIterationAdjustment:
    """Analyze real-video evaluation signals and propose the next Sim-to-Real iteration."""
    next_cfg = SimDatasetConfig.from_dict(current_config.to_dict())
    next_cfg.seed = int(current_config.seed) + 101
    train_overrides: dict[str, Any] = {}
    if current_best_weights:
        train_overrides["weights"] = current_best_weights

    diagnosis: list[str] = []
    recommendations: list[str] = []

    # Check convergence / plateau
    if (
        evaluation.sim2real_score >= target_score
        and evaluation.detection_coverage >= 0.90
    ):
        diagnosis.append(
            f"Target Sim-to-Real score reached ({evaluation.sim2real_score:.3f} >= {target_score:.2f}) "
            f"with {evaluation.detection_coverage:.1%} real-video detection coverage."
        )
        recommendations.append(
            "Model is performing well on the example videos. Export the report and run full-video inference, "
            "or add 5-15 hand-corrected hard frames for final fine-tuning."
        )
        return SimIterationAdjustment(
            diagnosis=diagnosis,
            recommendations=recommendations,
            suggested_sim_config=next_cfg.to_dict(),
            suggested_train_overrides=train_overrides,
            should_continue=False,
            stop_reason="target_score_reached",
        )

    # 1. Low recall / missing detections on real example video
    if evaluation.evaluated_frames > 0 and evaluation.detection_coverage < 0.78:
        diagnosis.append(
            f"Low real-video detection coverage ({evaluation.detection_coverage:.1%}; "
            f"{len(evaluation.empty_frames)} empty frame(s)). Indicates sim-to-real appearance gap."
        )
        next_cfg.match_example_photometry = True
        next_cfg.photometry_strength = round(
            min(0.95, next_cfg.photometry_strength + 0.12), 2
        )
        next_cfg.domain_randomization = round(
            min(0.65, next_cfg.domain_randomization + 0.12), 2
        )
        if profile is not None and profile.reference_background_path:
            next_cfg.composite_on_real_background = True
            recommendations.append(
                "Enable compositing rendered 3D subjects onto the extracted real arena background "
                "and raise photometry matching + domain randomization."
            )
        else:
            recommendations.append(
                "Increase photometry matching strength and domain randomization to bridge visual gap."
            )
        next_cfg.frames_per_scenario = min(
            120, int(round(next_cfg.frames_per_scenario * 1.4))
        )
        train_overrides["epochs"] = min(80, max(int(current_epochs) + 10, 25))
        recommendations.append(
            f"Expand synthetic frames per scenario to {next_cfg.frames_per_scenario} and fine-tune for "
            f"{train_overrides['epochs']} epochs from previous best.pt."
        )

    # 2. Under-counting or over-counting subjects (occlusion / false positives)
    if evaluation.evaluated_frames > 0 and evaluation.subject_count_match_rate < 0.72:
        if (
            evaluation.mean_detections_per_frame
            < evaluation.expected_subject_count - 0.35
        ):
            diagnosis.append(
                f"Under-detecting subjects (mean {evaluation.mean_detections_per_frame:.2f} vs "
                f"expected {evaluation.expected_subject_count}). Likely contact occlusion or dark/small instances."
            )
            if next_cfg.species == "mouse":
                for scen in ("social_huddle", "curled_groom", "calms_corner_huddle"):
                    if scen not in next_cfg.scenarios and scen in MOUSE_SCENARIOS:
                        next_cfg.scenarios.append(scen)
                        break
                recommendations.append(
                    f"Add close-contact scenario to dataset (`{next_cfg.scenarios}`) to improve multi-mouse separation."
                )
            elif next_cfg.species == "rat":
                for scen in ("gait_transition", "bumpy_terrain", "bound", "walk"):
                    if scen not in next_cfg.scenarios and scen in RAT_SCENARIOS:
                        next_cfg.scenarios.append(scen)
                        break
                recommendations.append(
                    f"Add varied Rat NCAP locomotion scenario (`{next_cfg.scenarios}`) to expand posture diversity."
                )
            else:
                for beh in ("grooming", "forage_walk", "backward_walk"):
                    if beh not in next_cfg.scenarios and beh in FLY_BEHAVIORS:
                        next_cfg.scenarios.append(beh)
                        break
                recommendations.append(
                    f"Add varied FlyBody posture behavior (`{next_cfg.scenarios}`) and raise resolution."
                )
            if current_imgsz < 800:
                train_overrides["imgsz"] = 768 if current_imgsz <= 640 else 960
                recommendations.append(
                    f"Increase training `imgsz` to {train_overrides['imgsz']} for clearer small-subject boundaries."
                )
        elif (
            evaluation.mean_detections_per_frame
            > evaluation.expected_subject_count + 0.65
        ):
            diagnosis.append(
                f"Over-detecting false positives (mean {evaluation.mean_detections_per_frame:.2f} vs "
                f"expected {evaluation.expected_subject_count})."
            )
            next_cfg.domain_randomization = round(
                min(0.7, next_cfg.domain_randomization + 0.15), 2
            )
            if profile is not None and profile.reference_background_path:
                next_cfg.composite_on_real_background = True
            train_overrides["conf"] = 0.35
            recommendations.append(
                "Composite onto real arena background to suppress static arena false positives and test with `conf=0.35`."
            )

    # 3. Low confidence or temporal flicker
    if evaluation.evaluated_frames > 0 and (
        evaluation.mean_confidence < 0.58 or evaluation.temporal_iou_stability < 0.55
    ):
        diagnosis.append(
            f"Unstable or low-confidence predictions (mean conf={evaluation.mean_confidence:.2f}, "
            f"temporal IoU={evaluation.temporal_iou_stability:.2f})."
        )
        next_cfg.frames_per_scenario = min(
            140,
            max(
                next_cfg.frames_per_scenario + 12,
                int(next_cfg.frames_per_scenario * 1.25),
            ),
        )
        train_overrides.setdefault("epochs", min(80, int(current_epochs) + 10))
        recommendations.append(
            "Increase training diversity (new seed + more frames per scenario) and continue fine-tuning from previous weights."
        )

    # 3b. Pose keypoint completeness diagnosis
    if (
        evaluation.evaluated_frames > 0
        and evaluation.keypoint_completeness is not None
        and evaluation.keypoint_completeness < 0.72
    ):
        weak_kps = sorted(
            (
                (rate, name)
                for name, rate in (evaluation.per_keypoint_detection_rate or {}).items()
                if rate < 0.65
            )
        )[:4]
        weak_txt = (
            ", ".join(f"{name} ({rate:.0%})" for rate, name in weak_kps)
            if weak_kps
            else "multiple landmarks"
        )
        diagnosis.append(
            f"Incomplete pose landmarks (completeness={evaluation.keypoint_completeness:.1%}; "
            f"weakest: {weak_txt})."
        )
        if next_cfg.species == "mouse":
            for scen in ("curled_groom", "rearing_social", "arena_explore"):
                if scen not in next_cfg.scenarios and scen in MOUSE_SCENARIOS:
                    next_cfg.scenarios.append(scen)
                    break
        next_cfg.frames_per_scenario = min(
            140,
            max(
                next_cfg.frames_per_scenario + 12,
                int(next_cfg.frames_per_scenario * 1.25),
            ),
        )
        if current_imgsz < 768:
            train_overrides["imgsz"] = 768
        train_overrides.setdefault("epochs", min(80, int(current_epochs) + 10))
        recommendations.append(
            f"Expand pose posture coverage (`{next_cfg.scenarios}`) and increase resolution to improve landmark visibility."
        )

    # 3c. Body-part completeness diagnosis
    if (
        evaluation.evaluated_frames > 0
        and evaluation.body_part_completeness is not None
        and evaluation.body_part_completeness < 0.70
    ):
        weak_parts = [
            f"{p} ({r:.0%})"
            for p, r in sorted(
                (evaluation.per_part_coverage or {}).items(), key=lambda kv: kv[1]
            )
            if r < 0.60
        ][:4]
        diagnosis.append(
            f"Partial anatomical body-part recovery (completeness={evaluation.body_part_completeness:.1%}"
            + (f"; under-detected: {', '.join(weak_parts)}" if weak_parts else "")
            + ")."
        )
        if profile is not None and profile.reference_background_path:
            next_cfg.composite_on_real_background = True
        next_cfg.photometry_strength = round(
            min(0.95, next_cfg.photometry_strength + 0.10), 2
        )
        if current_imgsz < 768:
            train_overrides["imgsz"] = 768
        recommendations.append(
            "Raise resolution (`imgsz=768`), match real-arena photometry/background, and increase synthetic frames for small body parts (snout/ears/tail)."
        )

    # 4. Synthetic validation mAP itself is low -> model underfitted on synthetic dataset
    val_map = (
        evaluation.val_mask_map50
        if evaluation.val_mask_map50 is not None
        else (
            evaluation.val_pose_map50
            if evaluation.val_pose_map50 is not None
            else evaluation.val_box_map50
        )
    )
    if val_map is not None and val_map < 0.65:
        diagnosis.append(
            f"Synthetic validation mAP@50 is still low ({val_map:.3f}); model has not converged yet."
        )
        train_overrides["epochs"] = min(100, max(int(current_epochs) + 15, 30))
        recommendations.append(
            f"Train longer ({train_overrides['epochs']} epochs) before increasing domain randomization further."
        )

    # Check if two consecutive iterations plateaued with negligible gain.
    if len(previous_iterations) >= 2:
        prev_scores = [
            float((it.evaluation or {}).get("sim2real_score", 0.0))
            for it in previous_iterations[-2:]
            if isinstance(it.evaluation, Mapping)
        ]
        if (
            len(prev_scores) == 2
            and abs(evaluation.sim2real_score - prev_scores[-1]) < 0.01
            and abs(prev_scores[-1] - prev_scores[-2]) < 0.01
        ):
            diagnosis.append(
                "Sim-to-Real score plateaued across 3 consecutive iterations (< 0.01 gain)."
            )
            recommendations.append(
                "Consider annotating 5-10 hard frames (see `low_confidence_frames`) in Annolid and setting `real_labeled_dir` for hybrid sim+real fine-tuning."
            )

    if not diagnosis:
        diagnosis.append(
            f"Iteration scored {evaluation.sim2real_score:.3f} (coverage={evaluation.detection_coverage:.1%}, "
            f"conf={evaluation.mean_confidence:.2f}, temporal IoU={evaluation.temporal_iou_stability:.2f})."
        )
        next_cfg.frames_per_scenario = min(120, next_cfg.frames_per_scenario + 10)
        next_cfg.domain_randomization = round(
            min(0.6, next_cfg.domain_randomization + 0.08), 2
        )
        train_overrides.setdefault("epochs", min(60, int(current_epochs) + 5))
        recommendations.append(
            "Fine-tune another round from current best.pt with expanded seeded diversity to further improve generalization."
        )

    return SimIterationAdjustment(
        diagnosis=diagnosis,
        recommendations=recommendations,
        suggested_sim_config=next_cfg.to_dict(),
        suggested_train_overrides=train_overrides,
        should_continue=True,
    )
