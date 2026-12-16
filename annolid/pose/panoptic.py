"""Panoptic multi-dataset vocabulary unification, memory-replay continual fine-tuning,
automatic bipartite keypoint matching, and unsupervised video adaptation for Annolid FastPose v2.3.

Implements core foundation-pose primitives inspired by SuperAnimal (Ye et al., 2024,
Nature Communications / arXiv:2203.07436) tailored to Annolid FastPose's single-stage
O(1) dual-resolution architecture:
1. Generalized keypoint alias mapping & panoptic vocabulary projection with explicit
   ``defined_mask`` tracking (keypoint gradient masking).
2. Two-stage Hungarian automatic keypoint vocabulary matching between an arbitrary
   pretrained model vocabulary and a novel target dataset.
3. Task-aware checkpoint initialization (full fine-tuning with automatic keypoint-channel
   slicing or encoder+FPN transfer learning).
4. Frozen zero-shot memory-replay continual fine-tuning preventing catastrophic forgetting
   of superset keypoints on partial-vocabulary downstream datasets.
5. Unsupervised test-time video adaptation with frozen BatchNorm running statistics and
   confidence-masked pseudo-label supervision.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from annolid.annotation.pose_interop.model import PoseDataset, PoseInstance
from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.dataset import (
    FastPoseTorchDataset,
    PoseAugmentConfig,
    PoseSample,
)
from annolid.pose.losses import FastPoseLoss
from annolid.pose.model import FastPoseConfig, FastPoseNet
from annolid.utils.assignment import solve_linear_assignment
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.safe_torch_load import safe_torch_load

__all__ = [
    "TOPVIEW_MOUSE_27_KEYPOINTS",
    "TOPVIEW_MOUSE_27_EDGES",
    "TOPVIEW_MOUSE_27_SYMMETRY",
    "TOPVIEW_MOUSE_CORE_CENTER_INDICES",
    "DEFAULT_TOPVIEW_MOUSE_ALIASES",
    "canonicalize_keypoint_name",
    "load_panoptic_coco_samples",
    "project_samples_to_vocabulary",
    "compute_balanced_group_weights",
    "match_keypoint_vocabulary",
    "load_fastpose_init_weights",
    "build_memory_replay_samples",
    "adapt_fastpose_to_video",
]

# Official SuperAnimal-TopViewMouse-5K 27-keypoint panoptic vocabulary (Ye et al., 2024).
TOPVIEW_MOUSE_27_KEYPOINTS: Tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "left_ear_tip",
    "right_ear_tip",
    "left_eye",
    "right_eye",
    "neck",
    "mid_back",
    "mouse_center",
    "mid_backend",
    "mid_backend2",
    "mid_backend3",
    "tail_base",
    "tail1",
    "tail2",
    "tail3",
    "tail4",
    "tail5",
    "left_shoulder",
    "left_midside",
    "left_hip",
    "right_shoulder",
    "right_midside",
    "right_hip",
    "tail_end",
    "head_midpoint",
)

TOPVIEW_MOUSE_27_EDGES: Tuple[Tuple[str, str], ...] = (
    ("nose", "left_ear"),
    ("nose", "right_ear"),
    ("left_ear", "right_ear"),
    ("nose", "head_midpoint"),
    ("head_midpoint", "neck"),
    ("nose", "neck"),
    ("left_ear", "neck"),
    ("right_ear", "neck"),
    ("neck", "mid_back"),
    ("neck", "mouse_center"),
    ("mid_back", "mouse_center"),
    ("mouse_center", "mid_backend"),
    ("mouse_center", "tail_base"),
    ("mid_backend", "tail_base"),
    ("neck", "left_shoulder"),
    ("neck", "right_shoulder"),
    ("left_shoulder", "left_midside"),
    ("right_shoulder", "right_midside"),
    ("left_midside", "left_hip"),
    ("right_midside", "right_hip"),
    ("left_hip", "tail_base"),
    ("right_hip", "tail_base"),
    ("tail_base", "tail1"),
    ("tail1", "tail2"),
    ("tail2", "tail3"),
    ("tail3", "tail4"),
    ("tail4", "tail5"),
    ("tail5", "tail_end"),
    ("tail_base", "tail_end"),
)

TOPVIEW_MOUSE_27_SYMMETRY: Tuple[Tuple[str, str], ...] = (
    ("left_ear", "right_ear"),
    ("left_ear_tip", "right_ear_tip"),
    ("left_eye", "right_eye"),
    ("left_shoulder", "right_shoulder"),
    ("left_midside", "right_midside"),
    ("left_hip", "right_hip"),
)

# Core body keypoint indices (excluding distal tail1..tail5/tail_end) so torso centers
# stay spatially aligned across datasets with and without distal tail annotations.
_DISTAL_TAIL_KPS = {"tail1", "tail2", "tail3", "tail4", "tail5", "tail_end"}
TOPVIEW_MOUSE_CORE_CENTER_INDICES: Tuple[int, ...] = tuple(
    i for i, k in enumerate(TOPVIEW_MOUSE_27_KEYPOINTS) if k not in _DISTAL_TAIL_KPS
)


# Canonical alias table unifying common overhead mouse pose vocabularies
# (SuperAnimal-TopViewMouse-5K, Caltech MARS, CalMS21, DLC-Openfield, TriMouse, SimBA, MausHaus).
DEFAULT_TOPVIEW_MOUSE_ALIASES: Dict[str, str] = {
    "snout": "nose",
    "nose_tip": "nose",
    "nosetip": "nose",
    "nose": "nose",
    "leftear": "left_ear",
    "left_ear": "left_ear",
    "l_ear": "left_ear",
    "ear_left": "left_ear",
    "earleft": "left_ear",
    "rightear": "right_ear",
    "right_ear": "right_ear",
    "r_ear": "right_ear",
    "ear_right": "right_ear",
    "earright": "right_ear",
    "left_ear_tip": "left_ear_tip",
    "right_ear_tip": "right_ear_tip",
    "lefteye": "left_eye",
    "left_eye": "left_eye",
    "l_eye": "left_eye",
    "righteye": "right_eye",
    "right_eye": "right_eye",
    "r_eye": "right_eye",
    "head_midpoint": "head_midpoint",
    "headmidpoint": "head_midpoint",
    "head_center": "head_midpoint",
    "neck": "neck",
    "neck_base": "neck",
    "mid_back": "mid_back",
    "midback": "mid_back",
    "body_center": "mid_back",
    "center": "mid_back",
    "mouse_center": "mouse_center",
    "mid_backend": "mid_backend",
    "mid_backend2": "mid_backend2",
    "mid_backend3": "mid_backend3",
    "left_shoulder": "left_shoulder",
    "leftshoulder": "left_shoulder",
    "l_shoulder": "left_shoulder",
    "right_shoulder": "right_shoulder",
    "rightshoulder": "right_shoulder",
    "r_shoulder": "right_shoulder",
    "left_midside": "left_midside",
    "leftmidside": "left_midside",
    "right_midside": "right_midside",
    "rightmidside": "right_midside",
    "left_hip": "left_hip",
    "lefthip": "left_hip",
    "l_hip": "left_hip",
    "hip_left": "left_hip",
    "hipleft": "left_hip",
    "lateral_left": "left_hip",
    "right_hip": "right_hip",
    "righthip": "right_hip",
    "r_hip": "right_hip",
    "hip_right": "right_hip",
    "hipright": "right_hip",
    "lateral_right": "right_hip",
    "tailbase": "tail_base",
    "tail_base": "tail_base",
    "tailroot": "tail_base",
    "tail_root": "tail_base",
    "root_tail": "tail_base",
    "tail1": "tail1",
    "tail2": "tail2",
    "tail3": "tail3",
    "tail4": "tail4",
    "tail5": "tail5",
    "tail_mid": "tail_mid",
    "tailmid": "tail_mid",
    "tailend": "tail_end",
    "tail_end": "tail_end",
    "tail_tip": "tail_end",
    "tailtip": "tail_end",
    "tip_tail": "tail_end",
}


def canonicalize_keypoint_name(
    name: str,
    alias_map: Optional[Mapping[str, str]] = None,
) -> str:
    """Normalize a keypoint label and map common synonyms onto a canonical vocabulary name."""
    norm = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in norm:
        norm = norm.replace("__", "_")
    if alias_map is not None:
        if name in alias_map:
            return str(alias_map[name])
        if norm in alias_map:
            return str(alias_map[norm])
    return DEFAULT_TOPVIEW_MOUSE_ALIASES.get(norm, norm)


def load_panoptic_coco_samples(
    json_path: str | Path,
    images_dir: str | Path,
    *,
    include_datasets: Optional[Sequence[str]] = None,
    exclude_datasets: Optional[Sequence[str]] = None,
    include_negative_frames: bool = True,
    pose_schema: Optional[PoseSchema] = None,
) -> Tuple[List[PoseSample], PoseSchema, PoseDataset]:
    """Load SuperAnimal-format panoptic COCO annotations with ``v == -1`` gradient masking.

    Preserves exact three-state keypoint semantics:
    - ``v == -1``: undefined in source dataset -> ``defined_mask[k] = 0.0`` (masked loss)
    - ``v == 0``: defined in source dataset, occluded/absent -> ``defined_mask[k] = 1.0, vis = 0``
    - ``v > 0``: annotated -> ``defined_mask[k] = 1.0, vis = v``

    Supports leave-one-out OOD dataset filtering via ``include_datasets`` / ``exclude_datasets``
    using each COCO image's ``source_dataset`` field.
    """
    import collections
    import json

    from annolid.annotation.keypoint_visibility import KeypointVisibility
    from annolid.annotation.pose_interop.model import PoseFrame, PosePoint

    jpath = Path(json_path).expanduser().resolve()
    idir = Path(images_dir).expanduser().resolve()
    payload = json.loads(jpath.read_text(encoding="utf-8"))
    cats = payload.get("categories") or []
    if not cats or not cats[0].get("keypoints"):
        raise ValueError(f"Panoptic COCO JSON missing category keypoints: {jpath}")
    kp_names = [str(k) for k in cats[0]["keypoints"]]
    k_cnt = len(kp_names)

    if pose_schema is not None:
        schema = pose_schema
    elif tuple(kp_names) == TOPVIEW_MOUSE_27_KEYPOINTS:
        schema = PoseSchema(
            version="1.0",
            keypoints=list(kp_names),
            edges=list(TOPVIEW_MOUSE_27_EDGES),
            symmetry_pairs=list(TOPVIEW_MOUSE_27_SYMMETRY),
        )
    else:
        schema = PoseSchema(
            version="1.0",
            keypoints=list(kp_names),
            symmetry_pairs=list(PoseSchema.infer_symmetry_pairs(kp_names)),
        )

    inc_set = (
        {str(s) for s in include_datasets} if include_datasets is not None else None
    )
    exc_set = (
        {str(s) for s in exclude_datasets} if exclude_datasets is not None else set()
    )

    anns_by_img: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for ann in payload.get("annotations") or []:
        anns_by_img[int(ann["image_id"])].append(ann)

    samples: List[PoseSample] = []
    gt_frames: List[PoseFrame] = []
    max_inst = 0

    for im in payload.get("images") or []:
        src_ds = str(im.get("source_dataset") or "default")
        if inc_set is not None and src_ds not in inc_set:
            continue
        if src_ds in exc_set:
            continue
        fname = str(im.get("file_name") or "")
        img_path = idir / fname
        if not img_path.is_file():
            continue

        img_id = int(im["id"])
        anns = anns_by_img.get(img_id, [])
        if not anns and not include_negative_frames:
            continue

        w_im = int(im.get("width") or 0)
        h_im = int(im.get("height") or 0)

        if not anns:
            arr = np.zeros((0, k_cnt, 3), dtype=np.float32)
            def_m = np.ones((k_cnt,), dtype=np.float32)
            samples.append(
                PoseSample(
                    image_path=img_path,
                    frame_index=img_id,
                    keypoints_xyv=arr,
                    is_negative=True,
                    source_group=src_ds,
                    metadata={"source_dataset": src_ds, "file_name": fname},
                    defined_mask=def_m,
                )
            )
            gt_frames.append(
                PoseFrame(
                    frame_index=img_id,
                    instances=[],
                    image_path=fname,
                    image_width=w_im,
                    image_height=h_im,
                    source_image_path=str(img_path),
                )
            )
            continue

        arr = np.zeros((len(anns), k_cnt, 3), dtype=np.float32)
        def_m = np.zeros((k_cnt,), dtype=np.float32)
        gt_insts: List[PoseInstance] = []
        for ai, ann in enumerate(anns):
            raw_kps = ann.get("keypoints") or []
            kp_dict: Dict[str, PosePoint] = {}
            for ki in range(min(k_cnt, len(raw_kps) // 3)):
                x = float(raw_kps[3 * ki])
                y = float(raw_kps[3 * ki + 1])
                v = float(raw_kps[3 * ki + 2])
                if v >= 0.0:
                    def_m[ki] = 1.0
                if v > 0.0 and math.isfinite(x) and math.isfinite(y):
                    arr[ai, ki, 0] = x
                    arr[ai, ki, 1] = y
                    arr[ai, ki, 2] = 2.0 if v >= 1.5 else 1.0
                    kp_dict[kp_names[ki]] = PosePoint(
                        x=x,
                        y=y,
                        visibility=int(KeypointVisibility.VISIBLE)
                        if v >= 1.5
                        else int(KeypointVisibility.OCCLUDED),
                    )
            if kp_dict:
                gt_insts.append(
                    PoseInstance(
                        instance_name=f"mouse_{ai + 1}",
                        keypoints=kp_dict,
                        track_id=ai + 1,
                        is_predicted=False,
                    )
                )

        max_inst = max(max_inst, len(gt_insts))
        samples.append(
            PoseSample(
                image_path=img_path,
                frame_index=img_id,
                keypoints_xyv=arr,
                is_negative=(len(gt_insts) == 0),
                source_group=src_ds,
                metadata={
                    "source_dataset": src_ds,
                    "file_name": fname,
                    "bboxes": [a.get("bbox") for a in anns],
                    "areas": [a.get("area") for a in anns],
                },
                defined_mask=def_m,
            )
        )
        gt_frames.append(
            PoseFrame(
                frame_index=img_id,
                instances=gt_insts,
                image_path=fname,
                image_width=w_im,
                image_height=h_im,
                source_image_path=str(img_path),
            )
        )

    gt_dataset = PoseDataset(
        frames=gt_frames,
        keypoints=kp_names,
        edges=list(schema.base_edges()),
        symmetry_pairs=list(schema.symmetry_pairs),
        multi_animal=(max_inst > 1),
        source_format="panoptic_coco",
    )
    return samples, schema, gt_dataset


def project_samples_to_vocabulary(
    samples: Sequence[PoseSample],
    source_keypoints: Sequence[str],
    target_vocabulary: Sequence[str],
    *,
    alias_map: Optional[Mapping[str, str]] = None,
) -> Tuple[List[PoseSample], Dict[str, str]]:
    """Project samples from ``source_keypoints`` into a panoptic ``target_vocabulary``.

    Builds an explicit ``defined_mask`` per sample (``1.0`` for target keypoints present
    in ``source_keypoints``, ``0.0`` for undefined superset keypoints) so
    :class:`FastPoseLoss` applies SuperAnimal keypoint gradient masking.
    """
    target_list = [str(k) for k in target_vocabulary]
    target_idx = {k: i for i, k in enumerate(target_list)}
    target_canon_idx: Dict[str, int] = {}
    for i, k in enumerate(target_list):
        c = canonicalize_keypoint_name(k, alias_map=alias_map)
        target_canon_idx.setdefault(c, i)

    src_to_tgt: List[Tuple[int, int]] = []
    mapping: Dict[str, str] = {}
    used_tgt: set[int] = set()
    for si, raw_k in enumerate(source_keypoints):
        sk = str(raw_k)
        ti: Optional[int] = None
        if alias_map is not None and sk in alias_map:
            mapped_name = str(alias_map[sk])
            ti = target_idx.get(mapped_name)
        if ti is None and sk in target_idx:
            ti = target_idx[sk]
        if ti is None:
            ck = canonicalize_keypoint_name(sk, alias_map=alias_map)
            ti = target_idx.get(ck)
            if ti is None:
                ti = target_canon_idx.get(ck)
        if ti is not None and ti not in used_tgt:
            used_tgt.add(ti)
            src_to_tgt.append((si, ti))
            mapping[sk] = target_list[ti]

    k_tgt = len(target_list)
    base_defined = np.zeros((k_tgt,), dtype=np.float32)
    for _si, ti in src_to_tgt:
        base_defined[ti] = 1.0

    projected: List[PoseSample] = []
    for sample in samples:
        n_inst = int(sample.keypoints_xyv.shape[0])
        new_kps = np.zeros((n_inst, k_tgt, 3), dtype=np.float32)
        src_def = sample.defined_mask
        def_m = base_defined.copy()
        if src_def is not None:
            def_m[:] = 0.0
        for si, ti in src_to_tgt:
            if si < sample.keypoints_xyv.shape[1]:
                new_kps[:, ti, :] = sample.keypoints_xyv[:, si, :]
                if src_def is not None and si < len(src_def):
                    def_m[ti] = 1.0 if float(src_def[si]) > 0.5 else 0.0
        projected.append(
            PoseSample(
                image_path=sample.image_path,
                frame_index=sample.frame_index,
                keypoints_xyv=new_kps,
                is_negative=sample.is_negative,
                source_group=sample.source_group,
                image_rgb=sample.image_rgb,
                instance_names=sample.instance_names,
                metadata=dict(sample.metadata),
                defined_mask=def_m,
            )
        )
    return projected, mapping


def compute_balanced_group_weights(
    samples: Sequence[PoseSample],
    *,
    power: float = 1.0,
) -> List[float]:
    """Compute per-sample sampling weights to balance heterogeneous ``source_group`` sizes.

    ``power=1.0`` weights every ``source_group`` equally in expectation; ``power=0.5``
    applies square-root temperature balancing.
    """
    if not samples:
        return []
    counts: Dict[str, int] = {}
    for s in samples:
        grp = str(s.source_group or "default")
        counts[grp] = counts.get(grp, 0) + 1
    p = max(0.0, float(power))
    return [
        1.0 / (float(max(1, counts[str(s.source_group or "default")])) ** p)
        for s in samples
    ]


def _instance_mean_xy(inst: PoseInstance) -> Optional[Tuple[float, float]]:
    xs = [
        float(pt.x)
        for pt in inst.keypoints.values()
        if pt.is_valid and int(pt.visibility) > 0
    ]
    ys = [
        float(pt.y)
        for pt in inst.keypoints.values()
        if pt.is_valid and int(pt.visibility) > 0
    ]
    if not xs:
        return None
    return float(sum(xs) / len(xs)), float(sum(ys) / len(ys))


def match_keypoint_vocabulary(
    pred_dataset: PoseDataset,
    gt_dataset: PoseDataset,
    *,
    max_inst_dist_px: Optional[float] = None,
    min_match_rate: float = 0.05,
) -> Dict[str, Any]:
    """Automatic two-stage Hungarian keypoint vocabulary matching (SuperAnimal Methods).

    Matches predicted zero-shot keypoints from a pretrained superset model against
    ground-truth annotations of a novel dataset without relying on keypoint names:
    1. Per-instance Euclidean bipartite matching builds an empirical match matrix.
    2. Global Hungarian assignment over the averaged affinity matrix recovers the
       optimal ``{gt_kp_name: pred_kp_name}`` conversion table.
    """
    gt_kps = list(gt_dataset.keypoints or gt_dataset.resolved_keypoints())
    pred_kps = list(pred_dataset.keypoints or pred_dataset.resolved_keypoints())
    if not gt_kps or not pred_kps:
        return {
            "mapping": {},
            "per_keypoint_agreement": {},
            "affinity_matrix": [],
            "gt_keypoints": gt_kps,
            "pred_keypoints": pred_kps,
            "matched_instances": 0,
        }

    k_gt = len(gt_kps)
    k_pr = len(pred_kps)
    match_counts = np.zeros((k_gt, k_pr), dtype=np.float64)
    gt_seen = np.zeros((k_gt,), dtype=np.float64)
    matched_inst_total = 0

    pred_by_frame = {int(fr.frame_index): fr for fr in pred_dataset.frames}
    for gt_fr in gt_dataset.frames:
        pr_fr = pred_by_frame.get(int(gt_fr.frame_index))
        if pr_fr is None or not gt_fr.instances or not pr_fr.instances:
            continue

        # Match instances within the frame using centroid proximity when multi-animal.
        g_insts = list(gt_fr.instances)
        p_insts = list(pr_fr.instances)
        inst_pairs: List[Tuple[int, int]] = []
        if len(g_insts) == 1 and len(p_insts) == 1:
            inst_pairs = [(0, 0)]
        else:
            g_cs = [_instance_mean_xy(inst) for inst in g_insts]
            p_cs = [_instance_mean_xy(inst) for inst in p_insts]
            icost: List[List[Optional[float]]] = [
                [None] * len(p_insts) for _ in range(len(g_insts))
            ]
            for gi, gc in enumerate(g_cs):
                if gc is None:
                    continue
                for pi, pc in enumerate(p_cs):
                    if pc is None:
                        continue
                    d = math.hypot(gc[0] - pc[0], gc[1] - pc[1])
                    if max_inst_dist_px is None or d <= float(max_inst_dist_px):
                        icost[gi][pi] = d
            inst_pairs = solve_linear_assignment(icost)

        for gi_idx, pi_idx in inst_pairs:
            g_inst = g_insts[gi_idx]
            p_inst = p_insts[pi_idx]
            valid_g: List[Tuple[int, float, float]] = []
            for gi, gk in enumerate(gt_kps):
                pt = g_inst.keypoints.get(gk)
                if pt is not None and pt.is_valid and int(pt.visibility) > 0:
                    valid_g.append((gi, float(pt.x), float(pt.y)))
            valid_p: List[Tuple[int, float, float]] = []
            for pi, pk in enumerate(pred_kps):
                pt = p_inst.keypoints.get(pk)
                if pt is not None and pt.is_valid and int(pt.visibility) > 0:
                    valid_p.append((pi, float(pt.x), float(pt.y)))
            if not valid_g or not valid_p:
                continue

            matched_inst_total += 1
            for gi, _gx, _gy in valid_g:
                gt_seen[gi] += 1.0

            kcost: List[List[Optional[float]]] = [
                [math.hypot(gx - px, gy - py) for (_pi, px, py) in valid_p]
                for (_gi, gx, gy) in valid_g
            ]
            for r_i, c_i in solve_linear_assignment(kcost):
                match_counts[valid_g[r_i][0], valid_p[c_i][0]] += 1.0

    affinity = np.zeros((k_gt, k_pr), dtype=np.float64)
    for gi in range(k_gt):
        if gt_seen[gi] > 0:
            affinity[gi] = match_counts[gi] / gt_seen[gi]

    # Global bipartite assignment maximizing mean match rate (with unmatched fallback slots).
    gcost: List[List[Optional[float]]] = [[None] * (k_pr + k_gt) for _ in range(k_gt)]
    for gi in range(k_gt):
        gcost[gi][k_pr + gi] = 0.0
        for pi in range(k_pr):
            rate = float(affinity[gi, pi])
            if rate >= float(min_match_rate):
                gcost[gi][pi] = -rate

    mapping: Dict[str, str] = {}
    agreement: Dict[str, float] = {}
    for gi, col_i in solve_linear_assignment(gcost):
        if col_i < k_pr:
            mapping[gt_kps[gi]] = pred_kps[col_i]
            agreement[gt_kps[gi]] = round(float(affinity[gi, col_i]), 4)

    return {
        "mapping": mapping,
        "per_keypoint_agreement": agreement,
        "affinity_matrix": [[round(float(v), 4) for v in row] for row in affinity],
        "gt_keypoints": gt_kps,
        "pred_keypoints": pred_kps,
        "matched_instances": int(matched_inst_total),
    }


def _slice_keypoint_head_tensor(
    src_tensor: torch.Tensor,
    dst_tensor: torch.Tensor,
    *,
    idx_pairs: Sequence[Tuple[int, int]],
    channels_per_kp: int,
) -> torch.Tensor:
    """Copy matched keypoint output rows from ``src_tensor`` into a clone of ``dst_tensor``."""
    out = dst_tensor.detach().clone()
    cpk = int(channels_per_kp)
    for dst_ki, src_ki in idx_pairs:
        s0, s1 = src_ki * cpk, (src_ki + 1) * cpk
        d0, d1 = dst_ki * cpk, (dst_ki + 1) * cpk
        if s1 <= src_tensor.shape[0] and d1 <= out.shape[0]:
            out[d0:d1].copy_(src_tensor[s0:s1].to(dtype=out.dtype))
    return out


# Head parameter prefixes whose leading axis scales with num_keypoints (1x or 2x).
_KP_1X_HEAD_KEYS: Tuple[str, ...] = (
    "head.hm_head.",
    "head.simcc_x_net.3.",
    "head.simcc_y_net.3.",
    "head.vis_fc.2.",
    "head.kp_hm.",
    "head.center_kp_vis.",
)
_KP_2X_HEAD_KEYS: Tuple[str, ...] = (
    "head.offset_head.",
    "head.center_offsets.",
    "head.kp_offsets.",
)


def load_fastpose_init_weights(
    model: FastPoseNet,
    checkpoint_path: str | Path,
    *,
    init_mode: str = "finetune",
    target_keypoint_names: Optional[Sequence[str]] = None,
    keypoint_map: Optional[Mapping[str, str]] = None,
    alias_map: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Initialize a :class:`FastPoseNet` from a pretrained FastPose checkpoint.

    Supports two SuperAnimal-style initialization regimes:
    - ``init_mode="transfer"``: loads encoder + SPPF + FPN layers only, keeping prediction
      heads randomly initialized.
    - ``init_mode="finetune"``: loads encoder + FPN + head layers. When the target model's
      keypoint vocabulary is a subset or reordering of the pretrained panoptic vocabulary,
      per-keypoint output head tensors are automatically sliced & aligned by name/mapping.
    """
    ckpt = Path(checkpoint_path).expanduser().resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"FastPose init checkpoint not found: {ckpt}")
    mode_norm = str(init_mode or "finetune").strip().lower()
    if mode_norm not in {"finetune", "transfer"}:
        raise ValueError(
            f"Unsupported init_mode {init_mode!r}; expected 'finetune' or 'transfer'."
        )

    payload = safe_torch_load(ckpt, map_location="cpu")
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"Invalid FastPose checkpoint payload: {ckpt}")

    src_state: Dict[str, torch.Tensor] = payload["model_state"]
    src_cfg = payload.get("config") or {}
    src_kps = tuple(str(k) for k in (src_cfg.get("keypoint_names") or ()))
    tgt_kps = tuple(
        str(k)
        for k in (
            target_keypoint_names
            if target_keypoint_names is not None
            else model.config.keypoint_names
        )
    )

    # Resolve target_ki -> src_ki pairs for head channel slicing when vocabularies differ.
    src_idx = {k: i for i, k in enumerate(src_kps)}
    src_canon_idx: Dict[str, int] = {}
    for i, k in enumerate(src_kps):
        src_canon_idx.setdefault(canonicalize_keypoint_name(k, alias_map=alias_map), i)

    idx_pairs: List[Tuple[int, int]] = []
    matched_kps: Dict[str, str] = {}
    for dst_i, tk in enumerate(tgt_kps):
        si: Optional[int] = None
        if keypoint_map is not None and tk in keypoint_map:
            si = src_idx.get(str(keypoint_map[tk]))
        if si is None and tk in src_idx:
            si = src_idx[tk]
        if si is None:
            ck = canonicalize_keypoint_name(tk, alias_map=alias_map)
            si = src_idx.get(ck)
            if si is None:
                si = src_canon_idx.get(ck)
        if si is not None:
            idx_pairs.append((dst_i, si))
            matched_kps[tk] = src_kps[si]

    same_kp_order = bool(src_kps) and (src_kps == tgt_kps)
    dst_state = model.state_dict()
    new_state: Dict[str, torch.Tensor] = {}
    loaded_keys: List[str] = []
    sliced_keys: List[str] = []
    skipped_keys: List[str] = []

    for k_name, dst_t in dst_state.items():
        if mode_norm == "transfer" and k_name.startswith("head."):
            skipped_keys.append(k_name)
            continue
        src_t = src_state.get(k_name)
        if src_t is None:
            skipped_keys.append(k_name)
            continue

        is_1x = any(k_name.startswith(pref) for pref in _KP_1X_HEAD_KEYS)
        is_2x = any(k_name.startswith(pref) for pref in _KP_2X_HEAD_KEYS)

        if (is_1x or is_2x) and not same_kp_order and idx_pairs:
            # Slice & align per-keypoint channels whenever tail dims match.
            if src_t.shape[1:] == dst_t.shape[1:]:
                cpk = 2 if is_2x else 1
                new_state[k_name] = _slice_keypoint_head_tensor(
                    src_t, dst_t, idx_pairs=idx_pairs, channels_per_kp=cpk
                )
                sliced_keys.append(k_name)
                continue

        if src_t.shape == dst_t.shape:
            new_state[k_name] = src_t.detach().to(dtype=dst_t.dtype).clone()
            loaded_keys.append(k_name)
        else:
            skipped_keys.append(k_name)

    model.load_state_dict(new_state, strict=False)
    return {
        "checkpoint": str(ckpt),
        "init_mode": mode_norm,
        "loaded_tensors": len(loaded_keys),
        "sliced_tensors": len(sliced_keys),
        "skipped_tensors": len(skipped_keys),
        "source_keypoints": list(src_kps),
        "matched_keypoints": matched_kps,
    }


def _load_sample_rgb(sample: PoseSample) -> np.ndarray:
    if sample.image_rgb is not None:
        return sample.image_rgb
    if sample.image_path is not None:
        bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Unable to read image: {sample.image_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    raise ValueError("PoseSample missing both image_rgb and image_path.")


def build_memory_replay_samples(
    samples: Sequence[PoseSample],
    *,
    init_weights: str | Path,
    target_schema: PoseSchema,
    device: str = "auto",
    replay_threshold: float = 0.65,
    batch_size: int = 8,
    match_max_dist_px: Optional[float] = None,
) -> Tuple[List[PoseSample], Dict[str, Any]]:
    """Augment partial-vocabulary samples with frozen zero-shot memory-replay targets.

    Implements SuperAnimal memory-replay fine-tuning (Ye et al., 2024):
    - Runs frozen zero-shot inference of ``init_weights`` once over ``samples``.
    - Preserves ground truth unconditionally on all defined target keypoints
      (``defined_mask[k] == 1``).
    - For undefined superset keypoints (``defined_mask[k] == 0``), fills in the frozen
      zero-shot prediction whenever every matched instance exceeds ``replay_threshold``,
      enabling continual adaptation without catastrophic forgetting.
    """
    from annolid.pose.predictor import FastPosePredictor

    ckpt = Path(init_weights).expanduser().resolve()
    backend = "onnx" if ckpt.suffix.lower() == ".onnx" else "torch"
    predictor = FastPosePredictor(
        ckpt,
        backend=backend,
        device=device,
        score_threshold=0.0,
        center_threshold=0.25,
        kp_threshold=0.05,
    )

    tgt_kps = list(target_schema.keypoints)
    k_tgt = len(tgt_kps)
    pred_kp_set = set(predictor.keypoint_names)

    # Identify which samples actually have undefined superset keypoints to replay.
    need_indices: List[int] = []
    for idx, s in enumerate(samples):
        if s.is_negative or int(s.keypoints_xyv.shape[0]) == 0:
            continue
        dm = s.defined_mask
        if dm is not None and bool(np.any(dm[:k_tgt] <= 0.5)):
            need_indices.append(idx)

    if not need_indices:
        return list(samples), {
            "frames_checked": 0,
            "frames_replayed": 0,
            "keypoint_slots_replayed": 0,
            "replay_threshold": float(replay_threshold),
        }

    rgbs = [_load_sample_rgb(samples[i]) for i in need_indices]
    preds_by_need: List[List[PoseInstance]] = []
    bs = max(1, int(batch_size))
    for start in range(0, len(rgbs), bs):
        preds_by_need.extend(predictor.predict_batch_rgb(rgbs[start : start + bs]))

    need_map = {idx: insts for idx, insts in zip(need_indices, preds_by_need)}
    out_samples: List[PoseSample] = []
    frames_replayed = 0
    slots_replayed = 0

    for idx, s in enumerate(samples):
        if idx not in need_map:
            out_samples.append(s)
            continue

        pred_insts = need_map[idx]
        if not pred_insts:
            out_samples.append(s)
            continue

        n_gt = int(s.keypoints_xyv.shape[0])
        dm = (
            np.asarray(s.defined_mask, dtype=np.float32).copy()
            if s.defined_mask is not None
            else np.ones((k_tgt,), dtype=np.float32)
        )
        new_kps = s.keypoints_xyv.astype(np.float32, copy=True)

        # Match GT instances to zero-shot predictions on shared DEFINED keypoints.
        defined_idx = [
            ki for ki in range(k_tgt) if dm[ki] > 0.5 and tgt_kps[ki] in pred_kp_set
        ]
        if n_gt == 1 and len(pred_insts) == 1:
            gt_to_pred = {0: 0}
        else:
            cost: List[List[Optional[float]]] = [
                [None] * len(pred_insts) for _ in range(n_gt)
            ]
            for gi in range(n_gt):
                for pi, p_inst in enumerate(pred_insts):
                    ds: List[float] = []
                    for ki in defined_idx:
                        if new_kps[gi, ki, 2] <= 0:
                            continue
                        pt = p_inst.keypoints.get(tgt_kps[ki])
                        if pt is not None and pt.is_valid:
                            ds.append(
                                math.hypot(
                                    float(new_kps[gi, ki, 0]) - float(pt.x),
                                    float(new_kps[gi, ki, 1]) - float(pt.y),
                                )
                            )
                    if ds:
                        mean_d = float(sum(ds) / len(ds))
                        if match_max_dist_px is None or mean_d <= float(
                            match_max_dist_px
                        ):
                            cost[gi][pi] = mean_d
            gt_to_pred = {gi: pi for gi, pi in solve_linear_assignment(cost)}

        # Require every GT instance in the frame to have a matched prediction so we
        # never introduce false-negative penalties on un-matched instances.
        if len(gt_to_pred) < n_gt:
            out_samples.append(s)
            continue

        replayed_any = False
        for ki in range(k_tgt):
            if dm[ki] > 0.5:
                continue
            kp_name = tgt_kps[ki]
            if kp_name not in pred_kp_set:
                continue
            pts_for_k: List[Tuple[int, float, float]] = []
            all_confident = True
            for gi in range(n_gt):
                p_inst = pred_insts[gt_to_pred[gi]]
                pt = p_inst.keypoints.get(kp_name)
                sc = (
                    float(pt.score)
                    if (pt is not None and pt.score is not None)
                    else 0.0
                )
                if pt is None or not pt.is_valid or sc < float(replay_threshold):
                    all_confident = False
                    break
                pts_for_k.append((gi, float(pt.x), float(pt.y)))
            if all_confident and len(pts_for_k) == n_gt:
                for gi, px, py in pts_for_k:
                    new_kps[gi, ki, 0] = px
                    new_kps[gi, ki, 1] = py
                    new_kps[gi, ki, 2] = 2.0
                dm[ki] = 1.0
                replayed_any = True
                slots_replayed += 1

        if replayed_any:
            frames_replayed += 1
        out_samples.append(
            PoseSample(
                image_path=s.image_path,
                frame_index=s.frame_index,
                keypoints_xyv=new_kps,
                is_negative=s.is_negative,
                source_group=s.source_group,
                image_rgb=s.image_rgb,
                instance_names=s.instance_names,
                metadata=dict(s.metadata),
                defined_mask=dm,
            )
        )

    return out_samples, {
        "frames_checked": len(need_indices),
        "frames_replayed": int(frames_replayed),
        "keypoint_slots_replayed": int(slots_replayed),
        "replay_threshold": float(replay_threshold),
    }


def _freeze_batchnorm_stats(module: nn.Module) -> None:
    """Keep BatchNorm running mean/variance fixed during low-data or video adaptation."""
    for sub in module.modules():
        if isinstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            sub.eval()


def adapt_fastpose_to_video(
    weights_path: str | Path,
    video_or_frames: str | Path | Sequence[np.ndarray],
    output_dir: str | Path,
    *,
    conf_threshold: float = 0.50,
    center_threshold: Optional[float] = None,
    kp_threshold: Optional[float] = None,
    epochs: int = 4,
    max_steps: int = 1000,
    batch_size: int = 4,
    lr: float = 5.0e-5,
    anchor_weight: float = 0.05,
    center_keypoint_indices: Optional[Sequence[int]] = None,
    max_frames: Optional[int] = None,
    frame_stride: int = 1,
    device: str = "auto",
    flip_tta: bool = False,
    calibrate_scale: bool = False,
    spatial_pyramid_scales: Optional[Sequence[float]] = None,
    export_onnx: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unsupervised test-time video adaptation for Annolid FastPose (SuperAnimal Methods).

    Runs frozen zero-shot inference (optionally with one-shot scale auto-calibration
    and/or Flip-TTA self-distillation) on unlabeled video frames to generate fixed
    pseudo-GT labels, masks out low-confidence keypoints (< ``conf_threshold``) via
    keypoint gradient masking, aligns center-target construction with the pretrained
    model's ``center_keypoint_indices``, freezes BatchNorm running statistics, and runs
    brief L2-SP-anchored AdamW adaptation.
    """
    from annolid.pose.predictor import FastPosePredictor
    from annolid.pose.trainer import (
        _atomic_torch_save,
        resolve_torch_device,
        sync_torch_device,
    )

    t0 = time.perf_counter()
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    ckpt = Path(weights_path).expanduser().resolve()
    if ckpt.suffix.lower() != ".pt":
        raise ValueError(
            "adapt_fastpose_to_video requires a trainable PyTorch .pt FastPose checkpoint."
        )
    payload = safe_torch_load(ckpt, map_location="cpu")
    if (
        not isinstance(payload, dict)
        or "config" not in payload
        or "model_state" not in payload
    ):
        raise ValueError(f"Invalid FastPose checkpoint: {ckpt}")

    model_cfg = FastPoseConfig.from_dict(payload["config"])
    raw_schema = payload.get("schema")
    schema = (
        PoseSchema.from_dict(raw_schema)
        if isinstance(raw_schema, dict) and raw_schema.get("keypoints")
        else PoseSchema(version="1.0", keypoints=list(model_cfg.keypoint_names))
    )

    # Resolve center_keypoint_indices to stay bit-consistent with pretrained center targets
    # (critical on panoptic skeletons where long tails otherwise shift target centers).
    resolved_center_idx: Optional[Tuple[int, ...]] = None
    if center_keypoint_indices is not None:
        resolved_center_idx = tuple(int(i) for i in center_keypoint_indices)
    else:
        raw_tc = payload.get("train_config")
        if isinstance(raw_tc, dict) and raw_tc.get("center_keypoint_indices"):
            resolved_center_idx = tuple(
                int(i) for i in raw_tc["center_keypoint_indices"]
            )
        elif tuple(model_cfg.keypoint_names) == TOPVIEW_MOUSE_27_KEYPOINTS:
            resolved_center_idx = TOPVIEW_MOUSE_CORE_CENTER_INDICES

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Gather unlabeled RGB frames.
    frames_rgb: List[np.ndarray] = []
    if isinstance(video_or_frames, (str, Path)):
        vpath = Path(video_or_frames).expanduser().resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Video file not found: {vpath}")
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {vpath}")
        stride = max(1, int(frame_stride))
        idx = 0
        try:
            while True:
                if max_frames is not None and len(frames_rgb) >= int(max_frames):
                    break
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                if idx % stride == 0:
                    frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                idx += 1
        finally:
            cap.release()
    else:
        stride = max(1, int(frame_stride))
        for idx, rgb in enumerate(video_or_frames):
            if idx % stride != 0:
                continue
            if max_frames is not None and len(frames_rgb) >= int(max_frames):
                break
            frames_rgb.append(np.asarray(rgb, dtype=np.uint8))

    if not frames_rgb:
        raise ValueError("No frames available for unsupervised video adaptation.")

    # 2. Extract frozen zero-shot pseudo-labels (optionally scale-calibrated / Flip-TTA teacher).
    eff_center_th = (
        float(center_threshold)
        if center_threshold is not None
        else min(0.45, max(0.0, float(conf_threshold)))
    )
    eff_kp_th = (
        float(kp_threshold)
        if kp_threshold is not None
        else min(0.10, max(0.0, float(conf_threshold)))
    )
    predictor = FastPosePredictor(
        ckpt,
        backend="torch",
        device=device,
        flip_tta=bool(flip_tta),
        spatial_pyramid_scales=spatial_pyramid_scales,
        score_threshold=0.0,
        center_threshold=eff_center_th,
        kp_threshold=eff_kp_th,
    )
    calibrated_scale = 1.0
    if bool(calibrate_scale) and not spatial_pyramid_scales:
        cal_step = max(1, len(frames_rgb) // 16)
        cal_imgs = frames_rgb[::cal_step][:16]
        cal_info = predictor.calibrate_optimal_scale(
            cal_imgs, scales=(0.75, 1.0, 1.25), lock_scale=True
        )
        calibrated_scale = float(cal_info.get("best_scale", 1.0))

    pseudo_preds: List[List[PoseInstance]] = []
    infer_bs = max(1, int(batch_size))
    for start in range(0, len(frames_rgb), infer_bs):
        pseudo_preds.extend(
            predictor.predict_batch_rgb(frames_rgb[start : start + infer_bs])
        )

    kp_names = list(model_cfg.keypoint_names)
    k_cnt = len(kp_names)
    adapt_samples: List[PoseSample] = []
    defined_fracs: List[float] = []

    for fi, (rgb, insts) in enumerate(zip(frames_rgb, pseudo_preds)):
        if not insts:
            continue
        if model_cfg.mode == "single":
            insts = insts[:1]
        arr = np.zeros((len(insts), k_cnt, 3), dtype=np.float32)
        def_m = np.zeros((k_cnt,), dtype=np.float32)
        for ki, kp_n in enumerate(kp_names):
            all_ok = True
            pts_k: List[Tuple[int, float, float]] = []
            for ii, inst in enumerate(insts):
                pt = inst.keypoints.get(kp_n)
                sc = (
                    float(pt.score)
                    if (pt is not None and pt.score is not None)
                    else 0.0
                )
                if pt is None or not pt.is_valid or sc < float(conf_threshold):
                    all_ok = False
                    break
                pts_k.append((ii, float(pt.x), float(pt.y)))
            if all_ok and len(pts_k) == len(insts):
                def_m[ki] = 1.0
                for ii, px, py in pts_k:
                    arr[ii, ki, 0] = px
                    arr[ii, ki, 1] = py
                    arr[ii, ki, 2] = 2.0
        n_def = int(def_m.sum())
        if n_def < 2:
            continue
        defined_fracs.append(float(n_def) / float(max(1, k_cnt)))
        adapt_samples.append(
            PoseSample(
                image_path=None,
                frame_index=fi,
                keypoints_xyv=arr,
                is_negative=False,
                source_group="video_adapt",
                image_rgb=rgb,
                defined_mask=def_m,
            )
        )

    if not adapt_samples:
        raise ValueError(
            f"No video frames produced >=2 keypoints above conf_threshold={conf_threshold}."
        )

    # 3. Load trainable weights & adapt with frozen BatchNorm stats + L2-SP anchor + grad masking.
    torch_dev = resolve_torch_device(device)
    model = FastPoseNet(model_cfg).to(torch_dev)
    model.load_state_dict(payload["model_state"])
    anchor_lam = max(0.0, float(anchor_weight))
    anchor_params: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    if anchor_lam > 0.0:
        for p in model.parameters():
            if p.requires_grad:
                anchor_params.append((p, p.detach().clone()))

    light_aug = PoseAugmentConfig(
        enabled=True,
        auto_orient=False,
        rotation_deg=15.0,
        scale_range=(0.92, 1.08),
        translate_frac=0.05,
        hflip_prob=0.5 if model_cfg.symmetry_pairs else 0.0,
        vflip_prob=0.0,
        brightness_jitter=0.12,
        contrast_jitter=0.12,
        gamma_jitter=0.12,
        noise_std=3.0,
        blur_prob=0.05,
        cutout_prob=0.0,
    )
    tr_cfg = (
        payload.get("train_config")
        if isinstance(payload.get("train_config"), dict)
        else {}
    )
    unbiased_gaussian = bool(
        tr_cfg.get("unbiased_gaussian", model_cfg.subpixel_mode == "dark")
    )
    center_mode = str(tr_cfg.get("center_mode") or "bbox")
    kp_offset_max = float(tr_cfg.get("kp_offset_max", model_cfg.kp_offset_max))
    ds = FastPoseTorchDataset(
        adapt_samples,
        mode=model_cfg.mode,
        num_keypoints=k_cnt,
        input_hw=model_cfg.input_size,
        stride=model_cfg.stride,
        kp_stride=model_cfg.kp_stride,
        symmetry_pairs=model_cfg.symmetry_pairs,
        augment=light_aug,
        cache_images=True,
        seed=int(seed),
        center_keypoint_indices=resolved_center_idx,
        preprocess_mode=model_cfg.preprocess_mode,
        unbiased_gaussian=unbiased_gaussian,
        center_mode=center_mode,
        kp_offset_max=kp_offset_max,
    )
    loader = DataLoader(
        ds,
        batch_size=max(1, min(int(batch_size), len(ds))),
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    criterion = FastPoseLoss(
        mode=model_cfg.mode,
        skeleton_edges=model_cfg.skeleton_edges,
        input_hw=model_cfg.input_size,
        stride=model_cfg.stride,
        scale_normalized_loss=bool(
            tr_cfg.get("scale_normalized_loss", model_cfg.predict_scale)
        ),
        scale_weight=float(
            tr_cfg.get("scale_weight", 0.25 if model_cfg.predict_scale else 0.0)
        ),
        oks_weight=float(tr_cfg.get("oks_weight", 0.0)),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)

    steps_run = 0
    loss_hist: List[float] = []
    for ep in range(1, max(1, int(epochs)) + 1):
        if steps_run >= int(max_steps):
            break
        ds.set_epoch(ep)
        model.train()
        _freeze_batchnorm_stats(model)
        for batch in loader:
            if steps_run >= int(max_steps):
                break
            imgs = batch["image"].to(torch_dev, non_blocking=False)
            targets = {
                k: v.to(torch_dev, non_blocking=False)
                for k, v in batch["targets"].items()
            }
            optimizer.zero_grad(set_to_none=True)
            outputs = model(imgs)
            loss, _ = criterion(outputs, targets)
            if anchor_lam > 0.0 and anchor_params:
                reg = torch.zeros((), device=torch_dev, dtype=loss.dtype)
                for p, p0 in anchor_params:
                    reg = reg + (p - p0).pow(2).sum()
                loss = loss + 0.5 * anchor_lam * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            steps_run += 1
            loss_hist.append(float(loss.detach().item()))

    adapted_ckpt = out_dir / "adapted.pt"
    schema_path = out_dir / "pose_schema.json"
    schema.save(schema_path)
    adapted_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    preserved_tc = (
        dict(payload["train_config"])
        if isinstance(payload.get("train_config"), dict)
        else {}
    )
    if resolved_center_idx is not None:
        preserved_tc["center_keypoint_indices"] = list(resolved_center_idx)
    _atomic_torch_save(
        {
            "format": "annolid_fastpose_v1",
            "config": model_cfg.to_dict(),
            "schema": schema.to_dict(),
            "train_config": preserved_tc,
            "adapted_from": str(ckpt),
            "video_adaptation": {
                "conf_threshold": float(conf_threshold),
                "center_threshold": float(eff_center_th),
                "epochs": int(epochs),
                "steps_run": int(steps_run),
                "lr": float(lr),
                "anchor_weight": float(anchor_lam),
                "calibrated_teacher_scale": float(calibrated_scale),
                "flip_tta_teacher": bool(flip_tta),
                "center_keypoint_indices": (
                    list(resolved_center_idx)
                    if resolved_center_idx is not None
                    else None
                ),
                "frames_used": len(adapt_samples),
            },
            "model_state": adapted_state,
        },
        adapted_ckpt,
    )

    onnx_path: Optional[Path] = None
    if export_onnx:
        try:
            from annolid.pose.export import export_fastpose_onnx

            onnx_path = export_fastpose_onnx(adapted_ckpt, out_dir / "adapted.onnx")
        except Exception:
            onnx_path = None

    sync_torch_device(torch_dev)
    elapsed = time.perf_counter() - t0
    summary = {
        "source_checkpoint": str(ckpt),
        "adapted_checkpoint": str(adapted_ckpt),
        "onnx_path": str(onnx_path) if onnx_path is not None else None,
        "frames_total": len(frames_rgb),
        "frames_used": len(adapt_samples),
        "steps_run": int(steps_run),
        "calibrated_teacher_scale": float(calibrated_scale),
        "anchor_weight": float(anchor_lam),
        "center_keypoint_indices": (
            list(resolved_center_idx) if resolved_center_idx is not None else None
        ),
        "mean_pseudo_defined_frac": round(float(np.mean(defined_fracs)), 4),
        "initial_loss": round(float(loss_hist[0]), 6) if loss_hist else None,
        "final_loss": round(float(loss_hist[-1]), 6) if loss_hist else None,
        "adapt_seconds": round(float(elapsed), 3),
    }
    atomic_write_json(out_dir / "adapt_summary.json", summary, indent=2)
    return summary
