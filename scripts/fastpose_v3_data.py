#!/usr/bin/env python3
"""Leak-free dataset loaders, MD5 deduplication, and cluster-statistical evaluation
for the Annolid FastPose v3 publication benchmark suite.

Guarantees enforced programmatically:
1. Exact grayscale pixel MD5 deduplication of ``TopViewMouse5K_20240913`` (eliminating
   internal and train/test duplicate images in ``Chan Lab BlackMice``).
2. Strict 10-lab panoptic split holding out THREE complete TVM5K labs
   (``openfield-Pranav-2018-08-20``, ``TriMouse``, ``Golden Lab WhiteMice``) plus
   external ``Caltech MARS`` (4th unseen lab), with internal validation carved strictly
   from the 10 training labs (zero ``test.json`` leakage into checkpoint selection).
3. Official 8-video ``maDLC Tri-Mouse`` Leave-Videos-Out (LVO) splits (zero same-video
   frame leakage) with clean 12-keypoint human annotations.
4. Dual-metric pose evaluation (strict ``sigma=0.05``, ``sigma=0.10`` kp-area & GT-bbox
   COCO OKS, ``PCK@0.20L`` unconditional + matched, RMSE/p50/p95/p99, Recall, L/R swaps,
   coat-color Black vs. White stratification, close-contact stratification, and
   visually verified 32-frame MARS implant stratification).
5. Cluster-matched 2,000-resample bootstrap 95% CIs, paired cluster sign-flip &
   Wilcoxon tests, and family-wise Holm-Bonferroni p-value adjustment.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.domain.pose_metrics import oks_from_squared_error
from annolid.pose.dataset import PoseSample
from annolid.pose.panoptic import (
    TOPVIEW_MOUSE_27_KEYPOINTS,
    TOPVIEW_MOUSE_CORE_CENTER_INDICES,
    load_panoptic_coco_samples,
)
from annolid.postprocessing.pose_evaluation import evaluate_pose_predictions
from annolid.services.vlm_benchmark_kit import (
    compute_cluster_bootstrap_ci,
    holm_bonferroni_adjust,
    paired_cluster_bootstrap_delta,
)
from annolid.utils.assignment import solve_linear_assignment
from annolid.utils.atomic_io import atomic_write_text

# Held-out OOD labs from TopViewMouse-5K V2 (all 3 completely excluded from 10-lab pretraining):
OOD_OPENFIELD = "openfield-Pranav-2018-08-20"
OOD_TRIMOUSE = "TriMouse"
OOD_WHITE_MICE = "Golden Lab WhiteMice"
OOD_TVM5K_LABS: Tuple[str, ...] = (OOD_OPENFIELD, OOD_TRIMOUSE, OOD_WHITE_MICE)

OPENFIELD_KPS: Tuple[str, ...] = ("nose", "left_ear", "right_ear", "tail_base")
WHITE_MICE_KPS: Tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "mouse_center",
    "tail_base",
    "left_midside",
    "right_midside",
    "tail_end",
)
OFT_13_KPS: Tuple[str, ...] = (
    "nose",
    "head_midpoint",
    "neck",
    "left_ear",
    "right_ear",
    "mouse_center",
    "left_midside",
    "right_midside",
    "left_hip",
    "right_hip",
    "tail_base",
    "tail3",
    "tail_end",
)
OFT_13_EDGES: Tuple[Tuple[str, str], ...] = (
    ("nose", "head_midpoint"),
    ("head_midpoint", "neck"),
    ("head_midpoint", "left_ear"),
    ("head_midpoint", "right_ear"),
    ("neck", "mouse_center"),
    ("mouse_center", "left_midside"),
    ("mouse_center", "right_midside"),
    ("mouse_center", "left_hip"),
    ("mouse_center", "right_hip"),
    ("mouse_center", "tail_base"),
    ("left_hip", "tail_base"),
    ("right_hip", "tail_base"),
    ("tail_base", "tail3"),
    ("tail3", "tail_end"),
)
OFT_13_SYMS: Tuple[Tuple[str, str], ...] = (
    ("left_ear", "right_ear"),
    ("left_midside", "right_midside"),
    ("left_hip", "right_hip"),
)

# Official maDLC Tri-Mouse 12-KP canonical mapping (to TVM5K panoptic names):
MADLC_TRIMOUSE_RAW_TO_CANON: Tuple[Tuple[str, str], ...] = (
    ("snout", "nose"),
    ("leftear", "left_ear"),
    ("rightear", "right_ear"),
    ("shoulder", "neck"),
    ("spine1", "mid_back"),
    ("spine2", "mouse_center"),
    ("spine3", "mid_backend"),
    ("spine4", "mid_backend2"),
    ("tailbase", "tail_base"),
    ("tail1", "tail1"),
    ("tail2", "tail2"),
    ("tailend", "tail_end"),
)
MADLC_TRIMOUSE_KPS: Tuple[str, ...] = tuple(c for _, c in MADLC_TRIMOUSE_RAW_TO_CANON)
MADLC_TRIMOUSE_EDGES: Tuple[Tuple[str, str], ...] = (
    ("nose", "left_ear"),
    ("nose", "right_ear"),
    ("nose", "neck"),
    ("neck", "mid_back"),
    ("mid_back", "mouse_center"),
    ("mouse_center", "mid_backend"),
    ("mid_backend", "mid_backend2"),
    ("mid_backend2", "tail_base"),
    ("tail_base", "tail1"),
    ("tail1", "tail2"),
    ("tail2", "tail_end"),
)
MADLC_TRIMOUSE_SYMS: Tuple[Tuple[str, str], ...] = (("left_ear", "right_ear"),)
MADLC_TRIMOUSE_TEST_VIDEOS: Tuple[str, ...] = (
    "videocompressed11short",  # 39 frames (dense social interactions)
    "videocompressed06short",  # 11 frames (dense clip)
    "videocompressed4",  # 9 frames
)  # 59 frames / 177 mice strictly held-out videos; 5 remaining videos = 53 frames / 159 mice

MARS_KPS: Tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "left_hip",
    "right_hip",
    "tail_base",
)
MARS_EDGES: Tuple[Tuple[str, str], ...] = (
    ("nose", "left_ear"),
    ("nose", "right_ear"),
    ("nose", "neck"),
    ("left_ear", "neck"),
    ("right_ear", "neck"),
    ("neck", "left_hip"),
    ("neck", "right_hip"),
    ("neck", "tail_base"),
    ("left_hip", "tail_base"),
    ("right_hip", "tail_base"),
)
MARS_SYMS: Tuple[Tuple[str, str], ...] = (
    ("left_ear", "right_ear"),
    ("left_hip", "right_hip"),
)


def save_json_clean(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path, json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )


def _compute_md5_map(
    samples: Sequence[PoseSample],
    cache_path: Optional[Path] = None,
) -> Dict[str, str]:
    """Compute (and disk-cache) exact grayscale pixel MD5 for each sample image_path."""
    cached: Dict[str, str] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    missing: List[Path] = []
    for s in samples:
        if s.image_path is not None:
            k = s.image_path.name
            if k not in cached:
                missing.append(s.image_path)

    if missing:
        uniq_missing = list({p.name: p for p in missing}.values())

        def _hash_one(p: Path) -> Tuple[str, str]:
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(f"Cannot read image for MD5: {p}")
            return p.name, hashlib.md5(gray.tobytes()).hexdigest()

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for name, h in ex.map(_hash_one, uniq_missing):
                cached[name] = h
        if cache_path is not None:
            save_json_clean(cache_path, cached)
    return cached


def _reindex_sample(sample: PoseSample, new_frame_index: int) -> PoseSample:
    return PoseSample(
        image_path=sample.image_path,
        frame_index=int(new_frame_index),
        keypoints_xyv=sample.keypoints_xyv,
        is_negative=sample.is_negative,
        source_group=sample.source_group,
        image_rgb=sample.image_rgb,
        instance_names=sample.instance_names,
        metadata=dict(sample.metadata),
        defined_mask=sample.defined_mask,
    )


def _samples_to_pose_dataset(
    samples: Sequence[PoseSample],
    schema: PoseSchema,
    *,
    source_format: str = "fastpose_v3",
) -> PoseDataset:
    kp_names = list(schema.keypoints)
    frames: List[PoseFrame] = []
    max_inst = 1
    for s in samples:
        insts: List[PoseInstance] = []
        n_i = int(s.keypoints_xyv.shape[0]) if not s.is_negative else 0
        max_inst = max(max_inst, n_i)
        dm = s.defined_mask
        for ii in range(n_i):
            kdict: Dict[str, PosePoint] = {}
            for ki, kname in enumerate(kp_names):
                if dm is not None and float(dm[ki]) <= 0.5:
                    continue
                x, y, v = s.keypoints_xyv[ii, ki]
                if (
                    float(v) > 0.0
                    and math.isfinite(float(x))
                    and math.isfinite(float(y))
                ):
                    kdict[kname] = PosePoint(
                        x=float(x),
                        y=float(y),
                        visibility=int(KeypointVisibility.VISIBLE),
                        score=1.0,
                    )
            if kdict:
                iname = (
                    s.instance_names[ii]
                    if ii < len(s.instance_names)
                    else f"mouse_{ii + 1}"
                )
                insts.append(
                    PoseInstance(
                        instance_name=str(iname),
                        keypoints=kdict,
                        track_id=ii + 1,
                        score=1.0,
                        is_predicted=False,
                    )
                )
        iw = int(s.metadata.get("image_width", 0) or 0)
        ih = int(s.metadata.get("image_height", 0) or 0)
        if (iw == 0 or ih == 0) and s.image_rgb is not None:
            ih, iw = int(s.image_rgb.shape[0]), int(s.image_rgb.shape[1])
        frames.append(
            PoseFrame(
                frame_index=int(s.frame_index),
                instances=insts,
                image_path=s.image_path.name if s.image_path is not None else "",
                image_width=iw,
                image_height=ih,
                video_name=str(s.source_group or ""),
                source_image_path=str(s.image_path)
                if s.image_path is not None
                else None,
            )
        )
    return PoseDataset(
        frames=frames,
        keypoints=kp_names,
        edges=list(schema.base_edges()),
        symmetry_pairs=list(schema.symmetry_pairs),
        multi_animal=(max_inst > 1),
        source_format=source_format,
    )


def _extract_bbox_areas_from_coco(coco_json: Path) -> Dict[int, List[float]]:
    raw = json.loads(coco_json.read_text(encoding="utf-8"))
    by_img: Dict[int, List[float]] = {}
    for ann in raw.get("annotations", []):
        img_id = int(ann["image_id"])
        area = float(ann.get("area", 0.0) or 0.0)
        if area <= 1.0:
            bbox = ann.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                area = max(1.0, float(bbox[2]) * float(bbox[3]))
        by_img.setdefault(img_id, []).append(area)
    return by_img


def load_deduplicated_tvm5k_10lab_suite(
    tvm_root: Path,
    *,
    val_fraction: float = 0.05,
    seed: int = 42,
    md5_cache_path: Optional[Path] = Path(
        "output/fastpose_v3_suite/tvm5k_md5_cache.json"
    ),
) -> Dict[str, Any]:
    """Load MD5-deduplicated TopViewMouse-5K V2 split into 10 train labs + 3 held-out OOD labs.

    Also isolates real empty negative frames (``MausHaus`` + ``BM``) cleanly and
    carves an internal validation set strictly from the 10 training labs so ``iid_test``
    is 100% untouched during training and checkpoint selection.
    """
    tr_json = tvm_root / "annotations" / "train.json"
    te_json = tvm_root / "annotations" / "test.json"
    img_dir = tvm_root / "images"

    all_tr_raw, pan_schema, _ = load_panoptic_coco_samples(
        tr_json, img_dir, include_negative_frames=True
    )
    all_te_raw, _, _ = load_panoptic_coco_samples(
        te_json, img_dir, include_negative_frames=True
    )
    tr_areas = _extract_bbox_areas_from_coco(tr_json)
    te_areas = _extract_bbox_areas_from_coco(te_json)
    md5_map = _compute_md5_map(all_tr_raw + all_te_raw, cache_path=md5_cache_path)

    def _s_md5(s: PoseSample) -> str:
        return (
            md5_map[s.image_path.name]
            if s.image_path is not None
            else f"noimg_{s.frame_index}"
        )

    # Exact grayscale pixel MD5 deduplication across train & test.
    test_md5s: set[str] = set()
    te_dedup: List[PoseSample] = []
    te_internal_dups = 0
    for s in all_te_raw:
        h = _s_md5(s)
        if h in test_md5s:
            te_internal_dups += 1
            continue
        test_md5s.add(h)
        te_dedup.append(s)

    seen_tr_md5: set[str] = set()
    tr_dedup: List[PoseSample] = []
    tr_internal_dups = 0
    tr_test_overlap_dups = 0
    for s in all_tr_raw:
        h = _s_md5(s)
        if h in test_md5s:
            tr_test_overlap_dups += 1
            continue
        if h in seen_tr_md5:
            tr_internal_dups += 1
            continue
        seen_tr_md5.add(h)
        tr_dedup.append(s)

    # Partition into 10 in-distribution labs vs 3 held-out OOD labs.
    ten_tr_pool: List[PoseSample] = []
    ten_iid_test: List[PoseSample] = []
    neg_tr_pool: List[PoseSample] = []
    neg_te_pool: List[PoseSample] = []
    ood_openfield_tr: List[PoseSample] = []
    ood_openfield_te: List[PoseSample] = []
    ood_whitemice_all: List[PoseSample] = []
    whitemice_areas: Dict[int, List[float]] = {}
    oft_13kp_all: List[PoseSample] = []
    oft_areas: Dict[int, List[float]] = {}

    for s in tr_dedup:
        grp = str(s.source_group)
        if s.is_negative:
            if grp not in OOD_TVM5K_LABS:
                neg_tr_pool.append(s)
            continue
        if grp == OOD_OPENFIELD:
            ood_openfield_tr.append(s)
        elif grp == OOD_WHITE_MICE:
            new_fi = len(ood_whitemice_all) + 1
            ood_whitemice_all.append(_reindex_sample(s, new_fi))
            if int(s.frame_index) in tr_areas:
                whitemice_areas[new_fi] = tr_areas[int(s.frame_index)]
        elif grp == OOD_TRIMOUSE:
            continue
        else:
            ten_tr_pool.append(s)
            if grp == "OFT":
                new_fi = len(oft_13kp_all) + 1
                oft_13kp_all.append(_reindex_sample(s, new_fi))
                if int(s.frame_index) in tr_areas:
                    oft_areas[new_fi] = tr_areas[int(s.frame_index)]

    for s in te_dedup:
        grp = str(s.source_group)
        if s.is_negative:
            if grp not in OOD_TVM5K_LABS:
                neg_te_pool.append(s)
            continue
        if grp == OOD_OPENFIELD:
            ood_openfield_te.append(s)
        elif grp == OOD_WHITE_MICE:
            new_fi = len(ood_whitemice_all) + 1
            ood_whitemice_all.append(_reindex_sample(s, new_fi))
            if int(s.frame_index) in te_areas:
                whitemice_areas[new_fi] = te_areas[int(s.frame_index)]
        elif grp == OOD_TRIMOUSE:
            continue
        else:
            ten_iid_test.append(s)
            if grp == "OFT":
                new_fi = len(oft_13kp_all) + 1
                oft_13kp_all.append(_reindex_sample(s, new_fi))
                if int(s.frame_index) in te_areas:
                    oft_areas[new_fi] = te_areas[int(s.frame_index)]

    # Hold out 50 strictly unseen real empty arena frames (all test.json negatives + stratified train.json negatives)
    rng = np.random.default_rng(int(seed))
    neg_idx = np.arange(len(neg_tr_pool))
    rng.shuffle(neg_idx)
    n_extra_neg_te = max(0, 50 - len(neg_te_pool))
    neg_heldout_idx = set(neg_idx[:n_extra_neg_te].tolist())
    real_empty_neg_heldout: List[PoseSample] = [
        _reindex_sample(s, i + 1) for i, s in enumerate(neg_te_pool)
    ]
    for ii, s in enumerate(neg_tr_pool):
        if ii in neg_heldout_idx:
            real_empty_neg_heldout.append(
                _reindex_sample(s, len(real_empty_neg_heldout) + 1)
            )
        else:
            ten_tr_pool.append(s)

    # Carve internal validation split stratified by source_group strictly from ten_tr_pool.
    by_grp: Dict[str, List[PoseSample]] = {}
    for s in ten_tr_pool:
        by_grp.setdefault(str(s.source_group), []).append(s)
    pan_train: List[PoseSample] = []
    pan_val: List[PoseSample] = []
    for grp, items in sorted(by_grp.items()):
        idx = np.arange(len(items))
        rng.shuffle(idx)
        n_val = max(2, int(round(len(items) * float(val_fraction))))
        val_set = set(idx[:n_val].tolist())
        for ii, item in enumerate(items):
            if ii in val_set:
                pan_val.append(item)
            else:
                pan_train.append(item)

    # Verify zero MD5 overlap across all partitions (train, val, IID test, held-out negatives, and OOD labs).
    h_tr = {_s_md5(s) for s in pan_train}
    h_va = {_s_md5(s) for s in pan_val}
    h_te = {_s_md5(s) for s in ten_iid_test}
    h_neg = {_s_md5(s) for s in real_empty_neg_heldout}
    h_ood = {
        _s_md5(s) for s in (ood_openfield_tr + ood_openfield_te + ood_whitemice_all)
    }
    assert len(h_tr & h_te) == 0, "Train/Test MD5 leakage detected!"
    assert len(h_va & h_te) == 0, "Val/Test MD5 leakage detected!"
    assert len(h_tr & h_va) == 0, "Train/Val MD5 leakage detected!"
    assert len(h_tr & h_neg) == 0, "Train/Heldout-Neg MD5 leakage detected!"
    assert len(h_va & h_neg) == 0, "Val/Heldout-Neg MD5 leakage detected!"
    assert len(h_te & h_neg) == 0, "IID-Test/Heldout-Neg MD5 leakage detected!"
    assert len((h_tr | h_va | h_te) & h_ood) == 0, "In-dist/OOD MD5 leakage detected!"

    return {
        "schema": pan_schema,
        "core_center_indices": TOPVIEW_MOUSE_CORE_CENTER_INDICES,
        "dedup_audit": {
            "raw_train_images": len(all_tr_raw),
            "raw_test_images": len(all_te_raw),
            "train_internal_duplicates_removed": int(tr_internal_dups),
            "train_test_overlap_duplicates_removed": int(tr_test_overlap_dups),
            "test_internal_duplicates_removed": int(te_internal_dups),
            "zero_md5_leakage_verified": True,
        },
        "panoptic_train": pan_train,
        "panoptic_internal_val": pan_val,
        "panoptic_iid_test": ten_iid_test,
        "panoptic_iid_test_ds": _samples_to_pose_dataset(
            ten_iid_test, pan_schema, source_format="tvm5k_10lab_iid"
        ),
        "panoptic_iid_test_areas": te_areas,
        "ood_openfield_train": ood_openfield_tr,
        "ood_openfield_test": ood_openfield_te,
        "ood_openfield_test_ds": _samples_to_pose_dataset(
            ood_openfield_te, pan_schema, source_format="tvm5k_openfield"
        ),
        "ood_openfield_test_areas": te_areas,
        "ood_whitemice_all": ood_whitemice_all,
        "ood_whitemice_ds": _samples_to_pose_dataset(
            ood_whitemice_all, pan_schema, source_format="tvm5k_whitemice"
        ),
        "ood_whitemice_areas": whitemice_areas,
        "real_empty_neg_samples": real_empty_neg_heldout,
        "oft_13kp_all": oft_13kp_all,
        "oft_13kp_areas": oft_areas,
    }


def load_madlc_trimouse_lvo(
    tri_root: Path,
    *,
    test_videos: Sequence[str] = MADLC_TRIMOUSE_TEST_VIDEOS,
) -> Dict[str, Any]:
    """Load official 8-video maDLC Tri-Mouse dataset with strict Leave-Videos-Out (LVO) splits.

    Returns both 12-KP canonical PoseSamples (for standalone / LVO training) and 27-KP
    panoptic-aligned PoseSamples (for zero-shot & continual replay evaluation).
    """
    labeled_dir = tri_root / "trimice-dlc-2021-06-22" / "labeled-data"
    test_set = set(str(v) for v in test_videos)
    individuals = ("mus1", "mus2", "mus3")
    pan_idx = {k: i for i, k in enumerate(TOPVIEW_MOUSE_27_KEYPOINTS)}

    schema_12 = PoseSchema(
        version="1.0",
        keypoints=list(MADLC_TRIMOUSE_KPS),
        edges=list(MADLC_TRIMOUSE_EDGES),
        symmetry_pairs=list(MADLC_TRIMOUSE_SYMS),
    )
    pan_schema = PoseSchema(
        version="1.0",
        keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
        symmetry_pairs=[("left_ear", "right_ear"), ("left_hip", "right_hip")],
    )

    samples_12_tr: List[PoseSample] = []
    samples_12_te: List[PoseSample] = []
    samples_27_tr: List[PoseSample] = []
    samples_27_te: List[PoseSample] = []
    areas_by_frame: Dict[int, List[float]] = {}
    video_by_frame: Dict[int, str] = {}

    fidx_counter = 0
    video_dirs = sorted(p for p in labeled_dir.iterdir() if p.is_dir())
    for vdir in video_dirs:
        vname = vdir.name
        csv_path = vdir / "CollectedData_dlc.csv"
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path, header=[0, 1, 2, 3], index_col=0)
        # Drop multi-index scorer level cleanly
        cols_map: Dict[Tuple[str, str, str], Any] = {}
        for col in df.columns:
            # col = (scorer, individual, bodypart, coord)
            cols_map[(str(col[1]), str(col[2]), str(col[3]))] = col

        for row_idx in sorted(df.index, key=lambda x: str(x)):
            img_name = Path(str(row_idx)).name
            img_path = vdir / img_name
            if not img_path.is_file():
                continue
            fidx_counter += 1
            fi = fidx_counter
            inst_12_list: List[np.ndarray] = []
            inst_27_list: List[np.ndarray] = []
            inst_names: List[str] = []
            f_areas: List[float] = []

            for ind in individuals:
                k12 = np.zeros((len(MADLC_TRIMOUSE_KPS), 3), dtype=np.float32)
                k27 = np.zeros((len(TOPVIEW_MOUSE_27_KEYPOINTS), 3), dtype=np.float32)
                xs: List[float] = []
                ys: List[float] = []
                for ki, (raw_kp, canon_kp) in enumerate(MADLC_TRIMOUSE_RAW_TO_CANON):
                    cx = cols_map.get((ind, raw_kp, "x"))
                    cy = cols_map.get((ind, raw_kp, "y"))
                    if cx is None or cy is None:
                        continue
                    vx = float(df.loc[row_idx, cx])
                    vy = float(df.loc[row_idx, cy])
                    if math.isfinite(vx) and math.isfinite(vy):
                        k12[ki] = (vx, vy, float(KeypointVisibility.VISIBLE))
                        k27[pan_idx[canon_kp]] = (
                            vx,
                            vy,
                            float(KeypointVisibility.VISIBLE),
                        )
                        xs.append(vx)
                        ys.append(vy)
                if len(xs) >= 2:
                    inst_12_list.append(k12)
                    inst_27_list.append(k27)
                    inst_names.append(ind)
                    bw = max(8.0, max(xs) - min(xs))
                    bh = max(8.0, max(ys) - min(ys))
                    f_areas.append(max(256.0, bw * bh * 1.15))

            if not inst_12_list:
                continue
            arr12 = np.stack(inst_12_list, axis=0)
            arr27 = np.stack(inst_27_list, axis=0)
            dm27 = np.zeros((len(TOPVIEW_MOUSE_27_KEYPOINTS),), dtype=np.float32)
            for _raw_kp, canon_kp in MADLC_TRIMOUSE_RAW_TO_CANON:
                dm27[pan_idx[canon_kp]] = 1.0

            s12 = PoseSample(
                image_path=img_path,
                frame_index=fi,
                keypoints_xyv=arr12,
                is_negative=False,
                source_group=vname,
                instance_names=tuple(inst_names),
                metadata={"video_name": vname, "image_width": 640, "image_height": 480},
            )
            s27 = PoseSample(
                image_path=img_path,
                frame_index=fi,
                keypoints_xyv=arr27,
                is_negative=False,
                source_group=vname,
                instance_names=tuple(inst_names),
                metadata={"video_name": vname, "image_width": 640, "image_height": 480},
                defined_mask=dm27,
            )
            areas_by_frame[fi] = f_areas
            video_by_frame[fi] = vname
            if vname in test_set:
                samples_12_te.append(s12)
                samples_27_te.append(s27)
            else:
                samples_12_tr.append(s12)
                samples_27_tr.append(s27)

    all_27 = samples_27_tr + samples_27_te
    return {
        "schema_12": schema_12,
        "pan_schema": pan_schema,
        "train_12": samples_12_tr,
        "test_12": samples_12_te,
        "test_12_ds": _samples_to_pose_dataset(
            samples_12_te, schema_12, source_format="madlc_trimouse_lvo"
        ),
        "train_27": samples_27_tr,
        "test_27": samples_27_te,
        "test_27_ds": _samples_to_pose_dataset(
            samples_27_te, pan_schema, source_format="madlc_trimouse_lvo_27"
        ),
        "all_27": all_27,
        "all_27_ds": _samples_to_pose_dataset(
            all_27, pan_schema, source_format="madlc_trimouse_all_27"
        ),
        "areas_by_frame": areas_by_frame,
        "video_by_frame": video_by_frame,
    }


def project_pose_dataset(
    dataset: PoseDataset,
    target_kps: Sequence[str],
    *,
    symmetry_pairs: Sequence[Tuple[str, str]] = (),
    keypoint_conversion: Optional[Mapping[str, str]] = None,
) -> PoseDataset:
    out_frames: List[PoseFrame] = []
    for fr in dataset.frames:
        new_insts: List[PoseInstance] = []
        for inst in fr.instances:
            sub_kps: Dict[str, PosePoint] = {}
            for tk in target_kps:
                sk = keypoint_conversion.get(tk, tk) if keypoint_conversion else tk
                pt = inst.keypoints.get(sk)
                if pt is not None and pt.is_valid:
                    sub_kps[tk] = pt
            if sub_kps:
                new_insts.append(
                    PoseInstance(
                        instance_name=inst.instance_name,
                        keypoints=sub_kps,
                        track_id=inst.track_id,
                        score=inst.score,
                        is_predicted=inst.is_predicted,
                    )
                )
        out_frames.append(
            PoseFrame(
                frame_index=fr.frame_index,
                instances=new_insts,
                image_path=fr.image_path,
                image_width=fr.image_width,
                image_height=fr.image_height,
                video_name=fr.video_name,
                source_image_path=fr.source_image_path,
            )
        )
    return PoseDataset(
        frames=out_frames,
        keypoints=list(target_kps),
        edges=[],
        symmetry_pairs=list(symmetry_pairs),
        multi_animal=dataset.multi_animal,
        source_format=dataset.source_format,
    )


def evaluate_comprehensive_pose(
    gt_ds: PoseDataset,
    pred_ds: PoseDataset,
    *,
    eval_keypoints: Sequence[str],
    symmetry_pairs: Sequence[Tuple[str, str]] = (),
    bbox_areas_by_frame: Optional[Mapping[int, Sequence[float]]] = None,
    keypoint_conversion: Optional[Mapping[str, str]] = None,
    cluster_by_frame: Optional[Mapping[int, str]] = None,
    mars_frame_meta: Optional[Mapping[int, Mapping[str, Any]]] = None,
    mars_visual_implant_gt: Optional[Mapping[str, int]] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unified, publication-grade pose evaluation with standardized dual-sigma OKS,
    PCK@0.20L (unconditional + matched), coat/regime/implant stratification, and
    cluster-matched 2,000-resample bootstrap 95% CIs.
    """
    sub_gt = project_pose_dataset(gt_ds, eval_keypoints, symmetry_pairs=symmetry_pairs)
    sub_pr = project_pose_dataset(
        pred_ds,
        eval_keypoints,
        symmetry_pairs=symmetry_pairs,
        keypoint_conversion=keypoint_conversion,
    )
    schema = PoseSchema(
        version="1.0",
        keypoints=list(eval_keypoints),
        symmetry_pairs=list(symmetry_pairs),
    )

    rep_005 = evaluate_pose_predictions(
        sub_gt, sub_pr, pose_schema=schema, pcutoff=0.0, oks_sigma=0.05
    )
    rep_010 = evaluate_pose_predictions(
        sub_gt, sub_pr, pose_schema=schema, pcutoff=0.0, oks_sigma=0.10
    )

    pred_by_f = {int(f.frame_index): f for f in sub_pr.frames}
    all_kp_errs: List[float] = []
    all_kp_scores: List[float] = []
    per_frame_err: Dict[str, float] = {}
    per_frame_matched_errs: Dict[str, List[float]] = {}
    per_frame_pck020: Dict[str, float] = {}
    per_frame_cluster: Dict[str, str] = {}
    oks_pairs_bbox: List[Tuple[float, float]] = []

    pck020_uncond_hits = 0
    pck020_uncond_tot = 0
    pck020_matched_hits = 0
    pck020_matched_tot = 0
    total_gt_inst = 0
    matched_gt_inst = 0

    # Coat-color & regime accumulators (populated when instance_names / mars_frame_meta exist)
    coat_errs: Dict[str, List[float]] = {"black": [], "white": []}
    coat_pck_uncond: Dict[str, List[int]] = {"black": [], "white": []}
    coat_pck_matched: Dict[str, List[int]] = {"black": [], "white": []}
    coat_recall: Dict[str, List[int]] = {"black": [], "white": []}
    contact_errs: Dict[str, List[float]] = {"close_lt100": [], "sep_ge100": []}
    contact_pck: Dict[str, List[int]] = {"close_lt100": [], "sep_ge100": []}
    contact_rec: Dict[str, List[int]] = {"close_lt100": [], "sep_ge100": []}
    implant_errs: Dict[str, List[float]] = {"implant_yes": [], "implant_no": []}
    implant_pck: Dict[str, List[int]] = {"implant_yes": [], "implant_no": []}
    implant_pck_matched: Dict[str, List[int]] = {"implant_yes": [], "implant_no": []}
    implant_res_ant_errs: Dict[str, List[float]] = {"implant_yes": [], "implant_no": []}
    implant_res_ant_pck: Dict[str, List[int]] = {"implant_yes": [], "implant_no": []}
    _ant_kps = frozenset({"nose", "left_ear", "right_ear", "neck"})
    _mars_sigmas = {
        "nose": 0.039,
        "left_ear": 0.045,
        "right_ear": 0.045,
        "neck": 0.042,
        "left_hip": 0.085,
        "right_hip": 0.085,
        "tail_base": 0.056,
    }
    _is_mars_7kp = set(eval_keypoints) == set(_mars_sigmas.keys())
    greedy_frame_mats: List[Tuple[List[float], np.ndarray]] = []
    mars_sigma_frame_mats: List[Tuple[List[float], np.ndarray]] = []

    for fgt in sub_gt.frames:
        fi = int(fgt.frame_index)
        gt_list = list(fgt.instances)
        if not gt_list:
            continue
        total_gt_inst += len(gt_list)
        cl = (
            str(cluster_by_frame[fi])
            if (cluster_by_frame is not None and fi in cluster_by_frame)
            else str(fi)
        )
        per_frame_cluster[str(fi)] = cl

        pfr = pred_by_f.get(fi)
        pr_list = list(pfr.instances) if pfr is not None else []
        areas = (
            list(bbox_areas_by_frame.get(fi, []))
            if bbox_areas_by_frame is not None
            else []
        )

        # Compute body length L for each GT instance (nose-to-tail_base or max bbox span).
        gt_body_lens: List[float] = []
        gt_k_counts: List[int] = []
        for g_inst in gt_list:
            pts_xy = [
                (float(g_inst.keypoints[k].x), float(g_inst.keypoints[k].y))
                for k in eval_keypoints
                if k in g_inst.keypoints
            ]
            gt_k_counts.append(len(pts_xy))
            if "nose" in g_inst.keypoints and "tail_base" in g_inst.keypoints:
                bl = math.hypot(
                    float(g_inst.keypoints["nose"].x - g_inst.keypoints["tail_base"].x),
                    float(g_inst.keypoints["nose"].y - g_inst.keypoints["tail_base"].y),
                )
            elif len(pts_xy) >= 2:
                xs_g = [p[0] for p in pts_xy]
                ys_g = [p[1] for p in pts_xy]
                bl = math.hypot(max(xs_g) - min(xs_g), max(ys_g) - min(ys_g))
            else:
                bl = 40.0
            gt_body_lens.append(max(20.0, bl))

        f_meta = mars_frame_meta.get(fi) if mars_frame_meta else None
        c_key = None
        if f_meta is not None and "centroid_dist_px" in f_meta:
            c_key = (
                "close_lt100"
                if float(f_meta["centroid_dist_px"]) < 100.0
                else "sep_ge100"
            )
        imp_key = None
        if (
            mars_visual_implant_gt is not None
            and fgt.image_path in mars_visual_implant_gt
        ):
            imp_key = (
                "implant_yes"
                if int(mars_visual_implant_gt[fgt.image_path]) == 1
                else "implant_no"
            )

        # Hungarian matching GT <-> Pred on mean shared Euclidean distance
        matched_map: Dict[int, int] = {}
        if pr_list:
            cost: List[List[Optional[float]]] = [
                [None] * len(pr_list) for _ in range(len(gt_list))
            ]
            for gi, g_inst in enumerate(gt_list):
                for pi, p_inst in enumerate(pr_list):
                    ds = [
                        math.hypot(
                            float(g_inst.keypoints[k].x - p_inst.keypoints[k].x),
                            float(g_inst.keypoints[k].y - p_inst.keypoints[k].y),
                        )
                        for k in eval_keypoints
                        if k in g_inst.keypoints and k in p_inst.keypoints
                    ]
                    if ds:
                        cost[gi][pi] = float(np.mean(ds))
            for gi, pi in solve_linear_assignment(cost):
                if cost[gi][pi] is not None:
                    matched_map[gi] = pi

        frame_errs: List[float] = []
        frame_pck_hits = 0
        frame_pck_tot = 0

        for gi, g_inst in enumerate(gt_list):
            bl = gt_body_lens[gi]
            pck_thr = 0.20 * bl
            iname = str(g_inst.instance_name or "").lower()
            coat = (
                "black" if "black" in iname else ("white" if "white" in iname else None)
            )

            if gi not in matched_map:
                # Missed instance -> 0 hits in unconditional PCK@0.20L
                n_k = gt_k_counts[gi]
                pck020_uncond_tot += n_k
                frame_pck_tot += n_k
                if coat is not None:
                    coat_pck_uncond[coat].extend([0] * n_k)
                    coat_recall[coat].append(0)
                if c_key is not None:
                    contact_pck[c_key].extend([0] * n_k)
                    contact_rec[c_key].append(0)
                if imp_key is not None:
                    implant_pck[imp_key].extend([0] * n_k)
                    if coat == "black":
                        n_ant = sum(
                            1
                            for k in eval_keypoints
                            if k in g_inst.keypoints and k in _ant_kps
                        )
                        implant_res_ant_pck[imp_key].extend([0] * n_ant)
                continue

            matched_gt_inst += 1
            if coat is not None:
                coat_recall[coat].append(1)
            if c_key is not None:
                contact_rec[c_key].append(1)

            pi = matched_map[gi]
            p_inst = pr_list[pi]
            area = (
                float(areas[gi]) if gi < len(areas) and float(areas[gi]) > 1.0 else 0.0
            )
            if area <= 1.0:
                xs_g = [
                    float(g_inst.keypoints[k].x)
                    for k in eval_keypoints
                    if k in g_inst.keypoints
                ]
                ys_g = [
                    float(g_inst.keypoints[k].y)
                    for k in eval_keypoints
                    if k in g_inst.keypoints
                ]
                bw = max(4.0, (max(xs_g) - min(xs_g)) if xs_g else 20.0)
                bh = max(4.0, (max(ys_g) - min(ys_g)) if ys_g else 20.0)
                area = max(64.0, bw * bh)

            inst_oks_terms: List[float] = []
            for k in eval_keypoints:
                if k not in g_inst.keypoints:
                    continue
                pck020_uncond_tot += 1
                pck020_matched_tot += 1
                frame_pck_tot += 1
                if k not in p_inst.keypoints:
                    inst_oks_terms.append(0.0)
                    if coat is not None:
                        coat_pck_uncond[coat].append(0)
                        coat_pck_matched[coat].append(0)
                    if c_key is not None:
                        contact_pck[c_key].append(0)
                    if imp_key is not None:
                        implant_pck[imp_key].append(0)
                        implant_pck_matched[imp_key].append(0)
                        if coat == "black" and k in _ant_kps:
                            implant_res_ant_pck[imp_key].append(0)
                    continue
                dx = float(p_inst.keypoints[k].x - g_inst.keypoints[k].x)
                dy = float(p_inst.keypoints[k].y - g_inst.keypoints[k].y)
                d2 = dx * dx + dy * dy
                d = math.sqrt(d2)
                hit = 1 if d <= pck_thr else 0
                pck020_uncond_hits += hit
                pck020_matched_hits += hit
                frame_pck_hits += hit
                all_kp_errs.append(d)
                all_kp_scores.append(float(p_inst.keypoints[k].score or 0.0))
                frame_errs.append(d)
                inst_oks_terms.append(
                    float(oks_from_squared_error(d2, area=area, sigma=0.10))
                )
                if coat is not None:
                    coat_errs[coat].append(d)
                    coat_pck_uncond[coat].append(hit)
                    coat_pck_matched[coat].append(hit)
                if c_key is not None:
                    contact_errs[c_key].append(d)
                    contact_pck[c_key].append(hit)
                if imp_key is not None:
                    implant_errs[imp_key].append(d)
                    implant_pck[imp_key].append(hit)
                    implant_pck_matched[imp_key].append(hit)
                    if coat == "black" and k in _ant_kps:
                        implant_res_ant_errs[imp_key].append(d)
                        implant_res_ant_pck[imp_key].append(hit)

            oks_val = float(np.mean(inst_oks_terms)) if inst_oks_terms else 0.0
            oks_pairs_bbox.append((float(p_inst.score or 1.0), oks_val))

        # Also accumulate pycocotools-style score-sorted greedy OKS matrices per frame
        if pr_list:
            pr_order = sorted(
                range(len(pr_list)),
                key=lambda idx_p: float(pr_list[idx_p].score or 0.5),
                reverse=True,
            )
            p_scores = [float(pr_list[idx_p].score or 0.5) for idx_p in pr_order]
            g_areas_f: List[float] = []
            for gi, g_inst in enumerate(gt_list):
                a_g = (
                    float(areas[gi])
                    if gi < len(areas) and float(areas[gi]) > 1.0
                    else 0.0
                )
                if a_g <= 1.0:
                    xs_g = [
                        float(g_inst.keypoints[k].x)
                        for k in eval_keypoints
                        if k in g_inst.keypoints
                    ]
                    ys_g = [
                        float(g_inst.keypoints[k].y)
                        for k in eval_keypoints
                        if k in g_inst.keypoints
                    ]
                    a_g = max(
                        64.0,
                        max(4.0, (max(xs_g) - min(xs_g)) if xs_g else 20.0)
                        * max(4.0, (max(ys_g) - min(ys_g)) if ys_g else 20.0),
                    )
                g_areas_f.append(a_g)
            mat_010 = np.zeros((len(pr_order), len(gt_list)), dtype=np.float64)
            mat_msig = (
                np.zeros((len(pr_order), len(gt_list)), dtype=np.float64)
                if _is_mars_7kp
                else None
            )
            for row_i, pi in enumerate(pr_order):
                p_inst = pr_list[pi]
                for gi, g_inst in enumerate(gt_list):
                    t_010: List[float] = []
                    t_ms: List[float] = []
                    for k in eval_keypoints:
                        if k not in g_inst.keypoints:
                            continue
                        if k not in p_inst.keypoints:
                            t_010.append(0.0)
                            if mat_msig is not None:
                                t_ms.append(0.0)
                            continue
                        dx_k = float(p_inst.keypoints[k].x - g_inst.keypoints[k].x)
                        dy_k = float(p_inst.keypoints[k].y - g_inst.keypoints[k].y)
                        d2_k = dx_k * dx_k + dy_k * dy_k
                        t_010.append(
                            float(
                                oks_from_squared_error(
                                    d2_k, area=g_areas_f[gi], sigma=0.10
                                )
                            )
                        )
                        if mat_msig is not None:
                            t_ms.append(
                                float(
                                    oks_from_squared_error(
                                        d2_k,
                                        area=g_areas_f[gi],
                                        sigma=_mars_sigmas[k],
                                    )
                                )
                            )
                    mat_010[row_i, gi] = float(np.mean(t_010)) if t_010 else 0.0
                    if mat_msig is not None:
                        mat_msig[row_i, gi] = float(np.mean(t_ms)) if t_ms else 0.0
            greedy_frame_mats.append((p_scores, mat_010))
            if mat_msig is not None:
                mars_sigma_frame_mats.append((p_scores, mat_msig))

        # Extra false positive predictions count as unmatched in COCO OKS
        matched_pr = set(matched_map.values())
        for pi, p_inst in enumerate(pr_list):
            if pi not in matched_pr:
                oks_pairs_bbox.append((float(p_inst.score or 0.5), 0.0))

        per_frame_matched_errs[str(fi)] = list(frame_errs)
        per_frame_err[str(fi)] = float(np.mean(frame_errs)) if frame_errs else 150.0
        per_frame_pck020[str(fi)] = float(frame_pck_hits) / float(max(1, frame_pck_tot))

    # Exact COCO 101-point AP @ 0.50:0.05:0.95 using GT bbox area & sigma=0.10
    oks_pairs_bbox.sort(key=lambda x: x[0], reverse=True)
    recall_pts = np.linspace(0.0, 1.0, 101)
    aps: List[float] = []
    for thr in np.linspace(0.50, 0.95, 10):
        if total_gt_inst <= 0 or not oks_pairs_bbox:
            aps.append(0.0)
            continue
        tp = np.array([1.0 if o >= thr else 0.0 for _s, o in oks_pairs_bbox])
        fp = 1.0 - tp
        tp_c = np.cumsum(tp)
        fp_c = np.cumsum(fp)
        rec = tp_c / float(total_gt_inst)
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-12)
        for i in range(len(prec) - 2, -1, -1):
            prec[i] = max(prec[i], prec[i + 1])
        ap_t = 0.0
        for r_t in recall_pts:
            m = prec[rec >= r_t]
            ap_t += float(m.max()) if m.size > 0 else 0.0
        aps.append(ap_t / 101.0)
    bbox_map_010 = float(np.mean(aps)) if aps else 0.0
    bbox_ap50_010 = float(aps[0]) if aps else 0.0

    def _compute_coco_greedy_map(
        frame_mats: Sequence[Tuple[List[float], np.ndarray]],
    ) -> float:
        if total_gt_inst <= 0 or not frame_mats:
            return 0.0
        g_aps: List[float] = []
        for thr in np.linspace(0.50, 0.95, 10):
            det_records: List[Tuple[float, float]] = []
            for p_scores_f, omat in frame_mats:
                claimed_gt: set[int] = set()
                for row_i, sc_val in enumerate(p_scores_f):
                    best_g = -1
                    best_o = float(thr)
                    for gi in range(omat.shape[1]):
                        if gi in claimed_gt:
                            continue
                        ov = float(omat[row_i, gi])
                        if ov >= best_o:
                            best_o = ov
                            best_g = gi
                    if best_g >= 0:
                        claimed_gt.add(best_g)
                        det_records.append((sc_val, 1.0))
                    else:
                        det_records.append((sc_val, 0.0))
            det_records.sort(key=lambda x: x[0], reverse=True)
            tp = np.array([v for _s, v in det_records], dtype=np.float64)
            fp = 1.0 - tp
            tp_c = np.cumsum(tp)
            fp_c = np.cumsum(fp)
            rec = tp_c / float(total_gt_inst)
            prec = tp_c / np.maximum(tp_c + fp_c, 1e-12)
            for idx_p in range(len(prec) - 2, -1, -1):
                prec[idx_p] = max(prec[idx_p], prec[idx_p + 1])
            ap_t = 0.0
            for r_t in recall_pts:
                m = prec[rec >= r_t]
                ap_t += float(m.max()) if m.size > 0 else 0.0
            g_aps.append(ap_t / 101.0)
        return float(np.mean(g_aps)) if g_aps else 0.0

    coco_greedy_map_010 = _compute_coco_greedy_map(greedy_frame_mats)
    mars_sigma_map = (
        _compute_coco_greedy_map(mars_sigma_frame_mats) if _is_mars_7kp else None
    )

    # Active-QC AUROC (detecting errors > 16 px via negative confidence score)
    auroc_16 = None
    if len(all_kp_errs) >= 20:
        err_arr = np.asarray(all_kp_errs, dtype=np.float64)
        sc_arr = np.asarray(all_kp_scores, dtype=np.float64)
        pos = err_arr > 16.0
        n_pos = int(pos.sum())
        n_neg = int((~pos).sum())
        if n_pos > 0 and n_neg > 0:
            # Mann-Whitney U for (-sc_arr) predicting errors > 16 px
            risk = -sc_arr
            ranks = pd.Series(risk).rank(method="average").to_numpy()
            auroc_16 = float(
                (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
            )

    # Cluster bootstrap 95% CIs on per-frame PCK@0.20L and pooled matched keypoint error
    f_keys = sorted(per_frame_pck020.keys())
    pck_groups: Dict[str, List[float]] = {}
    err_groups: Dict[str, List[float]] = {}
    for k in f_keys:
        c = per_frame_cluster[k]
        pck_groups.setdefault(c, []).append(float(per_frame_pck020[k]))
        if per_frame_matched_errs[k]:
            err_groups.setdefault(c, []).extend(per_frame_matched_errs[k])
    _pck_pt, pck_lo, pck_hi = compute_cluster_bootstrap_ci(
        pck_groups, n_resamples=n_boot, seed=seed
    )
    if err_groups:
        _err_pt, err_lo, err_hi = compute_cluster_bootstrap_ci(
            err_groups, n_resamples=n_boot, seed=seed
        )
        mean_err_ci95: Optional[List[float]] = [
            round(float(err_lo), 3),
            round(float(err_hi), 3),
        ]
    else:
        mean_err_ci95 = None

    err_np = np.asarray(all_kp_errs, dtype=np.float64)
    out: Dict[str, Any] = {
        "n_frames": len(f_keys),
        "n_clusters": len(pck_groups),
        "n_gt_instances": int(total_gt_inst),
        "n_matched_instances": int(matched_gt_inst),
        "recall": round(float(matched_gt_inst) / float(max(1, total_gt_inst)), 4),
        "kp_recall": round(
            float(len(all_kp_errs)) / float(max(1, pck020_uncond_tot)), 4
        ),
        "oks_map_005": round(float(rep_005.oks_map or 0.0), 4),
        "oks_ap50_005": round(float(rep_005.oks_ap50 or 0.0), 4),
        "oks_map_010_kp": round(float(rep_010.oks_map or 0.0), 4),
        "oks_ap50_010_kp": round(float(rep_010.oks_ap50 or 0.0), 4),
        "bbox_oks_map_010": round(bbox_map_010, 4),
        "bbox_oks_ap50_010": round(bbox_ap50_010, 4),
        "coco_greedy_oks_map_010": round(coco_greedy_map_010, 4),
        **(
            {"mars_official_sigma_oks_map": round(mars_sigma_map, 4)}
            if mars_sigma_map is not None
            else {}
        ),
        "pck_020L_uncond": round(
            float(pck020_uncond_hits) / float(max(1, pck020_uncond_tot)), 4
        ),
        "pck_020L_matched": round(
            float(pck020_matched_hits) / float(max(1, pck020_matched_tot)), 4
        ),
        "pck_020L_ci95": [
            round(float(pck_lo), 4),
            round(float(pck_hi), 4),
        ],
        "rmse_px": round(float(np.sqrt(np.mean(err_np**2))), 3)
        if err_np.size
        else None,
        "mean_err_px": round(float(np.mean(err_np)), 3) if err_np.size else None,
        "mean_err_ci95": mean_err_ci95,
        "p50_px": round(float(np.percentile(err_np, 50)), 3) if err_np.size else None,
        "p95_px": round(float(np.percentile(err_np, 95)), 3) if err_np.size else None,
        "p99_px": round(float(np.percentile(err_np, 99)), 3) if err_np.size else None,
        "swap_rate": round(float(rep_010.swap_rate or 0.0), 4),
        "auroc_err16": round(auroc_16, 4) if auroc_16 is not None else None,
        "per_frame_err": {k: round(v, 4) for k, v in per_frame_err.items()},
        "per_frame_pck020": {k: round(v, 4) for k, v in per_frame_pck020.items()},
        "per_frame_cluster": per_frame_cluster,
    }

    if coat_errs["black"] or coat_errs["white"]:
        b_rmse = (
            float(np.sqrt(np.mean(np.square(coat_errs["black"]))))
            if coat_errs["black"]
            else None
        )
        w_rmse = (
            float(np.sqrt(np.mean(np.square(coat_errs["white"]))))
            if coat_errs["white"]
            else None
        )
        out["by_coat"] = {
            "black_rmse": round(b_rmse, 3) if b_rmse is not None else None,
            "white_rmse": round(w_rmse, 3) if w_rmse is not None else None,
            "white_to_black_rmse_ratio": (
                round(w_rmse / b_rmse, 3)
                if (b_rmse and w_rmse and b_rmse > 1e-6)
                else None
            ),
            "black_pck020_uncond": round(float(np.mean(coat_pck_uncond["black"])), 4)
            if coat_pck_uncond["black"]
            else None,
            "white_pck020_uncond": round(float(np.mean(coat_pck_uncond["white"])), 4)
            if coat_pck_uncond["white"]
            else None,
            "black_pck020_matched": round(float(np.mean(coat_pck_matched["black"])), 4)
            if coat_pck_matched["black"]
            else None,
            "white_pck020_matched": round(float(np.mean(coat_pck_matched["white"])), 4)
            if coat_pck_matched["white"]
            else None,
            "black_recall": round(float(np.mean(coat_recall["black"])), 4)
            if coat_recall["black"]
            else None,
            "white_recall": round(float(np.mean(coat_recall["white"])), 4)
            if coat_recall["white"]
            else None,
        }

    if contact_errs["close_lt100"] or contact_errs["sep_ge100"]:
        out["by_contact"] = {
            "close_lt100_rmse": round(
                float(np.sqrt(np.mean(np.square(contact_errs["close_lt100"])))), 3
            )
            if contact_errs["close_lt100"]
            else None,
            "close_lt100_pck020": round(float(np.mean(contact_pck["close_lt100"])), 4)
            if contact_pck["close_lt100"]
            else None,
            "close_lt100_recall": round(float(np.mean(contact_rec["close_lt100"])), 4)
            if contact_rec["close_lt100"]
            else None,
            "sep_ge100_rmse": round(
                float(np.sqrt(np.mean(np.square(contact_errs["sep_ge100"])))), 3
            )
            if contact_errs["sep_ge100"]
            else None,
            "sep_ge100_pck020": round(float(np.mean(contact_pck["sep_ge100"])), 4)
            if contact_pck["sep_ge100"]
            else None,
            "sep_ge100_recall": round(float(np.mean(contact_rec["sep_ge100"])), 4)
            if contact_rec["sep_ge100"]
            else None,
        }

    if implant_errs["implant_yes"] or implant_errs["implant_no"]:
        out["by_visual_implant_32f"] = {
            "implant_yes_rmse": round(
                float(np.sqrt(np.mean(np.square(implant_errs["implant_yes"])))), 3
            )
            if implant_errs["implant_yes"]
            else None,
            "implant_yes_pck020": round(float(np.mean(implant_pck["implant_yes"])), 4)
            if implant_pck["implant_yes"]
            else None,
            "implant_yes_pck020_matched": round(
                float(np.mean(implant_pck_matched["implant_yes"])), 4
            )
            if implant_pck_matched["implant_yes"]
            else None,
            "implant_no_rmse": round(
                float(np.sqrt(np.mean(np.square(implant_errs["implant_no"])))), 3
            )
            if implant_errs["implant_no"]
            else None,
            "implant_no_pck020": round(float(np.mean(implant_pck["implant_no"])), 4)
            if implant_pck["implant_no"]
            else None,
            "implant_no_pck020_matched": round(
                float(np.mean(implant_pck_matched["implant_no"])), 4
            )
            if implant_pck_matched["implant_no"]
            else None,
            "resident_anterior_yes_pck020": round(
                float(np.mean(implant_res_ant_pck["implant_yes"])), 4
            )
            if implant_res_ant_pck["implant_yes"]
            else None,
            "resident_anterior_yes_rmse": round(
                float(np.sqrt(np.mean(np.square(implant_res_ant_errs["implant_yes"])))),
                3,
            )
            if implant_res_ant_errs["implant_yes"]
            else None,
            "resident_anterior_no_pck020": round(
                float(np.mean(implant_res_ant_pck["implant_no"])), 4
            )
            if implant_res_ant_pck["implant_no"]
            else None,
            "resident_anterior_no_rmse": round(
                float(np.sqrt(np.mean(np.square(implant_res_ant_errs["implant_no"])))),
                3,
            )
            if implant_res_ant_errs["implant_no"]
            else None,
        }

    return out


def paired_cluster_comparison(
    eval_a: Mapping[str, Any],
    eval_b: Mapping[str, Any],
    *,
    metric_key: str = "per_frame_pck020",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare method A minus method B over matched frames/clusters (cluster bootstrap CI +
    paired cluster sign-flip p + paired Wilcoxon p).
    """
    ma = eval_a.get(metric_key) or {}
    mb = eval_b.get(metric_key) or {}
    cl_map = eval_a.get("per_frame_cluster") or {}
    keys = sorted(set(ma.keys()) & set(mb.keys()))
    if len(keys) < 2:
        return {
            "n_paired": len(keys),
            "delta": 0.0,
            "p_wilcoxon": 1.0,
            "p_sign_flip": 1.0,
        }
    grp_a: Dict[str, List[float]] = {}
    grp_b: Dict[str, List[float]] = {}
    for k in keys:
        c = str(cl_map.get(k, k))
        grp_a.setdefault(c, []).append(float(ma[k]))
        grp_b.setdefault(c, []).append(float(mb[k]))
    boot = paired_cluster_bootstrap_delta(grp_a, grp_b, n_resamples=n_boot, seed=seed)
    p_sf = float(boot["p_sign_flip"])
    cl_keys = sorted(grp_a.keys())
    cl_diff = np.array(
        [float(np.mean(grp_a[c])) - float(np.mean(grp_b[c])) for c in cl_keys],
        dtype=np.float64,
    )
    if np.allclose(cl_diff, 0.0):
        p_w = 1.0
    else:
        try:
            p_w = float(wilcoxon(cl_diff).pvalue)
        except Exception:
            p_w = 1.0
    n_cl = len(grp_a)
    ci95_val: Optional[List[float]] = (
        [round(float(boot["ci95_lo"]), 4), round(float(boot["ci95_hi"]), 4)]
        if n_cl >= 10
        else None
    )
    out_cmp: Dict[str, Any] = {
        "n_paired": len(keys),
        "n_clusters": n_cl,
        "delta": round(float(boot["delta"]), 4),
        "ci95": ci95_val,
        "p_boot": float(boot["p_boot"]),
        "p_sign_flip": float(p_sf),
        "p_wilcoxon": float(p_w),
    }
    if n_cl < 10 and cl_diff.size > 0:
        out_cmp["cluster_min_max"] = [
            round(float(np.min(cl_diff)), 4),
            round(float(np.max(cl_diff)), 4),
        ]
    return out_cmp


def apply_holm_family(
    comparisons: Dict[str, Dict[str, Any]], p_key: str = "p_wilcoxon"
) -> None:
    """In-place add ``p_holm`` (and ``p_holm_sf`` when ``p_sign_flip`` exists) across a family."""
    names = list(comparisons.keys())
    raw_p = [float(comparisons[n].get(p_key, 1.0)) for n in names]
    adj = holm_bonferroni_adjust(raw_p)
    for n, p_h in zip(names, adj):
        comparisons[n]["p_holm"] = float(p_h)
    if all(comparisons[n].get("p_sign_flip") is not None for n in names):
        raw_sf = [float(comparisons[n]["p_sign_flip"]) for n in names]
        for n, p_hsf in zip(names, holm_bonferroni_adjust(raw_sf)):
            comparisons[n]["p_holm_sf"] = float(p_hsf)


def summarize_multiseed(seed_evals: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute unbiased sample mean ± SD (ddof=1) across independent random seeds."""
    keys = (
        "oks_map_005",
        "oks_ap50_005",
        "oks_map_010_kp",
        "bbox_oks_map_010",
        "bbox_oks_ap50_010",
        "coco_greedy_oks_map_010",
        "mars_official_sigma_oks_map",
        "pck_020L_uncond",
        "pck_020L_matched",
        "rmse_px",
        "p50_px",
        "p95_px",
        "recall",
        "kp_recall",
        "swap_rate",
        "auroc_err16",
    )
    out: Dict[str, Any] = {"n_seeds": len(seed_evals)}
    for k in keys:
        vals = [float(e[k]) for e in seed_evals if e.get(k) is not None]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        out[k] = {"mean": round(float(arr.mean()), 4), "sd": round(sd, 4)}
    # Also aggregate coat stratification if present
    coat_keys = (
        "black_rmse",
        "white_rmse",
        "white_to_black_rmse_ratio",
        "black_pck020_uncond",
        "white_pck020_uncond",
        "black_recall",
        "white_recall",
    )
    coat_out: Dict[str, Any] = {}
    for ck in coat_keys:
        vals = [
            float(e["by_coat"][ck])
            for e in seed_evals
            if isinstance(e.get("by_coat"), Mapping)
            and e["by_coat"].get(ck) is not None
        ]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            coat_out[ck] = {"mean": round(float(arr.mean()), 4), "sd": round(sd, 4)}
    if coat_out:
        out["by_coat"] = coat_out
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    tvm = load_deduplicated_tvm5k_10lab_suite(
        Path("output/superanimal_tvm5k/TopViewMouse5K_20240913")
    )
    tri = load_madlc_trimouse_lvo(Path("output/open_datasets/madlc_trimouse"))
    print(f"Verified loaders in {time.perf_counter() - t0:.2f}s:")
    print("  TVM5K dedup audit:", json.dumps(tvm["dedup_audit"]))
    print(
        f"  10-lab train={len(tvm['panoptic_train'])}, val={len(tvm['panoptic_internal_val'])}, "
        f"iid_test={len(tvm['panoptic_iid_test'])}, real_empty_neg={len(tvm['real_empty_neg_samples'])}"
    )
    print(
        f"  OOD: Openfield_te={len(tvm['ood_openfield_test'])}, "
        f"WhiteMice={len(tvm['ood_whitemice_all'])}, OFT_13kp={len(tvm['oft_13kp_all'])}"
    )
    print(
        f"  maDLC TriMouse LVO: train={len(tri['train_12'])} (5 videos), "
        f"test={len(tri['test_12'])} (3 videos)"
    )
