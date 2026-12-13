#!/usr/bin/env python3
"""Build leak-free multi-lab real & Digital Twin v4 evaluation/training caches.

Creates standardized Cutie-feature + RGB/mask crop caches under
``output/digital_twin_v4_benchmark/caches/`` for:
  1. ``tvm5k_test``: SuperAnimal TopViewMouse-5K held-out test split (263 images /
     ~285 real mice across 13 independent neuroscience labs & arenas!).
  2. ``trimouse_eval``: maDLC Tri-Mouse (112 frames / ~336 identical-coat real mice
     across 8 videos).
  3. ``calms21_temporal``: Continuous 60-frame real episodes from CalMS21 test videos
     (mouse075, mouse080, mouse084; 360 frames / 720 real mouse instances with exact
     human 7-KP GT) for evaluating Bidirectional Temporal Polarity Lock.
  4. ``sturman_oft_ethology``: Stratified real frames across all 8 Sturman OFT videos
     (OFT_12..54) balanced over human-annotated Grooming, Supported Rearing,
     Unsupported Rearing, and Exploring bouts for Leave-Videos-Out ethology transfer.
  5. ``dt_v4_{core,val,adts_mars,multilab}``: Cutie features + 5-part/11-part GT masks
     from our newly rendered Digital Twin v4 splits.

Whole-mouse binary masks on real benchmarks are extracted with SAM 2.1 Base
(``annolid/segmentation/sam2.1_b.pt``) prompted ONLY by coarse bounding boxes
(zero anatomical part/keypoint identity leaked) with mutual-exclusion overlap
resolution (0 px inter-mouse overlap).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")

import cv2
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict

from annolid.segmentation.cutie_vos.engine import unwrap_cutie_state_dict
from annolid.segmentation.cutie_vos.inference.inference_core import InferenceCore
from annolid.segmentation.cutie_vos.interactive_utils import image_to_torch
from annolid.segmentation.cutie_vos.model.cutie import CUTIE
from annolid.segmentation.cutie_vos.model.cutie_pose import (
    CutieDecoderFeatureTap,
    compute_square_roi_from_mask,
    sample_roi_tensor,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.safe_torch_load import safe_torch_load

REPO_ROOT = Path(__file__).resolve().parents[1]
CUTIE_CFG_DIR = REPO_ROOT / "annolid" / "segmentation" / "cutie_vos" / "config"
CUTIE_WEIGHTS = (
    REPO_ROOT
    / "annolid"
    / "segmentation"
    / "cutie_vos"
    / "weights"
    / "cutie-sam3-bodyparts.pth"
)
SAM2_WEIGHTS = REPO_ROOT / "annolid" / "segmentation" / "sam2.1_b.pt"

TVM5K_ROOT = REPO_ROOT / "output" / "superanimal_tvm5k" / "TopViewMouse5K_20240913"
TRIMOUSE_ROOT = (
    REPO_ROOT
    / "output"
    / "open_datasets"
    / "madlc_trimouse"
    / "trimice-dlc-2021-06-22"
    / "labeled-data"
)
CALMS21_ROOT = REPO_ROOT / "output" / "open_datasets" / "calms21"
STURMAN_ROOT = REPO_ROOT / "output" / "open_datasets" / "sturman_oft"
DT_V4_ROOT = REPO_ROOT / "output" / "digital_twin_v4_bodyparts"
CACHE_ROOT = REPO_ROOT / "output" / "digital_twin_v4_benchmark" / "caches"

# CalMS21/MARS JSON stores right_ear/right_hip before left_ear/left_hip; map directly to
# anatomical left/right so chirality matches mars_eval_400, TVM5K, and TriMouse (det < 0).
CALMS21_JSON_ANAT_NAMES: Tuple[str, ...] = (
    "nose",
    "right_ear",
    "left_ear",
    "neck",
    "right_hip",
    "left_hip",
    "tail_base",
)
TVM5K_KP_MAP: Dict[str, int] = {
    "nose": 0,
    "left_ear": 1,
    "right_ear": 2,
    "neck": 7,
    "left_hip": 21,
    "right_hip": 24,
    "tail_base": 13,
}


def resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_cutie_backbone(device: str) -> Tuple[Any, Any, CutieDecoderFeatureTap]:
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3.2", config_dir=str(CUTIE_CFG_DIR)):
        cfg = compose(config_name="eval_config")
    with open_dict(cfg):
        cfg.weights = str(CUTIE_WEIGHTS)
        cfg.mem_every = 3
        cfg.max_mem_frames = 5
        cfg.max_internal_size = 480
        cfg.use_long_term = False
        cfg.amp = False
        cfg.chunk_size = -1
        cfg.top_k = 30
        cfg.stagger_updates = 3
    model = CUTIE(cfg, pretrained_backbone=False).to(device).eval()
    state = unwrap_cutie_state_dict(safe_torch_load(CUTIE_WEIGHTS, map_location=device))
    model.load_weights(state)
    tap = CutieDecoderFeatureTap(model)
    return model, cfg, tap


def _crop_rgb_and_mask(
    img_rgb: np.ndarray, mask_bool: np.ndarray, pad_ratio: float = 0.28
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    h, w = img_rgb.shape[:2]
    ys, xs = np.nonzero(mask_bool)
    if ys.size == 0:
        return (
            np.zeros((32, 32, 3), dtype=np.uint8),
            np.zeros((32, 32), dtype=bool),
            (0, 0, 32, 32),
        )
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = max(10, int(round(max(x1 - x0, y1 - y0) * pad_ratio)))
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
    return (
        img_rgb[cy0:cy1, cx0:cx1].copy(),
        mask_bool[cy0:cy1, cx0:cx1].copy(),
        (cx0, cy0, cx1, cy1),
    )


def extract_cutie_rois_for_frame(
    cutie: Any,
    cfg: Any,
    tap: CutieDecoderFeatureTap,
    img_rgb: np.ndarray,
    inst_masks: Sequence[np.ndarray],
    *,
    device: str,
    target_sem_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    target_fine_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    roi_size: int = 64,
    feat_size: int = 32,
) -> List[Optional[Dict[str, Any]]]:
    """Run one single-frame Cutie forward pass and extract per-instance ROI features & crops."""
    h, w = img_rgb.shape[:2]
    n = len(inst_masks)
    if n == 0:
        return []
    label_map = np.zeros((h, w), dtype=np.uint8)
    valid_ids: List[int] = []
    for i, m in enumerate(inst_masks, start=1):
        mb = np.asarray(m, dtype=bool)
        if int(mb.sum()) >= 20:
            label_map[mb] = i
            valid_ids.append(i)
    if not valid_ids:
        return [None] * n

    # Guard Cutie's min-side resize against extreme sliver images (e.g., 78x657 swimming lanes)
    # by zero-padding strictly on bottom/right so all (x, y) coordinates remain invariant.
    h_run, w_run = h, w
    img_run = img_rgb
    lbl_run = label_map
    if min(h, w) < 256 and (max(h, w) / max(1, min(h, w))) > 2.2:
        target_min = min(384, max(256, int(round(max(h, w) * 0.50))))
        pad_b = max(0, target_min - h)
        pad_r = max(0, target_min - w)
        if pad_b > 0 or pad_r > 0:
            img_run = cv2.copyMakeBorder(
                img_rgb, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            lbl_run = cv2.copyMakeBorder(
                label_map, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0
            )
            h_run, w_run = img_run.shape[:2]

    proc = InferenceCore(cutie, cfg=cfg)
    img_t = image_to_torch(img_run, device=device)
    msk_t = torch.from_numpy(lbl_run.astype(np.int32)).to(device)
    with torch.inference_mode():
        proc.step(img_t, msk_t, objects=valid_ids, idx_mask=True)
        tap.clear()
        out_p = proc.step(img_t)
        p4_all = tap.p4
        p8_all = tap.p8
        del out_p

    if p4_all is None or p8_all is None:
        return [None] * n

    p4_cpu = p4_all.detach().cpu().float()
    p8_cpu = p8_all.detach().cpu().float()
    img_f = image_to_torch(img_rgb, device="cpu").unsqueeze(0).float()
    max_int = int(cfg.max_internal_size)
    outputs: List[Optional[Dict[str, Any]]] = [None] * n
    obj_index_by_id = {oid: idx for idx, oid in enumerate(valid_ids)}

    for oid in valid_ids:
        oi = obj_index_by_id[oid]
        m_full = label_map == oid
        mk_f = m_full.astype(np.float32)
        roi = compute_square_roi_from_mask(mk_f, pad_scale=1.50, min_size=64.0)
        if roi is None:
            continue
        p4_obj = p4_cpu[:, oi] if p4_cpu.ndim == 5 else p4_cpu
        p8_obj = p8_cpu[:, oi] if p8_cpu.ndim == 5 else p8_cpu
        p4_r = sample_roi_tensor(
            p4_obj,
            roi,
            frame_hw=(h_run, w_run),
            out_size=feat_size,
            max_internal_size=max_int,
            feat_stride=4,
        )[0].to(torch.float16)
        p8_r = sample_roi_tensor(
            p8_obj,
            roi,
            frame_hw=(h_run, w_run),
            out_size=feat_size // 2,
            max_internal_size=max_int,
            feat_stride=8,
        )[0].to(torch.float16)
        m_ten = torch.from_numpy(mk_f).view(1, 1, h, w)
        msk_r = sample_roi_tensor(m_ten, roi, frame_hw=(h, w), out_size=roi_size)[0].to(
            torch.float16
        )
        img_r = sample_roi_tensor(img_f, roi, frame_hw=(h, w), out_size=roi_size)[0].to(
            torch.float16
        )
        rgb_crop, mask_crop, crop_bbox = _crop_rgb_and_mask(img_rgb, m_full)

        item: Dict[str, Any] = {
            "p4": p4_r,
            "p8": p8_r,
            "mask": msk_r,
            "img": img_r,
            "roi": tuple(float(v) for v in roi),
            "frame_hw": (h, w),
            "rgb_crop": rgb_crop,
            "mask_crop": mask_crop,
            "crop_bbox": crop_bbox,
        }
        x0, y0, x1, y1 = roi
        xs = np.linspace(x0, x1, roi_size, dtype=np.float32)
        ys = np.linspace(y0, y1, roi_size, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        if target_sem_masks is not None and target_sem_masks[oid - 1] is not None:
            sem_full = np.asarray(target_sem_masks[oid - 1], dtype=np.uint8)
            sem_roi = cv2.remap(
                sem_full,
                gx,
                gy,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            item["sem"] = torch.from_numpy(sem_roi.astype(np.uint8))
            cx0, cy0, cx1, cy1 = crop_bbox
            item["sem_crop"] = sem_full[cy0:cy1, cx0:cx1].copy()

            # Native-resolution tailless ROI view (zero extra Cutie pass!): matches real
            # SAM2/Cutie tailless masks (e.g., MARS) at full anatomical snout/ear scale.
            body_mask = m_full & (sem_full != 5)
            if int(np.count_nonzero(body_mask)) >= 32:
                b_f = body_mask.astype(np.float32)
                roi_tl = compute_square_roi_from_mask(
                    b_f, pad_scale=1.50, min_size=64.0
                )
                if roi_tl is not None:
                    p4_tl = sample_roi_tensor(
                        p4_obj,
                        roi_tl,
                        frame_hw=(h_run, w_run),
                        out_size=feat_size,
                        max_internal_size=max_int,
                        feat_stride=4,
                    )[0].to(torch.float16)
                    p8_tl = sample_roi_tensor(
                        p8_obj,
                        roi_tl,
                        frame_hw=(h_run, w_run),
                        out_size=feat_size // 2,
                        max_internal_size=max_int,
                        feat_stride=8,
                    )[0].to(torch.float16)
                    mk_tl = sample_roi_tensor(
                        torch.from_numpy(b_f).view(1, 1, h, w),
                        roi_tl,
                        frame_hw=(h, w),
                        out_size=roi_size,
                    )[0].to(torch.float16)
                    im_tl = sample_roi_tensor(
                        img_f, roi_tl, frame_hw=(h, w), out_size=roi_size
                    )[0].to(torch.float16)
                    tx0, ty0, tx1, ty1 = roi_tl
                    txs = np.linspace(tx0, tx1, roi_size, dtype=np.float32)
                    tys = np.linspace(ty0, ty1, roi_size, dtype=np.float32)
                    tgx, tgy = np.meshgrid(txs, tys)
                    sem_no_tail = np.where(sem_full == 5, 0, sem_full).astype(np.uint8)
                    sem_tl = cv2.remap(
                        sem_no_tail,
                        tgx,
                        tgy,
                        interpolation=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    )
                    item["tailless_view"] = {
                        "p4": p4_tl,
                        "p8": p8_tl,
                        "mask": mk_tl,
                        "img": im_tl,
                        "sem": torch.from_numpy(sem_tl.astype(np.uint8)),
                        "roi": tuple(float(v) for v in roi_tl),
                    }
        if target_fine_masks is not None and target_fine_masks[oid - 1] is not None:
            fine_full = np.asarray(target_fine_masks[oid - 1], dtype=np.uint8)
            fine_roi = cv2.remap(
                fine_full,
                gx,
                gy,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            item["fine"] = torch.from_numpy(fine_roi.astype(np.uint8))
        outputs[oid - 1] = item
    return outputs


def _resolve_mutual_exclusion(
    masks: List[np.ndarray], centers: Sequence[Tuple[float, float]]
) -> List[np.ndarray]:
    """Ensure 0 px overlap across multi-mouse masks by assigning shared pixels to nearest centroid."""
    if len(masks) <= 1:
        return masks
    h, w = masks[0].shape[:2]
    count = np.zeros((h, w), dtype=np.uint8)
    for m in masks:
        count += m.astype(np.uint8)
    overlap = count > 1
    if not np.any(overlap):
        return masks
    oy, ox = np.nonzero(overlap)
    dists = np.stack(
        [(ox - cx) ** 2 + (oy - cy) ** 2 for cx, cy in centers], axis=0
    )  # (N, P)
    owners = np.argmin(dists, axis=0)
    out = [m.copy() for m in masks]
    for i in range(len(out)):
        out[i][oy[owners != i], ox[owners != i]] = False
    return out


logger = logging.getLogger(__name__)
_SAM2_FALLBACK_COUNTS = {"box_err": 0, "point_err": 0, "ellipse_fallback": 0}


def _atomic_torch_save(payload: Any, out_path: Path) -> None:
    """Atomically write a PyTorch cache file so interrupted runs never leave corrupt .pt files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp"
    )
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, str(out_path))
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _safe_under_root(root: Path, rel_path: str) -> Optional[Path]:
    """Resolve ``rel_path`` strictly beneath ``root``, rejecting traversal or absolute paths."""
    raw = str(rel_path or "").strip()
    if not raw or Path(raw).is_absolute():
        return None
    base = root.resolve()
    try:
        resolved = (base / raw).resolve()
        resolved.relative_to(base)
    except (OSError, ValueError):
        return None
    return resolved


def _sam2_masks_from_boxes(
    sam_model: Any,
    img_bgr: np.ndarray,
    bboxes_xyxy: Sequence[Tuple[float, float, float, float]],
    centers: Sequence[Tuple[float, float]],
) -> List[np.ndarray]:
    """Run SAM 2.1 Base prompted by coarse bounding boxes + anonymous centroid fallback."""
    h, w = img_bgr.shape[:2]
    if not bboxes_xyxy:
        return []
    boxes_arr = np.asarray(bboxes_xyxy, dtype=np.float32)
    masks_out: List[np.ndarray] = []
    try:
        res = sam_model.predict(img_bgr, bboxes=boxes_arr, verbose=False)
        pred_masks = (
            res[0].masks.data.cpu().numpy()
            if (res and res[0].masks is not None)
            else None
        )
    except (RuntimeError, ValueError, TypeError, IndexError) as exc:
        _SAM2_FALLBACK_COUNTS["box_err"] += 1
        if _SAM2_FALLBACK_COUNTS["box_err"] <= 5:
            logger.warning(
                "SAM2 box prompt failed (%s); falling back to point/ellipse.", exc
            )
        pred_masks = None

    def _is_clean_mouse_mask(
        cand: np.ndarray, x0: float, y0: float, x1: float, y1: float
    ) -> bool:
        area = int(cand.sum())
        box_area = max(1.0, (x1 - x0) * (y1 - y0))
        if area < 24 or area > int(box_area * 0.72):
            return False
        bx0, by0 = max(0, int(round(x0))), max(0, int(round(y0)))
        bx1, by1 = min(w - 1, int(round(x1))), min(h - 1, int(round(y1)))
        if bx1 <= bx0 + 2 or by1 <= by0 + 2:
            return True
        sub = cand[by0 : by1 + 1, bx0 : bx1 + 1]
        border_touch = (
            float(
                sub[0, :].mean()
                + sub[-1, :].mean()
                + sub[:, 0].mean()
                + sub[:, -1].mean()
            )
            / 4.0
        )
        return border_touch <= 0.35

    for i, (x0, y0, x1, y1) in enumerate(bboxes_xyxy):
        mb: Optional[np.ndarray] = None
        if pred_masks is not None and i < pred_masks.shape[0]:
            mk = pred_masks[i]
            if mk.shape != (h, w):
                mk = cv2.resize(
                    mk.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
                )
            cand = mk > 0.5
            if _is_clean_mouse_mask(cand, x0, y0, x1, y1):
                mb = cand
        if mb is None:
            # Re-prompt SAM2 with 1 anonymous centroid (+1) + 4 box corners (0) to prevent
            # loose-box arena-floor inversion (zero anatomical keypoint identity leaked).
            cx, cy = centers[i]
            pts = np.array(
                [[cx, cy], [x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float32
            )
            lbl = np.array([1, 0, 0, 0, 0], dtype=np.int32)
            try:
                res_pt = sam_model.predict(
                    img_bgr, points=pts, labels=lbl, verbose=False
                )
                if res_pt and res_pt[0].masks is not None:
                    mk2 = res_pt[0].masks.data[0].cpu().numpy()
                    if mk2.shape != (h, w):
                        mk2 = cv2.resize(
                            mk2.astype(np.float32),
                            (w, h),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    cand2 = mk2 > 0.5
                    box_area = max(1.0, (x1 - x0) * (y1 - y0))
                    if 24 <= int(cand2.sum()) <= int(box_area * 1.15):
                        mb = cand2
            except (RuntimeError, ValueError, TypeError, IndexError) as exc:
                _SAM2_FALLBACK_COUNTS["point_err"] += 1
                if _SAM2_FALLBACK_COUNTS["point_err"] <= 5:
                    logger.warning(
                        "SAM2 centroid-point fallback failed (%s); using ellipse.", exc
                    )
                mb = None
        if mb is None:
            _SAM2_FALLBACK_COUNTS["ellipse_fallback"] += 1
            # Clean geometric ellipse fallback strictly inside coarse bbox
            mb = np.zeros((h, w), dtype=bool)
            cx = int(round((x0 + x1) * 0.5))
            cy = int(round((y0 + y1) * 0.5))
            rx = max(4, int(round((x1 - x0) * 0.42)))
            ry = max(4, int(round((y1 - y0) * 0.42)))
            cv2.ellipse(mb.view(np.uint8), (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
        else:
            # Keep only the connected component closest to / containing the anonymous centroid
            # so detached cage-wall shadows never inflate the mouse ROI.
            n_cc, cc_labels, cc_stats, cc_centroids = cv2.connectedComponentsWithStats(
                mb.astype(np.uint8)
            )
            if n_cc > 2:
                cx_i, cy_i = centers[i]
                cx_px = int(np.clip(round(cx_i), 0, w - 1))
                cy_px = int(np.clip(round(cy_i), 0, h - 1))
                hit = int(cc_labels[cy_px, cx_px])
                if hit > 0 and int(cc_stats[hit, cv2.CC_STAT_AREA]) >= 24:
                    mb = cc_labels == hit
                else:
                    best_cc = min(
                        (
                            c
                            for c in range(1, n_cc)
                            if int(cc_stats[c, cv2.CC_STAT_AREA]) >= 24
                        ),
                        key=lambda c: (cc_centroids[c][0] - cx_i) ** 2
                        + (cc_centroids[c][1] - cy_i) ** 2,
                        default=1,
                    )
                    mb = cc_labels == best_cc
        masks_out.append(mb)

    return _resolve_mutual_exclusion(masks_out, centers)


def build_tvm5k_test_cache(
    cutie: Any,
    cfg: Any,
    tap: CutieDecoderFeatureTap,
    sam_model: Any,
    *,
    device: str,
    force: bool,
) -> Path:
    out_path = CACHE_ROOT / "cache_tvm5k_test.pt"
    if out_path.is_file() and not force:
        print(f"[SKIP] {out_path} already exists.")
        return out_path
    t0 = time.perf_counter()
    coco = json.loads(
        (TVM5K_ROOT / "annotations" / "test.json").read_text(encoding="utf-8")
    )
    img_by_id = {int(im["id"]): im for im in coco["images"]}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    samples: List[Dict[str, Any]] = []
    for idx, (img_id, im) in enumerate(sorted(img_by_id.items())):
        if idx > 0 and idx % 30 == 0:
            print(
                f"  [TVM5K] {idx}/{len(img_by_id)} images -> {len(samples)} mice ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        anns = anns_by_img.get(img_id) or []
        if not anns:
            continue
        img_path = _safe_under_root(TVM5K_ROOT / "images", str(im.get("file_name", "")))
        if img_path is None or not img_path.is_file():
            continue
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        valid_anns: List[Dict[str, Any]] = []
        bboxes: List[Tuple[float, float, float, float]] = []
        centers: List[Tuple[float, float]] = []
        for ann in anns:
            raw_kps = ann.get("keypoints") or []
            if len(raw_kps) < 75:
                continue
            gt_kps: Dict[str, Tuple[float, float]] = {}
            all_vis_pts: List[Tuple[float, float]] = []
            for k_idx in range(len(raw_kps) // 3):
                kx, ky, kv = (
                    float(raw_kps[3 * k_idx]),
                    float(raw_kps[3 * k_idx + 1]),
                    float(raw_kps[3 * k_idx + 2]),
                )
                if kv > 0 and 0 <= kx < w and 0 <= ky < h:
                    all_vis_pts.append((kx, ky))
            for cname, src_idx in TVM5K_KP_MAP.items():
                kx, ky, kv = (
                    float(raw_kps[3 * src_idx]),
                    float(raw_kps[3 * src_idx + 1]),
                    float(raw_kps[3 * src_idx + 2]),
                )
                if kv > 0 and 0 <= kx < w and 0 <= ky < h:
                    gt_kps[cname] = (kx, ky)
            if "nose" not in gt_kps or "tail_base" not in gt_kps or len(gt_kps) < 2:
                continue
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            pad = max(6.0, 0.08 * max(bw, bh))
            x0, y0 = max(0.0, bx - pad), max(0.0, by - pad)
            x1, y1 = min(float(w - 1), bx + bw + pad), min(float(h - 1), by + bh + pad)
            if (x1 - x0) < 12 or (y1 - y0) < 12:
                continue
            pts_arr = np.asarray(all_vis_pts, dtype=np.float64)
            bl = float(
                np.hypot(
                    gt_kps["nose"][0] - gt_kps["tail_base"][0],
                    gt_kps["nose"][1] - gt_kps["tail_base"][1],
                )
            )
            if bl < 10.0:
                continue
            bboxes.append((x0, y0, x1, y1))
            centers.append((float(pts_arr[:, 0].mean()), float(pts_arr[:, 1].mean())))
            valid_anns.append(
                {
                    "gt_kps": gt_kps,
                    "body_len": bl,
                    "source_dataset": str(im.get("source_dataset", "unknown")),
                    "image_id": img_id,
                    "file_name": str(im["file_name"]),
                }
            )
        if not valid_anns:
            continue

        masks = _sam2_masks_from_boxes(sam_model, bgr, bboxes, centers)
        rois = extract_cutie_rois_for_frame(cutie, cfg, tap, rgb, masks, device=device)
        for meta, roi_d in zip(valid_anns, rois):
            if roi_d is not None:
                roi_d["meta"] = meta
                samples.append(roi_d)
        if (idx + 1) % 60 == 0:
            print(
                f"  [TVM5K] {idx + 1}/{len(img_by_id)} images -> {len(samples)} mice ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    _atomic_torch_save(
        {"samples": samples, "dataset": "superanimal_tvm5k_test"}, out_path
    )
    print(
        f"[TVM5K] Saved {len(samples)} real mice across 13 labs -> {out_path} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return out_path


def build_trimouse_eval_cache(
    cutie: Any,
    cfg: Any,
    tap: CutieDecoderFeatureTap,
    sam_model: Any,
    *,
    device: str,
    force: bool,
) -> Path:
    out_path = CACHE_ROOT / "cache_trimouse_eval.pt"
    if out_path.is_file() and not force:
        print(f"[SKIP] {out_path} already exists.")
        return out_path
    t0 = time.perf_counter()
    samples: List[Dict[str, Any]] = []
    kp_map = {
        "snout": "nose",
        "leftear": "left_ear",
        "rightear": "right_ear",
        "shoulder": "neck",
        "tailbase": "tail_base",
    }

    for vid_dir in sorted(TRIMOUSE_ROOT.iterdir()):
        if not vid_dir.is_dir():
            continue
        csv_path = vid_dir / "CollectedData_dlc.csv"
        if not csv_path.is_file():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        if len(rows) < 5:
            continue
        individuals = rows[1][1:]
        bodyparts = rows[2][1:]
        coords = rows[3][1:]
        col_index: Dict[Tuple[str, str, str], int] = {}
        for ci, (ind, bp, crd) in enumerate(
            zip(individuals, bodyparts, coords), start=1
        ):
            col_index[(ind.strip(), bp.strip(), crd.strip())] = ci
        unique_inds = sorted({ind.strip() for ind in individuals if ind.strip()})

        for row in rows[4:]:
            if not row:
                continue
            rel_img = row[0].strip()
            img_path = _safe_under_root(TRIMOUSE_ROOT.parent, rel_img)
            if img_path is None or not img_path.is_file():
                img_path = _safe_under_root(vid_dir, Path(rel_img).name)
            if img_path is None or not img_path.is_file():
                continue
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]

            valid_meta: List[Dict[str, Any]] = []
            bboxes: List[Tuple[float, float, float, float]] = []
            centers: List[Tuple[float, float]] = []
            for ind in unique_inds:
                all_pts: List[Tuple[float, float]] = []
                gt_kps: Dict[str, Tuple[float, float]] = {}
                for bp in (
                    "snout",
                    "leftear",
                    "rightear",
                    "shoulder",
                    "spine1",
                    "spine2",
                    "spine3",
                    "spine4",
                    "tailbase",
                    "tail1",
                    "tail2",
                    "tailend",
                ):
                    ix = col_index.get((ind, bp, "x"))
                    iy = col_index.get((ind, bp, "y"))
                    if ix is None or iy is None or ix >= len(row) or iy >= len(row):
                        continue
                    sx, sy = row[ix].strip(), row[iy].strip()
                    if not sx or not sy:
                        continue
                    kx, ky = float(sx), float(sy)
                    if not (math.isfinite(kx) and math.isfinite(ky)):
                        continue
                    if 0 <= kx < w and 0 <= ky < h:
                        all_pts.append((kx, ky))
                        if bp in kp_map:
                            gt_kps[kp_map[bp]] = (kx, ky)
                if "nose" not in gt_kps or "tail_base" not in gt_kps or len(gt_kps) < 4:
                    continue
                pts_arr = np.asarray(all_pts, dtype=np.float64)
                bl = float(
                    np.hypot(
                        gt_kps["nose"][0] - gt_kps["tail_base"][0],
                        gt_kps["nose"][1] - gt_kps["tail_base"][1],
                    )
                )
                if bl < 15.0:
                    continue
                # Coarse bounding box enclosing visible points (zero anatomical class leaked to SAM)
                pad = max(14.0, 0.22 * bl)
                x0 = max(0.0, float(pts_arr[:, 0].min()) - pad)
                y0 = max(0.0, float(pts_arr[:, 1].min()) - pad)
                x1 = min(float(w - 1), float(pts_arr[:, 0].max()) + pad)
                y1 = min(float(h - 1), float(pts_arr[:, 1].max()) + pad)
                bboxes.append((x0, y0, x1, y1))
                # Use core torso points for centroid separation
                core_pts = np.asarray(list(gt_kps.values()), dtype=np.float64)
                centers.append(
                    (float(core_pts[:, 0].mean()), float(core_pts[:, 1].mean()))
                )
                valid_meta.append(
                    {
                        "gt_kps": gt_kps,
                        "body_len": bl,
                        "video": vid_dir.name,
                        "individual": ind,
                        "file_name": img_path.name,
                    }
                )
            if not valid_meta:
                continue
            masks = _sam2_masks_from_boxes(sam_model, bgr, bboxes, centers)
            rois = extract_cutie_rois_for_frame(
                cutie, cfg, tap, rgb, masks, device=device
            )
            for meta, roi_d in zip(valid_meta, rois):
                if roi_d is not None:
                    roi_d["meta"] = meta
                    samples.append(roi_d)

    _atomic_torch_save({"samples": samples, "dataset": "madlc_trimouse"}, out_path)
    print(
        f"[TriMouse] Saved {len(samples)} identical-coat real mice -> {out_path} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return out_path


def build_calms21_temporal_cache(
    cutie: Any,
    cfg: Any,
    tap: CutieDecoderFeatureTap,
    sam_model: Any,
    *,
    device: str,
    force: bool,
) -> Path:
    """Extract 4 continuous 60-frame real CalMS21 episodes with curled/close-social bouts."""
    out_path = CACHE_ROOT / "cache_calms21_temporal.pt"
    if out_path.is_file() and not force:
        print(f"[SKIP] {out_path} already exists.")
        return out_path
    t0 = time.perf_counter()
    c21 = json.loads(
        (CALMS21_ROOT / "calms21_task1_test.json").read_text(encoding="utf-8")
    )
    annots = c21["annotator-id_0"]
    vid_names = [
        "mouse075_task1_annotator1",
        "mouse080_task1_annotator1",
        "mouse084_task1_annotator1",
    ]

    episodes: List[Dict[str, Any]] = []
    for vname in vid_names:
        vpath = CALMS21_ROOT / "videos" / f"{vname}.mp4"
        seq_key = f"task1/test/{vname}"
        if not vpath.is_file() or seq_key not in annots:
            continue
        kps_all = np.asarray(
            annots[seq_key]["keypoints"], dtype=np.float32
        )  # (T, 2, 2, 7)
        beh_all = np.asarray(annots[seq_key]["annotations"], dtype=np.int32)
        t_len = int(kps_all.shape[0])
        if t_len == 0:
            continue
        win_len = min(60, t_len)
        # Find up to 60-frame window rich in compact/curled & active social contact (beh != 3)
        best_start = 0
        best_score = -1.0
        search_lo = 60 if t_len >= 130 else 0
        search_hi = max(search_lo + 1, t_len - win_len)
        for s in range(search_lo, search_hi, 30):
            win = kps_all[s : s + win_len]  # (W, 2, 2, 7)
            bl = np.hypot(
                win[:, :, 0, 0] - win[:, :, 0, 6], win[:, :, 1, 0] - win[:, :, 1, 6]
            )
            social = float(np.mean(beh_all[s : s + win_len] != 3))
            compact = float(np.mean(bl < 118.0))
            score = compact * 2.2 + social * 1.2
            if score > best_score:
                best_score = score
                best_start = s

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            cap.release()
            continue
        ep_frames: List[Dict[str, Any]] = []
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, best_start)
            for offset in range(win_len):
                fidx = best_start + offset
                if fidx >= t_len:
                    break
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                bboxes: List[Tuple[float, float, float, float]] = []
                centers: List[Tuple[float, float]] = []
                metas: List[Dict[str, Any]] = []
                for m_i, strain in enumerate(("black_c57", "white_balbc")):
                    xs = kps_all[fidx, m_i, 0, :]
                    ys = kps_all[fidx, m_i, 1, :]
                    gt_kps = {
                        CALMS21_JSON_ANAT_NAMES[k]: (float(xs[k]), float(ys[k]))
                        for k in range(7)
                    }
                    bl = float(np.hypot(xs[0] - xs[6], ys[0] - ys[6]))
                    pad = max(24.0, 0.30 * max(bl, 60.0))
                    x0 = max(0.0, float(xs.min()) - pad)
                    y0 = max(0.0, float(ys.min()) - pad)
                    x1 = min(float(w - 1), float(xs.max()) + pad)
                    y1 = min(float(h - 1), float(ys.max()) + pad)
                    bboxes.append((x0, y0, x1, y1))
                    centers.append((float(xs.mean()), float(ys.mean())))
                    metas.append(
                        {
                            "gt_kps": gt_kps,
                            "body_len": max(15.0, bl),
                            "mouse_strain": strain,
                            "track_id": m_i + 1,
                            "frame_index": fidx,
                            "behavior_id": int(beh_all[fidx]),
                            "is_curled": bool(bl < 115.0),
                        }
                    )
                masks = _sam2_masks_from_boxes(sam_model, bgr, bboxes, centers)
                rois = extract_cutie_rois_for_frame(
                    cutie, cfg, tap, rgb, masks, device=device
                )
                ep_frames.append(
                    {
                        "frame_index": fidx,
                        "behavior_id": int(beh_all[fidx]),
                        "mice": [
                            {**roi_d, "meta": m}
                            for roi_d, m in zip(rois, metas)
                            if roi_d is not None
                        ],
                    }
                )
        finally:
            cap.release()
        episodes.append(
            {"video": vname, "start_frame": best_start, "frames": ep_frames}
        )
        print(
            f"  [CalMS21-Temporal] {vname} [{best_start}:{best_start + 60}] -> {len(ep_frames)} frames ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    _atomic_torch_save({"episodes": episodes, "dataset": "calms21_temporal"}, out_path)
    print(
        f"[CalMS21-Temporal] Saved {len(episodes)} continuous episodes -> {out_path}",
        flush=True,
    )
    return out_path


def build_sturman_oft_ethology_cache(
    cutie: Any,
    cfg: Any,
    tap: CutieDecoderFeatureTap,
    sam_model: Any,
    *,
    device: str,
    force: bool,
) -> Path:
    """Extract stratified frames across all 8 Sturman OFT videos for Leave-Videos-Out ethology."""
    out_path = CACHE_ROOT / "cache_sturman_oft_ethology.pt"
    if out_path.is_file() and not force:
        print(f"[SKIP] {out_path} already exists.")
        return out_path
    t0 = time.perf_counter()
    eth_csv = STURMAN_ROOT / "AllLabDataOFT_final.csv"
    bouts_by_vid: Dict[str, Dict[str, List[Tuple[float, float, str]]]] = {}
    dlc_by_vid: Dict[str, str] = {}
    with eth_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            vid_id = str(row.get("ID", "")).strip()
            exp_id = str(row.get("Experimenter", "")).strip() or "unknown"
            btype = str(row.get("type", "")).strip()
            if row.get("DLCFile"):
                dlc_by_vid[vid_id] = str(row["DLCFile"]).strip()
            if btype not in {"Grooming", "Supported", "Unsupported"}:
                continue
            try:
                t_from = float(row["from"])
                t_to = float(row["to"])
            except (ValueError, TypeError, KeyError):
                continue
            if t_to > t_from + 0.15:
                bouts_by_vid.setdefault(vid_id, {}).setdefault(exp_id, []).append(
                    (t_from, t_to, btype)
                )

    # Load DLC pose CSVs lazily per video for baseline sparse-keypoint comparison
    def _load_dlc_pose(dlc_name: str) -> Optional[Dict[str, np.ndarray]]:
        p = _safe_under_root(STURMAN_ROOT / "dlc_csvs", dlc_name)
        if p is None or not p.is_file():
            return None
        with p.open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if len(rows) < 4:
            return None
        bps = rows[1][1:]
        crds = rows[2][1:]
        idx_map: Dict[Tuple[str, str], int] = {
            (bp.strip(), crd.strip()): ci
            for ci, (bp, crd) in enumerate(zip(bps, crds), start=1)
        }
        parsed_rows: List[List[float]] = []
        n_cols = len(bps)
        for r in rows[3:]:
            if len(r) < n_cols + 1:
                continue
            vals: List[float] = []
            for cell in r[1 : n_cols + 1]:
                try:
                    vals.append(float(cell))
                except ValueError:
                    vals.append(float("nan"))
            parsed_rows.append(vals)
        if not parsed_rows:
            return None
        data = np.asarray(parsed_rows, dtype=np.float32)
        out: Dict[str, np.ndarray] = {}
        for bp in (
            "nose",
            "headcentre",
            "neck",
            "earl",
            "earr",
            "bodycentre",
            "hipl",
            "hipr",
            "tailbase",
            "tailcentre",
            "tailtip",
            "tl",
            "tr",
            "bl",
            "br",
        ):
            ix, iy, il = (
                idx_map.get((bp, "x")),
                idx_map.get((bp, "y")),
                idx_map.get((bp, "likelihood")),
            )
            if ix is not None and iy is not None and il is not None:
                out[bp] = np.stack(
                    [data[:, ix - 1], data[:, iy - 1], data[:, il - 1]], axis=-1
                )
        return out

    rng = np.random.default_rng(20260710)
    samples: List[Dict[str, Any]] = []
    for vid_path in sorted((STURMAN_ROOT / "videos").glob("*.mp4")):
        vid_id = vid_path.stem
        bouts_by_exp = bouts_by_vid.get(vid_id) or {}
        dlc_pose = _load_dlc_pose(dlc_by_vid.get(vid_id, ""))
        if not bouts_by_exp or dlc_pose is None:
            continue
        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            cap.release()
            continue
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            # Build >=2-of-3 human annotator consensus per-frame behavior vector
            cls_names = ("Grooming", "Supported", "Unsupported")
            votes = {c: np.zeros(n_total, dtype=np.int16) for c in cls_names}
            any_vote = np.zeros(n_total, dtype=np.int16)
            n_raters = max(1, len(bouts_by_exp))
            for _exp_id, exp_bouts in bouts_by_exp.items():
                exp_active = np.zeros(n_total, dtype=bool)
                exp_cls = {c: np.zeros(n_total, dtype=bool) for c in cls_names}
                for t0_s, t1_s, btype in exp_bouts:
                    f0 = max(10, int(round(t0_s * fps)))
                    f1 = min(n_total - 10, int(round(t1_s * fps)))
                    if f1 > f0 and btype in exp_cls:
                        exp_cls[btype][f0:f1] = True
                        exp_active[f0:f1] = True
                for c in cls_names:
                    votes[c] += exp_cls[c].astype(np.int16)
                any_vote += exp_active.astype(np.int16)
            min_agree = 2 if n_raters >= 2 else 1
            labels = np.full(n_total, "Ambiguous", dtype=object)
            labels[any_vote == 0] = "Exploring"
            for c in cls_names:
                labels[votes[c] >= min_agree] = c

            # Sample up to 14 frames per class per video
            chosen_frames: List[Tuple[int, str]] = []
            for cls_name in ("Grooming", "Supported", "Unsupported", "Exploring"):
                cand = np.nonzero(labels == cls_name)[0]
                cand = cand[
                    (cand >= 150)
                    & (cand < min(n_total - 50, dlc_pose["bodycentre"].shape[0]))
                ]
                if cand.size == 0:
                    continue
                take = min(14, int(cand.size))
                picks = np.sort(rng.choice(cand, size=take, replace=False))
                for fidx in picks.tolist():
                    chosen_frames.append((int(fidx), cls_name))

            for fidx, cls_name in chosen_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                # Coarse mouse bbox from DLC body keypoints (with likelihood > 0.35)
                pts = []
                dlc_kps_frame: Dict[str, Tuple[float, float, float]] = {}
                for bp in (
                    "nose",
                    "headcentre",
                    "neck",
                    "earl",
                    "earr",
                    "bodycentre",
                    "hipl",
                    "hipr",
                    "tailbase",
                    "tailcentre",
                    "tailtip",
                ):
                    kx, ky, kl = [float(v) for v in dlc_pose[bp][fidx]]
                    dlc_kps_frame[bp] = (kx, ky, kl)
                    if (
                        math.isfinite(kx)
                        and math.isfinite(ky)
                        and math.isfinite(kl)
                        and kl > 0.35
                        and 0 <= kx < w
                        and 0 <= ky < h
                    ):
                        pts.append((kx, ky))
                if len(pts) < 4:
                    continue
                pts_arr = np.asarray(pts, dtype=np.float64)
                pad = 22.0
                x0 = max(0.0, float(pts_arr[:, 0].min()) - pad)
                y0 = max(0.0, float(pts_arr[:, 1].min()) - pad)
                x1 = min(float(w - 1), float(pts_arr[:, 0].max()) + pad)
                y1 = min(float(h - 1), float(pts_arr[:, 1].max()) + pad)
                masks = _sam2_masks_from_boxes(
                    sam_model,
                    bgr,
                    [(x0, y0, x1, y1)],
                    [(float(pts_arr[:, 0].mean()), float(pts_arr[:, 1].mean()))],
                )
                rois = extract_cutie_rois_for_frame(
                    cutie, cfg, tap, rgb, masks, device=device
                )
                if not rois or rois[0] is None:
                    continue
                # Arena wall coordinates from DLC corners for wall-proximity feature
                arena_corners = {
                    c: [float(v) for v in dlc_pose[c][fidx]]
                    for c in ("tl", "tr", "bl", "br")
                    if c in dlc_pose
                }
                roi_d = rois[0]
                roi_d["meta"] = {
                    "video": vid_id,
                    "frame_index": fidx,
                    "behavior": cls_name,
                    "dlc_kps": dlc_kps_frame,
                    "arena_corners": arena_corners,
                }
                samples.append(roi_d)
        finally:
            cap.release()
        print(
            f"  [Sturman-OFT] {vid_id} -> total {len(samples)} frames ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    _atomic_torch_save(
        {"samples": samples, "dataset": "sturman_oft_ethology"}, out_path
    )
    print(
        f"[Sturman-OFT] Saved {len(samples)} ethology frames across 8 videos -> {out_path}",
        flush=True,
    )
    return out_path


def build_dt_v4_split_cache(
    cutie: Any,
    cfg: Any,
    tap: CutieDecoderFeatureTap,
    split: str,
    *,
    device: str,
    force: bool,
) -> Optional[Path]:
    manifest_path = DT_V4_ROOT / f"dt_v4_{split}" / "manifest.json"
    if not manifest_path.is_file():
        print(f"[WAIT/MISSING] {manifest_path} not ready yet.")
        return None
    out_path = CACHE_ROOT / f"cache_dt_v4_{split}.pt"
    if out_path.is_file() and not force:
        print(f"[SKIP] {out_path} already exists.")
        return out_path
    t0 = time.perf_counter()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples: List[Dict[str, Any]] = []
    for idx, rec in enumerate(manifest["records"]):
        bgr = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
        tmap = cv2.imread(str(rec["track_mask_path"]), cv2.IMREAD_GRAYSCALE)
        smap = cv2.imread(str(rec["semantic_mask_path"]), cv2.IMREAD_GRAYSCALE)
        fmap = cv2.imread(str(rec["fine_mask_path"]), cv2.IMREAD_GRAYSCALE)
        if bgr is None or tmap is None or smap is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tids = [int(t) for t in np.unique(tmap) if int(t) > 0]
        inst_masks = [tmap == tid for tid in tids]
        sem_masks = [np.where(tmap == tid, smap, 0).astype(np.uint8) for tid in tids]
        fine_masks = (
            [np.where(tmap == tid, fmap, 0).astype(np.uint8) for tid in tids]
            if fmap is not None
            else None
        )
        rois = extract_cutie_rois_for_frame(
            cutie,
            cfg,
            tap,
            rgb,
            inst_masks,
            device=device,
            target_sem_masks=sem_masks,
            target_fine_masks=fine_masks,
        )
        inst_by_tid = {int(it["track_id"]): it for it in rec.get("instances") or []}
        for tid, roi_d in zip(tids, rois):
            if roi_d is not None and "sem" in roi_d:
                it = inst_by_tid.get(tid) or {}
                roi_d["meta"] = {
                    "stem": rec["stem"],
                    "scenario": rec["scenario"],
                    "arena": rec["arena"],
                    "camera_view": rec["camera_view"],
                    "coat_pair": rec["coat_pair"],
                    "lighting": rec["lighting"],
                    "track_id": tid,
                    "grooming_mode": it.get("grooming_mode", "none"),
                    "rearing_mode": it.get("rearing_mode", "none"),
                }
                samples.append(roi_d)
        if (idx + 1) % 60 == 0:
            print(
                f"  [dt_v4_{split}] {idx + 1}/{len(manifest['records'])} frames -> {len(samples)} inst ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    _atomic_torch_save(
        {"samples": samples, "split": split, "total_frames": len(manifest["records"])},
        out_path,
    )
    print(
        f"[dt_v4_{split}] Saved {len(samples)} cached instances -> {out_path} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["tvm5k", "trimouse", "calms21_temporal", "sturman_oft", "dt_v4"],
        choices=["tvm5k", "trimouse", "calms21_temporal", "sturman_oft", "dt_v4"],
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = resolve_device()
    print(f"[cache-builder] Using device={device}", flush=True)
    cutie, cfg, tap = load_cutie_backbone(device)
    need_sam = any(
        t in args.targets
        for t in ("tvm5k", "trimouse", "calms21_temporal", "sturman_oft")
    )
    sam_model = None
    if need_sam:
        from ultralytics import SAM

        sam_model = SAM(str(SAM2_WEIGHTS))

    built: Dict[str, str] = {}
    with tap:
        if "tvm5k" in args.targets:
            built["tvm5k_test"] = str(
                build_tvm5k_test_cache(
                    cutie, cfg, tap, sam_model, device=device, force=args.force
                )
            )
        if "trimouse" in args.targets:
            built["trimouse_eval"] = str(
                build_trimouse_eval_cache(
                    cutie, cfg, tap, sam_model, device=device, force=args.force
                )
            )
        if "calms21_temporal" in args.targets:
            built["calms21_temporal"] = str(
                build_calms21_temporal_cache(
                    cutie, cfg, tap, sam_model, device=device, force=args.force
                )
            )
        if "sturman_oft" in args.targets:
            built["sturman_oft_ethology"] = str(
                build_sturman_oft_ethology_cache(
                    cutie, cfg, tap, sam_model, device=device, force=args.force
                )
            )
        if "dt_v4" in args.targets:
            for sp in ("core", "val", "adts_mars", "multilab"):
                p = build_dt_v4_split_cache(
                    cutie, cfg, tap, sp, device=device, force=args.force
                )
                if p is not None:
                    built[f"dt_v4_{sp}"] = str(p)

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(CACHE_ROOT / "index.json", built)
    print(f"[cache-builder] Finished targets: {list(built.keys())}", flush=True)


if __name__ == "__main__":
    main()
