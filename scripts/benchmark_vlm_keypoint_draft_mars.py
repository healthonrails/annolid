#!/usr/bin/env python3
"""Reproduce and improve Kawakita (2026, arXiv:2612.13460v1) on Caltech MARS with Antigravity Neon.

Provides a fully resumable, cached evaluation harness on the standardized stratified
Caltech MARS Top-View benchmark (``output/caltech_mars_top/mars_eval_400``) covering:

1. Direct reproduction of Kawakita (2026) full-frame zero-shot MARS evaluation.
2. Controlled ablation ladder on identical paired mice:
   - ``paper_full_frame``: Full 1024x570 frame + plain-language MARS descriptions.
   - ``annolid_plain_crop``: 2x full-bleed SAM-bbox crop (pure resolution gain).
   - ``annolid_clahe_contour_crop``: 2x full-bleed crop + 55/45 luminance CLAHE
     (albino contrast enhancement) + 1 px SAM target perimeter contour + chirality prompt.
   - ``annolid_clahe_contour_rot180``: 180-deg rotated view of the same crop for
     chirality-preserving Test-Time Augmentation (TTA) self-consistency.
   - ``annolid_tta_fusion``: Confidence-weighted + chirality-audited fusion of 0-deg
     and 180-deg views with single-model geometric TTA disagreement uncertainty.
   - ``annolid_selective_vis_refine``: Selective uncertainty-gated visual self-refinement
     that overlays draft keypoints onto the crop only for uncertain instances/keypoints.
3. Reasoning-effort scaling (``low`` -> ``medium`` -> ``high`` -> ``xhigh``) and
   cross-family multi-model consensus (``gemini-4-neon-xhigh``, ``gemini-4-neon-high``,
   ``claude-opus-5-5-high``).
4. Confidence & uncertainty audit (ECE, AUROC, Spearman rho, 20%-review gain over random,
   and leave-one-frame-out 95%-precision disagreement cutoff calibration).
5. Downstream Annolid FastPose ResNet-18 training comparing Human GT vs unedited VLM vs
   Annolid-improved VLM vs 20%-uncertainty-reviewed hybrid labels on all 400 held-out mice.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

CANON_KPS: Tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "left_hip",
    "right_hip",
    "tail_base",
)
REGIMES: Tuple[str, ...] = (
    "standard_separated",
    "close_social",
    "head_implant",
    "curled_compact",
)

# True Caltech MARS overhead definitions (Segalin et al., 2021)
MARS_KP_DEFS: Dict[str, str] = {
    "nose": "Anterior tip of the mouse's snout / nose.",
    "left_ear": (
        "Center of the mouse's anatomical LEFT ear "
        "(on the mouse's left side when facing from tail toward nose)."
    ),
    "right_ear": (
        "Center of the mouse's anatomical RIGHT ear "
        "(on the mouse's right side when facing from tail toward nose)."
    ),
    "neck": (
        "Dorsal midline of the neck directly behind the base of the skull "
        "between the ears and shoulders."
    ),
    "left_hip": (
        "Left lateral side-body edge at the widest posterior flank / hip "
        "(mouse's anatomical LEFT side, ~70-75% from nose to tail base)."
    ),
    "right_hip": (
        "Right lateral side-body edge at the widest posterior flank / hip "
        "(mouse's anatomical RIGHT side, ~70-75% from nose to tail base)."
    ),
    "tail_base": "Point where the base of the tail joins the rear edge of the body.",
}


def load_stratified_mars_subset(
    mars_eval_dir: Path,
    *,
    frames_per_regime: int = 3,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select a deterministic regime-stratified subset of paired mice from mars_eval_400."""
    manifest = json.loads((mars_eval_dir / "manifest.json").read_text(encoding="utf-8"))
    by_frame: Dict[str, List[Dict[str, Any]]] = {}
    for inst in manifest["instances"]:
        by_frame.setdefault(str(inst["filename"]), []).append(inst)

    by_regime: Dict[str, List[str]] = {r: [] for r in REGIMES}
    for fn, items in sorted(by_frame.items()):
        reg = str(items[0]["regime"])
        if reg in by_regime:
            by_regime[reg].append(fn)

    rng = np.random.default_rng(int(seed))
    selected_frames: List[str] = []
    for reg in REGIMES:
        pool = sorted(by_regime[reg])
        n_pick = min(int(frames_per_regime), len(pool))
        # Always include the first canonical frame if deterministic seed=42, plus spaced picks
        if n_pick == len(pool):
            chosen = pool
        else:
            idxs = rng.choice(len(pool), size=n_pick, replace=False)
            chosen = [pool[int(i)] for i in sorted(idxs)]
        selected_frames.extend(chosen)

    instances: List[Dict[str, Any]] = []
    for fn in selected_frames:
        for inst in sorted(by_frame[fn], key=lambda d: str(d["mouse_key"])):
            instances.append(inst)
    return instances


def compute_mask_crop_box(
    mask: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    pad_ratio: float = 0.35,
    min_side: int = 140,
) -> Tuple[int, int, int, int]:
    """Compute a padded full-bleed crop box ``(cx0, cy0, cx1, cy1)`` around a mask."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0, 0, img_w, img_h
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    pad = max(int(round(pad_ratio * max(bw, bh))), 24)
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(img_w, x1 + pad), min(img_h, y1 + pad)
    if (cx1 - cx0) < min_side:
        extra = (min_side - (cx1 - cx0)) // 2 + 1
        cx0 = max(0, cx0 - extra)
        cx1 = min(img_w, cx1 + extra)
    if (cy1 - cy0) < min_side:
        extra = (min_side - (cy1 - cy0)) // 2 + 1
        cy0 = max(0, cy0 - extra)
        cy1 = min(img_h, cy1 + extra)
    return cx0, cy0, cx1, cy1


def prepare_crop_image(
    *,
    mars_eval_dir: Path,
    crop_dir: Path,
    filename: str,
    mouse_key: str,
    variant: str,
) -> Tuple[Path, Dict[str, Any]]:
    """Prepare a cached full-bleed crop image for a given variant."""
    crop_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    out_img = crop_dir / f"{stem}_{mouse_key}_{variant}.png"
    out_meta = crop_dir / f"{stem}_{mouse_key}_{variant}.json"
    if out_img.is_file() and out_meta.is_file():
        return out_img, json.loads(out_meta.read_text(encoding="utf-8"))

    img = cv2.imread(str(mars_eval_dir / "images" / filename))
    if img is None:
        raise FileNotFoundError(mars_eval_dir / "images" / filename)
    h_img, w_img = img.shape[:2]
    mask = np.load(mars_eval_dir / "masks" / f"{stem}.npz")[mouse_key]
    cx0, cy0, cx1, cy1 = compute_mask_crop_box(mask, w_img, h_img)
    crop = img[cy0:cy1, cx0:cx1].copy()
    m_crop = mask[cy0:cy1, cx0:cx1]
    ch, cw = crop.shape[:2]

    scale = 2
    up = cv2.resize(crop, (cw * scale, ch * scale), interpolation=cv2.INTER_CUBIC)
    if variant in {"clahe_contour", "clahe_contour_rot180"}:
        lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        up_clahe = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        up = cv2.addWeighted(up_clahe, 0.55, up, 0.45, 0)
        up_mask = cv2.resize(
            m_crop, (cw * scale, ch * scale), interpolation=cv2.INTER_NEAREST
        )
        contours, _ = cv2.findContours(
            (up_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(up, contours, -1, (0, 230, 255), 1, cv2.LINE_AA)

    rotated = variant == "clahe_contour_rot180"
    if rotated:
        up = cv2.rotate(up, cv2.ROTATE_180)

    cv2.imwrite(str(out_img), up)
    out = {
        "cx0": cx0,
        "cy0": cy0,
        "cx1": cx1,
        "cy1": cy1,
        "cw": cw,
        "ch": ch,
        "rotated_180": rotated,
    }
    atomic_write_json(out_meta, out)
    return out_img, out


def prepare_global_context_image(
    *,
    mars_eval_dir: Path,
    crop_dir: Path,
    filename: str,
    mouse_key: str,
    meta: Mapping[str, Any],
) -> Path:
    """Render full-frame context image with a crisp target bounding box for dual-scale prompting."""
    crop_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    out_img = crop_dir / f"{stem}_{mouse_key}_global_ctx.jpg"
    if out_img.is_file():
        return out_img
    img = cv2.imread(str(mars_eval_dir / "images" / filename))
    if img is None:
        raise FileNotFoundError(mars_eval_dir / "images" / filename)
    cx0, cy0 = int(meta["cx0"]), int(meta["cy0"])
    cx1, cy1 = int(meta["cx1"]), int(meta["cy1"])
    cv2.rectangle(img, (cx0, cy0), (cx1, cy1), (0, 230, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_img), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_img


def render_draft_overlay_for_refinement(
    *,
    base_crop_path: Path,
    meta: Mapping[str, Any],
    draft_kps_img: Mapping[str, Tuple[float, float]],
    flagged_kps: Sequence[str],
    out_path: Path,
) -> Path:
    """Draw crisp numbered/labeled draft markers on the 2x crop for visual self-refinement."""
    img = cv2.imread(str(base_crop_path))
    if img is None:
        raise FileNotFoundError(base_crop_path)
    uh, uw = img.shape[:2]
    cw = float(meta["cw"])
    ch = float(meta["ch"])
    cx0 = float(meta["cx0"])
    cy0 = float(meta["cy0"])
    flagged_set = set(flagged_kps)

    palette = {
        "nose": (0, 255, 0),
        "left_ear": (255, 160, 0),
        "right_ear": (0, 140, 255),
        "neck": (255, 255, 0),
        "left_hip": (255, 80, 220),
        "right_hip": (80, 120, 255),
        "tail_base": (0, 0, 255),
    }
    short_lbl = {
        "nose": "N",
        "left_ear": "LE",
        "right_ear": "RE",
        "neck": "NK",
        "left_hip": "LH",
        "right_hip": "RH",
        "tail_base": "TB",
    }
    # Draw light skeleton first
    edges = [
        ("nose", "left_ear"),
        ("nose", "right_ear"),
        ("nose", "neck"),
        ("neck", "left_hip"),
        ("neck", "right_hip"),
        ("neck", "tail_base"),
    ]
    pts_px: Dict[str, Tuple[int, int]] = {}
    for k, (ix, iy) in draft_kps_img.items():
        px = int(round(((ix - cx0) / max(cw, 1.0)) * uw))
        py = int(round(((iy - cy0) / max(ch, 1.0)) * uh))
        pts_px[k] = (max(0, min(uw - 1, px)), max(0, min(uh - 1, py)))
    for a, b in edges:
        if a in pts_px and b in pts_px:
            cv2.line(img, pts_px[a], pts_px[b], (200, 200, 200), 1, cv2.LINE_AA)
    for k in CANON_KPS:
        if k not in pts_px:
            continue
        x, y = pts_px[k]
        col = palette.get(k, (255, 255, 255))
        if k in flagged_set:
            cv2.circle(img, (x, y), 10, (0, 80, 255), 2, cv2.LINE_AA)
        cv2.circle(img, (x, y), 4, col, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 5, (0, 0, 0), 1, cv2.LINE_AA)
        tag = f"{short_lbl[k]}{'!' if k in flagged_set else ''}"
        cv2.putText(
            img,
            tag,
            (min(uw - 28, x + 7), max(14, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            tag,
            (min(uw - 28, x + 7), max(14, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            col,
            1,
            cv2.LINE_AA,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    return out_path


def build_prompt_for_condition(
    *,
    condition: str,
    img_path: Path,
    mouse_key: str,
    global_ctx_path: Optional[Path] = None,
    draft_norm_coords: Optional[Mapping[str, Tuple[float, float]]] = None,
    flagged_kps: Sequence[str] = (),
) -> str:
    """Build exact prompt for each benchmark condition."""
    desc = (
        "the BLACK (dark-coated C57BL/6) mouse"
        if mouse_key == "black"
        else "the WHITE (albino BALB/c) mouse"
    )
    defs_block = "\n".join(f"- {k}: {MARS_KP_DEFS[k]}" for k in CANON_KPS)

    if condition == "paper_full_frame":
        return (
            f"You MUST first call read_file on {img_path} to visually inspect the image. "
            "Do NOT call any other tools.\n"
            f"This is a Caltech MARS overhead frame (1024x570) showing two freely interacting mice. "
            f"Annotate ONLY {desc}.\n"
            "Locate all 7 anatomical keypoints in 0-1000 normalized image coordinates "
            "(x=0 left edge, x=1000 right edge, y=0 top edge, y=1000 bottom edge) and estimate "
            "confidence in [0, 1] = probability that your placement is within 10% of nose-to-tail-base "
            "length of the human consensus. Give your best estimate even if occluded.\n"
            f"{defs_block}\n"
            'Reply ONLY with valid JSON: {"keypoints": {"nose": {"x": 500, "y": 500, "confidence": 0.9}, ...}}'
        )

    if condition == "annolid_plain_crop":
        return (
            f"You MUST first call read_file on {img_path} to visually inspect the image. "
            "Do NOT call any other tools.\n"
            f"This is a 2x zoomed full-bleed overhead crop centered on {desc}. "
            "Ignore any partial neighbouring mouse near the borders.\n"
            "Locate all 7 keypoints in standard 0-1000 normalized coordinates across THIS cropped image "
            "(x=0 left edge, x=1000 right edge, y=0 top edge, y=1000 bottom edge) and estimate "
            "confidence in [0, 1] = probability that your placement is within 10% of body length "
            "of the human consensus. Give your best estimate even if curled or occluded.\n"
            f"{defs_block}\n"
            'Reply ONLY with valid JSON: {"keypoints": {"nose": {"x": 500, "y": 500, "confidence": 0.9}, ...}}'
        )

    if condition in {"annolid_clahe_contour_crop", "annolid_clahe_contour_rot180"}:
        return (
            f"You MUST first call read_file on {img_path} to visually inspect the image. "
            "Do NOT call any other tools.\n"
            f"This is a 2x zoomed, contrast-enhanced full-bleed overhead crop of {desc}. "
            "The target mouse's body silhouette is outlined by a thin yellow/cyan contour; "
            "ignore any neighbouring mouse outside that contour.\n"
            "First determine the mouse's heading vector from tail_base toward nose, and verify "
            "anatomical chirality in this dorsal top-down view: when facing the nose, left_ear "
            "and left_hip MUST lie on the mouse's anatomical LEFT side, and right_ear and right_hip "
            "on its anatomical RIGHT side.\n"
            "Report all 7 keypoints in standard 0-1000 normalized coordinates across THIS cropped image "
            "(x=0 left edge, x=1000 right edge, y=0 top edge, y=1000 bottom edge) and calibrated "
            "confidence in [0, 1] = P(error <= 10% of nose-to-tail-base length). Give your best estimate if occluded.\n"
            f"{defs_block}\n"
            'Reply ONLY with valid JSON: {"keypoints": {"nose": {"x": 500, "y": 500, "confidence": 0.9}, ...}}'
        )

    if condition == "annolid_dual_context_crop":
        return (
            "You MUST call read_file on BOTH images below in parallel to inspect them visually. "
            "Do NOT call any other tools.\n"
            f"- GLOBAL CONTEXT image (full arena with cyan box showing target mouse location, full tail, tether cable, and neighbouring mouse): {global_ctx_path}\n"
            f"- LOCAL ZOOM image (2x contrast-enhanced full-bleed crop of {desc}, outlined by a thin yellow/cyan contour): {img_path}\n\n"
            "Step 1 (Global context): Use the GLOBAL CONTEXT image to be 100% certain of the target mouse's overall head-vs-tail polarity "
            "(trace the full tail, head implant cable if present, and any mounting/overlapping neighbour).\n"
            "Step 2 (Local precision): Locate all 7 keypoints strictly in standard 0-1000 normalized coordinates across the LOCAL ZOOM image "
            "(x=0 left edge of LOCAL ZOOM, x=1000 right edge, y=0 top edge, y=1000 bottom edge). "
            "Verify anatomical chirality in dorsal top-down view (facing from tail_base toward nose, left_ear/left_hip on mouse's anatomical LEFT; right_ear/right_hip on RIGHT). "
            "Estimate confidence in [0, 1] = P(error <= 10% body length). Give your best estimate even if curled or occluded.\n"
            f"{defs_block}\n"
            'Reply ONLY with valid JSON: {"keypoints": {"nose": {"x": 500, "y": 500, "confidence": 0.9}, ...}}'
        )

    if condition == "annolid_selective_vis_refine":
        draft_lines = []
        flagged_set = set(flagged_kps)
        for k in CANON_KPS:
            if draft_norm_coords and k in draft_norm_coords:
                dx, dy = draft_norm_coords[k]
                flag = " [FLAGGED FOR REVIEW]" if k in flagged_set else ""
                draft_lines.append(f"- {k}: draft=({dx:.1f}, {dy:.1f}){flag}")
        draft_block = "\n".join(draft_lines)
        return (
            f"You MUST first call read_file on {img_path} to visually inspect the image. "
            "Do NOT call any other tools.\n"
            f"This image shows a 2x zoomed overhead crop of {desc} (outlined by a thin yellow/cyan contour) "
            "with DRAFT keypoint markers overlaid: N=nose, LE=left_ear, RE=right_ear, NK=neck, "
            "LH=left_hip, RH=right_hip, TB=tail_base. Markers circled in orange with '!' are flagged for careful review.\n"
            "Current draft 0-1000 coordinates:\n"
            f"{draft_block}\n\n"
            "Anatomical definitions:\n"
            f"{defs_block}\n\n"
            "Visually inspect EVERY overlaid dot against the mouse's actual anatomy. "
            "KEEP any dot that is already accurate (within a few pixels of the landmark), and "
            "CORRECT any dot that visibly misses the anatomical landmark or swaps left/right chirality. "
            "Return refined 0-1000 normalized coordinates across THIS image and calibrated confidence in [0, 1].\n"
            'Reply ONLY with valid JSON: {"keypoints": {"nose": {"x": 500, "y": 500, "confidence": 0.9}, ...}}'
        )

    raise ValueError(f"Unsupported condition: {condition}")


def parse_keypoints_json(
    raw_text: str,
    *,
    meta: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Parse VLM JSON response into full-image pixel coordinates + confidence."""
    text = str(raw_text or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        parsed = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    kd = parsed.get("keypoints") if isinstance(parsed, dict) else None
    if not isinstance(kd, dict):
        kd = parsed if isinstance(parsed, dict) else {}

    cx0 = float(meta["cx0"])
    cy0 = float(meta["cy0"])
    cw = float(meta["cw"])
    ch = float(meta["ch"])
    rot180 = bool(meta.get("rotated_180", False))

    out: Dict[str, Dict[str, Any]] = {}
    for kp in CANON_KPS:
        item = kd.get(kp)
        if not isinstance(item, Mapping):
            continue
        x_raw = item.get("x")
        y_raw = item.get("y")
        if x_raw is None or y_raw is None:
            continue
        try:
            nx = float(x_raw)
            ny = float(y_raw)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(nx) and math.isfinite(ny)):
            continue
        if rot180:
            nx = 1000.0 - nx
            ny = 1000.0 - ny
        px = cx0 + (nx / 1000.0) * cw
        py = cy0 + (ny / 1000.0) * ch
        conf_raw = item.get("confidence")
        conf: Optional[float] = None
        if conf_raw is not None:
            try:
                cv = float(conf_raw)
                if math.isfinite(cv):
                    conf = max(0.0, min(1.0, cv / 100.0 if cv > 1.0 else cv))
            except (TypeError, ValueError):
                conf = None
        out[kp] = {
            "x": round(px, 2),
            "y": round(py, 2),
            "norm_x": round(nx, 2),
            "norm_y": round(ny, 2),
            "confidence": conf,
        }
    return out


def invoke_agy_once(
    *,
    prompt: str,
    model: str,
    add_dir: Path,
    timeout_s: int = 900,
) -> Dict[str, Any]:
    """Run one headless `agy -p` turn and parse JSON envelope."""
    cmd = [
        "agy",
        "-p",
        prompt,
        "--model",
        model,
        "--add-dir",
        str(add_dir.resolve()),
        "--output-format",
        "json",
        "--disable-slash-commands",
        "--print-timeout",
        f"{int(timeout_s)}s" if int(timeout_s) > 0 else "0s",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        timeout=(int(timeout_s) + 45) if int(timeout_s) > 0 else 1800,
        check=False,
    )
    dt = time.monotonic() - t0
    env: Dict[str, Any] = {}
    for line in reversed(proc.stdout.splitlines()):
        cand = line.strip()
        if cand.startswith("{"):
            try:
                parsed = json.loads(cand)
                if isinstance(parsed, dict):
                    env = parsed
                    break
            except json.JSONDecodeError:
                continue
    return {
        "rc": int(proc.returncode),
        "elapsed_s": round(dt, 2),
        "status": str(env.get("status") or ""),
        "response": str(env.get("response") or ""),
        "error": str(env.get("error") or proc.stderr[:400] or ""),
        "usage": dict(env.get("usage") or {})
        if isinstance(env.get("usage"), dict)
        else {},
    }


def cache_path_for(
    cache_root: Path, *, model: str, condition: str, instance_id: str
) -> Path:
    safe_model = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model)
    return cache_root / safe_model / condition / f"{instance_id}.json"


def run_condition(
    *,
    mars_eval_dir: Path,
    work_dir: Path,
    instances: Sequence[Dict[str, Any]],
    model: str,
    condition: str,
    max_workers: int = 8,
    timeout_s: int = 900,
    retries: int = 1,
    overwrite: bool = False,
) -> List[Dict[str, Any]]:
    """Run (or resume from cache) a single `(model, condition)` across all instances."""
    cache_root = work_dir / "cache"
    crop_dir = work_dir / "crops"
    todo: List[Tuple[Dict[str, Any], Path]] = []
    cached_records: Dict[str, Dict[str, Any]] = {}

    for inst in instances:
        iid = str(inst["instance_id"])
        cpath = cache_path_for(
            cache_root, model=model, condition=condition, instance_id=iid
        )
        if not overwrite and cpath.is_file():
            rec = json.loads(cpath.read_text(encoding="utf-8"))
            if rec.get("ok") and len(rec.get("predictions") or {}) >= 5:
                cached_records[iid] = rec
                continue
        todo.append((inst, cpath))

    print(
        f"[{model} | {condition}] cached={len(cached_records)}/{len(instances)}, to_run={len(todo)}, workers={max_workers}",
        flush=True,
    )

    def _worker(item: Tuple[Dict[str, Any], Path]) -> Dict[str, Any]:
        inst, cpath = item
        fn = str(inst["filename"])
        mk = str(inst["mouse_key"])
        iid = str(inst["instance_id"])

        if condition == "paper_full_frame":
            img_path = (mars_eval_dir / "images" / fn).resolve()
            meta: Dict[str, Any] = {
                "cx0": 0,
                "cy0": 0,
                "cw": int(inst["width"]),
                "ch": int(inst["height"]),
                "rotated_180": False,
            }
        elif condition == "annolid_plain_crop":
            img_path, meta = prepare_crop_image(
                mars_eval_dir=mars_eval_dir,
                crop_dir=crop_dir,
                filename=fn,
                mouse_key=mk,
                variant="plain",
            )
            img_path = img_path.resolve()
        elif condition == "annolid_clahe_contour_crop":
            img_path, meta = prepare_crop_image(
                mars_eval_dir=mars_eval_dir,
                crop_dir=crop_dir,
                filename=fn,
                mouse_key=mk,
                variant="clahe_contour",
            )
            img_path = img_path.resolve()
        elif condition == "annolid_dual_context_crop":
            img_path, meta = prepare_crop_image(
                mars_eval_dir=mars_eval_dir,
                crop_dir=crop_dir,
                filename=fn,
                mouse_key=mk,
                variant="clahe_contour",
            )
            img_path = img_path.resolve()
            global_ctx_path = prepare_global_context_image(
                mars_eval_dir=mars_eval_dir,
                crop_dir=crop_dir,
                filename=fn,
                mouse_key=mk,
                meta=meta,
            ).resolve()
        elif condition == "annolid_clahe_contour_rot180":
            img_path, meta = prepare_crop_image(
                mars_eval_dir=mars_eval_dir,
                crop_dir=crop_dir,
                filename=fn,
                mouse_key=mk,
                variant="clahe_contour_rot180",
            )
            img_path = img_path.resolve()
            global_ctx_path = None
        else:
            raise ValueError(f"run_condition does not directly execute {condition}")

        if condition not in {
            "annolid_dual_context_crop",
            "annolid_clahe_contour_rot180",
        }:
            global_ctx_path = None

        prompt = build_prompt_for_condition(
            condition=condition,
            img_path=img_path,
            mouse_key=mk,
            global_ctx_path=global_ctx_path,
        )

        last_res: Dict[str, Any] = {}
        preds: Dict[str, Dict[str, Any]] = {}
        for attempt in range(int(retries) + 1):
            last_res = invoke_agy_once(
                prompt=prompt,
                model=model,
                add_dir=img_path.parent,
                timeout_s=timeout_s,
            )
            preds = parse_keypoints_json(last_res.get("response", ""), meta=meta)
            if len(preds) >= 5:
                break
            print(
                f"  retry {attempt + 1}/{retries} {model}/{condition}/{iid}: "
                f"status={last_res.get('status')} parsed={len(preds)} ({last_res.get('elapsed_s')}s)",
                flush=True,
            )

        rec = {
            "instance_id": iid,
            "filename": fn,
            "frame_index": int(inst["frame_index"]),
            "mouse_key": mk,
            "regime": str(inst["regime"]),
            "model": model,
            "condition": condition,
            "meta": meta,
            "ok": len(preds) >= 5,
            "elapsed_s": last_res.get("elapsed_s"),
            "usage": last_res.get("usage") or {},
            "status": last_res.get("status"),
            "error": "" if len(preds) >= 5 else last_res.get("error", ""),
            "predictions": preds,
        }
        cpath.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(cpath, rec)

        # Quick live progress score
        gt = inst["gt_keypoints"]
        body_len = float(inst["body_len_px"])
        hits = 0
        errs = []
        for k in CANON_KPS:
            if k in preds:
                d = math.hypot(preds[k]["x"] - gt[k][0], preds[k]["y"] - gt[k][1])
                errs.append(d)
                hits += int(d / body_len <= 0.10)
        med = sorted(errs)[len(errs) // 2] if errs else float("nan")
        think = (rec["usage"] or {}).get("thinking_tokens", 0)
        print(
            f"  DONE {model:20s} | {condition:26s} | {iid:22s} ({inst['regime'][:8]}) "
            f"{rec['elapsed_s']:5.1f}s think={think:5d} pck10={100 * hits / 7:5.1f}% med={med:4.1f}px",
            flush=True,
        )
        return rec

    if todo:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(max_workers))
        ) as ex:
            futs = [ex.submit(_worker, item) for item in todo]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                cached_records[str(rec["instance_id"])] = rec

    return [
        cached_records[str(inst["instance_id"])]
        for inst in instances
        if str(inst["instance_id"]) in cached_records
    ]


def _chirality_score(
    preds: Mapping[str, Mapping[str, Any]],
) -> Tuple[Optional[bool], Optional[bool]]:
    """Return ``(ear_ok, hip_ok)`` checking anatomical left/right chirality vs tail->nose."""
    if "nose" not in preds or "tail_base" not in preds:
        return None, None
    nose = np.array([preds["nose"]["x"], preds["nose"]["y"]], dtype=np.float64)
    tb = np.array([preds["tail_base"]["x"], preds["tail_base"]["y"]], dtype=np.float64)
    # Facing vector tail_base -> nose: f = nose - tb.
    # In image coords (x right, y down), anatomical LEFT is counter-clockwise 90 deg from f:
    # left_vec = (fy, -fx). Check signed projection of (left_kp - right_kp) onto left_vec > 0.
    f = nose - tb
    if float(np.linalg.norm(f)) < 5.0:
        return None, None
    left_vec = np.array([f[1], -f[0]], dtype=np.float64)

    ear_ok: Optional[bool] = None
    if "left_ear" in preds and "right_ear" in preds:
        le = np.array(
            [preds["left_ear"]["x"], preds["left_ear"]["y"]], dtype=np.float64
        )
        re_ = np.array(
            [preds["right_ear"]["x"], preds["right_ear"]["y"]], dtype=np.float64
        )
        ear_ok = bool(np.dot(le - re_, left_vec) > 0.0)

    hip_ok: Optional[bool] = None
    if "left_hip" in preds and "right_hip" in preds:
        lh = np.array(
            [preds["left_hip"]["x"], preds["left_hip"]["y"]], dtype=np.float64
        )
        rh = np.array(
            [preds["right_hip"]["x"], preds["right_hip"]["y"]], dtype=np.float64
        )
        hip_ok = bool(np.dot(lh - rh, left_vec) > 0.0)

    return ear_ok, hip_ok


def build_tta_fused_records(
    *,
    work_dir: Path,
    instances: Sequence[Dict[str, Any]],
    model: str,
) -> List[Dict[str, Any]]:
    """Fuse 0-deg + 180-deg CLAHE contour crops with chirality audit & TTA uncertainty."""
    cache_root = work_dir / "cache"
    fused_records: List[Dict[str, Any]] = []
    for inst in instances:
        iid = str(inst["instance_id"])
        p0 = cache_path_for(
            cache_root,
            model=model,
            condition="annolid_clahe_contour_crop",
            instance_id=iid,
        )
        p180 = cache_path_for(
            cache_root,
            model=model,
            condition="annolid_clahe_contour_rot180",
            instance_id=iid,
        )
        r0 = json.loads(p0.read_text(encoding="utf-8")) if p0.is_file() else None
        r180 = json.loads(p180.read_text(encoding="utf-8")) if p180.is_file() else None
        preds0 = (r0 or {}).get("predictions") or {}
        preds180 = (r180 or {}).get("predictions") or {}
        meta = (r0 or r180 or {}).get("meta") or {
            "cx0": 0,
            "cy0": 0,
            "cw": 1024,
            "ch": 570,
        }
        crop_diag = math.hypot(float(meta["cw"]), float(meta["ch"])) or 1.0

        ear0, hip0 = _chirality_score(preds0)
        ear180, hip180 = _chirality_score(preds180)

        fused_preds: Dict[str, Dict[str, Any]] = {}
        for k in CANON_KPS:
            a = preds0.get(k)
            b = preds180.get(k)
            # Chirality guard: if one view violates chirality on a bilateral pair and the other passes,
            # trust the chirality-consistent view for that bilateral pair!
            use_a, use_b = a is not None, b is not None
            if (
                k in {"left_ear", "right_ear"}
                and ear0 is not None
                and ear180 is not None
            ):
                if ear0 and not ear180:
                    use_b = False
                elif ear180 and not ear0:
                    use_a = False
            if (
                k in {"left_hip", "right_hip"}
                and hip0 is not None
                and hip180 is not None
            ):
                if hip0 and not hip180:
                    use_b = False
                elif hip180 and not hip0:
                    use_a = False

            tta_dist_px: Optional[float] = None
            tta_disagreement: Optional[float] = None
            if a is not None and b is not None:
                tta_dist_px = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
                tta_disagreement = tta_dist_px / crop_diag

            if use_a and use_b and a is not None and b is not None:
                wa = max(0.15, float(a.get("confidence") or 0.5))
                wb = max(0.15, float(b.get("confidence") or 0.5))
                fx = (wa * a["x"] + wb * b["x"]) / (wa + wb)
                fy = (wa * a["y"] + wb * b["y"]) / (wa + wb)
                confs = [
                    c
                    for c in (a.get("confidence"), b.get("confidence"))
                    if c is not None
                ]
                fconf = sum(confs) / len(confs) if confs else None
                fused_preds[k] = {
                    "x": round(fx, 2),
                    "y": round(fy, 2),
                    "confidence": round(fconf, 4) if fconf is not None else None,
                    "tta_dist_px": round(tta_dist_px, 2)
                    if tta_dist_px is not None
                    else None,
                    "tta_disagreement": round(tta_disagreement, 4)
                    if tta_disagreement is not None
                    else None,
                }
            elif use_a and a is not None:
                fused_preds[k] = {
                    "x": a["x"],
                    "y": a["y"],
                    "confidence": a.get("confidence"),
                    "tta_dist_px": round(tta_dist_px, 2)
                    if tta_dist_px is not None
                    else None,
                    "tta_disagreement": round(tta_disagreement, 4)
                    if tta_disagreement is not None
                    else None,
                }
            elif use_b and b is not None:
                fused_preds[k] = {
                    "x": b["x"],
                    "y": b["y"],
                    "confidence": b.get("confidence"),
                    "tta_dist_px": round(tta_dist_px, 2)
                    if tta_dist_px is not None
                    else None,
                    "tta_disagreement": round(tta_disagreement, 4)
                    if tta_disagreement is not None
                    else None,
                }

        rec = {
            "instance_id": iid,
            "filename": str(inst["filename"]),
            "frame_index": int(inst["frame_index"]),
            "mouse_key": str(inst["mouse_key"]),
            "regime": str(inst["regime"]),
            "model": model,
            "condition": "annolid_tta_fusion",
            "meta": meta,
            "ok": len(fused_preds) >= 5,
            "elapsed_s": round(
                float((r0 or {}).get("elapsed_s") or 0.0)
                + float((r180 or {}).get("elapsed_s") or 0.0),
                2,
            ),
            "predictions": fused_preds,
        }
        out_p = cache_path_for(
            cache_root, model=model, condition="annolid_tta_fusion", instance_id=iid
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_p, rec)
        fused_records.append(rec)
    return fused_records


def build_multiscale_fused_records(
    *,
    work_dir: Path,
    instances: Sequence[Dict[str, Any]],
    model: str,
    local_condition: str = "annolid_clahe_contour_crop",
    output_condition: str = "annolid_multiscale_fusion",
) -> List[Dict[str, Any]]:
    """Polarity-guarded confidence-weighted fusion of full-frame + local zoomed crop."""
    cache_root = work_dir / "cache"
    fused_records: List[Dict[str, Any]] = []
    for inst in instances:
        iid = str(inst["instance_id"])
        pf_path = cache_path_for(
            cache_root, model=model, condition="paper_full_frame", instance_id=iid
        )
        pl_path = cache_path_for(
            cache_root, model=model, condition=local_condition, instance_id=iid
        )
        rf = (
            json.loads(pf_path.read_text(encoding="utf-8"))
            if pf_path.is_file()
            else None
        )
        rl = (
            json.loads(pl_path.read_text(encoding="utf-8"))
            if pl_path.is_file()
            else None
        )
        pf = (rf or {}).get("predictions") or {}
        pl = (rl or {}).get("predictions") or {}
        meta = (rl or rf or {}).get("meta") or {
            "cx0": 0,
            "cy0": 0,
            "cw": 1024,
            "ch": 570,
        }
        diag = math.hypot(float(meta["cw"]), float(meta["ch"])) or 1.0

        pol_flip = False
        if all(k in pf and k in pl for k in ("nose", "tail_base")):
            vf = np.array(
                [
                    pf["nose"]["x"] - pf["tail_base"]["x"],
                    pf["nose"]["y"] - pf["tail_base"]["y"],
                ],
                dtype=np.float64,
            )
            vl = np.array(
                [
                    pl["nose"]["x"] - pl["tail_base"]["x"],
                    pl["nose"]["y"] - pl["tail_base"]["y"],
                ],
                dtype=np.float64,
            )
            nf, nl = float(np.linalg.norm(vf)), float(np.linalg.norm(vl))
            if nf > 5.0 and nl > 5.0 and float(np.dot(vf, vl) / (nf * nl)) < -0.5:
                pol_flip = True

        ear_f, hip_f = _chirality_score(pf)
        ear_l, hip_l = _chirality_score(pl)

        fpreds: Dict[str, Dict[str, Any]] = {}
        for k in CANON_KPS:
            a = pf.get(k)
            b = pl.get(k)
            dis_px = math.hypot(a["x"] - b["x"], a["y"] - b["y"]) if (a and b) else None
            dis_norm = (dis_px / diag) if dis_px is not None else None
            if pol_flip and a is not None:
                fpreds[k] = {
                    "x": a["x"],
                    "y": a["y"],
                    "confidence": min(0.45, float(a.get("confidence") or 0.5)),
                    "tta_dist_px": round(dis_px, 2) if dis_px is not None else None,
                    "tta_disagreement": round(dis_norm, 4)
                    if dis_norm is not None
                    else None,
                }
                continue
            use_a, use_b = a is not None, b is not None
            if (
                k in {"left_ear", "right_ear"}
                and ear_f is not None
                and ear_l is not None
            ):
                if ear_f and not ear_l:
                    use_b = False
                elif ear_l and not ear_f:
                    use_a = False
            if (
                k in {"left_hip", "right_hip"}
                and hip_f is not None
                and hip_l is not None
            ):
                if hip_f and not hip_l:
                    use_b = False
                elif hip_l and not hip_f:
                    use_a = False
            if use_a and use_b and a is not None and b is not None:
                wa = 0.45 * max(0.15, float(a.get("confidence") or 0.5))
                wb = 0.55 * max(0.15, float(b.get("confidence") or 0.5))
                confs = [
                    c
                    for c in (a.get("confidence"), b.get("confidence"))
                    if c is not None
                ]
                fpreds[k] = {
                    "x": round((wa * a["x"] + wb * b["x"]) / (wa + wb), 2),
                    "y": round((wa * a["y"] + wb * b["y"]) / (wa + wb), 2),
                    "confidence": round(sum(confs) / len(confs), 4) if confs else None,
                    "tta_dist_px": round(dis_px, 2) if dis_px is not None else None,
                    "tta_disagreement": round(dis_norm, 4)
                    if dis_norm is not None
                    else None,
                }
            elif use_b and b is not None:
                fpreds[k] = {
                    "x": b["x"],
                    "y": b["y"],
                    "confidence": b.get("confidence"),
                    "tta_dist_px": round(dis_px, 2) if dis_px is not None else None,
                    "tta_disagreement": round(dis_norm, 4)
                    if dis_norm is not None
                    else None,
                }
            elif use_a and a is not None:
                fpreds[k] = {
                    "x": a["x"],
                    "y": a["y"],
                    "confidence": a.get("confidence"),
                    "tta_dist_px": round(dis_px, 2) if dis_px is not None else None,
                    "tta_disagreement": round(dis_norm, 4)
                    if dis_norm is not None
                    else None,
                }

        rec = {
            "instance_id": iid,
            "filename": str(inst["filename"]),
            "frame_index": int(inst["frame_index"]),
            "mouse_key": str(inst["mouse_key"]),
            "regime": str(inst["regime"]),
            "model": model,
            "condition": output_condition,
            "meta": meta,
            "polarity_flip_guarded": pol_flip,
            "ok": len(fpreds) >= 5,
            "elapsed_s": round(
                float((rf or {}).get("elapsed_s") or 0.0)
                + float((rl or {}).get("elapsed_s") or 0.0),
                2,
            ),
            "predictions": fpreds,
        }
        out_p = cache_path_for(
            cache_root, model=model, condition=output_condition, instance_id=iid
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_p, rec)
        fused_records.append(rec)
    return fused_records


def run_selective_visual_refinement(
    *,
    mars_eval_dir: Path,
    work_dir: Path,
    instances: Sequence[Dict[str, Any]],
    model: str,
    base_condition: str = "annolid_multiscale_fusion",
    tta_disagree_thresh: float = 0.055,
    conf_thresh: float = 0.78,
    max_workers: int = 8,
    timeout_s: int = 900,
    overwrite: bool = False,
) -> List[Dict[str, Any]]:
    """Run selective uncertainty-gated visual self-refinement on top of fused draft."""
    cache_root = work_dir / "cache"
    crop_dir = work_dir / "crops"
    refine_dir = work_dir / "refine_overlays"
    if base_condition == "annolid_multiscale_fusion":
        fused_list = build_multiscale_fused_records(
            work_dir=work_dir, instances=instances, model=model
        )
    else:
        fused_list = build_tta_fused_records(
            work_dir=work_dir, instances=instances, model=model
        )
    fused_by_id = {str(r["instance_id"]): r for r in fused_list}

    results: Dict[str, Dict[str, Any]] = {}
    todo: List[Tuple[Dict[str, Any], Dict[str, Any], List[str], Path]] = []

    for inst in instances:
        iid = str(inst["instance_id"])
        frec = fused_by_id[iid]
        fpreds = frec.get("predictions") or {}
        cpath = cache_path_for(
            cache_root,
            model=model,
            condition="annolid_selective_vis_refine",
            instance_id=iid,
        )
        if not overwrite and cpath.is_file():
            rec = json.loads(cpath.read_text(encoding="utf-8"))
            if rec.get("ok"):
                results[iid] = rec
                continue

        ear_ok, hip_ok = _chirality_score(fpreds)
        flagged: List[str] = []
        for k in CANON_KPS:
            item = fpreds.get(k)
            if item is None:
                flagged.append(k)
                continue
            dis = item.get("tta_disagreement")
            conf = item.get("confidence")
            if (dis is not None and float(dis) >= tta_disagree_thresh) or (
                conf is not None and float(conf) < conf_thresh
            ):
                flagged.append(k)
        if ear_ok is False:
            for k in ("left_ear", "right_ear"):
                if k not in flagged:
                    flagged.append(k)
        if hip_ok is False:
            for k in ("left_hip", "right_hip"):
                if k not in flagged:
                    flagged.append(k)

        if not flagged:
            # High-certainty instance: skip extra VLM call!
            rec = dict(frec)
            rec["condition"] = "annolid_selective_vis_refine"
            rec["refined"] = False
            rec["flagged_keypoints"] = []
            cpath.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(cpath, rec)
            results[iid] = rec
        else:
            todo.append((inst, frec, flagged, cpath))

    print(
        f"[{model} | annolid_selective_vis_refine] gated_refine={len(todo)}/{len(instances)} instances",
        flush=True,
    )

    def _refine_worker(
        item: Tuple[Dict[str, Any], Dict[str, Any], List[str], Path],
    ) -> Dict[str, Any]:
        inst, frec, flagged, cpath = item
        fn = str(inst["filename"])
        mk = str(inst["mouse_key"])
        iid = str(inst["instance_id"])
        base_crop, meta = prepare_crop_image(
            mars_eval_dir=mars_eval_dir,
            crop_dir=crop_dir,
            filename=fn,
            mouse_key=mk,
            variant="clahe_contour",
        )
        fpreds = frec.get("predictions") or {}
        draft_img_pts = {
            k: (float(v["x"]), float(v["y"])) for k, v in fpreds.items() if "x" in v
        }
        draft_norm_pts = {
            k: (
                ((float(v["x"]) - float(meta["cx0"])) / max(float(meta["cw"]), 1.0))
                * 1000.0,
                ((float(v["y"]) - float(meta["cy0"])) / max(float(meta["ch"]), 1.0))
                * 1000.0,
            )
            for k, v in fpreds.items()
            if "x" in v
        }
        overlay_path = render_draft_overlay_for_refinement(
            base_crop_path=base_crop,
            meta=meta,
            draft_kps_img=draft_img_pts,
            flagged_kps=flagged,
            out_path=refine_dir / f"{model}_{iid}_overlay.png",
        ).resolve()
        prompt = build_prompt_for_condition(
            condition="annolid_selective_vis_refine",
            img_path=overlay_path,
            mouse_key=mk,
            draft_norm_coords=draft_norm_pts,
            flagged_kps=flagged,
        )
        res = invoke_agy_once(
            prompt=prompt, model=model, add_dir=overlay_path.parent, timeout_s=timeout_s
        )
        ref_preds = parse_keypoints_json(res.get("response", ""), meta=meta)
        merged_preds: Dict[str, Dict[str, Any]] = {}
        for k in CANON_KPS:
            if k in ref_preds:
                entry = dict(ref_preds[k])
                if k in fpreds:
                    entry["tta_dist_px"] = fpreds[k].get("tta_dist_px")
                    entry["tta_disagreement"] = fpreds[k].get("tta_disagreement")
                merged_preds[k] = entry
            elif k in fpreds:
                merged_preds[k] = dict(fpreds[k])

        rec = {
            "instance_id": iid,
            "filename": fn,
            "frame_index": int(inst["frame_index"]),
            "mouse_key": mk,
            "regime": str(inst["regime"]),
            "model": model,
            "condition": "annolid_selective_vis_refine",
            "meta": meta,
            "ok": len(merged_preds) >= 5,
            "refined": True,
            "flagged_keypoints": flagged,
            "elapsed_s": round(
                float(frec.get("elapsed_s") or 0.0)
                + float(res.get("elapsed_s") or 0.0),
                2,
            ),
            "refine_elapsed_s": res.get("elapsed_s"),
            "usage": res.get("usage") or {},
            "predictions": merged_preds,
        }
        cpath.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(cpath, rec)
        gt = inst["gt_keypoints"]
        body_len = float(inst["body_len_px"])
        hits = sum(
            int(
                math.hypot(
                    merged_preds[k]["x"] - gt[k][0], merged_preds[k]["y"] - gt[k][1]
                )
                / body_len
                <= 0.10
            )
            for k in CANON_KPS
            if k in merged_preds
        )
        print(
            f"  REFINE {model:20s} | {iid:22s} flagged={len(flagged)} {res.get('elapsed_s')}s pck10={100 * hits / 7:5.1f}%",
            flush=True,
        )
        return rec

    if todo:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(max_workers))
        ) as ex:
            futs = [ex.submit(_refine_worker, item) for item in todo]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                results[str(rec["instance_id"])] = rec

    return [
        results[str(inst["instance_id"])]
        for inst in instances
        if str(inst["instance_id"]) in results
    ]


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Compute AUROC via Mann-Whitney U (higher score -> higher probability of label==1)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 6:
        return None
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(np.dot(ra, rb) / denom) if denom > 0 else None


def evaluate_condition_records(
    *,
    instances: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paper-exact MARS metrics, 95% frame-cluster bootstrap CIs, and uncertainty stats."""
    rec_by_id = {str(r["instance_id"]): r for r in records}
    kp_rows: List[Dict[str, Any]] = []
    frame_groups: Dict[int, List[Dict[str, Any]]] = {}
    polarity_hits: List[int] = []
    chirality_hits: List[int] = []
    elapsed_vals: List[float] = []
    think_vals: List[int] = []

    for inst in instances:
        iid = str(inst["instance_id"])
        rec = rec_by_id.get(iid) or {}
        preds = rec.get("predictions") or {}
        gt = inst["gt_keypoints"]
        body_len = float(inst["body_len_px"])
        fidx = int(inst["frame_index"])
        if rec.get("elapsed_s"):
            elapsed_vals.append(float(rec["elapsed_s"]))
        u = rec.get("usage") or {}
        if u.get("thinking_tokens") is not None:
            think_vals.append(int(u["thinking_tokens"]))

        # Polarity (heading dot product > 0) & chirality
        if "nose" in preds and "tail_base" in preds:
            gv = np.array(gt["nose"]) - np.array(gt["tail_base"])
            pv = np.array([preds["nose"]["x"], preds["nose"]["y"]]) - np.array(
                [preds["tail_base"]["x"], preds["tail_base"]["y"]]
            )
            polarity_hits.append(int(float(np.dot(gv, pv)) > 0.0))
        else:
            polarity_hits.append(0)
        ear_ok, hip_ok = _chirality_score(preds)
        if ear_ok is not None and hip_ok is not None:
            chirality_hits.append(int(ear_ok and hip_ok))
        else:
            chirality_hits.append(0)

        for k in CANON_KPS:
            gx, gy = gt[k]
            item = preds.get(k)
            if item is None or item.get("x") is None:
                row = {
                    "frame_index": fidx,
                    "instance_id": iid,
                    "regime": str(inst["regime"]),
                    "mouse_key": str(inst["mouse_key"]),
                    "kp": k,
                    "valid": False,
                    "err_px": None,
                    "err_L": None,
                    "pck5": 0,
                    "pck10": 0,
                    "pck15": 0,
                    "pck20": 0,
                    "confidence": None,
                    "tta_disagreement": None,
                }
            else:
                d = math.hypot(float(item["x"]) - gx, float(item["y"]) - gy)
                el = d / body_len
                row = {
                    "frame_index": fidx,
                    "instance_id": iid,
                    "regime": str(inst["regime"]),
                    "mouse_key": str(inst["mouse_key"]),
                    "kp": k,
                    "valid": True,
                    "err_px": d,
                    "err_L": el,
                    "pck5": int(el <= 0.05),
                    "pck10": int(el <= 0.10),
                    "pck15": int(el <= 0.15),
                    "pck20": int(el <= 0.20),
                    "confidence": item.get("confidence"),
                    "tta_disagreement": item.get("tta_disagreement"),
                }
            kp_rows.append(row)
            frame_groups.setdefault(fidx, []).append(row)

    total = len(kp_rows) or 1
    valid_errs_px = [r["err_px"] for r in kp_rows if r["err_px"] is not None]
    valid_errs_L = [r["err_L"] for r in kp_rows if r["err_L"] is not None]

    # Frame-cluster bootstrap 95% CI on PCK@10%
    fkeys = sorted(frame_groups.keys())
    rng = np.random.default_rng(int(seed))
    boot_pck10 = []
    if fkeys:
        frame_hits = np.array(
            [sum(r["pck10"] for r in frame_groups[f]) for f in fkeys], dtype=np.float64
        )
        frame_cnts = np.array([len(frame_groups[f]) for f in fkeys], dtype=np.float64)
        idxs = rng.integers(0, len(fkeys), size=(int(n_boot), len(fkeys)))
        boot_pck10 = (
            100.0 * frame_hits[idxs].sum(axis=1) / frame_cnts[idxs].sum(axis=1)
        ).tolist()
    ci_lo = float(np.percentile(boot_pck10, 2.5)) if boot_pck10 else 0.0
    ci_hi = float(np.percentile(boot_pck10, 97.5)) if boot_pck10 else 0.0

    # Per-regime & per-strain & per-keypoint breakdowns
    by_regime: Dict[str, Dict[str, float]] = {}
    for reg in REGIMES:
        sub = [r for r in kp_rows if r["regime"] == reg]
        if sub:
            serrs = [r["err_px"] for r in sub if r["err_px"] is not None]
            by_regime[reg] = {
                "pck10": round(100.0 * sum(r["pck10"] for r in sub) / len(sub), 2),
                "pck20": round(100.0 * sum(r["pck20"] for r in sub) / len(sub), 2),
                "median_px": round(float(np.median(serrs)), 2) if serrs else None,
            }
    by_strain: Dict[str, Dict[str, float]] = {}
    for mk in ("black", "white"):
        sub = [r for r in kp_rows if r["mouse_key"] == mk]
        if sub:
            serrs = [r["err_px"] for r in sub if r["err_px"] is not None]
            by_strain[mk] = {
                "pck10": round(100.0 * sum(r["pck10"] for r in sub) / len(sub), 2),
                "pck20": round(100.0 * sum(r["pck20"] for r in sub) / len(sub), 2),
                "median_px": round(float(np.median(serrs)), 2) if serrs else None,
            }
    by_kp: Dict[str, Dict[str, float]] = {}
    for k in CANON_KPS:
        sub = [r for r in kp_rows if r["kp"] == k]
        if sub:
            serrs = [r["err_px"] for r in sub if r["err_px"] is not None]
            sL = [r["err_L"] for r in sub if r["err_L"] is not None]
            by_kp[k] = {
                "pck10": round(100.0 * sum(r["pck10"] for r in sub) / len(sub), 2),
                "median_px": round(float(np.median(serrs)), 2) if serrs else None,
                "median_L": round(float(np.median(sL)), 3) if sL else None,
            }

    # Uncertainty / review-queue simulation (correct top 20% most uncertain keypoints)
    def _review_gain_20(
        scored_rows: List[Tuple[float, int]],
    ) -> Dict[str, Optional[float]]:
        if len(scored_rows) < 10:
            return {
                "auroc": None,
                "gain_20_vs_random_pp": None,
                "acc_after_20_review": None,
            }
        # Higher score = more uncertain = error-prone
        uncs = [x[0] for x in scored_rows]
        errs_bin = [1 - x[1] for x in scored_rows]  # 1 = miss (>0.10L)
        auroc = _auroc(uncs, errs_bin)
        n = len(scored_rows)
        k20 = max(1, int(round(0.20 * n)))
        base_acc = 100.0 * sum(x[1] for x in scored_rows) / n
        # Expected accuracy if k20 points reviewed at random and all reviewed errors corrected
        rand_acc = base_acc + 0.20 * (100.0 - base_acc)
        ordered = sorted(scored_rows, key=lambda x: x[0], reverse=True)
        fixed_errors = sum(1 - x[1] for x in ordered[:k20])
        guided_acc = 100.0 * (sum(x[1] for x in scored_rows) + fixed_errors) / n
        return {
            "auroc": round(auroc, 4) if auroc is not None else None,
            "base_acc": round(base_acc, 2),
            "acc_after_20_review": round(guided_acc, 2),
            "gain_20_vs_random_pp": round(guided_acc - rand_acc, 2),
        }

    conf_rows = [
        (1.0 - float(r["confidence"]), r["pck10"])
        for r in kp_rows
        if r["valid"] and r["confidence"] is not None
    ]
    conf_stats = _review_gain_20(conf_rows)
    if conf_rows:
        # 5-bin ECE
        bins = np.linspace(0.0, 1.0, 6)
        ece = 0.0
        for b0, b1 in zip(bins[:-1], bins[1:]):
            in_b = [
                (1.0 - u, ok)
                for u, ok in conf_rows
                if (b0 <= (1.0 - u) < b1) or (b1 == 1.0 and (1.0 - u) == 1.0)
            ]
            if in_b:
                ece += (len(in_b) / len(conf_rows)) * abs(
                    sum(c for c, _ in in_b) / len(in_b)
                    - sum(ok for _, ok in in_b) / len(in_b)
                )
        conf_stats["ece_5bin"] = round(ece, 4)
        conf_stats["spearman_unc_errL"] = _spearman(
            [
                1.0 - float(r["confidence"])
                for r in kp_rows
                if r["valid"] and r["confidence"] is not None
            ],
            [
                float(r["err_L"])
                for r in kp_rows
                if r["valid"] and r["confidence"] is not None
            ],
        )

    tta_rows = [
        (float(r["tta_disagreement"]), r["pck10"])
        for r in kp_rows
        if r["valid"] and r["tta_disagreement"] is not None
    ]
    tta_stats = _review_gain_20(tta_rows)
    if tta_rows:
        tta_stats["spearman_unc_errL"] = _spearman(
            [
                float(r["tta_disagreement"])
                for r in kp_rows
                if r["valid"] and r["tta_disagreement"] is not None
            ],
            [
                float(r["err_L"])
                for r in kp_rows
                if r["valid"] and r["tta_disagreement"] is not None
            ],
        )

    # Combined rank (50% TTA disagreement rank + 50% (1-conf) rank)
    both_rows = [
        r
        for r in kp_rows
        if r["valid"]
        and r["tta_disagreement"] is not None
        and r["confidence"] is not None
    ]
    combined_stats: Dict[str, Optional[float]] = {}
    if len(both_rows) >= 10:
        r_tta = np.argsort(
            np.argsort([float(r["tta_disagreement"]) for r in both_rows])
        ) / len(both_rows)
        r_cnf = np.argsort(
            np.argsort([1.0 - float(r["confidence"]) for r in both_rows])
        ) / len(both_rows)
        comb = [
            (float(0.65 * rt + 0.35 * rc), r["pck10"])
            for rt, rc, r in zip(r_tta, r_cnf, both_rows)
        ]
        combined_stats = _review_gain_20(comb)

    return {
        "n_instances": len(instances),
        "n_keypoints": len(kp_rows),
        "valid_rate": round(100.0 * sum(int(r["valid"]) for r in kp_rows) / total, 2),
        "pck5": round(100.0 * sum(r["pck5"] for r in kp_rows) / total, 2),
        "pck10": round(100.0 * sum(r["pck10"] for r in kp_rows) / total, 2),
        "pck10_ci95": [round(ci_lo, 2), round(ci_hi, 2)],
        "pck15": round(100.0 * sum(r["pck15"] for r in kp_rows) / total, 2),
        "pck20": round(100.0 * sum(r["pck20"] for r in kp_rows) / total, 2),
        "median_px": round(float(np.median(valid_errs_px)), 2)
        if valid_errs_px
        else None,
        "mean_px": round(float(np.mean(valid_errs_px)), 2) if valid_errs_px else None,
        "median_L": round(float(np.median(valid_errs_L)), 3) if valid_errs_L else None,
        "polarity_pct": round(
            100.0 * sum(polarity_hits) / max(1, len(polarity_hits)), 2
        ),
        "chirality_pct": round(
            100.0 * sum(chirality_hits) / max(1, len(chirality_hits)), 2
        ),
        "mean_elapsed_s": round(float(np.mean(elapsed_vals)), 1)
        if elapsed_vals
        else None,
        "mean_thinking_tokens": round(float(np.mean(think_vals)), 0)
        if think_vals
        else None,
        "by_regime": by_regime,
        "by_strain": by_strain,
        "by_keypoint": by_kp,
        "uncertainty_confidence": conf_stats,
        "uncertainty_tta": tta_stats,
        "uncertainty_combined": combined_stats,
        "_kp_rows": kp_rows,
    }


def paired_delta_bootstrap(
    rows_a: Sequence[Dict[str, Any]],
    rows_b: Sequence[Dict[str, Any]],
    *,
    metric: str = "pck10",
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired ``metric(A) - metric(B)`` with 95% frame-cluster bootstrap CI."""
    fa: Dict[int, List[int]] = {}
    fb: Dict[int, List[int]] = {}
    for ra, rb in zip(rows_a, rows_b):
        f = int(ra["frame_index"])
        fa.setdefault(f, []).append(int(ra[metric]))
        fb.setdefault(f, []).append(int(rb[metric]))
    fkeys = sorted(set(fa.keys()) & set(fb.keys()))
    if not fkeys:
        return {"delta_pp": 0.0, "ci95": [0.0, 0.0]}
    ha = np.array([sum(fa[f]) for f in fkeys], dtype=np.float64)
    hb = np.array([sum(fb[f]) for f in fkeys], dtype=np.float64)
    cnt = np.array([len(fa[f]) for f in fkeys], dtype=np.float64)
    obs = 100.0 * (ha.sum() - hb.sum()) / cnt.sum()
    rng = np.random.default_rng(int(seed))
    idxs = rng.integers(0, len(fkeys), size=(int(n_boot), len(fkeys)))
    deltas = (
        100.0 * (ha[idxs].sum(axis=1) - hb[idxs].sum(axis=1)) / cnt[idxs].sum(axis=1)
    )
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    # Two-sided bootstrap p-value
    p_boot = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
    return {
        "delta_pp": round(float(obs), 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "p_boot": round(min(1.0, p_boot), 4),
    }


def evaluate_cross_model_consensus(
    *,
    work_dir: Path,
    instances: Sequence[Dict[str, Any]],
    primary_model: str,
    peer_models: Sequence[str],
    condition: str = "annolid_clahe_contour_crop",
) -> Dict[str, Any]:
    """Reproduce Kawakita (2026) multi-model disagreement review & LOO 95%-precision calibration."""
    cache_root = work_dir / "cache"

    def _load(m: str) -> Dict[str, Dict[str, Any]]:
        out = {}
        for inst in instances:
            iid = str(inst["instance_id"])
            p = cache_path_for(
                cache_root, model=m, condition=condition, instance_id=iid
            )
            if p.is_file():
                out[iid] = json.loads(p.read_text(encoding="utf-8"))
        return out

    prim = _load(primary_model)
    peers = [_load(pm) for pm in peer_models]

    rows = []
    for inst in instances:
        iid = str(inst["instance_id"])
        fidx = int(inst["frame_index"])
        gt = inst["gt_keypoints"]
        body_len = float(inst["body_len_px"])
        prec = prim.get(iid) or {}
        ppreds = prec.get("predictions") or {}
        meta = prec.get("meta") or {"cw": 1024, "ch": 570}
        diag = math.hypot(float(meta["cw"]), float(meta["ch"])) or 1.0
        for k in CANON_KPS:
            p0 = ppreds.get(k)
            if not p0:
                continue
            d_gt = math.hypot(float(p0["x"]) - gt[k][0], float(p0["y"]) - gt[k][1])
            ok10 = int(d_gt / body_len <= 0.10)
            max_peer_d = 0.0
            all_present = True
            for pload in peers:
                pr = (pload.get(iid) or {}).get("predictions") or {}
                pk = pr.get(k)
                if not pk:
                    all_present = False
                    break
                d_peer = (
                    math.hypot(
                        float(p0["x"]) - float(pk["x"]), float(p0["y"]) - float(pk["y"])
                    )
                    / diag
                )
                max_peer_d = max(max_peer_d, d_peer)
            rows.append(
                {
                    "frame_index": fidx,
                    "ok10": ok10,
                    "max_disagreement": max_peer_d if all_present else 1.0,
                    "all_present": all_present,
                }
            )

    if len(rows) < 10:
        return {"n_scored": len(rows)}

    # 20%-review gain using cross-model disagreement
    uncs = [r["max_disagreement"] for r in rows]
    errs = [1 - r["ok10"] for r in rows]
    auroc = _auroc(uncs, errs)
    k20 = max(1, int(round(0.20 * len(rows))))
    base_acc = 100.0 * sum(r["ok10"] for r in rows) / len(rows)
    rand_acc = base_acc + 0.20 * (100.0 - base_acc)
    ordered = sorted(rows, key=lambda r: r["max_disagreement"], reverse=True)
    fixed = sum(1 - r["ok10"] for r in ordered[:k20])
    guided_acc = 100.0 * (sum(r["ok10"] for r in rows) + fixed) / len(rows)

    # Leave-one-frame-out 95% precision cutoff calibration (Kawakita 2026)
    fkeys = sorted({r["frame_index"] for r in rows})
    loo_accepted_hits = 0
    loo_accepted_total = 0
    cutoffs_chosen: List[float] = []
    for held in fkeys:
        train = [r for r in rows if r["frame_index"] != held and r["all_present"]]
        test = [r for r in rows if r["frame_index"] == held]
        cands = sorted({r["max_disagreement"] for r in train})
        best_c = 0.0
        for c in cands:
            acc = [r for r in train if r["max_disagreement"] <= c]
            if len(acc) >= 20 and (sum(r["ok10"] for r in acc) / len(acc)) >= 0.95:
                best_c = c
        cutoffs_chosen.append(best_c)
        for r in test:
            if r["all_present"] and r["max_disagreement"] <= best_c:
                loo_accepted_total += 1
                loo_accepted_hits += r["ok10"]

    return {
        "primary_model": primary_model,
        "peer_models": list(peer_models),
        "condition": condition,
        "n_scored": len(rows),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "base_acc": round(base_acc, 2),
        "acc_after_20_review": round(guided_acc, 2),
        "gain_20_vs_random_pp": round(guided_acc - rand_acc, 2),
        "loo_95prec_median_cutoff": round(float(np.median(cutoffs_chosen)), 4)
        if cutoffs_chosen
        else 0.0,
        "loo_95prec_coverage_pct": round(100.0 * loo_accepted_total / len(rows), 2),
        "loo_95prec_precision_pct": (
            round(100.0 * loo_accepted_hits / loo_accepted_total, 2)
            if loo_accepted_total > 0
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce and improve Kawakita (2026) on Caltech MARS using Antigravity Neon."
    )
    parser.add_argument(
        "--mars-eval-dir",
        type=Path,
        default=Path("output/caltech_mars_top/mars_eval_400"),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("output/vlm_keypoint_draft_bench"),
    )
    parser.add_argument("--frames-per-regime", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="gemini-4-neon-xhigh")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["paper_full_frame"],
        help=(
            "Conditions to run: paper_full_frame, annolid_plain_crop, "
            "annolid_clahe_contour_crop, annolid_clahe_contour_rot180, "
            "annolid_tta_fusion, annolid_selective_vis_refine"
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    instances = load_stratified_mars_subset(
        args.mars_eval_dir,
        frames_per_regime=args.frames_per_regime,
        seed=args.seed,
    )
    print(
        f"Loaded {len(instances)} stratified MARS instances "
        f"({len({i['filename'] for i in instances})} frames across {len(REGIMES)} regimes).",
        flush=True,
    )

    summary: Dict[str, Any] = {
        "n_instances": len(instances),
        "frames_per_regime": args.frames_per_regime,
        "seed": args.seed,
        "results": {},
    }

    if not args.analyze_only:
        for cond in args.conditions:
            if cond == "annolid_tta_fusion":
                recs = build_tta_fused_records(
                    work_dir=args.work_dir, instances=instances, model=args.model
                )
            elif cond == "annolid_multiscale_fusion":
                recs = build_multiscale_fused_records(
                    work_dir=args.work_dir, instances=instances, model=args.model
                )
            elif cond == "annolid_multiscale_dual_fusion":
                recs = build_multiscale_fused_records(
                    work_dir=args.work_dir,
                    instances=instances,
                    model=args.model,
                    local_condition="annolid_dual_context_crop",
                    output_condition="annolid_multiscale_dual_fusion",
                )
            elif cond == "annolid_selective_vis_refine":
                recs = run_selective_visual_refinement(
                    mars_eval_dir=args.mars_eval_dir,
                    work_dir=args.work_dir,
                    instances=instances,
                    model=args.model,
                    max_workers=args.workers,
                    timeout_s=args.timeout,
                    overwrite=args.overwrite,
                )
            else:
                recs = run_condition(
                    mars_eval_dir=args.mars_eval_dir,
                    work_dir=args.work_dir,
                    instances=instances,
                    model=args.model,
                    condition=cond,
                    max_workers=args.workers,
                    timeout_s=args.timeout,
                    retries=args.retries,
                    overwrite=args.overwrite,
                )
            ev = evaluate_condition_records(instances=instances, records=recs)
            ev_clean = {k: v for k, v in ev.items() if k != "_kp_rows"}
            summary["results"][f"{args.model}::{cond}"] = ev_clean
            print(
                f"\n=== SUMMARY {args.model} :: {cond} ===\n"
                f"  PCK@5%={ev['pck5']}%  PCK@10%={ev['pck10']}% (95% CI {ev['pck10_ci95']})  "
                f"PCK@15%={ev['pck15']}%  PCK@20%={ev['pck20']}%\n"
                f"  med={ev['median_px']}px ({ev['median_L']}L)  mean={ev['mean_px']}px  "
                f"polarity={ev['polarity_pct']}%  chirality={ev['chirality_pct']}%\n"
                f"  by_strain={ev['by_strain']}\n"
                f"  by_regime={ev['by_regime']}\n"
                f"  conf_audit={ev['uncertainty_confidence']}  tta_audit={ev['uncertainty_tta']}\n",
                flush=True,
            )

    if args.summary_out is not None:
        atomic_write_json(args.summary_out, summary)
        atomic_write_text(
            args.summary_out.with_suffix(".txt"),
            json.dumps(summary, indent=2),
        )


if __name__ == "__main__":
    main()
