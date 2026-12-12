#!/usr/bin/env python3
"""Multi-mouse 3-human-rater Sturman OFT visual, VLM, and VLM->Student distillation benchmark.

Evaluates on N=192 stratified 3-rater-consensus 1-s windows across 8 real mice
(OFT_12, 14, 16, 38, 39, 51, 52, 54; 4 cameras CAM01-CAM04):
  1. Human-to-Human Inter-Rater Ceiling (Furkan, Jin, Oliver) on the exact 192 windows
  2. Egocentric 13-KP Pose (LOMO CV, trained on all 19 other mice = 11,210 human windows)
  3. Arena-Calibrated 13+5-KP Pose (LOMO CV, trained on all 19 other mice + manual corners)
  4. Supervised Local Pixel Classifier (ResNet-18 + unsupervised motion features, 8-fold LOMO)
  5. Zero-Shot Pose-Free VLM (gemini-4-neon-medium on 3x3 + arena contact sheets, 0 clicks)
  6. REAL End-to-End 0-Click VLM-Teacher -> Local Student Ethogram Distillation (8-fold LOMO)
  7. Conformal Active-Review Distillation (+20% highest-uncertainty training windows)
  8. Logit-Free Split Conformal Abstention (8-fold LOMO) using thinking_tokens & composite score

Usage:
  .venv/bin/python scripts/benchmark_sturman_oft_multimouse_visual_and_distill.py --prepare
  .venv/bin/python scripts/benchmark_sturman_oft_multimouse_visual_and_distill.py --run-vlm --workers 6
  .venv/bin/python scripts/benchmark_sturman_oft_multimouse_visual_and_distill.py --evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from annolid.services.vlm_benchmark_kit import (
    ResumableVLMTaskCache,
    audit_uncertainty_signals,
    combine_uncertainty_ranks,
    compute_cluster_bootstrap_ci,
    evaluate_group_conformal_abstention,
    paired_cluster_bootstrap_delta,
    run_agy_vision_json,
)

OFT_DIR = Path("output/open_datasets/sturman_oft")
WINDOWS_JSON = Path("output/beyond_point_clicking_bench/sturman_oft_8mice_windows.json")
GRID_DIR = Path("output/beyond_point_clicking_bench/sturman_oft_8mice_grids")
FEAT_NPZ = Path(
    "output/beyond_point_clicking_bench/sturman_oft_8mice_resnet18_feats.npz"
)
VLM_CACHE_DIR = Path("output/beyond_point_clicking_bench/sturman_oft_8mice_vlm_cache")
OUT_JSON = Path(
    "output/beyond_point_clicking_bench/sturman_oft_8mice_visual_distill.json"
)

CLASSES = ["Other", "Supported", "Unsupported", "Grooming"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
LABEL_ALIASES = {
    "other": "Other",
    "walking": "Other",
    "locomotion": "Other",
    "exploring": "Other",
    "resting": "Other",
    "supported": "Supported",
    "supported_rearing": "Supported",
    "wall_rearing": "Supported",
    "unsupported": "Unsupported",
    "unsupported_rearing": "Unsupported",
    "free_rearing": "Unsupported",
    "grooming": "Grooming",
    "self_grooming": "Grooming",
}
RATERS = ["Furkan", "Jin", "Oliver"]


def _normalize_label(raw: Any) -> Optional[str]:
    s = str(raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    return LABEL_ALIASES.get(s)


def _compute_median_background(video_path: Path, n_samples: int = 25) -> np.ndarray:
    """Unsupervised median background image (0 manual clicks, 0 pose)."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(150, max(151, total - 150), n_samples, dtype=int)
    frames = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def _detect_mouse_centroid_unsupervised(
    frame_bgr: np.ndarray, bg_gray: np.ndarray
) -> Tuple[int, int, float, float]:
    """Pure pixel-difference dark-mouse foreground centroid + area + elongation (0 pose!)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # Restrict search lightly to central image interior (exclude timestamp overlays in top/bottom 60px and side doors)
    diff = np.clip(bg_gray.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(
        np.uint8
    )
    mask = np.zeros_like(diff)
    y0, y1 = int(0.12 * h), int(0.90 * h)
    x0, x1 = int(0.16 * w), int(0.84 * w)
    roi = diff[y0:y1, x0:x1]
    thr = max(22, int(np.percentile(roi, 99.2)))
    mask[y0:y1, x0:x1] = (roi >= thr).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_l <= 1:
        return w // 2, h // 2, 0.0, 1.0
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cx, cy = int(round(centroids[best][0])), int(round(centroids[best][1]))
    area = float(stats[best, cv2.CC_STAT_AREA])
    bw = max(1.0, float(stats[best, cv2.CC_STAT_WIDTH]))
    bh = max(1.0, float(stats[best, cv2.CC_STAT_HEIGHT]))
    elong = max(bw, bh) / min(bw, bh)
    return cx, cy, area, elong


def _crop_square(frame: np.ndarray, cx: int, cy: int, size: int = 260) -> np.ndarray:
    h, w = frame.shape[:2]
    half = size // 2
    x0 = max(0, min(w - size, cx - half))
    y0 = max(0, min(h - size, cy - half))
    crop = frame[y0 : y0 + size, x0 : x0 + size]
    if crop.shape[0] != size or crop.shape[1] != size:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return crop


def _build_contact_sheet(
    frames_9: List[np.ndarray],
    bg_gray: np.ndarray,
    time_offsets_s: List[float],
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """Build dual-view pose-free contact sheet:
    - Top strip: 3 full-arena overview panels (t0, t_mid, t_end) showing exact arena walls
    - Main 3x3 grid: 9 zoomed 260x260 unsupervised foreground crops around the mouse
    Returns (contact_sheet_bgr, 9_crops_224, unsupervised_motion_vec).
    """
    centroids = [_detect_mouse_centroid_unsupervised(fr, bg_gray) for fr in frames_9]
    med_cx = int(round(float(np.median([c[0] for c in centroids]))))
    med_cy = int(round(float(np.median([c[1] for c in centroids]))))
    h, w = frames_9[0].shape[:2]

    # Top strip: 3 full-arena overview frames (crop fixed outer camera margins to highlight the arena box)
    ay0, ay1 = int(0.11 * h), int(0.91 * h)
    ax0, ax1 = int(0.15 * w), int(0.85 * w)
    top_tiles = []
    for idx, label in [
        (0, "Arena t=0.00s"),
        (4, "Arena t=0.50s"),
        (8, "Arena t=1.00s"),
    ]:
        arena_crop = frames_9[idx][ay0:ay1, ax0:ax1].copy()
        tile = cv2.resize(arena_crop, (300, 220), interpolation=cv2.INTER_AREA)
        cv2.putText(
            tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2
        )
        top_tiles.append(tile)
    top_row = np.hstack(top_tiles)  # (220, 900, 3)

    # Main 3x3 grid: 9 high-res zoomed crops (300x300 each -> 900x900) centered on the mouse!
    crops_224: List[np.ndarray] = []
    grid_rows = []
    for r in range(3):
        row_imgs = []
        for c in range(3):
            k = r * 3 + c
            crop = _crop_square(frames_9[k], med_cx, med_cy, size=260)
            crops_224.append(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA))
            tile = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_CUBIC)
            cv2.putText(
                tile,
                f"#{k + 1} ({time_offsets_s[k]:+.2f}s)",
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 255),
                2,
            )
            row_imgs.append(tile)
        grid_rows.append(np.hstack(row_imgs))
    grid = np.vstack(grid_rows)  # (900, 900, 3)
    sheet = np.vstack([top_row, grid])  # (1120, 900, 3)

    # Pure unsupervised pixel kinematics (0 pose clicks, 0 arena corner clicks!)
    xs = np.array([c[0] for c in centroids], dtype=np.float32)
    ys = np.array([c[1] for c in centroids], dtype=np.float32)
    areas = np.array([c[2] for c in centroids], dtype=np.float32)
    elongs = np.array([c[3] for c in centroids], dtype=np.float32)
    step_dists = np.hypot(np.diff(xs), np.diff(ys))
    net_disp = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
    # Temporal pixel diff energy inside the mouse crop (distinguishes grooming jitter vs stillness vs walking)
    grays = [
        cv2.cvtColor(cr, cv2.COLOR_BGR2GRAY).astype(np.float32) for cr in crops_224
    ]
    diffs = [float(np.mean(np.abs(grays[i + 1] - grays[i]))) for i in range(8)]
    motion_vec = np.array(
        [
            float(np.mean(step_dists)),
            float(np.std(step_dists)),
            float(np.max(step_dists)),
            net_disp,
            float(np.mean(areas)),
            float(np.std(areas)),
            float(np.min(areas)),
            float(np.mean(elongs)),
            float(np.std(elongs)),
            float(np.mean(diffs)),
            float(np.std(diffs)),
            float(np.max(diffs)),
            # Unsupervised image-relative position (NOT arena-calibrated corners)
            float(med_cx / max(1, w)),
            float(med_cy / max(1, h)),
        ],
        dtype=np.float32,
    )
    return sheet, crops_224, motion_vec


def prepare_grids_and_features() -> None:
    import torch
    import torchvision.models as tv_models
    import torchvision.transforms as T

    windows = json.loads(WINDOWS_JSON.read_text())
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    by_mouse: Dict[str, List[Dict[str, Any]]] = {}
    for w in windows:
        by_mouse.setdefault(w["mouse_id"], []).append(w)

    # Pretrained frozen ResNet-18 backbone (pure local pixel encoder for DeepEthogram baseline & local student!)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    weights = tv_models.ResNet18_Weights.DEFAULT
    backbone = tv_models.resnet18(weights=weights)
    backbone.fc = torch.nn.Identity()
    backbone.eval().to(device)
    tf = T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # Also measure local ResNet-18 student encoding speed (FPS) empirically!
    t_enc_start = time.monotonic()
    n_frames_encoded = 0

    win_ids: List[str] = []
    resnet_crop_feats: List[np.ndarray] = []
    resnet_arena_feats: List[np.ndarray] = []
    motion_feats: List[np.ndarray] = []

    for mid, mwins in sorted(by_mouse.items()):
        vpath = OFT_DIR / "videos" / f"{mid}.mp4"
        assert vpath.is_file(), f"Missing video: {vpath}"
        bg = _compute_median_background(vpath)
        cap = cv2.VideoCapture(str(vpath))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ay0, ay1 = int(0.11 * h), int(0.91 * h)
        ax0, ax1 = int(0.15 * w_img), int(0.85 * w_img)

        for item in mwins:
            cf = int(item["center_frame"])
            offsets = [-12, -9, -6, -3, 0, 3, 6, 9, 12]
            frames_9: List[np.ndarray] = []
            for off in offsets:
                fi = max(0, min(total_f - 1, cf + off))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr = cap.read()
                if not ok:
                    fr = (
                        frames_9[-1].copy()
                        if frames_9
                        else np.zeros((h, w_img, 3), dtype=np.uint8)
                    )
                frames_9.append(fr)

            sheet, crops_224, mvec = _build_contact_sheet(
                frames_9, bg, [off / 25.0 for off in offsets]
            )
            out_png = GRID_DIR / f"{item['window_id']}.png"
            cv2.imwrite(str(out_png), sheet)

            # Encode 9 zoomed crops + center full-arena crop with ResNet-18!
            arena_mid = cv2.resize(
                frames_9[4][ay0:ay1, ax0:ax1], (224, 224), interpolation=cv2.INTER_AREA
            )
            batch_imgs = crops_224 + [arena_mid]
            tensors = torch.stack(
                [tf(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in batch_imgs], dim=0
            ).to(device)
            with torch.inference_mode():
                emb = backbone(tensors).detach().cpu().numpy()  # (10, 512)
            n_frames_encoded += len(batch_imgs)
            crop_embs = emb[:9]  # (9, 512)
            # Temporal summary: mean, std, and end-minus-start delta of ResNet-18 embeddings!
            crop_feat = np.concatenate(
                [
                    np.mean(crop_embs, axis=0),
                    np.std(crop_embs, axis=0),
                    crop_embs[-1] - crop_embs[0],
                    crop_embs[4],
                ]
            ).astype(np.float32)  # (2048,)
            win_ids.append(item["window_id"])
            resnet_crop_feats.append(crop_feat)
            resnet_arena_feats.append(emb[9].astype(np.float32))
            motion_feats.append(mvec)
        cap.release()
        print(f"Prepared {len(mwins)} grids & ResNet-18 features for {mid}")

    enc_dt = time.monotonic() - t_enc_start
    enc_fps = n_frames_encoded / max(1e-6, enc_dt)
    np.savez_compressed(
        FEAT_NPZ,
        window_ids=np.asarray(win_ids),
        resnet_crop=np.vstack(resnet_crop_feats),
        resnet_arena=np.vstack(resnet_arena_feats),
        motion=np.vstack(motion_feats),
        encoding_fps=np.asarray([enc_fps], dtype=np.float32),
        device=np.asarray([str(device)]),
    )
    print(
        f"Saved {FEAT_NPZ} | ResNet-18 local throughput on {device}: {enc_fps:.1f} frames/s"
    )


def _oft_vlm_prompt(
    ego_telemetry: Optional[Dict[str, Any]] = None,
    *,
    neutral_telemetry: bool = False,
) -> str:
    base = (
        "You are an expert rodent behavioral ethologist scoring a 1.0-second Open Field Test (OFT) clip "
        "of a single black C57BL/6 mouse filmed from overhead.\n"
        "The image has TWO parts:\n"
        "- TOP ROW (3 panels): Full-arena overview at t=0.00s, t=0.50s, and t=1.00s showing all 4 arena walls.\n"
        "- MAIN 3x3 GRID (9 panels, #1 to #9, spanning 1.0 second): High-resolution zoom centered on the mouse.\n\n"
        "Classify the DOMINANT mouse behavior during this 1.0-second window into EXACTLY ONE of 4 classes:\n"
        "1. `Supported`: Supported rearing — mouse rears up on its hind legs WITH its forepaws/snout pressing "
        "against or climbing up one of the vertical arena walls (body shortened/foreshortened right against the wall, "
        "often facing directly into the wall border with hind legs on the floor).\n"
        "2. `Unsupported`: Unsupported (free-standing) rearing — mouse rears upright on its hind legs in the OPEN "
        "arena AWAY from the walls without touching any wall (body appears strongly foreshortened/compact/vertical "
        "from above, casting a distinct upright shadow or head lifted cleanly off the floor in open space).\n"
        "3. `Grooming`: Self-grooming — mouse remains largely stationary in one spot, curled/hunched into a compact "
        "rounded posture while rapidly wiping its face/snout/ears or licking its flank/abdomen with forepaws.\n"
        "4. `Other`: Normal horizontal locomotion (walking/running on all four paws), turning, sniffing the floor "
        "horizontally, or quiet quadrupedal standing/pausing on all four paws (not rearing and not grooming).\n\n"
        "Carefully check BOTH the Top Row (wall contact vs open floor) AND the 3x3 Zoom Grid (posture elongation vs "
        "vertical foreshortening vs hunched stationary self-grooming across the 9 frames).\n"
    )
    if ego_telemetry is not None and neutral_telemetry:
        base += (
            "\nMeasured EGOCENTRIC kinematic telemetry for this mouse (calibrated against THIS mouse's own full-session "
            "median; NO arena-wall coordinates are included — inspect the image for wall contact):\n"
            f"- Nose-to-tailbase length: {ego_telemetry['nose_tb_ratio_vs_session_median']:.2f}x session median "
            f"(15th-pct min {ego_telemetry['nose_tb_min_ratio']:.2f}x)\n"
            f"- Neck-to-tailbase torso length: {ego_telemetry['torso_ratio_vs_session_median']:.2f}x session median\n"
            f"- Body aspect ratio (length / width): {ego_telemetry['aspect_ratio']:.2f} "
            f"(vs session median {ego_telemetry['session_median_aspect_ratio']:.2f})\n"
            f"- Body-center speed: mean {ego_telemetry['mean_speed_px_per_frame']:.2f} px/frame "
            f"(90th-pct max {ego_telemetry['max_speed_px_per_frame']:.2f} px/frame)\n"
            f"- Head angular turn speed: {ego_telemetry['mean_head_turn_rad']:.2f} rad\n"
            "Use both the visual contact sheet AND these quantitative measurements carefully; "
            "trust visual pixels if pose geometry appears noisy or ambiguous.\n"
        )
    elif ego_telemetry is not None:
        base += (
            "\nMeasured EGOCENTRIC kinematic telemetry for this mouse (calibrated against THIS mouse's own full-session "
            "median; NO arena-wall coordinates are included — inspect the image for wall contact!):\n"
            f"- Nose-to-tailbase length: {ego_telemetry['nose_tb_ratio_vs_session_median']:.2f}x session median "
            f"(min {ego_telemetry['nose_tb_min_ratio']:.2f}x; note: upright rearing & grooming foreshorten body length "
            "below ~0.82x, whereas horizontal walking/exploring stays near ~0.95x-1.20x)\n"
            f"- Neck-to-tailbase torso length: {ego_telemetry['torso_ratio_vs_session_median']:.2f}x session median\n"
            f"- Body aspect ratio (length / width): {ego_telemetry['aspect_ratio']:.2f} "
            f"(vs session median {ego_telemetry['session_median_aspect_ratio']:.2f})\n"
            f"- Body-center speed: mean {ego_telemetry['mean_speed_px_per_frame']:.2f} px/frame "
            f"(max {ego_telemetry['max_speed_px_per_frame']:.2f} px/frame; rearing & grooming have low locomotion speed, "
            "whereas walking/exploring has higher displacement)\n"
            f"- Head angular turn speed: {ego_telemetry['mean_head_turn_rad']:.2f} rad\n"
            "Fuse BOTH the visual evidence (wall contact vs open floor vs paw-to-face grooming) AND these "
            "session-normalized kinematic measurements to distinguish true upright rearing/grooming from flat horizontal pauses!\n"
        )
    base += (
        "\nReturn ONLY valid JSON with keys:\n"
        "{\n"
        '  "behavior": "Supported" | "Unsupported" | "Grooming" | "Other",\n'
        '  "confidence": <float 0.0 to 1.0>,\n'
        '  "wall_contact": true | false,\n'
        '  "brief_evidence": "<1 short sentence describing visual + kinematic cue>"\n'
        "}"
    )
    return base


def _compute_egocentric_telemetry_by_window(
    windows: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Compute strictly EGOCENTRIC session-normalized kinematic telemetry (ZERO arena corners!)."""
    by_dlc: Dict[str, List[Dict[str, Any]]] = {}
    for w in windows:
        by_dlc.setdefault(w["dlc_file"], []).append(w)

    out: Dict[str, Dict[str, float]] = {}
    for dlc_file, wlist in by_dlc.items():
        df = pd.read_csv(OFT_DIR / "dlc_csvs" / dlc_file, header=[1, 2], index_col=0)
        nose = np.stack(
            [df[("nose", "x")].to_numpy(float), df[("nose", "y")].to_numpy(float)],
            axis=1,
        )
        neck = np.stack(
            [df[("neck", "x")].to_numpy(float), df[("neck", "y")].to_numpy(float)],
            axis=1,
        )
        bc = np.stack(
            [
                df[("bodycentre", "x")].to_numpy(float),
                df[("bodycentre", "y")].to_numpy(float),
            ],
            axis=1,
        )
        bcl = np.stack(
            [df[("bcl", "x")].to_numpy(float), df[("bcl", "y")].to_numpy(float)], axis=1
        )
        bcr = np.stack(
            [df[("bcr", "x")].to_numpy(float), df[("bcr", "y")].to_numpy(float)], axis=1
        )
        tb = np.stack(
            [
                df[("tailbase", "x")].to_numpy(float),
                df[("tailbase", "y")].to_numpy(float),
            ],
            axis=1,
        )

        nose_tb = np.linalg.norm(nose - tb, axis=1)
        torso = np.linalg.norm(neck - tb, axis=1)
        bwidth = np.linalg.norm(bcl - bcr, axis=1) + 1e-4
        aspect = nose_tb / bwidth
        speed = np.zeros(len(df), dtype=float)
        speed[1:] = np.linalg.norm(np.diff(bc, axis=0), axis=1)
        axis = neck - tb
        body_ang = np.arctan2(axis[:, 1], axis[:, 0])
        head_ang = np.arctan2(nose[:, 1] - neck[:, 1], nose[:, 0] - neck[:, 0])
        head_turn = np.abs(
            np.arctan2(np.sin(head_ang - body_ang), np.cos(head_ang - body_ang))
        )

        med_ntb = float(np.median(nose_tb[125 : min(len(df) - 125, 14875)])) + 1e-4
        med_torso = float(np.median(torso[125 : min(len(df) - 125, 14875)])) + 1e-4
        med_aspect = float(np.median(aspect[125 : min(len(df) - 125, 14875)]))

        for w in wlist:
            cf = int(w["center_frame"])
            sl = slice(max(0, cf - 12), min(len(df), cf + 13))
            out[w["window_id"]] = {
                "nose_tb_ratio_vs_session_median": float(
                    np.mean(nose_tb[sl]) / med_ntb
                ),
                "nose_tb_min_ratio": float(np.percentile(nose_tb[sl], 15) / med_ntb),
                "torso_ratio_vs_session_median": float(np.mean(torso[sl]) / med_torso),
                "aspect_ratio": float(np.mean(aspect[sl])),
                "session_median_aspect_ratio": med_aspect,
                "mean_speed_px_per_frame": float(np.mean(speed[sl])),
                "max_speed_px_per_frame": float(np.percentile(speed[sl], 90)),
                "mean_head_turn_rad": float(np.mean(head_turn[sl])),
            }
    return out


def run_vlm_pass(model: str, workers: int, mode: str = "zeroshot") -> None:
    windows = json.loads(WINDOWS_JSON.read_text())
    cache = ResumableVLMTaskCache(VLM_CACHE_DIR)
    uses_tel = mode in {"telemetry", "neutral_telemetry"}
    ego_tel = _compute_egocentric_telemetry_by_window(windows) if uses_tel else {}
    cond_map = {
        "zeroshot": "zeroshot_dualview",
        "telemetry": "egocentric_telemetry_dualview",
        "neutral_telemetry": "neutral_telemetry_dualview",
    }
    condition = cond_map[mode]

    def _valid(obj: Optional[Dict[str, Any]]) -> bool:
        return (
            isinstance(obj, dict) and _normalize_label(obj.get("behavior")) is not None
        )

    def _worker(item: Dict[str, Any]) -> Dict[str, Any]:
        img_p = GRID_DIR / f"{item['window_id']}.png"
        prompt = _oft_vlm_prompt(
            ego_tel.get(item["window_id"]) if uses_tel else None,
            neutral_telemetry=(mode == "neutral_telemetry"),
        )
        res = run_agy_vision_json(
            prompt=prompt,
            image_paths=[img_p],
            model=model,
            retries=1,
            validator=_valid,
        )
        parsed = res.parsed_json or {}
        return {
            "window_id": item["window_id"],
            "mouse_id": item["mouse_id"],
            "gt_label": item["gt_label"],
            "pred_label": _normalize_label(parsed.get("behavior")),
            "confidence": float(parsed.get("confidence", 0.5))
            if isinstance(parsed.get("confidence"), (int, float))
            else 0.5,
            "wall_contact": bool(parsed.get("wall_contact", False)),
            "brief_evidence": str(parsed.get("brief_evidence", "")),
            "ok": bool(res.ok),
            "elapsed_s": round(float(res.elapsed_s), 2),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "thinking_tokens": res.thinking_tokens,
            "error": res.error,
        }

    counter = [0, 0]

    def _progress(iid: str, rec: Dict[str, Any], cached: bool) -> None:
        counter[0] += 1
        if rec.get("pred_label") == rec.get("gt_label"):
            counter[1] += 1
        if counter[0] % 16 == 0 or counter[0] == len(windows):
            print(
                f"  [{mode} {counter[0]:3d}/{len(windows)}] running_acc={100 * counter[1] / counter[0]:5.1f}% "
                f"(last={iid}: gt={rec.get('gt_label')} pred={rec.get('pred_label')} "
                f"think={rec.get('thinking_tokens')} {'CACHED' if cached else 'LIVE'})",
                flush=True,
            )

    done = cache.run_cached_batch(
        items=windows,
        item_id_fn=lambda it: it["window_id"],
        worker_fn=_worker,
        model=model,
        condition=condition,
        max_workers=workers,
        is_valid_fn=lambda r: bool(r.get("ok") and r.get("pred_label") in CLASS_TO_IDX),
        on_item_done=_progress,
    )
    ok_cnt = sum(1 for v in done.values() if v.get("ok") and v.get("pred_label"))
    acc_cnt = sum(1 for v in done.values() if v.get("pred_label") == v.get("gt_label"))
    print(
        f"VLM [{model}/{mode}] complete: {ok_cnt}/{len(windows)} valid | Acc={100 * acc_cnt / max(1, ok_cnt):.1f}%"
    )


def _natural_prevalence_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    priors: Sequence[float],
) -> Dict[str, Any]:
    """Bayes prior-weighted precision, recall, and F1 under natural cohort prevalence."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).astype(np.float64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cond = cm / row_sums  # P(pred=j | true=i)
    pi = np.asarray(priors, dtype=np.float64)
    pi = pi / np.sum(pi)
    joint = pi[:, None] * cond  # P_nat(true=i, pred=j)
    out: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    for c, cname in enumerate(CLASSES):
        tp = float(joint[c, c])
        pred_pos = float(np.sum(joint[:, c]))
        true_pos = float(pi[c])
        prec = tp / pred_pos if pred_pos > 1e-12 else 0.0
        rec = tp / true_pos if true_pos > 1e-12 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0
        out[cname] = {
            "natural_precision": round(prec, 4),
            "natural_recall": round(rec, 4),
            "natural_f1": round(f1, 4),
        }
        f1s.append(f1)
    return {
        "natural_macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": out,
    }


def _metrics_bundle(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mice: np.ndarray,
    natural_priors: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    acc = float(np.mean(y_true == y_pred))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)
    )
    per_cls = f1_score(
        y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    kappa = float(cohen_kappa_score(y_true, y_pred, labels=[0, 1, 2, 3]))
    rear = np.isin(y_true, [1, 2])
    rear_f1 = float(
        f1_score(
            y_true[rear], y_pred[rear], labels=[1, 2], average="macro", zero_division=0
        )
    )
    rear_unfiltered_f1 = float(0.5 * (per_cls[1] + per_cls[2]))
    # Exact S vs U accuracy among windows that are BOTH true rearing AND predicted rearing
    both_rear = np.isin(y_true, [1, 2]) & np.isin(y_pred, [1, 2])
    n_both_rear = int(np.sum(both_rear))
    n_both_rear_ok = int(np.sum(both_rear & (y_true == y_pred)))
    n_s_to_u = int(np.sum((y_true == 1) & (y_pred == 2)))
    n_u_to_s = int(np.sum((y_true == 2) & (y_pred == 1)))
    # Mouse-clustered accuracy & macro-F1 CIs!
    per_m_acc: Dict[str, List[float]] = {}
    per_m_f1: Dict[str, List[float]] = {}
    for m in sorted(set(mice.tolist())):
        mm = mice == m
        per_m_acc[m] = [
            1.0 if int(a == b) else 0.0 for a, b in zip(y_true[mm], y_pred[mm])
        ]
        per_m_f1[m] = [
            float(
                f1_score(
                    y_true[mm],
                    y_pred[mm],
                    labels=[0, 1, 2, 3],
                    average="macro",
                    zero_division=0,
                )
            )
        ]
    _, acc_lo, acc_hi = compute_cluster_bootstrap_ci(
        per_m_acc, n_resamples=5000, seed=42
    )
    _, f1_lo, f1_hi = compute_cluster_bootstrap_ci(per_m_f1, n_resamples=5000, seed=42)
    res = {
        "accuracy_pct": round(100.0 * acc, 2),
        "accuracy_cluster_ci95_pct": [
            round(100.0 * acc_lo, 2),
            round(100.0 * acc_hi, 2),
        ],
        "macro_f1": round(macro_f1, 4),
        "macro_f1_cluster_ci95": [round(f1_lo, 4), round(f1_hi, 4)],
        "cohen_kappa": round(kappa, 4),
        "rearing_supp_vs_unsupp_f1": round(rear_f1, 4),
        "rearing_unfiltered_f1": round(rear_unfiltered_f1, 4),
        "rearing_conditional_su_audit": {
            "n_true_and_pred_rearing": n_both_rear,
            "n_exact_su_correct": n_both_rear_ok,
            "exact_su_acc_pct": round(100.0 * n_both_rear_ok / max(1, n_both_rear), 2),
            "n_supported_as_unsupported": n_s_to_u,
            "n_unsupported_as_supported": n_u_to_s,
        },
        "per_class_f1": {CLASSES[i]: round(float(per_cls[i]), 4) for i in range(4)},
        "_per_mouse_acc": per_m_acc,
        "_per_mouse_f1": per_m_f1,
    }
    if natural_priors is not None:
        res["natural_prevalence_bayes"] = _natural_prevalence_metrics(
            y_true, y_pred, natural_priors
        )
    return res


def evaluate_all(model: str) -> None:
    # Import pose feature builder from the 20-mouse script so we score pose on the EXACT same 192 windows!
    import sys

    sys.path.insert(0, str(Path("scripts").resolve()))
    import benchmark_sturman_oft_20mice_pose as pose_mod

    windows = json.loads(WINDOWS_JSON.read_text())
    npz = np.load(FEAT_NPZ)
    id_to_row = {str(k): i for i, k in enumerate(npz["window_ids"])}
    order = [id_to_row[w["window_id"]] for w in windows]
    X_crop = npz["resnet_crop"][order]
    X_arena = npz["resnet_arena"][order]
    X_mot = npz["motion"][order]
    X_vis_full = np.hstack(
        [X_crop, X_arena, X_mot]
    )  # 2048 + 512 + 14 = 2574-d pure pose-free visual features!
    enc_fps = float(npz["encoding_fps"][0])
    enc_dev = str(npz["device"][0])

    y_true = np.asarray([int(w["gt_idx"]) for w in windows], dtype=np.int8)
    mice = np.asarray([w["mouse_id"] for w in windows])
    uniq_mice = sorted(set(mice.tolist()))

    # 1. Human-to-Human inter-rater ceiling on the EXACT 192 windows (including unanimous 3/3 census)!
    n_unanimous_3of3 = sum(1 for w in windows if int(w.get("rater_agreement", 0)) == 3)
    # Load natural cohort prevalence priors from 20-mouse census
    pose20_p = Path(
        "output/beyond_point_clicking_bench/sturman_oft_20mice_pose_audit.json"
    )
    if pose20_p.is_file():
        cnts20 = json.loads(pose20_p.read_text())["class_counts_1s_windows"]
        tot20 = float(sum(cnts20[c] for c in CLASSES))
        nat_priors = [cnts20[c] / tot20 for c in CLASSES]
    else:
        nat_priors = [0.805, 0.137, 0.033, 0.025]

    rater_y = {
        e: np.asarray([CLASS_TO_IDX[w["raters"][e]] for w in windows], dtype=np.int8)
        for e in RATERS
    }
    pair_f1s, pair_accs, pair_rears = [], [], []
    for i in range(len(RATERS)):
        for j in range(i + 1, len(RATERS)):
            r1, r2 = RATERS[i], RATERS[j]
            m = _metrics_bundle(rater_y[r1], rater_y[r2], mice, nat_priors)
            pair_f1s.append(m["macro_f1"])
            pair_accs.append(m["accuracy_pct"])
            pair_rears.append(m["rearing_supp_vs_unsupp_f1"])
    human_ceiling = {
        "n_unanimous_3of3": n_unanimous_3of3,
        "unanimous_3of3_pct": round(100.0 * n_unanimous_3of3 / float(len(windows)), 2),
        "natural_cohort_priors": {
            CLASSES[i]: round(nat_priors[i], 4) for i in range(4)
        },
        "mean_pairwise_accuracy_pct": round(float(np.mean(pair_accs)), 2),
        "mean_pairwise_macro_f1": round(float(np.mean(pair_f1s)), 4),
        "mean_pairwise_rearing_supp_vs_unsupp_f1": round(float(np.mean(pair_rears)), 4),
        "vs_consensus_mean_macro_f1": round(
            float(
                np.mean(
                    [
                        f1_score(
                            y_true, rater_y[e], labels=[0, 1, 2, 3], average="macro"
                        )
                        for e in RATERS
                    ]
                )
            ),
            4,
        ),
    }

    # 2. Pose baselines trained on ALL 19 other mice (11,210 human windows -> MAXIMUM fair advantage for pose!)
    #    evaluated on the exact 192 windows!
    dlc_map, bouts = pose_mod._load_human_labels()
    all_mice = sorted(dlc_map.keys(), key=lambda m: int(m.split("_")[1]))
    pose_X_ego, pose_X_are, pose_y, pose_m, pose_centers = [], [], [], [], []
    for mid in all_mice:
        dlc_path = OFT_DIR / "dlc_csvs" / dlc_map[mid]
        n_f = sum(1 for _ in dlc_path.open()) - 3
        per_r, _, _ = pose_mod._rasterize_rater_labels(n_f, bouts[mid])
        f0, f1 = int(5 * 25), min(n_f - 15, int(595 * 25))
        ctrs = np.arange(f0 + 12, f1 - 12, 25, dtype=int)
        feats = pose_mod._extract_window_features(dlc_path, ctrs, half_win=12)
        wy = np.zeros(len(ctrs), dtype=np.int8)
        for i, c in enumerate(ctrs):
            sl = slice(int(c) - 12, int(c) + 13)
            rv = [
                int(
                    np.unique(per_r[e][sl], return_counts=True)[0][
                        np.argmax(np.unique(per_r[e][sl], return_counts=True)[1])
                    ]
                )
                for e in RATERS
            ]
            vs, cs = np.unique(rv, return_counts=True)
            wy[i] = int(vs[np.argmax(cs)]) if np.max(cs) >= 2 else 0
        pose_X_ego.append(feats["egocentric_pose"])
        pose_X_are.append(feats["arena_calibrated_pose"])
        pose_y.append(wy)
        pose_m.extend([mid] * len(ctrs))
        pose_centers.extend([int(c) for c in ctrs])
    P_ego = np.vstack(pose_X_ego)
    P_are = np.vstack(pose_X_are)
    P_y = np.concatenate(pose_y)
    P_m = np.asarray(pose_m)
    P_c = np.asarray(pose_centers)

    # Map the 192 windows to global indices
    key_to_gidx = {(m, int(c)): i for i, (m, c) in enumerate(zip(P_m, P_c))}
    g_idxs = np.asarray(
        [key_to_gidx[(w["mouse_id"], int(w["center_frame"]))] for w in windows]
    )

    ego_pred_192 = np.zeros(len(windows), dtype=np.int8)
    are_pred_192 = np.zeros(len(windows), dtype=np.int8)
    ego_pred_168 = np.zeros(len(windows), dtype=np.int8)
    are_pred_168 = np.zeros(len(windows), dtype=np.int8)
    ego_pred_168_hgb = np.zeros(len(windows), dtype=np.int8)
    are_pred_168_hgb = np.zeros(len(windows), dtype=np.int8)
    ego_pred_168_rf = np.zeros(len(windows), dtype=np.int8)
    are_pred_168_rf = np.zeros(len(windows), dtype=np.int8)
    P_ego_192 = P_ego[g_idxs]
    P_are_192 = P_are[g_idxs]
    for m in uniq_mice:
        tr = P_m != m
        te_local = np.where(mice == m)[0]
        te_g = g_idxs[te_local]
        for P_mat, out_arr in [(P_ego, ego_pred_192), (P_are, are_pred_192)]:
            clf = HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=6,
                learning_rate=0.06,
                class_weight="balanced",
                random_state=42,
            )
            clf.fit(P_mat[tr], P_y[tr])
            out_arr[te_local] = clf.predict(P_mat[te_g])
        # Matched training budget (168w from the other 7 video mice) across LogReg, HGB, AND RandomForest!
        tr_l = mice != m
        for P_mat_l, out_lr, out_hgb, out_rf in [
            (P_ego_192, ego_pred_168, ego_pred_168_hgb, ego_pred_168_rf),
            (P_are_192, are_pred_168, are_pred_168_hgb, are_pred_168_rf),
        ]:
            clf_l = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.2, max_iter=1000, class_weight="balanced", random_state=42
                ),
            )
            clf_l.fit(P_mat_l[tr_l], y_true[tr_l])
            out_lr[te_local] = clf_l.predict(P_mat_l[te_local])

            clf_hg = HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=4,
                learning_rate=0.06,
                class_weight="balanced",
                random_state=42,
            )
            clf_hg.fit(P_mat_l[tr_l], y_true[tr_l])
            out_hgb[te_local] = clf_hg.predict(P_mat_l[te_local])

            clf_rf = RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                class_weight="balanced",
                random_state=42,
            )
            clf_rf.fit(P_mat_l[tr_l], y_true[tr_l])
            out_rf[te_local] = clf_rf.predict(P_mat_l[te_local])

    # 3. Supervised Local Pixel Classifier (ResNet-18 + unsupervised motion, 8-fold LOMO, 100% Human Labels!)
    sup_vis_pred = np.zeros(len(windows), dtype=np.int8)
    sup_vis_prob = np.zeros((len(windows), 4), dtype=np.float32)
    sup_hyb_pred = np.zeros(len(windows), dtype=np.int8)
    X_hybrid = np.hstack([X_vis_full, P_ego_192])
    for m in uniq_mice:
        tr = mice != m
        test_mask = mice == m
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.05, max_iter=1000, class_weight="balanced", random_state=42
            ),
        )
        clf.fit(X_vis_full[tr], y_true[tr])
        sup_vis_pred[test_mask] = clf.predict(X_vis_full[test_mask])
        sup_vis_prob[test_mask] = clf.predict_proba(X_vis_full[test_mask])

        clf_h = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.05, max_iter=1000, class_weight="balanced", random_state=42
            ),
        )
        clf_h.fit(X_hybrid[tr], y_true[tr])
        sup_hyb_pred[test_mask] = clf_h.predict(X_hybrid[test_mask])

    # 4. Load Zero-Shot, Neutral-Telemetry, and Heuristic-<0.82x Telemetry VLM caches!
    cache = ResumableVLMTaskCache(VLM_CACHE_DIR)
    vlm_modes: Dict[str, Dict[str, Any]] = {}
    for m_key, cond in [
        ("zeroshot", "zeroshot_dualview"),
        ("neutral_telemetry", "neutral_telemetry_dualview"),
        ("q4_telemetry", "egocentric_telemetry_dualview"),
    ]:
        preds = np.zeros(len(windows), dtype=np.int8)
        confs = np.zeros(len(windows), dtype=np.float32)
        thinks = np.zeros(len(windows), dtype=np.float32)
        in_tok, out_tok, elap = [], [], []
        ok_all = True
        for i, w in enumerate(windows):
            rec = cache.load(model=model, condition=cond, item_id=w["window_id"])
            if not rec or rec.get("pred_label") not in CLASS_TO_IDX:
                ok_all = False
                break
            preds[i] = CLASS_TO_IDX[rec["pred_label"]]
            confs[i] = float(rec.get("confidence", 0.5))
            thinks[i] = float(rec.get("thinking_tokens") or 0)
            if rec.get("input_tokens"):
                in_tok.append(int(rec["input_tokens"]))
            if rec.get("output_tokens"):
                out_tok.append(int(rec["output_tokens"]))
            elap.append(float(rec.get("elapsed_s", 0.0)))
        if ok_all:
            vlm_modes[m_key] = {
                "preds": preds,
                "confs": confs,
                "thinks": thinks,
                "in_tok": in_tok,
                "out_tok": out_tok,
                "elapsed": elap,
            }
    assert "zeroshot" in vlm_modes, "Missing zeroshot VLM cache!"
    vlm_preds = vlm_modes["zeroshot"]["preds"]
    vlm_conf = vlm_modes["zeroshot"]["confs"]
    vlm_think = vlm_modes["zeroshot"]["thinks"]
    vlm_in_tok = vlm_modes["zeroshot"]["in_tok"]
    vlm_out_tok = vlm_modes["zeroshot"]["out_tok"]
    vlm_elapsed = vlm_modes["zeroshot"]["elapsed"]

    # Class-conditional foreshortening distribution & telemetry shift forensics!
    ego_tel_map = _compute_egocentric_telemetry_by_window(windows)
    foreshortening_audit: Dict[str, Any] = {}
    for c_idx, c_name in enumerate(CLASSES):
        ratios = [
            ego_tel_map[w["window_id"]]["nose_tb_ratio_vs_session_median"]
            for i, w in enumerate(windows)
            if int(y_true[i]) == c_idx
        ]
        arr_r = np.asarray(ratios, dtype=float)
        foreshortening_audit[c_name] = {
            "n": len(ratios),
            "median_ratio": round(float(np.median(arr_r)), 3),
            "mean_ratio": round(float(np.mean(arr_r)), 3),
            "pct_ge_0.82": round(100.0 * float(np.mean(arr_r >= 0.82)), 1),
            "pct_ge_0.95": round(100.0 * float(np.mean(arr_r >= 0.95)), 1),
            "pct_lt_0.72": round(100.0 * float(np.mean(arr_r < 0.72)), 1),
        }

    telemetry_shift_forensics: Dict[str, Any] = {}
    for m_key in ["neutral_telemetry", "q4_telemetry"]:
        if m_key not in vlm_modes:
            continue
        p_tel = vlm_modes[m_key]["preds"]
        broken = (vlm_preds == y_true) & (p_tel != y_true)
        fixed = (vlm_preds != y_true) & (p_tel == y_true)
        broken_by_shift: Dict[str, int] = {}
        for i in np.where(broken)[0]:
            k_sh = f"{CLASSES[int(y_true[i])]}->{CLASSES[int(p_tel[i])]}"
            broken_by_shift[k_sh] = broken_by_shift.get(k_sh, 0) + 1
        fixed_by_true: Dict[str, int] = {}
        for i in np.where(fixed)[0]:
            k_tr = CLASSES[int(y_true[i])]
            fixed_by_true[k_tr] = fixed_by_true.get(k_tr, 0) + 1
        telemetry_shift_forensics[m_key] = {
            "n_broken_vs_zeroshot": int(np.sum(broken)),
            "n_fixed_vs_zeroshot": int(np.sum(fixed)),
            "broken_to_other_count": int(np.sum(broken & (p_tel == 0))),
            "broken_by_true_to_pred": broken_by_shift,
            "fixed_by_true_class": fixed_by_true,
        }

    # 5. REAL End-to-End 0-Click VLM-Teacher -> Local Student Ethogram Distillation (strict 8-fold LOMO CV!)
    #    Includes distilled visual, pose-ego, pose-arena, hybrid, pure-thinking active20, AND 100-seed MC random review!
    def _run_distillation(
        t_preds: np.ndarray,
        t_confs: np.ndarray,
        t_thinks: np.ndarray,
        run_mc100: bool = False,
    ) -> Dict[str, Any]:
        d_vis_0 = np.zeros(len(windows), dtype=np.int8)
        d_vis_0_prob = np.zeros((len(windows), 4), dtype=np.float32)
        d_ego_0 = np.zeros(len(windows), dtype=np.int8)
        d_are_0 = np.zeros(len(windows), dtype=np.int8)
        d_hyb_0 = np.zeros(len(windows), dtype=np.int8)
        d_hyb_0_prob = np.zeros((len(windows), 4), dtype=np.float32)
        d_vis_act20 = np.zeros(len(windows), dtype=np.int8)
        d_vis_act20_think = np.zeros(len(windows), dtype=np.int8)
        d_hyb_act20 = np.zeros(len(windows), dtype=np.int8)
        d_vis_rnd20 = np.zeros(len(windows), dtype=np.int8)
        n_mc = 100 if run_mc100 else 1
        mc_vis_rnd = np.zeros((n_mc, len(windows)), dtype=np.int8)

        for fold_idx, m in enumerate(uniq_mice):
            tr = mice != m
            test_mask = mice == m
            tr_idxs = np.where(tr)[0]

            clf_0 = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.05, max_iter=1000, class_weight="balanced", random_state=42
                ),
            )
            clf_0.fit(X_vis_full[tr], t_preds[tr])
            d_vis_0[test_mask] = clf_0.predict(X_vis_full[test_mask])
            d_vis_0_prob[test_mask] = clf_0.predict_proba(X_vis_full[test_mask])

            for P_m_in, out_p in [(P_ego_192, d_ego_0), (P_are_192, d_are_0)]:
                clf_p = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=0.2, max_iter=1000, class_weight="balanced", random_state=42
                    ),
                )
                clf_p.fit(P_m_in[tr], t_preds[tr])
                out_p[test_mask] = clf_p.predict(P_m_in[test_mask])

            clf_h = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.05, max_iter=1000, class_weight="balanced", random_state=42
                ),
            )
            clf_h.fit(X_hybrid[tr], t_preds[tr])
            d_hyb_0[test_mask] = clf_h.predict(X_hybrid[test_mask])
            d_hyb_0_prob[test_mask] = clf_h.predict_proba(X_hybrid[test_mask])

            tr_u = combine_uncertainty_ranks(
                {
                    "thinking": (t_thinks[tr_idxs].tolist(), 0.5),
                    "self_conf": ((1.0 - t_confs[tr_idxs]).tolist(), 0.5),
                }
            )
            k_rev = max(1, int(round(0.20 * len(tr_idxs))))
            top_local = np.argsort(tr_u)[::-1][:k_rev]
            y_act = t_preds[tr].copy()
            y_act[top_local] = y_true[tr][top_local]

            top_think = np.argsort(t_thinks[tr_idxs])[::-1][:k_rev]
            y_act_t = t_preds[tr].copy()
            y_act_t[top_think] = y_true[tr][top_think]

            for y_lbl, out_arr, X_in in [
                (y_act, d_vis_act20, X_vis_full),
                (y_act_t, d_vis_act20_think, X_vis_full),
                (y_act, d_hyb_act20, X_hybrid),
            ]:
                clf_a = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=0.05, max_iter=1000, class_weight="balanced", random_state=42
                    ),
                )
                clf_a.fit(X_in[tr], y_lbl)
                out_arr[test_mask] = clf_a.predict(X_in[test_mask])

            for s_idx in range(n_mc):
                rng = np.random.default_rng(1000 * s_idx + 42 + fold_idx)
                rand_local = rng.choice(len(tr_idxs), size=k_rev, replace=False)
                y_rnd = t_preds[tr].copy()
                y_rnd[rand_local] = y_true[tr][rand_local]
                clf_vr = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=0.05, max_iter=1000, class_weight="balanced", random_state=42
                    ),
                )
                clf_vr.fit(X_vis_full[tr], y_rnd)
                mc_vis_rnd[s_idx, test_mask] = clf_vr.predict(X_vis_full[test_mask])
                if s_idx == 0:
                    d_vis_rnd20[test_mask] = mc_vis_rnd[0, test_mask]

        mc_summary = None
        if run_mc100:
            f1s = [
                float(
                    f1_score(
                        y_true,
                        mc_vis_rnd[s],
                        labels=[0, 1, 2, 3],
                        average="macro",
                        zero_division=0,
                    )
                )
                for s in range(n_mc)
            ]
            accs = [
                100.0 * float(np.mean(y_true == mc_vis_rnd[s])) for s in range(n_mc)
            ]
            comp_f1 = float(
                f1_score(
                    y_true,
                    d_vis_act20,
                    labels=[0, 1, 2, 3],
                    average="macro",
                    zero_division=0,
                )
            )
            think_f1 = float(
                f1_score(
                    y_true,
                    d_vis_act20_think,
                    labels=[0, 1, 2, 3],
                    average="macro",
                    zero_division=0,
                )
            )
            n_ge_comp = sum(1 for v in f1s if v >= comp_f1 - 1e-12)
            n_ge_think = sum(1 for v in f1s if v >= think_f1 - 1e-12)
            mc_summary = {
                "n_seeds": n_mc,
                "random20_macro_f1_mean": round(float(np.mean(f1s)), 4),
                "random20_macro_f1_std": round(float(np.std(f1s, ddof=1)), 4),
                "random20_accuracy_mean_pct": round(float(np.mean(accs)), 2),
                "random20_accuracy_std_pct": round(float(np.std(accs, ddof=1)), 2),
                "composite_active20_macro_f1": round(comp_f1, 4),
                "composite_p_mc_one_sided": round(
                    (1.0 + n_ge_comp) / float(n_mc + 1), 4
                ),
                "thinking_only_active20_macro_f1": round(think_f1, 4),
                "thinking_only_p_mc_one_sided": round(
                    (1.0 + n_ge_think) / float(n_mc + 1), 4
                ),
            }

        return {
            "vis_0click": d_vis_0,
            "vis_0click_prob": d_vis_0_prob,
            "ego_pose_0click": d_ego_0,
            "arena_pose_0click": d_are_0,
            "hyb_0click": d_hyb_0,
            "hyb_0click_prob": d_hyb_0_prob,
            "vis_active20": d_vis_act20,
            "vis_active20_thinking_only": d_vis_act20_think,
            "hyb_active20": d_hyb_act20,
            "vis_random20": d_vis_rnd20,
            "mc100_summary": mc_summary,
        }

    t_student_inf_start = time.monotonic()
    dist_zs = _run_distillation(vlm_preds, vlm_conf, vlm_think, run_mc100=True)
    dist_nt = (
        _run_distillation(
            vlm_modes["neutral_telemetry"]["preds"],
            vlm_modes["neutral_telemetry"]["confs"],
            vlm_modes["neutral_telemetry"]["thinks"],
            run_mc100=False,
        )
        if "neutral_telemetry" in vlm_modes
        else None
    )
    dist_q4 = (
        _run_distillation(
            vlm_modes["q4_telemetry"]["preds"],
            vlm_modes["q4_telemetry"]["confs"],
            vlm_modes["q4_telemetry"]["thinks"],
            run_mc100=False,
        )
        if "q4_telemetry" in vlm_modes
        else None
    )
    student_cls_dt = time.monotonic() - t_student_inf_start

    # 6. Dual-System Uncertainty-Gated Router (strict 8-fold LOMO):
    best_teacher_key = (
        "neutral_telemetry" if "neutral_telemetry" in vlm_modes else "zeroshot"
    )
    router_teacher = vlm_modes[best_teacher_key]["preds"]
    router_s1_pred = dist_nt["hyb_0click"] if dist_nt else dist_zs["vis_0click"]
    router_s1_prob = (
        dist_nt["hyb_0click_prob"] if dist_nt else dist_zs["vis_0click_prob"]
    )
    dual_router_sweep = []
    for tau in [0.50, 0.60, 0.70, 0.80, 0.90]:
        s1_maxp = np.max(router_s1_prob, axis=1)
        escalate = s1_maxp < tau
        routed = np.where(escalate, router_teacher, router_s1_pred)
        mb = _metrics_bundle(y_true, routed, mice, nat_priors)
        dual_router_sweep.append(
            {
                "tau": tau,
                "teacher": best_teacher_key,
                "vlm_escalated_pct": round(100.0 * float(np.mean(escalate)), 2),
                "vlm_calls_saved_pct": round(100.0 * float(np.mean(~escalate)), 2),
                "accuracy_pct": mb["accuracy_pct"],
                "macro_f1": mb["macro_f1"],
                "rearing_supp_vs_unsupp_f1": mb["rearing_supp_vs_unsupp_f1"],
            }
        )

    # 7. Uncertainty Audit + Inductive Conformal Abstention (deterministic & smooth!) on EVERY available VLM mode!
    unc_audits: Dict[str, Any] = {}
    conformal_audits: Dict[str, Any] = {}
    conformal_audits_smooth: Dict[str, Any] = {}
    for m_key, mdat in vlm_modes.items():
        v_ok = [1 if int(a == b) else 0 for a, b in zip(mdat["preds"], y_true)]
        u_s = [float(1.0 - c) for c in mdat["confs"]]
        u_t = [float(t) for t in mdat["thinks"]]
        u_c = combine_uncertainty_ranks(
            {"thinking_tokens": (u_t, 0.5), "self_conf": (u_s, 0.5)}
        )
        unc_audits[m_key] = audit_uncertainty_signals(
            is_correct=v_ok,
            uncertainties={
                "self_conf_1_minus_c": u_s,
                "thinking_tokens": u_t,
                "composite_rank": u_c,
            },
            review_fraction=0.20,
            confidences_for_ece={
                "self_conf_1_minus_c": [float(c) for c in mdat["confs"]]
            },
        )
        comp_sigs = {"thinking_tokens": (u_t, 0.5), "self_conf": (u_s, 0.5)}
        for smooth_flag, target_dict in [
            (False, conformal_audits),
            (True, conformal_audits_smooth),
        ]:
            target_dict[m_key] = {
                "self_conf_1_minus_c": evaluate_group_conformal_abstention(
                    groups=mice.tolist(),
                    uncertainties=u_s,
                    is_correct=v_ok,
                    n_classes=4,
                    alphas=(0.05, 0.10, 0.15, 0.20),
                    smooth_ties=smooth_flag,
                ),
                "thinking_tokens": evaluate_group_conformal_abstention(
                    groups=mice.tolist(),
                    uncertainties=u_t,
                    is_correct=v_ok,
                    n_classes=4,
                    alphas=(0.05, 0.10, 0.15, 0.20),
                    smooth_ties=smooth_flag,
                ),
                "composite_rank": evaluate_group_conformal_abstention(
                    groups=mice.tolist(),
                    signal_components=comp_sigs,
                    is_correct=v_ok,
                    n_classes=4,
                    alphas=(0.05, 0.10, 0.15, 0.20),
                    smooth_ties=smooth_flag,
                ),
            }

    # Bundle all method results cleanly
    methods_raw = {
        "egocentric_13kp_pose_168w_matched_lomo": _metrics_bundle(
            y_true, ego_pred_168, mice, nat_priors
        ),
        "egocentric_13kp_pose_168w_matched_hgb_lomo": _metrics_bundle(
            y_true, ego_pred_168_hgb, mice, nat_priors
        ),
        "egocentric_13kp_pose_168w_matched_rf_lomo": _metrics_bundle(
            y_true, ego_pred_168_rf, mice, nat_priors
        ),
        "arena_calibrated_13plus5kp_pose_168w_matched_lomo": _metrics_bundle(
            y_true, are_pred_168, mice, nat_priors
        ),
        "arena_calibrated_13plus5kp_pose_168w_matched_hgb_lomo": _metrics_bundle(
            y_true, are_pred_168_hgb, mice, nat_priors
        ),
        "arena_calibrated_13plus5kp_pose_168w_matched_rf_lomo": _metrics_bundle(
            y_true, are_pred_168_rf, mice, nat_priors
        ),
        "egocentric_13kp_pose_19mice_11210w_lomo": _metrics_bundle(
            y_true, ego_pred_192, mice, nat_priors
        ),
        "arena_calibrated_13plus5kp_pose_19mice_11210w_lomo": _metrics_bundle(
            y_true, are_pred_192, mice, nat_priors
        ),
        "supervised_resnet18_pixel_100pct_human_lomo": _metrics_bundle(
            y_true, sup_vis_pred, mice, nat_priors
        ),
        "supervised_hybrid_vis_ego_100pct_human_lomo": _metrics_bundle(
            y_true, sup_hyb_pred, mice, nat_priors
        ),
        "zeroshot_posefree_vlm": _metrics_bundle(y_true, vlm_preds, mice, nat_priors),
        "distilled_local_resnet18_0click_zeroshot_lomo": _metrics_bundle(
            y_true, dist_zs["vis_0click"], mice, nat_priors
        ),
        "distilled_local_ego_pose_0click_zeroshot_lomo": _metrics_bundle(
            y_true, dist_zs["ego_pose_0click"], mice, nat_priors
        ),
        "distilled_local_arena_pose_0click_zeroshot_lomo": _metrics_bundle(
            y_true, dist_zs["arena_pose_0click"], mice, nat_priors
        ),
        "distilled_local_resnet18_active20_zeroshot_lomo": _metrics_bundle(
            y_true, dist_zs["vis_active20"], mice, nat_priors
        ),
        "distilled_local_resnet18_active20_thinking_only_zeroshot_lomo": _metrics_bundle(
            y_true, dist_zs["vis_active20_thinking_only"], mice, nat_priors
        ),
        "distilled_local_resnet18_random20_zeroshot_lomo": _metrics_bundle(
            y_true, dist_zs["vis_random20"], mice, nat_priors
        ),
    }
    if "neutral_telemetry" in vlm_modes and dist_nt is not None:
        methods_raw["neutral_egocentric_telemetry_vlm_0click"] = _metrics_bundle(
            y_true, vlm_modes["neutral_telemetry"]["preds"], mice, nat_priors
        )
        methods_raw["distilled_local_resnet18_0click_neutral_tel_lomo"] = (
            _metrics_bundle(y_true, dist_nt["vis_0click"], mice, nat_priors)
        )
        methods_raw["distilled_local_hybrid_0click_neutral_tel_lomo"] = _metrics_bundle(
            y_true, dist_nt["hyb_0click"], mice, nat_priors
        )
        methods_raw["distilled_local_hybrid_active20_neutral_tel_lomo"] = (
            _metrics_bundle(y_true, dist_nt["hyb_active20"], mice, nat_priors)
        )
    if "q4_telemetry" in vlm_modes and dist_q4 is not None:
        methods_raw["q4_egocentric_telemetry_vlm_0click"] = _metrics_bundle(
            y_true, vlm_modes["q4_telemetry"]["preds"], mice, nat_priors
        )
        methods_raw["distilled_local_resnet18_0click_q4_lomo"] = _metrics_bundle(
            y_true, dist_q4["vis_0click"], mice, nat_priors
        )
        methods_raw["distilled_local_hybrid_0click_q4_lomo"] = _metrics_bundle(
            y_true, dist_q4["hyb_0click"], mice, nat_priors
        )
        methods_raw["distilled_local_hybrid_active20_q4_lomo"] = _metrics_bundle(
            y_true, dist_q4["hyb_active20"], mice, nat_priors
        )

    # Paired mouse-clustered statistical tests!
    paired_tests = {
        "vlm_vs_egocentric_pose_168w_macro_f1": paired_cluster_bootstrap_delta(
            methods_raw["zeroshot_posefree_vlm"]["_per_mouse_f1"],
            methods_raw["egocentric_13kp_pose_168w_matched_lomo"]["_per_mouse_f1"],
        ),
        "distilled_active20_vs_0click_zeroshot_macro_f1": paired_cluster_bootstrap_delta(
            methods_raw["distilled_local_resnet18_active20_zeroshot_lomo"][
                "_per_mouse_f1"
            ],
            methods_raw["distilled_local_resnet18_0click_zeroshot_lomo"][
                "_per_mouse_f1"
            ],
        ),
    }
    if "neutral_egocentric_telemetry_vlm_0click" in methods_raw:
        paired_tests["neutral_telemetry_vlm_vs_zeroshot_vlm_macro_f1"] = (
            paired_cluster_bootstrap_delta(
                methods_raw["neutral_egocentric_telemetry_vlm_0click"]["_per_mouse_f1"],
                methods_raw["zeroshot_posefree_vlm"]["_per_mouse_f1"],
            )
        )
    if "q4_egocentric_telemetry_vlm_0click" in methods_raw:
        paired_tests["q4_telemetry_vlm_vs_zeroshot_vlm_macro_f1"] = (
            paired_cluster_bootstrap_delta(
                methods_raw["q4_egocentric_telemetry_vlm_0click"]["_per_mouse_f1"],
                methods_raw["zeroshot_posefree_vlm"]["_per_mouse_f1"],
            )
        )
        if "neutral_egocentric_telemetry_vlm_0click" in methods_raw:
            paired_tests["neutral_vs_heuristic082_telemetry_vlm_macro_f1"] = (
                paired_cluster_bootstrap_delta(
                    methods_raw["neutral_egocentric_telemetry_vlm_0click"][
                        "_per_mouse_f1"
                    ],
                    methods_raw["q4_egocentric_telemetry_vlm_0click"]["_per_mouse_f1"],
                )
            )
        paired_tests["q4_telemetry_vlm_vs_egocentric_pose_11210w_macro_f1"] = (
            paired_cluster_bootstrap_delta(
                methods_raw["q4_egocentric_telemetry_vlm_0click"]["_per_mouse_f1"],
                methods_raw["egocentric_13kp_pose_19mice_11210w_lomo"]["_per_mouse_f1"],
            )
        )
        paired_tests["distilled_hybrid_0click_q4_vs_egocentric_pose_168w_macro_f1"] = (
            paired_cluster_bootstrap_delta(
                methods_raw["distilled_local_hybrid_0click_q4_lomo"]["_per_mouse_f1"],
                methods_raw["egocentric_13kp_pose_168w_matched_lomo"]["_per_mouse_f1"],
            )
        )
        paired_tests[
            "distilled_hybrid_active20_q4_vs_supervised_100pct_human_macro_f1"
        ] = paired_cluster_bootstrap_delta(
            methods_raw["distilled_local_hybrid_active20_q4_lomo"]["_per_mouse_f1"],
            methods_raw["supervised_hybrid_vis_ego_100pct_human_lomo"]["_per_mouse_f1"],
        )

    # Strip internal keys before saving JSON
    methods_clean = {
        k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")}
        for k, v in methods_raw.items()
    }

    summary = {
        "dataset": "Sturman et al. (2020) Multi-Mouse Open Field Test (8 mice, 4 cameras, 3 human ethologists)",
        "model": model,
        "n_windows": len(windows),
        "n_mice": len(uniq_mice),
        "mice": uniq_mice,
        "local_student_throughput": {
            "device": enc_dev,
            "resnet18_frame_encoding_fps": round(enc_fps, 1),
            "student_head_total_s": round(student_cls_dt, 3),
            "vlm_mean_latency_s": round(float(np.mean(vlm_elapsed)), 2),
            "vlm_mean_thinking_tokens": round(float(np.mean(vlm_think)), 1),
            "vlm_mean_input_tokens": round(float(np.mean(vlm_in_tok)), 1)
            if vlm_in_tok
            else None,
            "vlm_mean_output_tokens": round(float(np.mean(vlm_out_tok)), 1)
            if vlm_out_tok
            else None,
        },
        "human_inter_rater_ceiling_192windows": human_ceiling,
        "foreshortening_distribution_by_class": foreshortening_audit,
        "telemetry_shift_forensics": telemetry_shift_forensics,
        "mc100_random_review_zeroshot_vis": dist_zs["mc100_summary"],
        "methods": methods_clean,
        "paired_cluster_tests": paired_tests,
        "dual_system_router_lomo": dual_router_sweep,
        "uncertainty_audit": unc_audits["zeroshot"],
        "uncertainty_audits_by_mode": unc_audits,
        "conformal_abstention_lomo": conformal_audits["zeroshot"],
        "conformal_abstention_by_mode": conformal_audits,
        "conformal_abstention_smooth_by_mode": conformal_audits_smooth,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(
        "\n=== STURMAN 8-MOUSE 3-RATER VISUAL, Q4-TELEMETRY & DISTILLATION SUMMARY ==="
    )
    print(
        f"Human Inter-Rater Ceiling: Acc={human_ceiling['mean_pairwise_accuracy_pct']}% | Macro-F1={human_ceiling['mean_pairwise_macro_f1']} | Rear-F1={human_ceiling['mean_pairwise_rearing_supp_vs_unsupp_f1']}"
    )
    for name, m in methods_clean.items():
        print(
            f"  {name:54s}: Acc={m['accuracy_pct']:5.1f}% | Macro-F1={m['macro_f1']:.4f} | "
            f"Rear-F1={m['rearing_supp_vs_unsupp_f1']:.4f} | "
            f"S={m['per_class_f1']['Supported']:.3f} U={m['per_class_f1']['Unsupported']:.3f} G={m['per_class_f1']['Grooming']:.3f}"
        )
    print("\nUncertainty Audits:", json.dumps(unc_audits, indent=2))
    print(f"Saved: {OUT_JSON}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--run-vlm", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--model", default="gemini-4-neon-medium")
    ap.add_argument(
        "--mode",
        choices=["zeroshot", "telemetry", "neutral_telemetry"],
        default="zeroshot",
    )
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.prepare:
        prepare_grids_and_features()
    if args.run_vlm:
        run_vlm_pass(args.model, args.workers, mode=args.mode)
    if args.evaluate:
        evaluate_all(args.model)


if __name__ == "__main__":
    main()
