#!/usr/bin/env python3
"""Multi-video Official CalMS21 Task 1 human-GT visual, telemetry-VLM, and distillation benchmark.

Evaluates directly against OFFICIAL CalMS21 Task 1 human ethologist labels
(`attack`, `investigation`, `mount`, `other`) across 5 official test videos
(`mouse075`, `mouse079`, `mouse080`, `mouse083`, `mouse084`; N=160 balanced 1-s
windows: 40 per class):
  1. Official MARS 7-KP Pose Features (5-fold LOVO CV, 100% human labels)
  2. Supervised Local Pixel ResNet-18 (5-fold LOVO CV, 100% human labels)
  3. Zero-Shot Pose-Free VLM (gemini-4-neon-medium on 3x3 temporal grids, 0 human clicks)
  4. Telemetry-Fused VLM (injects calibrated black/white pose kinematics & contact state)
  5. REAL 0-Click VLM-Teacher -> Local Student Distillation (5-fold LOVO CV)
  6. +20% Conformal Active-Review Distilled Local Student (5-fold LOVO CV)
  7. Logit-Free Split Conformal Abstention (5-fold LOVO CV) on thinking_tokens & composite score

Usage:
  .venv/bin/python scripts/benchmark_calms21_5videos_visual_and_distill.py --prepare
  .venv/bin/python scripts/benchmark_calms21_5videos_visual_and_distill.py --run-vlm --workers 6
  .venv/bin/python scripts/benchmark_calms21_5videos_visual_and_distill.py --evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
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

CALMS_JSON = Path("output/open_datasets/calms21/calms21_task1_test.json")
WINDOWS_JSON = Path("output/beyond_point_clicking_bench/calms21_5videos_windows.json")
GRID_DIR = Path("output/beyond_point_clicking_bench/calms21_5videos_grids")
FEAT_NPZ = Path("output/beyond_point_clicking_bench/calms21_5videos_resnet18_feats.npz")
PAIRCROP_NPZ = Path(
    "output/beyond_point_clicking_bench/calms21_5videos_paircrop_flow_feats.npz"
)
VLM_CACHE_DIR = Path("output/beyond_point_clicking_bench/calms21_5videos_vlm_cache")
OUT_JSON = Path(
    "output/beyond_point_clicking_bench/calms21_5videos_visual_distill.json"
)

CLASSES = ["attack", "investigation", "mount", "other"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
LABEL_ALIASES = {
    "attack": "attack",
    "aggression": "attack",
    "fighting": "attack",
    "biting": "attack",
    "investigation": "investigation",
    "sniffing": "investigation",
    "social_investigation": "investigation",
    "mount": "mount",
    "mounting": "mount",
    "other": "other",
    "none": "other",
    "separated": "other",
    "background": "other",
}


def _video_path(vid_name: str) -> Path:
    if vid_name == "mouse083_task1_annotator1":
        p = Path(
            "output/videos/calms21_fastpose_cutie_pose_id_demo/work/source/mouse083_task1_annotator1.mp4"
        )
        if p.is_file():
            return p
    return Path("output/open_datasets/calms21/videos") / f"{vid_name}.mp4"


def _normalize_label(raw: Any) -> Optional[str]:
    s = str(raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    return LABEL_ALIASES.get(s)


def _window_telemetry(kps: np.ndarray, center: int) -> Dict[str, Any]:
    """Compute concise, recall-gated kinematic telemetry for the 1-s window."""
    t_len = kps.shape[0]
    f0 = max(0, center - 15)
    f1 = min(t_len, center + 16)
    xy = np.transpose(kps[f0:f1], (0, 1, 3, 2)).astype(np.float32)  # (W, 2, 7, 2)
    r, m = xy[:, 0], xy[:, 1]
    r_c = np.mean(r, axis=1)
    m_c = np.mean(m, axis=1)
    cdist = np.linalg.norm(r_c - m_c, axis=1)
    r_nose_m_tb = np.linalg.norm(r[:, 0] - m[:, 6], axis=1)
    r_nose_m_nose = np.linalg.norm(r[:, 0] - m[:, 0], axis=1)
    r_speed = np.linalg.norm(np.diff(r_c, axis=0), axis=1)
    m_speed = np.linalg.norm(np.diff(m_c, axis=0), axis=1)
    r_ax = r[:, 0] - r[:, 6]
    m_ax = m[:, 0] - m[:, 6]
    r_u = r_ax / (np.linalg.norm(r_ax, axis=1, keepdims=True) + 1e-4)
    m_u = m_ax / (np.linalg.norm(m_ax, axis=1, keepdims=True) + 1e-4)
    align_cos = np.sum(r_u * m_u, axis=1)
    min_kp = np.min(
        np.linalg.norm(r[:, :, None, :] - m[:, None, :, :], axis=-1), axis=(1, 2)
    )
    return {
        "mean_centroid_dist_px": round(float(np.mean(cdist)), 1),
        "min_centroid_dist_px": round(float(np.min(cdist)), 1),
        "min_bodypart_dist_px": round(float(np.min(min_kp)), 1),
        "black_nose_to_white_tailbase_px": round(float(np.mean(r_nose_m_tb)), 1),
        "nose_to_nose_px": round(float(np.mean(r_nose_m_nose)), 1),
        "black_speed_px_per_frame": round(float(np.mean(r_speed)), 2),
        "white_speed_px_per_frame": round(float(np.mean(m_speed)), 2),
        "peak_combined_speed_px_per_frame": round(float(np.max(r_speed + m_speed)), 2),
        "body_alignment_cos": round(float(np.mean(align_cos)), 2),
    }


def _build_calms_grid(
    frames_9: List[np.ndarray], offsets_s: List[float]
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """Build pose-free 3x3 temporal contact sheet of the full resident-intruder home cage."""
    crops_224 = []
    rows = []
    for r in range(3):
        rtiles = []
        for c in range(3):
            k = r * 3 + c
            fr = frames_9[k]
            crops_224.append(cv2.resize(fr, (224, 224), interpolation=cv2.INTER_AREA))
            tile = cv2.resize(fr, (360, 200), interpolation=cv2.INTER_AREA)
            cv2.putText(
                tile,
                f"#{k + 1} ({offsets_s[k]:+.2f}s)",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2,
            )
            rtiles.append(tile)
        rows.append(np.hstack(rtiles))
    sheet = np.vstack(rows)  # (600, 1080, 3)

    # Pure unsupervised pixel motion energy across the 9 frames (captures explosive attack motion vs steady mount vs calm other!)
    grays = [
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in crops_224
    ]
    diffs = [np.abs(grays[i + 1] - grays[i]) for i in range(8)]
    motion_feat = np.array(
        [
            float(np.mean([np.mean(d) for d in diffs])),
            float(np.max([np.mean(d) for d in diffs])),
            float(np.std([np.mean(d) for d in diffs])),
            float(np.mean([np.percentile(d, 98) for d in diffs])),
            float(np.max([np.percentile(d, 98) for d in diffs])),
            float(np.mean([np.mean(d > 20.0) for d in diffs])),
            float(np.max([np.mean(d > 20.0) for d in diffs])),
        ],
        dtype=np.float32,
    )
    return sheet, crops_224, motion_feat


def prepare_grids_and_features() -> None:
    import torch
    import torchvision.models as tv_models
    import torchvision.transforms as T

    windows = json.loads(WINDOWS_JSON.read_text())
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    by_vid: Dict[str, List[Dict[str, Any]]] = {}
    for w in windows:
        by_vid.setdefault(w["video_id"], []).append(w)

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

    t0 = time.monotonic()
    n_enc = 0
    win_ids, feats_res, feats_mot = [], [], []
    offsets = [-15, -11, -8, -4, 0, 4, 8, 11, 15]
    offsets_s = [o / 30.0 for o in offsets]

    for vid_name, vwins in sorted(by_vid.items()):
        vp = _video_path(vid_name)
        assert vp.is_file(), f"Missing CalMS21 video: {vp}"
        cap = cv2.VideoCapture(str(vp))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for item in vwins:
            cf = int(item["center_frame"])
            frames_9 = []
            for off in offsets:
                fi = max(0, min(total_f - 1, cf + off))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr = cap.read()
                if not ok:
                    fr = frames_9[-1].copy()
                frames_9.append(fr)
            sheet, crops_224, mvec = _build_calms_grid(frames_9, offsets_s)
            cv2.imwrite(str(GRID_DIR / f"{item['window_id']}.png"), sheet)

            tensors = torch.stack(
                [tf(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in crops_224], dim=0
            ).to(device)
            with torch.inference_mode():
                emb = backbone(tensors).detach().cpu().numpy()  # (9, 512)
            n_enc += 9
            feat = np.concatenate(
                [
                    np.mean(emb, axis=0),
                    np.std(emb, axis=0),
                    emb[-1] - emb[0],
                    emb[4],
                ]
            ).astype(np.float32)
            win_ids.append(item["window_id"])
            feats_res.append(feat)
            feats_mot.append(mvec)
        cap.release()
        print(f"Prepared {len(vwins)} grids & ResNet-18 features for {vid_name}")

    fps = n_enc / max(1e-6, time.monotonic() - t0)
    np.savez_compressed(
        FEAT_NPZ,
        window_ids=np.asarray(win_ids),
        resnet=np.vstack(feats_res),
        motion=np.vstack(feats_mot),
        encoding_fps=np.asarray([fps], dtype=np.float32),
        device=np.asarray([str(device)]),
    )
    print(f"Saved {FEAT_NPZ} | ResNet-18 throughput on {device}: {fps:.1f} frames/s")


def prepare_paircrop_and_optical_flow_features() -> None:
    """Extract upgraded pose-free local visual baseline: pair-centered ROI ResNet-18 + dense Farneback flow."""
    import sys

    import torch
    import torchvision.models as tv_models
    import torchvision.transforms as T

    sys.path.insert(0, str(Path("scripts").resolve()))
    import benchmark_cross_model_and_zoom_ablation as zoom_mod

    windows = json.loads(WINDOWS_JSON.read_text())
    by_vid: Dict[str, List[Dict[str, Any]]] = {}
    for w in windows:
        by_vid.setdefault(w["video_id"], []).append(w)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
    backbone.fc = torch.nn.Identity()
    backbone.eval().to(device)
    tf = T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    t0 = time.monotonic()
    n_enc = 0
    win_ids: List[str] = []
    crop_feats: List[np.ndarray] = []
    flow_feats: List[np.ndarray] = []
    offsets = [-15, -11, -8, -4, 0, 4, 8, 11, 15]

    for vid_name, vwins in sorted(by_vid.items()):
        vp = _video_path(vid_name)
        bg = zoom_mod._compute_median_bg_calms(vp)
        cap = cv2.VideoCapture(str(vp))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        h_img, w_img = bg.shape
        for item in vwins:
            cf = int(item["center_frame"])
            frames_9 = []
            for off in offsets:
                fi = max(0, min(total_f - 1, cf + off))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr = cap.read()
                if not ok:
                    fr = frames_9[-1].copy()
                frames_9.append(fr)

            x0, y0, x1, y1 = zoom_mod._unsupervised_dyad_box(frames_9, bg)
            crops_224 = [
                cv2.resize(fr[y0:y1, x0:x1], (224, 224), interpolation=cv2.INTER_AREA)
                for fr in frames_9
            ]
            # Dense Farneback optical flow + foreground geometry inside the pose-free pair crop
            grays_small = [
                cv2.resize(
                    cv2.cvtColor(cr, cv2.COLOR_BGR2GRAY),
                    (112, 112),
                    interpolation=cv2.INTER_AREA,
                )
                for cr in crops_224
            ]
            mags_mean, mags_p95, fast_frac, ang_disp, diff_mean = [], [], [], [], []
            for i in range(8):
                flow = cv2.calcOpticalFlowFarneback(
                    grays_small[i],
                    grays_small[i + 1],
                    None,
                    0.5,
                    2,
                    11,
                    2,
                    5,
                    1.1,
                    0,
                )
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                mags_mean.append(float(np.mean(mag)))
                mags_p95.append(float(np.percentile(mag, 95)))
                fast_frac.append(float(np.mean(mag > 2.5)))
                # Circular resultant length (high = coherent directional chase/mount, low = chaotic tumble)
                w_m = mag + 1e-4
                cx_a = float(np.sum(w_m * np.cos(ang)) / np.sum(w_m))
                cy_a = float(np.sum(w_m * np.sin(ang)) / np.sum(w_m))
                ang_disp.append(float(np.hypot(cx_a, cy_a)))
                diff_mean.append(
                    float(
                        np.mean(
                            np.abs(
                                grays_small[i + 1].astype(np.float32)
                                - grays_small[i].astype(np.float32)
                            )
                        )
                    )
                )

            bw_frac = float((x1 - x0) / max(1, w_img))
            bh_frac = float((y1 - y0) / max(1, h_img))
            # Unsupervised black vs white foreground pixel overlap inside pair crop
            mid_g = cv2.cvtColor(crops_224[4], cv2.COLOR_BGR2GRAY)
            dark_frac = float(np.mean(mid_g < 75))
            bright_frac = float(np.mean(mid_g > 185))
            fvec = np.array(
                [
                    float(np.mean(mags_mean)),
                    float(np.max(mags_mean)),
                    float(np.std(mags_mean)),
                    float(np.mean(mags_p95)),
                    float(np.max(mags_p95)),
                    float(np.mean(fast_frac)),
                    float(np.max(fast_frac)),
                    float(np.mean(ang_disp)),
                    float(np.std(ang_disp)),
                    float(np.mean(diff_mean)),
                    float(np.max(diff_mean)),
                    bw_frac,
                    bh_frac,
                    bw_frac * bh_frac,
                    dark_frac,
                    bright_frac,
                ],
                dtype=np.float32,
            )

            tensors = torch.stack(
                [tf(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in crops_224], dim=0
            ).to(device)
            with torch.inference_mode():
                emb = backbone(tensors).detach().cpu().numpy()
            n_enc += 9
            cfeat = np.concatenate(
                [
                    np.mean(emb, axis=0),
                    np.std(emb, axis=0),
                    emb[-1] - emb[0],
                    emb[4],
                ]
            ).astype(np.float32)
            win_ids.append(item["window_id"])
            crop_feats.append(cfeat)
            flow_feats.append(fvec)
        cap.release()
    fps = n_enc / max(1e-6, time.monotonic() - t0)
    np.savez_compressed(
        PAIRCROP_NPZ,
        window_ids=np.asarray(win_ids),
        resnet_paircrop=np.vstack(crop_feats),
        optical_flow=np.vstack(flow_feats),
        encoding_fps=np.asarray([fps], dtype=np.float32),
        device=np.asarray([str(device)]),
    )
    print(
        f"Saved {PAIRCROP_NPZ} | Pair-crop ResNet-18 + Flow throughput ({device}): {fps:.1f} frames/s"
    )


def _calms_prompt(telemetry: Optional[Dict[str, Any]] = None) -> str:
    base = (
        "You are an expert mouse social-behavior ethologist scoring the CalMS21 Task 1 Resident-Intruder assay.\n"
        "The image is a 3x3 chronological contact sheet (#1 to #9) spanning 1.0 second of a BLACK resident mouse "
        "interacting with a WHITE intruder mouse.\n\n"
        "Classify the DOMINANT social behavior initiated by the BLACK resident mouse during this 1.0-second window "
        "into EXACTLY ONE of the 4 official CalMS21 classes:\n"
        "1. `attack`: Aggressive attack — black resident lunges, bites, chases explosively, pins, or wrestles/tumbles "
        "rapidly with the white intruder (fast violent bursts, sudden erratic displacements, or tight wrestling tussle).\n"
        "2. `investigation`: Social investigation — black resident actively approaches and sniffs the white intruder's "
        "face, flanks, or anogenital region WITHOUT climbing onto its back and WITHOUT violent biting/wrestling.\n"
        "3. `mount`: Mounting — black resident climbs onto/straddles the white intruder's back from behind with both "
        "bodies aligned in the same direction and overlapping tightly (resident dorsal over intruder's hindquarters, "
        "relatively steady/sustained alignment rather than explosive wrestling).\n"
        "4. `other`: Non-social / other — mice are separated, exploring independently, self-grooming, or briefly "
        "passing without sustained directed attack, sniffing, or mounting.\n"
    )
    if telemetry is not None:
        base += (
            "\nMeasured 2-animal kinematic telemetry for this 1.0-s window (verified identities, black=resident, white=intruder):\n"
            f"- Centroid separation: mean {telemetry['mean_centroid_dist_px']} px, min {telemetry['min_centroid_dist_px']} px; "
            f"min bodypart distance: {telemetry['min_bodypart_dist_px']} px\n"
            f"- Black nose -> white tailbase: {telemetry['black_nose_to_white_tailbase_px']} px; "
            f"nose-to-nose: {telemetry['nose_to_nose_px']} px\n"
            f"- Mean speed: black {telemetry['black_speed_px_per_frame']} px/f, white {telemetry['white_speed_px_per_frame']} px/f "
            f"(peak combined burst: {telemetry['peak_combined_speed_px_per_frame']} px/f)\n"
            f"- Body-axis alignment cosine (+1=same direction, -1=head-to-head): {telemetry['body_alignment_cos']}\n"
            "Use both the visual contact sheet AND these quantitative measurements carefully.\n"
        )
    base += (
        "\nReturn ONLY valid JSON:\n"
        "{\n"
        '  "behavior": "attack" | "investigation" | "mount" | "other",\n'
        '  "confidence": <float 0.0 to 1.0>,\n'
        '  "brief_evidence": "<1 short sentence>"\n'
        "}"
    )
    return base


def run_vlm_passes(model: str, workers: int, mode: str) -> None:
    windows = json.loads(WINDOWS_JSON.read_text())
    cdata = json.loads(CALMS_JSON.read_text())["annotator-id_0"]
    kps_map = {
        k.split("/")[-1]: np.asarray(v["keypoints"], dtype=np.float32)
        for k, v in cdata.items()
    }

    modes = ["zeroshot", "telemetry"] if mode == "both" else [mode]
    cache = ResumableVLMTaskCache(VLM_CACHE_DIR)
    for m_tag in modes:

        def _valid(obj: Optional[Dict[str, Any]]) -> bool:
            return (
                isinstance(obj, dict)
                and _normalize_label(obj.get("behavior")) is not None
            )

        def _worker(item: Dict[str, Any], _m_tag: str = m_tag) -> Dict[str, Any]:
            img_p = GRID_DIR / f"{item['window_id']}.png"
            tel = (
                _window_telemetry(kps_map[item["video_id"]], int(item["center_frame"]))
                if _m_tag == "telemetry"
                else None
            )
            res = run_agy_vision_json(
                prompt=_calms_prompt(tel),
                image_paths=[img_p],
                model=model,
                retries=1,
                validator=_valid,
            )
            parsed = res.parsed_json or {}
            return {
                "window_id": item["window_id"],
                "video_id": item["video_id"],
                "gt_label": item["gt_label"],
                "pred_label": _normalize_label(parsed.get("behavior")),
                "confidence": float(parsed.get("confidence", 0.5))
                if isinstance(parsed.get("confidence"), (int, float))
                else 0.5,
                "brief_evidence": str(parsed.get("brief_evidence", "")),
                "ok": bool(res.ok),
                "elapsed_s": round(float(res.elapsed_s), 2),
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "thinking_tokens": res.thinking_tokens,
                "error": res.error,
            }

        ctr = [0, 0]

        def _progress(
            iid: str,
            rec: Dict[str, Any],
            cached: bool,
            _mt: str = m_tag,
            _ctr: List[int] = ctr,
        ) -> None:
            _ctr[0] += 1
            if rec.get("pred_label") == rec.get("gt_label"):
                _ctr[1] += 1
            if _ctr[0] % 16 == 0 or _ctr[0] == len(windows):
                print(
                    f"  [{_mt} {_ctr[0]:3d}/{len(windows)}] running_acc={100 * _ctr[1] / _ctr[0]:5.1f}% "
                    f"(last={iid}: gt={rec.get('gt_label')} pred={rec.get('pred_label')} think={rec.get('thinking_tokens')})",
                    flush=True,
                )

        done = cache.run_cached_batch(
            items=windows,
            item_id_fn=lambda it: it["window_id"],
            worker_fn=_worker,
            model=model,
            condition=m_tag,
            max_workers=workers,
            is_valid_fn=lambda r: bool(
                r.get("ok") and r.get("pred_label") in CLASS_TO_IDX
            ),
            on_item_done=_progress,
        )
        ok_cnt = sum(1 for v in done.values() if v.get("ok") and v.get("pred_label"))
        acc_cnt = sum(
            1 for v in done.values() if v.get("pred_label") == v.get("gt_label")
        )
        print(
            f"CalMS21 VLM [{model}/{m_tag}]: {ok_cnt}/{len(windows)} valid | Acc={100 * acc_cnt / max(1, ok_cnt):.1f}%"
        )


def _metrics_bundle(
    y_true: np.ndarray, y_pred: np.ndarray, vids: np.ndarray
) -> Dict[str, Any]:
    acc = float(np.mean(y_true == y_pred))
    per_cls = f1_score(
        y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    macro_f1 = float(np.mean(per_cls))
    social_f1 = float(np.mean(per_cls[:3]))
    kappa = float(cohen_kappa_score(y_true, y_pred, labels=[0, 1, 2, 3]))
    per_v_acc: Dict[str, List[float]] = {}
    for v in sorted(set(vids.tolist())):
        vm = vids == v
        per_v_acc[v] = [
            1.0 if int(a == b) else 0.0 for a, b in zip(y_true[vm], y_pred[vm])
        ]
    _, acc_lo, ahi = compute_cluster_bootstrap_ci(per_v_acc, n_resamples=5000, seed=42)
    return {
        "accuracy_pct": round(100.0 * acc, 2),
        "accuracy_cluster_ci95_pct": [round(100.0 * acc_lo, 2), round(100.0 * ahi, 2)],
        "macro_f1": round(macro_f1, 4),
        "social_3class_f1": round(social_f1, 4),
        "cohen_kappa": round(kappa, 4),
        "per_class_f1": {CLASSES[i]: round(float(per_cls[i]), 4) for i in range(4)},
        "_per_vid_acc": per_v_acc,
    }


def evaluate_all(model: str) -> None:
    import sys

    sys.path.insert(0, str(Path("scripts").resolve()))
    import benchmark_calms21_19videos_bsc as bsc_mod

    windows = json.loads(WINDOWS_JSON.read_text())
    npz = np.load(FEAT_NPZ)
    id_to_row = {str(k): i for i, k in enumerate(npz["window_ids"])}
    order = [id_to_row[w["window_id"]] for w in windows]
    X_vis = np.hstack([npz["resnet"][order], npz["motion"][order]])
    enc_fps = float(npz["encoding_fps"][0])
    enc_dev = str(npz["device"][0])

    y_true = np.asarray([int(w["gt_idx"]) for w in windows], dtype=np.int8)
    vids = np.asarray([w["video_id"] for w in windows])
    uniq_vids = sorted(set(vids.tolist()))

    # 1. Official Pose Baseline trained on ALL 18 other official CalMS21 test videos (maximum fair pose baseline!)
    cdata = json.loads(CALMS_JSON.read_text())["annotator-id_0"]
    all_vids = sorted(k.split("/")[-1] for k in cdata.keys())
    pose_X_all, pose_y_all, pose_v_all, pose_c_all = [], [], [], []
    for vn in all_vids:
        vd = cdata[f"task1/test/{vn}"]
        ann = np.asarray(vd["annotations"], dtype=np.int8)
        kps = np.asarray(vd["keypoints"], dtype=np.float32)
        ctrs = np.arange(15, len(ann) - 15, 30, dtype=int)
        wy = np.array(
            [
                int(
                    np.unique(ann[c - 15 : c + 16], return_counts=True)[0][
                        np.argmax(
                            np.unique(ann[c - 15 : c + 16], return_counts=True)[1]
                        )
                    ]
                )
                for c in ctrs
            ],
            dtype=np.int8,
        )
        pose_X_all.append(bsc_mod._extract_pair_features(kps, ctrs))
        pose_y_all.append(wy)
        pose_v_all.extend([vn] * len(ctrs))
        pose_c_all.extend([int(c) for c in ctrs])
    PX = np.vstack(pose_X_all)
    Py = np.concatenate(pose_y_all)
    Pv = np.asarray(pose_v_all)
    Pc = np.asarray(pose_c_all)
    gmap = {(v, int(c)): i for i, (v, c) in enumerate(zip(Pv, Pc))}
    g_idxs = np.asarray(
        [gmap[(w["video_id"], int(w["center_frame"]))] for w in windows]
    )

    pose_pred_160 = np.zeros(len(windows), dtype=np.int8)
    for vn in uniq_vids:
        tr = Pv != vn
        te_local = np.where(vids == vn)[0]
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(PX[tr], Py[tr])
        pose_pred_160[te_local] = clf.predict(PX[g_idxs[te_local]])

    # 2. Supervised Local Pixel Baselines (5-fold LOVO, 100% Human Labels!)
    #    (a) Original full-cage 224x224 ResNet-18 + frame-diff
    #    (b) Upgraded pose-free pair-centered ROI crop ResNet-18 + Dense Farneback Optical Flow (PCA+L2 & HGB!)
    sup_vis_pred = np.zeros(len(windows), dtype=np.int8)
    sup_paircrop_pca_pred = np.zeros(len(windows), dtype=np.int8)
    sup_paircrop_hgb_pred = np.zeros(len(windows), dtype=np.int8)
    has_paircrop = PAIRCROP_NPZ.is_file()
    if has_paircrop:
        pnpz = np.load(PAIRCROP_NPZ)
        pid_map = {str(k): i for i, k in enumerate(pnpz["window_ids"])}
        porder = [pid_map[w["window_id"]] for w in windows]
        X_pc_res = pnpz["resnet_paircrop"][porder]
        X_pc_flow = pnpz["optical_flow"][porder]
    else:
        X_pc_res = X_pc_flow = None

    for vn in uniq_vids:
        tr = vids != vn
        test_mask = vids == vn
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.05, max_iter=1000, class_weight="balanced", random_state=42
            ),
        )
        clf.fit(X_vis[tr], y_true[tr])
        sup_vis_pred[test_mask] = clf.predict(X_vis[test_mask])

        if has_paircrop and X_pc_res is not None and X_pc_flow is not None:
            # Fit PCA strictly on training fold to prevent leakage!
            sc_r = StandardScaler().fit(X_pc_res[tr])
            pca = PCA(n_components=24, random_state=42).fit(
                sc_r.transform(X_pc_res[tr])
            )
            Z_tr = np.hstack(
                [pca.transform(sc_r.transform(X_pc_res[tr])), X_pc_flow[tr]]
            )
            Z_te = np.hstack(
                [
                    pca.transform(sc_r.transform(X_pc_res[test_mask])),
                    X_pc_flow[test_mask],
                ]
            )
            clf_pc_lr = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.1, max_iter=1000, class_weight="balanced", random_state=42
                ),
            )
            clf_pc_lr.fit(Z_tr, y_true[tr])
            sup_paircrop_pca_pred[test_mask] = clf_pc_lr.predict(Z_te)

            clf_pc_hgb = HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=4,
                learning_rate=0.06,
                class_weight="balanced",
                random_state=42,
            )
            clf_pc_hgb.fit(Z_tr, y_true[tr])
            sup_paircrop_hgb_pred[test_mask] = clf_pc_hgb.predict(Z_te)

    # 3. Load Zero-Shot & Telemetry VLM caches!
    cache = ResumableVLMTaskCache(VLM_CACHE_DIR)
    vlm_out: Dict[str, Dict[str, Any]] = {}
    for m_tag in ["zeroshot", "telemetry"]:
        preds = np.zeros(len(windows), dtype=np.int8)
        confs = np.zeros(len(windows), dtype=np.float32)
        thinks = np.zeros(len(windows), dtype=np.float32)
        ok_all = True
        for i, w in enumerate(windows):
            rec = cache.load(model=model, condition=m_tag, item_id=w["window_id"])
            if not rec or rec.get("pred_label") not in CLASS_TO_IDX:
                ok_all = False
                break
            preds[i] = CLASS_TO_IDX[rec["pred_label"]]
            confs[i] = float(rec.get("confidence", 0.5))
            thinks[i] = float(rec.get("thinking_tokens") or 0)
        if ok_all:
            vlm_out[m_tag] = {"preds": preds, "confs": confs, "thinks": thinks}

    assert "zeroshot" in vlm_out, "Zeroshot VLM cache incomplete!"
    teacher_tag = "telemetry" if "telemetry" in vlm_out else "zeroshot"
    t_preds = vlm_out[teacher_tag]["preds"]
    t_confs = vlm_out[teacher_tag]["confs"]
    t_thinks = vlm_out[teacher_tag]["thinks"]

    # 4. REAL 0-Behavior-Click VLM-Teacher -> Local Student Distillation (5-fold LOVO)
    #    with matched classifier families (LogReg C=0.1, LogReg C=0.01, HGB, RF) AND 100-seed MC Random Review!
    sup_pose_128w = np.zeros(len(windows), dtype=np.int8)
    sup_pose_128w_c001 = np.zeros(len(windows), dtype=np.int8)
    sup_pose_128w_hgb = np.zeros(len(windows), dtype=np.int8)
    sup_pose_128w_rf = np.zeros(len(windows), dtype=np.int8)

    distill_vis_0click = np.zeros(len(windows), dtype=np.int8)
    distill_pose_0click = np.zeros(len(windows), dtype=np.int8)
    distill_pose_0click_c001 = np.zeros(len(windows), dtype=np.int8)
    distill_pose_0click_hgb = np.zeros(len(windows), dtype=np.int8)
    distill_pose_0click_rf = np.zeros(len(windows), dtype=np.int8)

    distill_pose_active20 = np.zeros(len(windows), dtype=np.int8)
    distill_pose_active20_c001 = np.zeros(len(windows), dtype=np.int8)
    distill_pose_active20_hgb = np.zeros(len(windows), dtype=np.int8)
    distill_pose_active20_rf = np.zeros(len(windows), dtype=np.int8)

    distill_pose_random20 = np.zeros(len(windows), dtype=np.int8)
    distill_hybrid_0click = np.zeros(len(windows), dtype=np.int8)
    distill_hybrid_active20 = np.zeros(len(windows), dtype=np.int8)
    X_pose_160 = PX[g_idxs]
    X_hyb_160 = np.hstack([X_vis, X_pose_160])

    # Pre-allocate 100-seed MC random review predictions for C=0.1 and C=0.01
    n_mc = 100
    mc_rand_preds_c01 = np.zeros((n_mc, len(windows)), dtype=np.int8)
    mc_rand_preds_c001 = np.zeros((n_mc, len(windows)), dtype=np.int8)

    def _fit_pred_lr(Xtr, ytr, Xte, c_val: float) -> np.ndarray:
        m = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_val, max_iter=1000, class_weight="balanced", random_state=42
            ),
        )
        m.fit(Xtr, ytr)
        return m.predict(Xte)

    def _fit_pred_hgb(Xtr, ytr, Xte) -> np.ndarray:
        m = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=4,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=42,
        )
        m.fit(Xtr, ytr)
        return m.predict(Xte)

    def _fit_pred_rf(Xtr, ytr, Xte) -> np.ndarray:
        m = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
        )
        m.fit(Xtr, ytr)
        return m.predict(Xte)

    for fold_i, vn in enumerate(uniq_vids):
        tr = vids != vn
        test_mask = vids == vn
        tr_idxs = np.where(tr)[0]

        # Matched 128-window 100%-human-supervised pose baselines across all 4 classifier configs!
        sup_pose_128w[test_mask] = _fit_pred_lr(
            X_pose_160[tr], y_true[tr], X_pose_160[test_mask], 0.1
        )
        sup_pose_128w_c001[test_mask] = _fit_pred_lr(
            X_pose_160[tr], y_true[tr], X_pose_160[test_mask], 0.01
        )
        sup_pose_128w_hgb[test_mask] = _fit_pred_hgb(
            X_pose_160[tr], y_true[tr], X_pose_160[test_mask]
        )
        sup_pose_128w_rf[test_mask] = _fit_pred_rf(
            X_pose_160[tr], y_true[tr], X_pose_160[test_mask]
        )

        distill_vis_0click[test_mask] = _fit_pred_lr(
            X_vis[tr], t_preds[tr], X_vis[test_mask], 0.05
        )
        distill_pose_0click[test_mask] = _fit_pred_lr(
            X_pose_160[tr], t_preds[tr], X_pose_160[test_mask], 0.1
        )
        distill_pose_0click_c001[test_mask] = _fit_pred_lr(
            X_pose_160[tr], t_preds[tr], X_pose_160[test_mask], 0.01
        )
        distill_pose_0click_hgb[test_mask] = _fit_pred_hgb(
            X_pose_160[tr], t_preds[tr], X_pose_160[test_mask]
        )
        distill_pose_0click_rf[test_mask] = _fit_pred_rf(
            X_pose_160[tr], t_preds[tr], X_pose_160[test_mask]
        )
        distill_hybrid_0click[test_mask] = _fit_pred_lr(
            X_hyb_160[tr], t_preds[tr], X_hyb_160[test_mask], 0.05
        )

        # +20% Uncertainty-Guided Active Review on training videos (26 human clicks across 4 training videos!)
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

        distill_pose_active20[test_mask] = _fit_pred_lr(
            X_pose_160[tr], y_act, X_pose_160[test_mask], 0.1
        )
        distill_pose_active20_c001[test_mask] = _fit_pred_lr(
            X_pose_160[tr], y_act, X_pose_160[test_mask], 0.01
        )
        distill_pose_active20_hgb[test_mask] = _fit_pred_hgb(
            X_pose_160[tr], y_act, X_pose_160[test_mask]
        )
        distill_pose_active20_rf[test_mask] = _fit_pred_rf(
            X_pose_160[tr], y_act, X_pose_160[test_mask]
        )
        distill_hybrid_active20[test_mask] = _fit_pred_lr(
            X_hyb_160[tr], y_act, X_hyb_160[test_mask], 0.05
        )

        # Single legacy seed=42+fold_i AND 100-seed Monte Carlo Random Review!
        for s_idx in range(n_mc):
            rng = np.random.default_rng(1000 * s_idx + 42 + fold_i)
            rand_local = rng.choice(len(tr_idxs), size=k_rev, replace=False)
            y_rnd = t_preds[tr].copy()
            y_rnd[rand_local] = y_true[tr][rand_local]
            mc_rand_preds_c01[s_idx, test_mask] = _fit_pred_lr(
                X_pose_160[tr], y_rnd, X_pose_160[test_mask], 0.1
            )
            mc_rand_preds_c001[s_idx, test_mask] = _fit_pred_lr(
                X_pose_160[tr], y_rnd, X_pose_160[test_mask], 0.01
            )
            if s_idx == 0:
                distill_pose_random20[test_mask] = mc_rand_preds_c01[0, test_mask]

    def _mc_summary(mc_preds: np.ndarray, active_pred: np.ndarray) -> Dict[str, Any]:
        act_f1 = float(
            f1_score(
                y_true,
                active_pred,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
        )
        act_acc = 100.0 * float(np.mean(y_true == active_pred))
        f1s = [
            float(
                f1_score(
                    y_true,
                    mc_preds[s],
                    labels=[0, 1, 2, 3],
                    average="macro",
                    zero_division=0,
                )
            )
            for s in range(len(mc_preds))
        ]
        accs = [
            100.0 * float(np.mean(y_true == mc_preds[s])) for s in range(len(mc_preds))
        ]
        n_ge = sum(1 for v in f1s if v >= act_f1 - 1e-12)
        return {
            "n_seeds": len(mc_preds),
            "active20_macro_f1": round(act_f1, 4),
            "active20_accuracy_pct": round(act_acc, 2),
            "random20_macro_f1_mean": round(float(np.mean(f1s)), 4),
            "random20_macro_f1_std": round(float(np.std(f1s, ddof=1)), 4),
            "random20_macro_f1_min": round(float(np.min(f1s)), 4),
            "random20_macro_f1_max": round(float(np.max(f1s)), 4),
            "random20_accuracy_mean_pct": round(float(np.mean(accs)), 2),
            "random20_accuracy_std_pct": round(float(np.std(accs, ddof=1)), 2),
            "active_minus_random_macro_f1": round(act_f1 - float(np.mean(f1s)), 4),
            "n_random_ge_active": int(n_ge),
            "p_mc_one_sided": round((1.0 + n_ge) / float(len(mc_preds) + 1), 4),
        }

    mc_random_review_audit = {
        "pose_logreg_C0.1": _mc_summary(mc_rand_preds_c01, distill_pose_active20),
        "pose_logreg_C0.01": _mc_summary(
            mc_rand_preds_c001, distill_pose_active20_c001
        ),
    }

    methods_raw = {
        "official_pose_18videos_lovo_100pct_human": _metrics_bundle(
            y_true, pose_pred_160, vids
        ),
        "official_pose_128w_matched_lovo_100pct_human": _metrics_bundle(
            y_true, sup_pose_128w, vids
        ),
        "official_pose_128w_matched_lovo_C0.01_100pct_human": _metrics_bundle(
            y_true, sup_pose_128w_c001, vids
        ),
        "official_pose_128w_matched_lovo_hgb_100pct_human": _metrics_bundle(
            y_true, sup_pose_128w_hgb, vids
        ),
        "official_pose_128w_matched_lovo_rf_100pct_human": _metrics_bundle(
            y_true, sup_pose_128w_rf, vids
        ),
        "supervised_resnet18_pixel_5videos_lovo_100pct_human": _metrics_bundle(
            y_true, sup_vis_pred, vids
        ),
        "zeroshot_posefree_vlm": _metrics_bundle(
            y_true, vlm_out["zeroshot"]["preds"], vids
        ),
        f"distilled_local_resnet18_0click_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_vis_0click, vids
        ),
        f"distilled_local_pose_0click_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_pose_0click, vids
        ),
        f"distilled_local_pose_0click_C0.01_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_pose_0click_c001, vids
        ),
        f"distilled_local_pose_0click_hgb_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_pose_0click_hgb, vids
        ),
        f"distilled_local_pose_0click_rf_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_pose_0click_rf, vids
        ),
        f"distilled_local_pose_active20_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_pose_active20, vids
        ),
        f"distilled_local_pose_active20_C0.01_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_pose_active20_c001, vids
        ),
        f"distilled_local_pose_active20_hgb_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_pose_active20_hgb, vids
        ),
        f"distilled_local_pose_active20_rf_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_pose_active20_rf, vids
        ),
        f"distilled_local_pose_random20_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_pose_random20, vids
        ),
        f"distilled_local_hybrid_0click_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_hybrid_0click, vids
        ),
        f"distilled_local_hybrid_active20_{teacher_tag}_lovo": _metrics_bundle(
            y_true, distill_hybrid_active20, vids
        ),
    }
    if has_paircrop:
        methods_raw["supervised_paircrop_resnet18_flow_pca_lr_100pct_human"] = (
            _metrics_bundle(y_true, sup_paircrop_pca_pred, vids)
        )
        methods_raw["supervised_paircrop_resnet18_flow_pca_hgb_100pct_human"] = (
            _metrics_bundle(y_true, sup_paircrop_hgb_pred, vids)
        )
    if "telemetry" in vlm_out:
        methods_raw["telemetry_fused_vlm"] = _metrics_bundle(
            y_true, vlm_out["telemetry"]["preds"], vids
        )

    # Uncertainty & Inductive Conformal Audit (deterministic AND smooth tie-breaking!) on both zeroshot and telemetry!
    unc_audits: Dict[str, Any] = {}
    conf_audits: Dict[str, Any] = {}
    conf_audits_smooth: Dict[str, Any] = {}
    for m_tag, dat in vlm_out.items():
        ok_bin = [1 if int(a == b) else 0 for a, b in zip(dat["preds"], y_true)]
        u_s = [float(1.0 - c) for c in dat["confs"]]
        u_t = [float(t) for t in dat["thinks"]]
        u_c = combine_uncertainty_ranks(
            {"thinking": (u_t, 0.5), "self_conf": (u_s, 0.5)}
        )
        unc_audits[m_tag] = audit_uncertainty_signals(
            is_correct=ok_bin,
            uncertainties={
                "self_conf_1_minus_c": u_s,
                "thinking_tokens": u_t,
                "composite_rank": u_c,
            },
            review_fraction=0.20,
            confidences_for_ece={
                "self_conf_1_minus_c": [float(c) for c in dat["confs"]]
            },
        )
        comp_sigs = {"thinking": (u_t, 0.5), "self_conf": (u_s, 0.5)}
        conf_audits[m_tag] = {
            "self_conf_1_minus_c": evaluate_group_conformal_abstention(
                groups=vids.tolist(),
                uncertainties=u_s,
                is_correct=ok_bin,
                n_classes=4,
                alphas=(0.05, 0.10, 0.15, 0.20),
                smooth_ties=False,
            ),
            "thinking_tokens": evaluate_group_conformal_abstention(
                groups=vids.tolist(),
                uncertainties=u_t,
                is_correct=ok_bin,
                n_classes=4,
                alphas=(0.05, 0.10, 0.15, 0.20),
                smooth_ties=False,
            ),
            "composite_rank": evaluate_group_conformal_abstention(
                groups=vids.tolist(),
                signal_components=comp_sigs,
                is_correct=ok_bin,
                n_classes=4,
                alphas=(0.05, 0.10, 0.15, 0.20),
                smooth_ties=False,
            ),
        }
        conf_audits_smooth[m_tag] = {
            "self_conf_1_minus_c": evaluate_group_conformal_abstention(
                groups=vids.tolist(),
                uncertainties=u_s,
                is_correct=ok_bin,
                n_classes=4,
                alphas=(0.05, 0.10, 0.15, 0.20),
                smooth_ties=True,
            ),
            "thinking_tokens": evaluate_group_conformal_abstention(
                groups=vids.tolist(),
                uncertainties=u_t,
                is_correct=ok_bin,
                n_classes=4,
                alphas=(0.05, 0.10, 0.15, 0.20),
                smooth_ties=True,
            ),
            "composite_rank": evaluate_group_conformal_abstention(
                groups=vids.tolist(),
                signal_components=comp_sigs,
                is_correct=ok_bin,
                n_classes=4,
                alphas=(0.05, 0.10, 0.15, 0.20),
                smooth_ties=True,
            ),
        }

    paired_tests: Dict[str, Any] = {}
    mcnemar_res: Dict[str, Any] = {}
    per_video_vlm: Dict[str, Any] = {}
    if "telemetry" in vlm_out:
        paired_tests["telemetry_vs_zeroshot_vlm_acc"] = paired_cluster_bootstrap_delta(
            methods_raw["telemetry_fused_vlm"]["_per_vid_acc"],
            methods_raw["zeroshot_posefree_vlm"]["_per_vid_acc"],
        )
        ok_zs = vlm_out["zeroshot"]["preds"] == y_true
        ok_tel = vlm_out["telemetry"]["preds"] == y_true
        b_cnt = int(np.sum((~ok_zs) & ok_tel))  # telemetry fixes zeroshot
        c_cnt = int(np.sum(ok_zs & (~ok_tel)))  # telemetry breaks zeroshot
        p_mcn = (
            float(binomtest(b_cnt, b_cnt + c_cnt, 0.5).pvalue)
            if (b_cnt + c_cnt) > 0
            else 1.0
        )
        mcnemar_res = {
            "telemetry_fixes_zeroshot": b_cnt,
            "telemetry_breaks_zeroshot": c_cnt,
            "exact_mcnemar_p": round(p_mcn, 6),
        }
        for vn in uniq_vids:
            vm = vids == vn
            per_video_vlm[vn] = {
                "n_windows": int(np.sum(vm)),
                "zeroshot_acc_pct": round(100.0 * float(np.mean(ok_zs[vm])), 2),
                "telemetry_acc_pct": round(100.0 * float(np.mean(ok_tel[vm])), 2),
                "delta_pp": round(
                    100.0 * float(np.mean(ok_tel[vm]) - np.mean(ok_zs[vm])), 2
                ),
            }

    methods_clean = {
        k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")}
        for k, v in methods_raw.items()
    }
    summary = {
        "dataset": "Official CalMS21 Task 1 Test Videos (5 videos, 4 official human classes, N=160 balanced 1-s windows; note: 2 male-male attack videos + 3 male-female mount videos)",
        "model": model,
        "teacher_used_for_distillation": teacher_tag,
        "n_windows": len(windows),
        "videos": uniq_vids,
        "local_student_encoding_fps": round(enc_fps, 1),
        "local_student_device": enc_dev,
        "methods": methods_clean,
        "mc100_random_review_audit": mc_random_review_audit,
        "paired_cluster_tests": paired_tests,
        "mcnemar_telemetry_vs_zeroshot": mcnemar_res,
        "per_video_vlm_accuracy": per_video_vlm,
        "uncertainty_audits": unc_audits,
        "conformal_abstention_lovo": conf_audits,
        "conformal_abstention_lovo_smooth": conf_audits_smooth,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print("\n=== CALMS21 5-VIDEO OFFICIAL HUMAN-GT VISUAL & DISTILLATION SUMMARY ===")
    for name, m in methods_clean.items():
        print(
            f"  {name:52s}: Acc={m['accuracy_pct']:5.1f}% | Macro-F1={m['macro_f1']:.4f} | "
            f"A={m['per_class_f1']['attack']:.3f} I={m['per_class_f1']['investigation']:.3f} "
            f"M={m['per_class_f1']['mount']:.3f} O={m['per_class_f1']['other']:.3f}"
        )
    print(f"Saved: {OUT_JSON}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--prepare-paircrop", action="store_true")
    ap.add_argument("--run-vlm", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--model", default="gemini-4-neon-medium")
    ap.add_argument("--mode", choices=["zeroshot", "telemetry", "both"], default="both")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.prepare:
        prepare_grids_and_features()
    if args.prepare_paircrop:
        prepare_paircrop_and_optical_flow_features()
    if args.run_vlm:
        run_vlm_passes(args.model, args.workers, args.mode)
    if args.evaluate:
        evaluate_all(args.model)


if __name__ == "__main__":
    main()
