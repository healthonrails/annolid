#!/usr/bin/env python3
"""Enrich ``paper/annolid_fastpose/fastpose_v3_eval_suite.json`` with:
1. Exact paired per-frame OKS@0.10 and tight PCK@0.10L Holm-Bonferroni tests for Stage 1 MARS
   (quantifying the statistical significance of v3's sub-10px localization gains over v2.2 & YOLO11n-Pose).
2. Detector-free Pure-CPU INT8 Cascade (``oft108_v3_r18_int8`` -> ``td_hrnet18s_polinv_int8``)
   on Cohort C (all 8 Sturman OFT videos = 121,902 frames, 4 cameras, 3-rater human GT) to resolve
   Nyquist tiny-mouse aliasing (58 px mouse in 576x928 video) with zero GT boxes and zero GPU.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from annolid.annotation.pose_interop.model import PoseDataset  # noqa: E402
from annolid.domain.pose_metrics import oks_from_squared_error  # noqa: E402
from annolid.pose.hrnet import TopDownPosePredictor  # noqa: E402
from annolid.pose.panoptic import TOPVIEW_MOUSE_27_KEYPOINTS  # noqa: E402
from annolid.pose.predictor import FastPosePredictor  # noqa: E402
from annolid.services.vlm_benchmark_kit import (  # noqa: E402
    holm_bonferroni_adjust,
    paired_cluster_bootstrap_delta,
)
from annolid.utils.assignment import solve_linear_assignment  # noqa: E402
from scripts.benchmark_fastpose_mars import load_mars_eval_400, make_mars_schema  # noqa: E402
from scripts.benchmark_sturman_oft_20mice_pose import (  # noqa: E402
    CLASSES as OFT_CLASSES,
    OFT_DIR as STURMAN_OFT_DIR,
    VIDEO_MICE as STURMAN_VIDEO_MICE,
    _camera_from_dlc_name,
    _load_human_labels as load_sturman_human_labels,
    _rasterize_rater_labels as rasterize_sturman_labels,
)
from scripts.fastpose_v3_data import (  # noqa: E402
    MARS_KPS,
    OFT_13_KPS,
    save_json_clean,
)
from scripts.run_fastpose_v3_downstream_suite import (  # noqa: E402
    FINAL_PAPER_JSON,
    SUITE_DIR,
    _eval_lovo_classifiers,
    _extract_egocentric_oft_window_features,
)
from scripts.run_fastpose_v3_publication_suite import (  # noqa: E402
    MARS_ROOT,
    _predict_samples_fastpose,
)


def _per_frame_oks_and_pck10(
    gt_ds: PoseDataset,
    pred_ds: PoseDataset,
    eval_kps: Sequence[str],
    *,
    bbox_areas_by_frame: Mapping[int, Sequence[float]] | None = None,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    pred_by_f = {int(f.frame_index): f for f in pred_ds.frames}
    pf_oks: Dict[int, float] = {}
    pf_pck10: Dict[int, float] = {}
    for fgt in gt_ds.frames:
        fi = int(fgt.frame_index)
        gt_list = list(fgt.instances)
        if not gt_list:
            continue
        pfr = pred_by_f.get(fi)
        pr_list = list(pfr.instances) if pfr is not None else []
        f_areas = (
            list(bbox_areas_by_frame.get(fi, []))
            if bbox_areas_by_frame is not None
            else []
        )
        matched: Dict[int, int] = {}
        if pr_list:
            cost: List[List[float | None]] = [
                [None] * len(pr_list) for _ in range(len(gt_list))
            ]
            for gi, g in enumerate(gt_list):
                for pi, p in enumerate(pr_list):
                    ds = [
                        math.hypot(
                            float(g.keypoints[k].x - p.keypoints[k].x),
                            float(g.keypoints[k].y - p.keypoints[k].y),
                        )
                        for k in eval_kps
                        if k in g.keypoints and k in p.keypoints
                    ]
                    if ds:
                        cost[gi][pi] = float(np.mean(ds))
            for gi, pi in solve_linear_assignment(cost):
                if cost[gi][pi] is not None:
                    matched[gi] = pi

        oks_vals: List[float] = []
        p10_hits = 0
        p10_tot = 0
        for gi, g in enumerate(gt_list):
            xs = [float(g.keypoints[k].x) for k in eval_kps if k in g.keypoints]
            ys = [float(g.keypoints[k].y) for k in eval_kps if k in g.keypoints]
            area = (
                float(f_areas[gi])
                if gi < len(f_areas) and float(f_areas[gi]) > 1.0
                else 0.0
            )
            if area <= 1.0:
                area = max(
                    64.0,
                    max(4.0, (max(xs) - min(xs)) if xs else 20.0)
                    * max(4.0, (max(ys) - min(ys)) if ys else 20.0),
                )
            if "nose" in g.keypoints and "tail_base" in g.keypoints:
                bl = max(
                    20.0,
                    math.hypot(
                        float(g.keypoints["nose"].x - g.keypoints["tail_base"].x),
                        float(g.keypoints["nose"].y - g.keypoints["tail_base"].y),
                    ),
                )
            else:
                bl = max(20.0, math.sqrt(area))
            thr10 = 0.10 * bl
            if gi not in matched:
                oks_vals.append(0.0)
                p10_tot += sum(1 for k in eval_kps if k in g.keypoints)
                continue
            p = pr_list[matched[gi]]
            terms: List[float] = []
            for k in eval_kps:
                if k not in g.keypoints:
                    continue
                p10_tot += 1
                if k not in p.keypoints:
                    terms.append(0.0)
                    continue
                dx = float(p.keypoints[k].x - g.keypoints[k].x)
                dy = float(p.keypoints[k].y - g.keypoints[k].y)
                d2 = dx * dx + dy * dy
                if math.sqrt(d2) <= thr10:
                    p10_hits += 1
                terms.append(float(oks_from_squared_error(d2, area=area, sigma=0.10)))
            oks_vals.append(float(np.mean(terms)) if terms else 0.0)
        pf_oks[fi] = float(np.mean(oks_vals))
        pf_pck10[fi] = float(p10_hits) / float(max(1, p10_tot))
    return pf_oks, pf_pck10


def _paired_frame_test(
    ma: Mapping[int, float], mb: Mapping[int, float]
) -> Dict[str, Any]:
    keys = sorted(set(ma.keys()) & set(mb.keys()))
    grp_a = {str(k): [float(ma[k])] for k in keys}
    grp_b = {str(k): [float(mb[k])] for k in keys}
    boot = paired_cluster_bootstrap_delta(grp_a, grp_b, n_resamples=2000, seed=42)
    diff = np.array([float(ma[k]) - float(mb[k]) for k in keys], dtype=np.float64)
    p_w = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff).pvalue)
    return {
        "n_paired": len(keys),
        "n_clusters": len(grp_a),
        "mean_a": round(float(np.mean([ma[k] for k in keys])), 4),
        "mean_b": round(float(np.mean([mb[k] for k in keys])), 4),
        "delta": round(float(boot["delta"]), 4),
        "ci95": [round(float(boot["ci95_lo"]), 4), round(float(boot["ci95_hi"]), 4)],
        "p_boot": float(boot["p_boot"]),
        "p_sign_flip": float(boot["p_sign_flip"]),
        "p_wilcoxon": float(p_w),
    }


def compute_stage1_paired_oks() -> Dict[str, Any]:
    print(
        "Computing Stage 1 paired per-frame OKS@0.10 & PCK@0.10L tests ...", flush=True
    )
    eval_samples, eval_gt_ds, _ = load_mars_eval_400(MARS_ROOT)
    schema = make_mars_schema()
    s1_dir = SUITE_DIR / "stage1_mars"
    tags = (
        "n200_v22_r18_base_s42",
        "n200_v3_r18_geom_s42",
        "n200_v3_r18_scale_oks_s42",
        "n200_v3_h18s_scale_oks_s42",
        "n400_v22_r18_base_s42",
        "n400_v3_r18_scale_oks_s42",
        "n400_v3_h18s_scale_oks_s42",
    )
    oks_map: Dict[str, Dict[int, float]] = {}
    p10_map: Dict[str, Dict[int, float]] = {}
    for t in tags:
        pred = FastPosePredictor(
            s1_dir / t / "best.onnx", backend="onnx", device="cpu", ort_provider="cpu"
        )
        pds = _predict_samples_fastpose(pred, eval_samples, schema)
        po, p10 = _per_frame_oks_and_pck10(eval_gt_ds, pds, MARS_KPS)
        oks_map[t] = po
        p10_map[t] = p10

    comps: Dict[str, Dict[str, Any]] = {
        "n200_v3_r18_geom_vs_v22_oks": _paired_frame_test(
            oks_map["n200_v3_r18_geom_s42"], oks_map["n200_v22_r18_base_s42"]
        ),
        "n200_v3_r18_scale_oks_vs_v22_oks": _paired_frame_test(
            oks_map["n200_v3_r18_scale_oks_s42"], oks_map["n200_v22_r18_base_s42"]
        ),
        "n200_v3_h18s_scale_oks_vs_v22_oks": _paired_frame_test(
            oks_map["n200_v3_h18s_scale_oks_s42"], oks_map["n200_v22_r18_base_s42"]
        ),
        "n200_v3_h18s_scale_oks_vs_v22_pck10": _paired_frame_test(
            p10_map["n200_v3_h18s_scale_oks_s42"], p10_map["n200_v22_r18_base_s42"]
        ),
        "n400_v3_r18_scale_oks_vs_v22_oks": _paired_frame_test(
            oks_map["n400_v3_r18_scale_oks_s42"], oks_map["n400_v22_r18_base_s42"]
        ),
        "n400_v3_h18s_scale_oks_vs_v22_oks": _paired_frame_test(
            oks_map["n400_v3_h18s_scale_oks_s42"], oks_map["n400_v22_r18_base_s42"]
        ),
        "n400_v3_h18s_scale_oks_vs_v22_pck10": _paired_frame_test(
            p10_map["n400_v3_h18s_scale_oks_s42"], p10_map["n400_v22_r18_base_s42"]
        ),
    }
    names = list(comps.keys())
    adj = holm_bonferroni_adjust([comps[n]["p_wilcoxon"] for n in names])
    for n, ph in zip(names, adj):
        comps[n]["p_holm"] = float(ph)
    return comps


def run_cohort_c_cascade_int8() -> Dict[str, Any]:
    """Run detector-free pure-CPU INT8 cascade (oft108_v3_r18_int8 -> td_hrnet18s_polinv_int8)
    on all 8 Sturman OFT videos (121,902 frames, 4 cameras, 3-rater human GT)."""
    print(
        "Running Cohort C Detector-Free Pure-CPU INT8 Cascade on 8 Sturman OFT videos ...",
        flush=True,
    )
    det_onnx = SUITE_DIR / "stage5_downstream/oft108_v3_r18_int8/best_int8_pc.onnx"
    ref_onnx = SUITE_DIR / "stage2_panoptic/td_hrnet18s_polinv/best_int8_pc.onnx"
    det = FastPosePredictor(det_onnx, backend="onnx", device="cpu", ort_provider="cpu")
    ref = TopDownPosePredictor(
        ref_onnx,
        backend="onnx",
        device="cpu",
        ort_provider="cpu",
        flip_tta=False,
        use_dark=True,
    )
    # Index map from Panoptic 27-KP names -> OFT_13_KPS
    pan_idx = {k: i for i, k in enumerate(TOPVIEW_MOUSE_27_KEYPOINTS)}
    oft_in_pan = [pan_idx[k] for k in OFT_13_KPS]
    assert len(oft_in_pan) == 13

    dlc_map, human_bouts = load_sturman_human_labels()
    stride_f = 5
    X_casc: Dict[str, np.ndarray] = {}
    y_cons: Dict[str, np.ndarray] = {}
    cam_by_vid: Dict[str, str] = {}
    fps_list: List[float] = []

    for mid in STURMAN_VIDEO_MICE:
        vpath = STURMAN_OFT_DIR / "videos" / f"{mid}.mp4"
        dlc_name = dlc_map[mid]
        dlc_csv = (
            STURMAN_OFT_DIR
            / "dlc_csvs"
            / (dlc_name if dlc_name.endswith(".csv") else f"{dlc_name}.csv")
        )
        cam_by_vid[mid] = _camera_from_dlc_name(dlc_name)
        df_dlc = pd.read_csv(dlc_csv, header=[0, 1, 2], index_col=0)
        n_f = len(df_dlc)
        _, cons_f, agree_f = rasterize_sturman_labels(n_f, human_bouts[mid])
        sample_idx = list(range(0, n_f, stride_f))

        cap = cv2.VideoCapture(str(vpath))
        rgbs_5hz: List[np.ndarray] = []
        cur = 0
        tset = set(sample_idx)
        while True:
            ok, bgr = cap.read()
            if not ok or cur >= n_f:
                break
            if cur in tset:
                rgbs_5hz.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cur += 1
        cap.release()
        m_len = min(len(sample_idx), len(rgbs_5hz))

        w_sz = 5
        n_win = m_len // w_sz
        win_centers: List[int] = []
        win_labels: List[int] = []
        for w in range(n_win):
            f0 = sample_idx[w * w_sz]
            f1 = min(n_f, f0 + 25)
            seg_c = cons_f[f0:f1]
            seg_a = agree_f[f0:f1]
            if float(np.mean(seg_a >= 2)) >= 0.8:
                win_centers.append(w * w_sz + w_sz // 2)
                win_labels.append(int(np.bincount(seg_c).argmax()))
        c_arr = np.asarray(win_centers, dtype=np.int64)
        y_cons[mid] = np.asarray(win_labels, dtype=np.int64)

        xy_p = np.full((m_len, 13, 2), np.nan, dtype=np.float32)
        t0 = time.perf_counter()
        for i0 in range(0, m_len, 8):
            chunk = rgbs_5hz[i0 : i0 + 8]
            det_outs = det.predict_batch_rgb(chunk)
            bboxes_b: List[Tuple[int, Tuple[float, float, float, float]]] = []
            for j, insts in enumerate(det_outs):
                if not insts:
                    continue
                pts = [
                    (float(pt.x), float(pt.y))
                    for pt in insts[0].keypoints.values()
                    if pt is not None and pt.is_valid
                ]
                if len(pts) < 2:
                    continue
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                bw = max(24.0, max(xs) - min(xs))
                bh = max(24.0, max(ys) - min(ys))
                cx = 0.5 * (min(xs) + max(xs))
                cy = 0.5 * (min(ys) + max(ys))
                side = max(bw, bh, 56.0)
                bboxes_b.append(
                    (
                        j,
                        (
                            cx - 0.5 * side,
                            cy - 0.5 * side,
                            cx + 0.5 * side,
                            cy + 0.5 * side,
                        ),
                    )
                )
            if bboxes_b:
                crop_imgs = [chunk[j] for j, _ in bboxes_b]
                crop_bbs = [bb for _, bb in bboxes_b]
                coords_27, _scores_27 = ref.predict_crops_rgb(
                    crop_imgs, crop_bbs, batch_size=len(crop_imgs)
                )
                for ci, (j, _bb) in enumerate(bboxes_b):
                    for ki, pan_i in enumerate(oft_in_pan):
                        xy_p[i0 + j, ki, 0] = float(coords_27[ci, pan_i, 0])
                        xy_p[i0 + j, ki, 1] = float(coords_27[ci, pan_i, 1])
        dt = time.perf_counter() - t0
        fps_list.append(float(m_len) / max(1e-6, dt))
        for ki in range(13):
            for ax in range(2):
                xy_p[:, ki, ax] = (
                    pd.Series(xy_p[:, ki, ax]).ffill().bfill().fillna(0.0).to_numpy()
                )
        X_casc[mid] = _extract_egocentric_oft_window_features(xy_p, c_arr, half_win=2)

    return {
        "pure_cpu_int8_fps": round(float(np.mean(fps_list)), 2),
        "total_size_mb": round(
            (det_onnx.stat().st_size + ref_onnx.stat().st_size) / (1024 * 1024), 3
        ),
        "lovo_8video_cv": _eval_lovo_classifiers(X_casc, y_cons, OFT_CLASSES),
        "loco_4camera_cv": _eval_lovo_classifiers(
            X_casc, y_cons, OFT_CLASSES, group_by_vid=cam_by_vid
        ),
    }


def main() -> None:
    suite = json.loads(FINAL_PAPER_JSON.read_text(encoding="utf-8"))
    s1_oks = compute_stage1_paired_oks()
    suite["stage1_mars"]["paired_oks_holm_family"] = s1_oks
    print("Stage 1 paired OKS@0.10 / PCK@0.10L Holm-Bonferroni:")
    for k, v in s1_oks.items():
        print(
            f"  {k:38s} delta={v['delta']:+.4f} CI95={v['ci95']} p_w={v['p_wilcoxon']:.4g} p_holm={v['p_holm']:.4g}"
        )

    casc = run_cohort_c_cascade_int8()
    cc = suite["stage5_downstream"]["cohort_c_sturman_oft_8videos"]
    cc["pure_cpu_int8_fps"]["v3_cascade_h18s_int8"] = casc["pure_cpu_int8_fps"]
    cc["model_sizes_mb"]["v3_cascade_h18s_int8"] = casc["total_size_mb"]
    cc["lovo_8video_cv"]["v3_cascade_h18s_int8"] = casc["lovo_8video_cv"]
    cc["loco_4camera_cv"]["v3_cascade_h18s_int8"] = casc["loco_4camera_cv"]
    print("\nCohort C Detector-Free Pure-CPU INT8 Cascade:")
    print("  FPS:", casc["pure_cpu_int8_fps"], "| Size MB:", casc["total_size_mb"])
    for cvk in ("lovo_8video_cv", "loco_4camera_cv"):
        print(
            f"  {cvk}: HGB={casc[cvk]['HGB']['macro_f1']:.4f} LogReg={casc[cvk]['LogReg']['macro_f1']:.4f} RF={casc[cvk]['RF']['macro_f1']:.4f} | cls={casc[cvk]['HGB']['per_class_f1']}"
        )

    save_json_clean(FINAL_PAPER_JSON, suite)
    print(f"\nUpdated canonical JSON -> {FINAL_PAPER_JSON}")


if __name__ == "__main__":
    main()
