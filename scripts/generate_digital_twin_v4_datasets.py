#!/usr/bin/env python3
"""Generate iso-budget Digital Twin v4 body-part segmentation datasets (Core, Val, ADTS-MARS, Multi-Lab).

Renders photorealistic 3D Gaussian-splat pelage + biomechanical mouse motion
(4-stage syntactic face-wash grooming, curled flank-grooming, wall/unsupported
bipedal rearing, sharp turning, 3-mouse identical-coat crowding, and bright-bedding
exposure) directly from ``annolid/gui/assets/threejs/two_mice.html`` via Playwright.

Exports per frame:
  - ``images/<stem>.jpg`` (RGB or Real2Sim composited/photometry-matched RGB)
  - ``masks_track/<stem>.png`` (uint8 instance track IDs 1..N)
  - ``masks_fine/<stem>.png`` (uint8 11-part fine anatomical IDs 1..11)
  - ``masks_semantic/<stem>.png`` (uint8 5-part semantic IDs 1..5 w/ expanded snout)
  - ``manifest.json`` (scenarios, seeds, camera, strain, keypoints, behavior metadata)
  - ``qa_mosaic.jpg`` (4x4 RGB + semantic-part overlay visual audit sheet)
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np

from urllib.parse import urlencode

from annolid.data.body_part_dataset import fine_id_map_to_semantic_parts
from annolid.sim2real import (
    MOUSE_KEYPOINT_NAMES,
    SimDatasetConfig,
    UnlabeledInstanceObservation,
    VideoEnvironmentProfile,
    analyze_example_videos,
    apply_environment_photometry,
    build_adts_dataset_plan,
    diagnose_unlabeled_failure_regimes,
    extract_unlabeled_silhouette_features,
    match_foreground_and_composite,
    select_video_photometry_profile,
    summarize_adts_plan,
)
from annolid.sim2real.exporters import _sanitize_stem_token
from annolid.sim2real.generators import (
    THREEJS_ROOT,
    TWO_MICE_SCENE_NAME,
    _decode_segmentation_rle,
    _select_mouse_keypoints_from_payload,
)
from annolid.sim2real.playwright_host import (
    CHROMIUM_WEBGL_ARGS,
    CapturedThreeJSFrame,
    _start_static_server,
)
from annolid.utils.atomic_io import atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = REPO_ROOT / "output" / "digital_twin_v4_bodyparts"

CALMS_UNLABELED_VIDEO = (
    REPO_ROOT
    / "output"
    / "open_datasets"
    / "calms21"
    / "videos"
    / "mouse075_task1_annotator1.mp4"
)
STURMAN_OFT_VIDEOS = [
    REPO_ROOT / "output" / "open_datasets" / "sturman_oft" / "videos" / "OFT_12.mp4",
    REPO_ROOT / "output" / "open_datasets" / "sturman_oft" / "videos" / "OFT_14.mp4",
]
TRIMOUSE_LABELED_DIR = (
    REPO_ROOT
    / "output"
    / "open_datasets"
    / "madlc_trimouse"
    / "trimice-dlc-2021-06-22"
    / "labeled-data"
    / "videocompressed0"
)
MARS_UNLABELED_CACHE = (
    REPO_ROOT
    / "output"
    / "caltech_mars_top"
    / "cutie_bps_study"
    / "cache_mars_unlabeled_distill.pt"
)
SIM_V3_CUTIE_CKPT = (
    REPO_ROOT
    / "output"
    / "caltech_mars_top"
    / "cutie_bps_study"
    / "checkpoints"
    / "cutie_bodypart_seg_v2_sim_v3.pt"
)

SEMANTIC_PALETTE_BGR: dict[int, tuple[int, int, int]] = {
    1: (60, 140, 245),  # head (orange-amber)
    2: (50, 235, 255),  # snout (yellow)
    3: (245, 90, 210),  # ear (magenta)
    4: (90, 210, 110),  # torso (green)
    5: (245, 160, 50),  # tail (cyan-blue)
}


def _colorize_semantic_overlay(bgr: np.ndarray, sem_map: np.ndarray) -> np.ndarray:
    overlay = bgr.astype(np.float32).copy()
    for cid, col in SEMANTIC_PALETTE_BGR.items():
        m = sem_map == cid
        if np.any(m):
            overlay[m] = overlay[m] * 0.52 + np.asarray(col, dtype=np.float32) * 0.48
    return np.clip(overlay, 0, 255).astype(np.uint8)


def _save_qa_mosaic(
    records: Sequence[Mapping[str, Any]], out_path: Path, max_tiles: int = 16
) -> None:
    if not records:
        return
    step = max(1, len(records) // max_tiles)
    chosen = list(records)[::step][:max_tiles]
    tile_w, tile_h = 320, 240
    cols = 4
    rows = max(1, int(math.ceil(len(chosen) / cols)))
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, rec in enumerate(chosen):
        img = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
        sem = cv2.imread(str(rec["semantic_mask_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        vis = _colorize_semantic_overlay(img, sem) if sem is not None else img
        vis = cv2.resize(vis, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        tag = f"{rec['scenario']} | {rec.get('coat_pair', 'default')} | n={rec.get('num_instances', 0)}"
        cv2.rectangle(vis, (0, 0), (tile_w, 22), (18, 18, 22), -1)
        cv2.putText(
            vis,
            tag[:42],
            (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (240, 240, 245),
            1,
            cv2.LINE_AA,
        )
        r, c = divmod(idx, cols)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = vis
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def _render_single_batch(
    b_idx: int,
    batch: Mapping[str, Any],
    *,
    page: Any,
    base_url: str,
    num_batches: int,
    img_dir: Path,
    track_dir: Path,
    fine_dir: Path,
    sem_dir: Path,
    fps: int,
    seed_offset: int,
    split_name: str,
    rng: np.random.Generator,
) -> tuple[int, int, list[dict[str, Any]]]:
    scenario = str(batch["scenario"])
    n_frames = int(batch["frames"])
    arena = str(batch.get("arena", "home_cage"))
    camera_view = str(batch.get("camera_view", "home-cage-top"))
    lighting = str(batch.get("lighting", "default"))
    coat_pair = str(batch.get("coat_pair", "default"))
    coat_mode = str(batch.get("coat_mode", "gaussian"))
    headstage = str(batch.get("headstage", "none"))
    occluder = str(batch.get("occluder", "none"))
    subjects = int(batch.get("subjects", 2))
    body_scale = float(batch.get("body_scale", 1.0))
    batch_seed = int(batch.get("seed", 20260710 + seed_offset + b_idx * 173))
    profile: Optional[VideoEnvironmentProfile] = batch.get("profile")
    composite_bg = bool(batch.get("composite_on_real_background", False))
    match_photo = bool(batch.get("match_example_photometry", False))
    photo_strength = float(batch.get("photometry_strength", 0.72))
    dr_strength = float(batch.get("domain_randomization", 0.25))
    codec_prob = float(batch.get("codec_artifact_prob", 0.0))

    batch_instances = 0
    batch_overlaps = 0
    batch_records: list[dict[str, Any]] = []

    def _build_query(_s_idx: int, sc: str) -> dict[str, Any]:
        q: dict[str, Any] = {
            "dataset": 1,
            "frame": 0,
            "fps": int(fps),
            "seed": batch_seed,
            "camera_view": camera_view,
            "scenario": sc,
            "arena": arena,
            "subjects": subjects,
            "pose_schema": "calms7",
        }
        if abs(body_scale - 1.0) >= 0.01:
            q["body_scale"] = round(body_scale, 3)
        if lighting and lighting != "default":
            q["lighting"] = lighting
        if coat_pair and coat_pair != "default":
            q["coat_pair"] = coat_pair
        if coat_mode in {"cones", "hybrid"}:
            q["coat_mode"] = coat_mode
        if occluder and occluder != "none":
            q["occluder"] = occluder
        if headstage and headstage != "none":
            q["headstage"] = headstage
            q["headstage_style"] = "winged_wide"
        return q

    def _on_frame(captured: CapturedThreeJSFrame) -> None:
        nonlocal batch_instances, batch_overlaps
        bgr = captured.bgr
        track_map, fine_map, _coarse_map = _decode_segmentation_rle(
            captured.seg_payload
        )
        if profile is not None and (composite_bg or match_photo):
            f_prof, f_bg = select_video_photometry_profile(
                profile, b_idx * 100 + captured.frame_index
            )
            if composite_bg and f_bg is not None:
                bgr = match_foreground_and_composite(
                    bgr,
                    track_map > 0,
                    f_bg,
                    f_prof,
                    match_photometry=match_photo,
                    strength=photo_strength,
                    domain_randomization=dr_strength,
                    codec_artifact_prob=codec_prob,
                    rng=rng,
                )
            elif match_photo and f_prof is not None:
                bgr = apply_environment_photometry(
                    bgr,
                    f_prof,
                    strength=photo_strength,
                    domain_randomization=dr_strength,
                    codec_artifact_prob=codec_prob,
                    rng=rng,
                )
        elif codec_prob > 0.0 and float(rng.random()) < codec_prob:
            ok, buf = cv2.imencode(
                ".jpg",
                bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(48, 82))],
            )
            if ok:
                dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if dec is not None:
                    bgr = dec

        sem_map = fine_id_map_to_semantic_parts(track_map, fine_map)
        safe_sc = _sanitize_stem_token(scenario, f"b{b_idx:02d}")
        stem = f"{split_name}_b{b_idx:02d}_{safe_sc}_f{captured.frame_index:04d}"

        img_path = img_dir / f"{stem}.jpg"
        track_path = track_dir / f"{stem}.png"
        fine_path = fine_dir / f"{stem}.png"
        sem_path = sem_dir / f"{stem}.png"
        cv2.imwrite(str(img_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        cv2.imwrite(str(track_path), track_map)
        cv2.imwrite(str(fine_path), fine_map)
        cv2.imwrite(str(sem_path), sem_map)

        payload = captured.payload
        img_meta = payload.get("image") or {}
        if bool(img_meta.get("subject_overlap", False)):
            batch_overlaps += 1
        kp_names = list(
            (payload.get("category") or {}).get("keypoints") or MOUSE_KEYPOINT_NAMES
        )
        ann_by_tid: dict[int, dict[str, Any]] = {}
        for ann in payload.get("annotations") or []:
            tid = int(ann.get("track_id") or ann.get("id") or 1)
            ann_by_tid[tid] = ann

        inst_list: list[dict[str, Any]] = []
        for tid in sorted(int(t) for t in np.unique(track_map) if int(t) > 0):
            m = track_map == tid
            area = int(np.count_nonzero(m))
            if area < 40:
                continue
            ann = ann_by_tid.get(tid) or {}
            kps13 = _select_mouse_keypoints_from_payload(
                ann, kp_names, pose_schema="mouse13"
            )
            kps7 = _select_mouse_keypoints_from_payload(
                ann, kp_names, pose_schema="calms7"
            )
            ys, xs = np.nonzero(m)
            inst_list.append(
                {
                    "track_id": tid,
                    "area_px": area,
                    "bbox_xyxy": [
                        int(np.min(xs)),
                        int(np.min(ys)),
                        int(np.max(xs)),
                        int(np.max(ys)),
                    ],
                    "grooming_mode": str(ann.get("grooming_mode", "none")),
                    "rearing_mode": str(ann.get("rearing_mode", "none")),
                    "keypoints_mouse13": kps13,
                    "keypoints_calms7": kps7,
                }
            )
        batch_instances += len(inst_list)
        batch_records.append(
            {
                "stem": stem,
                "batch_index": b_idx,
                "scenario": scenario,
                "arena": arena,
                "camera_view": camera_view,
                "lighting": lighting,
                "coat_pair": coat_pair,
                "coat_mode": coat_mode,
                "headstage": headstage,
                "subjects": subjects,
                "frame_index": captured.frame_index,
                "width": int(bgr.shape[1]),
                "height": int(bgr.shape[0]),
                "image_path": str(img_path),
                "track_mask_path": str(track_path),
                "fine_mask_path": str(fine_path),
                "semantic_mask_path": str(sem_path),
                "subject_overlap": bool(img_meta.get("subject_overlap", False)),
                "tail_overlap": bool(img_meta.get("tail_overlap", False)),
                "num_instances": len(inst_list),
                "instances": inst_list,
            }
        )

    print(
        f"[{split_name}] Batch {b_idx + 1}/{num_batches}: "
        f"scenario={scenario} frames={n_frames} arena={arena} view={camera_view} "
        f"coat={coat_pair}/{coat_mode} subj={subjects} comp_bg={composite_bg}",
        flush=True,
    )
    url = f"{base_url}/{TWO_MICE_SCENE_NAME}?{urlencode(_build_query(b_idx, scenario))}"
    page.goto(url, wait_until="load", timeout=120_000)
    page.wait_for_selector("#c[data-dataset-ready='true']", timeout=120_000)
    for f_idx in range(n_frames):
        payload = page.evaluate(
            "idx => window.annolidPoseDataset.setFrame(idx)",
            f_idx,
        )
        seg_payload = page.evaluate(
            "() => window.annolidPoseDataset.captureSegmentationMasks()"
        )
        png_bytes = page.screenshot(type="png")
        img_arr = np.frombuffer(png_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if bgr_img is None:
            continue
        _on_frame(
            CapturedThreeJSFrame(
                scenario_index=b_idx,
                scenario=scenario,
                frame_index=f_idx,
                global_frame_index=b_idx * 1000 + f_idx,
                payload=payload if isinstance(payload, dict) else {},
                seg_payload=seg_payload if isinstance(seg_payload, dict) else {},
                bgr=bgr_img,
            )
        )
    return batch_instances, batch_overlaps, batch_records


def _render_spec_batches(
    batches: Sequence[dict[str, Any]],
    out_dir: Path,
    *,
    width: int = 640,
    height: int = 480,
    fps: int = 6,
    seed_offset: int = 0,
    split_name: str = "dt_v4",
    extra_metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Render a list of Digital Twin v4 batch specs cleanly into ``out_dir``."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    track_dir = out_dir / "masks_track"
    fine_dir = out_dir / "masks_fine"
    sem_dir = out_dir / "masks_semantic"
    for d in (img_dir, track_dir, fine_dir, sem_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    rng = np.random.default_rng(20260710 + int(seed_offset))
    total_instances = 0
    overlap_frames = 0

    server, base_url, _thread = _start_static_server(THREEJS_ROOT)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=list(CHROMIUM_WEBGL_ARGS))
            try:
                for b_idx, batch in enumerate(batches):
                    last_err: Optional[Exception] = None
                    for attempt in range(2):
                        page = browser.new_page(
                            viewport={"width": int(width), "height": int(height)}
                        )
                        try:
                            n_inst, n_ov, batch_recs = _render_single_batch(
                                b_idx,
                                batch,
                                page=page,
                                base_url=base_url,
                                num_batches=len(batches),
                                img_dir=img_dir,
                                track_dir=track_dir,
                                fine_dir=fine_dir,
                                sem_dir=sem_dir,
                                fps=fps,
                                seed_offset=seed_offset,
                                split_name=split_name,
                                rng=rng,
                            )
                            records.extend(batch_recs)
                            total_instances += n_inst
                            overlap_frames += n_ov
                            last_err = None
                            break
                        except (
                            PlaywrightError,
                            RuntimeError,
                            OSError,
                            ValueError,
                        ) as exc:
                            last_err = exc
                            print(
                                f"[{split_name}] Batch {b_idx + 1} attempt {attempt + 1} failed ({exc}); restarting browser...",
                                flush=True,
                            )
                        finally:
                            try:
                                page.close()
                            except (PlaywrightError, RuntimeError, OSError):
                                pass
                        if last_err is not None and attempt == 0:
                            try:
                                browser.close()
                            except (PlaywrightError, RuntimeError, OSError):
                                pass
                            browser = p.chromium.launch(
                                headless=True, args=list(CHROMIUM_WEBGL_ARGS)
                            )
                    if last_err is not None:
                        raise last_err
            finally:
                try:
                    browser.close()
                except (PlaywrightError, RuntimeError, OSError):
                    pass
    finally:
        server.shutdown()
        server.server_close()

    mosaic_path = out_dir / "qa_mosaic.jpg"
    _save_qa_mosaic(records, mosaic_path)
    elapsed_s = time.perf_counter() - t0
    manifest = {
        "split": split_name,
        "total_frames": len(records),
        "total_instances": total_instances,
        "overlap_frames": overlap_frames,
        "elapsed_seconds": round(elapsed_s, 2),
        "qa_mosaic_path": str(mosaic_path),
        "extra_metadata": extra_metadata or {},
        "records": records,
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    print(
        f"[{split_name}] DONE: {len(records)} frames, {total_instances} instances, "
        f"overlap_frames={overlap_frames}, elapsed={elapsed_s:.1f}s -> {out_dir}",
        flush=True,
    )
    return manifest


def _run_live_adts_diagnosis_on_unlabeled_mars(out_dir: Path) -> dict[str, Any]:
    """Run zero-shot Cutie-BodyPartSeg v2 (Sim v3) on 429 disjoint unlabeled MARS mice
    to compute calibrated Active-QC entropy and diagnose high-entropy failure regimes
    with ZERO ground-truth labels read.
    """
    import torch

    from annolid.segmentation.cutie_vos.model.cutie_body_part_seg import (
        load_cutie_body_part_seg_checkpoint,
        predict_cutie_body_part_probs,
    )
    from annolid.utils.safe_torch_load import safe_torch_load

    cache = safe_torch_load(MARS_UNLABELED_CACHE, map_location="cpu")
    samples = list(cache["samples"])
    model, _cfg = load_cutie_body_part_seg_checkpoint(SIM_V3_CUTIE_CKPT, device="cpu")
    model.eval()

    observations: list[UnlabeledInstanceObservation] = []
    # Group by frame_index / frame_idx so we measure real inter-mouse proximity
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for s in samples:
        meta = dict(s.get("meta") or {})
        fidx = int(
            meta.get(
                "frame_index",
                meta.get("frame_idx", meta.get("frame_id", len(by_frame))),
            )
        )
        by_frame.setdefault(fidx, []).append(s)

    with torch.inference_mode():
        for fidx, frame_samples in by_frame.items():
            # Compute centers in original image coords from roi tuples for partner spacing
            centers = []
            for s in frame_samples:
                roi = s.get("roi")
                if roi is not None and len(roi) >= 4:
                    x0, y0, x1, y1 = [float(v) for v in roi[:4]]
                    centers.append(
                        ((x0 + x1) * 0.5, (y0 + y1) * 0.5, max(12.0, x1 - x0))
                    )
                else:
                    centers.append((0.0, 0.0, 64.0))

            for idx, s in enumerate(frame_samples):
                p4 = s["p4"].unsqueeze(0).float()
                p8 = s["p8"].unsqueeze(0).float()
                mask_t = s["mask"].unsqueeze(0).float()
                img_t = s["img"].unsqueeze(0).float()
                _probs, unc_t = predict_cutie_body_part_probs(
                    model,
                    p4,
                    p8,
                    mask_t,
                    img_t,
                    prev_part_probs=None,
                    d4_tta=False,
                    clamp_to_mask=True,
                )
                entropy = float(unc_t[0].item())
                mask_np = mask_t[0, 0].cpu().numpy() > 0.35
                img_u8 = np.clip(
                    img_t[0].permute(1, 2, 0).cpu().numpy() * 255.0, 0, 255
                ).astype(np.uint8)
                bgr_crop = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

                feats = extract_unlabeled_silhouette_features(mask_np, bgr_crop)
                # Derive full-frame border proximity from roi & frame_hw rather than the
                # centered, padded 64x64 crop (where mice are always centered away from edges).
                border_prox = feats["border_proximity"]
                roi = s.get("roi")
                frame_hw = s.get("frame_hw")
                if (
                    roi is not None
                    and len(roi) >= 4
                    and frame_hw is not None
                    and len(frame_hw) >= 2
                ):
                    fh, fw = float(frame_hw[0]), float(frame_hw[1])
                    rx0, ry0, rx1, ry1 = [float(v) for v in roi[:4]]
                    if fw > 0.0 and fh > 0.0:
                        # Remove ~16% ROI crop padding to estimate true mask bbox edges.
                        pad_x = 0.16 * max(1.0, rx1 - rx0)
                        pad_y = 0.16 * max(1.0, ry1 - ry0)
                        b_dist = min(
                            max(0.0, rx0 + pad_x),
                            max(0.0, fw - 1.0 - (rx1 - pad_x)),
                            max(0.0, ry0 + pad_y),
                            max(0.0, fh - 1.0 - (ry1 - pad_y)),
                        )
                        b_margin = max(4.0, 0.08 * min(fw, fh))
                        border_prox = float(np.clip(1.0 - b_dist / b_margin, 0.0, 1.0))
                # Partner distance from ROI centers in full frame
                cx, cy, span = centers[idx]
                min_dist_norm = 4.0
                for j, (ox, oy, _ospan) in enumerate(centers):
                    if j == idx:
                        continue
                    min_dist_norm = min(
                        min_dist_norm, math.hypot(ox - cx, oy - cy) / span
                    )

                observations.append(
                    UnlabeledInstanceObservation(
                        entropy=entropy,
                        compactness=feats["compactness"],
                        aspect_ratio=feats["aspect_ratio"],
                        min_partner_distance_norm=float(min_dist_norm),
                        fg_luminance=feats["fg_luminance"],
                        bg_luminance=feats["bg_luminance"],
                        fg_bg_contrast=feats["fg_bg_contrast"],
                        border_proximity=border_prox,
                        area_ratio=feats["area_ratio"],
                        subject_count=max(2, len(frame_samples)),
                        frame_index=int(fidx),
                        track_id=idx + 1,
                    )
                )

    diag = diagnose_unlabeled_failure_regimes(observations, entropy_threshold=0.22)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "adts_diagnosis_mars.json", diag.to_dict())
    print(
        f"[ADTS-MARS] Diagnosed {diag.total_instances} unlabeled MARS mice: "
        f"flagged={diag.flagged_instances}, mean_H={diag.mean_entropy:.3f}, "
        f"p80_H={diag.p80_entropy:.3f}, coat={diag.recommended_coat_pair}, "
        f"curled_fail={diag.curled_failure_rate:.2f}, bright_fail={diag.bright_coat_failure_rate:.2f}",
        flush=True,
    )
    return {"diagnosis": diag, "observations_count": len(observations)}


def _build_trimouse_profile(out_dir: Path) -> Optional[VideoEnvironmentProfile]:
    """Build a Real2Sim background/photometry profile from maDLC Tri-Mouse unlabeled frames."""
    if not TRIMOUSE_LABELED_DIR.is_dir():
        return None
    imgs = sorted(TRIMOUSE_LABELED_DIR.glob("*.png"))
    if not imgs:
        return None
    loaded = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in imgs[:12]]
    loaded = [im for im in loaded if im is not None]
    if not loaded:
        return None
    med_bg = np.median(np.stack(loaded, axis=0), axis=0).astype(np.uint8)
    bg_path = out_dir / "trimouse_median_bg.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(bg_path), med_bg)
    labs = np.stack(
        [cv2.cvtColor(im, cv2.COLOR_BGR2LAB) for im in loaded], axis=0
    ).astype(np.float32)
    grays = np.stack(
        [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in loaded], axis=0
    ).astype(np.float32)
    return VideoEnvironmentProfile(
        species="mouse",
        width=int(med_bg.shape[1]),
        height=int(med_bg.shape[0]),
        is_grayscale=False,
        mean_luminance=float(np.mean(grays)),
        std_luminance=float(np.std(grays)),
        lab_mean=[float(x) for x in labs.reshape(-1, 3).mean(axis=0)],
        lab_std=[float(x) for x in labs.reshape(-1, 3).std(axis=0)],
        estimated_blur_sigma=0.45,
        estimated_noise_sigma=2.5,
        estimated_subject_count=3,
        reference_background_path=str(bg_path),
        reference_backgrounds=[str(bg_path)],
    )


def build_core_batches(frames_total: int = 240) -> list[dict[str, Any]]:
    """Tier 1: Pure Digital Twin v4 (Gaussian Pelage + Biomechanical Motion, 0 real video info)."""
    total = max(1, int(frames_total))
    specs = [
        (
            "face_wash_groom",
            "home_cage",
            "home-cage-top",
            "calms_gray",
            "default",
            "resident",
            2,
        ),
        (
            "curled_groom",
            "home_cage",
            "home-cage-top",
            "calms_gray",
            "default",
            "resident",
            2,
        ),
        (
            "social_huddle",
            "home_cage",
            "home-cage-top",
            "calms_gray",
            "default",
            "resident",
            2,
        ),
        (
            "bright_bedding_groom",
            "home_cage",
            "top-close",
            "calms_gray",
            "balbc_pair",
            "none",
            2,
        ),
        (
            "wall_rear_explore",
            "open_field",
            "oblique-close",
            "default",
            "default",
            "none",
            2,
        ),
        (
            "sharp_turn_pivot",
            "circular_open_field",
            "top-close",
            "default",
            "agouti_pair",
            "none",
            2,
        ),
        (
            "trimouse_identical_huddle",
            "open_field",
            "top",
            "default",
            "c57_pair",
            "none",
            3,
        ),
        (
            "calms_resident_intruder",
            "home_cage",
            "home-cage-top",
            "calms_gray",
            "default",
            "resident",
            2,
        ),
    ]
    per, rem = divmod(total, len(specs))
    batches = []
    for i, (sc, arena, view, light, coat, hs, subj) in enumerate(specs):
        n_f = per + (1 if i < rem else 0)
        if n_f <= 0:
            continue
        batches.append(
            {
                "scenario": sc,
                "frames": n_f,
                "arena": arena,
                "camera_view": view,
                "lighting": light,
                "coat_pair": coat,
                "coat_mode": "gaussian",
                "headstage": hs,
                "subjects": subj,
                "codec_artifact_prob": 0.25,
                "seed": 41001 + i * 211,
            }
        )
    return batches


def build_val_batches(frames_total: int = 48) -> list[dict[str, Any]]:
    """Held-out Digital Twin v4 validation split (unseen seeds, arenas, strains, occluders)."""
    total = max(1, int(frames_total))
    specs = [
        (
            "face_wash_groom",
            "enriched_habitat",
            "top-close",
            "default",
            "agouti_pair",
            "none",
            "none",
            2,
        ),
        (
            "curled_groom",
            "home_cage",
            "home-cage-top",
            "calms_gray",
            "balbc_pair",
            "resident",
            "none",
            2,
        ),
        (
            "wall_rear_explore",
            "open_field",
            "oblique-close",
            "ir_night",
            "c57_pair",
            "none",
            "none",
            2,
        ),
        (
            "sharp_turn_pivot",
            "elevated_plus_maze",
            "top",
            "dim_warm",
            "nude_pair",
            "none",
            "none",
            2,
        ),
        (
            "social_huddle",
            "home_cage",
            "top-close",
            "default",
            "default",
            "resident",
            "wire_bars",
            2,
        ),
        (
            "trimouse_identical_huddle",
            "circular_open_field",
            "top",
            "default",
            "c57_pair",
            "none",
            "none",
            3,
        ),
    ]
    per, rem = divmod(total, len(specs))
    return [
        {
            "scenario": sc,
            "frames": per + (1 if i < rem else 0),
            "arena": arena,
            "camera_view": view,
            "lighting": light,
            "coat_pair": coat,
            "coat_mode": "gaussian",
            "headstage": hs,
            "occluder": occ,
            "subjects": subj,
            "seed": 99001 + i * 307,
        }
        for i, (sc, arena, view, light, coat, hs, occ, subj) in enumerate(specs)
        if (per + (1 if i < rem else 0)) > 0
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-root", type=Path, default=DEFAULT_OUT_ROOT, help="Output root directory."
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["core", "val", "adts_mars", "multilab"],
        choices=["core", "val", "adts_mars", "multilab"],
    )
    parser.add_argument(
        "--frames", type=int, default=240, help="Iso-budget frames per training split."
    )
    parser.add_argument(
        "--val-frames",
        type=int,
        default=48,
        help="Frames for held-out DT-v4 val split.",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_root = args.out_root.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    env_dir = out_root / "_env_profiles"
    env_dir.mkdir(parents=True, exist_ok=True)

    calms_profile: Optional[VideoEnvironmentProfile] = None
    oft_profile: Optional[VideoEnvironmentProfile] = None
    tri_profile: Optional[VideoEnvironmentProfile] = None

    def _get_calms_profile() -> Optional[VideoEnvironmentProfile]:
        nonlocal calms_profile
        if calms_profile is None and CALMS_UNLABELED_VIDEO.is_file():
            calms_profile = analyze_example_videos(
                [CALMS_UNLABELED_VIDEO],
                species_hint="mouse",
                output_dir=env_dir / "calms_mars",
                max_samples_per_video=18,
                sampling_strategy="diverse",
            )
        return calms_profile

    def _get_oft_profile() -> Optional[VideoEnvironmentProfile]:
        nonlocal oft_profile
        existing = [p for p in STURMAN_OFT_VIDEOS if p.is_file()]
        if oft_profile is None and existing:
            oft_profile = analyze_example_videos(
                existing,
                species_hint="mouse",
                output_dir=env_dir / "sturman_oft",
                max_samples_per_video=12,
                sampling_strategy="diverse",
            )
        return oft_profile

    def _get_tri_profile() -> Optional[VideoEnvironmentProfile]:
        nonlocal tri_profile
        if tri_profile is None:
            tri_profile = _build_trimouse_profile(env_dir / "madlc_trimouse")
        return tri_profile

    for split in args.splits:
        split_dir = out_root / f"dt_v4_{split}"
        if (split_dir / "manifest.json").is_file() and not args.force:
            print(f"[SKIP] {split_dir} already exists (pass --force to regenerate).")
            continue

        if split == "core":
            batches = build_core_batches(frames_total=args.frames)
            _render_spec_batches(
                batches,
                split_dir,
                width=args.width,
                height=args.height,
                seed_offset=100,
                split_name="dt_v4_core",
                extra_metadata={
                    "tier": "DT-v4 Core (Gaussian Pelage + Biomechanical Motion)"
                },
            )
        elif split == "val":
            batches = build_val_batches(frames_total=args.val_frames)
            _render_spec_batches(
                batches,
                split_dir,
                width=args.width,
                height=args.height,
                seed_offset=900,
                split_name="dt_v4_val",
                extra_metadata={"tier": "DT-v4 Held-Out OOD Validation"},
            )
        elif split == "adts_mars":
            diag_info = _run_live_adts_diagnosis_on_unlabeled_mars(split_dir)
            diag = diag_info["diagnosis"]
            c_prof = _get_calms_profile()
            base_cfg = SimDatasetConfig(
                arena="home_cage",
                camera_view="home-cage-top",
                lighting="calms_gray",
                coat_pair="default",
                coat_mode="gaussian",
                headstage="resident",
                export_level="semantic_parts",
                pose_schema="calms7",
                seed=52001,
                match_example_photometry=True,
                photometry_strength=0.78,
                composite_on_real_background=True,
                domain_randomization=0.30,
                codec_artifact_prob=0.35,
            )
            plan = build_adts_dataset_plan(
                diag,
                base_cfg,
                total_frames=args.frames,
                diversity_floor=0.18,
                min_frames_per_scenario=12,
            )
            plan_summary = summarize_adts_plan(plan)
            atomic_write_json(split_dir / "adts_plan_mars.json", plan_summary)
            print(f"[ADTS-MARS] Iso-budget plan: {plan_summary}", flush=True)

            batches = []
            for idx, cfg in enumerate(plan):
                sc = cfg.scenarios[0]
                batches.append(
                    {
                        "scenario": sc,
                        "frames": int(cfg.frames_per_scenario),
                        "arena": cfg.arena,
                        "camera_view": "top-close"
                        if sc in {"bright_bedding_groom", "face_wash_groom"}
                        else cfg.camera_view,
                        "lighting": cfg.lighting,
                        "coat_pair": cfg.coat_pair,
                        "coat_mode": cfg.coat_mode,
                        "headstage": "none"
                        if cfg.coat_pair == "balbc_pair"
                        else cfg.headstage,
                        "subjects": int(cfg.mouse_subject_count or 2),
                        "seed": int(cfg.seed),
                        "profile": c_prof,
                        # Alternate native realistic bedding + real MARS median-background compositing
                        "composite_on_real_background": (
                            idx % 2 == 0 and c_prof is not None
                        ),
                        "match_example_photometry": c_prof is not None,
                        "photometry_strength": 0.78,
                        "domain_randomization": 0.30,
                        "codec_artifact_prob": 0.35,
                    }
                )
            _render_spec_batches(
                batches,
                split_dir,
                width=args.width,
                height=args.height,
                seed_offset=500,
                split_name="dt_v4_adts_mars",
                extra_metadata={
                    "tier": "DT-v4 Closed-Loop ADTS (MARS Unlabeled Entropy + Real2Sim)",
                    "adts_diagnosis": diag.to_dict(),
                    "adts_plan": plan_summary,
                },
            )
        elif split == "multilab":
            c_prof = _get_calms_profile()
            o_prof = _get_oft_profile()
            t_prof = _get_tri_profile()
            total_ml = max(1, int(args.frames))
            specs = [
                # 1-3: CalMS21/MARS home-cage (curled, face-wash, white-on-bright, headstage)
                (
                    "curled_groom",
                    "home_cage",
                    "home-cage-top",
                    "calms_gray",
                    "default",
                    "resident",
                    2,
                    c_prof,
                    True,
                ),
                (
                    "bright_bedding_groom",
                    "home_cage",
                    "top-close",
                    "calms_gray",
                    "balbc_pair",
                    "none",
                    2,
                    c_prof,
                    False,
                ),
                (
                    "social_huddle",
                    "home_cage",
                    "home-cage-top",
                    "calms_gray",
                    "default",
                    "resident",
                    2,
                    c_prof,
                    True,
                ),
                # 4-5: Sturman OFT single-mouse open-field (face-wash grooming + wall rearing + turns)
                (
                    "face_wash_groom",
                    "open_field",
                    "top-close",
                    "default",
                    "c57_pair",
                    "none",
                    1,
                    o_prof,
                    True,
                ),
                (
                    "wall_rear_explore",
                    "open_field",
                    "top",
                    "default",
                    "c57_pair",
                    "none",
                    1,
                    o_prof,
                    True,
                ),
                # 6-7: maDLC Tri-Mouse (3 identical dark mice huddling + turning)
                (
                    "trimouse_identical_huddle",
                    "open_field",
                    "top",
                    "default",
                    "c57_pair",
                    "none",
                    3,
                    t_prof,
                    True,
                ),
                (
                    "sharp_turn_pivot",
                    "open_field",
                    "top-close",
                    "default",
                    "c57_pair",
                    "none",
                    3,
                    t_prof,
                    False,
                ),
                # 8: Diverse multi-lab agouti/circular open-field (SuperAnimal TVM5K coverage)
                (
                    "sharp_turn_pivot",
                    "circular_open_field",
                    "top-close",
                    "default",
                    "agouti_pair",
                    "none",
                    2,
                    None,
                    False,
                ),
            ]
            per_ml, rem_ml = divmod(total_ml, len(specs))
            batches = []
            for i, (sc, arena, view, light, coat, hs, subj, prof, comp_bg) in enumerate(
                specs
            ):
                n_f = per_ml + (1 if i < rem_ml else 0)
                if n_f <= 0:
                    continue
                batches.append(
                    {
                        "scenario": sc,
                        "frames": n_f,
                        "arena": arena,
                        "camera_view": view,
                        "lighting": light,
                        "coat_pair": coat,
                        "coat_mode": "gaussian",
                        "headstage": hs,
                        "subjects": subj,
                        "profile": prof,
                        "composite_on_real_background": bool(
                            comp_bg and prof is not None
                        ),
                        "match_example_photometry": prof is not None,
                        "photometry_strength": 0.72,
                        "domain_randomization": 0.28,
                        "codec_artifact_prob": 0.30,
                        "seed": 73001 + i * 251,
                    }
                )
            _render_spec_batches(
                batches,
                split_dir,
                width=args.width,
                height=args.height,
                seed_offset=700,
                split_name="dt_v4_multilab",
                extra_metadata={
                    "tier": "DT-v4 Multi-Lab Real2Sim (CalMS21 + Sturman OFT + maDLC Tri-Mouse + TVM5K)"
                },
            )


if __name__ == "__main__":
    main()
