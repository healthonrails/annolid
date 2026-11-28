from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from annolid.colab.models import ColabJobRecord
from annolid.core.agent.tools.sim2real import Sim2RealTool
from annolid.sim2real import (
    MOUSE_CALMS7_KEYPOINT_NAMES,
    MOUSE_FINE_PART_NAMES,
    MOUSE_HIERARCHICAL_PART_NAMES,
    MOUSE_KEYPOINT_NAMES,
    MOUSE_SEMANTIC_PART_NAMES,
    MOUSE_TOPDOWN6_KEYPOINT_NAMES,
    Sim2RealWorkflowService,
    SimDatasetConfig,
    VideoEnvironmentProfile,
    analyze_example_videos,
    build_default_sim_config,
    evaluate_iteration_outputs,
    generate_sim_dataset,
    match_foreground_and_composite,
    select_video_photometry_profile,
    suggest_next_iteration,
)
from annolid.sim2real.cli import main as sim2real_cli_main
from annolid.sim2real.generators import _select_mouse_keypoints_from_payload


def _write_mouse_video(
    path: Path,
    *,
    width: int = 320,
    height: int = 240,
    n_frames: int = 18,
    bg_bgr: tuple[int, int, int] = (175, 175, 175),
    subject_bgr: tuple[int, int, int] = (32, 32, 36),
    n_subjects: int = 2,
    subject_radius: int = 20,
) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (width, height)
    )
    try:
        for i in range(n_frames):
            frame = np.full((height, width, 3), bg_bgr, dtype=np.uint8)
            cv2.rectangle(frame, (12, 12), (width - 12, height - 12), (90, 90, 90), 2)
            for s in range(n_subjects):
                ang = (i / float(max(1, n_frames))) * 2.0 * math.pi + s * 2.5
                cx = int(width * (0.34 + 0.30 * (s % 2)) + 34 * math.cos(ang))
                cy = int(height * 0.50 + 28 * math.sin(ang * 1.2))
                cv2.ellipse(
                    frame,
                    (cx, cy),
                    (subject_radius, max(5, int(subject_radius * 0.55))),
                    math.degrees(ang),
                    0,
                    360,
                    subject_bgr,
                    -1,
                )
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_mouse_keypoint_names_match_threejs_scene_exactly() -> None:
    """Guard against silent keypoint name drift between Python sim2real and two_mice_scene.js."""
    scene_js = (
        Path(__file__).resolve().parents[1]
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "two_mice_scene.js"
    ).read_text(encoding="utf-8")
    m = re.search(
        r"const POSE_KEYPOINTS = Object\.freeze\(\[(.*?)\]\);", scene_js, re.DOTALL
    )
    assert m is not None
    js_names = tuple(re.findall(r"name:\s*'([^']+)'", m.group(1)))
    assert js_names == MOUSE_KEYPOINT_NAMES

    # Verify _select_mouse_keypoints_from_payload preserves all 13 mouse13, 7 calms7, 6 topdown6
    fake_raw_13 = [v for i in range(13) for v in (10.0 + i, 20.0 + i, 2)]
    fake_calms_7 = [v for i in range(7) for v in (30.0 + i, 40.0 + i, 2)]
    ann = {"keypoints": fake_raw_13, "calms_keypoints": fake_calms_7}

    kps13 = _select_mouse_keypoints_from_payload(
        ann, MOUSE_KEYPOINT_NAMES, pose_schema="mouse13"
    )
    assert tuple(k["name"] for k in kps13) == MOUSE_KEYPOINT_NAMES
    assert all(k["v"] == 2 for k in kps13)

    kps7 = _select_mouse_keypoints_from_payload(
        ann, MOUSE_KEYPOINT_NAMES, pose_schema="calms7"
    )
    assert tuple(k["name"] for k in kps7) == MOUSE_CALMS7_KEYPOINT_NAMES
    assert all(k["v"] == 2 and k["x"] >= 30.0 for k in kps7)

    kps6 = _select_mouse_keypoints_from_payload(
        ann, MOUSE_KEYPOINT_NAMES, pose_schema="topdown6"
    )
    assert tuple(k["name"] for k in kps6) == MOUSE_TOPDOWN6_KEYPOINT_NAMES
    assert all(k["v"] == 2 for k in kps6)


def test_diverse_multi_video_sampling_per_video_backgrounds_and_foreground_composite(
    tmp_path: Path,
) -> None:
    vid1 = _write_mouse_video(
        tmp_path / "mouse_bright_arena.mp4",
        bg_bgr=(205, 205, 205),
        subject_bgr=(30, 30, 34),
        n_frames=20,
        n_subjects=2,
    )
    vid2 = _write_mouse_video(
        tmp_path / "mouse_dim_arena.mp4",
        bg_bgr=(70, 72, 74),
        subject_bgr=(210, 210, 210),
        n_frames=20,
        n_subjects=2,
    )

    out_dir = tmp_path / "env_analysis"
    profile = analyze_example_videos(
        [vid1, vid2],
        species_hint="mouse",
        output_dir=out_dir,
        max_samples_per_video=8,
        sampling_strategy="diverse",
        save_sampled_frames=True,
    )

    assert profile.species == "mouse"
    assert profile.sampling_strategy == "diverse"
    assert profile.sampled_frames == 16
    assert 0.75 <= profile.estimated_body_scale <= 1.35
    assert profile.estimated_motion_activity in {"low", "medium", "high"}
    assert len(profile.reference_backgrounds) == 2
    assert len(profile.per_video_profiles) == 2
    assert all(Path(p).is_file() for p in profile.reference_backgrounds)

    # Per-video backgrounds must stay distinct (not blurred cross-video averages!)
    bg0 = cv2.imread(profile.reference_backgrounds[0], cv2.IMREAD_COLOR)
    bg1 = cv2.imread(profile.reference_backgrounds[1], cv2.IMREAD_COLOR)
    assert bg0 is not None and bg1 is not None
    assert float(bg0.mean()) > 170.0
    assert float(bg1.mean()) < 100.0

    # Sampled frames directory + manifest must be persisted cleanly
    assert profile.sampled_frames_dir
    assert Path(profile.sampled_frames_manifest_path).is_file()
    manifest = json.loads(
        Path(profile.sampled_frames_manifest_path).read_text(encoding="utf-8")
    )
    assert manifest["sampling_strategy"] == "diverse"
    assert manifest["num_sampled"] == 16
    assert all(Path(item["saved_path"]).is_file() for item in manifest["frames"])

    # Multi-video photometry profile cycling alternates between video 0 and video 1
    sub0, sub_bg0 = select_video_photometry_profile(profile, 0)
    sub1, sub_bg1 = select_video_photometry_profile(profile, 1)
    assert sub0 is not None and sub1 is not None
    assert sub_bg0 is not None and sub_bg1 is not None
    assert abs(sub0.mean_luminance - sub1.mean_luminance) > 60.0

    # Foreground-first compositing must preserve real background sharpness (zero double-blur!)
    sim_bgr = np.full((120, 160, 3), (45, 45, 50), dtype=np.uint8)
    fg_mask = np.zeros((120, 160), dtype=bool)
    fg_mask[45:75, 60:100] = True
    real_bg = np.full((120, 160, 3), (180, 180, 180), dtype=np.uint8)
    real_bg[10:20, 10:20] = (20, 20, 20)  # Crisp high-contrast arena landmark
    comp = match_foreground_and_composite(
        sim_bgr,
        fg_mask,
        real_bg,
        sub0,
        match_photometry=True,
        strength=0.8,
        domain_randomization=0.0,
    )
    assert comp.shape == real_bg.shape
    # Crisp background corner outside subject silhouette remains intact
    assert float(comp[15, 15].mean()) < 30.0
    assert float(comp[5, 5].mean()) > 170.0

    # Default config wires pose_schema, subject count, body scale, and COCO auto-export for pose
    cfg = build_default_sim_config(
        profile, task="yolo_pose", pose_schema="calms7", frames_per_scenario=8
    )
    assert cfg.pose_schema == "calms7"
    assert cfg.export_coco is True
    assert cfg.mouse_subject_count == max(1, min(6, profile.estimated_subject_count))
    assert 0.75 <= cfg.mouse_body_scale <= 1.35


def test_mouse_pose_schemas_and_body_part_granularities_and_real_mixing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.sim2real.generators as gen_mod

    monkeypatch.setattr(gen_mod.importlib.util, "find_spec", lambda _name: None)

    # Real user-labeled LabelMe frame containing BOTH body parts and pose keypoints!
    real_dir = tmp_path / "real_pose_and_parts"
    real_dir.mkdir()
    cv2.imwrite(
        str(real_dir / "real_f01.jpg"),
        np.full((240, 320, 3), 160, dtype=np.uint8),
    )
    (real_dir / "real_f01.json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "flags": {},
                "shapes": [
                    {
                        "label": "mouse_1",
                        "points": [[80, 80], [180, 80], [180, 150], [80, 150]],
                        "group_id": 1,
                        "shape_type": "polygon",
                        "flags": {},
                    },
                    {
                        "label": "mouse_1_head",
                        "points": [[150, 95], [180, 95], [180, 130], [150, 130]],
                        "group_id": 1,
                        "shape_type": "polygon",
                        "flags": {
                            "body_part": True,
                            "part_name": "head",
                            "parent_instance": "mouse_1",
                        },
                    },
                    {
                        "label": "mouse_1_nose",
                        "display_label": "nose",
                        "instance_label": "mouse_1",
                        "points": [[178, 112]],
                        "group_id": 1,
                        "shape_type": "point",
                        "kp_visibility": 2,
                        "flags": {"kp_visible": True},
                    },
                    {
                        "label": "mouse_1_tail_base",
                        "display_label": "tail_base",
                        "instance_label": "mouse_1",
                        "points": [[85, 115]],
                        "group_id": 1,
                        "shape_type": "point",
                        "kp_visibility": 2,
                        "flags": {"kp_visible": True},
                    },
                ],
                "imagePath": "real_f01.jpg",
                "imageData": None,
                "imageHeight": 240,
                "imageWidth": 320,
            }
        ),
        encoding="utf-8",
    )

    # 1. Mouse 13-keypoint Pose + COCO Keypoints + single-mouse mode + real keypoint mixing
    pose_cfg = SimDatasetConfig(
        species="mouse",
        task="yolo_pose",
        pose_schema="mouse13",
        mouse_subject_count=1,
        mouse_body_scale=1.15,
        scenarios=["arena_explore"],
        frames_per_scenario=6,
        width=320,
        height=240,
        real_labeled_dir=str(real_dir),
        real_oversample_factor=2,
        export_coco=True,
        allow_fallback=True,
    )
    pose_art = generate_sim_dataset(pose_cfg, tmp_path / "mouse_pose13")
    assert pose_art.keypoint_names == list(MOUSE_KEYPOINT_NAMES)
    assert Path(pose_art.pose_schema_path).is_file()
    assert Path(pose_art.coco_spec_path).is_file()
    assert (Path(pose_art.coco_dataset_dir) / "train" / "annotations.json").is_file()
    assert (Path(pose_art.coco_dataset_dir) / "valid" / "annotations.json").is_file()

    pose_yaml = yaml.safe_load(
        Path(pose_art.data_yaml_path).read_text(encoding="utf-8")
    )
    assert pose_yaml["kpt_shape"] == [13, 3]
    assert pose_yaml["keypoint_names"] == list(MOUSE_KEYPOINT_NAMES)
    assert pose_yaml["flip_idx"] == [0, 2, 1, 3, 4, 5, 6, 8, 7, 10, 9, 11, 12]

    # Verify real keypoint frame preserved non-zero nose & tail_base coordinates!
    real_lbl_files = list(
        (Path(pose_art.data_yaml_path).parent / "labels").rglob("real_real_f01*.txt")
    )
    assert real_lbl_files
    tokens = (
        real_lbl_files[0].read_text(encoding="utf-8").strip().splitlines()[0].split()
    )
    assert len(tokens) == 1 + 4 + 13 * 3
    # nose is kp index 0 -> visibility token at index 5+2 = 7 must be "2"
    assert tokens[7] == "2"
    # tail_base is kp index 6 -> visibility token at index 5+6*3+2 = 25 must be "2"
    assert tokens[25] == "2"

    # Verify COCO Keypoints annotations match schema
    coco_train = json.loads(
        (Path(pose_art.coco_dataset_dir) / "train" / "annotations.json").read_text(
            encoding="utf-8"
        )
    )
    assert coco_train["categories"][0]["keypoints"] == list(MOUSE_KEYPOINT_NAMES)
    assert len(coco_train["annotations"]) >= 1
    assert len(coco_train["annotations"][0]["keypoints"]) == 13 * 3

    # 2. CalMS 7-keypoint Pose schema
    calms_cfg = SimDatasetConfig(
        species="mouse",
        task="yolo_pose",
        pose_schema="calms7",
        mouse_subject_count=2,
        scenarios=["social_huddle"],
        frames_per_scenario=4,
        width=320,
        height=240,
        allow_fallback=True,
    )
    calms_art = generate_sim_dataset(calms_cfg, tmp_path / "mouse_calms7")
    assert calms_art.keypoint_names == list(MOUSE_CALMS7_KEYPOINT_NAMES)
    calms_yaml = yaml.safe_load(
        Path(calms_art.data_yaml_path).read_text(encoding="utf-8")
    )
    assert calms_yaml["kpt_shape"] == [7, 3]
    assert calms_yaml["flip_idx"] == [0, 2, 1, 3, 5, 4, 6]

    # 3. Fine anatomical body parts (11 parts + dense semantic masks)
    fine_cfg = SimDatasetConfig(
        species="mouse",
        task="yolo_seg",
        export_level="fine_parts",
        scenarios=["arena_explore"],
        frames_per_scenario=4,
        width=320,
        height=240,
        allow_fallback=True,
    )
    fine_art = generate_sim_dataset(fine_cfg, tmp_path / "mouse_fine_parts")
    assert list(MOUSE_FINE_PART_NAMES) == fine_art.class_names
    assert fine_art.semantic_masks_dir and Path(fine_art.semantic_masks_dir).is_dir()
    assert list(Path(fine_art.semantic_masks_dir).rglob("*.png"))

    # 4. Hierarchical whole-animal + 5 semantic body parts + COCO-Seg export
    hier_cfg = SimDatasetConfig(
        species="mouse",
        task="yolo_seg",
        export_level="hierarchical_parts",
        scenarios=["arena_explore"],
        frames_per_scenario=4,
        width=320,
        height=240,
        export_coco=True,
        real_labeled_dir=str(real_dir),
        real_oversample_factor=1,
        allow_fallback=True,
    )
    hier_art = generate_sim_dataset(hier_cfg, tmp_path / "mouse_hier_parts")
    assert hier_art.class_names == list(MOUSE_HIERARCHICAL_PART_NAMES)
    assert (Path(hier_art.coco_dataset_dir) / "annotations" / "train.json").is_file()
    assert (Path(hier_art.coco_dataset_dir) / "annotations" / "val.json").is_file()


def test_pose_and_body_part_evaluation_and_advisor_diagnostics(tmp_path: Path) -> None:
    vid = _write_mouse_video(tmp_path / "mouse_eval_pose.mp4", n_frames=6, n_subjects=2)
    profile = VideoEnvironmentProfile(
        example_videos=[str(vid)],
        species="mouse",
        estimated_subject_count=2,
        reference_background_path=str(tmp_path / "bg.png"),
    )
    cv2.imwrite(
        profile.reference_background_path, np.full((240, 320, 3), 175, dtype=np.uint8)
    )

    # A. Pose predictions: 2 mice x 7 keypoints each (points ONLY, no polygons/boxes!)
    pred_pose_dir = tmp_path / "pred_pose"
    gt_pose_dir = tmp_path / "gt_pose"
    pred_pose_dir.mkdir()
    gt_pose_dir.mkdir()
    kps7 = list(MOUSE_CALMS7_KEYPOINT_NAMES)
    for f_i in range(6):
        pred_shapes: list[dict[str, Any]] = []
        gt_shapes: list[dict[str, Any]] = []
        for m_id in (1, 2):
            bx = 70.0 + (m_id - 1) * 120.0 + f_i * 2.0
            by = 110.0
            for k_i, k_name in enumerate(kps7):
                gx = bx + k_i * 7.0
                gy = by + (k_i % 3) * 6.0
                gt_shapes.append(
                    {
                        "label": k_name,
                        "display_label": k_name,
                        "instance_label": f"mouse_{m_id}",
                        "group_id": m_id,
                        "shape_type": "point",
                        "points": [[gx, gy]],
                        "flags": {},
                    }
                )
                # Drop last 3 keypoints on predictions to test completeness + advisor diagnosis
                if k_i < 4:
                    pred_shapes.append(
                        {
                            "label": k_name,
                            "display_label": k_name,
                            "instance_label": f"mouse_{m_id}",
                            "group_id": m_id,
                            "shape_type": "point",
                            "points": [[gx + 1.5, gy + 1.0]],
                            "score": 0.82,
                            "flags": {},
                        }
                    )
        for target_dir, sh_list in (
            (pred_pose_dir, pred_shapes),
            (gt_pose_dir, gt_shapes),
        ):
            (target_dir / f"frame_{f_i:04d}.json").write_text(
                json.dumps(
                    {
                        "version": "5.0.1",
                        "flags": {},
                        "shapes": sh_list,
                        "imagePath": f"frame_{f_i:04d}.png",
                        "imageData": None,
                        "imageHeight": 240,
                        "imageWidth": 320,
                    }
                ),
                encoding="utf-8",
            )

    pose_ev = evaluate_iteration_outputs(
        example_videos=[vid],
        prediction_dirs=[pred_pose_dir],
        profile=profile,
        ground_truth_labelme_dir=gt_pose_dir,
        overlay_output_path=tmp_path / "pose_overlay.png",
        task="yolo_pose",
        expected_keypoints=kps7,
    )
    # Must count 2 pose instances per frame (NOT 8 individual points!)
    assert pose_ev.mean_detections_per_frame == pytest.approx(2.0)
    assert pose_ev.subject_count_match_rate == pytest.approx(1.0)
    assert pose_ev.mean_keypoints_per_instance == pytest.approx(4.0)
    assert pose_ev.keypoint_completeness == pytest.approx(4.0 / 7.0, abs=0.01)
    assert pose_ev.temporal_iou_stability > 0.5
    assert pose_ev.supervised_oks is not None and pose_ev.supervised_oks > 0.4
    assert (
        pose_ev.supervised_pck is not None
        and pose_ev.supervised_pck == pytest.approx(4.0 / 7.0, abs=0.02)
    )
    assert Path(pose_ev.overlay_contact_sheet_path).is_file()

    pose_adj = suggest_next_iteration(
        current_config=SimDatasetConfig(
            species="mouse", task="yolo_pose", scenarios=["arena_explore"]
        ),
        evaluation=pose_ev,
        profile=profile,
        current_epochs=20,
        current_imgsz=640,
    )
    assert any("Incomplete pose landmarks" in d for d in pose_adj.diagnosis)
    assert pose_adj.suggested_train_overrides.get("imgsz") == 768

    # B. Body-part predictions: 2 mice x 3 parts (head, torso, tail -> missing snout & ear)
    pred_parts_dir = tmp_path / "pred_parts"
    pred_parts_dir.mkdir()
    for f_i in range(4):
        shapes = []
        for m_id in (1, 2):
            ox = 50 + (m_id - 1) * 120 + f_i * 2
            for p_i, pname in enumerate(("head", "torso", "tail")):
                x0 = ox + p_i * 20
                shapes.append(
                    {
                        "label": pname,
                        "score": 0.80,
                        "group_id": m_id,
                        "shape_type": "polygon",
                        "points": [
                            [x0, 100],
                            [x0 + 18, 100],
                            [x0 + 18, 125],
                            [x0, 125],
                        ],
                        "flags": {},
                    }
                )
        (pred_parts_dir / f"frame_{f_i:04d}.json").write_text(
            json.dumps(
                {
                    "version": "5.0.1",
                    "flags": {},
                    "shapes": shapes,
                    "imagePath": f"frame_{f_i:04d}.png",
                    "imageData": None,
                    "imageHeight": 240,
                    "imageWidth": 320,
                }
            ),
            encoding="utf-8",
        )

    parts_ev = evaluate_iteration_outputs(
        example_videos=[vid],
        prediction_dirs=[pred_parts_dir],
        profile=profile,
        task="yolo_seg",
        export_level="semantic_parts",
        expected_parts=MOUSE_SEMANTIC_PART_NAMES,
    )
    # 2 torsos -> 2 subjects (NOT 6 polygons!)
    assert parts_ev.mean_detections_per_frame == pytest.approx(2.0)
    assert parts_ev.subject_count_match_rate == pytest.approx(1.0)
    assert parts_ev.body_part_completeness == pytest.approx(3.0 / 5.0, abs=0.01)
    assert parts_ev.per_part_coverage["snout"] == 0.0
    assert parts_ev.per_part_coverage["torso"] == 1.0

    parts_adj = suggest_next_iteration(
        current_config=SimDatasetConfig(
            species="mouse", task="yolo_seg", export_level="semantic_parts"
        ),
        evaluation=parts_ev,
        profile=profile,
    )
    assert any(
        "Partial anatomical body-part recovery" in d for d in parts_adj.diagnosis
    )


class _MultiModelFakeColab:
    def __init__(self) -> None:
        self.train_requests: list[Any] = []
        self.predict_requests: list[Any] = []

    def run_train(self, req: Any, **kwargs: Any) -> ColabJobRecord:
        self.train_requests.append(req)
        out_dir = Path(req.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if req.model == "keypoint_rcnn":
            ckpt = out_dir / "model_final.pth"
        elif req.model == "dino_kpseg":
            ckpt = out_dir / "best.pt"
        else:
            (out_dir / "weights").mkdir(parents=True, exist_ok=True)
            ckpt = out_dir / "weights" / "best.pt"
            (out_dir / "results.csv").write_text(
                "epoch,train/box_loss,metrics/mAP50(B),metrics/mAP50(P),val/box_loss\n"
                "1,1.2,0.72,0.84,0.9\n",
                encoding="utf-8",
            )
        ckpt.write_bytes(b"fake-ckpt")
        return ColabJobRecord(
            job_id=f"train_{req.model}",
            kind="train",
            model=req.model,
            backend="cli",
            accelerator=req.accelerator,
            status="completed",
            session_name=req.session_name or "s1",
            local_output_dir=str(out_dir),
        )

    def run_predict(self, req: Any, **kwargs: Any) -> ColabJobRecord:
        self.predict_requests.append(req)
        out_dir = Path(req.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "frame_0000.json").write_text(
            json.dumps(
                {
                    "version": "5.0.1",
                    "flags": {},
                    "shapes": [
                        {
                            "label": "nose",
                            "display_label": "nose",
                            "group_id": 1,
                            "shape_type": "point",
                            "points": [[120.0, 110.0]],
                            "score": 0.88,
                            "flags": {},
                        }
                    ],
                    "imagePath": "frame_0000.png",
                    "imageData": None,
                    "imageHeight": 240,
                    "imageWidth": 320,
                }
            ),
            encoding="utf-8",
        )
        return ColabJobRecord(
            job_id=f"pred_{req.model}",
            kind="predict",
            model=req.model,
            backend="cli",
            accelerator=req.accelerator,
            status="completed",
            session_name=req.session_name or "s1",
            local_output_dir=str(out_dir),
        )

    def stop_session(self, session: str, *, backend: str = "auto") -> None:
        return None


def test_multi_model_pose_training_routing_and_cli_tool_and_gui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    import annolid.sim2real.generators as gen_mod

    monkeypatch.setattr(gen_mod.importlib.util, "find_spec", lambda _name: None)

    vid = _write_mouse_video(
        tmp_path / "mouse_recording.mp4", n_frames=12, n_subjects=2
    )
    fake_colab = _MultiModelFakeColab()
    proj = tmp_path / "pose_models_proj"
    svc = Sim2RealWorkflowService(proj, colab_service=fake_colab)

    profile, sim_cfg = svc.sample_and_analyze_videos(
        [vid],
        species_hint="mouse",
        task="yolo_pose",
        pose_schema="mouse13",
        samples_per_video=6,
        frames_per_scenario=4,
    )
    assert profile.sampled_frames == 6
    sim_cfg.allow_fallback = True
    svc.update_sim_config(sim_cfg)

    # 1. YOLO-Pose: passes --save-pose-bbox and reports val_pose_map50
    rec_yolo = svc.run_iteration(
        sim_config=sim_cfg, model="yolo", train_backend="colab", epochs=5
    )
    assert rec_yolo.status == "completed"
    assert "--save-pose-bbox" in fake_colab.predict_requests[-1].extra_args
    assert rec_yolo.evaluation["val_pose_map50"] == pytest.approx(0.84)
    md_report = Path(svc.load_state().report_paths["markdown"]).read_text(
        encoding="utf-8"
    )
    assert "0.840" in md_report
    assert "Pose landmarks" in md_report

    # 2. Keypoint R-CNN: passes coco_keypoints directory & model='keypoint_rcnn'
    rec_kr = svc.run_iteration(
        sim_config=sim_cfg, model="keypoint_rcnn", train_backend="colab", epochs=5
    )
    assert rec_kr.status == "completed"
    kr_req = fake_colab.train_requests[-1]
    assert kr_req.model == "keypoint_rcnn"
    assert Path(kr_req.dataset_path).name == "coco_keypoints"
    assert kr_req.max_iterations == 100
    assert fake_colab.predict_requests[-1].model == "keypoint_rcnn"

    # 3. DINOv3 KPSEG: passes YOLO data.yaml with data_format='yolo'
    rec_dino = svc.run_iteration(
        sim_config=sim_cfg, model="dino_kpseg", train_backend="colab", epochs=5
    )
    assert rec_dino.status == "completed"
    dino_req = fake_colab.train_requests[-1]
    assert dino_req.model == "dino_kpseg"
    assert dino_req.data_format == "yolo"
    assert Path(dino_req.dataset_path).name == "data.yaml"

    # 4. CLI `sample` subcommand + Agent tool `sample` & `generate`
    cli_proj = tmp_path / "cli_sample_proj"
    assert (
        sim2real_cli_main(
            [
                "--json",
                "sample",
                "--video",
                str(vid),
                "--project",
                str(cli_proj),
                "--species",
                "mouse",
                "--task",
                "yolo_seg",
                "--export-level",
                "hierarchical_parts",
                "--sampling-strategy",
                "diverse",
                "--samples-per-video",
                "6",
                "--frames-per-scenario",
                "4",
            ]
        )
        == 0
    )
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["sim_config"]["export_level"] == "hierarchical_parts"
    assert cli_out["profile"]["sampling_strategy"] == "diverse"

    tool = Sim2RealTool(allowed_dir=tmp_path)
    tool_res = json.loads(
        asyncio.run(
            tool.execute(
                action="generate",
                project_dir=str(cli_proj),
                export_level="fine_parts",
                mouse_subject_count=1,
                frames_per_scenario=4,
                allow_fallback=True,
            )
        )
    )
    assert tool_res["class_names"] == list(MOUSE_FINE_PART_NAMES)

    # 5. GUI Studio new controls & val_pose_map50 table sync
    from qtpy import QtWidgets

    from annolid.gui.widgets.sim2real_dialog import Sim2RealStudioDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    dlg = Sim2RealStudioDialog(project_dir=proj)
    try:
        assert dlg.sampling_strategy_combo.currentData() == "diverse"
        assert dlg.sim_pose_schema_combo.findData("calms7") >= 0
        assert dlg.sim_level_combo.findData("fine_parts") >= 0
        assert dlg.sim_level_combo.findData("hierarchical_parts") >= 0
        assert dlg.train_model_combo.findData("dino_kpseg") >= 0
        assert dlg.train_model_combo.findData("keypoint_rcnn") >= 0
        assert dlg.iter_table.item(0, 4).text() == "0.840"
        assert "Pose Landmarks:" in dlg.advisor_text.toPlainText()

        dlg.sim_level_combo.setCurrentIndex(dlg.sim_level_combo.findData("fine_parts"))
        dlg.sim_pose_schema_combo.setCurrentIndex(
            dlg.sim_pose_schema_combo.findData("calms7")
        )
        dlg.mouse_count_spin.setValue(3)
        dlg.mouse_body_scale_spin.setValue(1.15)
        dlg.export_coco_chk.setChecked(True)
        ui_cfg = dlg.build_sim_config_from_ui()
        assert ui_cfg.export_level == "fine_parts"
        assert ui_cfg.pose_schema == "calms7"
        assert ui_cfg.mouse_subject_count == 3
        assert ui_cfg.mouse_body_scale == pytest.approx(1.15)
        assert ui_cfg.export_coco is True
    finally:
        dlg.close()
        dlg.deleteLater()
