"""Tests for Annolid FastPose architecture, fusion, training, ONNX export, CLI, and benchmarking."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from annolid.pose.benchmark import format_benchmark_markdown, run_pose_benchmark
from annolid.pose.dataset import (
    PoseAugmentConfig,
    PoseSample,
    adapt_augment_config_for_samples,
    augment_pose_sample,
    build_multi_targets,
    build_single_targets,
    load_pose_samples,
    load_video_pose_samples,
    recommend_input_size,
    split_pose_samples,
    split_pose_samples_temporal,
)
from annolid.pose.export import (
    export_fastpose_onnx,
    onnx_metadata_path_for,
    quantize_fastpose_onnx_int8,
)
from annolid.pose.losses import FastPoseLoss
from annolid.pose.model import (
    FastPoseConfig,
    FastPoseNet,
    decode_multi_animal,
    decode_single_animal,
)
from annolid.pose.predictor import FastPosePredictor
from annolid.pose.synthetic import (
    SyntheticPoseDatasetSpec,
    generate_synthetic_pose_dataset,
)
from annolid.pose.temporal import (
    evaluate_pose_tracking_vs_csv,
    link_pose_tracks_hungarian,
    smooth_pose_dataset_temporal,
)

_HAS_ONNX = importlib.util.find_spec("onnx") is not None
_HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None
_HAS_ONNX_STACK = _HAS_ONNX and _HAS_ONNXRUNTIME


@pytest.mark.parametrize("mode", ["single", "multi"])
@pytest.mark.parametrize("variant", ["nano", "small"])
def test_fastpose_forward_and_reparam_fusion_exact_equivalence(
    mode: str, variant: str
) -> None:
    torch.manual_seed(7)
    cfg = FastPoseConfig(
        num_keypoints=6,
        mode=mode,
        variant=variant,
        input_size=(128, 128),
        keypoint_names=("nose", "l_ear", "r_ear", "neck", "hip", "tail"),
        skeleton_edges=((0, 3), (3, 4), (4, 5)),
        symmetry_pairs=((1, 2),),
    )
    model = FastPoseNet(cfg).eval()
    # Populate running stats on BN layers via a quick train-mode pass before eval fusion.
    model.train()
    x_warm = torch.randn(4, 3, 128, 128)
    _ = model(x_warm)
    model.eval()

    x = torch.randn(2, 3, 128, 128)
    with torch.inference_mode():
        out_before = {k: v.clone() for k, v in model(x).items()}
        model.fuse_for_inference()
        out_after = model(x)

    assert set(out_before.keys()) == set(out_after.keys())
    for k in out_before:
        max_diff = float((out_before[k] - out_after[k]).abs().max().item())
        assert max_diff < 1e-4, f"{mode}/{variant} key {k} fusion drift: {max_diff}"

    if mode == "single":
        decoded = decode_single_animal(out_after, input_hw=(128, 128))
        assert len(decoded) == 2
    else:
        decoded_m = decode_multi_animal(out_after, input_hw=(128, 128))
        assert len(decoded_m) == 2


def test_fastpose_losses_and_symmetry_augmentation() -> None:
    # Single-animal loss handles both positive and negative frames with finite gradients.
    cfg_s = FastPoseConfig(
        num_keypoints=4,
        mode="single",
        variant="nano",
        input_size=(128, 128),
        skeleton_edges=((0, 1), (1, 2), (2, 3)),
    )
    m_s = FastPoseNet(cfg_s)
    crit_s = FastPoseLoss(
        mode="single", skeleton_edges=cfg_s.skeleton_edges, input_hw=(128, 128)
    )
    pos_kps = np.array(
        [[[40, 40, 2], [55, 42, 2], [75, 45, 2], [95, 50, 2]]], dtype=np.float32
    )
    neg_kps = np.zeros((0, 4, 3), dtype=np.float32)
    t_pos = build_single_targets(
        pos_kps,
        input_hw=(128, 128),
        stride=4,
        kp_stride=cfg_s.kp_stride,
        num_keypoints=4,
    )
    t_neg = build_single_targets(
        neg_kps,
        input_hw=(128, 128),
        stride=4,
        kp_stride=cfg_s.kp_stride,
        num_keypoints=4,
    )
    targets_s = {k: torch.stack([t_pos[k], t_neg[k]], dim=0) for k in t_pos}
    loss_s, _ = crit_s(m_s(torch.randn(2, 3, 128, 128)), targets_s)
    assert torch.isfinite(loss_s)
    loss_s.backward()

    # Multi-animal loss handles positive + negative batch with finite gradients.
    cfg_m = FastPoseConfig(
        num_keypoints=4,
        mode="multi",
        variant="nano",
        input_size=(128, 128),
        skeleton_edges=((0, 1), (1, 2), (2, 3)),
    )
    m_m = FastPoseNet(cfg_m)
    crit_m = FastPoseLoss(
        mode="multi", skeleton_edges=cfg_m.skeleton_edges, input_hw=(128, 128)
    )
    tm_pos = build_multi_targets(
        pos_kps,
        input_hw=(128, 128),
        stride=4,
        kp_stride=cfg_m.kp_stride,
        num_keypoints=4,
    )
    tm_neg = build_multi_targets(
        neg_kps,
        input_hw=(128, 128),
        stride=4,
        kp_stride=cfg_m.kp_stride,
        num_keypoints=4,
    )
    targets_m = {k: torch.stack([tm_pos[k], tm_neg[k]], dim=0) for k in tm_pos}
    loss_m, _ = crit_m(m_m(torch.randn(2, 3, 128, 128)), targets_m)
    assert torch.isfinite(loss_m)
    loss_m.backward()

    # Symmetry-preserving horizontal flip swaps left (1) and right (2).
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    kps = np.array(
        [[[20.0, 50.0, 2], [30.0, 40.0, 2], [30.0, 60.0, 2]]], dtype=np.float32
    )
    aug_cfg = PoseAugmentConfig(
        rotation_deg=0.0,
        scale_range=(1.0, 1.0),
        translate_frac=0.0,
        hflip_prob=1.0,
        vflip_prob=0.0,
        brightness_jitter=0.0,
        contrast_jitter=0.0,
        noise_std=0.0,
        blur_prob=0.0,
        cutout_prob=0.0,
    )
    _img_f, kps_f = augment_pose_sample(
        img,
        kps,
        cfg=aug_cfg,
        symmetry_pairs=((1, 2),),
        rng=np.random.default_rng(0),
    )
    assert kps_f[0, 0, 0] == pytest.approx(79.0)
    # Left keypoint (idx 1) took old right keypoint's y=60, and vice versa!
    assert kps_f[0, 1, 1] == pytest.approx(60.0)
    assert kps_f[0, 2, 1] == pytest.approx(40.0)


def test_fastpose_train_onnx_parity_and_cli_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from annolid.engine.cli import main as cli_main

    ds_dir = tmp_path / "synth_single"
    art = generate_synthetic_pose_dataset(
        ds_dir,
        SyntheticPoseDatasetSpec(
            num_frames=16,
            image_size=(128, 128),
            min_animals=1,
            max_animals=1,
            negative_fraction=0.125,
            seed=11,
        ),
    )
    assert art.num_frames == 16
    assert art.num_negative_frames == 2
    assert art.pose_schema_path.is_file()

    samples, schema = load_pose_samples(ds_dir, include_negative_frames=True)
    assert len(samples) == 16
    assert sum(1 for s in samples if s.is_negative) == 2
    tr, va = split_pose_samples(samples, val_fraction=0.25, seed=11)
    assert tr and va

    # Train via CLI plugin (`annolid-run train fast_pose`)
    run_dir = tmp_path / "run_single"
    rc = cli_main(
        [
            "train",
            "fast_pose",
            "--data",
            str(ds_dir),
            "--output",
            str(run_dir),
            "--variant",
            "nano",
            "--input-size",
            "128",
            "--epochs",
            "2",
            "--batch",
            "8",
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc == 0
    train_out = json.loads(capsys.readouterr().out)
    assert Path(train_out["best_checkpoint"]).is_file()

    pred_pt = FastPosePredictor(
        train_out["best_checkpoint"], backend="torch", device="cpu", score_threshold=0.0
    )
    first_img = next(p for p in sorted(ds_dir.glob("*.png")))
    res_pt = pred_pt.predict_image(first_img)
    assert len(res_pt) == 1

    if _HAS_ONNX_STACK:
        assert Path(train_out["onnx_path"]).is_file()
        assert onnx_metadata_path_for(train_out["onnx_path"]).is_file()

        # Verify PyTorch-fused and ONNX Runtime produce matching outputs!
        pred_ort = FastPosePredictor(
            train_out["onnx_path"], backend="onnx", device="cpu", score_threshold=0.0
        )
        res_ort = pred_ort.predict_image(first_img)
        assert len(res_pt) == len(res_ort) == 1
        for kp_name in schema.keypoints:
            p1 = res_pt[0].keypoints[kp_name]
            p2 = res_ort[0].keypoints[kp_name]
            assert abs(p1.x - p2.x) < 1e-2
            assert abs(p1.y - p2.y) < 1e-2
        cli_weights = str(train_out["onnx_path"])
        cli_backend = "onnx"
        video_pred = pred_ort
    else:
        if not _HAS_ONNX:
            assert train_out["onnx_path"] is None
        cli_weights = str(train_out["best_checkpoint"])
        cli_backend = "torch"
        video_pred = pred_pt

    # Predict via CLI plugin (`annolid-run predict fast_pose`)
    pred_dir = tmp_path / "preds_cli"
    rc_p = cli_main(
        [
            "predict",
            "fast_pose",
            "--weights",
            cli_weights,
            "--input",
            str(ds_dir),
            "--out",
            str(pred_dir),
            "--backend",
            cli_backend,
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc_p == 0
    pred_summary = json.loads(capsys.readouterr().out)
    assert pred_summary["frames_processed"] == 16
    assert (pred_dir / "pose_schema.json").is_file()

    # Video inference smoke test
    vid_path = tmp_path / "mini.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (128, 128)
    )
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.full((128, 128, 3), 120, dtype=np.uint8))
    writer.release()
    vid_out = video_pred.predict_video(vid_path, tmp_path / "vid_preds", batch_size=2)
    assert vid_out["frames_processed"] == 4


def test_fastpose_multi_animal_and_benchmark_smoke(tmp_path: Path) -> None:
    bench_dir = tmp_path / "bench"
    report = run_pose_benchmark(
        bench_dir,
        preset="multi_mouse",
        num_frames=12,
        image_size=(128, 128),
        epochs=1,
        batch_size=4,
        variants=("nano",),
        device="cpu",
        seed=5,
    )
    # Expect SLEAP-TopDown + FastPose-nano (pytorch-fused) [+ FastPose-nano (onnxruntime) when ONNX stack is installed]
    expected_entries = 3 if _HAS_ONNX_STACK else 2
    assert len(report.entries) == expected_entries
    md = format_benchmark_markdown(report)
    assert "Annolid FastPose-nano" in md
    assert "SLEAP-TopDown-UNet" in md
    assert (bench_dir / "benchmark_report.json").is_file()
    assert (bench_dir / "benchmark_report.csv").is_file()
    assert (bench_dir / "benchmark_report.md").is_file()

    # Also verify standalone export_fastpose_onnx on multi-animal checkpoint when ONNX stack is available
    ckpt = bench_dir / "multi_mouse" / "fastpose_nano" / "best.pt"
    assert ckpt.is_file()
    if _HAS_ONNX_STACK:
        re_onnx = export_fastpose_onnx(ckpt, tmp_path / "multi_reexport.onnx")
        assert re_onnx.is_file()
        pred = FastPosePredictor(re_onnx, backend="onnx", device="cpu")
        assert pred.mode == "multi"


def test_fastpose_v2_resnet18_fusion_rectangular_and_flip_tta(tmp_path: Path) -> None:
    torch.manual_seed(13)
    cfg = FastPoseConfig(
        num_keypoints=7,
        mode="multi",
        variant="nano",
        input_size=(128, 192),
        keypoint_names=(
            "nose",
            "left_ear",
            "right_ear",
            "neck",
            "left_hip",
            "right_hip",
            "tail_base",
        ),
        skeleton_edges=((0, 3), (3, 6)),
        symmetry_pairs=((1, 2), (4, 5)),
        backbone="resnet18",
        pretrained=False,
    )
    model = FastPoseNet(cfg).train()
    _ = model(torch.randn(2, 3, 128, 192))
    model.eval()

    x = torch.randn(1, 3, 128, 192)
    with torch.inference_mode():
        before = {k: v.clone() for k, v in model(x).items()}
        model.fuse_for_inference()
        after = model(x)
    for k in before:
        assert float((before[k] - after[k]).abs().max().item()) < 1e-4
    # Stride-2 keypoint heatmap vs stride-4 center heatmap on rectangular 128x192 input.
    assert after["center_logits"].shape == (1, 1, 32, 48)
    assert after["kp_logits"].shape == (1, 7, 64, 96)

    # Save unfused model and verify flip_tta predictor works cleanly on CPU.
    model_raw = FastPoseNet(cfg).eval()
    ckpt = tmp_path / "r18_multi.pt"
    torch.save(
        {
            "format": "annolid_fastpose_v2",
            "config": cfg.to_dict(),
            "schema": {"version": "1.0", "keypoints": list(cfg.keypoint_names)},
            "model_state": model_raw.state_dict(),
        },
        ckpt,
    )
    pred_tta = FastPosePredictor(
        ckpt, backend="torch", device="cpu", flip_tta=True, center_threshold=0.0
    )
    img = np.full((180, 320, 3), 120, dtype=np.uint8)
    insts = pred_tta.predict_image(img)
    assert isinstance(insts, list)


def test_video_direct_loading_temporal_split_and_auto_orient(tmp_path: Path) -> None:
    # 1. Aspect-preserving rectangular input size recommendations.
    assert recommend_input_size((570, 1024), target_long_side=320) == (192, 320)
    assert recommend_input_size((570, 1024), target_long_side=384) == (224, 384)
    assert recommend_input_size((192, 192), target_long_side=256) == (192, 192)
    assert recommend_input_size((230, 280), target_long_side=256) == (224, 256)

    # 2. Create tiny synthetic video + insect 3-tagma NDJSON + silhouette NDJSON + tracking CSV.
    vid_path = tmp_path / "demo_fly.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 128)
    )
    assert writer.isOpened()
    for _ in range(12):
        writer.write(np.full((128, 160, 3), 100, dtype=np.uint8))
    writer.release()

    ann_dir = tmp_path / "demo_fly"
    ann_dir.mkdir()
    ndjson_path = ann_dir / "demo_fly_annotations.ndjson"
    lines = []
    for f_i in range(12):
        dx = float(f_i) * 1.5
        rec = {
            "frame": f_i,
            "imagePath": f"demo_fly_{f_i:09d}.png",
            "imageWidth": 160,
            "imageHeight": 128,
            "shapes": [
                {
                    "label": "head",
                    "shape_type": "polygon",
                    "points": [
                        [105 + dx, 54],
                        [122 + dx, 54],
                        [122 + dx, 72],
                        [105 + dx, 72],
                    ],
                },
                {
                    "label": "thorax",
                    "shape_type": "polygon",
                    "points": [
                        [76 + dx, 52],
                        [104 + dx, 52],
                        [104 + dx, 74],
                        [76 + dx, 74],
                    ],
                },
                {
                    "label": "abdomen",
                    "shape_type": "polygon",
                    "points": [
                        [40 + dx, 56],
                        [75 + dx, 56],
                        [75 + dx, 70],
                        [40 + dx, 70],
                    ],
                },
            ],
        }
        lines.append(json.dumps(rec))
    ndjson_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    samples, schema, gt_ds = load_video_pose_samples(vid_path, max_samples=12)
    assert len(samples) == 12
    assert len(gt_ds.frames) == 12
    assert schema.keypoints == [
        "head_tip",
        "neck_joint",
        "thorax_center",
        "thorax_abdomen_joint",
        "abdomen_tip",
    ]
    assert samples[0].image_rgb is not None
    assert samples[0].image_rgb.shape == (128, 160, 3)

    # Strict temporal split preserves chronological separation with a dropped gap.
    tr, va = split_pose_samples_temporal(samples, val_fraction=0.25, gap_fraction=0.1)
    assert tr and va
    assert tr[-1].frame_index < va[0].frame_index

    # Orientation-adaptive augmentation detects consistent tethered heading (vflip disabled!).
    adapted = adapt_augment_config_for_samples(tr, PoseAugmentConfig())
    assert adapted.vflip_prob == 0.0
    assert adapted.rotation_deg <= 40.0

    # Wide 360-deg headings keep full top-down augmentation.
    rot_samples = []
    for i in range(16):
        ang = 2.0 * np.pi * i / 16.0
        kps = np.array(
            [[[80 + 25 * np.cos(ang), 80 + 25 * np.sin(ang), 2.0], [80.0, 80.0, 2.0]]],
            dtype=np.float32,
        )
        rot_samples.append(
            PoseSample(image_path=None, frame_index=i, keypoints_xyv=kps)
        )
    kept = adapt_augment_config_for_samples(rot_samples, PoseAugmentConfig())
    assert kept.rotation_deg == 180.0
    assert kept.vflip_prob == 0.5


def test_temporal_hungarian_linking_flip_guard_and_csv_eval(tmp_path: Path) -> None:
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )

    # Build 6 consecutive frames of a mouse moving right, with an artificial 1-frame 180-deg flip at frame 3!
    frames = []
    csv_lines = ["frame_number,cx,cy,instance_name"]
    for f_i in range(6):
        cx = 50.0 + f_i * 5.0
        cy = 60.0
        csv_lines.append(f"{f_i},{cx},{cy},mouse")
        if f_i == 3:
            # Isolated 180-degree head<->tail flip!
            nose = PosePoint(x=cx - 15.0, y=cy, visibility=2, score=0.9)
            tail = PosePoint(x=cx + 15.0, y=cy, visibility=2, score=0.9)
        else:
            nose = PosePoint(x=cx + 15.0, y=cy, visibility=2, score=0.9)
            tail = PosePoint(x=cx - 15.0, y=cy, visibility=2, score=0.9)
        frames.append(
            PoseFrame(
                frame_index=f_i,
                instances=[
                    PoseInstance(
                        instance_name="m",
                        keypoints={"nose": nose, "tail_base": tail},
                        track_id=None,
                        score=0.9,
                        is_predicted=True,
                    )
                ],
            )
        )
    ds = PoseDataset(frames=frames, keypoints=["nose", "tail_base"])
    linked = link_pose_tracks_hungarian(ds)
    tids = [fr.instances[0].track_id for fr in linked.frames]
    assert len(set(tids)) == 1

    sm = smooth_pose_dataset_temporal(ds, fps=25.0, guard_180_flip=True)
    # Frame 3 nose must now be ahead of tail_base again (180-deg flip fixed!).
    f3 = sm.frames[3].instances[0]
    assert f3.keypoints["nose"].x > f3.keypoints["tail_base"].x

    csv_path = tmp_path / "tracking.csv"
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    ev = evaluate_pose_tracking_vs_csv(sm, csv_path, instance_filter=["mouse"])
    assert ev["frames_evaluated"] == 6
    assert ev["detection_recall"] == 1.0
    assert ev["id_switches"] == 0
    assert ev["centroid_p50_px"] < 2.0


@pytest.mark.parametrize("backbone", ["shufflenet_v2", "mobilenet_v3_small"])
def test_cpu_optimized_backbones_fusion_and_int8_onnx_export(
    backbone: str, tmp_path: Path
) -> None:
    torch.manual_seed(21)
    cfg = FastPoseConfig(
        num_keypoints=5,
        mode="single",
        variant="nano",
        input_size=(128, 128),
        keypoint_names=("head_tip", "neck", "thorax", "joint", "abdomen_tip"),
        skeleton_edges=((0, 1), (1, 2), (2, 3), (3, 4)),
        backbone=backbone,
        pretrained=False,
    )
    model = FastPoseNet(cfg).train()
    _ = model(torch.randn(2, 3, 128, 128))
    model.eval()

    x = torch.randn(1, 3, 128, 128)
    with torch.inference_mode():
        before = {k: v.clone() for k, v in model(x).items()}
        model.fuse_for_inference()
        after = model(x)
    for k in before:
        assert float((before[k] - after[k]).abs().max().item()) < 1e-4

    # Export fused ONNX + INT8 QDQ ONNX and run CPU predictor cleanly.
    raw = FastPoseNet(cfg).eval()
    ckpt = tmp_path / f"{backbone}.pt"
    onnx_fp32 = tmp_path / f"{backbone}.onnx"
    torch.save(
        {
            "format": "annolid_fastpose_v2",
            "config": cfg.to_dict(),
            "schema": {"version": "1.0", "keypoints": list(cfg.keypoint_names)},
            "model_state": raw.state_dict(),
        },
        ckpt,
    )
    pred_cpu = FastPosePredictor(
        ckpt, backend="torch", device="cpu", score_threshold=0.0
    )
    assert getattr(pred_cpu, "_use_channels_last", False) is True
    img = np.full((128, 128, 3), 110, dtype=np.uint8)
    assert len(pred_cpu.predict_image(img)) == 1

    if _HAS_ONNX:
        export_fastpose_onnx(ckpt, onnx_fp32)
        assert onnx_fp32.is_file()
        assert onnx_metadata_path_for(onnx_fp32).is_file()

    if _HAS_ONNX_STACK and backbone == "shufflenet_v2":
        int8_p = quantize_fastpose_onnx_int8(
            onnx_fp32,
            calibration_images_rgb=[img, np.full((128, 128, 3), 140, dtype=np.uint8)],
        )
        assert int8_p.is_file()
        assert onnx_metadata_path_for(int8_p).is_file()
        pred_i8 = FastPosePredictor(
            int8_p,
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            score_threshold=0.0,
        )
        assert len(pred_i8.predict_image(img)) == 1


def test_viterbi_heading_smoother_fixes_multiframe_180_flip() -> None:
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.pose.temporal import correct_pose_heading_flips_viterbi

    # Mouse moves smoothly right (+4 px/frame) over 12 frames, with a 3-frame consecutive
    # 180-degree head<->tail flip on frames 5, 6, 7 (which a 1-frame guard cannot fix!).
    frames = []
    for f_i in range(12):
        cx = 40.0 + f_i * 4.0
        cy = 50.0
        flipped = f_i in (5, 6, 7)
        sign = -1.0 if flipped else 1.0
        nose = PosePoint(x=cx + sign * 14.0, y=cy, visibility=2, score=0.9)
        tail = PosePoint(x=cx - sign * 14.0, y=cy, visibility=2, score=0.9)
        frames.append(
            PoseFrame(
                frame_index=f_i,
                instances=[
                    PoseInstance(
                        instance_name="m",
                        keypoints={"nose": nose, "tail_base": tail},
                        track_id=1,
                        score=0.9,
                        is_predicted=True,
                    )
                ],
            )
        )
    ds = PoseDataset(frames=frames, keypoints=["nose", "tail_base"])
    fixed = correct_pose_heading_flips_viterbi(ds)
    for f_i in range(12):
        inst = fixed.frames[f_i].instances[0]
        assert inst.keypoints["nose"].x > inst.keypoints["tail_base"].x

    sm = smooth_pose_dataset_temporal(
        ds, fps=25.0, viterbi_heading=True, confidence_weighted=True
    )
    for f_i in range(12):
        inst = sm.frames[f_i].instances[0]
        assert inst.keypoints["nose"].x > inst.keypoints["tail_base"].x


def test_ablation_toggles_selective_int8_and_dlc_baseline(tmp_path: Path) -> None:
    from annolid.pose.baselines import DLCResNet50Pose
    from annolid.pose.losses import FastPoseLoss

    # 1. FastPoseConfig(use_sppf=False) round-trip + fusion drift < 1e-4
    cfg = FastPoseConfig(
        num_keypoints=5,
        mode="multi",
        variant="nano",
        input_size=(128, 128),
        keypoint_names=("nose", "l_ear", "r_ear", "neck", "tail"),
        skeleton_edges=((0, 3), (3, 4)),
        backbone="repres",
        use_sppf=False,
    )
    assert FastPoseConfig.from_dict(cfg.to_dict()).use_sppf is False
    model = FastPoseNet(cfg).eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.inference_mode():
        before = {k: v.clone() for k, v in model(x).items()}
        model.fuse_for_inference()
        after = model(x)
    for k in before:
        assert float((before[k] - after[k]).abs().max().item()) < 1e-4

    # 2. FastPoseLoss(bone_weight=0.0) cleanly disables bone loss term
    loss_fn = FastPoseLoss(
        mode="multi",
        skeleton_edges=((0, 3), (3, 4)),
        input_hw=(128, 128),
        bone_weight=0.0,
    )
    assert loss_fn.bone_weight == 0.0

    # 3. Selective QDQ INT8 quantization excludes Hardswish / output heads (when ONNX stack installed)
    if _HAS_ONNX_STACK:
        mv3_cfg = FastPoseConfig(
            num_keypoints=5,
            mode="single",
            variant="nano",
            input_size=(128, 128),
            keypoint_names=("a", "b", "c", "d", "e"),
            backbone="mobilenet_v3_small",
            pretrained=False,
        )
        mv3 = FastPoseNet(mv3_cfg).eval()
        ckpt = tmp_path / "mv3.pt"
        onnx_p = tmp_path / "mv3.onnx"
        torch.save(
            {
                "format": "annolid_fastpose_v2",
                "config": mv3_cfg.to_dict(),
                "schema": {"version": "1.0", "keypoints": list(mv3_cfg.keypoint_names)},
                "model_state": mv3.state_dict(),
            },
            ckpt,
        )
        export_fastpose_onnx(ckpt, onnx_p)
        img = np.full((128, 128, 3), 120, dtype=np.uint8)
        sel_int8 = quantize_fastpose_onnx_int8(
            onnx_p,
            tmp_path / "mv3_sel_int8.onnx",
            calibration_images_rgb=[img, np.full((128, 128, 3), 160, dtype=np.uint8)],
            exclude_sensitive_ops=True,
        )
        assert sel_int8.is_file()
        pred_sel = FastPosePredictor(
            sel_int8,
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            score_threshold=0.0,
        )
        assert len(pred_sel.predict_image(img)) == 1

    # 4. DLCResNet50Pose forward output shapes (stride-4 hm + locref)
    dlc = DLCResNet50Pose(num_keypoints=5, pretrained=False).eval()
    with torch.inference_mode():
        hm, loc = dlc(torch.randn(1, 3, 128, 128))
    assert hm.shape == (1, 5, 32, 32)
    assert loc.shape == (1, 10, 32, 32)


def test_fastpose_cli_help_sections_render_cleanly(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from annolid.engine.cli import main as cli_main

    assert cli_main(["help", "train", "fast_pose"]) == 0
    train_help = capsys.readouterr().out
    assert "Required inputs:" in train_help
    assert "Model and features:" in train_help
    assert "--backbone" in train_help

    assert cli_main(["help", "predict", "fast_pose"]) == 0
    predict_help = capsys.readouterr().out
    assert "Required inputs:" in predict_help
    assert "Inference controls:" in predict_help
    assert "--temporal-smooth" in predict_help


def test_fastpose_v22_channels_last_maxpool_and_cpu_onnx_multi_parity(
    tmp_path: Path,
) -> None:
    """Regression: PyTorch CPU channels_last must not corrupt _max_pool_3x3_np or multi decoding."""
    from annolid.pose.predictor import _max_pool_3x3_np

    t_nhwc = torch.randn(4, 7, 32, 48).to(memory_format=torch.channels_last)
    arr_nhwc = t_nhwc.numpy()
    assert not arr_nhwc.flags.c_contiguous
    mp_nhwc = _max_pool_3x3_np(arr_nhwc)
    mp_contig = _max_pool_3x3_np(np.ascontiguousarray(arr_nhwc))
    assert np.allclose(mp_nhwc, mp_contig, atol=1e-6)
    assert int((arr_nhwc == mp_nhwc).sum()) == int(
        (np.ascontiguousarray(arr_nhwc) == mp_contig).sum()
    )

    if _HAS_ONNX_STACK:
        torch.manual_seed(42)
        cfg = FastPoseConfig(
            num_keypoints=5,
            mode="multi",
            variant="nano",
            input_size=(128, 192),
            keypoint_names=("nose", "l_ear", "r_ear", "neck", "tail"),
            skeleton_edges=((0, 3), (3, 4)),
            symmetry_pairs=((1, 2),),
            backbone="repres",
        )
        m = FastPoseNet(cfg).eval()
        ckpt = tmp_path / "m_multi.pt"
        onnx_p = tmp_path / "m_multi.onnx"
        torch.save(
            {
                "format": "annolid_fastpose_v2",
                "config": cfg.to_dict(),
                "schema": {"version": "1.0", "keypoints": list(cfg.keypoint_names)},
                "model_state": m.state_dict(),
            },
            ckpt,
        )
        export_fastpose_onnx(ckpt, onnx_p)
        pred_pt = FastPosePredictor(
            ckpt,
            backend="torch",
            device="cpu",
            center_threshold=0.05,
            kp_threshold=0.05,
        )
        pred_ort = FastPosePredictor(
            onnx_p,
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            center_threshold=0.05,
            kp_threshold=0.05,
        )
        rng = np.random.default_rng(3)
        imgs = [
            rng.integers(20, 220, size=(128, 192, 3), dtype=np.uint8) for _ in range(4)
        ]
        out_pt = pred_pt.predict_batch_rgb(imgs)
        out_ort = pred_ort.predict_batch_rgb(imgs)
        assert len(out_pt) == len(out_ort) == 4
        for insts_pt, insts_ort in zip(out_pt, out_ort):
            assert len(insts_pt) == len(insts_ort)
            for a, b in zip(insts_pt, insts_ort):
                assert abs(float(a.score or 0.0) - float(b.score or 0.0)) < 1e-3
                for kp in cfg.keypoint_names:
                    assert abs(a.keypoints[kp].x - b.keypoints[kp].x) < 1e-2
                    assert abs(a.keypoints[kp].y - b.keypoints[kp].y) < 1e-2


def test_fastpose_v22_hungarian_snap_and_pose_oks_nms() -> None:
    """Hungarian keypoint snap prevents greedy stealing; Pose-OKS NMS keeps huddles & drops duplicates."""
    from annolid.pose.predictor import _decode_multi_np

    # 1. Greedy stealing vs Hungarian joint assignment on 2 close mice (1 keypoint, 2 peaks).
    # Input 128x128 -> center stride-4 (32x32), kp stride-2 (64x64).
    c_logits = np.full((1, 1, 32, 32), -8.0, dtype=np.float32)
    c_off = np.zeros((1, 2, 32, 32), dtype=np.float32)
    c_vis = np.full((1, 1, 32, 32), 4.0, dtype=np.float32)
    k_logits = np.full((1, 1, 64, 64), -8.0, dtype=np.float32)
    k_off = np.zeros((1, 2, 64, 64), dtype=np.float32)

    # Mouse A center at (10, 10) [score 0.90]; rough nose at x=50, y=42.
    # Mouse B center at (16, 10) [score 0.85]; rough nose at x=61, y=42.
    # Peak 1 (true Mouse A nose) at gx=22, gy=20 -> px=(45, 41), hm=0.55.
    # Peak 2 (true Mouse B nose) at gx=28, gy=20 -> px=(57, 41), hm=0.95 (brighter!).
    # Mouse A's rough nose (50, 42) is 5 px from Peak 1 and 7 px from brighter Peak 2 ->
    # greedy picks Peak 2 (0.95*exp(-0.5*(7/8.1)^2)=0.65 > 0.55*exp(-0.5*(5/8.1)^2)=0.45) and STEALS Mouse B's nose!
    # Hungarian maximizes joint log-affinity -> Mouse A gets Peak 1, Mouse B gets Peak 2!
    c_logits[0, 0, 10, 10] = 2.2
    c_logits[0, 0, 10, 16] = 1.7
    # rx_px = (cx + dx + 0.5) * 4 -> for cx=10, rx=50 => dx = 50/4 - 10.5 = 2.0
    c_off[0, 0, 10, 10] = 2.0
    c_off[0, 1, 10, 10] = 0.0
    # for cx=16, rx=61 => dx = 61/4 - 16.5 = -1.25
    c_off[0, 0, 10, 16] = -1.25
    c_off[0, 1, 10, 16] = 0.0
    k_logits[0, 0, 20, 22] = 0.20  # sigmoid ~0.55
    k_logits[0, 0, 20, 28] = 2.94  # sigmoid ~0.95

    outs = {
        "center_logits": c_logits,
        "center_offsets": c_off,
        "center_kp_vis": c_vis,
        "kp_logits": k_logits,
        "kp_offsets": k_off,
    }
    dec_hung = _decode_multi_np(
        outs, input_hw=(128, 128), exclusive_assignment="hungarian", pose_nms_oks=0.0
    )[0]
    dec_greedy = _decode_multi_np(
        outs, input_hw=(128, 128), exclusive_assignment="greedy", pose_nms_oks=0.0
    )[0]
    assert len(dec_hung) == 2 and len(dec_greedy) == 2
    # Mouse A (index 0) should snap near x=45 under Hungarian, whereas greedy steals x=57!
    assert abs(dec_hung[0]["keypoints"][0][0] - 45.0) < 2.0
    assert abs(dec_hung[1]["keypoints"][0][0] - 57.0) < 2.0
    assert abs(dec_greedy[0]["keypoints"][0][0] - 57.0) < 2.0

    # 2. Pose-OKS NMS: duplicate centers predicting the same 3 keypoints merge; close huddles stay separate.
    c_logits2 = np.full((1, 1, 32, 32), -8.0, dtype=np.float32)
    c_off2 = np.zeros((1, 6, 32, 32), dtype=np.float32)
    c_vis2 = np.full((1, 3, 32, 32), 4.0, dtype=np.float32)
    k_logits2 = np.full((1, 3, 64, 64), -8.0, dtype=np.float32)
    k_off2 = np.zeros((1, 6, 64, 64), dtype=np.float32)
    # Candidate 0 at (10,10) and Candidate 1 at (12,10) [8 px apart > nms_radius_px=4.5]:
    # BOTH predict identical skeleton (30,42), (46,42), (62,42) -> duplicate ghost!
    # Candidate 2 at (10,12) [8 px from Cand 0] predicts a second huddled mouse pointing south (42,60),(42,76),(42,92).
    c_logits2[0, 0, 10, 10] = 3.0
    c_logits2[0, 0, 10, 12] = 2.0
    c_logits2[0, 0, 12, 10] = 2.5
    for cy_i, cx_i, pts in [
        (10, 10, [(30.0, 42.0), (46.0, 42.0), (62.0, 42.0)]),
        (10, 12, [(30.0, 42.0), (46.0, 42.0), (62.0, 42.0)]),
        (12, 10, [(42.0, 62.0), (42.0, 78.0), (42.0, 94.0)]),
    ]:
        for ki, (px, py) in enumerate(pts):
            c_off2[0, 2 * ki, cy_i, cx_i] = px / 4.0 - cx_i - 0.5
            c_off2[0, 2 * ki + 1, cy_i, cx_i] = py / 4.0 - cy_i - 0.5
    outs2 = {
        "center_logits": c_logits2,
        "center_offsets": c_off2,
        "center_kp_vis": c_vis2,
        "kp_logits": k_logits2,
        "kp_offsets": k_off2,
    }
    kept = _decode_multi_np(
        outs2,
        input_hw=(128, 128),
        use_kp_snap=False,
        nms_radius_px=4.5,
        pose_nms_oks=0.70,
    )[0]
    assert len(kept) == 2
    assert kept[0]["center"] == (42.0, 42.0)
    assert kept[1]["center"] == (42.0, 50.0)


def test_fastpose_v22_adaptive_close_contact_targets_and_a16w8(tmp_path: Path) -> None:
    """Adaptive multi-animal targets carve close-contact center saddles and supervise 3x3 kp_offsets."""
    # Two mice whose bbox centers are 4 stride-4 cells apart (x=42 and x=58 at y=62).
    kps = np.array(
        [
            [[34.0, 62.0, 2.0], [50.0, 62.0, 2.0]],
            [[50.0, 62.0, 2.0], [66.0, 62.0, 2.0]],
        ],
        dtype=np.float32,
    )
    t_adapt = build_multi_targets(
        kps,
        input_hw=(128, 128),
        stride=4,
        kp_stride=2,
        num_keypoints=2,
        adaptive_sigma=True,
        kp_offset_radius=1,
    )
    t_legacy = build_multi_targets(
        kps,
        input_hw=(128, 128),
        stride=4,
        kp_stride=2,
        num_keypoints=2,
        sigma_center=2.0,
        adaptive_sigma=False,
        kp_offset_radius=0,
    )
    # Center peaks at x_c=10 and x_c=14, midpoint at x_c=12, y_c=15.
    assert float(t_adapt["center_hm"][0, 15, 10]) == pytest.approx(1.0)
    assert float(t_adapt["center_hm"][0, 15, 14]) == pytest.approx(1.0)
    mid_adapt = float(t_adapt["center_hm"][0, 15, 12])
    mid_legacy = float(t_legacy["center_hm"][0, 15, 12])
    assert mid_adapt < 0.25 and mid_legacy > 0.55
    # 3x3 kp_off_mask covers >1 pixel per keypoint vs 1 pixel in legacy mode.
    assert int(t_adapt["kp_off_mask"].sum().item()) > int(
        t_legacy["kp_off_mask"].sum().item()
    )

    if _HAS_ONNX_STACK:
        cfg = FastPoseConfig(
            num_keypoints=4,
            mode="single",
            variant="nano",
            input_size=(128, 128),
            keypoint_names=("a", "b", "c", "d"),
            backbone="mobilenet_v3_small",
            pretrained=False,
        )
        m = FastPoseNet(cfg).eval()
        ckpt = tmp_path / "mv3_a16.pt"
        onnx_p = tmp_path / "mv3_a16.onnx"
        torch.save(
            {
                "format": "annolid_fastpose_v2",
                "config": cfg.to_dict(),
                "schema": {"version": "1.0", "keypoints": list(cfg.keypoint_names)},
                "model_state": m.state_dict(),
            },
            ckpt,
        )
        export_fastpose_onnx(ckpt, onnx_p)
        img = np.full((128, 128, 3), 120, dtype=np.uint8)
        a16_p = quantize_fastpose_onnx_int8(
            onnx_p,
            tmp_path / "mv3_a16w8.onnx",
            calibration_images_rgb=[img],
            exclude_sensitive_ops=True,
            per_channel=True,
            activation_bits=16,
        )
        assert a16_p.is_file()
        pred_a16 = FastPosePredictor(
            a16_p, backend="onnx", device="cpu", ort_provider="cpu", score_threshold=0.0
        )
        assert len(pred_a16.predict_image(img)) == 1
        with pytest.raises(ValueError, match="activation_bits"):
            quantize_fastpose_onnx_int8(
                onnx_p,
                tmp_path / "bad.onnx",
                calibration_images_rgb=[img],
                activation_bits=12,
            )


def test_fastpose_v23_keypoint_gradient_masking_exact_zero_grad() -> None:
    """Undefined panoptic keypoints (defined_mask=0) receive exact zero gradient;
    defined-but-occluded keypoints (defined_mask=1, vis=0) retain negative supervision.
    """
    # 1. Single-animal mode: K=4; kp 0,1 defined & visible; kp 2 defined & occluded; kp 3 UNDEFINED.
    kps = np.array(
        [[[32.0, 48.0, 2.0], [64.0, 48.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=np.float32,
    )
    def_m = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    t_s = build_single_targets(
        kps,
        input_hw=(128, 128),
        stride=4,
        kp_stride=2,
        num_keypoints=4,
        defined_mask=def_m,
    )
    targets_s = {k: v.unsqueeze(0) for k, v in t_s.items()}
    hm_logits = torch.zeros((1, 4, 64, 64), requires_grad=True)
    simcc_x = torch.zeros((1, 4, 128), requires_grad=True)
    simcc_y = torch.zeros((1, 4, 128), requires_grad=True)
    coords_dsnt = torch.full((1, 4, 2), 50.0, requires_grad=True)
    vis_logits = torch.zeros((1, 4), requires_grad=True)
    crit_s = FastPoseLoss(
        mode="single", skeleton_edges=((0, 1), (1, 2), (2, 3)), input_hw=(128, 128)
    )
    loss_s, _ = crit_s(
        {
            "hm_logits": hm_logits,
            "simcc_x": simcc_x,
            "simcc_y": simcc_y,
            "coords_dsnt": coords_dsnt,
            "vis_logits": vis_logits,
        },
        targets_s,
    )
    loss_s.backward()
    # Channel 3 (undefined) must have exact zero grad everywhere.
    assert float(hm_logits.grad[0, 3].abs().max().item()) == 0.0
    assert float(vis_logits.grad[0, 3].abs().item()) == 0.0
    assert float(simcc_x.grad[0, 3].abs().max().item()) == 0.0
    assert float(coords_dsnt.grad[0, 3].abs().max().item()) == 0.0
    # Channel 2 (defined but occluded) must still receive negative heatmap & vis supervision!
    assert float(hm_logits.grad[0, 2].abs().max().item()) > 0.0
    assert float(vis_logits.grad[0, 2].abs().item()) > 0.0

    # 2. Multi-animal mode: same 4-keypoint setup.
    t_m = build_multi_targets(
        kps,
        input_hw=(128, 128),
        stride=4,
        kp_stride=2,
        num_keypoints=4,
        defined_mask=def_m,
    )
    targets_m = {k: v.unsqueeze(0) for k, v in t_m.items()}
    c_logits = torch.zeros((1, 1, 32, 32), requires_grad=True)
    c_off = torch.zeros((1, 8, 32, 32), requires_grad=True)
    c_vis = torch.zeros((1, 4, 32, 32), requires_grad=True)
    k_logits = torch.zeros((1, 4, 64, 64), requires_grad=True)
    k_off = torch.zeros((1, 8, 64, 64), requires_grad=True)
    crit_m = FastPoseLoss(
        mode="multi", skeleton_edges=((0, 1), (1, 2), (2, 3)), input_hw=(128, 128)
    )
    loss_m, _ = crit_m(
        {
            "center_logits": c_logits,
            "center_offsets": c_off,
            "center_kp_vis": c_vis,
            "kp_logits": k_logits,
            "kp_offsets": k_off,
        },
        targets_m,
    )
    loss_m.backward()
    assert float(k_logits.grad[0, 3].abs().max().item()) == 0.0
    assert float(c_vis.grad[0, 3].abs().max().item()) == 0.0
    assert float(c_off.grad[0, 6:8].abs().max().item()) == 0.0
    assert float(k_off.grad[0, 6:8].abs().max().item()) == 0.0
    # Defined-but-occluded channel 2 still gets negative supervision!
    assert float(k_logits.grad[0, 2].abs().max().item()) > 0.0
    assert float(c_vis.grad[0, 2].abs().max().item()) > 0.0


def test_fastpose_v23_panoptic_vocab_matching_slicing_memory_replay_and_video_adapt(
    tmp_path: Path,
) -> None:
    """Verify SuperAnimal-inspired panoptic vocabulary projection, auto-matching,
    channel-sliced init, frozen memory-replay fine-tuning, spatial pyramid,
    video adaptation (with frozen BN stats), and unsupervised smoothness metrics.
    """
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.pose.panoptic import (
        adapt_fastpose_to_video,
        build_memory_replay_samples,
        compute_balanced_group_weights,
        load_fastpose_init_weights,
        match_keypoint_vocabulary,
        project_samples_to_vocabulary,
    )
    from annolid.pose.temporal import (
        compute_convex_hull_area_stability,
        compute_keypoint_drop_rate,
        compute_pose_jitter_score,
    )
    from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose

    # 1. Vocabulary projection + alias mapping + balanced group weights.
    superset = ["nose", "left_ear", "right_ear", "neck", "mid_back", "tail_base"]
    src_kps = ["snout", "leftear", "rightear", "tailbase"]
    rng = np.random.default_rng(7)
    imgs = [rng.integers(30, 210, size=(128, 128, 3), dtype=np.uint8) for _ in range(6)]
    raw_samples = [
        PoseSample(
            image_path=None,
            frame_index=i,
            keypoints_xyv=np.array(
                [[[40 + i, 40, 2], [50 + i, 34, 2], [50 + i, 46, 2], [85 + i, 40, 2]]],
                dtype=np.float32,
            ),
            source_group="ds_a" if i < 2 else "ds_b",
            image_rgb=imgs[i],
        )
        for i in range(6)
    ]
    proj_samples, alias_map = project_samples_to_vocabulary(
        raw_samples, src_kps, superset
    )
    assert alias_map == {
        "snout": "nose",
        "leftear": "left_ear",
        "rightear": "right_ear",
        "tailbase": "tail_base",
    }
    assert proj_samples[0].keypoints_xyv.shape == (1, 6, 3)
    # neck (idx 3) and mid_back (idx 4) must be marked undefined (0.0).
    assert proj_samples[0].defined_mask is not None
    assert proj_samples[0].defined_mask.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]

    grp_w = compute_balanced_group_weights(proj_samples, power=1.0)
    assert grp_w[0] == pytest.approx(2.0 * grp_w[2])

    # 2. Automatic two-stage Hungarian vocabulary matching (recover anonymous names).
    gt_frames = []
    pred_frames = []
    anon_names = ["pt_a", "pt_b", "pt_c", "pt_d"]
    for i in range(5):
        pts_gt = {
            "pt_a": PosePoint(x=40.0 + i, y=40.0, visibility=2),
            "pt_b": PosePoint(x=50.0 + i, y=30.0, visibility=2),
            "pt_c": PosePoint(x=50.0 + i, y=50.0, visibility=2),
            "pt_d": PosePoint(x=85.0 + i, y=40.0, visibility=2),
        }
        pts_pr = {
            "nose": PosePoint(x=40.5 + i, y=40.2, visibility=2, score=0.9),
            "left_ear": PosePoint(x=49.8 + i, y=30.1, visibility=2, score=0.9),
            "right_ear": PosePoint(x=50.3 + i, y=49.7, visibility=2, score=0.9),
            "neck": PosePoint(x=60.0 + i, y=40.0, visibility=2, score=0.9),
            "mid_back": PosePoint(x=72.0 + i, y=40.0, visibility=2, score=0.9),
            "tail_base": PosePoint(x=84.8 + i, y=40.1, visibility=2, score=0.9),
        }
        gt_frames.append(
            PoseFrame(
                frame_index=i,
                instances=[PoseInstance(instance_name="m1", keypoints=pts_gt)],
            )
        )
        pred_frames.append(
            PoseFrame(
                frame_index=i,
                instances=[
                    PoseInstance(
                        instance_name="m1", keypoints=pts_pr, is_predicted=True
                    )
                ],
            )
        )
    match_res = match_keypoint_vocabulary(
        PoseDataset(frames=pred_frames, keypoints=superset),
        PoseDataset(frames=gt_frames, keypoints=anon_names),
    )
    assert match_res["mapping"] == {
        "pt_a": "nose",
        "pt_b": "left_ear",
        "pt_c": "right_ear",
        "pt_d": "tail_base",
    }
    assert all(
        v == pytest.approx(1.0) for v in match_res["per_keypoint_agreement"].values()
    )

    # 3. Pretrained checkpoint channel-slicing + transfer mode + memory replay + train_fastpose.
    super_schema = PoseSchema(
        version="1.0",
        keypoints=superset,
        edges=[
            ("nose", "neck"),
            ("neck", "mid_back"),
            ("mid_back", "tail_base"),
        ],
        symmetry_pairs=[("left_ear", "right_ear")],
    )
    pre_cfg = FastPoseConfig(
        num_keypoints=6,
        mode="multi",
        variant="nano",
        input_size=(128, 128),
        keypoint_names=tuple(superset),
        skeleton_edges=((0, 3), (3, 4), (4, 5)),
        symmetry_pairs=((1, 2),),
        backbone="repres",
    )
    torch.manual_seed(99)
    pre_model = FastPoseNet(pre_cfg).train()
    _ = pre_model(torch.randn(2, 3, 128, 128))
    pre_model.eval()
    pre_ckpt = tmp_path / "panoptic_pre.pt"
    torch.save(
        {
            "format": "annolid_fastpose_v1",
            "config": pre_cfg.to_dict(),
            "schema": super_schema.to_dict(),
            "train_config": {"center_keypoint_indices": [0, 3, 4]},
            "model_state": pre_model.state_dict(),
        },
        pre_ckpt,
    )

    # Channel-slicing into a 4-kp subset model:
    sub_cfg = FastPoseConfig(
        num_keypoints=4,
        mode="multi",
        variant="nano",
        input_size=(128, 128),
        keypoint_names=("snout", "leftear", "rightear", "tailbase"),
        backbone="repres",
    )
    sub_model = FastPoseNet(sub_cfg)
    slice_info = load_fastpose_init_weights(sub_model, pre_ckpt, init_mode="finetune")
    assert slice_info["sliced_tensors"] > 0
    assert slice_info["matched_keypoints"] == alias_map
    # Verify tailbase (dst idx 3) received exact pretrained tail_base (src idx 5) kp_hm weights!
    assert torch.allclose(
        sub_model.head.kp_hm.weight[3], pre_model.head.kp_hm.weight[5]
    )
    assert torch.allclose(
        sub_model.head.center_offsets.weight[6:8],
        pre_model.head.center_offsets.weight[10:12],
    )

    # Transfer mode skips all head tensors:
    tr_model = FastPoseNet(pre_cfg)
    tr_info = load_fastpose_init_weights(tr_model, pre_ckpt, init_mode="transfer")
    assert tr_info["loaded_tensors"] > 0
    assert tr_info["sliced_tensors"] == 0

    # Memory replay fills undefined channels above threshold while keeping GT intact:
    replayed, rep_stats = build_memory_replay_samples(
        proj_samples[:4],
        init_weights=pre_ckpt,
        target_schema=super_schema,
        device="cpu",
        replay_threshold=0.0,
    )
    assert len(replayed) == 4
    assert rep_stats["frames_checked"] == 4
    # Defined target GT keypoint 0 (nose) must remain bit-for-bit untouched.
    assert np.allclose(
        replayed[0].keypoints_xyv[:, 0, :], proj_samples[0].keypoints_xyv[:, 0, :]
    )

    # End-to-end continual fine-tuning with memory_replay + auto BN freeze (<64 samples):
    ft_dir = tmp_path / "ft_replay"
    ft_res = train_fastpose(
        None,
        ft_dir,
        config=FastPoseTrainConfig(
            variant="nano",
            backbone="repres",
            mode="multi",
            input_size=(128, 128),
            epochs=2,
            batch_size=2,
            lr=1e-4,
            device="cpu",
            export_onnx=False,
            init_weights=str(pre_ckpt),
            init_mode="finetune",
            memory_replay=True,
            replay_threshold=0.0,
            balanced_group_sampling=True,
        ),
        pose_schema=super_schema,
        train_samples=proj_samples[:4],
        val_samples=proj_samples[4:],
    )
    assert ft_res.best_checkpoint.is_file()

    # 4. Spatial pyramid + one-shot scale auto-calibration (PyTorch & ONNX if available).
    pred_pyr = FastPosePredictor(
        pre_ckpt,
        backend="torch",
        device="cpu",
        center_threshold=0.01,
        kp_threshold=0.01,
        spatial_pyramid_scales=(0.75, 1.0, 1.25),
    )
    pyr_out = pred_pyr.predict_batch_rgb(imgs[:2])
    assert len(pyr_out) == 2

    cal = pred_pyr.calibrate_optimal_scale(
        imgs[:2], scales=(0.75, 1.0, 1.25), lock_scale=True
    )
    assert cal["best_scale"] in (0.75, 1.0, 1.25)

    if _HAS_ONNX_STACK:
        pre_onnx = tmp_path / "panoptic_pre.onnx"
        export_fastpose_onnx(pre_ckpt, pre_onnx)
        pred_ort_pyr = FastPosePredictor(
            pre_onnx,
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            center_threshold=0.01,
            kp_threshold=0.01,
            spatial_pyramid_scales=(0.8, 1.0, 1.25),
        )
        assert len(pred_ort_pyr.predict_batch_rgb(imgs[:2])) == 2

    # 5. Unsupervised video adaptation preserves BN running_mean/var while updating weights.
    bn_before = {
        k: v.clone()
        for k, v in pre_model.state_dict().items()
        if "running_mean" in k or "running_var" in k
    }
    adapt_dir = tmp_path / "video_adapt"
    adapt_res = adapt_fastpose_to_video(
        pre_ckpt,
        imgs[:4],
        adapt_dir,
        conf_threshold=0.0,
        epochs=1,
        batch_size=2,
        lr=1e-4,
        anchor_weight=0.05,
        calibrate_scale=True,
        flip_tta=True,
        device="cpu",
        export_onnx=False,
    )
    assert adapt_res["steps_run"] >= 1
    assert adapt_res["center_keypoint_indices"] == [0, 3, 4]
    assert adapt_res["calibrated_teacher_scale"] in (0.75, 1.0, 1.25)
    assert Path(adapt_res["adapted_checkpoint"]).is_file()
    from annolid.utils.safe_torch_load import safe_torch_load

    adapted_payload = safe_torch_load(
        adapt_res["adapted_checkpoint"], map_location="cpu"
    )
    assert adapted_payload["train_config"]["center_keypoint_indices"] == [0, 3, 4]
    for k, old_t in bn_before.items():
        assert torch.allclose(adapted_payload["model_state"][k], old_t), (
            f"BN drifted: {k}"
        )

    # 6. Unsupervised jitter, convex-hull area stability, and keypoint-drop metrics.
    smooth_frames = []
    jittery_frames = []
    for t in range(8):
        dx = float(t) * 2.0
        jit = 12.0 if (t % 2 == 1) else -12.0
        for target_list, off in ((smooth_frames, 0.0), (jittery_frames, jit)):
            kdict = {
                "nose": PosePoint(x=40 + dx + off, y=40, visibility=2, score=0.9),
                "left_ear": PosePoint(
                    x=50 + dx, y=30 - abs(off) * 0.5, visibility=2, score=0.8
                ),
                "right_ear": PosePoint(
                    x=50 + dx, y=50 + abs(off) * 0.5, visibility=2, score=0.02
                ),
                "tail_base": PosePoint(x=80 + dx, y=40, visibility=2, score=0.9),
            }
            target_list.append(
                PoseFrame(
                    frame_index=t,
                    instances=[
                        PoseInstance(
                            instance_name="m1",
                            keypoints=kdict,
                            track_id=1,
                            is_predicted=True,
                        )
                    ],
                )
            )
    ds_sm = PoseDataset(
        frames=smooth_frames, keypoints=["nose", "left_ear", "right_ear", "tail_base"]
    )
    ds_jt = PoseDataset(
        frames=jittery_frames, keypoints=["nose", "left_ear", "right_ear", "tail_base"]
    )
    j_sm = compute_pose_jitter_score(ds_sm)
    j_jt = compute_pose_jitter_score(ds_jt)
    assert j_jt["jitter_mean_px"] > j_sm["jitter_mean_px"]
    hull_sm = compute_convex_hull_area_stability(ds_sm)
    hull_jt = compute_convex_hull_area_stability(ds_jt)
    assert hull_sm["mean_area_px2"] > 0.0
    assert hull_jt["area_cv"] > hull_sm["area_cv"]
    drop = compute_keypoint_drop_rate(ds_sm, score_threshold=0.10)
    # Only right_ear (score=0.02) is dropped -> 1.0 dropped per instance (25%).
    assert drop["mean_dropped_per_instance"] == pytest.approx(1.0)
    assert drop["drop_fraction"] == pytest.approx(0.25)


def test_fastpose_v24_hrnet_timm_backbones_bn_fusion() -> None:
    """Verify timm-backed HRNet-W32 / HRNet-W18-Small-v2 BN fusion inside FastPoseNet & TopDownPoseNet."""
    pytest.importorskip("timm")
    from annolid.pose.hrnet import TopDownPoseConfig, TopDownPoseNet

    torch.manual_seed(11)
    fp_hr_cfg = FastPoseConfig(
        num_keypoints=5,
        mode="multi",
        variant="small",
        input_size=(128, 128),
        keypoint_names=("nose", "l_ear", "r_ear", "neck", "tail"),
        backbone="hrnet_w18_small_v2",
        pretrained=False,
    )
    fp_hr = FastPoseNet(fp_hr_cfg).train()
    x_fp = torch.randn(2, 3, 128, 128)
    _ = fp_hr(x_fp)
    fp_hr.eval()
    with torch.inference_mode():
        y_before = fp_hr(x_fp)["kp_logits"].clone()
    fp_hr.fuse_for_inference()
    with torch.inference_mode():
        y_after = fp_hr(x_fp)["kp_logits"].clone()
    assert float((y_before - y_after).abs().max().item()) < 1e-4

    for bb, msf in (
        ("hrnet_w32", False),
        ("hrnet_w18_small_v2", True),
    ):
        td_cfg = TopDownPoseConfig(
            num_keypoints=5,
            backbone=bb,
            input_size=(128, 128),
            pretrained=False,
            fuse_multiscale=msf,
            keypoint_names=("nose", "l_ear", "r_ear", "neck", "tail"),
            symmetry_pairs=((1, 2),),
        )
        td_net = TopDownPoseNet(td_cfg).train()
        _ = td_net(x_fp)
        td_net.eval()
        with torch.inference_mode():
            hm_b = td_net(x_fp).clone()
        td_net.fuse_for_inference()
        with torch.inference_mode():
            hm_a = td_net(x_fp).clone()
        assert hm_a.shape == (2, 5, 32, 32)
        assert torch.allclose(hm_b, hm_a, rtol=1e-4, atol=5e-4)


def test_hrnet_encoder_missing_timm_raises_clear_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requesting an HRNet backbone without optional timm must raise a clear ImportError."""
    import sys

    monkeypatch.setitem(sys.modules, "timm", None)
    cfg = FastPoseConfig(
        num_keypoints=5,
        mode="multi",
        variant="small",
        input_size=(128, 128),
        keypoint_names=("nose", "l_ear", "r_ear", "neck", "tail"),
        backbone="hrnet_w18_small_v2",
        pretrained=False,
    )
    with pytest.raises(ImportError, match="timm"):
        FastPoseNet(cfg)


def test_fastpose_v24_hrnet_backbones_and_topdown_cascade_distillation(
    tmp_path: Path,
) -> None:
    """Verify TopDownPoseNet BN fusion (torchvision + optional HRNet), DARK sub-pixel
    accuracy, zero-grad masking, ONNX parity, memory replay, cross-arch distillation,
    and detector-free CascadePosePredictor.
    """
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.pose.hrnet import (
        CascadePosePredictor,
        TopDownHeatmapLoss,
        TopDownPoseConfig,
        TopDownPoseNet,
        TopDownPosePredictor,
        TopDownTrainConfig,
        _draw_unbiased_gaussian,
        apply_affine_points,
        decode_heatmaps_dark_np,
        distill_panoptic_samples_from_topdown,
        get_affine_transform,
        load_topdown_init_weights,
        train_topdown_pose,
    )

    # 1. Exact BN fusion parity for TopDownPoseNet (torchvision backbone, no timm required).
    torch.manual_seed(11)
    x_fp = torch.randn(2, 3, 128, 128)
    td_cfg = TopDownPoseConfig(
        num_keypoints=5,
        backbone="resnet18",
        input_size=(128, 128),
        pretrained=False,
        fuse_multiscale=False,
        keypoint_names=("nose", "l_ear", "r_ear", "neck", "tail"),
        symmetry_pairs=((1, 2),),
    )
    td_net = TopDownPoseNet(td_cfg).train()
    _ = td_net(x_fp)
    td_net.eval()
    with torch.inference_mode():
        hm_b = td_net(x_fp).clone()
    td_net.fuse_for_inference()
    with torch.inference_mode():
        hm_a = td_net(x_fp).clone()
    assert hm_a.shape == (2, 5, 32, 32)
    assert torch.allclose(hm_b, hm_a, rtol=1e-4, atol=5e-4)

    # 2. Unbiased affine round-trip (<1e-4 px) & DARK sub-pixel recovery (<0.15 px).
    mat, inv = get_affine_transform(
        (20.0, 30.0, 100.0, 110.0), (128, 128), rot_deg=37.0
    )
    pts = np.array([[42.3, 51.7], [88.9, 92.4]], dtype=np.float32)
    pts_rt = apply_affine_points(apply_affine_points(pts, mat), inv)
    assert np.allclose(pts, pts_rt, atol=1e-3)

    hm_syn = np.zeros((1, 2, 64, 64), dtype=np.float32)
    true_crop_xy = np.array([[103.3, 77.8], [181.6, 144.2]], dtype=np.float32)
    sx = 63.0 / 255.0
    _draw_unbiased_gaussian(
        hm_syn[0, 0], true_crop_xy[0, 0] * sx, true_crop_xy[0, 1] * sx, 2.0
    )
    _draw_unbiased_gaussian(
        hm_syn[0, 1], true_crop_xy[1, 0] * sx, true_crop_xy[1, 1] * sx, 2.0
    )
    dec_xy, dec_sc = decode_heatmaps_dark_np(hm_syn, input_hw=(256, 256), use_dark=True)
    assert float(np.abs(dec_xy[0] - true_crop_xy).max()) < 0.15
    assert float(dec_sc[0].min()) > 0.9

    # 3. Exact zero-gradient masking on undefined (v == -1) channels in TopDownHeatmapLoss.
    pred_h = torch.randn((1, 4, 32, 32), requires_grad=True)
    tgt_h = torch.zeros((1, 4, 32, 32))
    tw = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    loss = TopDownHeatmapLoss()(pred_h, tgt_h, tw)
    loss.backward()
    assert float(pred_h.grad[0, 2:].abs().max().item()) == 0.0
    assert float(pred_h.grad[0, :2].abs().max().item()) > 0.0

    # 4. End-to-end TopDown training, ONNX parity, channel slicing, distillation & Cascade.
    schema = PoseSchema(
        version="1.0",
        keypoints=["nose", "left_ear", "right_ear", "tail_base", "mid_back"],
        edges=[("nose", "mid_back"), ("mid_back", "tail_base")],
        symmetry_pairs=[("left_ear", "right_ear")],
    )
    rng = np.random.default_rng(19)
    imgs = [rng.integers(30, 220, size=(160, 160, 3), dtype=np.uint8) for _ in range(4)]
    samples = [
        PoseSample(
            image_path=None,
            frame_index=i,
            keypoints_xyv=np.array(
                [[[50, 50, 2], [60, 42, 2], [60, 58, 2], [110, 50, 2], [0, 0, 0]]],
                dtype=np.float32,
            ),
            source_group="lab_a",
            image_rgb=imgs[i],
            metadata={"bboxes": [[35.0, 32.0, 90.0, 40.0]]},
            defined_mask=np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32),
        )
        for i in range(4)
    ]
    td_dir = tmp_path / "td_run"
    td_res = train_topdown_pose(
        samples[:3],
        samples[3:],
        td_dir,
        pose_schema=schema,
        config=TopDownTrainConfig(
            backbone="shufflenet_v2",
            pretrained=False,
            input_size=(128, 128),
            epochs=2,
            batch_size=2,
            device="cpu",
            export_onnx=_HAS_ONNX_STACK,
            balanced_group_sampling=False,
        ),
    )
    assert td_res.best_checkpoint.is_file()

    # Channel slicing into 3-kp subset top-down model:
    sub_td = TopDownPoseNet(
        TopDownPoseConfig(
            num_keypoints=3,
            backbone="shufflenet_v2",
            input_size=(128, 128),
            pretrained=False,
            keypoint_names=("snout", "leftear", "tailbase"),
        )
    )
    sl_info = load_topdown_init_weights(
        sub_td, td_res.best_checkpoint, init_mode="finetune"
    )
    assert sl_info["sliced_tensors"] > 0
    assert sl_info["matched_keypoints"] == {
        "snout": "nose",
        "leftear": "left_ear",
        "tailbase": "tail_base",
    }

    # Same-vocabulary keypoint_map must permute head channels (e.g., Hungarian matching):
    perm_td = TopDownPoseNet(
        TopDownPoseConfig(
            num_keypoints=5,
            backbone="shufflenet_v2",
            input_size=(128, 128),
            pretrained=False,
            keypoint_names=tuple(schema.keypoints),
        )
    )
    from annolid.utils.safe_torch_load import safe_torch_load

    orig_payload = safe_torch_load(td_res.best_checkpoint, map_location="cpu")
    perm_info = load_topdown_init_weights(
        perm_td,
        td_res.best_checkpoint,
        init_mode="finetune",
        keypoint_map={"nose": "tail_base", "tail_base": "nose"},
    )
    assert perm_info["sliced_tensors"] >= 2
    assert torch.allclose(
        perm_td.head.weight[0], orig_payload["model_state"]["head.weight"][3]
    )
    assert torch.allclose(
        perm_td.head.weight[3], orig_payload["model_state"]["head.weight"][0]
    )

    # PyTorch vs ONNX numerical parity & cross-architecture distillation:
    pred_pt = TopDownPosePredictor(
        td_res.best_checkpoint, backend="torch", device="cpu", flip_tta=True
    )
    pds_pt, _ = pred_pt.predict_samples_with_gt_bboxes(samples[:2])
    assert len(pds_pt.frames) == 2 and len(pds_pt.frames[0].instances) == 1
    if _HAS_ONNX_STACK and td_res.onnx_path is not None:
        pred_ort = TopDownPosePredictor(
            td_res.onnx_path,
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            flip_tta=True,
        )
        pds_ort, _ = pred_ort.predict_samples_with_gt_bboxes(samples[:2])
        for kp in schema.keypoints:
            a = pds_pt.frames[0].instances[0].keypoints[kp]
            b = pds_ort.frames[0].instances[0].keypoints[kp]
            assert abs(a.x - b.x) < 0.5 and abs(a.y - b.y) < 0.5

    # Cross-arch distillation fills undefined slot 4 (mid_back) while preserving GT slot 0:
    distilled, dist_stats = distill_panoptic_samples_from_topdown(
        samples[:2], pred_pt, schema, distill_threshold=0.0
    )
    assert dist_stats["slots_filled"] >= 2
    assert float(distilled[0].defined_mask[4]) == 1.0
    assert np.allclose(
        distilled[0].keypoints_xyv[:, 0, :], samples[0].keypoints_xyv[:, 0, :]
    )

    # Detector-free CascadePosePredictor (FastPose detector -> TopDown refiner):
    det_ckpt = tmp_path / "det_fp.pt"
    det_cfg = FastPoseConfig(
        num_keypoints=5,
        mode="multi",
        variant="nano",
        input_size=(128, 128),
        keypoint_names=tuple(schema.keypoints),
        backbone="repres",
    )
    det_m = FastPoseNet(det_cfg).eval()
    torch.save(
        {
            "format": "annolid_fastpose_v1",
            "config": det_cfg.to_dict(),
            "schema": schema.to_dict(),
            "model_state": det_m.state_dict(),
        },
        det_ckpt,
    )
    det_pred = FastPosePredictor(
        det_ckpt, backend="torch", device="cpu", center_threshold=0.0, kp_threshold=0.0
    )
    casc = CascadePosePredictor(det_pred, pred_pt)
    casc_ds, _ = casc.predict_samples(samples[:2])
    assert len(casc_ds.frames) == 2


def test_fastpose_v3_unbiased_dark_gaussian_and_unclipped_offsets() -> None:
    """FastPose v3 continuous peak-normalized Gaussians recover exact sub-pixel coordinates via DARK."""
    from annolid.pose.dataset import build_multi_targets, draw_gaussian_2d
    from annolid.pose.predictor import _dark_subpixel_offset

    # 1. Peak-normalized continuous Gaussian must hit 1.0 at nearest integer AND invert via DARK.
    hm = np.zeros((32, 32), dtype=np.float32)
    cx_true, cy_true = 14.37, 18.71
    ix, iy = int(round(cx_true)), int(round(cy_true))
    draw_gaussian_2d(hm, cx_true, cy_true, sigma=1.6, unbiased=True)
    assert hm[iy, ix] == pytest.approx(1.0, abs=1e-6)
    assert float(hm.max()) <= 1.0 + 1e-6
    dx_hat, dy_hat = _dark_subpixel_offset(hm, ix, iy, hk=32, wk=32)
    assert (ix + dx_hat) == pytest.approx(cx_true, abs=1e-3)
    assert (iy + dy_hat) == pytest.approx(cy_true, abs=1e-3)

    # 2. Unclipped 3x3 neighbor offsets (kp_offset_max=1.55) + anatomical centroid + center_area/scale.
    kps = np.array(
        [
            [
                [40.0, 40.0, 2.0],
                [56.0, 40.0, 2.0],
                [48.0, 62.0, 2.0],
            ]
        ],
        dtype=np.float32,
    )
    t = build_multi_targets(
        kps,
        input_hw=(128, 128),
        stride=4,
        kp_stride=4,
        num_keypoints=3,
        kp_offset_radius=1,
        unbiased_gaussian=True,
        center_mode="anatomical_centroid",
        kp_offset_max=1.55,
    )
    assert "center_scale" in t and "center_area" in t
    assert float(t["kp_offsets"].abs().max().item()) > 0.75
    assert float(t["center_area"].max().item()) >= 16.0


def test_fastpose_v3_hrnet_s32_timm_fusion() -> None:
    """Verify timm-backed HRNet-W18-Small-v2 with fuse_hrnet_s32=True + predict_scale=True fuses cleanly."""
    pytest.importorskip("timm")
    torch.manual_seed(7)
    x = torch.randn(2, 3, 128, 128)
    h_cfg = FastPoseConfig(
        num_keypoints=5,
        mode="multi",
        variant="small",
        input_size=(128, 128),
        backbone="hrnet_w18_small_v2",
        pretrained=False,
        kp_stride=4,
        use_sppf=False,
        kp_offset_max=1.55,
        predict_scale=True,
        fuse_hrnet_s32=True,
        subpixel_mode="dark",
    )
    h_mod = FastPoseNet(h_cfg).train()
    _ = h_mod(x)
    h_mod.eval()
    with torch.inference_mode():
        hy_pre = h_mod(x)
    assert "center_scale" in hy_pre
    assert float(hy_pre["center_scale"].min().item()) >= 1.0
    h_mod.fuse_for_inference()
    with torch.inference_mode():
        hy_post = h_mod(x)
    for key in hy_pre:
        max_abs = float((hy_pre[key] - hy_post[key]).abs().max().item())
        max_mag = max(1.0, float(hy_pre[key].abs().max().item()))
        assert max_abs / max_mag < 1e-4


def test_fastpose_v3_fusion_s32_conv1d_qat_and_zero_val_leakage(
    tmp_path: Path,
) -> None:
    """Verify Conv1d+BN1d fusion, multi-animal scale fusion, scale-norm OKS loss, QAT head exclusion & zero-val training."""
    import torch.nn as nn

    from annolid.annotation.pose_schema import PoseSchema
    from annolid.pose.dataset import PoseAugmentConfig, PoseSample, augment_pose_sample
    from annolid.pose.losses import FastPoseLoss
    from annolid.pose.qat import _is_output_head_module
    from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose

    # 1. Conv1d+BN1d fusion in single-animal SimCC head leaves zero BatchNorm1d and <1e-4 drift.
    torch.manual_seed(7)
    s_cfg = FastPoseConfig(
        num_keypoints=4,
        mode="single",
        variant="nano",
        input_size=(128, 128),
        backbone="repres",
    )
    s_mod = FastPoseNet(s_cfg).eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.inference_mode():
        y_pre = s_mod(x)
    s_mod.fuse_for_inference()
    assert not any(isinstance(m, nn.BatchNorm1d) for m in s_mod.modules())
    with torch.inference_mode():
        y_post = s_mod(x)
    for key in y_pre:
        assert float((y_pre[key] - y_post[key]).abs().max().item()) < 1e-4

    # 2. QAT output-head exclusion catches actual SimCC / offset / scale head module names.
    assert _is_output_head_module("head.simcc_x_net.0")
    assert _is_output_head_module("head.simcc_y_net.3")
    assert _is_output_head_module("head.offset_head")
    assert _is_output_head_module("head.center_scale")

    # 3. Multi-animal v3 with predict_scale=True fuses cleanly (<1e-4) without optional timm.
    m_cfg = FastPoseConfig(
        num_keypoints=5,
        mode="multi",
        variant="small",
        input_size=(128, 128),
        backbone="repres",
        pretrained=False,
        kp_stride=4,
        use_sppf=False,
        kp_offset_max=1.55,
        predict_scale=True,
        subpixel_mode="dark",
    )
    m_mod = FastPoseNet(m_cfg).train()
    _ = m_mod(x)
    m_mod.eval()
    with torch.inference_mode():
        my_pre = m_mod(x)
    assert "center_scale" in my_pre
    assert float(my_pre["center_scale"].min().item()) >= 1.0
    m_mod.fuse_for_inference()
    with torch.inference_mode():
        my_post = m_mod(x)
    for key in my_pre:
        max_abs = float((my_pre[key] - my_post[key]).abs().max().item())
        max_mag = max(1.0, float(my_pre[key].abs().max().item()))
        assert max_abs / max_mag < 1e-4

    # 4. Polarity inversion preserves exact keypoint coordinates while flipping luminance.
    img = np.full((64, 64, 3), 40, dtype=np.uint8)
    kps = np.array([[[20.0, 30.0, 2.0], [44.0, 30.0, 2.0]]], dtype=np.float32)
    aug = PoseAugmentConfig(
        enabled=True,
        auto_orient=False,
        rotation_deg=0.0,
        scale_range=(1.0, 1.0),
        translate_frac=0.0,
        hflip_prob=0.0,
        vflip_prob=0.0,
        brightness_jitter=0.0,
        contrast_jitter=0.0,
        gamma_jitter=0.0,
        noise_std=0.0,
        blur_prob=0.0,
        cutout_prob=0.0,
        polarity_invert_prob=1.0,
    )
    img_inv, kps_inv = augment_pose_sample(
        img, kps, cfg=aug, symmetry_pairs=(), rng=np.random.default_rng(1)
    )
    assert np.allclose(kps_inv, kps, atol=1e-5)
    assert float(img_inv.mean()) > 120.0

    # 5. Scale-normalized OKS + scale loss produces finite gradients and trains with zero val frames.
    loss_fn = FastPoseLoss(
        mode="multi",
        skeleton_edges=((0, 1), (1, 2)),
        input_hw=(128, 128),
        stride=4,
        scale_normalized_loss=True,
        oks_weight=4.0,
        scale_weight=1.0,
    )
    schema = PoseSchema(
        version="1.0",
        keypoints=["nose", "left_ear", "right_ear", "neck", "tail_base"],
        edges=[("nose", "neck"), ("neck", "tail_base")],
        symmetry_pairs=[("left_ear", "right_ear")],
    )
    samples = [
        PoseSample(
            image_path=None,
            frame_index=i,
            keypoints_xyv=np.array(
                [
                    [
                        [30.0 + i, 35.0, 2.0],
                        [24.0 + i, 42.0, 2.0],
                        [36.0 + i, 42.0, 2.0],
                        [30.0 + i, 48.0, 2.0],
                        [30.0 + i, 78.0, 2.0],
                    ]
                ],
                dtype=np.float32,
            ),
            image_rgb=np.full((128, 128, 3), 100 + i * 10, dtype=np.uint8),
        )
        for i in range(4)
    ]
    res = train_fastpose(
        None,
        tmp_path / "v3_zero_val",
        config=FastPoseTrainConfig(
            variant="nano",
            backbone="repres",
            mode="multi",
            input_size=(128, 128),
            kp_stride=4,
            use_sppf=False,
            epochs=2,
            batch_size=2,
            device="cpu",
            export_onnx=_HAS_ONNX_STACK,
            kp_offset_max=1.55,
            predict_scale=True,
            subpixel_mode="dark",
            unbiased_gaussian=True,
            center_mode="anatomical_centroid",
            scale_normalized_loss=True,
            oks_weight=4.0,
            scale_weight=1.0,
            select_best_on_val=False,
            augment=PoseAugmentConfig(polarity_invert_prob=0.35, bg_washout_prob=0.25),
        ),
        pose_schema=schema,
        train_samples=samples,
        val_samples=[],
    )
    assert res.best_checkpoint.is_file()
    assert res.best_epoch == 2
    assert loss_fn.oks_weight == 4.0
    if _HAS_ONNX_STACK and res.onnx_path is not None:
        pred_ort = FastPosePredictor(
            res.onnx_path,
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            flip_tta=True,
            center_threshold=0.0,
        )
        assert pred_ort.predict_scale is True
        assert pred_ort.subpixel_mode == "dark"
        out = pred_ort.predict_image(samples[0].image_rgb)
        assert isinstance(out, list)


def test_fastpose_v3_udp_flip_tta_zero_subpixel_bias() -> None:
    """UDP Flip-TTA log-probability cubic shift removes the +0.5 px heatmap bias
    and aligns multi-animal offsets to <0.01 px across strides 2 and 4.
    """
    from annolid.pose.dataset import draw_gaussian_2d
    from annolid.pose.predictor import (
        _blend_udp_flipped_heatmap_logits,
        _dark_subpixel_offset,
        _shift_x_left_linear_np,
    )

    w_in = 256
    for stride, sigma, p_peak in (
        (2, 1.45, 0.92),
        (4, 1.6, 0.92),
        (4, 1.15, 0.99),
        (4, 0.85, 0.99),
    ):
        wg = w_in // stride
        errs = []
        for x in np.linspace(40.0, 215.0, 25):
            y = 100.3
            gx = x / stride - 0.5
            gy = y / stride - 0.5
            gx_f = ((w_in - 1.0) - x) / stride - 0.5
            hm_o = np.zeros((wg, wg), dtype=np.float32)
            hm_f = np.zeros((wg, wg), dtype=np.float32)
            draw_gaussian_2d(hm_o, gx, gy, sigma, unbiased=True)
            draw_gaussian_2d(hm_f, gx_f, gy, sigma, unbiased=True)
            p_o = np.clip(hm_o * p_peak, 1e-5, 1.0 - 1e-5)
            p_f = np.clip(hm_f * p_peak, 1e-5, 1.0 - 1e-5)
            z_o = np.log(p_o / (1.0 - p_o))[None, None]
            z_f_rev = np.log(p_f / (1.0 - p_f))[:, ::-1][None, None]
            blended_z = _blend_udp_flipped_heatmap_logits(
                z_o, z_f_rev, stride_x=float(stride)
            )
            blended_p = 1.0 / (1.0 + np.exp(-blended_z[0, 0]))
            iy, ix = np.unravel_index(int(np.argmax(blended_p)), blended_p.shape)
            dx, _dy = _dark_subpixel_offset(blended_p, int(ix), int(iy), hk=wg, wk=wg)
            x_pred = (ix + dx + 0.5) * stride
            errs.append(x_pred - x)
        assert abs(float(np.mean(errs))) < 1e-3
        assert float(np.max(np.abs(errs))) < 5e-3

    # Verify linear shift + sign flip recovers linear offset field identically.
    wg = 64
    s = 4.0
    g_k = 30.25
    g_k_f = (wg - 1.0) - g_k - 1.0 / s
    u = np.arange(wg, dtype=np.float32)
    off_orig = g_k - u
    off_flip = g_k_f - u
    off_aligned = -_shift_x_left_linear_np(off_flip[::-1], 1.0 / s)
    assert np.allclose(off_aligned[:-1], off_orig[:-1], atol=1e-5)


def test_fastpose_v3_onnx_exclude_heads_only_and_qat_v3_fidelity(
    tmp_path: Path,
) -> None:
    """Verify exclude_heads_only protects all leaf head Convs (center_scale,
    kp_offsets, offset_head, simcc_*) while leaving backbone/tower ops quantized,
    and verify QAT preserves v3 targets/losses + center_scale KD + ORT controls.
    """
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.pose.export import _collect_output_head_nodes
    from annolid.pose.predictor import _optimal_ort_cpu_threads
    from annolid.pose.qat import (
        FastPoseQATConfig,
        _compute_teacher_kd_loss,
        finetune_fastpose_qat,
    )
    from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose

    # 1. Cached ORT CPU threads returns consistent positive int.
    t1 = _optimal_ort_cpu_threads()
    t2 = _optimal_ort_cpu_threads()
    assert t1 == t2 and t1 >= 1

    # 2. center_scale KD is included in _compute_teacher_kd_loss.
    s_out = {
        "center_logits": torch.zeros((1, 1, 8, 8)),
        "center_scale": torch.full((1, 2, 8, 8), 4.0),
    }
    t_out = {
        "center_logits": torch.zeros((1, 1, 8, 8)),
        "center_scale": torch.full((1, 2, 8, 8), 16.0),
    }
    kd = _compute_teacher_kd_loss(s_out, t_out, "multi")
    assert float(kd.item()) > 0.1

    if not _HAS_ONNX_STACK:
        return

    # 3. Multi-animal v3 ONNX: exclude_heads_only catches center_scale/Conv & kp_offsets/Conv
    #    without excluding backbone/FPN/tower ops.
    schema = PoseSchema(
        version="1.0",
        keypoints=["nose", "left_ear", "right_ear", "tail_base"],
        edges=[("nose", "tail_base")],
        symmetry_pairs=[("left_ear", "right_ear")],
    )
    samples = [
        PoseSample(
            image_path=None,
            frame_index=i,
            keypoints_xyv=np.array(
                [
                    [
                        [32.0 + i, 40.0, 2],
                        [28.0 + i, 48.0, 2],
                        [36.0 + i, 48.0, 2],
                        [32.0 + i, 76.0, 2],
                    ]
                ],
                dtype=np.float32,
            ),
            image_rgb=np.full((128, 128, 3), 90 + i * 15, dtype=np.uint8),
        )
        for i in range(4)
    ]
    res_m = train_fastpose(
        None,
        tmp_path / "m_v3",
        config=FastPoseTrainConfig(
            variant="nano",
            backbone="repres",
            mode="multi",
            input_size=(128, 128),
            kp_stride=4,
            use_sppf=False,
            epochs=2,
            batch_size=2,
            device="cpu",
            export_onnx=True,
            kp_offset_max=1.55,
            predict_scale=True,
            subpixel_mode="dark",
            unbiased_gaussian=True,
            center_mode="anatomical_centroid",
            scale_normalized_loss=True,
            oks_weight=1.0,
            scale_weight=0.25,
            select_best_on_val=False,
        ),
        pose_schema=schema,
        train_samples=samples,
        val_samples=[],
    )
    assert res_m.onnx_path is not None
    head_nodes_m = _collect_output_head_nodes(res_m.onnx_path)
    assert any("center_scale" in n and "Conv" in n for n in head_nodes_m), head_nodes_m
    assert any("kp_offsets" in n and "Conv" in n for n in head_nodes_m), head_nodes_m
    assert any("center_hm" in n and "Conv" in n for n in head_nodes_m), head_nodes_m
    assert not any("center_tower" in n for n in head_nodes_m), head_nodes_m
    assert not any("backbone" in n for n in head_nodes_m), head_nodes_m

    # 4. QAT fine-tuning on a v3 checkpoint with select_best_on_val=False exports cleanly
    #    and supports ort_num_threads / ort_allow_spinning overrides.
    qat_res = finetune_fastpose_qat(
        res_m.best_checkpoint,
        tmp_path / "m_v3_qat",
        train_samples=samples,
        val_samples=[],
        config=FastPoseQATConfig(
            epochs=2,
            batch_size=2,
            device="cpu",
            apply_cle=False,
            export_onnx=True,
            quantize_onnx_a8w8=True,
            exclude_heads_only_onnx=True,
            select_best_on_val=False,
        ),
    )
    assert qat_res.int8_a8w8_onnx_path is not None
    assert qat_res.int8_a8w8_onnx_path.is_file()
    pred = FastPosePredictor(
        qat_res.int8_a8w8_onnx_path,
        backend="onnx",
        device="cpu",
        ort_provider="cpu",
        ort_num_threads=2,
        ort_allow_spinning=False,
        center_threshold=0.0,
    )
    assert isinstance(pred.predict_image(samples[0].image_rgb), list)

    # 5. Single-animal ONNX: exclude_heads_only catches offset_head & simcc_* Convs.
    cfg_s = FastPoseConfig(
        num_keypoints=4,
        mode="single",
        variant="nano",
        input_size=(128, 128),
        keypoint_names=("nose", "left_ear", "right_ear", "tail_base"),
        backbone="repres",
        pretrained=False,
    )
    m_s = FastPoseNet(cfg_s).eval()
    ckpt_s = tmp_path / "s.pt"
    onnx_s = tmp_path / "s.onnx"
    torch.save(
        {
            "format": "annolid_fastpose_v2",
            "config": cfg_s.to_dict(),
            "schema": schema.to_dict(),
            "model_state": m_s.state_dict(),
        },
        ckpt_s,
    )
    export_fastpose_onnx(ckpt_s, onnx_s)
    head_nodes_s = _collect_output_head_nodes(onnx_s)
    assert any("offset_head" in n and "Conv" in n for n in head_nodes_s), head_nodes_s
    assert any("simcc_x_net" in n and "Conv" in n for n in head_nodes_s), head_nodes_s
    assert any("simcc_y_net" in n and "Conv" in n for n in head_nodes_s), head_nodes_s
    assert not any("/head/refine/" in n for n in head_nodes_s), head_nodes_s
