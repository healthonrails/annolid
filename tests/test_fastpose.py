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
