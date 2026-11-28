"""Tests for Annolid FastPose architecture, fusion, training, ONNX export, CLI, and benchmarking."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from annolid.pose.benchmark import format_benchmark_markdown, run_pose_benchmark
from annolid.pose.dataset import (
    PoseAugmentConfig,
    augment_pose_sample,
    build_multi_targets,
    build_single_targets,
    load_pose_samples,
    split_pose_samples,
)
from annolid.pose.export import export_fastpose_onnx, onnx_metadata_path_for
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
        pos_kps, input_hw=(128, 128), stride=4, num_keypoints=4
    )
    t_neg = build_single_targets(
        neg_kps, input_hw=(128, 128), stride=4, num_keypoints=4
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
        pos_kps, input_hw=(128, 128), stride=4, num_keypoints=4
    )
    tm_neg = build_multi_targets(
        neg_kps, input_hw=(128, 128), stride=4, num_keypoints=4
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
    assert Path(train_out["onnx_path"]).is_file()
    assert onnx_metadata_path_for(train_out["onnx_path"]).is_file()

    # Verify PyTorch-fused and ONNX Runtime produce matching outputs!
    pred_pt = FastPosePredictor(
        train_out["best_checkpoint"], backend="torch", device="cpu", score_threshold=0.0
    )
    pred_ort = FastPosePredictor(
        train_out["onnx_path"], backend="onnx", device="cpu", score_threshold=0.0
    )
    first_img = next(p for p in sorted(ds_dir.glob("*.png")))
    res_pt = pred_pt.predict_image(first_img)
    res_ort = pred_ort.predict_image(first_img)
    assert len(res_pt) == len(res_ort) == 1
    for kp_name in schema.keypoints:
        p1 = res_pt[0].keypoints[kp_name]
        p2 = res_ort[0].keypoints[kp_name]
        assert abs(p1.x - p2.x) < 1e-2
        assert abs(p1.y - p2.y) < 1e-2

    # Predict via CLI plugin (`annolid-run predict fast_pose`) using standalone ONNX!
    pred_dir = tmp_path / "preds_onnx"
    rc_p = cli_main(
        [
            "predict",
            "fast_pose",
            "--weights",
            str(train_out["onnx_path"]),
            "--input",
            str(ds_dir),
            "--out",
            str(pred_dir),
            "--backend",
            "onnx",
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
    vid_out = pred_ort.predict_video(vid_path, tmp_path / "vid_preds", batch_size=2)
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
    # Expect SLEAP-TopDown + FastPose-nano (pytorch-fused) + FastPose-nano (onnxruntime)
    assert len(report.entries) == 3
    md = format_benchmark_markdown(report)
    assert "Annolid FastPose-nano" in md
    assert "SLEAP-TopDown-UNet" in md
    assert (bench_dir / "benchmark_report.json").is_file()
    assert (bench_dir / "benchmark_report.csv").is_file()
    assert (bench_dir / "benchmark_report.md").is_file()

    # Also verify standalone export_fastpose_onnx on multi-animal checkpoint
    ckpt = bench_dir / "multi_mouse" / "fastpose_nano" / "best.pt"
    re_onnx = export_fastpose_onnx(ckpt, tmp_path / "multi_reexport.onnx")
    assert re_onnx.is_file()
    pred = FastPosePredictor(re_onnx, backend="onnx", device="cpu")
    assert pred.mode == "multi"
