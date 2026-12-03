"""Wave 4B regression tests: dino_kpseg/train.py & track_qc.py decompositions + silent-catch triage."""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
import subprocess
import sys
import textwrap
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_sorted_literal_all(module_path: Path, module_obj: Any) -> None:
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    all_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    all_node = node.value
                    break
    assert isinstance(all_node, ast.List), (
        f"{module_path} must define a literal list __all__"
    )
    literals: list[str] = []
    for elt in all_node.elts:
        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str), (
            f"{module_path} __all__ must contain only string literals"
        )
        literals.append(elt.value)
    assert literals == sorted(literals), (
        f"{module_path} __all__ must be sorted: {literals}"
    )
    assert list(module_obj.__all__) == literals
    for name in literals:
        assert hasattr(module_obj, name), (
            f"{module_path} __all__ entry {name!r} is not defined"
        )


# ---------------------------------------------------------------------------
# 1. dino_kpseg/{losses,schedules,tb_logging}.py direct imports & train.py parity
# ---------------------------------------------------------------------------


def test_dino_kpseg_new_modules_all_and_train_reexport_parity() -> None:
    from annolid.segmentation.dino_kpseg import losses, schedules, tb_logging, train

    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "segmentation" / "dino_kpseg" / "losses.py",
        losses,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "segmentation" / "dino_kpseg" / "schedules.py",
        schedules,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "segmentation" / "dino_kpseg" / "tb_logging.py",
        tb_logging,
    )

    losses_reexports = (
        "_AP_IOU_THRESHOLDS",
        "_PCK_DEFAULT_THRESHOLDS",
        "_normalize_metric_name",
        "_metric_higher_is_better",
        "_parse_weight_list",
        "_pck_from_summary",
        "_weighted_pck",
        "_resolve_selection_metric",
        "_average_precision",
        "_oks_from_distance",
        "_dice_loss",
        "_soft_argmax_coords",
        "_soft_argmax_coords_batched",
        "_spatial_softmax_from_logits",
        "_soft_argmax_coords_from_logits_batched",
        "_argmax_coords_batched",
        "_masked_bce_with_logits",
        "_masked_focal_bce_with_logits",
        "_dice_loss_masked",
        "_instance_box_targets_from_masks",
        "_forward_kpt_logits",
        "_compute_supervised_losses",
        "_compute_lr_regularizer_losses",
        "_ema_update_",
        "_coord_loss",
        "_canonicalize_lr_supervision_tensors",
        "_canonicalize_lr_gt_instances",
    )
    for sym in losses_reexports:
        assert getattr(train, sym) is getattr(losses, sym), (
            f"train.{sym} must re-export losses.{sym}"
        )

    schedules_reexports = (
        "_compute_no_aug_start_epoch",
        "_is_epoch_augment_enabled",
        "_apply_schedule_profile_defaults",
        "_resolve_feature_align_dim",
        "_load_train_config_defaults",
        "_resolve_dataloader_persistence",
        "_resolve_dataloader_workers",
        "_should_enable_lr_canonicalize",
        "_estimate_swap_ambiguity_frac",
        "_apply_data_aware_lr_regularizer_defaults",
        "_apply_data_aware_augmentation_defaults",
        "_apply_data_aware_small_data_profile",
        "_canonicalize_head_type",
        "_is_hrnet_protocol_head",
        "_resolve_hrnet_protocol_params",
    )
    for sym in schedules_reexports:
        assert getattr(train, sym) is getattr(schedules, sym), (
            f"train.{sym} must re-export schedules.{sym}"
        )

    tb_reexports = (
        "_grid_images",
        "_stack_chw_images_with_padding",
        "_overlay_keypoints",
        "_draw_loss_curve_image",
        "_sanitize_tb_image_tensor",
        "_tb_add_image",
        "_tb_add_images",
        "_compute_resize_hw",
        "_pil_to_tensor_rgb",
        "_log_example_images",
    )
    for sym in tb_reexports:
        assert getattr(train, sym) is getattr(tb_logging, sym), (
            f"train.{sym} must re-export tb_logging.{sym}"
        )


def test_dino_kpseg_extracted_modules_smoke_functionality(tmp_path: Path) -> None:
    from annolid.segmentation.dino_kpseg import losses, schedules, tb_logging

    # losses: spatial softmax, argmax, supervised loss, and selection metric
    logits = torch.zeros((1, 2, 4, 4), dtype=torch.float32)
    logits[0, 0, 1, 2] = 6.0
    logits[0, 1, 2, 1] = 6.0
    valid_mask = torch.ones((1, 1, 4, 4), dtype=torch.bool)
    dist = losses.spatial_softmax_from_logits(logits, valid_mask_b1hw=valid_mask)
    assert float(dist[0, 0].sum().item()) == pytest.approx(1.0, abs=1e-5)

    xy = losses.argmax_coords_batched(
        torch.sigmoid(logits), patch_size=14, valid_mask_b1hw=valid_mask
    )
    assert tuple(xy.shape) == (1, 2, 2)

    masks = torch.zeros((1, 2, 4, 4), dtype=torch.float32)
    masks[0, 0, 1, 2] = 1.0
    masks[0, 1, 2, 1] = 1.0
    out = losses.compute_supervised_losses(
        logits=logits,
        pred_all=None,
        masks=masks,
        valid_mask=valid_mask,
        coords=torch.tensor([[[35.0, 21.0], [21.0, 35.0]]], dtype=torch.float32),
        coord_mask=torch.ones((1, 2), dtype=torch.float32),
        patch_size=14,
        bce_type="bce",
        balanced_bce=True,
        max_pos_weight=10.0,
        focal_alpha=0.25,
        focal_gamma=2.0,
        dice_loss_weight=0.5,
        coord_weight=0.1,
        coord_loss_type="smooth_l1",
        aux_scale=1.0,
        inst_loss_weight=0.0,
        obj_loss_weight=0.0,
        box_loss_weight=0.0,
    )
    assert out["loss_total"] is not None
    assert torch.isfinite(out["loss_total"])

    # schedules: HRNet protocol, dataloader persistence, epoch schedule, safe mode, scheduler
    lr, epochs, freeze_bn = schedules.resolve_hrnet_protocol_params(
        head_type_norm="conv",
        num_train_images=32,
        requested_lr=3e-4,
        requested_epochs=120,
        freeze_bn=None,
    )
    assert freeze_bn is True
    assert lr == pytest.approx(5e-5)
    assert epochs == 210

    assert schedules.resolve_dataloader_persistence(
        radius_schedule="none",
        augment_enabled=False,
        aug_start_epoch=1,
        aug_stop_epoch=0,
        no_aug_epoch=0,
    ) == (True, True)

    sched_state = schedules.compute_epoch_schedule_state(
        epoch=2,
        epochs=10,
        radius_px=12.0,
        radius_schedule="linear",
        radius_start_px=20.0,
        radius_end_px=10.0,
        coord_loss_weight=0.5,
        coord_warmup_epochs=4,
        multitask_aux_warmup_epochs=4,
        lr_pair_loss_weight=0.2,
        lr_side_loss_weight=0.1,
        augment_enabled=True,
        aug_start_epoch=1,
        aug_stop_epoch=8,
        no_aug_epoch=2,
        base_lr=1e-3,
        warmup_epochs=4,
    )
    assert sched_state["radius_updated"] is True
    assert sched_state["coord_weight_train"] == pytest.approx(0.25)
    assert sched_state["warmup_lr"] == pytest.approx(5e-4)
    assert sched_state["epoch_aug_enabled"] is True

    capped = schedules.apply_auto_safe_mode_caps(
        device="cpu",
        batch_size=16,
        short_side=1024,
        dataloader_workers=8,
        max_cpu_threads=16,
        max_interop_threads=4,
    )
    assert capped == (2, 640, 0, 4, 1)

    dummy_param = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.AdamW([dummy_param], lr=1e-3)
    sched_obj, sched_name, _, decay_start, _ = schedules.build_lr_scheduler(
        opt,
        head_type_norm="relational",
        cos_lr=True,
        base_lr=1e-3,
        epochs=20,
        warmup_epochs=3,
        flat_epoch=0,
        lr_final_frac=0.01,
    )
    assert sched_obj is not None
    assert sched_name == "cosine"
    assert decay_start == 4

    # tb_logging: loss curve image & padded stack
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch,train_loss,val_loss\n1,1.2,1.5\n2,0.8,1.0\n",
        encoding="utf-8",
    )
    curve = tb_logging.draw_loss_curve_image(csv_path, width=160, height=120)
    assert curve is not None
    assert tuple(curve.shape) == (3, 120, 160)

    stacked = tb_logging.stack_chw_images_with_padding(
        [torch.zeros((3, 4, 6)), torch.ones((3, 5, 4))], pad_value=0.0
    )
    assert tuple(stacked.shape) == (2, 3, 5, 6)


# ---------------------------------------------------------------------------
# 2. track_qc_{checks,report}.py direct imports, re-export parity & lean safety
# ---------------------------------------------------------------------------


def test_track_qc_new_modules_all_and_reexport_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.postprocessing import track_qc, track_qc_checks, track_qc_report

    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "postprocessing" / "track_qc_checks.py",
        track_qc_checks,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "postprocessing" / "track_qc_report.py",
        track_qc_report,
    )

    check_reexports = (
        "_InstanceObservation",
        "_safe_float",
        "_safe_int",
        "_extract_group_id_key",
        "_valid_shapely_polygon",
        "_polygon_area",
        "_extract_shape_geometry",
        "_shape_score",
        "_bbox_iou",
        "_observation_iou",
        "_robust_speed_threshold",
        "_group_contiguous_frames",
        "_evaluate_frame_body_part_issues",
        "_build_ambiguous_keypoint_issues",
        "_evaluate_frame_level_anomalies",
        "_evaluate_count_mismatches",
        "_infer_frame_step",
        "_evaluate_instance_trajectories",
        "_evaluate_identity_swaps",
        "_evaluate_anatomical_edge_outliers",
        "_evaluate_keypoint_velocity_spikes",
    )
    for sym in check_reexports:
        assert getattr(track_qc, sym) is getattr(track_qc_checks, sym), (
            f"track_qc.{sym} must re-export track_qc_checks.{sym}"
        )

    report_reexports = (
        "_SEVERITY_RANK",
        "_RECOMMENDED_ACTION_BY_CODE",
        "TrackQCIssue",
        "InstanceTrackSummary",
        "ReviewBout",
        "TrackQCReport",
        "_build_review_queue",
        "format_track_qc_report_table",
        "write_track_qc_report_json",
        "write_track_qc_issues_csv",
        "write_review_queue_csv",
    )
    for sym in report_reexports:
        assert getattr(track_qc, sym) is getattr(track_qc_report, sym), (
            f"track_qc.{sym} must re-export track_qc_report.{sym}"
        )

    # Direct checks & report end-to-end smoke
    assert track_qc_checks.infer_frame_step([0, 5, 10, 20]) == 5
    obs = [
        track_qc_checks.InstanceObservation(
            frame=0,
            instance="mouse_1",
            centroid=(10.0, 10.0),
            area=400.0,
            bbox=(0.0, 0.0, 20.0, 20.0),
            polygon=((0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)),
            score=0.95,
        ),
        track_qc_checks.InstanceObservation(
            frame=10,
            instance="mouse_1",
            centroid=(12.0, 10.0),
            area=400.0,
            bbox=(2.0, 0.0, 22.0, 20.0),
            polygon=((2.0, 0.0), (22.0, 0.0), (22.0, 20.0), (2.0, 20.0)),
            score=0.95,
        ),
    ]
    from collections import Counter

    issues, summaries = track_qc_checks.evaluate_instance_trajectories(
        ["mouse_1"],
        {"mouse_1": obs},
        Counter(),
        frame_min=0,
        frame_max=10,
        frame_step=5,
        max_speed_px_per_frame=None,
        speed_mad_z=6.0,
        min_jump_px=25.0,
        max_area_ratio=2.5,
        min_area_px=16.0,
    )
    assert len(summaries) == 1
    assert any(i.code == "missing_instance_gap" and i.frame_start == 5 for i in issues)

    # Disabling track_qc._ShapelyPolygon must seamlessly fall back to bbox IoU inside track_qc_checks!
    monkeypatch.setattr(track_qc, "_ShapelyPolygon", None)
    assert track_qc_checks.valid_shapely_polygon(obs[0].polygon) is None
    assert track_qc_checks.observation_iou(obs[0], obs[1]) == pytest.approx(
        track_qc_checks.bbox_iou(obs[0].bbox, obs[1].bbox)
    )

    # Atomic report formatting & writers
    queue = track_qc_report.build_review_queue(issues, merge_gap_frames=5, top_k=10)
    report = track_qc_report.TrackQCReport(
        source_path=str(tmp_path / "dummy.csv"),
        source_kind="tracking_csv",
        frame_min=0,
        frame_max=10,
        total_frame_span=11,
        observed_frame_count=2,
        expected_instances=1,
        fps=30.0,
        instances=tuple(summaries),
        issues=tuple(issues),
        review_queue=queue,
    )
    table_text = track_qc_report.format_track_qc_report_table(report)
    assert "mouse_1" in table_text
    assert "missing_instance_gap" in table_text

    json_path = track_qc_report.write_track_qc_report_json(
        report, tmp_path / "qc.json", provenance={"schema": "track_qc/v1"}
    )
    issues_csv = track_qc_report.write_track_qc_issues_csv(
        report.issues, tmp_path / "issues.csv"
    )
    queue_csv = track_qc_report.write_review_queue_csv(
        report.review_queue, tmp_path / "queue.csv"
    )
    assert json.loads(json_path.read_text(encoding="utf-8"))["provenance"] == {
        "schema": "track_qc/v1"
    }
    assert "missing_instance_gap" in issues_csv.read_text(encoding="utf-8")
    assert "fill_or_repropagate_occlusion_gap" in queue_csv.read_text(encoding="utf-8")


def test_track_qc_modules_lean_install_import_safety() -> None:
    """track_qc and extracted submodules must import cleanly without optional ML/plotting deps."""
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "torch", "torchvision", "pandas", "matplotlib",
            "scipy", "sklearn", "skimage", "ultralytics", "shapely",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked optional dep: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())

        for mod in (
            "annolid.postprocessing.track_qc_report",
            "annolid.postprocessing.track_qc_checks",
            "annolid.postprocessing.track_qc",
            "annolid.domain.tracks",
        ):
            importlib.import_module(mod)
        print("WAVE4B_TRACK_QC_LEAN_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "WAVE4B_TRACK_QC_LEAN_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 3. LOC reduction & AST silent-exception triage checks + runtime observability
# ---------------------------------------------------------------------------


def test_wave4b_loc_reductions_and_zero_broad_silent_except_pass() -> None:
    train_path = REPO_ROOT / "annolid" / "segmentation" / "dino_kpseg" / "train.py"
    tqc_path = REPO_ROOT / "annolid" / "postprocessing" / "track_qc.py"

    train_loc = len(train_path.read_text(encoding="utf-8").splitlines())
    tqc_loc = len(tqc_path.read_text(encoding="utf-8").splitlines())
    # Original sizes were 5,407 LOC (train.py) and 2,501 LOC (track_qc.py).
    assert train_loc < 4000, f"Expected train.py LOC < 4000, got {train_loc}"
    assert tqc_loc < 1500, f"Expected track_qc.py LOC < 1500, got {tqc_loc}"

    triaged_paths = (
        REPO_ROOT / "annolid" / "segmentation" / "dino_kpseg" / "train.py",
        REPO_ROOT / "annolid" / "segmentation" / "dino_kpseg" / "losses.py",
        REPO_ROOT / "annolid" / "segmentation" / "dino_kpseg" / "schedules.py",
        REPO_ROOT / "annolid" / "segmentation" / "dino_kpseg" / "tb_logging.py",
        REPO_ROOT / "annolid" / "postprocessing" / "track_qc.py",
        REPO_ROOT / "annolid" / "postprocessing" / "track_qc_checks.py",
        REPO_ROOT / "annolid" / "postprocessing" / "track_qc_report.py",
    )
    offenders: list[str] = []
    for path in triaged_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id == "Exception"
            )
            if is_pass and is_broad:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert offenders == [], f"Found remaining broad silent except-pass: {offenders}"


def test_dino_kpseg_triaged_handlers_emit_debug_logs_without_crashing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from annolid.segmentation.dino_kpseg import tb_logging, train
    from annolid.utils.logger import logger as annolid_logger

    class _FlakyWriter:
        def __init__(self) -> None:
            self.scalars: list[str] = []
            self.images: list[str] = []

        def add_scalar(self, tag: str, value: float, step: int) -> None:
            self.scalars.append(tag)

        def add_histogram(self, tag: str, values: Any, step: int) -> None:
            raise RuntimeError("simulated histogram failure")

        def add_image(self, tag: str, img: Any, step: int) -> None:
            self.images.append(tag)

    monkeypatch.setattr(
        torch.cuda,
        "empty_cache",
        lambda: (_ for _ in ()).throw(RuntimeError("simulated cuda error")),
    )

    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger=annolid_logger.name):
            train._clear_device_cache("cuda:0")
            writer = _FlakyWriter()
            logits = torch.zeros((1, 2, 4, 4), dtype=torch.float32)
            probs = torch.sigmoid(logits)
            masks = torch.zeros((1, 2, 4, 4), dtype=torch.float32)
            tb_logging.log_train_batch0_qualitative(
                writer,  # type: ignore[arg-type]
                epoch=1,
                logits=logits,
                probs=probs,
                masks=masks,
                image_batch=None,
            )
    finally:
        annolid_logger.propagate = prev_propagate

    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Failed to clear CUDA cache" in messages
    assert "Failed to log batch0 TensorBoard histograms" in messages
