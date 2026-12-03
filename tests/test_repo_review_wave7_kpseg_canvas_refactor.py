"""Wave 7C regression tests: dino_kpseg/train.py & canvas.py decompositions."""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from typing import Any

import numpy as np
import pytest
from qtpy import QtCore, QtGui, QtWidgets
import torch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
KPSEG_DIR = REPO_ROOT / "annolid" / "segmentation" / "dino_kpseg"
WIDGETS_DIR = REPO_ROOT / "annolid" / "gui" / "widgets"

WAVE7C_TOUCHED_AND_CREATED: tuple[Path, ...] = (
    KPSEG_DIR / "train.py",
    KPSEG_DIR / "cli.py",
    KPSEG_DIR / "data_setup.py",
    KPSEG_DIR / "eval_checkpoint.py",
    WIDGETS_DIR / "canvas.py",
    WIDGETS_DIR / "canvas_painting.py",
    WIDGETS_DIR / "canvas_interaction.py",
)

CANVAS_ALL_FILES: tuple[Path, ...] = (
    WIDGETS_DIR / "canvas.py",
    WIDGETS_DIR / "canvas_painting.py",
    WIDGETS_DIR / "canvas_interaction.py",
    WIDGETS_DIR / "canvas_overlays.py",
    WIDGETS_DIR / "canvas_ai_prompts.py",
    WIDGETS_DIR / "canvas_context_menu.py",
)

FORBIDDEN_CANVAS_TOP_LEVEL_IMPORTS: tuple[str, ...] = (
    "pandas",
    "matplotlib",
    "annolid.core.agent",
    "torch",
    "torchvision",
    "ultralytics",
    "scipy",
    "sklearn",
    "skimage",
    "h5py",
    "onnxruntime",
    "transformers",
    "diffusers",
    "lancedb",
    "fitz",
    "gdown",
    "tensorboard",
    "openai",
    "anthropic",
    "sounddevice",
    "librosa",
    "pyvips",
    "openslide",
    "ffpyplayer",
)


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _assert_sorted_literal_all(module_path: Path, module_obj: Any) -> list[str]:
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
    return literals


# ---------------------------------------------------------------------------
# 1. Structural invariants: __all__, re-export parity, LOC, AST safety checks
# ---------------------------------------------------------------------------


def test_wave7c_all_reexports_and_loc_reductions() -> None:
    from annolid.gui.mixins.shared_polygon_edit_mixin import SharedPolygonEditMixin
    from annolid.gui.widgets import (
        canvas,
        canvas_interaction,
        canvas_painting,
    )
    from annolid.gui.widgets.canvas_ai_prompts import CanvasAiPromptMixin
    from annolid.gui.widgets.canvas_overlays import CanvasOverlayMixin
    from annolid.segmentation.dino_kpseg import (
        cli,
        data_setup,
        eval_checkpoint,
        train,
    )

    # Sorted literal __all__ in all new modules and updated canvas.py.
    for path, mod in (
        (KPSEG_DIR / "cli.py", cli),
        (KPSEG_DIR / "data_setup.py", data_setup),
        (KPSEG_DIR / "eval_checkpoint.py", eval_checkpoint),
        (WIDGETS_DIR / "canvas_painting.py", canvas_painting),
        (WIDGETS_DIR / "canvas_interaction.py", canvas_interaction),
        (WIDGETS_DIR / "canvas.py", canvas),
    ):
        exported = _assert_sorted_literal_all(path, mod)
        assert exported, f"{path} __all__ must not be empty"

    # Re-export parity on dino_kpseg.train.
    for sym in (
        "build_arg_parser",
        "build_train_kwargs_from_args",
        "main",
        "parse_train_args",
        "resolve_output_dir",
    ):
        assert getattr(train, sym) is getattr(cli, sym), (
            f"train.{sym} must re-export cli.{sym}"
        )

    for sym in (
        "_ensure_dir",
        "_pad_collate",
        "_default_device",
        "_set_global_seed",
        "_configure_torch_threads",
        "_dinokpseg_worker_init_fn",
        "_is_oom_error",
        "_clear_device_cache",
    ):
        assert getattr(train, sym) is getattr(data_setup, sym), (
            f"train.{sym} must re-export data_setup.{sym}"
        )

    for sym in (
        "CheckpointManager",
        "ValidationResult",
        "create_checkpoint_manager",
        "evaluate_validation_epoch",
        "load_checkpoint_safe",
        "resume_head_from_checkpoint",
        "save_checkpoint_atomic",
        "update_checkpoints_and_early_stopping",
    ):
        assert getattr(train, sym) is getattr(eval_checkpoint, sym), (
            f"train.{sym} must re-export eval_checkpoint.{sym}"
        )

    # Canvas MRO & re-export parity.
    assert issubclass(canvas.Canvas, canvas_interaction.CanvasInteractionMixin)
    assert issubclass(canvas.Canvas, canvas_painting.CanvasPaintingMixin)
    assert issubclass(canvas.Canvas, CanvasAiPromptMixin)
    assert issubclass(canvas.Canvas, CanvasOverlayMixin)
    assert issubclass(canvas.Canvas, SharedPolygonEditMixin)
    assert issubclass(canvas.Canvas, QtWidgets.QWidget)

    for sym in (
        "CURSOR_DEFAULT",
        "CURSOR_POINT",
        "CURSOR_DRAW",
        "CURSOR_MOVE",
        "CURSOR_GRAB",
        "MOVE_SPEED",
        "CanvasInteractionMixin",
    ):
        assert getattr(canvas, sym) is getattr(canvas_interaction, sym)
    assert canvas.CanvasPaintingMixin is canvas_painting.CanvasPaintingMixin

    # LOC reduction invariants.
    train_loc = len((KPSEG_DIR / "train.py").read_text(encoding="utf-8").splitlines())
    canvas_loc = len(
        (WIDGETS_DIR / "canvas.py").read_text(encoding="utf-8").splitlines()
    )
    assert train_loc < 1800, f"Expected dino_kpseg/train.py < 1800 LOC, got {train_loc}"
    assert canvas_loc < 1700, f"Expected canvas.py < 1700 LOC, got {canvas_loc}"


def test_wave7c_zero_broad_silent_except_pass_zero_raw_torch_load_and_clean_canvas_imports() -> (
    None
):
    # 1. Zero broad silent except-pass across all touched/created files.
    silent_offenders: list[str] = []
    for path in WAVE7C_TOUCHED_AND_CREATED:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name)
                and node.type.id in {"Exception", "BaseException"}
            )
            is_silent_body = len(node.body) == 1 and (
                isinstance(node.body[0], ast.Pass)
                or (
                    isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and node.body[0].value.value is Ellipsis
                )
            )
            if is_broad and is_silent_body:
                silent_offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert silent_offenders == [], (
        f"Found broad silent except-pass handlers: {silent_offenders}"
    )

    # 2. Zero forbidden eager top-level imports across all canvas*.py modules.
    import_offenders: list[str] = []
    for path in CANVAS_ALL_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(FORBIDDEN_CANVAS_TOP_LEVEL_IMPORTS):
                        import_offenders.append(
                            f"{path.relative_to(REPO_ROOT)}:{alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(FORBIDDEN_CANVAS_TOP_LEVEL_IMPORTS):
                    import_offenders.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.module}"
                    )
    assert import_offenders == [], (
        f"Found forbidden eager top-level imports in canvas*.py: {import_offenders}"
    )

    # 3. Zero raw torch.load across all annolid/segmentation/dino_kpseg/*.py.
    raw_torch_load_offenders: list[str] = []
    for path in sorted(KPSEG_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                raw_torch_load_offenders.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno}"
                )
    assert raw_torch_load_offenders == [], (
        f"Found raw torch.load calls in dino_kpseg: {raw_torch_load_offenders}"
    )

    # 4. eval_checkpoint.py uses torch.inference_mode() and never calls global torch.set_grad_enabled.
    eval_src = (KPSEG_DIR / "eval_checkpoint.py").read_text(encoding="utf-8")
    assert "with torch.inference_mode():" in eval_src
    assert "set_grad_enabled(" not in eval_src


def test_canvas_new_mixins_lean_install_import_safety() -> None:
    """canvas, canvas_painting, and canvas_interaction must import without optional ML deps."""
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import os
        import sys

        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        BLOCKED = {
            "pandas", "matplotlib", "torch", "torchvision", "ultralytics",
            "scipy", "sklearn", "skimage", "transformers", "diffusers",
            "lancedb", "annolid.core.agent",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                for prefix in BLOCKED:
                    if fullname == prefix or fullname.startswith(prefix + "."):
                        raise ModuleNotFoundError(f"Blocked optional dep: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())

        for mod in (
            "annolid.gui.widgets.canvas_painting",
            "annolid.gui.widgets.canvas_interaction",
            "annolid.gui.widgets.canvas",
        ):
            importlib.import_module(mod)
        print("WAVE7C_CANVAS_LEAN_OK")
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
    assert "WAVE7C_CANVAS_LEAN_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Direct unit tests for dino_kpseg.{cli, data_setup, eval_checkpoint}
# ---------------------------------------------------------------------------


def test_dino_kpseg_cli_parser_config_merging_and_main_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.segmentation.dino_kpseg import (
        cli,
        defaults as dino_defaults,
        losses,
        train as train_mod,
    )

    parser = cli.build_arg_parser()
    parsed = parser.parse_args(
        [
            "--data",
            str(tmp_path / "data.yaml"),
            "--epochs",
            "5",
            "--batch-size",
            "4",
            "--device",
            "cpu",
            "--no-cache",
            "--no-ema",
        ]
    )
    assert parsed.epochs == 5
    assert parsed.batch == 4
    assert parsed.device == "cpu"
    assert parsed.no_cache is True
    assert parsed.use_ema is False

    # Config defaults are merged and overridden by explicit CLI flags + schedule profile.
    cfg_yaml = tmp_path / "train_cfg.yaml"
    cfg_yaml.write_text(
        "\n".join(
            [
                "head-type: relational",
                "hidden-dim: 64",
                "schedule-profile: aggressive_s",
                "seed: 42",
                "",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "run_out"
    args = cli.parse_train_args(
        [
            "--config",
            str(cfg_yaml),
            "--data",
            str(tmp_path / "data.yaml"),
            "--output",
            str(out_dir),
            "--hidden-dim",
            "96",
            "--device",
            "cpu",
        ]
    )
    assert args.head_type == "relational"
    assert args.hidden_dim == 96
    assert args.epochs == 132  # Applied by aggressive_s profile
    assert args.flat_epoch == 64
    assert args.no_aug_epoch == 12
    assert args.seed == 42

    resolved_out = cli.resolve_output_dir(args)
    assert resolved_out == out_dir.resolve()
    assert resolved_out.is_dir()

    kwargs = cli.build_train_kwargs_from_args(args, output_dir=resolved_out)
    assert kwargs["device"] == "cpu"
    assert kwargs["hidden_dim"] == 96
    assert kwargs["head_type"] == "relational"
    assert kwargs["pck_weighted_weights"] == losses.parse_weight_list(
        dino_defaults.PCK_WEIGHTED_WEIGHTS, n=4
    )
    assert kwargs["augment"].seed == 42

    captured: dict[str, Any] = {}

    def _fake_train(**kw: Any) -> Path:
        captured.update(kw)
        return resolved_out / "weights" / "best.pt"

    monkeypatch.setattr(train_mod, "train", _fake_train)
    rc = cli.main(
        [
            "--data",
            str(tmp_path / "data.yaml"),
            "--output",
            str(out_dir),
            "--epochs",
            "3",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert captured["epochs"] == 3
    assert captured["device"] == "cpu"
    assert captured["output_dir"] == resolved_out


def test_dino_kpseg_data_setup_collate_head_and_run_metadata(tmp_path: Path) -> None:
    from annolid.segmentation.dino_kpseg import data_setup
    from annolid.segmentation.dino_kpseg.model import DinoKPSEGAlignedHead

    # Variable spatial shapes are padded cleanly with accurate valid_mask & key_padding_mask.
    s0 = {
        "feats": torch.ones((8, 3, 4), dtype=torch.float32),
        "masks": torch.zeros((2, 3, 4), dtype=torch.float32),
        "coords": torch.tensor([[10.0, 12.0], [20.0, 22.0]], dtype=torch.float32),
        "coord_mask": torch.tensor([1.0, 1.0], dtype=torch.float32),
        "image": torch.full((3, 24, 32), 0.5, dtype=torch.float32),
        "image_hw": (24, 32),
        "gt_instances": [],
    }
    s1 = {
        "feats": torch.ones((8, 4, 5), dtype=torch.float32),
        "masks": torch.zeros((2, 4, 5), dtype=torch.float32),
        "image_hw": np.array([32, 40]),
        "gt_instances": [],
    }
    batch = data_setup.pad_collate([s0, s1], patch_size=8)
    assert tuple(batch["feats"].shape) == (2, 8, 4, 5)
    assert tuple(batch["masks"].shape) == (2, 2, 4, 5)
    assert tuple(batch["valid_mask"].shape) == (2, 1, 4, 5)
    assert bool(batch["valid_mask"][0, 0, 2, 3].item()) is True
    assert bool(batch["valid_mask"][0, 0, 3, 4].item()) is False
    assert bool(batch["key_padding_mask"][0, -1].item()) is True
    assert batch["image_hw"] == [(24, 32), (32, 40)]

    # Head + aligned adapter + EMA on explicit CPU device.
    head, ema_head, ema_enabled, ema_decay = data_setup.build_kpseg_head_and_ema(
        head_type_norm="conv",
        in_dim=16,
        feature_align_dim=8,
        hidden_dim=8,
        kpt_count=2,
        attn_heads=2,
        attn_layers=1,
        orientation_anchor_idx=[],
        device_str="cpu",
        use_ema=True,
        ema_decay=0.99,
    )
    assert isinstance(head, DinoKPSEGAlignedHead)
    assert ema_enabled is True
    assert ema_decay == pytest.approx(0.99)
    assert ema_head is not None
    assert all(not p.requires_grad for p in ema_head.parameters())
    assert next(head.parameters()).device.type == "cpu"

    cache_dir = data_setup.build_feature_cache_dir(
        model_name="dinov3_vits16",
        short_side=256,
        layers=(11,),
        feature_merge="concat",
        cache_root=tmp_path / "cache",
    )
    assert cache_dir.is_dir()

    src_yaml = tmp_path / "source.yaml"
    src_yaml.write_text("train: images/train\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    data_setup.write_run_config_and_dataset_snapshot(
        output_dir=run_dir,
        source_yaml=src_yaml,
        args_text="mode: train\ntask: dino_kpseg\n",
    )
    assert (run_dir / "args.yaml").read_text(encoding="utf-8").startswith("mode: train")
    assert (run_dir / "data_resolved.yaml").read_text(
        encoding="utf-8"
    ) == "train: images/train\n"


def test_dino_kpseg_eval_and_safe_checkpoint_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.segmentation.dino_kpseg import eval_checkpoint as ec
    from annolid.segmentation.dino_kpseg.model import (
        DinoKPSEGCheckpointMeta,
        DinoKPSEGHRNetHead,
    )

    # extract_image_hw across all supported batch representations.
    assert ec.extract_image_hw([(100, 200), (80, 120)], 1) == (80, 120)
    assert ec.extract_image_hw(
        (torch.tensor([64, 96]), torch.tensor([80, 128])), 0
    ) == (
        64,
        80,
    )
    assert ec.extract_image_hw(torch.tensor([[32, 48], [64, 96]]), 1) == (64, 96)
    assert ec.extract_image_hw([(100, 200)], 5) is None

    # aggregate_pose_ap_metrics.
    map50, map5095, prec, rec = ec.aggregate_pose_ap_metrics(
        det_scores=[[0.9, 0.8]],
        det_oks=[[0.98, 0.96]],
        gt_counts=[2],
        kpt_count=1,
    )
    assert map50 == pytest.approx(1.0, abs=1e-4)
    assert map5095 == pytest.approx(1.0, abs=1e-4)
    assert prec == pytest.approx(1.0)
    assert rec == pytest.approx(1.0)

    # End-to-end evaluate_validation_epoch on CPU under torch.inference_mode().
    torch.manual_seed(0)
    head = DinoKPSEGHRNetHead(in_dim=8, hidden_dim=16, num_parts=2).to("cpu")
    feats = torch.randn((1, 8, 8, 8), dtype=torch.float32)
    masks = torch.zeros((1, 2, 8, 8), dtype=torch.float32)
    masks[0, 0, 2, 4] = 1.0
    masks[0, 1, 5, 3] = 1.0
    valid_mask = torch.ones((1, 1, 8, 8), dtype=torch.bool)
    coords = torch.tensor([[[36.0, 20.0], [28.0, 44.0]]], dtype=torch.float32)
    coord_mask = torch.ones((1, 2), dtype=torch.float32)
    image = torch.full((1, 3, 64, 64), 0.25, dtype=torch.float32)
    gt_inst = np.array(
        [[36.0 / 64.0, 20.0 / 64.0, 2.0], [28.0 / 64.0, 44.0 / 64.0, 2.0]],
        dtype=np.float32,
    )
    val_loader = [
        {
            "feats": feats,
            "masks": masks,
            "valid_mask": valid_mask,
            "coords": coords,
            "coord_mask": coord_mask,
            "image": image,
            "gt_instances": [[gt_inst]],
            "image_hw": [(64, 64)],
        }
    ]
    res = ec.evaluate_validation_epoch(
        eval_head=head,
        val_loader=val_loader,
        device_str="cpu",
        epoch=1,
        epochs=2,
        kpt_count=2,
        patch_size=8,
        threshold=0.5,
        pck_thresholds=(2.0, 4.0, 8.0, 16.0),
        keypoint_names=["nose", "tail"],
        kpt_oks_sigmas=[0.05, 0.05],
        bce_type="bce",
        balanced_bce=True,
        max_pos_weight=10.0,
        focal_alpha=0.25,
        focal_gamma=2.0,
        dice_loss_weight=0.5,
        coord_loss_weight=0.1,
        coord_loss_type="smooth_l1",
        inst_loss_weight=0.0,
        obj_loss_weight=0.0,
        box_loss_weight=0.0,
        lr_canonicalize_enabled=False,
        lr_pairs=[],
        orientation_anchor_idx=[],
    )
    assert res.val_loss is not None and np.isfinite(res.val_loss)
    assert not res.dice.is_inference()
    assert not res.iou.is_inference()
    assert res.pck_summary is not None
    assert len(res.pred_overlays) == 1

    csv_row = ec.format_results_csv_row(
        epoch=1,
        train_loss_total=0.5,
        val_loss=res.val_loss,
        precision_pose_mean=res.precision_pose_mean,
        recall_pose_mean=res.recall_pose_mean,
        map50=res.map50,
        map5095=res.map5095,
        pck_vals=res.pck_vals,
        swap_rate=res.swap_rate,
        elapsed=1.25,
    )
    assert tuple(csv_row.keys()) == ec.RESULTS_CSV_FIELDNAMES

    # CheckpointManager + atomic save + safe_torch_load resume + early stopping.
    weights_dir = tmp_path / "weights"
    mgr_no_val = ec.create_checkpoint_manager(
        weights_dir=weights_dir,
        best_metric="pck@8px",
        early_stop_metric="auto",
        has_val_split=False,
        early_stop_patience=2,
        early_stop_min_delta=0.01,
        early_stop_min_epochs=1,
    )
    assert mgr_no_val.desired_best_metric == "train_loss"
    assert mgr_no_val.best_higher_is_better is False

    mgr = ec.create_checkpoint_manager(
        weights_dir=weights_dir,
        best_metric="pck@8px",
        early_stop_metric="auto",
        has_val_split=True,
        early_stop_patience=2,
        early_stop_min_delta=0.05,
        early_stop_min_epochs=2,
    )
    meta = DinoKPSEGCheckpointMeta(
        model_name="dinov3_vits16",
        short_side=64,
        layers=(11,),
        num_parts=2,
        radius_px=8.0,
        threshold=0.5,
        in_dim=8,
        hidden_dim=16,
        keypoint_names=["nose", "tail"],
        head_type="conv",
    )

    stop1, _, best1, _ = ec.update_checkpoints_and_early_stopping(
        mgr,
        epoch=1,
        head=head,
        ema_head=None,
        meta=meta,
        train_loss_total=1.0,
        val_loss=1.0,
        pck_vals={"8.0": 0.60},
        pck_weighted_weights=(1.0, 1.0, 1.0, 1.0),
    )
    assert stop1 is False
    assert best1 == pytest.approx(0.60)
    assert mgr.best_path.exists()
    assert mgr.last_path.exists()

    # Two non-improving epochs trigger early stop at epoch 3 (min_epochs=2, patience=2).
    stop2, _, _, _ = ec.update_checkpoints_and_early_stopping(
        mgr,
        epoch=2,
        head=head,
        ema_head=None,
        meta=meta,
        train_loss_total=0.9,
        val_loss=0.9,
        pck_vals={"8.0": 0.61},
        pck_weighted_weights=(1.0, 1.0, 1.0, 1.0),
    )
    assert stop2 is False
    stop3, reason3, _, _ = ec.update_checkpoints_and_early_stopping(
        mgr,
        epoch=3,
        head=head,
        ema_head=None,
        meta=meta,
        train_loss_total=0.8,
        val_loss=0.8,
        pck_vals={"8.0": 0.62},
        pck_weighted_weights=(1.0, 1.0, 1.0, 1.0),
    )
    assert stop3 is True
    assert reason3 is not None and "Early stopping triggered" in reason3

    # Verify load_checkpoint_safe / resume_head_from_checkpoint route through safe_torch_load on CPU.
    load_calls: list[tuple[Path, object]] = []
    real_safe_load = ec.safe_torch_load

    def _spy_safe_load(p: Any, map_location: object = "cpu", **kw: Any) -> Any:
        load_calls.append((Path(p), map_location))
        return real_safe_load(p, map_location=map_location, **kw)

    monkeypatch.setattr(ec, "safe_torch_load", _spy_safe_load)

    resumed_head = DinoKPSEGHRNetHead(in_dim=8, hidden_dim=16, num_parts=2).to("cpu")
    resumed_ema = DinoKPSEGHRNetHead(in_dim=8, hidden_dim=16, num_parts=2).to("cpu")
    payload = ec.resume_head_from_checkpoint(
        mgr.best_path, resumed_head, device="cpu", ema_head=resumed_ema
    )
    assert load_calls == [(mgr.best_path, "cpu")]
    assert "state_dict" in payload
    for p_src, p_dst in zip(head.parameters(), resumed_head.parameters()):
        assert torch.allclose(p_src, p_dst)


# ---------------------------------------------------------------------------
# 3. Headless offscreen Qt smoke tests for Canvas painting & interaction
# ---------------------------------------------------------------------------


def test_canvas_headless_instantiation_painting_zoom_and_transforms() -> None:
    _ensure_qapp()
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.canvas import Canvas

    canvas = Canvas()
    try:
        for sig_name in (
            "zoomRequest",
            "scrollRequest",
            "newShape",
            "selectionChanged",
            "shapeMoved",
            "drawingPolygon",
            "vertexSelected",
            "edgeSelected",
            "overlayLandmarkPairSelected",
            "behaviorOverlayChanged",
        ):
            assert hasattr(canvas, sig_name), f"Missing Canvas signal {sig_name!r}"

        # Wave 1 _adjoining_source_shape guard stays intact.
        assert canvas._has_active_ai_prompt_state() is False
        canvas._adjoining_source_shape = object()
        assert canvas._has_active_ai_prompt_state() is True
        canvas._clear_adjoining_source()
        assert canvas._has_active_ai_prompt_state() is False

        img = QtGui.QImage(160, 120, QtGui.QImage.Format_RGB32)
        img.fill(QtGui.QColor(30, 40, 50))
        canvas.loadPixmap(QtGui.QPixmap.fromImage(img))
        canvas.resize(320, 240)
        canvas.scale = 1.5

        assert canvas.sizeHint() == QtCore.QSize(240, 180)
        offset = canvas.offsetToCenter()
        assert offset.x() > 0.0 and offset.y() > 0.0
        # Round-trip widget -> image coordinate transform.
        img_pt = QtCore.QPointF(40.0, 30.0)
        widget_pt = (img_pt + offset) * canvas.scale
        back = canvas.transformPos(widget_pt)
        assert back.x() == pytest.approx(img_pt.x(), abs=1e-5)
        assert back.y() == pytest.approx(img_pt.y(), abs=1e-5)
        assert canvas.outOfPixmap(QtCore.QPointF(10.0, 10.0)) is False
        assert canvas.outOfPixmap(QtCore.QPointF(200.0, 10.0)) is True

        # Add a polygon + line preview and render paintEvent onto an offscreen QPixmap.
        poly = Shape(label="mouse", shape_type="polygon")
        poly.points = [
            QtCore.QPointF(10.0, 10.0),
            QtCore.QPointF(80.0, 10.0),
            QtCore.QPointF(80.0, 70.0),
            QtCore.QPointF(10.0, 70.0),
        ]
        poly.point_labels = [1, 1, 1, 1]
        poly.other_data = {
            "brain3d_overlay_stroke": "#ff0000",
            "brain3d_overlay_fill": "#00ff00",
        }
        orig_line_color = poly.line_color
        canvas.loadShapes([poly])

        # Also exercise drawing crosshair + line distance label in paintEvent.
        canvas.setEditing(False)
        canvas.createMode = "line"
        canvas._crosshair["line"] = True
        canvas.current = Shape(shape_type="line")
        canvas.current.points = [QtCore.QPointF(15.0, 15.0)]
        canvas.line.points = [QtCore.QPointF(15.0, 15.0), QtCore.QPointF(55.0, 45.0)]
        canvas.prevMovePoint = QtCore.QPointF(55.0, 45.0)

        target = QtGui.QPixmap(320, 240)
        target.fill(QtCore.Qt.black)
        canvas.render(target)
        assert not target.isNull()
        # Overlay stroke/fill must be restored cleanly after painting.
        assert poly.line_color == orig_line_color
        assert canvas._paint_candidate_labels is None

        # Wheel zoom (Ctrl) vs scroll (no modifier).
        zoom_events: list[int] = []
        scroll_events: list[tuple[int, object]] = []
        canvas.zoomRequest.connect(lambda d, _pt: zoom_events.append(int(d)))
        canvas.scrollRequest.connect(lambda d, o: scroll_events.append((int(d), o)))

        wheel_zoom = QtGui.QWheelEvent(
            QtCore.QPointF(50.0, 50.0),
            QtCore.QPointF(50.0, 50.0),
            QtCore.QPoint(0, 0),
            QtCore.QPoint(0, 120),
            QtCore.Qt.NoButton,
            QtCore.Qt.ControlModifier,
            QtCore.Qt.NoScrollPhase,
            False,
        )
        canvas.wheelEvent(wheel_zoom)
        assert zoom_events == [120]

        wheel_scroll = QtGui.QWheelEvent(
            QtCore.QPointF(50.0, 50.0),
            QtCore.QPointF(50.0, 50.0),
            QtCore.QPoint(0, 0),
            QtCore.QPoint(15, -30),
            QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier,
            QtCore.Qt.NoScrollPhase,
            False,
        )
        canvas.wheelEvent(wheel_scroll)
        assert len(scroll_events) == 2
        assert scroll_events[0][0] == 15
        assert scroll_events[1][0] == -30
    finally:
        canvas.close()


def test_canvas_headless_mouse_vertex_keyboard_and_debug_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ensure_qapp()
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.canvas import Canvas
    from annolid.utils.logger import logger as annolid_logger

    canvas = Canvas()
    try:
        img = QtGui.QImage(200, 200, QtGui.QImage.Format_RGB32)
        img.fill(QtGui.QColor(20, 20, 20))
        canvas.loadPixmap(QtGui.QPixmap.fromImage(img))
        canvas.resize(200, 200)
        canvas.scale = 1.0

        # Polygon creation via mousePress + mouseDoubleClick finalises shape.
        new_shape_count = 0

        def _on_new() -> None:
            nonlocal new_shape_count
            new_shape_count += 1

        canvas.newShape.connect(_on_new)
        canvas.setEditing(False)
        canvas.createMode = "polygon"

        def _click(x: float, y: float) -> None:
            ev = QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonPress,
                QtCore.QPointF(x, y),
                QtCore.Qt.LeftButton,
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoModifier,
            )
            canvas.mousePressEvent(ev)

        _click(20.0, 20.0)
        _click(100.0, 20.0)
        _click(100.0, 100.0)
        _click(20.0, 100.0)
        # Simulate second click of a double-click slightly offset from the last point;
        # mouseDoubleClickEvent trims that trailing point and closes the 4-vertex polygon.
        _click(21.0, 100.0)
        dbl = QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonDblClick,
            QtCore.QPointF(21.0, 100.0),
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier,
        )
        canvas.mouseDoubleClickEvent(dbl)
        assert new_shape_count == 1
        assert len(canvas.shapes) == 1
        poly = canvas.shapes[0]
        assert len(poly.points) == 4

        # Vertex add, move, remove, keyboard nudge, and undo/redo.
        canvas.setEditing(True)
        canvas.selectShapes([poly])
        canvas.hShape = poly
        canvas.hEdge = 1
        canvas.prevMovePoint = QtCore.QPointF(60.0, 20.0)
        assert canvas.addPointToEdge() is True
        assert len(poly.points) == 5

        canvas.hVertex = 1
        canvas.boundedMoveVertex(QtCore.QPointF(65.0, 25.0))
        assert poly.points[1].x() == pytest.approx(65.0)
        assert poly.points[1].y() == pytest.approx(25.0)

        assert canvas.removeSelectedPoint() is True
        assert len(poly.points) == 4

        # Keyboard arrow movement.
        before_x = poly.points[0].x()
        right_ev = QtGui.QKeyEvent(
            QtCore.QEvent.KeyPress,
            QtCore.Qt.Key_Right,
            QtCore.Qt.NoModifier,
        )
        canvas.keyPressEvent(right_ev)
        assert poly.points[0].x() == pytest.approx(before_x + 5.0)

        # Duplicate & Undo/Redo stack.
        canvas.storeShapes()
        canvas.duplicateSelectedShapes()
        assert len(canvas.shapes) == 2
        assert canvas.isShapeRestorable is True
        canvas.restoreShape()
        assert len(canvas.shapes) == 1
        assert canvas.isShapeRedoable is True
        canvas.redoShape()
        assert len(canvas.shapes) == 2

        # Separate overlapping polygon vertices helper.
        dup = Shape(label="dup", shape_type="polygon")
        dup.points = [QtCore.QPointF(pt) for pt in poly.points]
        assert canvas._separate_canvas_polygon_vertices(dup) is True

        # Debug logging check on guarded fallback using logger="annolid" + propagate save/restore.
        class _BadEdgeShape:
            shape_type = "polygon"

            def is_locked(self) -> bool:
                return False

            def shared_edge_id(self, _idx: int) -> str:
                raise ValueError("corrupt shared edge table")

        canvas._allow_shared_polygon_topology = True
        canvas.hShape = _BadEdgeShape()  # type: ignore[assignment]
        canvas.hEdge = 0
        prev_propagate = annolid_logger.propagate
        annolid_logger.propagate = True
        try:
            with caplog.at_level(logging.DEBUG, logger="annolid"):
                assert canvas._shared_boundary_source() == (None, None)
        finally:
            annolid_logger.propagate = prev_propagate

        assert any(
            "Failed reading shared_edge_id on shape" in rec.getMessage()
            for rec in caplog.records
        )
    finally:
        canvas.close()
