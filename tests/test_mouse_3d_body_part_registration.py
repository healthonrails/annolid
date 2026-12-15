from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from annolid.engine.cli import main as cli_main
from annolid.gui.models_registry import (
    MODEL_REGISTRY,
    validate_model_registry_entries,
)
from annolid.segmentation.ants_registration import (
    ANTsMouseAtlasRegistrar,
    ANTsRegistrationConfig,
    bridge_disconnected_mask_islands,
    compose_displacements,
    compute_jacobian_determinant,
    integrate_stationary_velocity,
    render_deformation_grid_rgb,
    render_part_overlay_rgb,
)
from annolid.segmentation.body_parts import (
    BodyPartSegmentationConfig,
    InstanceBodyPartSegmenter,
)
from annolid.segmentation.mouse_3d_atlas import (
    CAMERA_VIEW_ELEVATION_DEG,
    Mouse3DAtlas,
    Mouse3DPose,
    render_atlas_preview_rgb,
)
from annolid.segmentation.mouse_part_network import (
    MorphNetTrainConfig,
    MousePartMorphNetConfig,
    MousePartMorphNetPredictor,
    build_mouse_part_morph_net,
    count_model_parameters,
    ensure_default_morph_net_checkpoint,
    export_morph_net_onnx,
    fine_tune_mouse_part_morph_net,
    load_morph_net_checkpoint,
    save_morph_net_checkpoint,
    train_mouse_part_morph_net,
    verify_morph_net_onnx_parity,
)
from annolid.services.mouse_body_part_registration import (
    MouseBodyPartEstimationRequest,
    estimate_mouse_body_parts_on_frame,
    run_mouse_body_part_video_registration,
)
from annolid.utils.annotation_store import AnnotationStore, load_labelme_json
from annolid.utils.body_part_shapes import (
    extract_body_part_label,
    extract_body_part_parent_instance,
    is_body_part_shape_payload,
)


def _make_synthetic_mouse_frame(
    pose: Mouse3DPose,
    *,
    image_size: tuple[int, int] = (160, 160),
    granularity: str = "semantic",
):
    atlas = Mouse3DAtlas()
    rendered = atlas.render(pose, image_size=image_size, granularity=granularity)
    H, W = image_size
    rgb = np.full((H, W, 3), 225, dtype=np.uint8)
    rgb[rendered.binary_mask] = np.array([42, 42, 46], dtype=np.uint8)
    # Give pink subtle contrast to snout/ears/tail
    fine = rendered.fine_part_map
    pink_parts = (fine == 2) | (fine == 3) | (fine == 4) | (fine == 11)
    rgb[pink_parts] = np.array([150, 112, 118], dtype=np.uint8)
    return rgb, rendered


def _mask_to_poly_pts(mask: np.ndarray) -> list[list[float]]:
    cnts, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    largest = max(cnts, key=cv2.contourArea)
    return [[float(pt[0][0]), float(pt[0][1])] for pt in largest]


def _write_test_video_with_cutie_masks(
    tmp_path: Path,
    *,
    num_frames: int = 4,
    use_store_only: bool = False,
) -> tuple[Path, Path]:
    video_path = tmp_path / "cutie_mouse_clip.avi"
    ann_dir = tmp_path / "cutie_mouse_clip"
    ann_dir.mkdir(parents=True, exist_ok=True)
    H, W = 160, 160

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 15.0, (W, H))
    assert writer.isOpened()

    store = AnnotationStore.for_frame_path(ann_dir / "cutie_mouse_clip_000000000.json")
    try:
        for fidx in range(num_frames):
            pose = Mouse3DPose(
                yaw_deg=15.0 + fidx * 6.0,
                elevation_deg=90.0,
                spine_bend=0.12 * fidx,
                tail_length_ratio=0.90,
                tx=-0.04 + 0.02 * fidx,
            )
            rgb, rendered = _make_synthetic_mouse_frame(pose, image_size=(H, W))
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

            poly = _mask_to_poly_pts(rendered.binary_mask)
            payload = {
                "version": "5.1.0",
                "flags": {},
                "shapes": [
                    {
                        "label": "mouse_1",
                        "points": poly,
                        "group_id": 1,
                        "shape_type": "polygon",
                        "flags": {},
                        "description": "CutieMask",
                    }
                ],
                "imagePath": f"cutie_mouse_clip_{fidx:09d}.png",
                "imageData": None,
                "imageHeight": H,
                "imageWidth": W,
            }
            if use_store_only:
                rec = dict(payload)
                rec["frame"] = fidx
                store.put_frame(fidx, rec)
            else:
                (ann_dir / f"cutie_mouse_clip_{fidx:09d}.json").write_text(
                    json.dumps(payload), encoding="utf-8"
                )
    finally:
        writer.release()

    return video_path, ann_dir


# ---------------------------------------------------------------------------
# 1. 3D Mouse Atlas tests
# ---------------------------------------------------------------------------


def test_mouse_3d_atlas_multiview_and_no_antialias_label_bleed() -> None:
    atlas = Mouse3DAtlas()
    for view, elev in CAMERA_VIEW_ELEVATION_DEG.items():
        rendered = atlas.render(
            Mouse3DPose(elevation_deg=elev),
            image_size=(96, 96),
            granularity="fine",
        )
        assert rendered.binary_mask.any(), f"Empty render for view={view}"
        # Fine IDs must strictly be within 0..11 (no anti-aliased intermediate artifacts)
        unique_ids = set(int(v) for v in np.unique(rendered.fine_part_map))
        assert unique_ids.issubset(set(range(0, 12)))
        assert "nose" in rendered.keypoints_2d
        assert "tail_base" in rendered.keypoints_2d
        # In straight top-down view, left and right ears must both be visible & balanced
        if view == "top":
            le = int(np.count_nonzero(rendered.fine_part_map == 3))
            re = int(np.count_nonzero(rendered.fine_part_map == 4))
            assert le > 0 and re > 0
            assert abs(le - re) <= 2

    preview_rgb = render_atlas_preview_rgb(rendered)
    assert preview_rgb.shape == (96, 96, 3)
    assert preview_rgb.dtype == np.uint8


def test_mouse_3d_atlas_granularities_and_random_sample() -> None:
    atlas = Mouse3DAtlas()
    for gran, expected_len in (
        ("coarse", 3),
        ("coarse_limbs", 4),
        ("semantic", 5),
        ("fine", 11),
    ):
        r = atlas.render(Mouse3DPose(), image_size=(64, 64), granularity=gran)
        assert len(r.part_names) == expected_len
        assert r.part_probs.shape == (expected_len, 64, 64)
        # Soft probabilities inside mask sum to ~1
        fg_sum = r.part_probs.sum(axis=0)[r.binary_mask]
        assert np.allclose(fg_sum, 1.0, atol=1e-3)

    rng = np.random.default_rng(123)
    syn_atlas, syn_rgb = atlas.sample_random_training_example(
        rng, image_size=(64, 64), granularity="semantic", camera_view="auto"
    )
    assert syn_rgb.shape == (64, 64, 3)
    assert syn_rgb.dtype == np.uint8
    assert syn_atlas.binary_mask.any()


# ---------------------------------------------------------------------------
# 2. ANTs-inspired SyN diffeomorphic registration tests
# ---------------------------------------------------------------------------


def test_diffeomorphic_svf_scaling_and_squaring_invertibility() -> None:
    H, W = 48, 48
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vel = np.stack(
        [
            1.8 * np.sin(2.0 * np.pi * yy / H) * np.sin(np.pi * xx / W),
            1.6 * np.sin(np.pi * yy / H) * np.sin(2.0 * np.pi * xx / W),
        ],
        axis=0,
    ).astype(np.float32)

    phi = integrate_stationary_velocity(vel, steps=5)
    phi_inv = integrate_stationary_velocity(-vel, steps=5)
    jac = compute_jacobian_determinant(phi)
    assert float(jac.min()) > 0.25, "Smooth SVF warp must be fold-free (det J > 0)"

    comp = compose_displacements(phi, phi_inv)
    # Interior round-trip composition error should be tiny (< 0.15 px)
    interior_err = np.hypot(comp[0, 6:-6, 6:-6], comp[1, 6:-6, 6:-6])
    assert float(interior_err.mean()) < 0.15


@pytest.mark.parametrize(
    "case_name,pose,view_hint,min_dice",
    [
        (
            "straight_top",
            Mouse3DPose(yaw_deg=35.0, elevation_deg=90.0, tail_length_ratio=0.95),
            "top",
            0.90,
        ),
        (
            "curved_c_top",
            Mouse3DPose(
                yaw_deg=-120.0,
                elevation_deg=90.0,
                spine_bend=0.85,
                head_yaw=0.30,
                tail_curl=-0.95,
                tail_length_ratio=0.90,
            ),
            "top",
            0.85,
        ),
        (
            "no_tail_top",
            Mouse3DPose(
                yaw_deg=15.0,
                elevation_deg=90.0,
                spine_bend=-0.35,
                tail_length_ratio=0.0,
            ),
            "top",
            0.84,
        ),
        (
            "side_view",
            Mouse3DPose(
                yaw_deg=5.0, elevation_deg=0.0, spine_arch=0.30, tail_length_ratio=0.85
            ),
            "side",
            0.85,
        ),
    ],
)
def test_ants_3d_mouse_registration_accuracy_and_fold_free(
    case_name: str,
    pose: Mouse3DPose,
    view_hint: str,
    min_dice: float,
) -> None:
    rgb, gt = _make_synthetic_mouse_frame(pose, image_size=(160, 160))
    registrar = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(camera_view=view_hint, granularity="semantic")
    )
    out = registrar.register_instance(rgb, gt.binary_mask, instance_label=case_name)
    assert out is not None
    crop, res = out
    assert res.metrics.dice_final >= min_dice
    assert res.metrics.folded_pixel_ratio <= 0.01
    assert res.metrics.min_jacobian > 0.0
    assert res.work_part_probs.shape == (5, *crop.work_mask.shape)
    # Probabilities outside Cutie mask must be strictly zero
    assert float(res.work_part_probs[:, ~crop.work_mask].max()) == 0.0

    # Diagnostic visualizations render cleanly
    overlay = render_part_overlay_rgb(
        crop.work_rgb, crop.work_mask, res.part_names, res.work_part_probs
    )
    grid_img = render_deformation_grid_rgb(
        res.displacement_xy, res.jacobian_det, res.square_fixed_mask
    )
    assert overlay.shape == crop.work_rgb.shape
    assert grid_img.shape == (240, 240, 3)


def test_ants_registration_polarity_override_flips_heading() -> None:
    rgb, gt = _make_synthetic_mouse_frame(
        Mouse3DPose(yaw_deg=20.0, elevation_deg=90.0, tail_length_ratio=0.0)
    )
    r_keep = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            camera_view="top",
            tail_mode="exclude",
            polarity_override="keep",
            syn_iterations=(8, 6),
        )
    )
    r_flip = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            camera_view="top",
            tail_mode="exclude",
            polarity_override="flip",
            syn_iterations=(8, 6),
        )
    )
    out_keep = r_keep.register_instance(rgb, gt.binary_mask)
    out_flip = r_flip.register_instance(rgb, gt.binary_mask)
    assert out_keep is not None and out_flip is not None
    yaw_diff = abs(
        (
            (out_flip[1].fitted_pose.yaw_deg - out_keep[1].fitted_pose.yaw_deg + 180.0)
            % 360.0
        )
        - 180.0
    )
    assert yaw_diff > 120.0


# ---------------------------------------------------------------------------
# 3. Small neural network (MousePartMorphNet) tests
# ---------------------------------------------------------------------------


def test_mouse_part_morph_net_presets_train_save_load_and_predict(
    tmp_path: Path,
) -> None:
    for preset, max_params in (
        ("micro", 110_000),
        ("balanced", 240_000),
        ("high_detail", 420_000),
    ):
        cfg = MousePartMorphNetConfig.from_preset(preset)
        model = build_mouse_part_morph_net(cfg)
        n_params = count_model_parameters(model)
        assert 20_000 < n_params < max_params

    # Train a tiny micro model on CPU (with one synthetic Cutie adaptation crop!)
    rgb_adapt, gt_adapt = _make_synthetic_mouse_frame(
        Mouse3DPose(yaw_deg=0.0, elevation_deg=90.0, tail_length_ratio=0.85),
        image_size=(128, 128),
    )
    ckpt_path = tmp_path / "micro_morph.pt"
    report = train_mouse_part_morph_net(
        MorphNetTrainConfig(
            model_config=MousePartMorphNetConfig.from_preset(
                "micro", granularity="semantic", camera_view="top"
            ),
            num_train_samples=24,
            num_val_samples=8,
            epochs=2,
            batch_size=8,
            device="cpu",
            cutie_adaptation_crops=[(rgb_adapt, gt_adapt.binary_mask)],
            save_path=ckpt_path,
        )
    )
    assert ckpt_path.is_file()
    assert report.device_used == "cpu"
    assert report.checkpoint_size_kb < 600.0
    assert report.num_cutie_adapted == 1
    assert len(report.history) == 2

    # Reload via safe_torch_load & run inference strictly inside Cutie mask
    predictor = MousePartMorphNetPredictor.from_checkpoint(ckpt_path, device="cpu")
    pred_out = predictor.predict_instance(rgb_adapt, gt_adapt.binary_mask)
    assert pred_out is not None
    crop, res = pred_out
    assert res.work_part_probs.shape == (5, *crop.work_mask.shape)
    assert float(res.work_part_probs[:, ~crop.work_mask].max()) == 0.0

    # Verify integration through InstanceBodyPartSegmenter in morph_net & atlas_hybrid modes
    for mode_name in ("morph_net", "atlas_hybrid"):
        seg = InstanceBodyPartSegmenter(
            BodyPartSegmentationConfig(
                mode=mode_name,
                atlas_camera_view="top",
                atlas_granularity="semantic",
                atlas_syn_iterations=(6, 4),
                morph_net_checkpoint=str(ckpt_path),
                device="cpu",
            )
        )
        preds = seg.segment_frame(rgb_adapt, {"mouse_1": gt_adapt.binary_mask})[
            "mouse_1"
        ]
        assert len(preds) >= 2
        # Verify mutual exclusion inside parent mask
        union_area = 0
        combined = np.zeros_like(gt_adapt.binary_mask, dtype=bool)
        for pred in preds.values():
            fm = pred.to_full_mask(*gt_adapt.binary_mask.shape)
            assert not np.any(fm & (~gt_adapt.binary_mask))
            assert not np.any(fm & combined)
            combined |= fm
            union_area += int(np.count_nonzero(fm))
        assert union_area > 0


# ---------------------------------------------------------------------------
# 4. Service layer, AnnotationStore dual storage, Model Registry & CLI tests
# ---------------------------------------------------------------------------


def test_video_registration_service_and_cli_with_annotation_store(
    tmp_path: Path,
) -> None:
    validate_model_registry_entries(MODEL_REGISTRY)
    assert any(m.identifier == "body_part_mouse_3d_atlas" for m in MODEL_REGISTRY)

    video_path, ann_dir = _write_test_video_with_cutie_masks(
        tmp_path, num_frames=3, use_store_only=True
    )
    out_json = tmp_path / "reg_report.json"

    rc = cli_main(
        [
            "register-mouse-parts",
            str(video_path),
            "--annotations",
            str(ann_dir),
            "--method",
            "atlas_3d_syn",
            "--camera-view",
            "top",
            "--granularity",
            "semantic",
            "--work-size",
            "64",
            "--syn-iters-coarse",
            "8",
            "--syn-iters-fine",
            "6",
            "--emit-keypoints",
            "--export-csv",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["frames_processed"] == 3
    assert report["parts_emitted"] >= 9
    assert report["keypoints_emitted"] >= 15
    assert float(report["mean_registration_dice"]) >= 0.85
    assert report["tracking_csv"] and Path(report["tracking_csv"]).is_file()

    # Verify AnnotationStore round-trip preserves Cutie parent + canonical body-part metadata
    frame0_payload = load_labelme_json(ann_dir / "cutie_mouse_clip_000000000.json")
    shapes = frame0_payload["shapes"]
    bp_shapes = [s for s in shapes if is_body_part_shape_payload(s)]
    kp_shapes = [s for s in shapes if s.get("shape_type") == "point"]
    parent_shapes = [
        s
        for s in shapes
        if not is_body_part_shape_payload(s) and s.get("shape_type") == "polygon"
    ]
    assert len(parent_shapes) == 1
    assert len(bp_shapes) >= 3
    assert len(kp_shapes) >= 5
    for s in bp_shapes:
        assert s["flags"]["is_body_part"] is True
        assert extract_body_part_parent_instance(s) == "mouse_1"
        assert extract_body_part_label(s) in {"head", "snout", "ear", "torso", "tail"}

    # Verify CLI train-mouse-part-net writes checkpoint + report JSON
    ckpt_cli = tmp_path / "cli_morph.pt"
    train_report_json = tmp_path / "cli_train_report.json"
    rc_train = cli_main(
        [
            "train-mouse-part-net",
            "--preset",
            "micro",
            "--granularity",
            "coarse",
            "--camera-view",
            "top",
            "--train-samples",
            "16",
            "--val-samples",
            "8",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "-o",
            str(ckpt_cli),
            "--out-json",
            str(train_report_json),
        ]
    )
    assert rc_train == 0
    assert ckpt_cli.is_file()
    assert train_report_json.is_file()


def test_frame_estimation_service_returns_diagnostics_and_shapes() -> None:
    rgb, gt = _make_synthetic_mouse_frame(
        Mouse3DPose(yaw_deg=10.0, elevation_deg=90.0, tail_length_ratio=0.9)
    )
    res = estimate_mouse_body_parts_on_frame(
        rgb,
        {"mouse_1": gt.binary_mask},
        request=MouseBodyPartEstimationRequest(
            method="atlas_3d_syn",
            camera_view="top",
            granularity="semantic",
            work_size=64,
            syn_iterations=(8, 6),
            emit_estimated_keypoints=True,
        ),
        render_diagnostics=True,
    )
    assert "mouse_1" in res.instances
    est = res.instances["mouse_1"]
    assert est.part_overlay_rgb is not None and est.part_overlay_rgb.ndim == 3
    assert est.atlas_preview_rgb is not None and est.atlas_preview_rgb.ndim == 3
    assert est.deformation_grid_rgb is not None and est.deformation_grid_rgb.ndim == 3
    assert len(res.all_part_shapes) >= 3
    assert len(res.all_keypoint_shapes) >= 5


# ---------------------------------------------------------------------------
# 5. Headless GUI Studio & Canvas Context Menu tests
# ---------------------------------------------------------------------------


def test_mouse_body_part_studio_dialog_and_canvas_apply_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("HOME", str(tmp_path))

    from qtpy import QtCore, QtWidgets

    from annolid.gui.mixins.annotation_shape_loader import materialize_label_shapes
    from annolid.gui.mixins.workflow_actions_mixin import WorkflowActionsMixin
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.canvas_context_menu import build_canvas_context_menu
    from annolid.gui.widgets.mouse_body_part_studio_dialog import (
        MouseBodyPartStudioDialog,
    )
    from annolid.utils.qt2cv import numpy_to_qimage

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    rgb, gt = _make_synthetic_mouse_frame(
        Mouse3DPose(yaw_deg=0.0, elevation_deg=90.0, tail_length_ratio=0.9),
        image_size=(140, 140),
    )
    poly_pts = _mask_to_poly_pts(gt.binary_mask)
    parent_shape = Shape(label="mouse_1", shape_type="polygon", group_id=1)
    for x, y in poly_pts:
        parent_shape.addPoint(QtCore.QPointF(x, y))
    parent_shape.close()

    class _FakeCanvas(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.shapes = [parent_shape]
            self.selectedShapes = [parent_shape]
            self.selectedShapesCopy = []
            self.shapesBackups: list = []

        def storeShapes(self) -> None:
            self.shapesBackups.append(list(self.shapes))

        def _icon(self, _name: str):
            return self.style().standardIcon(QtWidgets.QStyle.SP_FileIcon)

        def _ensure_action_icon(self, *_args, **_kwargs) -> None:
            return None

    class _FakeWindow(WorkflowActionsMixin):
        def __init__(self) -> None:
            self.image = numpy_to_qimage(rgb)
            self.canvas = _FakeCanvas()
            self.video_file = None
            self.video_results_folder = None
            self.dirty = False

        def tr(self, text: str) -> str:
            return text

        def _materialize_label_shapes(self, shapes):
            return materialize_label_shapes(shapes)

        def loadShapes(self, shapes, replace=True) -> None:
            if replace:
                self.canvas.shapes = list(shapes)
            else:
                self.canvas.shapes.extend(shapes)
            self.canvas.storeShapes()

        def setDirty(self) -> None:
            self.dirty = True

        def statusBar(self):
            return None

    win = _FakeWindow()

    # 1. Context menu exposes 3D Mouse Body-Part estimation when a Cutie polygon is selected
    ctx_menu = build_canvas_context_menu(win.canvas, win)
    action_texts = [a.text() for a in ctx_menu.actions()]
    assert any("Estimate Mouse Body Parts" in t for t in action_texts)

    # 2. Studio dialog loads canvas instance, runs estimation, renders 4-panel preview & applies to canvas
    dlg = MouseBodyPartStudioDialog(main_window=win, initial_instance_label="mouse_1")
    assert dlg.instance_combo.currentData() == "mouse_1"
    # Render pure-Qt training curve widget both empty and populated
    dlg.curve_widget.set_history(
        [
            {
                "train_loss": 1.8,
                "val_loss": 1.6,
                "val_dice": 0.45,
                "val_sil_dice": 0.80,
            },
            {
                "train_loss": 1.2,
                "val_loss": 1.1,
                "val_dice": 0.68,
                "val_sil_dice": 0.90,
            },
        ]
    )
    dlg.curve_widget.repaint()

    # Drive synchronous result into dialog preview + canvas apply path
    frame_res = estimate_mouse_body_parts_on_frame(
        rgb,
        {"mouse_1": gt.binary_mask},
        request=MouseBodyPartEstimationRequest(
            method="atlas_3d_syn",
            camera_view="top",
            granularity="semantic",
            work_size=64,
            syn_iterations=(6, 4),
            emit_estimated_keypoints=True,
        ),
        render_diagnostics=True,
    )
    dlg.applyToCanvasRequested.connect(win.apply_estimated_mouse_body_parts_to_canvas)
    dlg._on_preview_finished(frame_res)
    assert dlg.apply_canvas_btn.isEnabled()
    assert "Mask Dice" in dlg.metrics_text.toPlainText()
    assert "Polarity Margin / Cue" in dlg.metrics_text.toPlainText()
    assert dlg.auto_bootstrap_cb.isChecked() is True

    dlg._on_apply_to_canvas_clicked()
    app.processEvents()

    assert win.dirty is True
    assert (
        len(win.canvas.shapesBackups) >= 2
    )  # Pre-apply undo baseline + post-apply state
    added_parts = [s for s in win.canvas.shapes if is_body_part_shape_payload(s)]
    added_kps = [
        s
        for s in win.canvas.shapes
        if getattr(s, "shape_type", "") == "point"
        and getattr(s, "description", "") == "Mouse3DAtlasKeypoint"
    ]
    assert len(added_parts) >= 3
    assert len(added_kps) >= 5
    for part_sh in added_parts:
        assert part_sh.flags.get("is_body_part") is True
        assert extract_body_part_parent_instance(part_sh) == "mouse_1"

    # Re-applying replaces prior predicted parts cleanly without duplication
    count_before = len(win.canvas.shapes)
    dlg._on_apply_to_canvas_clicked()
    assert len(win.canvas.shapes) == count_before

    dlg.close()
    app.processEvents()


def test_rearing_huddled_tailless_and_velocity_polarity_disambiguation() -> None:
    atlas = Mouse3DAtlas()

    # 1. Foreshortened rearing/huddled mouse (no tail, fat compact silhouette + RGB ear/snout contrast)
    rearing_pose = Mouse3DPose(
        yaw_deg=-120.0,
        elevation_deg=85.0,
        body_elongation=0.58,
        body_width_scale=1.20,
        spine_arch=0.65,
        head_pitch=0.45,
        tail_length_ratio=0.0,
    )
    r_rear = atlas.render(
        rearing_pose,
        image_size=(160, 160),
        granularity="semantic",
        compute_sdf=False,
        compute_probs=False,
    )
    rgb_rear = np.full((160, 160, 3), 210, dtype=np.uint8)
    rgb_rear[r_rear.binary_mask] = (45, 45, 50)
    ear_snout = (
        (r_rear.fine_part_map == 2)
        | (r_rear.fine_part_map == 3)
        | (r_rear.fine_part_map == 4)
    )
    rgb_rear[ear_snout] = (195, 130, 138)

    reg_rear = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            camera_view="top",
            granularity="semantic",
            work_size=72,
            syn_iterations=(8, 6),
        )
    )
    out_rear = reg_rear.register_instance(rgb_rear, r_rear.binary_mask)
    assert out_rear is not None
    _, res_rear = out_rear
    yaw_err_rear = abs(
        ((res_rear.fitted_pose.yaw_deg - (-120.0) + 180.0) % 360.0) - 180.0
    )
    assert yaw_err_rear <= 25.0
    assert res_rear.metrics.dice_final >= 0.80
    assert res_rear.metrics.polarity_ambiguous is False
    assert res_rear.metrics.polarity_cue_used == "rgb_taper"

    # 2. Tailless flat-color mouse moving briskly in (-135 deg) direction -> velocity resolves polarity
    walk_pose = Mouse3DPose(
        yaw_deg=-135.0,
        elevation_deg=90.0,
        body_elongation=0.68,
        tail_length_ratio=0.0,
    )
    r_walk = atlas.render(
        walk_pose,
        image_size=(160, 160),
        granularity="semantic",
        compute_sdf=False,
        compute_probs=False,
    )
    rgb_flat = np.full((160, 160, 3), 120, dtype=np.uint8)
    reg_walk = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            camera_view="top",
            granularity="semantic",
            work_size=72,
            syn_iterations=(8, 6),
        )
    )
    out_walk = reg_walk.register_instance(
        rgb_flat, r_walk.binary_mask, velocity_xy=(-12.0, -12.0)
    )
    assert out_walk is not None
    _, res_walk = out_walk
    yaw_err_walk = abs(
        ((res_walk.fitted_pose.yaw_deg - (-135.0) + 180.0) % 360.0) - 180.0
    )
    assert yaw_err_walk <= 20.0
    assert res_walk.metrics.polarity_cue_used == "motion"
    assert res_walk.metrics.polarity_ambiguous is False

    # 3. Perfectly symmetric flat-color oval with zero cues -> flags polarity_ambiguous=True
    yy, xx = np.ogrid[:160, :160]
    oval = (((xx - 80.0) / 26.0) ** 2 + ((yy - 80.0) / 20.0) ** 2) <= 1.0
    reg_sym = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            camera_view="top",
            granularity="semantic",
            work_size=64,
            syn_iterations=(6, 4),
        )
    )
    out_sym = reg_sym.register_instance(rgb_flat, oval)
    assert out_sym is not None
    _, res_sym = out_sym
    assert res_sym.metrics.polarity_ambiguous is True
    assert res_sym.metrics.polarity_margin < 0.035


def test_bidirectional_anchor_polarity_consensus_on_huddled_start_video(
    tmp_path: Path,
) -> None:
    """Video starting huddled/tailless on frames 0-1 then walking left with tail on frames 2-4."""
    video_path = tmp_path / "huddled_then_walk.mp4"
    ann_dir = tmp_path / "huddled_then_walk"
    ann_dir.mkdir()

    H, W = 160, 220
    atlas = Mouse3DAtlas()
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (W, H)
    )
    store = AnnotationStore(ann_dir / f"{ann_dir.name}_annotations.ndjson")

    # Frames 0-1: symmetric tailless oval at x=140 (zero tail/RGB cues);
    # Frames 2-4: mouse uncurls facing LEFT (180 deg) with visible tail and walks left!
    yy, xx = np.ogrid[:H, :W]
    for fidx in range(5):
        rgb = np.full((H, W, 3), 185, dtype=np.uint8)
        if fidx <= 1:
            mask = (((xx - 142.0) / 24.0) ** 2 + ((yy - 80.0) / 18.0) ** 2) <= 1.0
        else:
            cx_norm = ((142.0 - 16.0 * (fidx - 1)) - 0.5 * W) / (0.5 * W)
            pose = Mouse3DPose(
                yaw_deg=180.0,
                elevation_deg=90.0,
                tail_length_ratio=0.92,
                tx=cx_norm,
                ty=0.0,
                scale=0.88,
            )
            rendered = atlas.render(
                pose,
                image_size=(H, W),
                granularity="coarse",
                compute_sdf=False,
                compute_probs=False,
            )
            mask = rendered.binary_mask
        rgb[mask] = (50, 50, 55)
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        cnts, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        poly = [
            [float(pt[0][0]), float(pt[0][1])] for pt in max(cnts, key=cv2.contourArea)
        ]
        store.put_frame(
            fidx,
            {
                "frame": fidx,
                "version": "5.0.0",
                "flags": {},
                "imagePath": f"{ann_dir.name}_{fidx:09d}.png",
                "imageData": None,
                "imageHeight": H,
                "imageWidth": W,
                "shapes": [
                    {
                        "label": "mouse_1",
                        "points": poly,
                        "group_id": 1,
                        "shape_type": "polygon",
                        "flags": {},
                        "visible": True,
                        "description": "CutieMask",
                    }
                ],
            },
        )
    writer.release()

    report = run_mouse_body_part_video_registration(
        video_path,
        annotation_dir=ann_dir,
        request=MouseBodyPartEstimationRequest(
            method="atlas_3d_syn",
            camera_view="top",
            granularity="coarse",
            work_size=64,
            syn_iterations=(6, 4),
        ),
        persist_json=False,
    )
    assert report["frames_processed"] == 5
    assert report["polarity_anchor_frame"] is not None
    assert int(report["polarity_anchor_frame"]) >= 2

    # Frame 0 (initially huddled symmetric blob) must inherit LEFT-facing polarity from anchor!
    pl0 = load_labelme_json(ann_dir / f"{ann_dir.name}_000000000.json")
    part_cx: dict[str, float] = {}
    for s in pl0["shapes"]:
        if is_body_part_shape_payload(s):
            lbl = extract_body_part_label(s)
            pts = np.asarray(s["points"], dtype=np.float64)
            part_cx[lbl] = float(pts[:, 0].mean())
    assert "head" in part_cx and "torso" in part_cx
    assert part_cx["head"] < part_cx["torso"]


def test_morph_net_onnx_export_parity_and_pure_onnxruntime_inference(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    cfg = MousePartMorphNetConfig.from_preset(
        "micro", granularity="coarse", camera_view="top"
    )
    ckpt_pt = tmp_path / "micro_coarse.pt"
    onnx_path = tmp_path / "micro_coarse.onnx"
    train_mouse_part_morph_net(
        MorphNetTrainConfig(
            model_config=cfg,
            num_train_samples=16,
            num_val_samples=8,
            epochs=2,
            batch_size=8,
            device="cpu",
            save_path=ckpt_pt,
        )
    )
    model, meta = load_morph_net_checkpoint(ckpt_pt, device="cpu")
    exported = export_morph_net_onnx(
        model, onnx_path, metadata=meta, verify_parity=True
    )
    assert exported.is_file()
    assert (exported.with_name(f"{exported.name}.meta.json")).is_file()
    assert verify_morph_net_onnx_parity(model, exported) < 3e-3

    pred_pt = MousePartMorphNetPredictor.from_checkpoint(ckpt_pt, device="cpu")
    pred_ort = MousePartMorphNetPredictor.from_checkpoint(exported, device="cpu")
    assert pred_pt.backend == "torch"
    assert pred_ort.backend == "onnxruntime"

    pose = Mouse3DPose(yaw_deg=35.0, elevation_deg=90.0, tail_length_ratio=0.90)
    rgb, gt = _make_synthetic_mouse_frame(pose, granularity="coarse")
    res_pt = pred_pt.predict_instance(
        rgb, gt.binary_mask, instance_label="mouse_1", velocity_xy=(8.0, 5.0)
    )
    res_ort = pred_ort.predict_instance(
        rgb, gt.binary_mask, instance_label="mouse_1", velocity_xy=(8.0, 5.0)
    )
    assert res_pt is not None and res_ort is not None
    _, reg_pt = res_pt
    _, reg_ort = res_ort
    assert reg_ort.part_names == reg_pt.part_names
    max_prob_diff = float(
        np.max(np.abs(reg_pt.work_part_probs - reg_ort.work_part_probs))
    )
    assert max_prob_diff < 1e-3
    assert reg_ort.metrics.polarity_cue_used in {"tail", "motion"}

    # Prove pure ONNX Runtime inference executes with ZERO torch import in a clean subprocess
    import subprocess
    import sys

    sub_code = (
        "import sys, numpy as np\n"
        "from annolid.segmentation.mouse_part_network import MousePartMorphNetPredictor\n"
        f"p = MousePartMorphNetPredictor.from_checkpoint({str(exported)!r}, device='cpu')\n"
        "rgb = np.full((96, 96, 3), 180, dtype=np.uint8)\n"
        "m = np.zeros((96, 96), dtype=bool); m[30:66, 20:76] = True\n"
        "out = p.predict_instance(rgb, m)\n"
        "assert out is not None and p.backend == 'onnxruntime'\n"
        "assert 'torch' not in sys.modules, 'torch unexpectedly imported during ONNX inference'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Pure ONNX subprocess failed: {proc.stderr}"


def test_morph_net_auto_bootstrap_default_checkpoint_provisioning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANNOLID_MORPH_CACHE_DIR", str(tmp_path / "morph_cache"))

    # Bootstrap a compact cached default checkpoint on first call
    p1 = ensure_default_morph_net_checkpoint(
        preset="micro",
        granularity="coarse",
        camera_view="top",
        device="cpu",
        num_train_samples=16,
        num_val_samples=8,
        epochs=2,
        batch_size=8,
    )
    assert p1.is_file()
    assert p1.parent == (tmp_path / "morph_cache")
    mtime1 = p1.stat().st_mtime_ns

    # Second call reuses the cached file immediately without retraining
    p2 = ensure_default_morph_net_checkpoint(
        preset="micro",
        granularity="coarse",
        camera_view="top",
        device="cpu",
    )
    assert p2 == p1
    assert p2.stat().st_mtime_ns == mtime1

    # InstanceBodyPartSegmenter in morph_net mode with checkpoint=None auto-discovers it!
    seg = InstanceBodyPartSegmenter(
        BodyPartSegmentationConfig(
            mode="morph_net",
            atlas_granularity="coarse",
            atlas_camera_view="top",
            morph_net_checkpoint=None,
            morph_net_preset="micro",
            auto_bootstrap_morph_net=True,
            device="cpu",
        )
    )
    rgb, gt = _make_synthetic_mouse_frame(
        Mouse3DPose(yaw_deg=15.0, elevation_deg=90.0, tail_length_ratio=0.9),
        granularity="coarse",
    )
    preds = seg.segment_instance(rgb, "mouse_1", gt.binary_mask)
    assert preds
    assert seg.config.morph_net_checkpoint == str(p1)


# ---------------------------------------------------------------------------
# 6. Upgraded Atlas / ANTs SyN+ / MorphNet v2 / Paper Benchmark tests
# ---------------------------------------------------------------------------


def test_mouse_3d_atlas_rearing_pitch_and_oblique_upright_turntable() -> None:
    atlas = Mouse3DAtlas()
    # Upright bipedal rearing should place the nose clearly above the tail base (-y)
    rear = atlas.render(
        Mouse3DPose(
            yaw_deg=20.0,
            elevation_deg=25.0,
            body_pitch_deg=55.0,
            tail_length_ratio=0.75,
        ),
        image_size=(96, 96),
        granularity="semantic",
    )
    assert rear.binary_mask.any()
    assert rear.keypoints_2d["nose"][1] < rear.keypoints_2d["tail_base"][1] - 8.0

    # Left-facing oblique view (cos(yaw) < 0) must stay upright (turntable flip, not 2D upside-down roll)
    left_oblique = atlas.render(
        Mouse3DPose(
            yaw_deg=170.0,
            elevation_deg=20.0,
            body_pitch_deg=35.0,
            tail_length_ratio=0.80,
        ),
        image_size=(96, 96),
        granularity="fine",
    )
    assert left_oblique.binary_mask.any()
    # Dorsal head/ears must stay above ventral/posterior tail base
    assert (
        left_oblique.keypoints_2d["nose"][1] < left_oblique.keypoints_2d["tail_base"][1]
    )
    assert (
        left_oblique.keypoints_2d["nose"][0] < left_oblique.keypoints_2d["tail_base"][0]
    )


def test_ants_syn_plus_occlusion_bridge_rgb_and_topology_refinement() -> None:
    pose = Mouse3DPose(
        yaw_deg=10.0,
        elevation_deg=90.0,
        spine_bend=0.15,
        tail_length_ratio=0.92,
    )
    rgb, gt = _make_synthetic_mouse_frame(pose, image_size=(160, 160))
    # Simulate a cage wire bar slicing the torso into disconnected mask islands
    occluded_mask = gt.binary_mask.copy()
    occluded_rgb = rgb.copy()
    occluded_mask[:, 77:83] = False
    occluded_rgb[:, 77:83] = np.array([15, 15, 18], dtype=np.uint8)

    n_before, _ = cv2.connectedComponents(occluded_mask.astype(np.uint8))
    bridged = bridge_disconnected_mask_islands(occluded_mask)
    n_after, _ = cv2.connectedComponents(bridged.astype(np.uint8))
    assert n_before >= 3  # bg + >=2 islands
    assert n_after == 2  # bg + 1 unified bridged mask

    reg = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            camera_view="top",
            granularity="semantic",
            work_size=80,
            syn_iterations=(10, 6),
            bridge_occluded_islands=True,
            enable_rgb_syn=True,
            refine_anatomy_topology=True,
        )
    )
    out = reg.register_instance(occluded_rgb, occluded_mask, instance_label="wire_m1")
    assert out is not None
    crop, res = out
    # Strict parent-mask containment: wire-bar gap must stay strictly zero!
    assert float(res.work_part_probs[:, ~crop.work_mask].max()) == 0.0
    assert res.metrics.folded_pixel_ratio <= 0.02
    assert res.metrics.dice_final >= 0.72
    # Anterior snout/head must lie to the right of tail (+x for yaw=10 deg)
    pred_id = np.where(crop.work_mask, np.argmax(res.work_part_probs, axis=0) + 1, 0)
    head_xs = np.where((pred_id == 1) | (pred_id == 2))[1]
    tail_xs = np.where(pred_id == 5)[1]
    assert head_xs.size > 0 and tail_xs.size > 0
    assert float(head_xs.mean()) > float(tail_xs.mean())


def test_morph_net_v2_aspp_head_modes_fp32_buffers_and_few_shot_finetuning(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from annolid.utils.safe_torch_load import safe_torch_load

    for mode in ("dual_gated", "svf_only", "direct_only"):
        cfg = MousePartMorphNetConfig.from_preset(
            "micro", granularity="semantic", camera_view="auto"
        )
        cfg.use_aspp = True
        cfg.head_mode = mode
        model = build_mouse_part_morph_net(cfg)
        x = torch.zeros(2, cfg.in_channels, cfg.input_size, cfg.input_size)
        out = model(x)
        assert out["logits"].shape == (2, 6, cfg.input_size, cfg.input_size)
        assert out["warped_mask"].shape == (2, 1, cfg.input_size, cfg.input_size)
        assert out["disp_norm"].shape == (2, 2, cfg.input_size, cfg.input_size)
        assert out["polarity_logit"].shape == (2,)
        assert model.predict_polarity_logit(x).shape == (2,)

    # Verify FP16 checkpoint save preserves full FP32 buffers (id_grid, atlas_probs, svf_gauss)
    cfg_v2 = MousePartMorphNetConfig.from_preset(
        "micro", granularity="semantic", camera_view="auto"
    )
    m_v2 = build_mouse_part_morph_net(cfg_v2)
    fp16_ckpt = tmp_path / "morph_v2_fp16.pt"
    save_morph_net_checkpoint(m_v2, fp16_ckpt, fp16=True)
    raw = safe_torch_load(str(fp16_ckpt), map_location="cpu")
    sd = raw["state_dict"]
    assert sd["stn.id_grid"].dtype == torch.float32
    assert sd["atlas_probs"].dtype == torch.float32
    assert sd["atlas_mask"].dtype == torch.float32
    assert sd["svf_gauss_x"].dtype == torch.float32
    assert sd["svf_gauss_y"].dtype == torch.float32
    # Conv weights (ndim >= 2) are compact FP16
    assert any(
        v.dtype == torch.float16
        for k, v in sd.items()
        if k not in {"stn.id_grid", "atlas_probs", "atlas_mask"}
    )

    # Few-shot fine-tuning with 3D Atlas replay + upright rearing gravity cue check
    samples = []
    for yaw in (0.0, 45.0, -40.0, 120.0):
        rgb, gt = _make_synthetic_mouse_frame(
            Mouse3DPose(yaw_deg=yaw, elevation_deg=90.0, tail_length_ratio=0.88),
            image_size=(128, 128),
            granularity="semantic",
        )
        samples.append((rgb, gt.binary_mask, gt.part_map))

    ft_ckpt = tmp_path / "morph_v2_ft.pt"
    ft_model, ft_rep = fine_tune_mouse_part_morph_net(
        samples,
        val_samples=samples[:2],
        base_checkpoint=fp16_ckpt,
        epochs=2,
        batch_size=4,
        atlas_replay_samples=4,
        device="cpu",
        save_path=ft_ckpt,
    )
    assert ft_ckpt.is_file()
    assert ft_rep.num_cutie_adapted == 4
    assert ft_rep.num_synthetic_train == 4
    assert len(ft_rep.history) == 2

    # Upright rearing gravity cue in oblique view
    pred = MousePartMorphNetPredictor(ft_model, device="cpu")
    rgb_r, gt_r = _make_synthetic_mouse_frame(
        Mouse3DPose(
            yaw_deg=15.0,
            elevation_deg=25.0,
            body_pitch_deg=55.0,
            tail_length_ratio=0.0,
        ),
        image_size=(128, 128),
        granularity="semantic",
    )
    out_r = pred.predict_instance(rgb_r, gt_r.binary_mask, camera_view="oblique")
    assert out_r is not None
    assert out_r[1].work_part_probs.shape[0] == 5


def test_body_part_benchmark_metrics_stats_supervised_unet_and_exports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl_cache"))

    from annolid.segmentation.body_part_benchmark import (
        bootstrap_ci,
        compute_failure_detection_auroc,
        compute_foreground_entropy_uncertainty,
        compute_pairwise_significance,
        compute_selective_miou_curve,
        evaluate_method_on_samples,
        format_benchmark_latex_tables,
        format_benchmark_markdown_tables,
        fuse_body_part_posteriors_bayesian,
        generate_publication_figures,
        generate_synthetic_benchmark_samples,
        holm_bonferroni_adjust,
        make_ants_syn_predictor,
        mcnemar_exact_p,
        paired_wilcoxon_p,
        train_supervised_roi_unet_baseline,
        write_body_part_benchmark_artifacts,
    )

    samples = generate_synthetic_benchmark_samples(num_per_scenario=2, seed=7)
    assert len(samples) == 6

    # Statistical helpers sanity checks
    mean_v, lo_v, hi_v = bootstrap_ci([0.4, 0.5, 0.6, 0.7], n_boot=200)
    assert 0.4 <= lo_v <= mean_v <= hi_v <= 0.7
    p_w = paired_wilcoxon_p(
        [0.80, 0.82, 0.79, 0.85, 0.81, 0.83, 0.80, 0.84],
        [0.40, 0.42, 0.39, 0.45, 0.41, 0.43, 0.40, 0.44],
    )
    assert p_w < 0.05
    adj = holm_bonferroni_adjust([0.005, 0.03, 0.25])
    assert adj[0] == pytest.approx(0.015)
    assert adj[1] == pytest.approx(0.06)
    assert adj[2] == pytest.approx(0.25)
    assert mcnemar_exact_p([True] * 12, [False] * 12) < 0.001
    assert mcnemar_exact_p([True, False], [True, False]) == 1.0

    # Bayesian entropy-gated fusion + epistemic JSD & Active-QC AUROC checks
    toy_m = np.ones((16, 16), dtype=bool)
    p_sharp = np.full((5, 16, 16), 0.025, dtype=np.float32)
    p_sharp[1] = 0.90
    p_flat = np.full((5, 16, 16), 0.20, dtype=np.float32)
    fused_p, unc_val = fuse_body_part_posteriors_bayesian(p_sharp, p_flat, toy_m)
    assert fused_p.shape == (5, 16, 16)
    assert int(np.argmax(fused_p[:, 8, 8])) == 1
    assert 0.0 < unc_val < 1.0
    assert compute_foreground_entropy_uncertainty(
        p_sharp, toy_m
    ) < compute_foreground_entropy_uncertainty(p_flat, toy_m)
    auc_v = compute_failure_detection_auroc([0.9, 0.8, 0.2, 0.1], [0.2, 0.3, 0.8, 0.9])
    assert auc_v == pytest.approx(1.0)
    sel_c = compute_selective_miou_curve([0.9, 0.8, 0.2, 0.1], [0.2, 0.3, 0.8, 0.9])
    assert sel_c["80%"] > sel_c["100%"]

    # Evaluate ANTs SyN+ & Supervised ROI U-Net baseline on synthetic samples
    pred_syn, rst_syn = make_ants_syn_predictor(work_size=64, syn_iterations=(6, 4))
    res_syn = evaluate_method_on_samples(
        samples[:4],
        pred_syn,
        method_id="ants_syn_plus",
        display_name="ANTs 3D-Atlas SyN+ (Ours, 0-shot)",
        family="zero_shot_reg",
        reset_between_scenarios=rst_syn,
    )
    assert res_syn.sem5_miou > 0.35
    assert res_syn.containment_violation_px == 0

    unet = train_supervised_roi_unet_baseline(
        samples[:4],
        val_samples=samples[4:6],
        input_size=48,
        channels=(8, 16, 24, 32),
        epochs=2,
        batch_size=2,
        device="cpu",
        seed=7,
    )
    assert unet.num_parameters > 10_000
    res_unet = evaluate_method_on_samples(
        samples[:4],
        lambda s: (
            np.where(
                s.inst_mask,
                np.argmax(unet.predict_probs(s.rgb, s.inst_mask), axis=0) + 1,
                0,
            ).astype(np.uint8),
            0.0,
        ),
        method_id="sup_unet_small_n4",
        display_name="Supervised ROI U-Net (N=4)",
        family="supervised",
        num_labeled_instances=4,
        num_parameters=unet.num_parameters,
        model_size_kb=unet.model_size_kb,
        train_seconds=unet.train_seconds,
    )

    sig = compute_pairwise_significance(
        [res_syn, res_unet], reference_method_id="ants_syn_plus"
    )
    assert len(sig) == 1
    assert sig[0]["comparator"] == "sup_unet_small_n4"

    report = {
        "schema_version": 1,
        "device": "cpu",
        "eval_suite_summary": "Synthetic unit test suite",
        "main_comparison": [res_syn.to_dict(), res_unet.to_dict()],
        "significance_tests": sig,
        "label_efficiency": [
            {
                **res_unet.to_dict(),
                "series": "Supervised ROI U-Net (Matched ~200K, Scratch)",
            }
        ],
        "ood_generalization": [
            {
                "method_id": "ants_syn_plus",
                "display_name": res_syn.display_name,
                "short_name": "ANTs SyN+",
                "in_domain_sem5": res_syn.sem5_miou,
                "ood_macro_sem5": res_syn.sem5_miou,
                "per_scenario_sem5": res_syn.per_scenario_sem5,
            }
        ],
        "ablations": [res_syn.to_dict()],
        "indomain_val_comparison": [res_syn.to_dict()],
    }
    md_text = format_benchmark_markdown_tables(report)
    tex_text = format_benchmark_latex_tables(report)
    assert "Table 1 — Main Method Comparison" in md_text
    assert "Table 6 — Held-Out In-Domain Validation" in md_text
    assert "Table 7 — Uncertainty Calibration" in md_text
    assert "\\toprule" in tex_text and "\\bottomrule" in tex_text

    artifacts = write_body_part_benchmark_artifacts(report, tmp_path / "bench_out")
    for p in artifacts.values():
        assert Path(p).is_file()

    figs = generate_publication_figures(report, tmp_path / "bench_out")
    assert "fig0_png" in figs and Path(figs["fig0_png"]).is_file()
    assert "fig1_png" in figs and Path(figs["fig1_png"]).is_file()
    assert "fig4_png" in figs and Path(figs["fig4_png"]).is_file()
    assert "fig6_png" in figs and Path(figs["fig6_png"]).is_file()

    # Verify CLI help parser registration for benchmark-body-parts
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["benchmark-body-parts", "--help"])
    assert exc_info.value.code == 0


def test_thin_tail_area_preserving_and_zero_hole_work_probs() -> None:
    """Thin 2px tails must survive 300x140 -> 64x64 downsampling with zero-hole work_probs."""
    from annolid.segmentation.ants_registration import (
        _build_square_mapping,
        _crop_mask_to_square_area_preserving,
        _fill_uncovered_work_probs,
    )

    mask = np.zeros((300, 140), dtype=bool)
    # Elliptical body + long 2-px wide posterior tail
    cv2.ellipse(mask.view(np.uint8), (70, 95), (28, 52), 0.0, 0.0, 360.0, 1, -1)
    mask[145:278, 69:71] = True
    tail_region = np.zeros_like(mask)
    tail_region[155:278, 69:71] = True

    mapping = _build_square_mapping(mask, square_size=64, pad_ratio=0.24)
    sq_m = _crop_mask_to_square_area_preserving(mask, mapping, threshold=0.15)
    # Tail extends down into bottom rows of the 64x64 canvas; must remain connected & non-empty
    assert int(np.count_nonzero(sq_m[40:, :])) >= 8

    # Construct a work_probs tensor with a zero-sum gap on the distal tail tip
    work_probs = np.zeros((5, 300, 140), dtype=np.float32)
    work_probs[3, mask] = 1.0  # torso on body
    work_probs[3, 145:220, 69:71] = 0.0
    work_probs[4, 145:220, 69:71] = 1.0  # tail on proximal half
    work_probs[:, 220:278, 69:71] = 0.0  # simulate zero-sum distal tip before fix

    filled = _fill_uncovered_work_probs(work_probs, mask)
    fg_sums = filled.sum(axis=0)[mask]
    assert float(fg_sums.min()) == pytest.approx(1.0, abs=1e-4)
    assert float(filled[:, ~mask].max()) == 0.0
    # Distal tail tip must inherit nearest valid tail class (idx 4), never default to head (idx 0)!
    distal_pred = np.argmax(filled[:, 220:278, 69:71], axis=0)
    assert np.all(distal_pred == 4)


def test_bayesian_moe_no_zero_veto_and_noncontiguous_temporal_reset() -> None:
    """Bayesian MoE prevents geometric zero-veto on fine ears & resets state on frame jumps."""
    from annolid.segmentation.body_part_benchmark import (
        BodyPartEvalSample,
        evaluate_method_on_samples,
        fuse_body_part_posteriors_bayesian,
    )

    m = np.ones((16, 16), dtype=bool)
    p_nn = np.full((5, 16, 16), 0.025, dtype=np.float32)
    p_nn[2] = 0.90  # sharp neural ear detection
    p_syn = np.full((5, 16, 16), 0.025, dtype=np.float32)
    p_syn[0] = 0.92  # SyN puts head here and near-zero ear
    p_syn[2] = 1e-4

    f_moe, u_moe = fuse_body_part_posteriors_bayesian(p_nn, p_syn, m, pool_mode="moe")
    f_log, u_log = fuse_body_part_posteriors_bayesian(
        p_nn, p_syn, m, beta=1.25, pool_mode="log_opinion"
    )
    assert int(np.argmax(f_moe[:, 8, 8])) == 2  # MoE preserves sharp neural ear!
    assert float(f_moe[2, 8, 8]) > float(f_log[2, 8, 8]) + 0.25
    assert 0.0 < u_moe < 1.0 and 0.0 < u_log < 1.0

    # Verify evaluate_method_on_samples resets across backward/gapped frames within a scenario
    def _mk(fid: int) -> BodyPartEvalSample:
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        im = np.zeros((32, 32), dtype=bool)
        im[8:24, 8:24] = True
        gt = np.where(im, 4, 0).astype(np.uint8)
        return BodyPartEvalSample(
            scenario="clip_a",
            frame_id=fid,
            instance_id="mouse_1",
            camera_view="top",
            rgb=rgb,
            inst_mask=im,
            gt_semantic=gt,
        )

    resets = {"count": 0}

    def _reset() -> None:
        resets["count"] += 1

    # Frames: 0 -> 1 -> 2 (contiguous, 1 initial reset), then 25 -> 18 (jump + backward = 2 more!)
    samples = [_mk(0), _mk(1), _mk(2), _mk(25), _mk(18)]
    evaluate_method_on_samples(
        samples,
        lambda s: (s.gt_semantic.copy(), 0.0, 0.1),
        method_id="dummy",
        display_name="Dummy",
        family="test",
        reset_between_scenarios=_reset,
    )
    assert resets["count"] == 3


def test_ants_syn_tailless_rearing_no_phantom_tail_and_3d_projection() -> None:
    """Upright oblique rearing mouse with no tail gets upright head & zero phantom tail."""
    atlas = Mouse3DAtlas()
    rear_pose = Mouse3DPose(
        yaw_deg=0.0,
        elevation_deg=42.0,
        azimuth_deg=35.0,
        body_pitch_deg=60.0,
        spine_arch=0.35,
        head_pitch=0.20,
        tail_length_ratio=0.0,
        body_elongation=0.82,
        body_width_scale=1.10,
    )
    rendered = atlas.render(
        rear_pose,
        image_size=(160, 160),
        granularity="semantic",
        compute_sdf=False,
        compute_probs=False,
    )
    rgb = np.full((160, 160, 3), 205, dtype=np.uint8)
    rgb[rendered.binary_mask] = (45, 45, 50)
    ear_snout = (
        (rendered.fine_part_map == 2)
        | (rendered.fine_part_map == 3)
        | (rendered.fine_part_map == 4)
    )
    rgb[ear_snout] = (195, 130, 138)

    reg = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            camera_view="oblique",
            granularity="semantic",
            work_size=72,
            syn_iterations=(8, 6),
        )
    )
    out = reg.register_instance(rgb, rendered.binary_mask)
    assert out is not None
    crop, res = out
    fg = crop.work_mask
    assert float(res.work_part_probs.sum(axis=0)[fg].min()) == pytest.approx(
        1.0, abs=1e-3
    )
    pred = np.where(fg, np.argmax(res.work_part_probs, axis=0) + 1, 0)
    # Zero phantom tail pixels on compact tailless upright rearing silhouette
    assert int(np.count_nonzero(pred == 5)) == 0
    # Head centroid must be above torso centroid (smaller y in image coordinates)
    head_m = (pred >= 1) & (pred <= 3)
    torso_m = pred == 4
    assert np.any(head_m) and np.any(torso_m)
    assert float(np.nonzero(head_m)[0].mean()) < float(np.nonzero(torso_m)[0].mean())


def test_fig5_qualitative_panel_normalizes_legacy_capacity_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fig5_qualitative_panel column titles normalize legacy 1.2M labels to 1.49M."""
    from matplotlib.axes import Axes

    from annolid.segmentation.body_part_benchmark_plots import (
        _normalize_capacity_label,
        generate_publication_figures,
    )

    assert (
        _normalize_capacity_label("Sup 1.2M+Aug\n(N=200)") == "Sup 1.49M+Aug\n(N=200)"
    )
    assert (
        _normalize_capacity_label("Supervised ROI U-Net (Large ~1.2M, N=200)")
        == "Supervised ROI U-Net (Large 1.49M, N=200)"
    )

    seen_titles: list[str] = []
    orig_set_title = Axes.set_title

    def _capture_title(self, label, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen_titles.append(str(label))
        return orig_set_title(self, label, *args, **kwargs)

    monkeypatch.setattr(Axes, "set_title", _capture_title)
    panel = np.zeros((16, 16, 3), dtype=np.uint8)
    created = generate_publication_figures(
        report={},
        output_dir=tmp_path,
        qualitative_rows=[
            {
                "label": "Arena",
                "panels": {
                    "Input": panel,
                    "Sup 1.2M+Aug\n(N=200)": panel,
                },
            }
        ],
    )
    assert "fig5_png" in created
    assert Path(created["fig5_png"]).is_file()
    assert "Sup 1.49M+Aug\n(N=200)" in seen_titles
    assert all("1.2M" not in title for title in seen_titles)


def test_morphnet_predictor_reset_temporal_state_clears_winning_candidate_idx() -> None:
    """reset_temporal_state() clears both heading cache and winning candidate index."""
    cfg = MousePartMorphNetConfig(preset="micro")
    model = build_mouse_part_morph_net(cfg)
    pred = MousePartMorphNetPredictor(model, device="cpu")
    pred._last_heading_by_instance[1] = (1.0, 0.0)
    pred._last_winning_candidate_idx = 3

    pred.reset_temporal_state()

    assert pred._last_heading_by_instance == {}
    assert pred._last_winning_candidate_idx == 0


def test_ants_syn_discrete_diffeomorphic_barrier_eliminates_folding() -> None:
    """Discrete barrier projection guarantees strictly positive det(I + grad u) > 0."""
    from annolid.segmentation.ants_registration import (
        _enforce_discrete_diffeomorphic_barrier,
    )

    S = 64
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    # Construct a deliberately folded displacement field (sharp opposing spike)
    u_folded = np.zeros((2, S, S), dtype=np.float32)
    u_folded[0] = 6.0 * np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / 10.0)
    u_folded[1] = -5.5 * np.exp(-((xx - 34.0) ** 2 + (yy - 30.0) ** 2) / 10.0)
    assert float(np.min(compute_jacobian_determinant(u_folded))) <= 0.0

    u_clean, projected = _enforce_discrete_diffeomorphic_barrier(u_folded, min_det=0.05)
    assert projected is True
    jac_clean = compute_jacobian_determinant(u_clean)
    assert float(np.min(jac_clean)) > 0.05
    assert float(np.mean(jac_clean <= 0.0)) == 0.0

    # End-to-end registrar on a ragged synthetic silhouette must produce 0.000% folding
    rgb, rendered = _make_synthetic_mouse_frame(
        Mouse3DPose(yaw_deg=35.0, spine_bend=0.65, tail_length_ratio=0.0),
        image_size=(160, 160),
    )
    rng = np.random.default_rng(7)
    ragged = rendered.binary_mask.copy()
    # Carve jagged boundary notches mimicking noisy SAM 2.1 masks
    edge = ragged & (cv2.erode(ragged.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
    ragged[edge & (rng.random(ragged.shape) < 0.35)] = False
    reg = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            work_size=64, pyramid_sizes=(32, 64), syn_iterations=(10, 8)
        )
    )
    res_pair = reg.register_instance(rgb, ragged, crop_size=128)
    assert res_pair is not None
    _crop, reg_res = res_pair
    assert reg_res.metrics.folded_pixel_ratio == 0.0
    assert reg_res.metrics.min_jacobian > 0.0


def test_morph_net_displacement_rotation_jacobian_invariance() -> None:
    """Inverse-rotating a displacement field preserves det(I + grad u) across angles."""
    import math
    from annolid.segmentation.mouse_part_network import _rotate_square_array

    S = 64
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    cx = cy = 0.5 * (S - 1)
    dx_rot = 0.25 * (xx - cx) + 0.10 * (yy - cy)
    dy_rot = -0.05 * (xx - cx) + 0.20 * (yy - cy)
    expected_det = 1.5050

    for rot_deg in (30.0, 45.0, 90.0, -60.0):
        rad = math.radians(-rot_deg)
        cr, sr = math.cos(rad), math.sin(rad)
        dx_r = _rotate_square_array(cr * dx_rot + sr * dy_rot, -rot_deg)
        dy_r = _rotate_square_array(-sr * dx_rot + cr * dy_rot, -rot_deg)
        det_j = compute_jacobian_determinant(np.stack([dx_r, dy_r], axis=0))
        assert abs(float(np.mean(det_j[20:44, 20:44])) - expected_det) < 0.01


def test_morph_net_dual_scale_trunk_zoom_and_v4_augmentations() -> None:
    """Dual-scale trunk zoom isolates long tails and preserves 0 px leakage + polarity aug."""
    from annolid.segmentation.mouse_part_network import _extract_trunk_zoom_mask
    from annolid.segmentation.mouse_part_network_training import (
        _augment_photometric_domain,
        _maybe_strip_tail_for_trunk_zoom,
    )

    rgb, rendered = _make_synthetic_mouse_frame(
        Mouse3DPose(yaw_deg=15.0, tail_length_ratio=1.15, tail_curl=0.15),
        image_size=(200, 200),
    )
    split = _extract_trunk_zoom_mask(rendered.binary_mask)
    assert split is not None
    trunk_m, tail_m = split
    assert np.array_equal(trunk_m | tail_m, rendered.binary_mask)
    assert not np.any(trunk_m & tail_m)

    cfg = MousePartMorphNetConfig.from_preset("micro", camera_view="auto")
    model = build_mouse_part_morph_net(cfg)
    pred = MousePartMorphNetPredictor(model, device="cpu", dual_scale_trunk_zoom=True)
    out = pred.predict_instance(rgb, rendered.binary_mask, crop_size=160)
    assert out is not None
    crop_obj, res = out
    assert res.work_part_probs.shape[0] == len(cfg.part_names)
    # Zero containment leakage outside work_mask
    assert float(res.work_part_probs[:, ~crop_obj.work_mask].max()) == 0.0
    # Complete foreground support inside work_mask
    fg_sum = res.work_part_probs.sum(axis=0)[crop_obj.work_mask]
    assert float(np.min(fg_sum)) > 0.99

    # Polarity inversion & tailless crop helper
    rng = np.random.default_rng(11)
    inv_rgb = _augment_photometric_domain(
        rgb, rng, polarity_invert_prob=1.0, bg_washout_prob=0.0
    )
    assert inv_rgb is not None and inv_rgb.shape == rgb.shape
    m_notail, p_notail = _maybe_strip_tail_for_trunk_zoom(
        rendered.binary_mask,
        rendered.part_map,
        cfg.part_names,
        rng,
        prob=1.0,
    )
    tail_id = list(cfg.part_names).index("tail") + 1
    assert not np.any(p_notail == tail_id)
    assert int(m_notail.sum()) < int(rendered.binary_mask.sum())


def test_production_atlas_hybrid_uses_bayesian_moe_and_orientation_uncertainty(
    tmp_path: Path,
) -> None:
    """Production atlas_hybrid forwards camera_view and uses Bayesian MoE with valid confidence."""
    from annolid.segmentation.body_part_benchmark_metrics import (
        compute_orientation_aware_uncertainty,
    )

    cfg = MousePartMorphNetConfig.from_preset("micro", camera_view="auto")
    model = build_mouse_part_morph_net(cfg)
    ckpt = tmp_path / "micro_test.pt"
    save_morph_net_checkpoint(model, ckpt)

    rgb, rendered = _make_synthetic_mouse_frame(
        Mouse3DPose(
            yaw_deg=0.0, elevation_deg=45.0, body_pitch_deg=55.0, tail_length_ratio=0.0
        ),
        image_size=(160, 160),
    )
    seg = InstanceBodyPartSegmenter(
        BodyPartSegmentationConfig(
            mode="atlas_hybrid",
            atlas_camera_view="oblique",
            atlas_work_size=64,
            atlas_syn_iterations=(6, 4),
            morph_net_checkpoint=str(ckpt),
            device="cpu",
        )
    )
    preds = seg.segment_frame(
        rgb,
        {"mouse": rendered.binary_mask},
    )
    assert preds
    last_reg = seg._last_registration_by_instance["mouse"]
    assert 0.0 <= last_reg.metrics.confidence <= 1.0
    assert last_reg.metrics.folded_pixel_ratio == 0.0

    # Orientation-aware Active-QC uncertainty flags ambiguous polarity & poor warp fit
    p_sharp = np.zeros((5, 16, 16), dtype=np.float32)
    p_sharp[0] = 0.92
    p_sharp[1:] = 0.02
    m_sq = np.ones((16, 16), dtype=bool)
    u_confident = compute_orientation_aware_uncertainty(
        p_sharp, m_sq, polarity_margin=0.60, sil_dice=0.92
    )
    u_ambiguous = compute_orientation_aware_uncertainty(
        p_sharp, m_sq, polarity_margin=0.01, sil_dice=0.55
    )
    assert u_ambiguous > u_confident + 0.15


def test_mujoco_skinned_mouse_and_rat_v2_cpu_renderers() -> None:
    """Bundled MuJoCo+Blender mouse and Rat v2 digital twins render cleanly on pure CPU."""
    from annolid.simulation.mouse_mujoco_atlas import (
        MuJoCoSkinnedMouseRenderer,
        RatV2SkinnedRenderer,
    )

    # Rat species atlas proportion swap
    rat_atlas = Mouse3DAtlas(species="rat")
    assert rat_atlas.species == "rat"
    assert rat_atlas.BASE_TAIL_LENGTH > Mouse3DAtlas(species="mouse").BASE_TAIL_LENGTH

    # Long-Evans Rat v2 GLB CPU renderer (zero MuJoCo required)
    rat_ren = RatV2SkinnedRenderer()
    rat_crops = rat_ren.generate_rat_eval_dataset(
        num_samples=2, image_size=(128, 128), seed=42
    )
    assert len(rat_crops) == 2
    for c in rat_crops:
        assert c.rgb.shape == (128, 128, 3)
        assert int(c.binary_mask.sum()) > 100
        assert set(np.unique(c.semantic_part_map).tolist()) >= {0, 1, 4}

    # MuJoCo + Blender Mouse CPU renderer (optional mujoco extra)
    pytest.importorskip("mujoco")
    mouse_ren = MuJoCoSkinnedMouseRenderer()
    mouse_crops = mouse_ren.generate_mujoco_physics_dataset(
        tasks=("open_field",),
        strains=("agouti",),
        camera_views=("top",),
        frames_per_combo=1,
        image_size=(128, 128),
        seed=42,
    )
    assert len(mouse_crops) >= 1
    mc0 = mouse_crops[0]
    assert mc0.rgb.shape == (128, 128, 3)
    assert int(mc0.binary_mask.sum()) > 100
    assert len(mc0.keypoints_2d) == 14
    assert set(np.unique(mc0.semantic_part_map).tolist()) >= {0, 1, 2, 3, 4}


def test_round1_simplex_fallback_rat_lbs_direct_no_svf_and_episode_diversity() -> None:
    """Regression coverage for Proposition 1 fallback, 41-bone Rat LBS, direct_no_svf, and MuJoCo episodes."""
    from annolid.segmentation.ants_registration import _fill_uncovered_work_probs
    from annolid.segmentation.body_part_benchmark_metrics import (
        compute_fixed_threshold_failure_auroc,
        compute_risk_coverage_aurc,
    )
    from annolid.segmentation.mouse_part_network import (
        MousePartMorphNetConfig,
        MousePartMorphNetPredictor,
        build_mouse_part_morph_net,
    )
    from annolid.simulation.mouse_mujoco_atlas import (
        MuJoCoSkinnedMouseRenderer,
        RatV2SkinnedRenderer,
    )

    # 1. Zero-overlap pullback uniform-simplex fallback (Proposition 1)
    m = np.zeros((12, 12), dtype=bool)
    m[3:9, 3:9] = True
    empty_probs = np.zeros((5, 12, 12), dtype=np.float32)
    filled = _fill_uncovered_work_probs(empty_probs, m)
    assert np.allclose(filled[:, m].sum(axis=0), 1.0, atol=1e-5)
    assert np.allclose(filled[:, m], 0.2, atol=1e-5)
    assert np.all(filled[:, ~m] == 0.0)

    # 2. Fixed-threshold failure AUROC & AURC
    u_vals = [0.9, 0.8, 0.2, 0.1]
    s_vals = [0.2, 0.4, 0.8, 0.9]
    assert (
        compute_fixed_threshold_failure_auroc(u_vals, s_vals, failure_threshold=0.50)
        == 1.0
    )
    aurc = compute_risk_coverage_aurc(u_vals, s_vals)
    assert aurc is not None and 0.0 < aurc < 0.5

    # 3. True 41-bone Rat v2 LBS bind-pose exactness, limb articulation, and UV textures
    rat_ren = RatV2SkinnedRenderer()
    assert rat_ren.num_joints == 41
    assert set(rat_ren.coat_textures.keys()) == {"black_hooded", "cinnamon", "gray"}
    v_bind_lbs = rat_ren._articulate_rat_verts()
    assert float(np.max(np.abs(v_bind_lbs - rat_ren.verts_bind))) < 1e-5
    v_trot = rat_ren._articulate_rat_verts(
        gait_phase=1.2, spine_bend=0.4, head_yaw=0.25
    )
    limb_mask = np.isin(rat_ren.vert_fine_id, [7, 8, 9, 10])
    assert (
        float(
            np.max(
                np.linalg.norm(
                    v_trot[limb_mask] - rat_ren.verts_bind[limb_mask], axis=1
                )
            )
        )
        > 0.005
    )

    # 4. Genuinely warp-free direct_no_svf + batched COV parity vs sequential COV
    pytest.importorskip("torch")
    cfg_ns = MousePartMorphNetConfig(head_mode="direct_no_svf", use_polarity_head=True)
    net_ns = build_mouse_part_morph_net(cfg_ns)
    pred_batch = MousePartMorphNetPredictor(
        net_ns, device="cpu", compute_diagnostics=False, batch_orientations=True
    )
    pred_seq = MousePartMorphNetPredictor(
        net_ns, device="cpu", compute_diagnostics=True, batch_orientations=False
    )
    atlas = Mouse3DAtlas()
    rr = atlas.render(
        Mouse3DPose(yaw_deg=35.0, elevation_deg=90.0),
        image_size=(128, 128),
        granularity="semantic",
    )
    rgb = np.full((128, 128, 3), 120, dtype=np.uint8)
    rgb[rr.binary_mask] = (45, 48, 52)
    out_b = pred_batch.predict_instance(rgb, rr.binary_mask)
    out_s = pred_seq.predict_instance(rgb, rr.binary_mask)
    assert out_b is not None and out_s is not None
    assert np.allclose(out_b[1].work_part_probs, out_s[1].work_part_probs, atol=1e-4)
    assert np.all(out_b[1].displacement_xy == 0.0)
    assert out_b[1].square_atlas_rigid is None

    # 5. MuJoCo multi-episode randomization produces distinct trajectories
    pytest.importorskip("mujoco")
    mren = MuJoCoSkinnedMouseRenderer()
    ep_crops = mren.generate_mujoco_physics_dataset(
        tasks=("open_field",),
        strains=("agouti",),
        camera_views=("top",),
        frames_per_combo=2,
        episodes_per_assay=2,
        randomize_episodes=True,
        morph_jitter=0.08,
        image_size=(96, 96),
        seed=123,
    )
    assert len(ep_crops) == 2
    assert ep_crops[0].metadata["episode_id"] != ep_crops[1].metadata["episode_id"]
    p0 = np.array(ep_crops[0].keypoints_3d["nose"])
    p1 = np.array(ep_crops[1].keypoints_3d["nose"])
    assert float(np.linalg.norm(p0 - p1)) > 0.02


def test_mujoco_model_cache_prevents_aliasing_and_exports_orientation_qc() -> None:
    """Verify bounded identity cache prevents id(model) aliasing and Active-QC export."""
    import annolid.segmentation.body_part_benchmark_metrics as bbm
    from annolid.simulation.mouse_mujoco_atlas import MuJoCoSkinnedMouseRenderer

    assert "compute_orientation_aware_uncertainty" in bbm.__all__

    class _DummyModel:
        def __init__(self, nbody: int) -> None:
            self.nbody = nbody
            self.nsite = 14
            self.ngeom = 20
            self.nq = 26

    ren = MuJoCoSkinnedMouseRenderer()
    entries = []
    for i in range(12):
        dm = _DummyModel(10 + i)
        e = ren._get_model_cache_entry(dm)
        e["body_ids"]["m0"] = {"root": i}
        entries.append((dm, e))
    # Bounded LRU cache keeps <= 8 strong refs, preventing memory leaks and id recycling
    assert len(ren._model_cache) <= 8
    # Same live object still hits cleanly
    assert ren._get_model_cache_entry(entries[-1][0])["body_ids"]["m0"]["root"] == 11
    # Distinct object with identical shape attributes never aliases an existing entry
    clone = _DummyModel(entries[-1][0].nbody)
    assert ren._get_model_cache_entry(clone)["body_ids"] == {}
