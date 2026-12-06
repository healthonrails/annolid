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
    load_morph_net_checkpoint,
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
    assert verify_morph_net_onnx_parity(model, exported) < 1e-4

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
