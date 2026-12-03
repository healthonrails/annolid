"""Wave 4C regression tests for OCRia-nano, DINO keypoint tracker, and BoT-SORT decomposition."""

from __future__ import annotations

import ast
import importlib
import math
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

NEW_MODULES: tuple[tuple[str, str], ...] = (
    (
        "annolid.core.models.adapters.ocria_preprocess",
        "annolid/core/models/adapters/ocria_preprocess.py",
    ),
    (
        "annolid.core.models.adapters.ocria_postprocess",
        "annolid/core/models/adapters/ocria_postprocess.py",
    ),
    (
        "annolid.tracking.dino_motion_flow",
        "annolid/tracking/dino_motion_flow.py",
    ),
    (
        "annolid.tracking.dino_mask_roi",
        "annolid/tracking/dino_mask_roi.py",
    ),
    (
        "annolid.tracker.bot_sort_common",
        "annolid/tracker/bot_sort_common.py",
    ),
)


def _extract_literal_all(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    assert isinstance(node.value, (ast.List, ast.Tuple))
                    items: list[str] = []
                    for elt in node.value.elts:
                        assert isinstance(elt, ast.Constant) and isinstance(
                            elt.value, str
                        ), f"Non-literal __all__ entry in {path}"
                        items.append(elt.value)
                    return items
    raise AssertionError(f"Missing literal __all__ assignment in {path}")


# ---------------------------------------------------------------------------
# 1. Direct imports, explicit sorted literal __all__, re-exports, LOC targets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("module_name", "rel_path"), NEW_MODULES)
def test_new_modules_import_and_have_sorted_literal_all(
    module_name: str, rel_path: str
) -> None:
    path = REPO_ROOT / rel_path
    assert path.is_file()
    declared = _extract_literal_all(path)
    assert declared, f"__all__ in {rel_path} must be non-empty"
    assert declared == sorted(declared), f"__all__ in {rel_path} must be sorted"
    assert len(declared) == len(set(declared)), (
        f"__all__ in {rel_path} contains duplicates"
    )

    mod = importlib.import_module(module_name)
    assert list(mod.__all__) == declared
    for symbol in declared:
        assert hasattr(mod, symbol), f"{module_name} missing declared symbol {symbol}"


def test_backward_compatible_reexports_and_loc_reductions() -> None:
    from annolid.core.models.adapters import (
        ocria_nano_onnx as ocria,
        ocria_postprocess,
        ocria_preprocess,
    )
    from annolid.tracker import bot_sort, bot_sort_common, mc_bot_sort
    from annolid.tracking import (
        dino_keypoint_tracker as dkt,
        dino_mask_roi,
        dino_motion_flow,
    )

    # OCRia-nano re-exports (public & private)
    for sym in (
        "order_quad",
        "_quad_extent",
        "_quad_center",
        "_quad_height",
        "_inside_quad_extent",
        "_quad_crop_size",
        "_crop_quad_rotated_tall",
        "_crop_quad",
        "_prep_line_gray",
        "_reading_frame",
        "_tile_starts",
        "_tile_core",
    ):
        assert getattr(ocria, sym) is getattr(ocria_preprocess, sym)

    for sym in (
        "merge_collinear",
        "split_gutters",
        "clean_latin",
        "is_junk",
        "is_short_token",
        "_sort_reading_quads",
        "_merge_scales",
        "_softmax_rows",
        "_is_rtl_char",
        "_visual_to_logical_rtl",
        "_word_boxes",
        "_dedup_tiled",
        "_otsu_threshold",
        "_rule_columns",
        "_long_lines",
        "_looks_sideways",
        "_mostly_tall",
    ):
        assert getattr(ocria, sym) is getattr(ocria_postprocess, sym)

    # DINO keypoint tracker re-exports and preserved class methods
    for sym in dino_motion_flow.__all__:
        assert getattr(dkt, sym) is getattr(dino_motion_flow, sym)
    for sym in dino_mask_roi.__all__:
        assert getattr(dkt, sym) is getattr(dino_mask_roi, sym)
    for method_name in (
        "_track_pixel_flow_batch",
        "_track_pixel_flow",
        "_estimate_frame_motion",
        "_apply_pixel_flow_refinement",
        "_compute_procrustes_angle",
        "_procrustes_rotation_for_instance",
        "_estimate_instance_constellation_rotations",
        "_apply_pixel_region_template_refinement",
        "_predict_constellation_xy",
        "_should_accept_jump",
        "_prepare_motion_prior",
        "_motion_prior_penalty",
        "_determine_roi",
        "_crop_masks_for_roi",
        "_pixel_to_patch",
        "_patch_to_pixel",
        "_point_in_mask",
        "snap_point_to_mask",
        "_enforce_mask_position",
        "_build_mask_cache",
        "_mask_to_patch",
        "_dilate_patch_mask",
        "_compute_mask_descriptor",
        "_apply_mask_descriptor",
        "_mask_similarity_bonus",
        "_compute_body_prior",
        "_compute_body_priors",
    ):
        assert hasattr(dkt.DinoKeypointTracker, method_name)

    # BoT-SORT / MCBoTSORT consolidation re-exports & inheritance
    assert issubclass(bot_sort.STrack, bot_sort_common.BaseBoTSORTTrack)
    assert issubclass(mc_bot_sort.STrack, bot_sort_common.BaseBoTSORTTrack)
    for sym in ("joint_stracks", "sub_stracks", "remove_duplicate_stracks"):
        assert getattr(bot_sort, sym) is getattr(bot_sort_common, sym)
        assert getattr(mc_bot_sort, sym) is getattr(bot_sort_common, sym)

    # LOC reductions against pre-refactor monolith sizes
    ocria_loc = len(
        (REPO_ROOT / "annolid/core/models/adapters/ocria_nano_onnx.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    dino_loc = len(
        (REPO_ROOT / "annolid/tracking/dino_keypoint_tracker.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    bot_loc = len(
        (REPO_ROOT / "annolid/tracker/bot_sort.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    mc_bot_loc = len(
        (REPO_ROOT / "annolid/tracker/mc_bot_sort.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert ocria_loc < 1600, f"Expected ocria_nano_onnx.py < 1600 LOC, got {ocria_loc}"
    assert dino_loc < 4500, (
        f"Expected dino_keypoint_tracker.py < 4500 LOC, got {dino_loc}"
    )
    assert bot_loc < 300, f"Expected bot_sort.py < 300 LOC, got {bot_loc}"
    assert mc_bot_loc < 320, f"Expected mc_bot_sort.py < 320 LOC, got {mc_bot_loc}"


def test_ocria_modules_import_cleanly_without_optional_extras() -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {"onnxruntime", "torch", "scipy", "matplotlib"}

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        for mod in (
            "annolid.core.models.adapters.ocria_preprocess",
            "annolid.core.models.adapters.ocria_postprocess",
            "annolid.core.models.adapters.ocria_nano_onnx",
        ):
            importlib.import_module(mod)
        print("OCRIA_LEAN_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "OCRIA_LEAN_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. OCRia preprocess & postprocess direct unit checks
# ---------------------------------------------------------------------------


def test_ocria_preprocess_and_postprocess_direct_behaviors() -> None:
    from annolid.core.models.adapters import ocria_postprocess, ocria_preprocess

    # ROI clamping & cropping
    img = np.full((60, 100, 3), 200, dtype=np.uint8)
    assert ocria_preprocess.clamp_roi((-5, 10, 120, 40), 100, 60) == (0, 10, 100, 40)
    assert ocria_preprocess.clamp_roi((50, 50, 51, 55), 100, 60) is None
    cropped, dx, dy = ocria_preprocess.crop_image_roi(img, (10, 5, 50, 35))
    assert cropped is not None and cropped.shape == (30, 40, 3)
    assert (dx, dy) == (10.0, 5.0)

    # Quad geometry, tall rotation detection, and perspective crop
    tall = np.array([[5, 5], [15, 5], [15, 45], [5, 45]], dtype=np.float32)
    assert ocria_preprocess._crop_quad_rotated_tall(tall) is True
    tall_crop = ocria_preprocess._crop_quad(img, tall)
    assert tall_crop.shape[1] > tall_crop.shape[0]

    # DB detector box extraction & unclipping
    prob = np.zeros((20, 40), dtype=np.float32)
    prob[8:11, 4:24] = 0.92
    boxes, mask = ocria_postprocess.extract_detector_boxes(
        prob,
        thresh=0.5,
        min_score=0.6,
        merge=0.6,
        stride=4.0,
        sx=1.0,
        sy=1.0,
        img_w=160,
        img_h=80,
    )
    assert mask.dtype == bool and len(boxes) == 1
    x0, y0, x1, y1 = ocria_preprocess._quad_extent(boxes[0])
    assert x1 - x0 > 60.0 and y1 - y0 > 12.0

    # CTC decoding skips blanks, repeated tokens, and OOB token IDs
    ids = np.array([0, 1, 1, 0, 2, 99, 0], dtype=np.int64)
    conf = np.array([0.0, 0.9, 0.9, 0.0, 0.7, 0.1, 0.0], dtype=np.float32)
    text, mean_conf, spans = ocria_postprocess.decode_ctc_sequence(
        ids, conf, lw=32, stride=4, chars=["A", "B"], visual_rtl=False
    )
    assert text == "AB"
    assert mean_conf == pytest.approx(0.8, abs=1e-5)
    assert len(spans) == 1


# ---------------------------------------------------------------------------
# 3. DINO motion flow & mask/ROI direct unit checks
# ---------------------------------------------------------------------------


def test_dino_motion_flow_and_mask_roi_helpers() -> None:
    from annolid.tracking import dino_mask_roi, dino_motion_flow
    from annolid.tracking.configuration import CutieDinoTrackerConfig
    from annolid.tracking.dino_keypoint_types import (
        KeypointTrack,
        PixelFlowEstimate,
        PixelRefineOptions,
    )

    # Motion flow: LK priority, lazy dense flow fallback, velocity fallback
    track = KeypointTrack(
        key="m1::nose",
        storage_label="nose",
        instance_label="m1",
        display_label="nose",
        patch_rc=(1, 1),
        descriptor=torch.ones(4),
        reference_descriptor=torch.ones(4),
        velocity=(2.0, -1.0),
        last_position=(10.0, 12.0),
        seed_position=(10.0, 12.0),
    )
    gray = np.zeros((32, 32), dtype=np.uint8)
    dense_calls = {"n": 0}

    def _dense_provider() -> np.ndarray:
        dense_calls["n"] += 1
        flow = np.zeros((32, 32, 2), dtype=np.float32)
        flow[12, 10] = [3.0, 4.0]
        return flow

    # LK estimate takes precedence without invoking dense flow provider
    est_lk = dino_motion_flow.estimate_frame_motion(
        track,
        prev_gray=gray,
        frame_gray=gray,
        pixel_flow_fn=lambda *_a: PixelFlowEstimate(xy=(11.5, 13.5), error=1.0),
        dense_flow_provider=_dense_provider,
    )
    assert est_lk.predicted_xy == pytest.approx((11.5, 13.5))
    assert est_lk.flow_vec == pytest.approx((1.5, 1.5))
    assert dense_calls["n"] == 0

    # When LK returns None, dense flow provider is called lazily
    est_dense = dino_motion_flow.estimate_frame_motion(
        track,
        prev_gray=gray,
        frame_gray=gray,
        pixel_flow_fn=lambda *_a: None,
        dense_flow_provider=_dense_provider,
    )
    assert est_dense.predicted_xy == pytest.approx((13.0, 16.0))
    assert dense_calls["n"] == 1

    # When both LK and dense flow are unavailable, falls back to velocity
    est_vel = dino_motion_flow.estimate_frame_motion(
        track,
        prev_gray=None,
        frame_gray=gray,
        pixel_flow_fn=lambda *_a: None,
    )
    assert est_vel.predicted_xy == pytest.approx((12.0, 11.0))
    assert est_vel.flow_vec is None

    # Procrustes 90-degree rotation recovery
    angle = dino_motion_flow.compute_procrustes_angle(
        [((0.0, 0.0), (0.0, 0.0)), ((10.0, 0.0), (0.0, 10.0))]
    )
    assert angle == pytest.approx(math.pi / 2.0, abs=1e-5)

    # Pixel flow batch handles identical shifted images cleanly
    opts = PixelRefineOptions.from_runtime(CutieDinoTrackerConfig())
    f0 = np.zeros((48, 48), dtype=np.uint8)
    cv2.circle(f0, (20, 20), 6, 255, -1)
    f1 = np.zeros((48, 48), dtype=np.uint8)
    cv2.circle(f1, (22, 20), 6, 255, -1)
    track.last_position = (20.0, 20.0)
    batch = dino_motion_flow.track_pixel_flow_batch(f0, f1, [track], opts)
    assert "m1::nose" in batch

    # Mask ROI helpers: determine_roi, snap_point_to_mask, active mask relations, mask cache
    m1 = np.zeros((80, 100), dtype=bool)
    m1[20:40, 30:50] = True
    m2 = np.zeros((80, 100), dtype=bool)
    m2[20:40, 60:80] = True
    roi = dino_mask_roi.determine_roi(
        100,
        80,
        {"m1": m1},
        None,
        patch_size=8,
        prev_roi_box=(0, 0, 0, 0),
        has_tracks=False,
    )
    assert roi == (14, 4, 66, 56)

    sx, sy, inside = dino_mask_roi.snap_point_to_mask(28.0, 30.0, m1, search_radius=5)
    assert inside is True
    assert 30.0 <= sx < 31.0 and 30.0 <= sy < 31.0
    assert dino_mask_roi.point_in_mask(35.0, 30.0, m1) is True
    assert dino_mask_roi.point_in_mask(5.0, 5.0, m1) is False

    active, excl, collapsed = dino_mask_roi.compute_active_mask_relations(
        {"m1": m1, "m2": m2}, {"m1": 50.0, "m2": 20.0}
    )
    assert set(active.keys()) == {"m1", "m2"}
    assert bool(excl["m1"][25, 65]) is True
    assert bool(excl["m1"][25, 35]) is False
    assert "m1" in collapsed and "m2" not in collapsed


# ---------------------------------------------------------------------------
# 4. BoT-SORT & MCBoTSORT shared set operations & STrack.update_features
# ---------------------------------------------------------------------------


def test_bot_sort_common_set_ops_and_strack_feature_kalman_behavior() -> None:
    from annolid.tracker import bot_sort, bot_sort_common, mc_bot_sort
    from annolid.tracker.kalman_filter import KalmanFilter

    # STrack.update_features: normalized EMA, copy safety, zero-norm & NaN guards
    f1 = np.array([3.0, 4.0], dtype=np.float32)
    f1_orig = f1.copy()
    st = bot_sort.STrack(np.array([10.0, 20.0, 30.0, 40.0]), 0.9, feat=f1)
    assert np.allclose(f1, f1_orig)
    assert np.allclose(st.curr_feat, [0.6, 0.8], atol=1e-6)
    assert np.allclose(st.smooth_feat, [0.6, 0.8], atol=1e-6)

    # Zero-norm & NaN features are ignored without corrupting smooth_feat
    st.update_features(np.zeros(2, dtype=np.float64))
    st.update_features(np.array([np.nan, 1.0], dtype=np.float64))
    assert np.allclose(st.smooth_feat, [0.6, 0.8], atol=1e-6)
    assert len(st.features) == 1

    # EMA update stays L2-normalized
    st.update_features(np.array([0.0, 2.0], dtype=np.float64))
    assert len(st.features) == 2
    assert float(np.linalg.norm(st.smooth_feat)) == pytest.approx(1.0, abs=1e-6)

    # Multi-class STrack inherits update_features and tracks class voting
    mc_st = mc_bot_sort.STrack(
        np.array([10.0, 20.0, 30.0, 40.0]), 0.8, cls=2, feat=np.array([0.0, 5.0])
    )
    assert mc_st.cls == 2
    assert np.allclose(mc_st.smooth_feat, [0.0, 1.0], atol=1e-6)
    kf = KalmanFilter()
    mc_st.activate(kf, frame_id=1)
    det_same = mc_bot_sort.STrack(
        np.array([12.0, 20.0, 30.0, 40.0]), 0.9, cls=3, feat=np.array([1.0, 0.0])
    )
    mc_st.update(det_same, frame_id=2)
    assert mc_st.cls == 3
    assert float(np.linalg.norm(mc_st.smooth_feat)) == pytest.approx(1.0, abs=1e-6)

    # multi_predict & multi_gmc (with H=None and with translation warp)
    mean_before = mc_st.mean.copy()
    mc_bot_sort.STrack.multi_gmc([mc_st], H=None)
    assert np.allclose(mc_st.mean, mean_before)
    warp = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]], dtype=np.float64)
    mc_bot_sort.STrack.multi_gmc([mc_st], H=warp)
    assert mc_st.mean[0] == pytest.approx(mean_before[0] + 5.0)
    assert mc_st.mean[1] == pytest.approx(mean_before[1] - 3.0)
    bot_sort.STrack.multi_predict([mc_st])

    # Coordinate conversion helpers on BaseBoTSORTTrack
    tlwh = np.array([10.0, 20.0, 30.0, 40.0])
    tlbr = bot_sort_common.BaseBoTSORTTrack.tlwh_to_tlbr(tlwh)
    assert np.allclose(tlbr, [10.0, 20.0, 40.0, 60.0])
    assert np.allclose(bot_sort_common.BaseBoTSORTTrack.tlbr_to_tlwh(tlbr), tlwh)
    assert np.allclose(
        bot_sort_common.BaseBoTSORTTrack.tlwh_to_xywh(tlwh), [25.0, 40.0, 30.0, 40.0]
    )
    assert np.allclose(
        bot_sort_common.BaseBoTSORTTrack.tlwh_to_xyah(tlwh), [25.0, 40.0, 0.75, 40.0]
    )

    # Shared set operations: joint_stracks, sub_stracks, remove_duplicate_stracks
    t1 = bot_sort.STrack([0.0, 0.0, 20.0, 20.0], 0.9)
    t1.track_id, t1.start_frame, t1.frame_id = 1, 1, 10
    t2 = bot_sort.STrack([50.0, 50.0, 20.0, 20.0], 0.9)
    t2.track_id, t2.start_frame, t2.frame_id = 2, 1, 5
    t1_dup = bot_sort.STrack([0.0, 0.0, 20.0, 20.0], 0.85)
    t1_dup.track_id, t1_dup.start_frame, t1_dup.frame_id = 3, 8, 10

    joined = bot_sort.joint_stracks([t1, t2], [t2, t1_dup])
    assert [t.track_id for t in joined] == [1, 2, 3]

    subtracted = mc_bot_sort.sub_stracks([t1, t2, t1_dup], [t2])
    assert [t.track_id for t in subtracted] == [1, 3]

    # Overlapping tracks (IoU = 1.0 -> distance 0.0 < 0.15): longer-lived t1 wins over t1_dup
    resa, resb = bot_sort.remove_duplicate_stracks([t1, t2], [t1_dup])
    assert [t.track_id for t in resa] == [1, 2]
    assert resb == []

    # Smoke test both tracker classes end-to-end
    single_tracker = bot_sort.BoTSORT(cmc_method="none")
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    out1 = single_tracker.update(
        np.array([[10.0, 10.0, 30.0, 30.0, 0.9]], dtype=np.float64), img
    )
    assert len(out1) == 1

    mc_args = SimpleNamespace(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.5,
        track_buffer=30,
        match_thresh=0.8,
        proximity_thresh=0.5,
        appearance_thresh=0.25,
        cmc_method="none",
        with_reid=False,
        name="wave4c",
        ablation=False,
        mot20=False,
    )
    multi_tracker = mc_bot_sort.BoTSORT(mc_args, frame_rate=30)
    out2 = multi_tracker.update(
        np.array([[10.0, 10.0, 30.0, 30.0, 0.9, 1.0]], dtype=np.float64), img
    )
    assert len(out2) == 1 and out2[0].cls == 1.0
