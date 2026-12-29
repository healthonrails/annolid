"""Regression tests for Annolid's refactored, deduplicated third-party tracker stack."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# 1. Lean-install boundary & zero side-effect imports
# ---------------------------------------------------------------------------


def test_refactored_tracker_stack_imports_without_optional_extras() -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "torch",
            "torchvision",
            "scipy",
            "matplotlib",
            "imageio",
            "lap",
            "cython_bbox",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        modules = [
            "annolid.utils.bbox",
            "annolid.tracker",
            "annolid.tracker.association",
            "annolid.tracker.basetrack",
            "annolid.tracker.bbox_iou_tracker",
            "annolid.tracker.simple_instances",
            "annolid.tracker.kalman_filter",
            "annolid.tracker.gmc",
            "annolid.tracker.match",
            "annolid.tracker.matching",
            "annolid.tracker.bot_sort_common",
            "annolid.tracker.bot_sort",
            "annolid.tracker.mc_bot_sort",
            "annolid.tracker.build_BoTSORT",
            "annolid.tracker.track",
            "annolid.tracker.deep_sort",
            "annolid.tracker.build_deepsort",
            "annolid.tracker.track_visualizer",
            "annolid.tracker.cotracker.visualizer",
            "annolid.tracker.features.train",
            "annolid.depth.utils.util",
        ]
        for mod_name in modules:
            importlib.import_module(mod_name)

        import annolid.tracker as tracker_pkg
        import numpy as np
        assert tracker_pkg.KalmanFilter.__name__ == "KalmanFilter"
        assert tracker_pkg.BoTSORT.__name__ == "BoTSORT"
        assert tracker_pkg.BBoxIOUTracker.__name__ == "BBoxIOUTracker"
        assert tracker_pkg.SimpleInstances.__name__ == "SimpleInstances"
        assert tracker_pkg.PointTrackVisualizer.__name__ == "PointTrackVisualizer"

        # Verify BoTSORT actually EXECUTES end-to-end without scipy/lap/torch!
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        tracker = tracker_pkg.BoTSORT(cmc_method="none", track_high_thresh=0.5, new_track_thresh=0.5)
        out1 = tracker.update(np.array([[10.0, 10.0, 30.0, 30.0, 0.9]]), img)
        out2 = tracker.update(np.array([[12.0, 10.0, 32.0, 30.0, 0.9]]), img)
        assert len(out1) == 1 and len(out2) == 1 and out1[0].track_id == out2[0].track_id
        print("TRACKER_LEAN_OK")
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
    assert "TRACKER_LEAN_OK" in proc.stdout


def test_tracker_package_lazy_exports_unknown_raises() -> None:
    import annolid.tracker as tracker_pkg

    assert "BoTSORT" in dir(tracker_pkg)
    assert tracker_pkg.MCBoTSORT.__module__ == "annolid.tracker.mc_bot_sort"
    with pytest.raises(AttributeError):
        _ = tracker_pkg.NonExistentTrackerSymbol


# ---------------------------------------------------------------------------
# 2. Canonical bbox geometry & repo-wide IoU deduplication
# ---------------------------------------------------------------------------


def test_canonical_bbox_conversions_iou_and_nms() -> None:
    from annolid.utils import bbox

    tlwh = np.array([[10.0, 20.0, 30.0, 40.0], [5.0, 5.0, 10.0, 0.0]])
    tlbr = bbox.tlwh_to_tlbr(tlwh)
    np.testing.assert_allclose(tlbr[0], [10.0, 20.0, 40.0, 60.0])
    np.testing.assert_allclose(bbox.tlbr_to_tlwh(tlbr), tlwh)

    xywh = bbox.tlwh_to_xywh(tlwh)
    np.testing.assert_allclose(xywh[0], [25.0, 40.0, 30.0, 40.0])
    np.testing.assert_allclose(bbox.xywh_to_tlwh(xywh), tlwh)

    xyah = bbox.tlwh_to_xyah(tlwh)
    np.testing.assert_allclose(xyah[0], [25.0, 40.0, 0.75, 40.0])
    assert np.all(np.isfinite(xyah[1])) and xyah[1, 2] == 0.0
    np.testing.assert_allclose(bbox.xyah_to_tlwh(xyah[0]), tlwh[0])

    # Non-mutating expand_tlbr
    orig = np.array([10.0, 20.0, 30.0, 40.0])
    expanded = bbox.expand_tlbr(orig, scale=1.0)
    np.testing.assert_allclose(orig, [10.0, 20.0, 30.0, 40.0])
    np.testing.assert_allclose(expanded, [0.0, 10.0, 40.0, 50.0])

    # Inverted boxes on both axes must have 0 area & 0 IoU (no negative * negative bug)
    inverted = (20.0, 20.0, 10.0, 10.0)
    normal = (10.0, 10.0, 20.0, 20.0)
    assert bbox.bbox_area_xyxy(inverted) == 0.0
    assert bbox.bbox_iou_xyxy(inverted, normal) == 0.0
    assert bbox.bbox_iou_xyxy(inverted, inverted) == 0.0

    # Pairwise IoU & NMS
    iou_mat = bbox.pairwise_iou_tlbr(
        [[0.0, 0.0, 10.0, 10.0]], [[5.0, 0.0, 15.0, 10.0], [20.0, 20.0, 30.0, 30.0]]
    )
    assert iou_mat.shape == (1, 2)
    assert iou_mat[0, 0] == pytest.approx(50.0 / 150.0)
    assert iou_mat[0, 1] == 0.0
    assert bbox.pairwise_iou_tlbr([], [[0, 0, 10, 10]]).shape == (0, 1)

    kept = bbox.nms_tlwh(
        [[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 10, 10]],
        max_overlap=0.5,
        scores=[0.9, 0.5, 0.8],
    )
    assert set(kept) == {0, 2}


def test_deduplicated_bbox_iou_callers_preserve_edge_contracts() -> None:
    from annolid.core.agent.track_store import _bbox_iou as store_iou
    from annolid.postprocessing._identity_common import bbox_iou as id_iou
    from annolid.postprocessing.pose_label_qc import _bbox_iou as pose_qc_iou
    from annolid.postprocessing.track_qc_checks import bbox_iou as track_qc_iou
    from annolid.services.annotation_ops import _bbox_iou as ops_iou
    from annolid.sim2real.evaluator import _bbox_area, _bbox_iou as sim_iou
    from annolid.utils.prompts import box_iou_xyxy as prompt_iou

    a = (0.0, 0.0, 10.0, 10.0)
    b = (5.0, 0.0, 15.0, 10.0)
    expected = 50.0 / 150.0
    for fn in (
        store_iou,
        id_iou,
        pose_qc_iou,
        track_qc_iou,
        ops_iou,
        sim_iou,
        prompt_iou,
    ):
        assert fn(a, b) == pytest.approx(expected)

    # Inverted box safety across callers
    inv = (20.0, 20.0, 10.0, 10.0)
    assert pose_qc_iou(inv, a) == 0.0
    assert track_qc_iou(inv, a) == 0.0
    assert sim_iou(inv, a) == 0.0
    assert _bbox_area(inv) == 0.0

    # Caller-specific edge semantics preserved
    assert id_iou(None, a) is None
    assert id_iou((0.0, 0.0, 0.0, 0.0), a) is None
    assert track_qc_iou(None, a) == 0.0
    assert ops_iou((5.0, 5.0, 5.0, 5.0), (5.0, 5.0, 5.0, 5.0)) == 1.0
    assert ops_iou((5.0, 5.0, 5.0, 5.0), (6.0, 6.0, 6.0, 6.0)) == 0.0


# ---------------------------------------------------------------------------
# 3. Unified KalmanFilter (xywh & xyah), vectorized multi_predict, stability
# ---------------------------------------------------------------------------


def test_kalman_filter_xyah_vs_xywh_multi_predict_and_degenerate_stability() -> None:
    from annolid.tracker import association, kalman_filter
    from annolid.tracker.kalman_filter import KalmanFilter

    assert KalmanFilter.chi2inv95 is kalman_filter.chi2inv95
    assert kalman_filter.chi2inv95 is association.CHI2_INV_95

    # DeepSORT xyah mode scales (x, y, h) by height h and uses fixed 1e-2 for aspect ratio
    kf_xyah = KalmanFilter(state_format="xyah")
    mean_a, cov_a = kf_xyah.initiate(np.array([100.0, 200.0, 0.5, 80.0]))
    assert np.sqrt(cov_a[0, 0]) == pytest.approx(2.0 * (1.0 / 20.0) * 80.0)
    assert np.sqrt(cov_a[2, 2]) == pytest.approx(1e-2)

    # BoT-SORT xywh mode scales x/w by w and y/h by h
    kf_xywh = KalmanFilter(state_format="xywh")
    mean_w, cov_w = kf_xywh.initiate(np.array([100.0, 200.0, 40.0, 80.0]))
    assert np.sqrt(cov_w[0, 0]) == pytest.approx(2.0 * (1.0 / 20.0) * 40.0)
    assert np.sqrt(cov_w[1, 1]) == pytest.approx(2.0 * (1.0 / 20.0) * 80.0)

    # Vectorized multi_predict matches scalar predict exactly and handles empty inputs
    m1, c1 = kf_xywh.initiate(np.array([10.0, 20.0, 30.0, 40.0]))
    m2, c2 = kf_xywh.initiate(np.array([50.0, 60.0, 15.0, 25.0]))
    pm1, pc1 = kf_xywh.predict(m1, c1)
    pm2, pc2 = kf_xywh.predict(m2, c2)
    bm, bc = kf_xywh.multi_predict(np.stack([m1, m2]), np.stack([c1, c2]))
    np.testing.assert_allclose(bm, np.stack([pm1, pm2]), atol=1e-12)
    np.testing.assert_allclose(bc, np.stack([pc1, pc2]), atol=1e-12)

    empty_m, empty_c = kf_xywh.multi_predict(
        np.empty((0, 8), dtype=np.float64), np.empty((0, 8, 8), dtype=np.float64)
    )
    assert empty_m.shape == (0, 8) and empty_c.shape == (0, 8, 8)

    # Degenerate zero-size box never raises LinAlgError during update/gating
    zm, zc = kf_xywh.initiate(np.array([10.0, 10.0, 0.0, 0.0]))
    um, uc = kf_xywh.update(zm, zc, np.array([11.0, 11.0, 0.0, 0.0]))
    assert np.all(np.isfinite(um)) and np.all(np.isfinite(uc))
    gd = kf_xywh.gating_distance(um, uc, np.array([[11.0, 11.0, 0.0, 0.0]]))
    assert gd.shape == (1,) and np.all(np.isfinite(gd))

    with pytest.raises(ValueError, match="state_format"):
        KalmanFilter(state_format="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Unified association, matching bug fixes, and merge_matches
# ---------------------------------------------------------------------------


def test_matching_gate_cost_matrix_fuse_motion_embedding_and_merge_matches() -> None:
    from annolid.tracker import bot_sort, matching
    from annolid.tracker.association import solve_linear_assignment
    from annolid.tracker.kalman_filter import KalmanFilter

    kf = KalmanFilter(state_format="xywh")
    tr = bot_sort.STrack([10.0, 10.0, 20.0, 20.0], 0.9, feat=np.zeros(4))
    tr.activate(kf, frame_id=1)

    near_det = bot_sort.STrack([11.0, 10.0, 20.0, 20.0], 0.9, feat=np.zeros(4))
    far_det = bot_sort.STrack([500.0, 500.0, 20.0, 20.0], 0.9, feat=np.zeros(4))

    # Previously raised AttributeError: 'KalmanFilter' object has no attribute 'chi2inv95'
    gated = matching.gate_cost_matrix(
        kf, np.array([[0.1, 0.1]]), [tr], [near_det, far_det]
    )
    assert np.isfinite(gated[0, 0])
    assert np.isinf(gated[0, 1])

    fused = matching.fuse_motion(
        kf, np.array([[0.1, 0.1]]), [tr], [near_det, far_det], lambda_=0.95
    )
    assert np.isfinite(fused[0, 0])
    assert np.isinf(fused[0, 1])

    # Zero-norm embedding_distance stays finite
    tr_ok = bot_sort.STrack([0.0, 0.0, 10.0, 10.0], 0.9, feat=np.array([1.0, 0.0]))
    det_ok = bot_sort.STrack([0.0, 0.0, 10.0, 10.0], 0.9, feat=np.array([1.0, 0.0]))
    det_zero = bot_sort.STrack([0.0, 0.0, 10.0, 10.0], 0.9)
    det_zero.curr_feat = np.zeros(2, dtype=np.float64)
    emb_dist = matching.embedding_distance([tr_ok], [det_ok, det_zero])
    assert np.all(np.isfinite(emb_dist))
    assert emb_dist[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert emb_dist[0, 1] == pytest.approx(1.0, abs=1e-6)

    # merge_matches and _indices_to_matches handle both non-empty and empty inputs
    merged, u_o, u_q = matching.merge_matches([(0, 1), (1, 0)], [(1, 2)], (2, 2, 3))
    assert merged == [(0, 2)]
    assert u_o == (1,)
    assert u_q == (0, 1)

    empty_m, empty_o, empty_q = matching.merge_matches([], [(0, 0)], (2, 2, 2))
    assert empty_m == [] and empty_o == (0, 1) and empty_q == (0, 1)

    idx_m, idx_a, idx_b = matching._indices_to_matches(np.zeros((2, 3)), [], 0.5)
    assert idx_m.shape == (0, 2) and idx_a == (0, 1) and idx_b == (0, 1, 2)

    # Linear assignment handles inf/nan entries cleanly
    res = solve_linear_assignment(
        np.array([[np.inf, 0.2], [np.nan, np.inf]]), max_cost=0.5
    )
    assert res.matches.tolist() == [[0, 1]]
    assert res.unmatched_rows.tolist() == [1]
    assert res.unmatched_cols.tolist() == [0]


# ---------------------------------------------------------------------------
# 5. BaseTrack isolation, BoT-SORT / MC-BoT-SORT voting, and builders
# ---------------------------------------------------------------------------


def test_basetrack_instance_isolation_and_mc_botsort_class_voting() -> None:
    from annolid.tracker import bot_sort, mc_bot_sort
    from annolid.tracker.basetrack import BaseTrack, TrackState
    from annolid.tracker.build_BoTSORT import build_BoT_SORT_tracker

    assert int(TrackState.Tracked) == 1

    # Mutable containers must not be shared across BaseTrack instances
    b1 = BaseTrack()
    b2 = BaseTrack()
    b1.history["k"] = 1
    b1.features.append("f")
    assert b2.history == {}
    assert b2.features == []

    # MC-BoT-SORT class voting picks highest cumulative score, not blindly last-seen new class
    st = mc_bot_sort.STrack([0.0, 0.0, 20.0, 20.0], score=0.9, cls=1)
    assert st.cls == 1
    st.update_cls(cls=2, score=0.2)
    assert st.cls == 1  # cls 1 (0.9) still outweighs cls 2 (0.2)
    st.update_cls(cls=2, score=0.8)
    assert st.cls == 2  # cls 2 (1.0) now outweighs cls 1 (0.9)

    # Multi-frame lifecycle: track -> lose -> refind keeps track_id
    tracker = bot_sort.BoTSORT(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.5,
        track_buffer=10,
        match_thresh=0.8,
        cmc_method="none",
    )
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    t1 = tracker.update(np.array([[20.0, 20.0, 50.0, 50.0, 0.9]]), img)
    assert len(t1) == 1
    tid = t1[0].track_id

    # Missing frame puts track in lost pool
    t2 = tracker.update(np.empty((0, 5)), img)
    assert len(t2) == 0 and len(tracker.lost_stracks) == 1

    # Re-appearance recovers the exact same track ID
    t3 = tracker.update(np.array([[22.0, 20.0, 52.0, 50.0, 0.9]]), img)
    assert len(t3) == 1 and t3[0].track_id == tid

    # Factory loads YAML defaults and honors overrides
    built = build_BoT_SORT_tracker(cmc_method="none")
    assert isinstance(built, bot_sort.BoTSORT)
    assert built.gmc.method == "none"

    # Missing fast_reid without custom encoder gives an actionable ImportError
    mc_args = SimpleNamespace(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.5,
        track_buffer=30,
        match_thresh=0.8,
        proximity_thresh=0.5,
        appearance_thresh=0.25,
        cmc_method="none",
        with_reid=True,
        name="t",
        ablation=False,
        mot20=False,
    )
    with pytest.raises(ImportError, match="encoder"):
        mc_bot_sort.BoTSORT(mc_args)


# ---------------------------------------------------------------------------
# 6. DeepSORT end-to-end with xyah KalmanFilter and confidence pre-filtering
# ---------------------------------------------------------------------------


def test_deepsort_end_to_end_xyah_and_confidence_prefilter() -> None:
    from annolid.tracker.deep_sort import DeepSort

    seen_crop_counts: list[int] = []

    def _dummy_extractor(crops: list[np.ndarray]) -> np.ndarray:
        seen_crop_counts.append(len(crops))
        return np.tile(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(crops), 1)
        )

    ds = DeepSort(
        model_path=None,
        min_confidence=0.5,
        n_init=2,
        extractor=_dummy_extractor,
    )
    assert ds.tracker.kf.state_format == "xyah"

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = np.array([[40.0, 40.0, 20.0, 30.0], [80.0, 80.0, 10.0, 10.0]])
    confs = np.array([0.9, 0.2])  # second box below min_confidence=0.5

    out1 = ds.update(boxes, confs, img)
    assert seen_crop_counts[-1] == 1  # low-confidence box was never cropped/extracted
    assert len(out1) == 0  # tentative on frame 1 (n_init=2)

    out2 = ds.update(
        boxes + np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]), confs, img
    )
    assert seen_crop_counts[-1] == 1
    assert isinstance(out2, np.ndarray) and out2.shape == (1, 5)
    confirmed_id = int(out2[0, 4])

    out3 = ds.update(
        boxes + np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]), confs, img
    )
    assert isinstance(out3, np.ndarray) and out3.shape == (1, 5)
    assert int(out3[0, 4]) == confirmed_id


# ---------------------------------------------------------------------------
# 7. GMC grayscale / BGRA and out-of-bounds detection masks
# ---------------------------------------------------------------------------


def test_gmc_handles_grayscale_bgra_and_oob_detections() -> None:
    from annolid.tracker.gmc import GMC

    gray = np.zeros((48, 48), dtype=np.uint8)
    bgra = np.zeros((48, 48, 4), dtype=np.uint8)
    oob_dets = [np.array([-20.0, -10.0, 200.0, 200.0])]

    for method in ("ecc", "orb", "sparseOptFlow"):
        gmc = GMC(method=method, downscale=2)
        h1 = gmc.apply(gray, oob_dets)
        h2 = gmc.apply(bgra, oob_dets)
        assert h1.shape == (2, 3) and np.all(np.isfinite(h1))
        assert h2.shape == (2, 3) and np.all(np.isfinite(h2))


# ---------------------------------------------------------------------------
# 8. Annolid-native PointTrackVisualizer & cotracker.visualizer shim
# ---------------------------------------------------------------------------


def test_point_track_visualizer_modes_gt_tracks_and_roundtrip_video(
    tmp_path: Path,
) -> None:
    from annolid.tracker.cotracker.visualizer import (
        Visualizer as CompatVisualizer,
        read_video_from_path,
    )
    from annolid.tracker.track_visualizer import PointTrackVisualizer

    assert CompatVisualizer is PointTrackVisualizer

    frames = np.full((6, 64, 64, 3), 30, dtype=np.uint8)
    tracks = np.zeros((6, 3, 2), dtype=np.float32)
    for t in range(6):
        tracks[t, 0] = [10 + 4 * t, 15 + 2 * t]
        tracks[t, 1] = [45 - 2 * t, 20 + 3 * t]
        tracks[t, 2] = [30, 40 - t]
    visibility = np.ones((6, 3), dtype=bool)
    visibility[3, 1] = False
    gt_tracks = tracks + 2.0

    # Test all three modes including optical_flow (now backed by annolid.motion.flow_viz)
    for mode in ("rainbow", "cool", "optical_flow"):
        vis = PointTrackVisualizer(
            save_dir=tmp_path,
            mode=mode,
            linewidth=2,
            show_first_frame=0,
            tracks_leave_trace=3,
        )
        rendered = vis.visualize(
            video=frames,
            tracks=tracks,
            visibility=visibility,
            gt_tracks=gt_tracks,
            filename=f"tracked_{mode}",
            save_video=(mode == "optical_flow"),
        )
        assert isinstance(rendered, np.ndarray)
        assert rendered.shape == (6, 64, 64, 3)
        assert rendered.dtype == np.uint8
        # Rendered overlay must actually paint non-background pixels
        assert not np.array_equal(rendered[-1], frames[-1])

    out_mp4 = tmp_path / "tracked_optical_flow.mp4"
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    reloaded = read_video_from_path(out_mp4)
    assert reloaded is not None and reloaded.shape[1:] == (64, 64, 3)
    assert reloaded.shape[0] == 6

    # Verify draw_circle/draw_line helpers work on NumPy frames
    from annolid.tracker.track_visualizer import add_weighted, draw_circle, draw_line

    canvas = np.zeros((32, 32, 3), dtype=np.uint8)
    draw_circle(canvas, (16, 16), 4, color=(255, 0, 0), visible=True)
    draw_line(canvas, (2, 2), (28, 28), color=(0, 255, 0), linewidth=2)
    blended = add_weighted(canvas, 0.5, np.zeros_like(canvas), 0.5, 0.0)
    assert blended.dtype == np.uint8 and int(blended.sum()) > 0


# ---------------------------------------------------------------------------
# 9. Residual risk fixes: BoT-SORT concurrency, pure-NumPy BBoxIOU,
#    ReID extractor without torchvision, shared frame range, and depth utils
# ---------------------------------------------------------------------------


def test_concurrent_botsort_instances_isolate_ids_and_close_gmc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.tracker.bot_sort import BoTSORT

    img = np.zeros((80, 80, 3), dtype=np.uint8)
    t_a = BoTSORT(cmc_method="none", track_high_thresh=0.5, new_track_thresh=0.5)
    first_a = t_a.update(np.array([[10.0, 10.0, 30.0, 30.0, 0.9]]), img)
    assert [t.track_id for t in first_a] == [1]

    # Creating a second tracker must not reset or collide with tracker A's ID allocator.
    t_b = BoTSORT(cmc_method="none", track_high_thresh=0.5, new_track_thresh=0.5)
    first_b = t_b.update(np.array([[10.0, 10.0, 30.0, 30.0, 0.9]]), img)
    assert [t.track_id for t in first_b] == [1]

    # Adding a new object to tracker A continues at ID 2 (not 1 again).
    second_a = t_a.update(
        np.array(
            [
                [10.0, 10.0, 30.0, 30.0, 0.9],
                [50.0, 50.0, 70.0, 70.0, 0.9],
            ]
        ),
        img,
    )
    # Wait one more frame so the new tracklet is confirmed & active
    third_a = t_a.update(
        np.array(
            [
                [10.0, 10.0, 30.0, 30.0, 0.9],
                [50.0, 50.0, 70.0, 70.0, 0.9],
            ]
        ),
        img,
    )
    assert len(second_a) >= 1
    assert sorted(t.track_id for t in third_a) == [1, 2]

    # Context manager closes GMC file handle cleanly
    gmc_dir = tmp_path / "tracker" / "GMC_files" / "MOTChallenge"
    gmc_dir.mkdir(parents=True)
    (gmc_dir / "GMC-SEQ99.txt").write_text("0\t1\t0\t0\t0\t1\t0\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    with BoTSORT(cmc_method="none") as ctx_tracker:
        from annolid.tracker.gmc import GMC

        ctx_tracker.gmc = GMC(method="file", verbose=("SEQ99", False))
        fh = ctx_tracker.gmc.gmcFile
        assert fh is not None and not fh.closed
    assert fh.closed


def test_bbox_iou_tracker_and_simple_instances_pure_numpy_mode() -> None:
    from annolid.tracker.bbox_iou_tracker import BBoxIOUTracker
    from annolid.tracker.simple_instances import SimpleInstances

    def _np_inst(boxes: list[list[float]]) -> SimpleInstances:
        inst = SimpleInstances(image_size=(100, 100))
        inst.pred_boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        inst.scores = np.full((len(boxes),), 0.9, dtype=np.float32)
        inst.pred_classes = np.zeros((len(boxes),), dtype=np.int32)
        return inst

    tracker = BBoxIOUTracker(
        video_height=100,
        video_width=100,
        max_lost_frame_count=2,
        min_instance_period=1,
        track_iou_threshold=0.3,
    )
    r1 = tracker.update(_np_inst([[10, 10, 40, 40], [60, 60, 90, 90]]))
    assert r1.ID == [0, 1]
    r2 = tracker.update(_np_inst([[12, 10, 42, 40], [60, 60, 90, 90]]))
    assert r2.ID == [0, 1] and r2.ID_period == [2, 2]

    # Drop second box -> carried forward in NumPy untracked merge without PyTorch
    r3 = tracker.update(_np_inst([[14, 10, 44, 40]]))
    assert r3.ID == [0, 1]
    assert isinstance(r3.pred_boxes, np.ndarray)
    assert r3.lost_frame_count == [0, 1]


def test_reid_extractor_default_norm_without_torchvision_and_point_frame_range() -> (
    None
):
    from annolid.tracker.base import BasePointTracker
    from annolid.tracker.features.feature_extractor import (
        Extractor,
        _imagenet_to_tensor,
    )

    ext = Extractor.__new__(Extractor)
    ext.size = (64, 128)
    ext.norm = _imagenet_to_tensor
    batch = ext._preprocess(
        [
            np.full((20, 10, 3), 255, dtype=np.uint8),
            np.full((20, 10), 128, dtype=np.uint8),  # 2D grayscale
            np.empty((0, 0, 3), dtype=np.uint8),  # empty crop
        ]
    )
    assert tuple(batch.shape) == (3, 3, 128, 64)
    assert np.all(np.isfinite(batch.numpy()))
    # White (1.0) normalized with ImageNet mean/std on channel 0 == (1 - 0.485) / 0.229
    assert float(batch[0, 0, 0, 0]) == pytest.approx((1.0 - 0.485) / 0.229, rel=1e-4)

    # Shared BasePointTracker._resolve_frame_range normalization
    class _StubPointTracker(BasePointTracker):
        def load_model(self):
            return None

        def process_video_frames(self, *args, **kwargs):
            return ""

    dummy = _StubPointTracker.__new__(_StubPointTracker)
    dummy.video_loader = SimpleNamespace(total_frames=lambda: 12)
    assert dummy._resolve_frame_range(0, -1) == (0, 11)
    assert dummy._resolve_frame_range(3, 50) == (3, 11)
    assert dummy._resolve_frame_range(5, 8) == (5, 8)
    assert dummy._resolve_frame_range(12, -1) is None
    assert dummy._resolve_frame_range(6, 4) is None


def test_depth_utils_lean_colormap_and_edge_case_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.depth.utils import dc_utils, util

    # dc_utils must not eagerly import matplotlib
    dc_src = Path(dc_utils.__file__).read_text(encoding="utf-8")
    assert "matplotlib" not in dc_src

    # Colorized depth save_video works via OpenCV Inferno LUT
    frames_written: list[np.ndarray] = []

    class _Writer:
        def append_data(self, frame: np.ndarray) -> None:
            frames_written.append(frame)

        def close(self) -> None:
            pass

    monkeypatch.setattr(dc_utils.imageio, "get_writer", lambda *_a, **_kw: _Writer())
    depth_seq = np.stack(
        [
            np.linspace(0.0, 10.0, 16, dtype=np.float32).reshape(4, 4),
            np.linspace(2.0, 8.0, 16, dtype=np.float32).reshape(4, 4),
        ]
    )
    dc_utils.save_video(depth_seq, tmp_path / "d.mp4", fps=10, is_depths=True)
    assert len(frames_written) == 2
    assert frames_written[0].shape == (4, 4, 3) and frames_written[0].dtype == np.uint8

    # util.get_interpolate_frames guards length 0, length 1, and mismatch
    assert util.get_interpolate_frames([], []) == []
    single = util.get_interpolate_frames([np.array([2.0])], [np.array([6.0])])
    assert len(single) == 1 and float(single[0][0]) == pytest.approx(4.0)
    with pytest.raises(ValueError, match="lengths must match"):
        util.get_interpolate_frames([np.zeros(2)], [np.zeros(2), np.zeros(2)])

    # Near-singular constant prediction falls back safely to (1.0, 0.0)
    scale, shift = util.compute_scale_and_shift(
        np.ones((4, 4), dtype=np.float32),
        np.full((4, 4), 5.0, dtype=np.float32),
        np.ones((4, 4), dtype=np.float32),
    )
    assert (scale, shift) == (1.0, 0.0)


def test_mot_csv_converter_handles_digitless_names_and_int_tracking_ids(
    tmp_path: Path,
) -> None:
    from annolid.utils.mot import convert_annolid_tracking_csv_to_mot

    src = tmp_path / "tracks.csv"
    src.write_text(
        "frame_number,x1,y1,x2,y2,instance_name,class_score,segmentation,tracking_id\n"
        "1,10,20,30,50,mouse,0.95,,7\n"
        "2,12,22,32,52,mouse_3,0.90,,99\n"
        "3,14,24,34,54,unknown,0.80,,bad_id\n",
        encoding="utf-8",
    )
    out = convert_annolid_tracking_csv_to_mot(src)
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    # Row 1: no digits in 'mouse' -> falls back to integer tracking_id 7
    assert lines[1].split(",")[1] == "7"
    # Row 2: trailing digits in 'mouse_3' -> object_id 3
    assert lines[2].split(",")[1] == "3"
    # Row 3: neither has digits -> -1
    assert lines[3].split(",")[1] == "-1"
