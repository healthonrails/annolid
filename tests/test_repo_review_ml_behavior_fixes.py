"""Focused regression tests for Workstream D (ML, OCR, Tracking, Pose, QC, Behavior, Audio, Realtime, Sim2Real, Image Editing)."""

from __future__ import annotations

import ast
import asyncio
import csv
import io
import json
import math
import socket
import struct
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

import cv2
import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# 1. Trackers & Legacy MOT
# ---------------------------------------------------------------------------


def test_tracker_match_iou_and_numpy2_dtypes() -> None:
    from annolid.tracker.match import iou

    # Format is [x, y, w, h]; candidates is 2D (N, 4)
    box_a = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float64)
    candidates = np.array(
        [
            [5.0, 0.0, 10.0, 10.0],  # overlap 50 / union 150 = 1/3
            [20.0, 20.0, 10.0, 10.0],  # disjoint -> 0.0
            [5.0, 5.0, 0.0, 0.0],  # zero-area -> 0.0
        ],
        dtype=np.float64,
    )
    scores = iou(box_a, candidates)
    assert scores[0] == pytest.approx(50.0 / 150.0, rel=1e-6)
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(0.0)
    # Zero-area bbox against zero-area candidate -> 0.0 (no division by zero)
    zero_scores = iou(
        np.array([5.0, 5.0, 0.0, 0.0], dtype=np.float64),
        np.array([[5.0, 5.0, 0.0, 0.0]], dtype=np.float64),
    )
    assert zero_scores[0] == pytest.approx(0.0)


def test_bot_sort_and_mc_bot_sort_strack_features_and_duplicates() -> None:
    from annolid.tracker import bot_sort, mc_bot_sort

    # STrack.__init__ must initialize features/alpha before update_features,
    # guard zero-norm features, and never mutate caller's feature array.
    raw_feat = np.array([3.0, 4.0], dtype=np.float32)
    raw_copy = raw_feat.copy()
    st = bot_sort.STrack(np.array([0.0, 0.0, 10.0, 10.0]), 0.9, feat=raw_feat)
    assert np.allclose(raw_feat, raw_copy)
    assert np.allclose(st.smooth_feat, [0.6, 0.8], atol=1e-5)

    zero_feat = np.zeros(2, dtype=np.float32)
    st_zero = bot_sort.STrack(np.array([0.0, 0.0, 10.0, 10.0]), 0.9, feat=zero_feat)
    assert st_zero.curr_feat is None
    assert len(st_zero.features) == 0

    mc_feat = np.array([0.0, 5.0], dtype=np.float32)
    mc_copy = mc_feat.copy()
    mc_st = mc_bot_sort.STrack(
        np.array([0.0, 0.0, 10.0, 10.0]), 0.9, cls=1, feat=mc_feat
    )
    assert np.allclose(mc_feat, mc_copy)
    assert np.allclose(mc_st.smooth_feat, [0.0, 1.0], atol=1e-5)

    # remove_duplicate_stracks must return a 2-tuple (resa, resb)
    sa = [bot_sort.STrack(np.array([0.0, 0.0, 10.0, 10.0]), 0.9)]
    sb = [bot_sort.STrack(np.array([50.0, 50.0, 60.0, 60.0]), 0.9)]
    sa[0].frame_id, sa[0].start_frame = 10, 0
    sb[0].frame_id, sb[0].start_frame = 5, 0
    resa, resb = bot_sort.remove_duplicate_stracks(sa, sb)
    assert len(resa) == 1 and len(resb) == 1

    # BoTSORT uses self.match_thresh (not match_thres) and >= threshold split
    tracker = bot_sort.BoTSORT(
        track_high_thresh=0.6,
        track_low_thresh=0.1,
        new_track_thresh=0.6,
        track_buffer=30,
        match_thresh=0.8,
        proximity_thresh=0.5,
        appearance_thresh=0.25,
        cmc_method="none",
        frame_rate=30,
    )
    dets = np.array([[10.0, 10.0, 40.0, 40.0, 0.6]], dtype=np.float64)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    tracks = tracker.update(dets, img)
    assert len(tracks) == 1

    # MCBoTSORT low-score branch must slice `features[lowest_inds]` (not output_results)
    mc_args = SimpleNamespace(
        track_high_thresh=0.6,
        track_low_thresh=0.2,
        new_track_thresh=0.6,
        track_buffer=30,
        match_thresh=0.8,
        proximity_thresh=0.5,
        appearance_thresh=0.25,
        cmc_method="none",
        with_reid=False,
        name="test",
        ablation=False,
        mot20=False,
    )
    mc_tracker = mc_bot_sort.BoTSORT(mc_args, frame_rate=30)
    mc_args.with_reid = True
    mc_tracker.encoder = SimpleNamespace(
        inference=lambda _img, dets: np.tile(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(dets), 1)
        )
    )
    # 6-col detection + 4-dim ReID embedding (10 cols total): output_results[lowest_inds] had 10 cols,
    # whereas features[lowest_inds] has 4 cols.
    first_det = np.array(
        [[10.0, 10.0, 40.0, 40.0, 0.9, 0.0, 1.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    mc_tracker.update(first_det, img)
    low_det = np.array(
        [[12.0, 12.0, 42.0, 42.0, 0.35, 0.0, 1.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    second_tracks = mc_tracker.update(low_det, img)
    assert len(second_tracks) == 1
    assert second_tracks[0].curr_feat.shape == (4,)


def test_gmc_no_matplotlib_import_and_ecc_downscale_and_guards() -> None:
    import annolid.tracker.gmc as gmc_mod

    source = Path(gmc_mod.__file__).read_text(encoding="utf-8")
    assert "matplotlib" not in source

    gmc_ecc = gmc_mod.GMC(method="ecc", downscale=2)
    f1 = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.rectangle(f1, (16, 16), (36, 36), (255, 255, 255), -1)
    f2 = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.rectangle(f2, (20, 16), (40, 36), (255, 255, 255), -1)
    gmc_ecc.apply(f1)
    H = gmc_ecc.apply(f2)
    assert H.shape == (2, 3)
    assert abs(float(H[0, 2]) - 4.0) < 1.2

    gmc_orb = gmc_mod.GMC(method="orb", downscale=2)
    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    assert np.allclose(gmc_orb.apply(blank), np.eye(2, 3))
    assert np.allclose(gmc_orb.apply(blank), np.eye(2, 3))

    gmc_flow = gmc_mod.GMC(method="sparseOptFlow", downscale=2)
    assert np.allclose(gmc_flow.apply(blank), np.eye(2, 3))
    assert np.allclose(gmc_flow.apply(blank), np.eye(2, 3))


def test_cowtracker_total_frames_and_dpt_head_default() -> None:
    from annolid.tracker.cowtracker.track import CoWTrackerProcessor

    # Verify DPTHead.__init__ default for out_channels is None (not mutable list)
    dpt_path = (
        Path(__file__).resolve().parents[1]
        / "annolid"
        / "tracker"
        / "cowtracker"
        / "cowtracker"
        / "layers"
        / "dpt_head.py"
    )
    tree = ast.parse(dpt_path.read_text(encoding="utf-8"))
    dpt_defaults: list[Any] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "DPTHead":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    args = item.args.args
                    defs = item.args.defaults
                    offset = len(args) - len(defs)
                    for a, d in zip(args[offset:], defs):
                        if a.arg == "out_channels":
                            dpt_defaults.append(ast.literal_eval(d))
    assert dpt_defaults == [None]

    proc = CoWTrackerProcessor.__new__(CoWTrackerProcessor)
    seen_ranges: list[tuple[int, int]] = []

    class _FakeLoader:
        def total_frames(self) -> int:
            return 12

        def get_frames_between(self, start: int, end: int) -> np.ndarray:
            seen_ranges.append((start, end))
            return np.zeros((end - start, 16, 16, 3), dtype=np.uint8)

    proc.video_loader = _FakeLoader()
    proc.device = "cpu"
    proc._should_stop = lambda: False
    proc._ensure_model = lambda: object()
    proc._run_windowed_inference = lambda model, vt, v, sf: (None, None, None)
    proc._process_video_bidirectional(start_frame=0, end_frame=-1)
    # Half-open [0, 12) for 12-frame video (previously num_frames attr was missing and truncated to 1 frame!)
    assert seen_ranges == [(0, 12)]


def test_cotracker_and_tapnext_chunk_boundary_propagation() -> None:
    from annolid.tracker.cotracker.track import CoTrackerProcessor
    from annolid.tracker.tapnext_onnx.track import TapNextOnnxProcessor

    # CoTracker: _build_chunk_queries propagates last tracked (x, y) across chunk boundary
    proc = CoTrackerProcessor.__new__(CoTrackerProcessor)
    proc.device = "cpu"
    proc.queries = torch.tensor(
        [[[0.0, 10.0, 20.0], [12.0, 50.0, 60.0]]], dtype=torch.float32
    )
    tracked_positions = {
        10: torch.tensor([[42.5, 55.5], [0.0, 0.0]], dtype=torch.float32)
    }
    q_chunk = proc._build_chunk_queries(
        chunk_start_frame=10,
        chunk_num_frames=8,
        tracked_positions=tracked_positions,
    )
    assert q_chunk is not None
    assert q_chunk[0, 0].tolist() == pytest.approx([0.0, 42.5, 55.5])
    assert q_chunk[0, 1].tolist() == pytest.approx([2.0, 50.0, 60.0])

    # CoTracker bidirectional initial window forwards backward_tracking and segm_mask
    captured: dict[str, Any] = {}

    def _fake_call_model(model, video_chunk, *, online, **kwargs):
        captured["backward_tracking"] = kwargs.get("backward_tracking")
        captured["segm_mask"] = kwargs.get("segm_mask")
        t_len = video_chunk.shape[1]
        n_pts = kwargs["queries"].shape[1]
        return torch.zeros((1, t_len, n_pts, 2)), torch.ones((1, t_len, n_pts))

    proc.mask = torch.ones((1, 1, 8, 8))
    proc.video_loader = SimpleNamespace(
        get_frames_between=lambda s, e: np.zeros((e - s, 8, 8, 3), dtype=np.uint8)
    )
    proc._load_hub_model = lambda _name: object()
    proc._call_cotracker_model = _fake_call_model
    proc._process_initial_window_bidirectional(
        start_frame=0, end_frame=3, grid_size=0, grid_query_frame=2
    )
    assert captured["backward_tracking"] is True
    assert captured["segm_mask"] is proc.mask

    # TAPNextONNX: chunk 2 starts from chunk 1's final tracked pixel coordinate
    tap = TapNextOnnxProcessor.__new__(TapNextOnnxProcessor)
    tap.queries = np.array([[0.0, 10.0, 20.0]], dtype=np.float32)
    tap.device = "cpu"
    tap._temporal_window = 4
    tap._should_stop = lambda: False
    tap._stop_triggered = False
    tap._ensure_model = lambda: object()

    class _FakeTapLoader:
        def total_frames(self) -> int:
            return 8

        def load_frame(self, idx: int) -> np.ndarray:
            return np.zeros((64, 64, 3), dtype=np.uint8)

    tap.video_loader = _FakeTapLoader()
    chunk_seed_coords: list[tuple[float, float]] = []

    def _fake_run_query_batches(session, frames_chunk, *, queries, chunk_start_frame):
        q_np = (
            queries.detach().cpu().numpy()
            if hasattr(queries, "detach")
            else np.asarray(queries)
        )
        chunk_seed_coords.append((float(q_np[0, 1]), float(q_np[0, 2])))
        t_len = len(frames_chunk)
        tracks = np.zeros((t_len, 1, 2), dtype=np.float32)
        for t in range(t_len):
            tracks[t, 0, 0] = q_np[0, 1] + 5.0 * t
            tracks[t, 0, 1] = q_np[0, 2]
        vis = np.ones((t_len, 1), dtype=np.float32)
        return tracks, vis

    tap._run_query_batches = _fake_run_query_batches
    pred_tracks, _pred_vis, _video = tap._process_video_bidirectional(
        start_frame=0, end_frame=7
    )
    assert len(chunk_seed_coords) >= 2
    assert chunk_seed_coords[0][0] == pytest.approx(10.0)
    assert chunk_seed_coords[1][0] == pytest.approx(25.0)
    assert pred_tracks is not None
    arr_t = (
        pred_tracks.detach().cpu().numpy()
        if hasattr(pred_tracks, "detach")
        else np.asarray(pred_tracks)
    )
    assert float(arr_t[0, -1, 0, 0]) == pytest.approx(45.0)


# ---------------------------------------------------------------------------
# 2. Sentinel end_frame=-1 & Video Processors
# ---------------------------------------------------------------------------


def test_insid3_videomt_yolos_bodyparts_end_frame_and_guards(tmp_path: Path) -> None:
    from PIL import Image
    from annolid.segmentation.insid3_video import Insid3VideoSegmenter
    from annolid.segmentation.videomt_onnx import VideoMTOnnxVideoProcessor
    from annolid.utils.annotation_store import AnnotationStore

    # Insid3VideoSegmenter: empty references returns {} and _downsample_mask binarizes uint8 0/255
    seg = Insid3VideoSegmenter.__new__(Insid3VideoSegmenter)
    assert (
        seg.segment(
            Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)),
            references=[],
            output_size=(16, 16),
        )
        == {}
    )
    u8_mask = np.zeros((16, 16), dtype=np.uint8)
    u8_mask[4:12, 4:12] = 255
    ds = seg._downsample_mask(u8_mask, (8, 8))
    assert ds.dtype == torch.bool
    # Interior 4x4 of 8x8 should be True (16 pixels), border False (not saturated to all True by 255!)
    assert 8 <= int(ds.sum().item()) <= 24
    assert int(ds.sum().item()) < 64

    # VideoMT ONNX: _resolve_seed_json checks AnnotationStore (*_annotations.ndjson)
    results_dir = tmp_path / "demo"
    results_dir.mkdir()
    vmt = VideoMTOnnxVideoProcessor.__new__(VideoMTOnnxVideoProcessor)
    vmt.results_folder = results_dir
    store_path = results_dir / "demo_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.append_frame(
        {
            "frame": 3,
            "shapes": [
                {
                    "label": "mouse_1",
                    "points": [[1, 1], [10, 1], [10, 10]],
                    "shape_type": "polygon",
                }
            ],
            "imagePath": "demo_000000003.png",
        }
    )
    seed_path = vmt._resolve_seed_json(3)
    assert seed_path is not None
    assert Path(seed_path).name == "demo_000000003.json"


# ---------------------------------------------------------------------------
# 3. DinoKPSEG, OKS & DinoKeypointTracker
# ---------------------------------------------------------------------------


def test_dinokpseg_persistence_inference_mode_and_pose_oks() -> None:
    from annolid.annotation.pose_interop.model import PoseInstance, PosePoint
    from annolid.postprocessing.pose_evaluation import _compute_instance_oks
    from annolid.segmentation.dino_kpseg.predictor import DinoKPSEGPredictor
    from annolid.segmentation.dino_kpseg.train import (
        _dinokpseg_worker_init_fn,
        _resolve_dataloader_persistence,
    )

    # persistent_workers disabled when epoch-mutating schedule or augmentation is active
    assert _resolve_dataloader_persistence(
        radius_schedule="cosine",
        augment_enabled=False,
        aug_start_epoch=1,
        aug_stop_epoch=0,
        no_aug_epoch=0,
    ) == (False, False)
    assert _resolve_dataloader_persistence(
        radius_schedule="none",
        augment_enabled=True,
        aug_start_epoch=1,
        aug_stop_epoch=0,
        no_aug_epoch=0,
    ) == (False, True)
    assert _resolve_dataloader_persistence(
        radius_schedule="none",
        augment_enabled=False,
        aug_start_epoch=1,
        aug_stop_epoch=0,
        no_aug_epoch=0,
    ) == (True, True)

    # Worker init reseeds dataset.rng deterministically per worker
    ds1 = SimpleNamespace(rng=np.random.default_rng(0))
    ds2 = SimpleNamespace(rng=np.random.default_rng(0))
    orig_get_info = torch.utils.data.get_worker_info
    try:
        torch.utils.data.get_worker_info = lambda: SimpleNamespace(
            dataset=ds1, seed=101, id=0
        )
        _dinokpseg_worker_init_fn(0)
        torch.utils.data.get_worker_info = lambda: SimpleNamespace(
            dataset=ds2, seed=202, id=1
        )
        _dinokpseg_worker_init_fn(1)
    finally:
        torch.utils.data.get_worker_info = orig_get_info
    assert ds1.rng.random() != ds2.rng.random()

    # predict_multi_peaks_from_features is decorated with @torch.inference_mode()
    grad_enabled_during_call: list[bool] = []

    class _DummyHead(torch.nn.Module):
        in_dim = 8

        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            grad_enabled_during_call.append(torch.is_grad_enabled())
            b = x.shape[0]
            return torch.zeros((b, 2, 4, 4), dtype=torch.float32)

    pred = DinoKPSEGPredictor.__new__(DinoKPSEGPredictor)
    pred.head = _DummyHead()
    pred.device = torch.device("cpu")
    pred.keypoint_names = ["nose", "tail"]
    pred.meta = SimpleNamespace(
        patch_size=8,
        num_parts=2,
        threshold=0.5,
        short_side=32,
        coord_decode="argmax",
        subpixel_refine=False,
    )
    pred.extractor = SimpleNamespace(patch_size=8)
    pred.flip_idx = None
    pred.predict_multi_peaks_from_features(
        torch.zeros((8, 4, 4)),
        frame_shape=(32, 32),
        topk=1,
    )
    assert grad_enabled_during_call == [False]

    # COCO OKS formula: exp(-d^2 / (2 * area * (2 * sigma)^2))
    # Two visible keypoints spanning 40x25 -> area = max(100, 40*25, ...) = 1000.0
    gt_inst = PoseInstance(
        instance_name="mouse_1",
        keypoints={
            "nose": PosePoint(x=10.0, y=10.0, visibility=2, score=1.0),
            "tail": PosePoint(x=50.0, y=35.0, visibility=2, score=1.0),
        },
    )
    pred_inst = PoseInstance(
        instance_name="mouse_1",
        keypoints={
            "nose": PosePoint(x=20.0, y=10.0, visibility=2, score=1.0),  # d=10
            "tail": PosePoint(x=50.0, y=35.0, visibility=2, score=1.0),  # d=0
        },
    )
    sigma = 0.05
    diag = math.hypot(40.0, 25.0)
    area = max(100.0, 40.0 * 25.0, (0.5 * diag) ** 2)
    expected_nose = math.exp(-(10.0**2) / (2.0 * area * ((2.0 * sigma) ** 2)))
    expected = 0.5 * (expected_nose + 1.0)
    oks, mean_dist, count = _compute_instance_oks(
        gt_inst,
        pred_inst,
        keypoints=["nose", "tail"],
        sigmas={"nose": sigma, "tail": sigma},
    )
    assert count == 2
    assert mean_dist == pytest.approx(5.0)
    assert oks == pytest.approx(expected, rel=1e-6)


def test_dino_kpseg_tracker_raw_reliability_and_no_double_miss() -> None:
    from annolid.tracking.dino_kpseg_tracker import (
        DinoKPSEGVideoProcessor,
        _KPSEGInstanceContext,
    )
    from annolid.tracking.domain import KeypointState

    proc = DinoKPSEGVideoProcessor.__new__(DinoKPSEGVideoProcessor)
    proc.keypoint_names = ["nose"]
    proc._kpseg_smoother = SimpleNamespace(
        smooth=lambda key, coord, score=0.0, mask_ok=True: coord
    )

    mask = np.zeros((250, 250), dtype=bool)
    mask[10:30, 10:30] = True
    prev_state = KeypointState(
        key="mouse_1:nose",
        instance_label="mouse_1",
        label="nose",
        x=20.0,
        y=20.0,
        visible=True,
        confidence=0.9,
        misses=2,
    )
    inst = SimpleNamespace(label="mouse_1", keypoints={"mouse_1:nose": prev_state})
    ctx = _KPSEGInstanceContext(
        gid=1,
        instance_key="mouse_1",
        instance=inst,
        mask=mask,
        max_jump_px=50.0,
        mask_points_xy=None,
        mask_centroid_xy=(20.0, 20.0),
    )

    # Raw out-of-mask coord (200, 200) must be judged unreliable BEFORE mask projection,
    # and _combine_pred_with_track must NOT mutate prev_state.misses directly.
    final_coords, _final_scores, measured_ok = proc._combine_pred_with_track(
        context=ctx,
        coords=[(200.0, 200.0)],
        scores=[0.95],
        min_score=0.1,
        blend_alpha=0.7,
        fallback_to_track=True,
        fallback_mode="keypoint",
        fallback_ratio=0.5,
    )
    assert measured_ok == [False]
    assert prev_state.misses == 2
    assert final_coords[0] == pytest.approx((20.0, 20.0))


def test_dino_keypoint_tracker_fallback_hungarian_handles_negative_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.tracking import dino_keypoint_tracker as dkt

    # Force SciPy-less fallback path inside _resolve_assignments_hungarian
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)

    tracker = dkt.DinoKeypointTracker.__new__(dkt.DinoKeypointTracker)
    tracker._track_cell_key = lambda key, rc: ("cell", int(rc[0]), int(rc[1]))

    def _cand(rc, s):
        return SimpleNamespace(rc=rc, score=float(s))

    # Track A prefers cell (0,1) with +0.5; Track B prefers cell (0,0) with -0.1.
    # Previously negative step costs caused branch-and-bound pruning to prune the optimum.
    track_candidates = {
        "kA": [_cand((0, 0), -5.0), _cand((0, 1), 0.5)],
        "kB": [_cand((0, 0), -0.1), _cand((0, 1), -5.0)],
    }
    assignments = tracker._resolve_assignments_hungarian(track_candidates)
    assert assignments["kA"].rc == (0, 1)
    assert assignments["kB"].rc == (0, 0)


# ---------------------------------------------------------------------------
# 4. OCRia-nano-1, PDF Rendering & FrameResultStore
# ---------------------------------------------------------------------------


def test_ocria_cache_includes_roi_and_merge_fallback_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.models.adapters import ocria_nano_onnx as mod

    class _FakeEngine:
        def __init__(self, opts):
            self.opts = opts

        @classmethod
        def from_model_dir(cls, model_dir, *, options=None, progress_callback=None):
            return cls(options)

    real_engine_cls = mod.OcriaNanoOnnxEngine
    monkeypatch.setattr(mod, "OcriaNanoOnnxEngine", _FakeEngine)
    mod._ENGINE_CACHE.clear()

    e1 = mod.get_cached_ocria_engine(
        mod.OCROptions(model_dir=tmp_path, roi=(0.0, 0.0, 0.5, 0.5))
    )
    e2 = mod.get_cached_ocria_engine(
        mod.OCROptions(model_dir=tmp_path, roi=(0.5, 0.5, 1.0, 1.0))
    )
    e3 = mod.get_cached_ocria_engine(
        mod.OCROptions(model_dir=tmp_path, roi=(0.0, 0.0, 0.5, 0.5))
    )
    assert e1 is not e2
    assert e1 is e3
    mod._ENGINE_CACHE.clear()

    # _merge_large_lines labels script "latin" when _recs[gi] falls back to _recs[0]
    eng = real_engine_cls.__new__(real_engine_cls)
    eng._opts = mod.OCROptions(min_confidence=0.0, filter_junk=False, auto_orient=False)
    latin_rec = object()
    eng._recs = [latin_rec, latin_rec, latin_rec, latin_rec]
    eng._read_boxes = lambda img, boxes, flip_hint=None: (
        [("Hello World", 0.95, [(0.0, 0.4), (0.5, 1.0)])],
        False,
        0,
        [1],  # group 1 (cjk) mapped to fallback _recs[0] (latin)
    )
    img = np.full((120, 400, 3), 255, dtype=np.uint8)
    quad = np.array(
        [[10.0, 10.0], [200.0, 10.0], [200.0, 50.0], [10.0, 50.0]], dtype=np.float32
    )
    merged = eng._merge_large_lines(img, [], [quad])
    assert len(merged) == 1
    assert merged[0].script == "latin"


def test_frame_results_pdf_rgb_stop_race_and_numpy_sanitize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.services import frame_results as fr
    from annolid.services import ocr_service, pdf_parsing

    # _normalize_shape_for_storage converts NumPy scalars/arrays to native JSON types
    norm = fr._normalize_shape_for_storage(
        {
            "label": "box",
            "points": np.array([[1.5, 2.5], [10.0, 20.0]], dtype=np.float32),
            "score": np.float32(0.875),
            "group_id": np.int64(0),
            "flags": {"valid": np.bool_(True)},
        }
    )
    decoded = json.loads(json.dumps(norm))
    assert decoded["group_id"] == 0
    assert decoded["flags"]["valid"] is True

    # Pre-set request_stop() must NOT be cleared by process_video_frames
    class _DummyVideoProc(fr.BaseVideoFrameProcessor):
        def infer_frame(self, frame_rgb, *, frame_index, timestamp_s, fps):
            return fr.FramePredictionOutput(shapes=[])

    vid = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (32, 32))
    for _ in range(4):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()

    proc = _DummyVideoProc(video_path=vid, results_folder=tmp_path / "out")
    proc.request_stop()
    proc.process_video_frames(start_frame=0, end_frame=3)
    assert proc.last_stopped is True
    assert proc.last_frames_processed == 0

    # Password-protected PDF raises descriptive RuntimeError when authenticate("") fails
    pixmap_kwargs: list[dict[str, Any]] = []

    class _FakePix:
        height, width, n = 4, 4, 3
        samples = bytes(4 * 4 * 3)

    class _FakePage:
        rect = SimpleNamespace(width=4.0, height=4.0)

        def get_pixmap(self, **kw):
            pixmap_kwargs.append(kw)
            return _FakePix()

    class _EncryptedDoc:
        needs_pass = True

        def authenticate(self, _pw: str) -> int:
            return 0

        def close(self) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()
            return False

    fake_fitz = SimpleNamespace(
        csRGB="RGB_CS",
        Matrix=lambda x, y: (x, y),
        open=lambda _p: _EncryptedDoc(),
    )
    monkeypatch.setitem(sys.modules, "pymupdf", fake_fitz)

    rgb = fr.BasePdfPageProcessor.render_page_rgb(_FakePage(), dpi=72)
    assert rgb.shape == (4, 4, 3)
    assert pixmap_kwargs[-1]["colorspace"] == "RGB_CS"
    assert pixmap_kwargs[-1]["alpha"] is False

    rgb2 = ocr_service._render_fitz_page_rgb(_FakePage(), dpi=72)
    assert rgb2.shape == (4, 4, 3)
    assert pixmap_kwargs[-1]["colorspace"] == "RGB_CS"
    assert pixmap_kwargs[-1]["alpha"] is False

    locked_pdf = tmp_path / "locked.pdf"
    locked_pdf.write_bytes(b"%PDF-1.4\n")

    class _DummyPdfProc(fr.BasePdfPageProcessor):
        def infer_page(self, page_rgb, *, page_index, fitz_page=None):
            return fr.FramePredictionOutput(shapes=[])

    pdf_proc = _DummyPdfProc(pdf_path=locked_pdf, results_folder=tmp_path / "pdf_out")
    with pytest.raises(RuntimeError, match="password-protected"):
        pdf_proc.process_pdf_pages()

    # ocr_pdf applies ROI filter to digital lines and avoids running LayoutNet twice in hybrid mode
    layout_calls: list[Any] = []

    class _StubEngine:
        def recognize_page(self, _rgb, *, enable_layout=None, **_kw):
            layout_calls.append(enable_layout)
            return ocr_service.OCRPageResult(
                source_type="pdf_page",
                source_path=None,
                width=4,
                height=4,
                lines=(),
                text="",
                markdown="",
                backend="ocria_nano_onnx",
            )

        def run_layout(self, _rgb, lines):
            return []

    class _DigitalPage(_FakePage):
        def get_text(self, mode):
            assert mode == "dict"
            return {
                "blocks": [
                    {
                        "type": 0,
                        "lines": [
                            {
                                "bbox": (0.0, 0.0, 1.0, 1.0),
                                "spans": [{"text": "inside"}],
                            },
                            {
                                "bbox": (3.0, 3.0, 4.0, 4.0),
                                "spans": [{"text": "outside"}],
                            },
                        ],
                    }
                ]
            }

    class _OpenDoc:
        needs_pass = False
        page_count = 1

        def __len__(self) -> int:
            return 1

        def load_page(self, idx):
            return _DigitalPage()

        def __getitem__(self, idx):
            return _DigitalPage()

        def close(self) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()
            return False

    fake_fitz.open = lambda _p: _OpenDoc()
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n")
    res = ocr_service.ocr_pdf(
        pdf_file,
        dpi=72,
        min_digital_chars=1,
        options=ocr_service.OCROptions(roi=(0, 0, 2, 2), enable_layout=True),
        mode="hybrid",
        engine=_StubEngine(),
    )
    assert [ln.text for ln in res.pages[0].lines] == ["inside"]
    assert layout_calls == [False]

    # pdf_parsing fallback passes colorspace=fitz.csRGB, alpha=False
    monkeypatch.setattr(
        ocr_service,
        "ocr_image",
        lambda _img, **_kw: SimpleNamespace(full_text="ok", lines=[]),
    )
    pixmap_kwargs.clear()
    pdf_parsing._try_ocria_fallback_on_fitz_page(_FakePage(), dpi=72)
    assert pixmap_kwargs[-1]["colorspace"] == "RGB_CS"
    assert pixmap_kwargs[-1]["alpha"] is False


# ---------------------------------------------------------------------------
# 5. MaskRCNN, utils/misc.py, Pose & Track QC
# ---------------------------------------------------------------------------


def test_maskrcnn_coco_labels_preserves_multiword_and_no_cuda_hardcode() -> None:
    from annolid.segmentation.maskrcnn import inference as mr_inf
    from annolid.segmentation.maskrcnn import utils as mr_utils

    labels = mr_inf.get_coco_labels()
    assert "traffic light" in labels
    assert "fire hydrant" in labels
    assert "stop sign" in labels
    assert "traffic" not in labels

    src = Path(mr_utils.__file__).read_text(encoding="utf-8")
    assert 'device="cuda"' not in src
    assert '.to("cuda")' not in src


def test_utils_misc_bgr_to_rgb_and_zero_frames_guard(tmp_path: Path) -> None:
    from annolid.utils import misc

    vid = tmp_path / "color.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (16, 16))
    # Pure BGR red = (0, 0, 255) -> RGB should have R >> B
    frame_bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    frame_bgr[:, :] = (0, 0, 255)
    for _ in range(2):
        writer.write(frame_bgr)
    writer.release()

    imgs, h, w = misc.load_video_frames_from_video(
        str(vid),
        image_size=16,
        offload_video_to_cpu=True,
        compute_device=None,
    )
    assert imgs.dtype == torch.float32
    assert (h, w) == (16, 16)
    assert float(imgs[0, 0].mean()) > float(imgs[0, 2].mean())


def test_pose_dataset_skips_auxiliary_jsons(tmp_path: Path) -> None:
    from annolid.pose.dataset import _discover_annotation_records
    from annolid.utils.annotation_store import AnnotationStore

    ndjson_path = tmp_path / "clip_annotations.ndjson"
    store = AnnotationStore(ndjson_path)
    store.append_frame(
        {
            "frame": 0,
            "imagePath": "clip_000000000.png",
            "shapes": [{"label": "nose", "shape_type": "point", "points": [[5, 5]]}],
        }
    )
    (tmp_path / "project.annolid.json").write_text(
        json.dumps({"name": "proj", "directories": {}}), encoding="utf-8"
    )
    (tmp_path / "clip_000000000_report.json").write_text(
        json.dumps({"summary": "ok"}), encoding="utf-8"
    )
    (tmp_path / "clip_zones.json").write_text(
        json.dumps({"zones": []}), encoding="utf-8"
    )
    records, _image_dir = _discover_annotation_records(tmp_path)
    assert len(records) == 1
    assert records[0][1]["imagePath"] == "clip_000000000.png"


def test_track_qc_zero_id_and_pose_filtering_frame0_spike() -> None:
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.postprocessing.pose_filtering import (
        PoseFilterConfig,
        filter_pose_dataset,
    )
    from annolid.postprocessing.track_qc import (
        _extract_group_id_key,
        _resolve_instance_label,
    )

    assert _extract_group_id_key({"group_id": 0}) == "0"
    assert _extract_group_id_key({"track_id": 0}, include_track_id=True) == "0"
    assert _resolve_instance_label({"label": "mouse", "tracking_id": 0}) == "mouse_0"
    assert _resolve_instance_label({"label": "mouse", "group_id": 0}) == "mouse_0"

    # Frame-0 outlier spike should be detected/masked without corrupting frame 1
    frames = [
        PoseFrame(
            frame_index=0,
            instances=[
                PoseInstance(
                    instance_name="mouse_1",
                    keypoints={
                        "nose": PosePoint(x=500.0, y=500.0, visibility=2, score=0.9)
                    },
                )
            ],
        ),
        PoseFrame(
            frame_index=1,
            instances=[
                PoseInstance(
                    instance_name="mouse_1",
                    keypoints={
                        "nose": PosePoint(x=10.0, y=10.0, visibility=2, score=0.9)
                    },
                )
            ],
        ),
        PoseFrame(
            frame_index=2,
            instances=[
                PoseInstance(
                    instance_name="mouse_1",
                    keypoints={
                        "nose": PosePoint(x=11.0, y=10.0, visibility=2, score=0.9)
                    },
                )
            ],
        ),
        PoseFrame(
            frame_index=3,
            instances=[
                PoseInstance(
                    instance_name="mouse_1",
                    keypoints={
                        "nose": PosePoint(x=12.0, y=10.0, visibility=2, score=0.9)
                    },
                )
            ],
        ),
    ]
    ds = PoseDataset(keypoints=["nose"], frames=frames)
    filtered_ds, report = filter_pose_dataset(
        ds,
        PoseFilterConfig(max_jump_px=50.0, interpolate="none", method="none"),
    )
    assert report.masked_jump_outliers >= 1
    f0_insts = filtered_ds.frames[0].instances
    if f0_insts:
        f0_pt = f0_insts[0].keypoints.get("nose")
        assert f0_pt is None or not f0_pt.is_valid
    f1_pt = filtered_ds.frames[1].instances[0].keypoints["nose"]
    assert f1_pt.is_valid and f1_pt.x == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# 6. Behavior Models, Analytics, Audio & Services
# ---------------------------------------------------------------------------


def test_behavior_classifier_positional_encoding_batch_first() -> None:
    from annolid.behavior.models.classifier import PositionalEncoding

    pe = PositionalEncoding(d_model=16, max_len=32)
    assert pe.pe.shape == (1, 32, 16)
    x = torch.zeros((4, 10, 16), dtype=torch.float32)
    out = pe(x)
    assert out.shape == (4, 10, 16)
    assert torch.allclose(out[0], out[1])
    assert torch.allclose(out[0], out[3])
    assert not torch.allclose(out[0, 0], out[0, 1])


def test_polygon_frame_rolling_median_splits_across_gaps() -> None:
    from annolid.behavior.training.polygon_frame_training import (
        _apply_rolling_median_probs,
    )

    probs = np.array(
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        dtype=np.float64,
    )
    vids = np.array(["v1"] * 6)
    frames = np.array([0, 1, 2, 100, 101, 102], dtype=np.int64)
    smoothed = _apply_rolling_median_probs(probs, vids, window=5, frame_indices=frames)
    assert np.allclose(smoothed[:3, 0], 1.0)
    assert np.allclose(smoothed[3:, 1], 1.0)


def test_video_splitter_datasets_train_and_segment_labeling() -> None:
    import pandas as pd
    from annolid.behavior.data_loading import datasets as ds_mod
    from annolid.behavior.data_loading import video_splitter as vs_mod
    from annolid.behavior.segment_labeling import (
        _BehaviorLabelingCancelled,
        infer_behavior_subject_term,
    )
    from annolid.behavior.training.train import validate_model

    starts = [{"time": 5.0, "behavior": "groom"}]
    stops = [{"time": 10.0, "behavior": "groom"}]
    gaps = vs_mod.find_gaps(starts, stops, video_duration=20.0, gap_duration=4.0)
    assert gaps == [(0, 5.0), (10.0, 20.0)]
    assert len(stops) == 1

    ds = ds_mod.BehaviorDataset.__new__(ds_mod.BehaviorDataset)
    ds.all_annotations = {
        "a.mp4": pd.DataFrame({"Behavior": ["zeta", "alpha", "beta"]})
    }
    mapping = ds.create_label_mapping()
    assert list(mapping.keys()) == ["alpha", "beta", "zeta", "unlabeled"]

    loss, acc = validate_model(
        torch.nn.Linear(2, 2), [], torch.nn.CrossEntropyLoss(), torch.device("cpu")
    )
    assert (loss, acc) == (0.0, 0.0)

    assert (
        infer_behavior_subject_term(
            "trial.mp4", context_text="duration briefly measured"
        )
        == "animal"
    )
    assert infer_behavior_subject_term("rat_01_session.mp4") == "rat"
    assert infer_behavior_subject_term("fly_arena_02.mp4") == "fly"
    assert infer_behavior_subject_term("c_elegans_crawl.mp4") == "worm"
    assert not issubclass(_BehaviorLabelingCancelled, RuntimeError)


def test_audio_offset_silent_drift_aliasing_and_core_audio_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.media import audio as core_audio
    from annolid.services.audio_analysis import estimate_audio_offset_sec

    # 1. Silent audio returns (0.0, 0.0), NOT (-max_lag_s, 0.0)
    silent = np.zeros(16000, dtype=np.float32)
    off_s, score = estimate_audio_offset_sec(
        silent, 16000, silent, 16000, max_lag_s=5.0
    )
    assert off_s == 0.0 and score == 0.0

    # 2. Cross-sample-rate 44.1 kHz vs 48 kHz with true +0.25s offset (no envelope drift!)
    dur_s = 12.0
    sr_ref, sr_tgt = 44100, 48000
    t_ref = np.arange(int(dur_s * sr_ref), dtype=np.float64) / sr_ref
    t_tgt = np.arange(int(dur_s * sr_tgt), dtype=np.float64) / sr_tgt
    true_offset = 0.25

    def _pulses(t_arr, shift):
        sig = np.zeros_like(t_arr)
        for center in (2.0, 5.5, 9.0):
            env = np.exp(-0.5 * ((t_arr - (center + shift)) / 0.04) ** 2)
            sig += env * np.sin(2.0 * math.pi * 600.0 * t_arr)
        return sig.astype(np.float32)

    ref_sig = _pulses(t_ref, 0.0)
    tgt_sig = _pulses(t_tgt, true_offset)
    est_off, est_score = estimate_audio_offset_sec(
        ref_sig, sr_ref, tgt_sig, sr_tgt, max_lag_s=3.0, envelope_hz=200.0
    )
    assert abs(est_off - true_offset) < 0.02
    assert est_score > 0.85

    # 3. Unequal lengths: short ref (2s) vs longer target (10s), true lag +3.5s
    sr = 8000
    t_short = np.arange(int(2.0 * sr), dtype=np.float64) / sr
    t_long = np.arange(int(10.0 * sr), dtype=np.float64) / sr
    s_short = (
        np.exp(-0.5 * ((t_short - 1.0) / 0.03) ** 2)
        * np.sin(2.0 * math.pi * 400.0 * t_short)
    ).astype(np.float32)
    s_long = (
        np.exp(-0.5 * ((t_long - 4.5) / 0.03) ** 2)
        * np.sin(2.0 * math.pi * 400.0 * t_long)
    ).astype(np.float32)
    off_asym, score_asym = estimate_audio_offset_sec(
        s_short, sr, s_long, sr, max_lag_s=8.0, envelope_hz=100.0
    )
    assert abs(off_asym - 3.5) < 0.03
    assert score_asym > 0.7

    # 4. _probe_audio_stream_metadata uses nk=0 and parses key=value in any order
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd, **_kw):
        seen_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="channels=2\nsample_rate=48000\n")

    monkeypatch.setattr(core_audio, "_resolve_ffprobe_binary", lambda: "ffprobe")
    monkeypatch.setattr(core_audio.subprocess, "run", _fake_run)
    sr_out, ch_out = core_audio._probe_audio_stream_metadata("dummy.wav")
    assert (sr_out, ch_out) == (48000, 2)
    assert any("nk=0" in tok for tok in seen_cmds[0])

    # 5. _load_audio_wav_native caps oversized chunk_size to remaining bytes in file
    bad_wav = tmp_path / "bad_chunk.wav"
    fmt_payload = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    pcm_samples = struct.pack("<4h", 1000, -1000, 2000, -2000)
    bad_wav.write_bytes(
        b"RIFF"
        + struct.pack("<I", 36 + len(pcm_samples))
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt_payload))
        + fmt_payload
        + b"data"
        + struct.pack("<I", 0xFFFFFFFF)
        + pcm_samples
    )
    decoded_wav = core_audio._load_audio_wav_native(str(bad_wav))
    assert decoded_wav is not None
    arr, sr_w, ch_w = decoded_wav
    assert (sr_w, ch_w) == (16000, 1)
    assert arr.shape == (4,)


def test_time_budget_window_clipping_and_boris_multi_obs_export(tmp_path: Path) -> None:
    from annolid.behavior.time_budget import BoutDefinition
    from annolid.services.behavior_analytics import (
        run_behavior_time_budget_cli,
        run_boris_export_cli,
    )
    from annolid.services.time_budget import compute_behavior_time_budget_report

    rows = [
        {"Recording time": 0.0, "Subject": "M1", "Behavior": "groom", "Event": "START"},
        {"Recording time": 10.0, "Subject": "M1", "Behavior": "groom", "Event": "STOP"},
        {"Recording time": 2.0, "Subject": "M1", "Behavior": "sniff", "Event": "START"},
        {"Recording time": 8.0, "Subject": "M1", "Behavior": "sniff", "Event": "STOP"},
        {
            "Recording time": 20.0,
            "Subject": "M1",
            "Behavior": "groom",
            "Event": "START",
        },
        {"Recording time": 30.0, "Subject": "M1", "Behavior": "groom", "Event": "STOP"},
    ]
    bout_def = BoutDefinition(
        name="groom_bout", behaviors=("groom",), max_gap_seconds=1.0
    )
    report = compute_behavior_time_budget_report(
        rows,
        start_time=0.0,
        end_time=10.0,
        bout_definition=bout_def,
    )
    assert len(report.bout_summary) == 1
    assert report.bout_summary[0].bout_count == 1
    assert report.bout_summary[0].total_duration == pytest.approx(10.0)

    ev_csv = tmp_path / "events.csv"
    with ev_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["Recording time", "Subject", "Behavior", "Event"]
        )
        w.writeheader()
        w.writerows(rows)
    out_json = tmp_path / "tb.json"
    rc = run_behavior_time_budget_cli(
        events_csv=ev_csv,
        start_time=0.0,
        end_time=10.0,
        bout_behaviors="groom",
        bout_gap_seconds=1.0,
        json_out=out_json,
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["bouts"][0]["bout_count"] == 1
    assert payload["bouts"][0]["total_duration"] == pytest.approx(10.0)

    obs1_csv = tmp_path / "obs_one_events.csv"
    obs2_csv = tmp_path / "obs_two_events.csv"
    for p, evs in (
        (
            obs1_csv,
            [
                {
                    "Recording time": 1.0,
                    "Subject": "M1",
                    "Behavior": "run",
                    "Event": "START",
                },
                {
                    "Recording time": 4.0,
                    "Subject": "M1",
                    "Behavior": "run",
                    "Event": "STOP",
                },
                {
                    "Recording time": 5.0,
                    "Subject": "M1",
                    "Behavior": "run",
                    "Event": "START",
                },
            ],
        ),
        (
            obs2_csv,
            [
                {
                    "Recording time": 6.0,
                    "Subject": "M1",
                    "Behavior": "run",
                    "Event": "STOP",
                },
                {
                    "Recording time": 10.0,
                    "Subject": "M1",
                    "Behavior": "run",
                    "Event": "START",
                },
                {
                    "Recording time": 15.0,
                    "Subject": "M1",
                    "Behavior": "run",
                    "Event": "STOP",
                },
            ],
        ),
    ):
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(
                fh, fieldnames=["Recording time", "Subject", "Behavior", "Event"]
            )
            w.writeheader()
            w.writerows(evs)

    tab_csv = tmp_path / "tab.csv"
    agg_csv = tmp_path / "agg.csv"
    rc_exp = run_boris_export_cli(
        events_csvs=[obs1_csv, obs2_csv],
        tabular_csv=tab_csv,
        aggregated_csv=agg_csv,
    )
    assert rc_exp == 0
    with tab_csv.open(encoding="utf-8") as fh:
        tab_rows = list(csv.DictReader(fh))
    assert {r["Observation id"] for r in tab_rows} == {"obs_one", "obs_two"}
    with agg_csv.open(encoding="utf-8") as fh:
        agg_rows = list(csv.DictReader(fh))
    assert len(agg_rows) == 2
    assert [r["Observation id"] for r in agg_rows] == ["obs_one", "obs_two"]
    assert float(agg_rows[0]["Duration (s)"]) == pytest.approx(3.0)
    assert float(agg_rows[1]["Duration (s)"]) == pytest.approx(5.0)


def test_paper_writer_project_workspace_artifact_store_and_tracking_glob(
    tmp_path: Path,
) -> None:
    from annolid.domain.behavior_agent import AnalysisRun, Episode, TaskPlan
    from annolid.services.behavior_agent.artifact_store import (
        BehaviorAgentArtifactStore,
    )
    from annolid.services.paper_writer import (
        LiteratureResult,
        _escape_latex_text,
        _markdown_inline_to_latex,
        build_bibtex,
    )
    from annolid.services.project_workspace import (
        compute_project_workflow_status,
        register_project_videos,
        resolve_project_video_paths,
        scan_project_statistics,
    )
    from annolid.services.tracking import has_tracking_completion_artifacts

    escaped = _escape_latex_text(r"a\b{c}~^")
    assert r"\textbackslash{}" in escaped
    assert r"\textbackslash\{\}" not in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"\textasciicircum{}" in escaped
    bib = build_bibtex(
        [
            LiteratureResult(
                source="crossref",
                title="Test {Paper}",
                authors=("Alice Smith",),
                year=2025,
                venue="Nature",
                doi="10.1000/a{b}\ninjected",
                abs_url="https://example.org/p?a={1}\nline2",
            )
        ]
    )
    assert "\ninjected" not in bib
    assert "\nline2" not in bib
    assert r"\{b\}" in bib
    assert r"\{1\}" in bib
    inline = _markdown_inline_to_latex("[link](https://example.org/x{1})")
    assert r"\href{https://example.org/x\{1\}}{link}" == inline

    missing_dir = tmp_path / "does_not_exist"
    status = compute_project_workflow_status(missing_dir, config={})
    assert status["completed_count"] == 0

    outside = tmp_path / "outside_secret"
    outside.mkdir()
    (outside / "secret.mp4").write_bytes(b"vid")
    proj = tmp_path / "proj"
    proj.mkdir()
    bad_cfg = {
        "directories": {"videos": "../outside_secret", "images": "../outside_secret"}
    }
    assert resolve_project_video_paths(proj, bad_cfg) == []
    stats = scan_project_statistics(proj, bad_cfg)
    assert stats["total_videos"] == 0
    with pytest.raises(ValueError, match="escapes project root"):
        register_project_videos(proj, bad_cfg, [outside / "secret.mp4"])

    store = BehaviorAgentArtifactStore(tmp_path / "agent_runs")
    ep = Episode(episode_id="ep1", video_path="v.mp4", fps=30.0, total_frames=10)
    plan = TaskPlan(assay_type="open_field")
    for bad_id in ("../escape", "a/b", r"a\b", "..", ".", ""):
        with pytest.raises(ValueError, match="Invalid analysis run_id"):
            store.write_run(
                analysis_run=AnalysisRun(
                    run_id=bad_id,
                    episode_id="ep1",
                    status="completed",
                    model_policy="default",
                ),
                episode=ep,
                task_plan=plan,
                track_artifacts=[],
                behavior_segments=[],
                memory_records=[],
            )
    manifest = store.write_run(
        analysis_run=AnalysisRun(
            run_id="run_ok_01",
            episode_id="ep1",
            status="completed",
            model_policy="default",
        ),
        episode=ep,
        task_plan=plan,
        track_artifacts=[],
        behavior_segments=[],
        memory_records=[],
        report_text="# Report\n",
    )
    assert manifest.is_file()

    bracket_dir = tmp_path / "out[1]"
    bracket_dir.mkdir()
    (bracket_dir / "trial[0]_tracking.csv").write_text("frame\n0\n", encoding="utf-8")
    assert (
        has_tracking_completion_artifacts(
            video_path=str(tmp_path / "trial[0].mp4"),
            output_folder=str(bracket_dir),
            total_frames=10,
        )
        is True
    )


# ---------------------------------------------------------------------------
# 7. Realtime, Image Editing & Sim2Real
# ---------------------------------------------------------------------------


def test_realtime_mediapipe_config_play_network_and_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.realtime.config import Config
    from annolid.realtime.decision import DecisionProcess
    from annolid.realtime.mediapipe_engine import MediaPipeEngine, MediaPipeResult
    from annolid.realtime.perception import PerceptionProcess, create_config_from_args
    from annolid.realtime.play_network import RemoteData, yaml_loads

    assert Config().publisher_address == "tcp://127.0.0.1:5555"
    assert create_config_from_args([]).publisher_address == "tcp://127.0.0.1:5555"

    assert MediaPipeEngine._normalize_model_identifier("hands") == "mediapipe_hands"
    assert MediaPipeEngine._normalize_model_identifier("face") == "mediapipe_face"
    assert MediaPipeEngine._normalize_model_identifier("pose") == "mediapipe_pose"

    eng = MediaPipeEngine.__new__(MediaPipeEngine)
    eng.model_identifier = "hands"
    downloaded_urls: list[str] = []

    class _FakeResp:
        def __init__(self) -> None:
            self._sent = False

        def read(self, _n: int = -1) -> bytes:
            if self._sent:
                return b""
            self._sent = True
            return b"fake-task-bytes"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        MediaPipeEngine,
        "_resolve_writable_models_dir",
        staticmethod(lambda _b: tmp_path),
    )
    monkeypatch.setattr(
        urllib_request,
        "urlopen",
        lambda req, timeout=None: (downloaded_urls.append(req.full_url), _FakeResp())[
            1
        ],
    )
    monkeypatch.setattr(
        "annolid.realtime.mediapipe_engine.Path.is_file",
        lambda self: str(self).startswith(str(tmp_path)) and self.exists(),
    )
    resolved_model = eng._ensure_model_exists()
    assert resolved_model.name == "hand_landmarker.task"
    assert downloaded_urls == [MediaPipeEngine.MODEL_URLS["mediapipe_hands"]]

    drawn_connections: list[Any] = []
    fake_drawing = SimpleNamespace(
        draw_landmarks=lambda frame, lms, conns: drawn_connections.append(conns)
    )
    fake_pose = SimpleNamespace(
        PoseLandmarksConnections=SimpleNamespace(POSE_CONNECTIONS=[(0, 1)])
    )
    fake_vision = types.ModuleType("mediapipe.tasks.python.vision")
    fake_vision.drawing_utils = fake_drawing
    fake_vision.face_landmarker = SimpleNamespace()
    fake_vision.hand_landmarker = SimpleNamespace()
    fake_vision.pose_landmarker = fake_pose
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", fake_vision)
    monkeypatch.setitem(
        sys.modules, "mediapipe.tasks.python.vision.drawing_utils", fake_drawing
    )
    monkeypatch.setitem(
        sys.modules, "mediapipe.tasks.python.vision.pose_landmarker", fake_pose
    )
    monkeypatch.setitem(
        sys.modules, "mediapipe.tasks.python.vision.hand_landmarker", SimpleNamespace()
    )
    monkeypatch.setitem(
        sys.modules, "mediapipe.tasks.python.vision.face_landmarker", SimpleNamespace()
    )
    res = MediaPipeResult(
        model_type="pose",
        landmarks=SimpleNamespace(pose_landmarks=[[SimpleNamespace(x=0.5, y=0.5)]]),
        norm_landmarks=[[[0.5, 0.5, 1.0]]],
        orig_img=np.zeros((16, 16, 3), dtype=np.uint8),
    )
    res.plot()
    assert drawn_connections == [[(0, 1)]]

    install_called: list[bool] = []
    monkeypatch.setattr(MediaPipeEngine, "is_installed", staticmethod(lambda: False))
    monkeypatch.setattr(
        MediaPipeEngine,
        "install",
        staticmethod(lambda: (install_called.append(True), True)[1]),
    )
    pproc = PerceptionProcess.__new__(PerceptionProcess)
    pproc.config = Config(model_base_name="mediapipe_pose")

    async def _enter_ctx():
        async with pproc._model_context():
            pass

    with pytest.raises(ImportError, match="pip install mediapipe"):
        asyncio.run(_enter_ctx())
    assert install_called == []

    rd = RemoteData()
    oversized_hdr = struct.pack(">II", rd.max_metadata_bytes + 1, 0)

    class _FakeSock:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def recv(self, n: int) -> bytes:
            out = self._data[:n]
            self._data = self._data[n:]
            return out

    with pytest.raises(ValueError, match="exceeds safety limit"):
        rd.read_msg(_FakeSock(oversized_hdr), (), b"")

    with pytest.raises(Exception):
        yaml_loads("!!python/object/apply:os.system ['echo pwned']")

    with pytest.raises(ValueError, match="Unexpected binary payload"):
        meta = b"- started_recording\n- null\n"
        rd.decode_data(meta + b"extra", (len(meta), 5))

    dproc = DecisionProcess.__new__(DecisionProcess)
    dproc.target_behavior = "groom"
    dproc.min_confidence = 0.5
    dproc.camera_id = "cam0"
    assert (
        dproc._matches_detection(
            {"behavior": "groom", "confidence": 0.9, "metadata": "not-a-dict"}
        )
        is False
    )


def test_openai_compat_dns_ssrf_redirect_downgrade_and_http_post_scheme(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.image_editing.backends.openai_compat_backend import (
        OpenAICompatImageBackend,
        _SafeRedirectHandler,
        _is_private_or_loopback_host,
    )
    from annolid.image_editing.errors import ImageEditingError

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *_a, **_k: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 0))
        ]
        if host == "rebind.evil.test"
        else [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )
    assert _is_private_or_loopback_host("rebind.evil.test") is True
    assert _is_private_or_loopback_host("public.example.com") is False

    handler = _SafeRedirectHandler(allow_private_targets=False)
    req = urllib_request.Request("https://public.example.com/v1/images")
    with pytest.raises(urllib_error.HTTPError, match="downgrade"):
        handler.redirect_request(
            req, io.BytesIO(), 302, "Found", {}, "http://public.example.com/v1/images"
        )
    with pytest.raises(urllib_error.HTTPError, match="private/loopback"):
        handler.redirect_request(
            req, io.BytesIO(), 302, "Found", {}, "https://rebind.evil.test/secret"
        )

    be = OpenAICompatImageBackend(model="m", base_url="https://public.example.com/v1")
    with pytest.raises(ImageEditingError, match="only http:// and https://"):
        be._http_post("file:///etc/passwd", body=b"{}", headers={})
    with pytest.raises(ImageEditingError, match="private/loopback"):
        be._http_post(
            "https://rebind.evil.test/v1/images/generations", body=b"{}", headers={}
        )

    be_priv = OpenAICompatImageBackend(
        model="m",
        base_url="https://rebind.evil.test/v1",
        allow_private_host=True,
    )
    monkeypatch.setattr(
        be_priv, "_open_url", lambda req, *, allow_private: b'{"ok":true}'
    )
    assert (
        be_priv._http_post(
            "https://rebind.evil.test/v1/images/generations", body=b"{}", headers={}
        )
        == b'{"ok":true}'
    )


def test_sim2real_static_server_scope_sanitized_stems_and_no_val_leak(
    tmp_path: Path,
) -> None:
    from annolid.sim2real import generators as gen

    assert "/" not in gen._sanitize_stem_token("../../evil/scene")
    assert "\\" not in gen._sanitize_stem_token(r"..\..\evil\scene")
    assert gen._sanitize_stem_token("..", fallback="safe") == "safe"

    img_path = tmp_path / "only.jpg"
    cv2.imwrite(str(img_path), np.full((64, 64, 3), 128, dtype=np.uint8))
    single_rec = {
        "stem": "../bad/stem",
        "source_group": "single_group",
        "image_path": str(img_path),
        "width": 64,
        "height": 64,
        "instances": [
            {
                "group_id": 1,
                "label": "mouse_1",
                "class_name": "mouse",
                "polygons": [[[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]]],
                "parts": {},
                "keypoints": [{"name": "nose", "x": 20.0, "y": 20.0, "v": 2}],
            }
        ],
    }
    _yaml, cls_names, _kps, train_recs, val_recs, _sem = gen._export_yolo_dataset(
        [single_rec, dict(single_rec, stem="copy_2")],
        yolo_dir=tmp_path / "yolo",
        task="yolo_pose",
        export_level="instances",
        species="mouse",
        val_fraction=0.2,
        seed=42,
    )
    assert len(train_recs) == 2
    assert val_recs == []
    train_imgs = list((tmp_path / "yolo" / "images" / "train").glob("*"))
    assert len(train_imgs) == 2

    coco_kp_dir, _spec = gen._export_coco_keypoints_dataset(
        train_records=train_recs,
        val_records=val_recs,
        coco_dir=tmp_path / "coco_kp",
        species="mouse",
        pose_schema="mouse13",
    )
    valid_kp = json.loads(
        (coco_kp_dir / "valid" / "annotations.json").read_text(encoding="utf-8")
    )
    assert valid_kp["images"] == []
    assert valid_kp["annotations"] == []

    coco_seg_dir = gen._export_coco_seg_dataset(
        train_records=train_recs,
        val_records=val_recs,
        coco_dir=tmp_path / "coco_seg",
        class_names=cls_names,
        export_level="instances",
        species="mouse",
    )
    val_seg = json.loads(
        (coco_seg_dir / "annotations" / "val.json").read_text(encoding="utf-8")
    )
    assert val_seg["images"] == []
    assert val_seg["annotations"] == []

    src = Path(gen.__file__).read_text(encoding="utf-8")
    assert "_start_static_server(REPO_ROOT)" not in src
    assert "_start_static_server(THREEJS_ROOT)" in src
