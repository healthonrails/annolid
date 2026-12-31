"""Regression tests for Wave 2A ML, pose metrics, PDF rendering, QC, and behavior fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# 1. Canonical COCO OKS & collinear scale fallback
# ---------------------------------------------------------------------------


def test_canonical_pose_metrics_standard_coco_oks_and_collinear_scale() -> None:
    from annolid.domain.pose_metrics import (
        default_oks_sigmas,
        oks_from_error,
        oks_from_squared_error,
    )
    from annolid.postprocessing.pose_evaluation import _compute_instance_oks
    from annolid.annotation.pose_interop.model import PoseInstance, PosePoint
    from annolid.segmentation.dino_kpseg.eval import (
        _gt_instance_scale_px,
        default_oks_sigmas as eval_default_oks_sigmas,
        oks_from_error as eval_oks_from_error,
    )
    from annolid.segmentation.maskrcnn.keypoint_rcnn_train import compute_oks

    expected = math.exp(-(10.0**2) / (2.0 * (100.0**2) * ((2.0 * 0.067) ** 2)))
    assert oks_from_error(10.0, 100.0, 0.067) == pytest.approx(expected)
    assert eval_oks_from_error(
        error_px=10.0, scale_px=100.0, sigma=0.067
    ) == pytest.approx(expected)
    assert oks_from_squared_error(100.0, 10000.0, 0.067) == pytest.approx(expected)
    assert default_oks_sigmas(
        kpt_count=2, keypoint_names=["nose", "tail"]
    ) == eval_default_oks_sigmas(kpt_count=2, keypoint_names=["nose", "tail"])

    # pose_evaluation and keypoint_rcnn_train agree with canonical COCO OKS.
    gt = SimpleNamespace(
        instance_name="mouse_1",
        keypoints={"nose": PosePoint(10.0, 10.0, 2, 1.0)},
        bbox=(0.0, 0.0, 100.0, 100.0),
    )
    pred = PoseInstance(
        instance_name="mouse_1",
        keypoints={"nose": PosePoint(20.0, 10.0, 2, 1.0)},
    )
    oks_eval, dist, n_vis = _compute_instance_oks(
        gt,  # type: ignore[arg-type]
        pred,
        keypoints=["nose"],
        sigmas={"nose": 0.067},
    )
    assert n_vis == 1
    assert dist == pytest.approx(10.0)
    assert oks_eval == pytest.approx(expected)
    assert compute_oks(
        [10.0, 10.0, 2], [20.0, 10.0, 2], 10000.0, [0.067]
    ) == pytest.approx(expected)

    # Collinear keypoints must fall back to max(box_w, box_h), not collapse to 1.0.
    collinear_h = np.array([[0.1, 0.5, 2.0], [0.6, 0.5, 2.0]], dtype=np.float32)
    assert _gt_instance_scale_px(collinear_h, image_hw=(100, 200)) == pytest.approx(
        100.0
    )
    collinear_v = np.array([[0.2, 0.1, 2.0], [0.2, 0.9, 2.0]], dtype=np.float32)
    assert _gt_instance_scale_px(collinear_v, image_hw=(100, 200)) == pytest.approx(
        80.0
    )


# ---------------------------------------------------------------------------
# 2. Shared pure-Python Hungarian solver & polynomial scaling
# ---------------------------------------------------------------------------


def test_shared_linear_assignment_pure_python_and_dino_tracker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.utils.assignment import solve_linear_assignment
    from annolid.tracking.dino_keypoint_tracker import DinoKeypointTracker
    from annolid.tracking.dino_keypoint_types import Candidate

    # Sparse matrix with negative costs + forbidden None entries.
    matrix: list[list[float | None]] = [
        [10.0, -5.0, None],
        [-2.0, None, -1.0],
        [None, -4.0, -3.0],
    ]
    res_scipy = solve_linear_assignment(matrix, use_scipy=True)
    res_py = solve_linear_assignment(matrix, use_scipy=False)
    assert res_py == res_scipy == [(0, 1), (1, 0), (2, 2)]

    # Polynomial scaling: 24x24 pure-Python Kuhn-Munkres completes in milliseconds.
    n = 24
    large: list[list[float | None]] = [
        [0.0 if r == c else float((r + c + 1) % 7 + 1) for c in range(n)]
        for r in range(n)
    ]
    t0 = time.perf_counter()
    pairs = solve_linear_assignment(large, use_scipy=False)
    elapsed = time.perf_counter() - t0
    assert pairs == [(i, i) for i in range(n)]
    assert elapsed < 1.0

    # DinoKeypointTracker._resolve_assignments_hungarian uses shared solver
    # when scipy.optimize is unavailable (no exponential DFS).
    import torch

    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    tracker = object.__new__(DinoKeypointTracker)
    tracker.tracks = {}
    num_tracks = 14
    desc = torch.zeros(4)
    candidates: dict[str, list[Candidate]] = {}
    for idx in range(num_tracks):
        key = f"kp_{idx}"
        candidates[key] = [
            Candidate(
                rc=(idx, idx),
                xy=(float(idx), float(idx)),
                score=10.0,
                similarity=0.9,
                descriptor=desc,
            ),
            Candidate(
                rc=(idx, (idx + 1) % num_tracks),
                xy=(float(idx), float((idx + 1) % num_tracks)),
                score=1.0,
                similarity=0.5,
                descriptor=desc,
            ),
        ]
    assigned = tracker._resolve_assignments_hungarian(candidates)
    assert len(assigned) == num_tracks
    for idx in range(num_tracks):
        cand = assigned[f"kp_{idx}"]
        assert cand is not None
        assert cand.rc == (idx, idx)


# ---------------------------------------------------------------------------
# 3. Shared PDF RGB renderer
# ---------------------------------------------------------------------------


def test_shared_pdf_rgb_renderer_colorspace_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.core.media.pdf_render import render_pdf_page_rgb
    from annolid.services.frame_results import BasePdfPageProcessor
    from annolid.services.ocr_service import _render_fitz_page_rgb

    sentinel_rgb = object()
    monkeypatch.setitem(sys.modules, "pymupdf", SimpleNamespace(csRGB=sentinel_rgb))

    calls: list[dict[str, Any]] = []

    class FakePage:
        def __init__(self, n: int, reject_colorspace: bool = False) -> None:
            self.n = n
            self.reject_colorspace = reject_colorspace

        def get_pixmap(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            if self.reject_colorspace and "colorspace" in kwargs:
                raise TypeError("unexpected keyword argument 'colorspace'")
            data = np.full((4, 5, self.n), 123, dtype=np.uint8)
            return SimpleNamespace(height=4, width=5, n=self.n, samples=data.tobytes())

    rgb3 = render_pdf_page_rgb(FakePage(3), dpi=150)
    assert rgb3.shape == (4, 5, 3)
    assert calls[-1]["colorspace"] is sentinel_rgb
    assert calls[-1]["alpha"] is False
    assert calls[-1]["dpi"] == 150

    rgb_gray = BasePdfPageProcessor.render_page_rgb(FakePage(1), dpi=120)
    assert rgb_gray.shape == (4, 5, 3)
    assert rgb_gray.flags["C_CONTIGUOUS"]

    rgb_rgba = _render_fitz_page_rgb(FakePage(4, reject_colorspace=True), dpi=96)
    assert rgb_rgba.shape == (4, 5, 3)
    assert rgb_rgba.flags["C_CONTIGUOUS"]


# ---------------------------------------------------------------------------
# 4. DiffusersBackend: B004-free callable check, no duplicate _configure_pipe, EditCancelledError
# ---------------------------------------------------------------------------


def test_diffusers_backend_from_pipe_skip_reconfigure_and_cancel_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image
    from annolid.image_editing.backends.diffusers_backend import (
        DiffusersBackend,
        EditCancelledError,
    )
    from annolid.image_editing.types import ImageEditRequest

    configure_calls = 0
    from_pretrained_calls = 0

    class FakeSwitchedPipe:
        def __init__(self) -> None:
            self.to_called = False
            self.pb_disabled = False

        def to(self, _device: str) -> None:
            self.to_called = True
            raise RuntimeError("accelerate hooks already attached")

        def set_progress_bar_config(self, disable: bool = False) -> None:
            self.pb_disabled = disable

        def __call__(self, prompt: str, callback_on_step_end=None, **_kw: Any):
            if callback_on_step_end is not None:
                callback_on_step_end(self, 0, 0, {})
            return SimpleNamespace(images=[Image.new("RGB", (16, 16), (10, 20, 30))])

    class FakeInpaintLoader:
        @classmethod
        def from_pipe(cls, existing: Any) -> FakeSwitchedPipe:
            return FakeSwitchedPipe()

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
            nonlocal from_pretrained_calls
            from_pretrained_calls += 1
            raise AssertionError(
                "from_pretrained must not be triggered after from_pipe"
            )

    fake_diffusers = SimpleNamespace(
        AutoPipelineForInpainting=FakeInpaintLoader,
        DiffusionPipeline=FakeInpaintLoader,
    )
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    backend = DiffusersBackend(model_id="fake/model", device="cpu")
    orig_configure = backend._configure_pipe

    def _counting_configure(pipe: Any, *, device: str) -> None:
        nonlocal configure_calls
        configure_calls += 1
        orig_configure(pipe, device=device)

    monkeypatch.setattr(backend, "_configure_pipe", _counting_configure)
    backend._pipes["text_to_image"] = SimpleNamespace(kind="existing")
    backend._pipe = backend._pipes["text_to_image"]

    switched = backend._get_pipe("inpaint")
    assert isinstance(switched, FakeSwitchedPipe)
    assert switched.to_called is False
    assert switched.pb_disabled is True
    assert configure_calls == 0
    assert from_pretrained_calls == 0

    # Cooperative cancellation raises EditCancelledError directly without wrapping.
    class CancellingPipe:
        def __call__(self, prompt: str, callback_on_step_end=None, **_kw: Any):
            backend.cancel()
            if callback_on_step_end is not None:
                callback_on_step_end(self, 0, 0, {})
            return SimpleNamespace(images=[])

    backend._pipes["text_to_image"] = CancellingPipe()
    req = ImageEditRequest(prompt="test", mode="text_to_image", width=16, height=16)
    with pytest.raises(EditCancelledError):
        backend.run(req)


# ---------------------------------------------------------------------------
# 5. ML / Adapter / Pose / Tracker / CRF / QC P2 fixes
# ---------------------------------------------------------------------------


def test_dino_kpseg_adapter_rgba_and_invisible_keypoints() -> None:
    from annolid.core.models.adapters.dino_kpseg_adapter import DinoKPSEGAdapter
    from annolid.core.models.base import ModelRequest

    adapter = DinoKPSEGAdapter(weight_path="dummy.pt", bbox_padding_px=0.0)
    adapter._keypoint_names = ["nose", "ear", "tail"]

    # RGBA -> BGR must drop alpha and reverse RGB -> BGR.
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[..., 0] = 10  # R
    rgba[..., 1] = 20  # G
    rgba[..., 2] = 30  # B
    rgba[..., 3] = 255  # A
    bgr = adapter._load_image_bgr(ModelRequest(task="track_keypoints", image=rgba))
    assert bgr.shape == (4, 4, 3)
    assert tuple(int(v) for v in bgr[0, 0]) == (30, 20, 10)

    # Invisible (0, 0) keypoint must NOT pull bbox to (0, 0).
    dets = adapter._detections_from_keypoints(
        {
            "nose": (100.0, 120.0, True, 0.9),
            "ear": (140.0, 160.0, True, 0.8),
            "tail": (0.0, 0.0, False, 0.0),
        },
        image_hw=(200, 200),
    )
    assert len(dets) == 1
    assert dets[0].bbox_xyxy == pytest.approx((100.0, 120.0, 140.0, 160.0))

    # Invisible seed keypoints must NOT be sent to apply_external_corrections.
    recorded_corrections: list[dict[str, tuple[float, float]]] = []

    class FakeTracker:
        def update(self, _img: Any) -> dict[str, Any]:
            return {}

        def apply_external_corrections(
            self, corr: dict[str, tuple[float, float]]
        ) -> None:
            recorded_corrections.append(dict(corr))

    class FakeKP:
        def __init__(self, x: float, y: float, visible: bool) -> None:
            self.x = x
            self.y = y
            self.visible = visible
            self.confidence = 0.5

        def update(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)

    kps = {
        "nose": FakeKP(50.0, 60.0, True),
        "ear": FakeKP(80.0, 90.0, True),
        "tail": FakeKP(0.0, 0.0, False),
    }

    class FakeRegistry:
        def apply_tracker_results(self, _res: Any) -> None:
            pass

        def get_keypoint(self, name: str) -> Any:
            return kps.get(name)

    adapter._tracker = FakeTracker()
    adapter._registry = FakeRegistry()
    adapter._update_and_detect(
        np.zeros((100, 100, 3), dtype=np.uint8),
        frame_hw=(100, 100),
        seed_keypoints={
            "nose": (55.0, 65.0, True),
            "tail": (0.0, 0.0, False),
        },
    )
    assert recorded_corrections == [{"nose": (55.0, 65.0)}]


def test_maskrcnn_adapter_mps_normalized_float_rgba_and_inference_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from annolid.core.models.adapters.maskrcnn_torchvision import (
        TorchvisionMaskRCNNAdapter,
    )
    from annolid.core.models.base import ModelRequest

    inference_flags: list[bool] = []
    seen_tensors: list[torch.Tensor] = []

    class FakeModel:
        def to(self, _dev: Any) -> None:
            pass

        def eval(self) -> None:
            pass

        def __call__(self, batch: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
            inference_flags.append(torch.is_inference_mode_enabled())
            seen_tensors.extend(batch)
            return [
                {
                    "boxes": torch.tensor([[1.0, 2.0, 10.0, 12.0]]),
                    "labels": torch.tensor([1]),
                    "scores": torch.tensor([0.9]),
                }
            ]

    adapter = TorchvisionMaskRCNNAdapter(model_factory=FakeModel, device="cpu")
    # Already-normalized [0, 1] float32 RGBA image must NOT be divided by 255.0.
    img_float = np.full((8, 8, 4), 0.5, dtype=np.float32)
    resp = adapter.predict(ModelRequest(task="detect", image=img_float))
    assert resp.meta["num_detections"] == 1
    assert inference_flags == [True]
    assert seen_tensors[0].shape == (3, 8, 8)
    assert float(seen_tensors[0].mean().item()) == pytest.approx(0.5)

    # Device selection prefers mps when cuda unavailable and mps available.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    mps_adapter = TorchvisionMaskRCNNAdapter(model_factory=FakeModel)
    mps_adapter.load()
    assert mps_adapter._device is not None
    assert mps_adapter._device.type == "mps"


def test_fastpose_trainer_guards_unupdated_ema_and_atomic_save(tmp_path: Path) -> None:
    import torch
    from annolid.pose.trainer import _atomic_torch_save, _ModelEMA

    model = torch.nn.Linear(4, 2)
    ema = _ModelEMA(model)
    assert ema.updates == 0
    with torch.no_grad():
        model.weight.fill_(3.0)
    # With ema.updates == 0, final_model selection falls back to model, not untouched ema.ema.
    chosen = ema.ema if (ema is not None and ema.updates > 0) else model
    assert chosen is model

    dest = tmp_path / "ckpt.pt"
    _atomic_torch_save({"val": 42}, dest)
    assert dest.is_file()
    assert not list(tmp_path.glob("*.tmp"))


def test_pose_temporal_updates_heading_in_place_after_flip_interpolation() -> None:
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.pose.temporal import smooth_pose_dataset_temporal

    # Frame 0: right (+x); Frame 1: flipped (-x); Frame 2: right (+x); Frame 3: flipped (-x); Frame 4: right (+x)
    # Without updating headings[1] in-place after fixing frame 1, frame 2 sees inverted h_prev!
    frames = []
    orientations = [1, -1, 1, -1, 1]
    for fidx, sign in enumerate(orientations):
        head_x = 100.0 + 30.0 * sign
        tail_x = 100.0 - 30.0 * sign
        frames.append(
            PoseFrame(
                frame_index=fidx,
                instances=[
                    PoseInstance(
                        instance_name="m1",
                        track_id=1,
                        keypoints={
                            "nose": PosePoint(head_x, 50.0, 2, 1.0),
                            "tail_base": PosePoint(tail_x, 50.0, 2, 1.0),
                        },
                    )
                ],
            )
        )
    ds = PoseDataset(keypoints=["nose", "tail_base"], frames=frames)
    smoothed = smooth_pose_dataset_temporal(
        ds,
        min_cutoff=100.0,
        beta=1.0,
        guard_180_flip=True,
    )
    # Both frame 1 and frame 3 should be corrected to face +x (nose.x > tail_base.x)
    # AND frame 2 must remain facing +x (not flipped by stale headings[1]).
    for fidx in (0, 1, 2, 3, 4):
        kps = smoothed.frames[fidx].instances[0].keypoints
        assert kps["nose"].x > kps["tail_base"].x, f"frame {fidx} heading wrong: {kps}"


def test_deep_sort_xywh_to_tlwh_list_and_empty() -> None:
    import torch
    from annolid.tracker.deep_sort import DeepSort

    res_list = DeepSort._xywh_to_tlwh([[10.0, 20.0, 4.0, 6.0]])
    assert res_list.shape == (1, 4)
    assert np.allclose(res_list[0], [8.0, 17.0, 4.0, 6.0])

    res_empty_list = DeepSort._xywh_to_tlwh([])
    assert res_empty_list.size == 0

    res_empty_arr = DeepSort._xywh_to_tlwh(np.empty((0, 4), dtype=np.float32))
    assert res_empty_arr.shape == (0, 4)

    res_tensor = DeepSort._xywh_to_tlwh(torch.tensor([[10.0, 20.0, 4.0, 6.0]]))
    assert torch.allclose(res_tensor, torch.tensor([[8.0, 17.0, 4.0, 6.0]]))


def test_crf_refinement_rgb_array_sanitizes_nan_and_inf() -> None:
    from annolid.segmentation.crf_refinement import _rgb_array

    img = np.array(
        [[[np.nan, np.inf, -np.inf], [0.5, 1.0, 0.0]]],
        dtype=np.float32,
    )
    out = _rgb_array(img)
    assert out.dtype == np.uint8
    assert out.shape == (1, 2, 3)
    assert tuple(int(v) for v in out[0, 0]) == (0, 255, 0)
    assert tuple(int(v) for v in out[0, 1]) == (127, 255, 0)

    all_nan = np.full((2, 2, 3), np.nan, dtype=np.float32)
    out_nan = _rgb_array(all_nan)
    assert out_nan.dtype == np.uint8
    assert int(out_nan.sum()) == 0


def test_identity_governor_in_not_in_bool_vs_int_distinction() -> None:
    from annolid.postprocessing.identity_governor import (
        IdentityGovernor,
        MetricCondition,
    )

    gov = object.__new__(IdentityGovernor)
    gov._resolve_metric = lambda m: m  # type: ignore[method-assign]

    assert (
        gov._condition_matches({"flag": 0}, MetricCondition("flag", "in", [False]))
        is False
    )
    assert (
        gov._condition_matches({"flag": 0}, MetricCondition("flag", "not_in", [False]))
        is True
    )
    assert (
        gov._condition_matches({"flag": 1}, MetricCondition("flag", "in", [True]))
        is False
    )
    assert (
        gov._condition_matches({"flag": False}, MetricCondition("flag", "in", [0]))
        is False
    )
    assert (
        gov._condition_matches({"flag": True}, MetricCondition("flag", "in", [1]))
        is False
    )
    assert (
        gov._condition_matches({"flag": True}, MetricCondition("flag", "in", [True]))
        is True
    )
    assert (
        gov._condition_matches({"flag": 1}, MetricCondition("flag", "in", [True, "1"]))
        is True
    )


def test_temporal_identity_repair_synthetic_id_no_collision(tmp_path: Path) -> None:
    from annolid.postprocessing.temporal_identity_repair import (
        _choose_reference_templates,
    )

    # First two shapes share duplicate ID "dup", third has real ID "track_1".
    # Synthetic IDs must skip "track_1" instead of overwriting it!
    shapes = [
        {
            "label": "mouse_dup",
            "group_id": "dup",
            "shape_type": "polygon",
            "points": [[0, 0], [10, 0], [10, 10]],
        },
        {
            "label": "mouse_dup",
            "group_id": "dup",
            "shape_type": "polygon",
            "points": [[20, 0], [30, 0], [30, 10]],
        },
        {
            "label": "mouse_1",
            "group_id": "track_1",
            "shape_type": "polygon",
            "points": [[40, 0], [50, 0], [50, 10]],
        },
    ]
    templates = _choose_reference_templates(
        [(0, tmp_path / "000000000.json", {"shapes": shapes})],
        start_frame=0,
        expected_instance_count=3,
    )
    assert len(templates) == 3
    assert "track_1" in templates
    assert templates["track_1"].label == "mouse_1"


def test_glitter_word_boundary_matching_avoids_substring_false_positives() -> None:
    from annolid.postprocessing.glitter import (
        _compile_zone_masks,
        _has_label_token,
        _is_tracked_subject_label,
    )

    # False-positive substrings must NOT match.
    assert _has_label_token("nonrearing", "rearing") is False
    assert _has_label_token("ozone", "zone") is False
    assert _has_label_token("upright", "right") is False
    assert _has_label_token("diagnose", "nose") is False
    assert _has_label_token("objective", "object") is False

    # Valid CamelCase and delimited labels MUST still match.
    assert _has_label_token("RightZone", "right") is True
    assert _has_label_token("RightZone", "zone") is True
    assert _has_label_token("RightChamber", "right") is True
    assert _has_label_token("wall_rearing", "rearing") is True
    assert _has_label_token("novel_object", "object") is True
    assert _has_label_token("animal_nose", "nose") is True

    # "upright" zone must not be selected as right_zone_box.
    _compiled, right_box = _compile_zone_masks(
        [{"label": "upright", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]}],
        height=20,
        width=20,
    )
    assert right_box is None

    # Subjects named "nonrearing" or "ozone" remain tracked subjects.
    assert _is_tracked_subject_label(
        "nonrearing",
        explicit_subjects=(),
        behaviors=(),
        zones_names=(),
        pure_keypoints=set(),
    )
    assert _is_tracked_subject_label(
        "ozone",
        explicit_subjects=(),
        behaviors=(),
        zones_names=(),
        pure_keypoints=set(),
    )


# ---------------------------------------------------------------------------
# 6. Behavior, BORIS, Cohort, Time Budget, TCN, Polygon Classifier, Bout Scoring
# ---------------------------------------------------------------------------


def test_describe_timeline_signature_check_end_time_and_cached_rate_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.behavior.describe_timeline import (
        build_timeline_intervals,
        call_describe_with_resilience,
        describe_video_behavior_headless,
        save_timeline_sidecar,
    )
    import annolid.core.media.video as video_mod

    # 1. Internal TypeError must NOT trigger a second call to describe_fn.
    call_count = 0

    def buggy_describe(
        *, image_items, prompt, provider, model, settings, cancel_event, stream=False
    ):
        nonlocal call_count
        call_count += 1
        raise TypeError("internal bug inside provider")

    with pytest.raises(TypeError, match="internal bug inside provider"):
        call_describe_with_resilience(
            describe_fn=buggy_describe,
            image_items=["img"],
            prompt="p",
            provider="openai",
            model="gpt-4o-mini",
            settings={},
            request_interval_seconds=0.0,
        )
    assert call_count == 1

    # 2. Final interval end_time reflects end_frame when end_frame > start_frame.
    intervals = build_timeline_intervals(
        points=[
            {"frame": 0, "timestamp": "00:00:00", "description": "resting"},
            {"frame": 30, "timestamp": "00:00:01", "description": "grooming"},
        ],
        end_frame=120,
        fps=30.0,
    )
    assert intervals[-1]["start_time"] == "00:00:01"
    assert intervals[-1]["end_time"] == "00:00:04"

    # 3. Rate-limited on batch 1 with cached skips must report ok=False.
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake")
    save_timeline_sidecar(
        video_file,
        fps=10.0,
        num_frames=30,
        intervals=[
            {
                "start_frame": 0,
                "end_frame": 9,
                "start_time": "00:00:00",
                "end_time": "00:00:01",
                "description": "cached",
            }
        ],
        points=[{"frame": 0, "timestamp": "00:00:00", "description": "cached"}],
        end_frame=29,
        step_seconds=1,
        prompt="desc",
    )

    class FakeVideo:
        def __init__(self, _path: Any) -> None:
            pass

        def get_fps(self) -> float:
            return 10.0

        def total_frames(self) -> int:
            return 30

        def load_frame(self, _idx: int) -> np.ndarray:
            return np.zeros((8, 8, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setattr(video_mod, "CV2Video", FakeVideo)

    def always_rate_limited(**_kw: Any) -> str:
        raise RuntimeError("429 Too Many Requests: rate limit exceeded")

    res = describe_video_behavior_headless(
        video_path=video_file,
        mode="timeline",
        provider="openai",
        model="gpt-4o-mini",
        step_seconds=1,
        batch_size=2,
        overwrite_existing=False,
        max_rate_limit_retries=0,
        provider_fn=always_rate_limited,
        sleep_fn=lambda _ev, _s: False,
    )
    assert res["ok"] is False
    assert res["rate_limited"] is True
    assert res["skipped_points"] == 1
    assert "error" in res


def test_boris_io_list_modifiers_none_sort_and_unique_csv_slugs(
    tmp_path: Path,
) -> None:
    from annolid.behavior.boris_io import (
        export_boris_project,
        import_boris_project,
        materialize_boris_project,
        BorisObservation,
    )
    from annolid.behavior.event_utils import ParsedEventRow

    boris_payload = {
        "project_name": "test_proj",
        "behaviors_conf": {
            "0": {
                "code": "groom",
                "type": "State event",
                "modifiers": [
                    {"name": "GroupA", "type": 0, "values": ["mild"]},
                    {"name": "GroupB", "type": 0, "values": ["mild"]},
                    "mild",
                    "mild!",
                ],
            },
            "1": {
                "code": "checkpoint_run",
                "type": "Checkpoint event",
            },
        },
        "observations": {
            "obs": {"events": [[1.0, "Mouse 1", "groom", "", ""]]},
            "obs!": {"events": [[2.0, "Mouse 1", "groom", "", ""]]},
            "obs_2": {"events": [[3.0, "Mouse 1", "groom", "", ""]]},
        },
    }
    boris_path = tmp_path / "proj.boris"
    boris_path.write_text(json.dumps(boris_payload), encoding="utf-8")

    imported = import_boris_project(boris_path)
    mod_ids = [m.id for m in imported.schema.modifiers]
    assert len(mod_ids) == len(set(mod_ids)), f"Duplicate modifier IDs: {mod_ids}"
    beh_map = imported.schema.behavior_map()
    assert beh_map["checkpoint_run"].is_state is True

    # Pre-create obs_events.csv so materialize_boris_project must avoid overwriting it.
    out_dir = tmp_path / "mat"
    out_dir.mkdir()
    existing_csv = out_dir / "obs_events.csv"
    existing_csv.write_text("KEEP_ME\n", encoding="utf-8")

    result = materialize_boris_project(boris_path, out_dir)
    assert existing_csv.read_text(encoding="utf-8") == "KEEP_ME\n"
    written_paths = list(result.observation_csvs.values())
    assert len(written_paths) == 3
    assert len(set(written_paths)) == 3
    assert existing_csv not in written_paths

    # export_boris_project does not coerce None recording_time to 0.0 when sorting.
    obs = BorisObservation(
        observation_id="o1",
        events=[
            ParsedEventRow(
                line_number=1,
                recording_time=None,
                raw_recording_time="",
                trial_time=None,
                subject="M1",
                has_explicit_subject=True,
                behavior="groom",
                raw_event="START",
                event_kind="start",
            ),
            ParsedEventRow(
                line_number=2,
                recording_time=0.0,
                raw_recording_time="0.0",
                trial_time=0.0,
                subject="M1",
                has_explicit_subject=True,
                behavior="groom",
                raw_event="START",
                event_kind="start",
            ),
        ],
    )
    exported = export_boris_project(imported.schema, observations=[obs])
    assert len(exported["observations"]["o1"]["events"]) == 1
    assert exported["observations"]["o1"]["events"][0][0] == 0.0


def test_cohort_overlap_clipping_dot_escape_and_time_budget_excluded_overlap(
    tmp_path: Path,
) -> None:
    from annolid.behavior.cohort import (
        CohortRecordingSpec,
        _escape_dot,
        analyze_behavior_cohort,
    )
    from annolid.behavior.time_budget import BehaviorInterval, summarize_intervals
    from annolid.services import behavior_analytics, time_budget as svc_time_budget

    # Shared helper wiring between services.
    assert (
        behavior_analytics.clip_behavior_intervals
        is svc_time_budget.clip_behavior_intervals
    )

    # 1. time_budget.summarize_intervals subtracts overlapping excluded spans from numerators.
    intervals = [
        BehaviorInterval("m1", "explore", 2.0, 8.0),
        BehaviorInterval("m1", "out_of_sight", 6.0, 10.0),
    ]
    rows = summarize_intervals(
        intervals,
        session_duration=10.0,
        exclude_behaviors=["out_of_sight"],
    )
    explore_row = next(r for r in rows if r.behavior == "explore")
    # Visible explore is [2, 6] = 4s out of effective 6s => 66.6667% (not 100%!).
    assert explore_row.percent_of_session == pytest.approx(4.0 / 6.0 * 100.0)

    # 2. cohort merges overlapping intervals & clips to session bounds.
    csv_path = tmp_path / "rec1.csv"
    csv_path.write_text(
        "Recording time,Subject,Behavior,Event\n"
        "0.0,M1,groom,START\n"
        "8.0,M1,groom,END\n"
        "2.0,M1,groom,START\n"
        "12.0,M1,groom,END\n",
        encoding="utf-8",
    )
    report = analyze_behavior_cohort(
        [
            CohortRecordingSpec(
                recording_id="r1",
                events_csv=csv_path,
                group="ctrl",
                session_start_s=0.0,
                session_duration_s=10.0,
            )
        ]
    )
    groom_row = next(r for r in report.subject_rows if r.behavior == "groom")
    assert groom_row.percent_of_session <= 100.0
    assert groom_row.percent_of_session == pytest.approx(100.0)
    assert groom_row.total_duration_s == pytest.approx(16.0)  # [0,8]=8 + [2,10]=8

    # 3. _escape_dot escapes CR/LF in addition to quotes and backslashes.
    escaped = _escape_dot('a"b\\c\nd\re')
    assert "\n" not in escaped
    assert "\r" not in escaped
    assert escaped == 'a\\"b\\\\c\\nd\\re'


def test_tcn_and_polygon_frame_classifier_fixes(tmp_path: Path) -> None:
    import torch
    from annolid.behavior.tcn import (
        TCNRunConfig,
        class_weights_from_dataset,
        save_tcn_checkpoint,
        BehaviorTCN,
        TCNModelConfig,
    )
    from annolid.behavior.models.polygon_frame_classifier import (
        PolygonFeatureConfig,
        PolygonFrameDataset,
        _make_loss,
    )

    # Unnamed TCN sessions derive unique IDs instead of colliding under "None".
    cfg = TCNRunConfig.from_mapping(
        {
            "sessions": [
                {"features": str(tmp_path / "sess_a.csv")},
                {"features": str(tmp_path / "sess_a.csv")},
                {"features": str(tmp_path / "sess_b.csv")},
            ]
        }
    )
    assert [s.session_id for s in cfg.sessions] == ["sess_a", "sess_a_2", "sess_b"]

    # class_weights_from_dataset filters -100 and out-of-range labels.
    ds = SimpleNamespace(
        labels_by_session={"s1": np.array([-100, 0, 1, 1, 2, 99], dtype=np.int64)}
    )
    w = class_weights_from_dataset(
        ds,  # type: ignore[arg-type]
        num_classes=3,
        background_index=0,
    )
    assert w.shape == (3,)
    assert float(w[0].item()) == pytest.approx(0.0)
    assert float(w[2].item()) > float(w[1].item())

    # Atomic checkpoint save leaves no temp files.
    model = BehaviorTCN(input_dim=4, num_classes=3, config=TCNModelConfig(hidden_dim=8))
    ckpt_path = tmp_path / "tcn.pt"
    save_tcn_checkpoint(
        ckpt_path,
        model=model,
        run_config=cfg,
        normalization=None,
        input_dim=4,
        label_names=["bg", "a", "b"],
    )
    assert ckpt_path.is_file()
    assert not list(tmp_path.glob("*.tmp"))

    # PolygonFrameDataset handles odd-length polygon coords cleanly.
    df = pd.DataFrame(
        {
            "video": ["v1", "v1"],
            "frame": [0, 1],
            "label": ["groom", "groom"],
            "intruder_features": ["[10, 20, 30, 40, 50]", "[12, 22, 32, 42, 52]"],
            "resident_features": ["[1, 2, 3]", "[2, 3, 4]"],
            "intruder_centroid": ["[10, 20]", "[12, 22]"],
            "resident_centroid": ["[50, 60]", "[52, 62]"],
            "intruder_area": [100.0, 100.0],
            "resident_area": [100.0, 100.0],
        }
    )
    poly_csv = tmp_path / "poly_odd.csv"
    df.to_csv(poly_csv, index=False)
    pds = PolygonFrameDataset(
        poly_csv,
        feature_config=PolygonFeatureConfig(
            polygon_cols=("intruder_features", "resident_features"),
            compute_motion_index=False,
            rescale_coordinates=True,
        ),
        window_size=1,
    )
    x, _y = pds[0]
    assert torch.isfinite(x).all()

    # LabelSmoothingCrossEntropy handles num_classes == 1 without ZeroDivisionError.
    loss_fn = _make_loss(
        "cross_entropy",
        torch.tensor([1.0]),
        focal_gamma=2.0,
        label_smoothing=0.1,
    )
    loss = loss_fn(torch.tensor([[2.0], [1.0]]), torch.tensor([0, 0]))
    assert torch.isfinite(loss)


def test_event_utils_point_boundary_slap_consistency_and_no_double_counting() -> None:
    from annolid.behavior.event_utils import (
        is_point_behavior_type,
        normalize_aggression_sub_event_code,
        parse_event_mapping_rows,
    )
    from annolid.domain.behavior_agent import TrackArtifact
    from annolid.services.behavior_agent.bout_scoring import (
        normalize_aggression_sub_event_type,
    )
    from annolid.services.behavior_agent.defaults import AggressionSubEventSegmenter

    # Word-boundary point check rejects checkpoint/midpoint.
    assert is_point_behavior_type("Point event") is True
    assert is_point_behavior_type("point") is True
    assert is_point_behavior_type("checkpoint") is False
    assert is_point_behavior_type("midpoint_state") is False

    # Consistent slap_face <-> slap_in_face normalization across both modules.
    for raw in (
        "slap_face",
        "slap-face",
        "slap face",
        "slap_in_face",
        "slap in the face",
    ):
        assert normalize_aggression_sub_event_code(raw) == "slap_in_face"
        assert normalize_aggression_sub_event_type(raw) == "slap_face"

    # _collect_event_candidates must NOT double-count matching label & event_type.
    art_same = TrackArtifact(
        artifact_id="a1",
        frame_index=5,
        track_id="m1",
        label="slap_face",
        bbox_xyxy=[0, 0, 1, 1],
        meta={"event_type": "slap_face", "count": 2},
    )
    events_same = AggressionSubEventSegmenter._extract_sub_events([art_same])
    assert len(events_same) == 1
    assert events_same[0].event_type == "slap_face"
    assert events_same[0].count == 2

    art_alias = TrackArtifact(
        artifact_id="a2",
        frame_index=6,
        track_id="m1",
        label="slap_in_face",
        bbox_xyxy=[0, 0, 1, 1],
        meta={"event_type": "slap_face", "count": 3},
    )
    events_alias = AggressionSubEventSegmenter._extract_sub_events([art_alias])
    assert len(events_alias) == 1
    assert events_alias[0].event_type == "slap_face"
    assert events_alias[0].count == 3

    # Non-point behavior type "checkpoint" in BORIS aggregated CSV produces START/END, not POINT.
    rows = parse_event_mapping_rows(
        [
            {
                "Subject": "M1",
                "Behavior": "visit",
                "Behavior type": "checkpoint",
                "Start (s)": "1.0",
                "Stop (s)": "4.0",
            }
        ]
    )
    assert [r.event_kind for r in rows] == ["start", "end"]
