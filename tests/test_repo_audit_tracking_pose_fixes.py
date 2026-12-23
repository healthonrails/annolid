"""Deterministic regression tests for Workstream 3 audit fixes.

Covers Tracking, Pose, Segmentation, VLM Keypoint Draft, Inference,
DINOv3 Features, YOLO Dataset Prep / TensorBoard Logging, and Embedding Search.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import queue
import struct
import sys
import types
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import pytest
import torch


def _write_minimal_png(path: Path, width: int = 200, height: int = 100) -> Path:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + (b"\x40\x60\x80" * width) for _ in range(height))
    idat = zlib.compress(raw_rows)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


# ---------------------------------------------------------------------------
# 1. VLM Keypoint Draft & Providers
# ---------------------------------------------------------------------------


def test_vlm_upscaled_crop_pixels_and_multiscale_projection(tmp_path: Path) -> None:
    from annolid.services.vlm_keypoint_draft import (
        KeypointDefinition,
        KeypointDraftConfig,
        VLMModelSpec,
        crop_image_for_bbox,
        draft_keypoints_for_image,
    )

    img = _write_minimal_png(tmp_path / "frame.png", width=200, height=100)

    # Backward-compatible 2-tuple return by default + optional 3-tuple with saved dims.
    p_default, bbox_default = crop_image_for_bbox(
        img,
        (100.0, 20.0, 150.0, 70.0),
        tmp_path / "c2.png",
        padding_ratio=0.0,
        upscale_factor=2,
    )
    assert p_default.is_file()
    assert bbox_default == (100, 20, 150, 70)

    p_sized, bbox_sized, (sw, sh) = crop_image_for_bbox(
        img,
        (100.0, 20.0, 150.0, 70.0),
        tmp_path / "c2_sized.png",
        padding_ratio=0.0,
        upscale_factor=2,
        return_saved_size=True,
    )
    assert p_sized.is_file()
    assert bbox_sized == (100, 20, 150, 70)
    assert (sw, sh) == (100, 100)

    # Upscaled pixel-coordinate crop drafting: prompt gets saved 100x100 dims and
    # parsed (50, 50) divides by scale 2 -> (25, 25) + offset (100, 20) = (125, 45).
    existing_payload = {
        "shapes": [
            {
                "label": "mouse",
                "shape_type": "rectangle",
                "points": [[100.0, 20.0], [150.0, 70.0]],
                "flags": {},
            }
        ]
    }
    captured_prompts: List[str] = []

    def _pixel_stub(prompt: str, _crop_path: str, _spec: VLMModelSpec) -> str:
        captured_prompts.append(prompt)
        return json.dumps(
            {
                "keypoints": {
                    "nose": {
                        "x": 50.0,
                        "y": 50.0,
                        "status": "visible",
                        "confidence": 0.9,
                    }
                }
            }
        )

    cfg = KeypointDraftConfig(
        keypoints=[KeypointDefinition("nose")],
        primary_model=VLMModelSpec("openai", "gpt-4o"),
        crop_from_shapes=True,
        crop_padding_ratio=0.0,
        crop_upscale_factor=2,
        coord_scale="pixels",
    )
    draft = draft_keypoints_for_image(
        img, cfg, existing_payload=existing_payload, vlm_callable=_pixel_stub
    )
    assert "width=100 px, height=100 px" in captured_prompts[0]
    nose = draft.instances[0].keypoints["nose"]
    assert nose.x == pytest.approx(125.0)
    assert nose.y == pytest.approx(45.0)

    # Multi-scale fusion with coord_scale="pixels": Pass-2 is 2x upscaled; coordinates
    # in the upscaled crop must project back to exact full-frame pixels.
    ms_prompts: List[str] = []

    def _ms_pixel_stub(prompt: str, crop_path: str, _spec: VLMModelSpec) -> str:
        ms_prompts.append(prompt)
        if "cropped around the target animal" not in prompt:
            return json.dumps(
                {
                    "keypoints": {
                        "nose": {
                            "x": 100.0,
                            "y": 30.0,
                            "status": "visible",
                            "confidence": 0.9,
                        },
                        "tail_base": {
                            "x": 100.0,
                            "y": 70.0,
                            "status": "visible",
                            "confidence": 0.9,
                        },
                    }
                }
            )
        from annolid.services.vlm_keypoint_draft import read_image_dimensions

        cw, ch = read_image_dimensions(crop_path)
        assert f"width={cw} px, height={ch} px" in prompt
        # Return exact center x, and 25% / 75% y in saved upscaled pixel space.
        return json.dumps(
            {
                "keypoints": {
                    "nose": {
                        "x": cw * 0.5,
                        "y": ch * 0.25,
                        "status": "visible",
                        "confidence": 0.95,
                    },
                    "tail_base": {
                        "x": cw * 0.5,
                        "y": ch * 0.75,
                        "status": "visible",
                        "confidence": 0.95,
                    },
                }
            }
        )

    cfg_ms = KeypointDraftConfig(
        keypoints=[KeypointDefinition("nose"), KeypointDefinition("tail_base")],
        primary_model=VLMModelSpec("openai", "gpt-4o"),
        coord_scale="pixels",
        multiscale_fusion=True,
    )
    ms_draft = draft_keypoints_for_image(img, cfg_ms, vlm_callable=_ms_pixel_stub)
    assert len(ms_prompts) == 2
    ms_nose = ms_draft.instances[0].keypoints["nose"]
    ms_tail = ms_draft.instances[0].keypoints["tail_base"]
    # Both global and local should agree tightly around (100, 30..35) and (100, 65..70)
    # rather than overshooting by 2x!
    assert abs(float(ms_nose.x) - 100.0) < 2.0
    assert abs(float(ms_nose.y) - 30.0) < 6.0
    assert abs(float(ms_tail.y) - 70.0) < 6.0


def test_vlm_merge_separates_manual_and_kept_unflagged_and_syncs_pred() -> None:
    from annolid.annotation.keypoint_visibility import KeypointVisibility
    from annolid.services.vlm_keypoint_draft import (
        FrameKeypointDraft,
        InstanceKeypointDraft,
        VLMKeypointPrediction,
        merge_vlm_draft_into_labelme_payload,
    )

    existing = {
        "version": "5.0.0",
        "flags": {},
        "imagePath": "f0.png",
        "imageWidth": 200,
        "imageHeight": 100,
        "instance_label": "mouse",
        "shapes": [
            {
                "label": "nose",
                "points": [[12.0, 34.0]],
                "shape_type": "point",
                "flags": {
                    "vlm_manual_verified": True,
                    "kp_visibility": 1,
                    "kp_visible": False,
                },
            },
            {
                "label": "left_ear",
                "points": [[50.0, 60.0]],
                "shape_type": "point",
                "flags": {
                    "predicted": True,
                    "vlm_draft": True,
                    "vlm_needs_review": False,
                    "vlm_manual_verified": False,
                    "kp_visibility": 2,
                    "kp_visible": True,
                },
            },
            {
                "label": "tail_base",
                "points": [[10.0, 10.0]],
                "shape_type": "point",
                "flags": {
                    "predicted": True,
                    "vlm_draft": True,
                    "vlm_needs_review": True,
                    "vlm_manual_verified": False,
                    "kp_visibility": 2,
                },
            },
        ],
    }

    frame_draft = FrameKeypointDraft(
        frame_index=0,
        image_path="f0.png",
        image_width=200,
        image_height=100,
        instances=[
            InstanceKeypointDraft(
                instance_label="mouse",
                keypoints={
                    "nose": VLMKeypointPrediction(
                        "nose", 99.0, 99.0, 0.9, visibility=2
                    ),
                    "left_ear": VLMKeypointPrediction(
                        "left_ear", 88.0, 88.0, 0.9, visibility=2
                    ),
                    "tail_base": VLMKeypointPrediction(
                        "tail_base", 150.0, 40.0, 0.92, visibility=2
                    ),
                },
            )
        ],
    )

    merged, preserved_manual = merge_vlm_draft_into_labelme_payload(
        existing,
        frame_draft,
        preserve_manual_edits=True,
        redraft_flagged_only=True,
    )
    assert preserved_manual == 1

    kps = frame_draft.instances[0].keypoints
    # Truly manual keypoint: marked manual_verified and synced to disk coords + visibility.
    assert kps["nose"].manual_verified is True
    assert (kps["nose"].x, kps["nose"].y) == (12.0, 34.0)
    assert kps["nose"].visibility == int(KeypointVisibility.OCCLUDED)

    # Kept unflagged VLM draft: synced to disk coords, NOT falsely marked manual_verified!
    assert kps["left_ear"].manual_verified is False
    assert (kps["left_ear"].x, kps["left_ear"].y) == (50.0, 60.0)
    assert kps["left_ear"].visibility == int(KeypointVisibility.VISIBLE)

    # Flagged keypoint: replaced with new draft coordinates on both session & disk.
    assert (kps["tail_base"].x, kps["tail_base"].y) == (150.0, 40.0)
    disk_by_label = {s["label"]: s for s in merged["shapes"]}
    assert disk_by_label["nose"]["points"] == [[12.0, 34.0]]
    assert disk_by_label["left_ear"]["points"] == [[50.0, 60.0]]
    assert disk_by_label["tail_base"]["points"] == [[150.0, 40.0]]


def test_vlm_providers_retry_only_on_400_unsupported_param(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.services.vlm_keypoint_draft_providers import (
        _call_anthropic_structured_vision,
        _call_openai_compat_structured_vision,
    )

    img = _write_minimal_png(tmp_path / "p.png", width=32, height=32)

    class _StatusError(RuntimeError):
        def __init__(self, msg: str, status_code: Optional[int] = None) -> None:
            super().__init__(msg)
            self.status_code = status_code

    def _make_fail_openai(call_log: List[Dict[str, Any]], exc: BaseException):
        class _FailOpenAI:
            def __init__(self, **_kw: Any) -> None:
                self.chat = types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=self._create)
                )

            def _create(self, **kw: Any) -> Any:
                call_log.append(kw)
                raise exc

        return _FailOpenAI

    # --- OpenAI-compat tests ---
    for err in (
        _StatusError("Unauthorized", status_code=401),
        _StatusError("Forbidden", status_code=403),
        _StatusError("Rate limit exceeded", status_code=429),
        TimeoutError("request timed out"),
        ConnectionError("connection reset"),
    ):
        calls: List[Dict[str, Any]] = []
        monkeypatch.setitem(
            sys.modules,
            "openai",
            types.SimpleNamespace(OpenAI=_make_fail_openai(calls, err)),
        )
        with pytest.raises(type(err)):
            _call_openai_compat_structured_vision(
                prompt="locate nose",
                image_path=str(img),
                provider="openai",
                model="gpt-4o",
                settings={"openai": {"api_key": "sk-test"}},
                timeout_s=10.0,
                cancel_event=None,
            )
        assert len(calls) == 1, f"Should not retry on {err!r}"

    # OpenAI 400 unsupported parameter SHOULD retry once without response_format.
    ok_calls: List[Dict[str, Any]] = []

    class _BadReqThenOkOpenAI:
        def __init__(self, **_kw: Any) -> None:
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=self._create)
            )

        def _create(self, **kw: Any) -> Any:
            ok_calls.append(kw)
            if "response_format" in kw:
                raise _StatusError(
                    "unsupported parameter: response_format", status_code=400
                )
            msg = types.SimpleNamespace(content='{"keypoints": {}}')
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=msg)], usage=None
            )

    monkeypatch.setitem(
        sys.modules, "openai", types.SimpleNamespace(OpenAI=_BadReqThenOkOpenAI)
    )
    txt, *_ = _call_openai_compat_structured_vision(
        prompt="locate nose",
        image_path=str(img),
        provider="openai",
        model="gpt-4o",
        settings={"openai": {"api_key": "sk-test"}},
        timeout_s=10.0,
        cancel_event=None,
    )
    assert txt == '{"keypoints": {}}'
    assert len(ok_calls) == 2
    assert "response_format" in ok_calls[0]
    assert "response_format" not in ok_calls[1]

    def _make_fail_anthropic(call_log: List[Dict[str, Any]], exc: BaseException):
        class _FailAnthropic:
            def __init__(self, **_kw: Any) -> None:
                self.messages = types.SimpleNamespace(create=self._create)

            def _create(self, **kw: Any) -> Any:
                call_log.append(kw)
                raise exc

        return _FailAnthropic

    # --- Anthropic tests ---
    for err in (
        _StatusError("Unauthorized", status_code=401),
        _StatusError("Too many requests", status_code=429),
        TimeoutError("timed out"),
    ):
        a_calls: List[Dict[str, Any]] = []
        monkeypatch.setitem(
            sys.modules,
            "anthropic",
            types.SimpleNamespace(Anthropic=_make_fail_anthropic(a_calls, err)),
        )
        with pytest.raises(type(err)):
            _call_anthropic_structured_vision(
                prompt="locate nose",
                image_path=str(img),
                provider="anthropic",
                model="claude-sonnet-4",
                settings={"anthropic": {"api_key": "sk-ant-test"}},
                reasoning_effort="high",
                timeout_s=10.0,
                cancel_event=None,
            )
        assert len(a_calls) == 1

    a_ok_calls: List[Dict[str, Any]] = []

    class _BadReqThenOkAnthropic:
        def __init__(self, **_kw: Any) -> None:
            self.messages = types.SimpleNamespace(create=self._create)

        def _create(self, **kw: Any) -> Any:
            a_ok_calls.append(kw)
            if "thinking" in kw:
                raise _StatusError(
                    "invalid_request_error: thinking not supported", status_code=400
                )
            block = types.SimpleNamespace(type="text", text='{"keypoints": {}}')
            return types.SimpleNamespace(content=[block], usage=None)

    monkeypatch.setitem(
        sys.modules,
        "anthropic",
        types.SimpleNamespace(Anthropic=_BadReqThenOkAnthropic),
    )
    a_txt, *_ = _call_anthropic_structured_vision(
        prompt="locate nose",
        image_path=str(img),
        provider="anthropic",
        model="claude-sonnet-4",
        settings={"anthropic": {"api_key": "sk-ant-test"}},
        reasoning_effort="high",
        timeout_s=10.0,
        cancel_event=None,
    )
    assert a_txt == '{"keypoints": {}}'
    assert len(a_ok_calls) == 2
    assert "thinking" in a_ok_calls[0]
    assert "thinking" not in a_ok_calls[1]


# ---------------------------------------------------------------------------
# 2. MultiCam 3D
# ---------------------------------------------------------------------------


def _make_look_at_cam(name: str, pos: np.ndarray, target: np.ndarray):
    from annolid.postprocessing.multicam_3d import (
        CameraCalibration,
        matrix_to_rodrigues,
    )

    z_axis = target - pos
    z_axis = z_axis / np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(z_axis, up)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0])
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    t = -(R @ pos)
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    return CameraCalibration(
        name=name,
        matrix=K,
        distortions=np.zeros(5),
        rotation=matrix_to_rodrigues(R),
        translation=t,
        size=(640, 480),
    )


def test_multicam_stereo_calibrate_intersects_partial_unordered_corners() -> None:
    from annolid.postprocessing.multicam_3d import calibrate_multicam_stereo_rig

    cam0 = _make_look_at_cam(
        "cam0", np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 50.0])
    )
    cam1 = _make_look_at_cam(
        "cam1", np.array([15.0, 0.0, 2.0]), np.array([0.0, 0.0, 50.0])
    )

    # 5x4 planar board corners
    grid = np.mgrid[0:5, 0:4].T.reshape(-1, 2).astype(np.float64) * 3.0
    board_3d = np.hstack([grid - np.array([6.0, 4.5]), np.zeros((20, 1))])

    shared_views = []
    poses = [
        (np.array([0.0, 0.0, 45.0]), 0.1, -0.15, 0.05),
        (np.array([2.0, -1.5, 50.0]), -0.2, 0.1, 0.12),
        (np.array([-2.5, 1.5, 48.0]), 0.15, 0.18, -0.1),
        (np.array([1.0, 2.0, 55.0]), -0.1, -0.12, 0.2),
    ]
    for trans, rx, ry, rz in poses:
        R_b, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
        pts_world = (board_3d @ R_b.T) + trans
        uv0 = np.array([cam0.project_point(p) for p in pts_world], dtype=np.float32)
        uv1 = np.array([cam1.project_point(p) for p in pts_world], dtype=np.float32)
        # cam0 sees corners 0..15; cam1 sees corners 4..19 in REVERSED order (12 shared!)
        idx0 = list(range(0, 16))
        idx1 = list(reversed(range(4, 20)))
        shared_views.append(
            {
                "cam0": (board_3d[idx0].astype(np.float32), uv0[idx0]),
                "cam1": (board_3d[idx1].astype(np.float32), uv1[idx1]),
            }
        )

    calib, pair_rms = calibrate_multicam_stereo_rig(
        {"cam0": cam0, "cam1": cam1}, shared_views, reference_camera="cam0"
    )
    assert pair_rms["cam0->cam1"] < 1e-2
    # Relative baseline distance should match ~hypot(15, 0, 2) = 15.13
    rel_center = calib.get("cam1").camera_center - calib.get("cam0").camera_center
    assert float(np.linalg.norm(rel_center)) == pytest.approx(
        math.hypot(15.0, 2.0), rel=1e-2
    )


def test_multicam_circular_mean_yaw_and_cheirality() -> None:
    from annolid.postprocessing.multicam_3d import (
        MultiCameraCalibration,
        compute_3d_pose_kinematics,
        triangulate_point_ransac,
    )

    # Yaw oscillating across +-180 deg boundary: circular mean must be ~+-180, not 0!
    frames = {}
    for f, deg in enumerate([179.0, -179.0, 178.5, -178.5]):
        rad = math.radians(deg)
        frames[str(f)] = {
            "body_center": {"x": 0.0, "y": 0.0, "z": 1.0},
            "nose": {"x": math.cos(rad), "y": math.sin(rad), "z": 1.0},
        }
    kin = compute_3d_pose_kinematics(
        {"keypoints": ["body_center", "nose"], "frames": frames}, fps=30.0
    )
    assert kin["mean_head_yaw_deg"] is not None
    assert abs(float(kin["mean_head_yaw_deg"])) > 178.0

    # Cheirality in project_point and triangulate_point_ransac
    cam_a = _make_look_at_cam(
        "camA", np.array([20.0, 0.0, 20.0]), np.array([0.0, 0.0, 0.0])
    )
    cam_b = _make_look_at_cam(
        "camB", np.array([0.0, 20.0, 20.0]), np.array([0.0, 0.0, 0.0])
    )
    cam_c = _make_look_at_cam(
        "camC", np.array([-20.0, 0.0, 20.0]), np.array([0.0, 0.0, 0.0])
    )

    # Point behind camA (along -z_axis from camA center) must return (nan, nan)
    pt_behind = cam_a.camera_center - 10.0 * cam_a.R[2]
    u_b, v_b = cam_a.project_point(pt_behind)
    assert math.isnan(u_b) and math.isnan(v_b)

    # Synthetic 3-camera test: true point in front of A & B, outlier C projects a point behind C.
    calib = MultiCameraCalibration(
        cameras={"camA": cam_a, "camB": cam_b, "camC": cam_c}, metadata={}
    )
    pt_true = np.array([1.0, 1.0, 2.0])
    # Also construct a ghost point BEHIND camA and camC whose raw projective ratio equals uv_ghost
    ghost_3d = np.array(
        [40.0, 0.0, 40.0]
    )  # behind camA (camA is at [20,0,20] looking toward origin)
    assert math.isnan(cam_a.project_point(ghost_3d)[0])
    # Compute raw (non-cheiral) projection of ghost_3d in camC
    Xh_g = np.array([ghost_3d[0], ghost_3d[1], ghost_3d[2], 1.0])
    proj_c = cam_c.projection_matrix @ Xh_g
    uv_c_outlier = (float(proj_c[0] / proj_c[2]), float(proj_c[1] / proj_c[2]))

    tri = triangulate_point_ransac(
        {
            "camA": cam_a.project_point(pt_true),
            "camB": cam_b.project_point(pt_true),
            "camC": uv_c_outlier,
        },
        calib,
        reproj_threshold_px=3.0,
    )
    assert set(tri.inlier_cameras) == {"camA", "camB"}
    assert np.allclose(tri.xyz, pt_true, atol=1e-3)


# ---------------------------------------------------------------------------
# 3. CoWTracker streaming sparse sampling
# ---------------------------------------------------------------------------


def test_cowtracker_streams_sparse_queries_without_dense_accumulator() -> None:
    from annolid.tracker.cowtracker.track import CoWTrackerProcessor

    proc = CoWTrackerProcessor.__new__(CoWTrackerProcessor)
    proc.device = torch.device("cpu")
    proc.video_width = 16
    proc.video_height = 12
    proc.queries = torch.tensor(
        [[0.0, 3.0, 2.0], [0.0, 10.0, 7.0]], dtype=torch.float32
    )
    proc._stop_triggered = False
    proc._should_stop_callback = lambda: False
    proc.pred_worker = None
    proc._stop_event = None

    saved_chunks: List[Tuple[int, np.ndarray, np.ndarray]] = []

    def _fake_extract(tracks, vis, chunk_start_frame=0, **_kw):
        saved_chunks.append(
            (
                int(chunk_start_frame),
                tracks.detach().cpu().numpy().copy(),
                vis.detach().cpu().numpy().copy(),
            )
        )
        return f"saved {chunk_start_frame}"

    proc.extract_frame_points = _fake_extract

    inference_mode_seen: List[bool] = []

    class _Windowed:
        window_len = 4
        stride = 2

        def compute_windows(self, total_frames: int):
            return [(0, 4), (2, 6)]

        def select_memory_frames(self, window_idx: int, start: int):
            return [] if window_idx == 0 else [0]

        def merge_predictions(self, *_a, **_kw):
            raise AssertionError("Dense merge_predictions must not be called")

    class _InnerModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def aggregator(self, frames):
            inference_mode_seen.append(torch.is_inference_mode_enabled())
            return frames, None

        def feature_extractor(self, tokens, frames, _patch_idx):
            return frames

        def tracking_head(self, features, image_size, first_frame_features):
            del first_frame_features
            h, w = image_size
            t = features.shape[1]
            # Encode frame brightness value directly into x-track for easy verification.
            track = torch.zeros((1, t, h, w, 2), dtype=torch.float32)
            vis = torch.zeros((1, t, h, w), dtype=torch.float32)
            for ti in range(t):
                val = float(features[0, ti, 0, 0, 0].item() * 255.0)
                track[0, ti, :, :, 0] = val + 1.0
                track[0, ti, :, :, 1] = val + 2.0
                vis[0, ti, 2, 3] = 0.9  # query 0 visible
                vis[0, ti, 7, 10] = 0.2  # query 1 occluded
            # Deliberately omit unused "conf" key!
            return {"track": track, "vis": vis}

    fake_model = types.SimpleNamespace(
        windowed=_Windowed(),
        model=_InnerModel(),
        parameters=lambda: iter([torch.zeros(1, dtype=torch.float32)]),
    )

    T = 6
    orig_video = np.zeros((T, 12, 16, 3), dtype=np.uint8)
    for fi in range(T):
        orig_video[fi] = fi
    video_tensor = torch.from_numpy(orig_video).permute(0, 3, 1, 2).float()

    out_tracks, out_vis, out_vid = proc._run_windowed_inference(
        fake_model, video_tensor, orig_video, start_frame=10
    )
    assert out_vid is orig_video
    assert all(inference_mode_seen) and len(inference_mode_seen) == 2
    assert out_tracks.shape == (1, T, 2, 2)
    assert out_vis.shape == (1, T, 2)
    # Chunk 0 saves frames 10..13 (4 frames), Chunk 1 skips 2 overlap frames and saves 14..15 (2 frames)
    assert [c[0] for c in saved_chunks] == [10, 14]
    assert saved_chunks[0][1].shape == (1, 4, 2, 2)
    assert saved_chunks[1][1].shape == (1, 2, 2, 2)
    for fi in range(T):
        assert out_tracks[0, fi, 0, 0].item() == pytest.approx(fi + 1.0, abs=1e-3)
        assert out_vis[0, fi, 0].item() == 1.0
        assert out_vis[0, fi, 1].item() == 0.0


# ---------------------------------------------------------------------------
# 4. Mask R-CNN train.py
# ---------------------------------------------------------------------------


def test_maskrcnn_train_ddp_assignment_and_test_only_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eval_calls: List[int] = []
    train_calls: List[int] = []
    # Stub legacy maskrcnn.engine (which pulls in legacy coco_eval.py) to isolate train.py.
    monkeypatch.setitem(
        sys.modules,
        "annolid.segmentation.maskrcnn.engine",
        types.SimpleNamespace(
            train_one_epoch=lambda *_a, **_kw: train_calls.append(1),
            evaluate=lambda *_a, **_kw: eval_calls.append(1),
        ),
    )
    sys.modules.pop("annolid.segmentation.maskrcnn.train", None)
    from annolid.segmentation.maskrcnn import train as mrcnn_train

    ddp_called: List[Any] = []

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

    class _FakeDDP(torch.nn.Module):
        def __init__(self, mod, device_ids=None) -> None:
            super().__init__()
            self.module = mod
            ddp_called.append(device_ids)

    class _TinyDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int):
            return torch.zeros(3, 4, 4), {"idx": idx}

    monkeypatch.setattr(mrcnn_train.utils, "init_distributed_mode", lambda _a: None)
    monkeypatch.setattr(
        mrcnn_train,
        "get_dataset",
        lambda *_a, **_kw: (_TinyDataset(), 2),
    )
    monkeypatch.setattr(
        mrcnn_train.torch.utils.data.distributed,
        "DistributedSampler",
        lambda ds: torch.utils.data.SequentialSampler(ds),
    )
    monkeypatch.setattr(mrcnn_train, "get_maskrcnn_model", lambda _nc: _DummyModel())
    monkeypatch.setattr(
        mrcnn_train.torch.nn.parallel, "DistributedDataParallel", _FakeDDP
    )
    monkeypatch.setattr(
        mrcnn_train, "evaluate", lambda *_a, **_kw: eval_calls.append(1)
    )
    monkeypatch.setattr(
        mrcnn_train, "train_one_epoch", lambda *_a, **_kw: train_calls.append(1)
    )

    args = types.SimpleNamespace(
        data_path=".",
        dataset="coco",
        model="maskrcnn_resnet50_fpn",
        device="cpu",
        batch_size=1,
        epochs=2,
        workers=0,
        lr=0.01,
        momentum=0.9,
        weight_decay=1e-4,
        lr_steps=[1],
        lr_gamma=0.1,
        print_freq=1,
        output_dir="",
        resume="",
        start_epoch=0,
        aspect_ratio_group_factor=-1,
        test_only=True,
        pretrained=False,
        distributed=True,
        gpu=0,
    )
    mrcnn_train.main(args)
    assert ddp_called == [[0]]
    assert len(eval_calls) == 1
    assert len(train_calls) == 0


# ---------------------------------------------------------------------------
# 5. DinoKPSEG eval.py & dataset_resolution.py
# ---------------------------------------------------------------------------


def test_write_paper_report_files_rejects_path_traversal(tmp_path: Path) -> None:
    from annolid.segmentation.dino_kpseg.eval import (
        build_paper_report,
        write_paper_report_files,
    )

    report = build_paper_report(
        summary={
            "images_total": 1,
            "images_used": 1,
            "instances_total": 1,
            "keypoints_visible_total": 1,
            "mean_error_px": 1.0,
            "pck": {"4.0": 1.0},
            "pck_counts": {"4.0": 1},
        },
        dataset_name="ds",
        model_name="m",
        split="val",
    )
    report_dir = tmp_path / "reports"
    for bad in (
        "../escape",
        "../../etc/passwd",
        "/tmp/abs",
        "sub/dir",
        "sub\\dir",
        "..",
        ".",
    ):
        with pytest.raises(ValueError):
            write_paper_report_files(
                report=report, report_dir=report_dir, base_name=bad
            )
    assert not (tmp_path / "escape.json").exists()


def test_dino_kpseg_eval_cleans_up_auto_coco_staging_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.segmentation.dino_kpseg import dataset_resolution, eval as kpseg_eval

    created_staging = tmp_path / "auto_staged_coco"
    created_staging.mkdir()
    (created_staging / "marker.txt").write_text("temp", encoding="utf-8")

    fake_spec = dataset_resolution.ResolvedPoseDataset(
        data_yaml=tmp_path / "coco.yaml",
        source_yaml=created_staging / "data.yaml",
        staged_yolo_yaml=created_staging / "data.yaml",
        data_format="coco",
        label_format="yolo",
        train_images=[],
        val_images=[],
        train_label_paths=None,
        val_label_paths=None,
        keypoint_names=["nose"],
        flip_idx=None,
        kpt_count=1,
        kpt_dims=3,
        raw_train_entry=None,
        raw_val_entry=None,
        staging_dir=created_staging,
        auto_created_staging_dir=True,
    )
    monkeypatch.setattr(kpseg_eval, "resolve_pose_dataset", lambda **_kw: fake_spec)

    # Even when evaluate() raises (no val images), the auto-created staging dir must be removed!
    with pytest.raises(ValueError, match="No images found"):
        kpseg_eval.evaluate(
            data_yaml=tmp_path / "coco.yaml",
            data_format="coco",
            weights=tmp_path / "w.pt",
            split="val",
        )
    assert not created_staging.exists()

    # Recreate and verify calibrate_thresholds() cleans up in finally: too.
    created_staging.mkdir()
    with pytest.raises(ValueError, match="No images found"):
        kpseg_eval.calibrate_thresholds(
            data_yaml=tmp_path / "coco.yaml",
            data_format="coco",
            weights=tmp_path / "w.pt",
            split="val",
        )
    assert not created_staging.exists()


# ---------------------------------------------------------------------------
# 6. DinoKPSEG Tracker manual anchor preservation on resume
# ---------------------------------------------------------------------------


def test_dino_kpseg_tracker_manual_resume_preserves_anchors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.tracking.configuration import CutieDinoTrackerConfig
    from annolid.tracking.cutie_mask_manager import MaskResult
    from annolid.tracking.dino_kpseg_tracker import DinoKPSEGVideoProcessor

    class _DummyVideo:
        def __init__(self, _p: str) -> None:
            self._f = np.zeros((32, 48, 3), dtype=np.uint8)

        def get_first_frame(self):
            return self._f.copy()

        def total_frames(self) -> int:
            return 3

        def load_frame(self, _idx: int):
            return self._f.copy()

        def get_fps(self) -> float:
            return 30.0

    class _DummyMaskMgr:
        def __init__(self, _vp: Path, adapter, config) -> None:
            self.enabled = True
            self._last_results: Dict[str, MaskResult] = {}

        def reset_state(self) -> None:
            self._last_results = {}

        def prime(self, _f, _img, _reg) -> None:
            pass

        def update_masks(self, _f, _img, _reg) -> Dict[str, MaskResult]:
            return {}

    class _DummyPred:
        def __init__(self, _w, device=None, temporal_fusion=None) -> None:
            self.keypoint_names = ["nose"]
            self.meta = type("M", (), {"short_side": 32, "model_name": "dummy"})()
            self.device = "cpu"

        def reset_state(self) -> None:
            pass

        def seed_instance_state(self, *_a, **_kw) -> None:
            pass

        def predict(self, *_a, **_kw):
            return types.SimpleNamespace(
                keypoints_xy=[(12.0, 12.0)], keypoint_scores=[0.9]
            )

    reset_calls: List[bool] = []
    start_calls: List[int] = []

    class _RecordingKeypointTracker:
        def __init__(self, **_kw: Any) -> None:
            self._anchors_alive = True

        def reset_state(self, *, preserve_manual_anchors: bool = False) -> None:
            reset_calls.append(bool(preserve_manual_anchors))
            if not preserve_manual_anchors:
                self._anchors_alive = False

        def start(self, _img, _reg, _masks) -> None:
            start_calls.append(1)
            # Manual resume must NOT have wiped anchors before start()!
            assert self._anchors_alive is True

        def update(self, _img, _masks):
            return {}

        def apply_external_corrections(self, _corr) -> None:
            pass

    monkeypatch.setattr("annolid.tracking.dino_kpseg_tracker.CV2Video", _DummyVideo)
    monkeypatch.setattr(
        "annolid.tracking.dino_kpseg_tracker.CutieMaskManager", _DummyMaskMgr
    )
    monkeypatch.setattr(
        "annolid.tracking.dino_kpseg_tracker.DinoKPSEGPredictor", _DummyPred
    )
    monkeypatch.setattr(
        "annolid.tracking.dino_kpseg_tracker.DinoKeypointTracker",
        _RecordingKeypointTracker,
    )
    monkeypatch.setattr(
        "annolid.tracking.dino_kpseg_tracker.build_instance_crops",
        lambda _f, masks, **_kw: list(masks),
    )
    monkeypatch.setattr(
        "annolid.tracking.dino_kpseg_tracker.predict_on_instance_crops",
        lambda _p, crops, **_kw: [
            (
                int(gid),
                types.SimpleNamespace(
                    keypoints_xy=[(12.0, 12.0)], keypoint_scores=[0.9]
                ),
            )
            for gid, _ in crops
        ],
    )

    out_dir = tmp_path / "vid"
    out_dir.mkdir()
    seed = {
        "shapes": [
            {
                "label": "0",
                "shape_type": "polygon",
                "group_id": 0,
                "points": [[5, 5], [30, 5], [30, 25], [5, 25]],
            },
            {
                "label": "nose",
                "shape_type": "point",
                "group_id": 0,
                "points": [[12.0, 12.0]],
            },
        ]
    }
    for fidx in (0, 2):
        (out_dir / f"vid_{fidx:09d}.json").write_text(
            json.dumps(seed), encoding="utf-8"
        )
        (out_dir / f"vid_{fidx:09d}.png").write_bytes(b"")

    proc = DinoKPSEGVideoProcessor(
        video_path=str(tmp_path / "dummy.mp4"),
        result_folder=out_dir,
        kpseg_weights="dummy.pt",
        runtime_config=CutieDinoTrackerConfig(
            kpseg_apply_mode="always",
            use_cutie_tracking=True,
            persist_labelme_json=True,
        ),
    )
    proc.process_video(start_frame=0, end_frame=2, step=1)
    assert len(start_calls) == 2
    # Resume at frame 2 called reset_state(preserve_manual_anchors=True) and did NOT call reset_state(False).
    assert reset_calls == [True]


# ---------------------------------------------------------------------------
# 7. TAPNext ONNX & CoTracker
# ---------------------------------------------------------------------------


def test_tapnext_masks_future_queries_and_stops_on_mid_chunk_read_failure() -> None:
    from annolid.tracker.tapnext_onnx.track import TapNextOnnxProcessor

    class _Video:
        def __init__(self, n: int, fail_at: Optional[int] = None) -> None:
            self._n = n
            self._fail_at = fail_at

        def total_frames(self) -> int:
            return self._n

        def load_frame(self, idx: int):
            if self._fail_at is not None and idx >= self._fail_at:
                return None
            return np.full((8, 8, 3), idx, dtype=np.uint8)

    # Part A: Future query (t=6) must NOT be clamped onto chunk_end=3.
    proc = TapNextOnnxProcessor.__new__(TapNextOnnxProcessor)
    proc.video_width = 64
    proc.video_height = 48
    proc._input_width = 32
    proc._input_height = 32
    proc._temporal_window = 4
    proc._query_capacity = None
    proc.visibility_threshold = 0.0
    proc.video_loader = _Video(8)
    proc.device = torch.device("cpu")
    proc.queries = torch.tensor(
        [[0.0, 10.0, 10.0], [6.0, 40.0, 30.0]], dtype=torch.float32
    )
    proc._stop_triggered = False
    proc._should_stop_callback = lambda: False
    proc.pred_worker = None
    proc._ensure_model = lambda: object()
    proc._track_output = types.SimpleNamespace(name="tracks")
    proc._visibility_output = types.SimpleNamespace(name="visible_logits")

    seen_clips: List[Tuple[int, np.ndarray]] = []

    def _stub_run_clip(_sess, frames, *, queries, chunk_start_frame, query_capacity):
        del query_capacity
        q_np = (
            queries.detach().cpu().numpy()
            if torch.is_tensor(queries)
            else np.asarray(queries)
        )
        seen_clips.append((int(chunk_start_frame), q_np.copy()))
        # Ensure no query with t > chunk_end ever reaches ONNX clip inference!
        chunk_end = int(chunk_start_frame) + len(frames) - 1
        assert np.all(q_np[:, 0] <= float(chunk_end))
        # Model coordinates are [y, x] scaled to (_input_height, _input_width).
        tracks = np.zeros((1, len(frames), q_np.shape[0], 2), dtype=np.float32)
        for qi in range(q_np.shape[0]):
            tracks[0, :, qi, 0] = q_np[qi, 2] * (32.0 / 48.0)
            tracks[0, :, qi, 1] = (q_np[qi, 1] + np.arange(len(frames))) * (32.0 / 64.0)
        vis = np.ones((1, len(frames), q_np.shape[0], 1), dtype=np.float32)
        return {"tracks": tracks, "visible_logits": vis}

    proc._run_clip = _stub_run_clip

    pred_tracks, pred_vis, _vid = proc._process_video_bidirectional(
        start_frame=0, end_frame=7
    )
    assert pred_tracks is not None and pred_vis is not None
    # Chunk [0..3]: only query 0 (t=0) reached _run_clip!
    assert seen_clips[0][0] == 0 and seen_clips[0][1].shape[0] == 1
    # Chunk [3..6]: both queries reached _run_clip, query 1 has exact t=6 (<= chunk_end=6)!
    assert seen_clips[1][0] == 3 and seen_clips[1][1].shape[0] == 2
    assert seen_clips[1][1][1, 0] == pytest.approx(6.0)
    # Query 1 must be unseeded (NaN / False) for frames 0..5 and active on frames 6..7.
    for fi in range(6):
        assert not bool(pred_vis[0, fi, 1].item())
        assert math.isnan(float(pred_tracks[0, fi, 1, 0].item()))
    assert bool(pred_vis[0, 6, 1].item())
    assert bool(pred_vis[0, 7, 1].item())

    # Part B: Mid-chunk read failure (frame 1 is None, chunk_size=6) stops instead of jumping to frame 6!
    proc2 = TapNextOnnxProcessor.__new__(TapNextOnnxProcessor)
    proc2.video_width = 64
    proc2.video_height = 48
    proc2._input_width = 32
    proc2._input_height = 32
    proc2._temporal_window = 6
    proc2.visibility_threshold = 0.0
    proc2.video_loader = _Video(12, fail_at=1)
    proc2.start_frame = 0
    proc2.end_frame = 11
    proc2.device = torch.device("cpu")
    proc2.queries = torch.tensor([[0.0, 10.0, 10.0]], dtype=torch.float32)
    proc2._stop_triggered = False
    proc2._should_stop_callback = lambda: False
    proc2.pred_worker = None
    proc2._ensure_model = lambda: object()

    online_chunk_starts: List[int] = []

    def _stub_online_run(_sess, frames, *, queries, chunk_start_frame):
        online_chunk_starts.append(int(chunk_start_frame))
        return (
            np.ones((len(frames), 1, 2), dtype=np.float32),
            np.ones((len(frames), 1), dtype=bool),
        )

    proc2._run_query_batches = _stub_online_run
    saved_f: List[int] = []
    proc2.save_frame_json = lambda f, _pts, _desc="": saved_f.append(int(f))

    msg = proc2._process_video_online(
        grid_size=10, grid_query_frame=0, need_visualize=False
    )
    assert online_chunk_starts == [0]
    assert saved_f == [0]
    assert "0-0" in msg


def test_cotracker_online_final_flush_preserves_trailing_frames() -> None:
    pytest.importorskip("shapely")
    from annolid.tracker.cotracker.track import CoTrackerProcessor

    class _Video:
        def total_frames(self) -> int:
            return 10

        def load_frame(self, idx: int):
            return np.full((8, 8, 3), idx, dtype=np.uint8)

        def get_frames_between(self, start: int, end: int):
            return np.stack([self.load_frame(i) for i in range(start, end)], axis=0)

    class _OnlineModel(torch.nn.Module):
        step = 4  # min_window_size = 8 -> initial window saves 0..7, leaving 8..9 (< 4)

        def __init__(self) -> None:
            super().__init__()
            self.calls: List[bool] = []

        def forward(self, video: torch.Tensor, **kwargs: Any):
            is_first = bool(kwargs.get("is_first_step", False))
            self.calls.append(is_first)
            if is_first:
                # Faithful to upstream cotracker3_online: init step returns (None, None)
                return None, None
            t = int(video.shape[1])
            return torch.ones((1, t, 1, 2)), torch.ones((1, t, 1), dtype=torch.bool)

    class _OfflineModel(torch.nn.Module):
        def forward(self, video: torch.Tensor, **_kwargs: Any):
            t = int(video.shape[1])
            return torch.ones((1, t, 1, 2)), torch.ones((1, t, 1), dtype=torch.bool)

    online_model = _OnlineModel()
    offline_model = _OfflineModel()

    proc = CoTrackerProcessor.__new__(CoTrackerProcessor)
    proc.device = torch.device("cpu")
    proc.video_loader = _Video()
    proc.start_frame = 0
    proc.end_frame = 9
    proc.queries = torch.tensor([[0.0, 2.0, 3.0]], dtype=torch.float32)
    proc.mask = None
    proc.mask_label = None
    proc._stop_triggered = False
    proc._should_stop_callback = lambda: False
    proc.pred_worker = None
    proc._stop_event = None
    proc._ensure_model = lambda: online_model
    proc._load_hub_model = (
        lambda name: offline_model if "offline" in name else online_model
    )

    saved_frames: List[int] = []
    proc.save_frame_json = lambda f, _pts, _desc="": saved_frames.append(int(f))

    msg = proc._process_video_online(
        grid_size=10, grid_query_frame=0, need_visualize=False
    )
    assert saved_frames == list(range(10))
    assert "0-9" in msg
    assert online_model.calls == [True, False]


# ---------------------------------------------------------------------------
# 8. Pose HRNet & Pose Dataset
# ---------------------------------------------------------------------------


def test_hrnet_onnx_tmp_cleanup_and_export_error_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.pose import hrnet
    from annolid.pose.dataset import PoseSample

    # 1. export_topdown_onnx cleans up .onnx.tmp on failure
    ckpt = tmp_path / "best.pt"
    cfg = hrnet.TopDownPoseConfig(
        num_keypoints=2,
        backbone="shufflenet_v2",
        input_size=(64, 64),
        pretrained=False,
        keypoint_names=("nose", "tail"),
    )
    model = hrnet.TopDownPoseNet(cfg)
    torch.save({"config": cfg.to_dict(), "model_state": model.state_dict()}, ckpt)

    out_onnx = tmp_path / "best.onnx"
    tmp_onnx = out_onnx.with_suffix(".onnx.tmp")

    def _boom_export(_m, _args, f_path, **_kw):
        Path(f_path).write_bytes(b"partial-onnx")
        raise RuntimeError("synthetic export error")

    monkeypatch.setattr(torch.onnx, "export", _boom_export)
    with pytest.raises(RuntimeError, match="synthetic export error"):
        hrnet.export_topdown_onnx(ckpt, out_onnx)
    assert not tmp_onnx.exists()
    assert not out_onnx.exists()

    # 2. quantize_topdown_onnx_int8 cleans up .onnx.tmp on failure
    fp32_onnx = tmp_path / "fp32.onnx"
    fp32_onnx.write_bytes(b"fake")
    fp32_onnx.with_suffix(".json").write_text(
        json.dumps({"config": cfg.to_dict()}), encoding="utf-8"
    )
    int8_onnx = tmp_path / "int8.onnx"
    tmp_int8 = int8_onnx.with_suffix(".onnx.tmp")

    class _FakeReader:
        pass

    def _boom_quant(**kw):
        Path(kw["model_output"]).write_bytes(b"partial-int8")
        raise RuntimeError("synthetic quant failure")

    fake_ort_quant = types.SimpleNamespace(
        CalibrationDataReader=_FakeReader,
        QuantFormat=types.SimpleNamespace(QDQ="QDQ"),
        QuantType=types.SimpleNamespace(QUInt8="QUInt8", QInt8="QInt8"),
        quantize_static=_boom_quant,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_ort_quant)
    with pytest.raises(RuntimeError, match="synthetic quant failure"):
        hrnet.quantize_topdown_onnx_int8(
            fp32_onnx,
            int8_onnx,
            calibration_crops_rgb=[np.zeros((64, 64, 3), dtype=np.uint8)],
        )
    assert not tmp_int8.exists()

    # 3. train_topdown_pose logs warning when ONNX export fails instead of silent swallow
    img_rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    kps = np.array([[[20.0, 20.0, 2.0], [44.0, 44.0, 2.0]]], dtype=np.float32)
    sample = PoseSample(
        image_path=None, frame_index=0, keypoints_xyv=kps, image_rgb=img_rgb
    )
    schema = PoseSchema(keypoints=["nose", "tail"], edges=[("nose", "tail")])
    captured_warnings: List[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_warnings.append(record.getMessage())

    handler = _ListHandler(level=logging.WARNING)
    hrnet.logger.addHandler(handler)
    try:
        res = hrnet.train_topdown_pose(
            [sample],
            [sample],
            tmp_path / "train_out",
            pose_schema=schema,
            config=hrnet.TopDownTrainConfig(
                backbone="shufflenet_v2",
                pretrained=False,
                input_size=(64, 64),
                epochs=1,
                batch_size=1,
                device="cpu",
                export_onnx=True,
                val_interval=1,
            ),
        )
    finally:
        hrnet.logger.removeHandler(handler)
    assert res.onnx_path is None
    assert any("ONNX export failed" in msg for msg in captured_warnings)

    # 4. MPS fp16 autocast logs a warning and falls back to float32 (no crash);
    #    CUDA fp16 constructs torch.amp.GradScaler("cuda").
    import inspect

    src_train = inspect.getsource(hrnet.train_topdown_pose)
    assert 'torch.amp.GradScaler("cuda")' in src_train
    assert "scaler.scale(loss).backward()" in src_train
    assert "scaler.unscale_(optimizer)" in src_train
    assert "scaler.step(optimizer)" in src_train
    assert "scaler.update()" in src_train

    mps_warnings: List[str] = []

    class _MpsHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            mps_warnings.append(record.getMessage())

    mps_handler = _MpsHandler(level=logging.WARNING)
    hrnet.logger.addHandler(mps_handler)
    # Simulate resolve_torch_device returning an MPS-like device while keeping actual tensors on CPU
    # by verifying the warning path when device.type == "mps" on real MPS or monkeypatched check.
    orig_resolve = __import__(
        "annolid.pose.trainer", fromlist=["resolve_torch_device"]
    ).resolve_torch_device
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            hrnet.train_topdown_pose(
                [sample],
                [sample],
                tmp_path / "train_mps",
                pose_schema=schema,
                config=hrnet.TopDownTrainConfig(
                    backbone="shufflenet_v2",
                    pretrained=False,
                    input_size=(64, 64),
                    epochs=1,
                    batch_size=1,
                    device="mps",
                    amp_dtype="float16",
                    export_onnx=False,
                    val_interval=1,
                ),
            )
            assert any("float16" in msg and "MPS" in msg for msg in mps_warnings)
        finally:
            hrnet.logger.removeHandler(mps_handler)
    else:
        hrnet.logger.removeHandler(mps_handler)
    del orig_resolve, caplog


def test_load_video_pose_samples_releases_video_capture_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.pose import dataset as pose_ds

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"stub")
    ann_dir = tmp_path / "clip"
    ann_dir.mkdir()
    (ann_dir / "clip_000000000.json").write_text(
        json.dumps(
            {
                "shapes": [
                    {"label": "nose", "shape_type": "point", "points": [[10.0, 10.0]]}
                ]
            }
        ),
        encoding="utf-8",
    )
    bad_schema = tmp_path / "broken_schema.json"
    bad_schema.write_text("{not valid json", encoding="utf-8")

    released: List[bool] = []

    class _StubCap:
        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 64.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 48.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 5.0
            return 0.0

        def release(self) -> None:
            released.append(True)

    monkeypatch.setattr(cv2, "VideoCapture", lambda _p: _StubCap())
    with pytest.raises(Exception):
        pose_ds.load_video_pose_samples(vid, ann_dir, pose_schema=bad_schema)
    assert released == [True]


# ---------------------------------------------------------------------------
# 9. DINO Scoring, KPSEG Smoothing, Cutie Mask Manager, Match Cosine
# ---------------------------------------------------------------------------


def test_dino_keypoint_scoring_deterministic_crc32_seed() -> None:
    from annolid.tracking.dino_keypoint_scoring import sample_support_probes

    feats = torch.randn(4, 10, 10)
    cfg = types.SimpleNamespace(
        support_probe_count=3,
        support_probe_sigma=1.5,
        support_probe_radius=2,
        support_probe_mask_only=False,
    )
    track_key = "mouse_0:nose"
    probes = sample_support_probes(track_key, feats, (5, 5), (10, 10), None, cfg)
    assert len(probes) == 3

    expected_rng = np.random.default_rng(
        zlib.crc32(track_key.encode("utf-8")) & 0xFFFFFFFF
    )
    expected_offsets: List[Tuple[int, int]] = []
    used = set()
    while len(expected_offsets) < 3:
        off = expected_rng.normal(loc=0.0, scale=1.5, size=2)
        dr, dc = int(round(float(off[0]))), int(round(float(off[1])))
        if (dr == 0 and dc == 0) or abs(dr) > 2 or abs(dc) > 2 or (dr, dc) in used:
            continue
        used.add((dr, dc))
        expected_offsets.append((dr, dc))
    assert [p.offset_rc for p in probes] == expected_offsets


def test_kpseg_smoother_kalman_miss_clamping_damping_and_gap_reset() -> None:
    from annolid.tracking.kpseg_smoothing import KeypointSmoother

    # 1. Kalman miss frames must write clamped (x, y) back to state and damp velocity.
    sm = KeypointSmoother(
        mode="kalman",
        fps=30.0,
        min_score=0.5,
        max_jump_px=2.0,
        kalman_miss_velocity_damping=0.5,
    )
    sm.smooth("k", (0.0, 0.0), score=1.0, mask_ok=True, frame_index=0)
    # Seed high internal velocity directly so prediction would exceed max_jump_px=2.0
    st = sm._kalman_state["k"]
    st.state[2] = 300.0  # 10 px/frame at 30 fps
    out1 = sm.smooth("k", (0.0, 0.0), score=0.0, mask_ok=False, frame_index=1)
    assert out1[0] == pytest.approx(2.0, abs=1e-4)
    assert float(st.state[0]) == pytest.approx(out1[0], abs=1e-4)
    assert float(st.state[2]) == pytest.approx(150.0, abs=1e-3)
    out2 = sm.smooth("k", (0.0, 0.0), score=0.0, mask_ok=False, frame_index=2)
    assert out2[0] == pytest.approx(4.0, abs=1e-4)
    assert float(st.state[0]) == pytest.approx(out2[0], abs=1e-4)
    assert float(st.state[2]) == pytest.approx(75.0, abs=1e-3)

    # 2. Large frame gap resets filter so post-gap measurement snaps cleanly!
    out_after_gap = sm.smooth(
        "k", (200.0, 150.0), score=1.0, mask_ok=True, frame_index=50
    )
    assert out_after_gap == pytest.approx((200.0, 150.0))

    # 3. OneEuroFilter accepts dt / frame_index and resets cleanly across large gaps.
    sm_oe = KeypointSmoother(
        mode="one_euro",
        fps=30.0,
        one_euro_min_cutoff=0.5,
        one_euro_beta=0.0,
        max_gap_frames=5,
    )
    p0 = sm_oe.smooth("oe", (10.0, 10.0), score=1.0, mask_ok=True, frame_index=0)
    assert p0 == pytest.approx((10.0, 10.0))
    # Small 2-frame step uses dt = 2/30 (smooths between 10 and 20)
    p2 = sm_oe.smooth("oe", (20.0, 10.0), score=1.0, mask_ok=True, frame_index=2)
    assert 10.0 < p2[0] < 20.0
    # Large frame gap (2 -> 25) resets OneEuro filter and snaps straight to (300, 300)
    p25 = sm_oe.smooth("oe", (300.0, 300.0), score=1.0, mask_ok=True, frame_index=25)
    assert p25 == pytest.approx((300.0, 300.0))


def test_cutie_mask_manager_normalizes_device_and_honors_gpu_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.tracking.configuration import CutieDinoTrackerConfig
    from annolid.tracking.cutie_mask_manager import CutieMaskManager

    captured: List[Dict[str, Any]] = []
    moved_to: List[str] = []

    class _FakeCutieModel:
        def to(self, dev: str):
            moved_to.append(dev)
            return self

    class _FakeProc:
        def __init__(self, _vp: str, **kw: Any) -> None:
            captured.append(kw)
            self.device = "cpu" if kw.get("use_cpu_only") else "cuda:0"
            self.cutie = _FakeCutieModel()
            self.cfg = types.SimpleNamespace(amp=False)

    monkeypatch.setattr(
        "annolid.tracking.cutie_mask_manager.CutieCoreVideoProcessor", _FakeProc
    )
    monkeypatch.setattr(
        "annolid.tracking.cutie_mask_manager.InferenceCore",
        lambda net, cfg: types.SimpleNamespace(net=net, cfg=cfg),
    )

    adapter = types.SimpleNamespace(image_height=32, image_width=32)

    # Case-insensitive CPU normalization
    mgr_cpu = CutieMaskManager(
        tmp_path / "v.mp4", adapter, CutieDinoTrackerConfig(cutie_device="  CPU  ")
    )
    mgr_cpu._ensure_core()
    assert captured[-1]["use_cpu_only"] is True
    assert mgr_cpu._device == "cpu"
    assert moved_to == []

    # Explicit GPU index honored case-insensitively
    mgr_gpu1 = CutieMaskManager(
        tmp_path / "v.mp4", adapter, CutieDinoTrackerConfig(cutie_device="CUDA:1")
    )
    mgr_gpu1._ensure_core()
    assert captured[-1]["use_cpu_only"] is False
    assert moved_to == ["cuda:1"]
    assert mgr_gpu1._device == "cuda:1"
    assert mgr_gpu1._processor.device == "cuda:1"


def test_match_cosine_zero_norm_vectors_stay_finite() -> None:
    from annolid.tracker.match import (
        NearestNeighborDistanceMetric,
        _cosine,
        min_cost_matching,
    )

    a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    b = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    dist = _cosine(a, b)
    assert np.all(np.isfinite(dist))
    assert dist[0, 0] == pytest.approx(1.0)
    assert dist[1, 1] == pytest.approx(0.0, abs=1e-6)

    metric = NearestNeighborDistanceMetric("cosine", matching_threshold=0.5)
    metric.partial_fit(
        features=[np.zeros(4), np.array([1.0, 0.0, 0.0, 0.0])],
        targets=[1, 2],
        active_targets=[1, 2],
    )
    cost = metric.distance(
        features=[np.zeros(4), np.array([1.0, 0.0, 0.0, 0.0])], targets=[1, 2]
    )
    assert np.all(np.isfinite(cost))

    matches, unmatched_t, unmatched_d = min_cost_matching(
        lambda _tr, _de, ti, di: cost[np.ix_(ti, di)],
        max_distance=0.5,
        tracks=[object(), object()],
        detections=[object(), object()],
    )
    assert matches == [(1, 1)]
    assert unmatched_t == [0]
    assert unmatched_d == [0]


# ---------------------------------------------------------------------------
# 10. Inference (annolid/inference/predict.py)
# ---------------------------------------------------------------------------


def test_inference_predict_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.inference.predict import Segmentor
    from annolid.tracker.simple_instances import SimpleInstances

    seg = Segmentor.__new__(Segmentor)
    seg.device = "cpu"
    seg.score_threshold = 0.5
    seg.overlap_threshold = 0.9
    seg.num_instances_per_class = 1
    seg.class_names = ["Mouse"]
    seg.num_classes = 2
    seg.subject_instance_name = "Mouse"
    seg.left_object_name = "LeftTeaball"
    seg.right_object_name = "RightTeaball"
    seg.left_interact_name = "LeftInteract"
    seg.right_interact_name = "RightInteract"
    seg.subject_queue = queue.PriorityQueue(3)
    seg.left_object_queue = queue.PriorityQueue(3)
    seg.right_object_queue = queue.PriorityQueue(3)
    seg.left_interact_queue = queue.PriorityQueue(3)
    seg.right_interact_queue = queue.PriorityQueue(3)

    # 1. extract_mask_roi_features & extract_backbone_features unpack (images, _) under inference_mode
    inf_modes: List[bool] = []

    class _DummyModel:
        def eval(self) -> None:
            pass

        def transform(self, imgs):
            inf_modes.append(torch.is_inference_mode_enabled())
            return types.SimpleNamespace(tensors=imgs[0].unsqueeze(0)), None

        def backbone(self, tensors):
            return {"0": tensors}

        def rpn(self, _images, _features):
            return [torch.zeros((0, 4))], {}

    seg.model = _DummyModel()
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    f_roi = seg.extract_mask_roi_features(frame)
    f_bb = seg.extract_backbone_features(frame)
    assert "0" in f_roi and "0" in f_bb
    assert inf_modes == [True, True]

    # 2. to_labelme handles empty results & uses Path.with_suffix(".json")
    dir_with_png = tmp_path / "dir.png_frames"
    dir_with_png.mkdir()
    img_path = dir_with_png / "img0.png"
    empty_inst = SimpleInstances(image_size=(16, 16))
    empty_inst.pred_boxes = torch.zeros((0, 4), dtype=torch.float32)
    empty_inst.scores = torch.zeros((0,), dtype=torch.float32)
    empty_inst.pred_classes = torch.zeros((0,), dtype=torch.int64)
    json_out = seg.to_labelme(empty_inst, str(img_path), 16, 16)
    assert json_out == str(dir_with_png / "img0.json")
    assert Path(json_out).is_file()

    # 3. on_image guards image is None without crashing
    seg.on_image(str(tmp_path / "nonexistent.png"), display=False)

    # 4. _visualize does not mutate global np.random state
    np.random.seed(12345)
    expected_next = np.random.random()
    np.random.seed(12345)
    seg._visualize(frame, empty_inst)
    actual_next = np.random.random()
    assert actual_next == pytest.approx(expected_next)

    # 5. _save_pred_history equal scores never raise TypeError & overlap helper reads dict
    rle = {"size": [4, 4], "counts": "0"}
    d1 = {"instance_name": "Mouse", "class_score": 0.8, "segmentation": rle, "id": 1}
    d2 = {"instance_name": "Mouse", "class_score": 0.8, "segmentation": rle, "id": 2}
    d3 = {"instance_name": "Mouse", "class_score": 0.8, "segmentation": rle, "id": 3}
    d4 = {"instance_name": "Mouse", "class_score": 0.8, "segmentation": rle, "id": 4}
    for d in (d1, d2, d3, d4):
        seg._save_pred_history(d, "Mouse", seg.subject_queue)
    assert seg.subject_queue.qsize() == 3
    monkeypatch.setattr("annolid.inference.predict.mask_iou", lambda a, b: 0.5)
    assert seg._overlap_with_subject_instance(d1) is True

    # 6. on_video releases cap in finally: and handles empty tracking_results
    vid_path = tmp_path / "empty.mp4"
    vid_path.write_bytes(b"stub")
    cap_released: List[bool] = []

    class _EmptyCap:
        def get(self, _p: int) -> float:
            return 0.0

        def release(self) -> None:
            cap_released.append(True)

    monkeypatch.setattr(cv2, "VideoCapture", lambda _p: _EmptyCap())
    monkeypatch.setattr(
        "annolid.inference.predict.videos.frame_from_video", lambda _c, _n: iter([])
    )
    seg.on_video(str(vid_path), output_dir=str(tmp_path / "vid_out"))
    assert cap_released == [True]
    csv_files = list((tmp_path / "vid_out").glob("*.csv"))
    assert len(csv_files) == 1


# ---------------------------------------------------------------------------
# 11. DINOv3 Patch Similarity, YOLO Prep, YOLO TB Logging, Embedding Search
# ---------------------------------------------------------------------------


def test_dinov3_patch_similarity_device_and_heat_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.features import dinov3_patch_similarity as dps

    class _StubExtractor:
        device = "cpu"

        def extract(self, _img, return_layer="last", normalize=True):
            del return_layer, normalize
            return torch.ones((4, 2, 2), dtype=torch.float32)

        def _compute_resized_hw(self, w: int, h: int):
            return h, w

    # Even if torch.cuda.is_available() claims True, similarity() must honor extractor.device ("cpu")!
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    sim = dps.DinoPatchSimilarity(_StubExtractor())  # type: ignore[arg-type]
    img = Image.new("RGB", (32, 32), color=(100, 120, 140))
    res = sim.similarity(img, click_xy=(10, 10), return_overlay=False)
    assert res.heat01.shape == (2, 2)

    # CLI heat npy naming handles non-.png extensions and .png in parent dir!
    out_dir = tmp_path / "my.png_dir"
    out_dir.mkdir()
    img_in = _write_minimal_png(tmp_path / "in.png", width=32, height=32)
    out_jpg = out_dir / "result.jpg"
    monkeypatch.setattr(dps, "Dinov3FeatureExtractor", lambda _cfg: _StubExtractor())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--image",
            str(img_in),
            "--out",
            str(out_jpg),
            "--no-overlay",
            "--device",
            "cpu",
        ],
    )
    dps.main()
    expected_heat = out_dir / "result_heat.npy"
    assert expected_heat.is_file()
    assert not (tmp_path / "my_heat.npy_dir").exists()


def test_yolo_infer_flip_idx_word_boundary_regexes() -> None:
    from annolid.yolo.dataset_prep import infer_flip_idx

    cfg = {
        "kpt_shape": [14, 3],
        "kpt_names": [
            "nose",
            "frontal_r_ear",
            "frontal_l_ear",
            "left_paw",
            "right_paw",
            "l_hip",
            "r_hip",
            "l-ankle",
            "r-ankle",
            "eye_l",
            "eye_r",
            "wing-l",
            "wing-r",
            "tail_base",
        ],
    }
    flip = infer_flip_idx(cfg)
    assert flip == [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 13]

    # Words with embedded "left"/"l_"/"_l" must NOT be corrupted!
    cfg_edge = {
        "kpt_shape": [3, 3],
        "kpt_names": ["cleft_lip", "ear_lateral", "tail_tip"],
    }
    assert infer_flip_idx(cfg_edge) == [0, 1, 2]


def test_yolo_tb_logger_strips_whitespace_and_logs_all_unseen_epochs(
    tmp_path: Path,
) -> None:
    from annolid.yolo.tensorboard_logging import YOLORunTensorBoardLogger

    @dataclass
    class _StubWriter:
        scalars: List[Tuple[str, float, int]] = field(default_factory=list)
        texts: List[Tuple[str, str, int]] = field(default_factory=list)

        def add_scalar(self, tag: str, val: float, step: int) -> None:
            self.scalars.append((tag, float(val), int(step)))

        def add_text(self, tag: str, text: str, step: int) -> None:
            self.texts.append((tag, str(text), int(step)))

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Ultralytics-style whitespace-padded headers & values with 3 epochs at once.
    (run_dir / "results.csv").write_text(
        "                  epoch,         train/box_loss,       metrics/mAP50(B)\n"
        "                      0,                1.50000,                0.10000\n"
        "                      1,                1.10000,                0.35000\n"
        "                      2,                0.80000,                0.60000\n",
        encoding="utf-8",
    )
    writer = _StubWriter()
    tb = YOLORunTensorBoardLogger(run_dir=run_dir, writer=writer)

    logged, last_ep = tb.poll_and_log_metrics()
    assert logged is True
    assert last_ep == 2

    loss_steps = [
        (step, val)
        for tag, val, step in writer.scalars
        if tag == "ultralytics/train/box_loss"
    ]
    assert loss_steps == [(0, 1.5), (1, 1.1), (2, 0.8)]

    # Second poll with no new epochs logs nothing.
    before = len(writer.scalars)
    logged2, last_ep2 = tb.poll_and_log_metrics()
    assert logged2 is False
    assert last_ep2 == 2
    assert len(writer.scalars) == before


def test_embedding_search_cache_path_invalidates_on_annotation_edits(
    tmp_path: Path,
) -> None:
    from annolid.services.embedding_search import default_video_index_cache_path

    vid = tmp_path / "demo.mp4"
    vid.write_bytes(b"video-bytes")
    ann_dir = tmp_path / "demo"
    ann_dir.mkdir()
    j0 = ann_dir / "demo_000000000.json"
    j0.write_text('{"shapes": []}', encoding="utf-8")

    # overlay_shapes=True: editing JSON invalidates cache path.
    p1 = default_video_index_cache_path(
        video_path=vid,
        backend_key=("embeddinggemma2_onnx", "q4"),
        stride=1,
        max_frames=10,
        clip_frames=1,
        overlay_shapes=True,
        annotation_dir=ann_dir,
        cache_dir=tmp_path / "cache",
    )
    j0.write_text('{"shapes": [{"label": "mouse"}]}', encoding="utf-8")
    p2 = default_video_index_cache_path(
        video_path=vid,
        backend_key=("embeddinggemma2_onnx", "q4"),
        stride=1,
        max_frames=10,
        clip_frames=1,
        overlay_shapes=True,
        annotation_dir=ann_dir,
        cache_dir=tmp_path / "cache",
    )
    assert p1 != p2

    # Adding/updating *_annotations.ndjson also invalidates cache path.
    ndjson_path = ann_dir / "demo_annotations.ndjson"
    ndjson_path.write_text('{"frame": 0, "shapes": []}\n', encoding="utf-8")
    p3 = default_video_index_cache_path(
        video_path=vid,
        backend_key=("embeddinggemma2_onnx", "q4"),
        stride=1,
        max_frames=10,
        clip_frames=1,
        overlay_shapes=True,
        annotation_dir=ann_dir,
        cache_dir=tmp_path / "cache",
    )
    assert p3 != p2

    # overlay_shapes=False: annotation edits do NOT alter cache path.
    p_no1 = default_video_index_cache_path(
        video_path=vid,
        backend_key=("embeddinggemma2_onnx", "q4"),
        stride=1,
        max_frames=10,
        clip_frames=1,
        overlay_shapes=False,
        annotation_dir=ann_dir,
        cache_dir=tmp_path / "cache",
    )
    j0.write_text(
        '{"shapes": [{"label": "mouse2"}, {"label": "mouse3"}]}', encoding="utf-8"
    )
    p_no2 = default_video_index_cache_path(
        video_path=vid,
        backend_key=("embeddinggemma2_onnx", "q4"),
        stride=1,
        max_frames=10,
        clip_frames=1,
        overlay_shapes=False,
        annotation_dir=ann_dir,
        cache_dir=tmp_path / "cache",
    )
    assert p_no1 == p_no2


def test_maskrcnn_coco_eval_and_engine_pytorch2_cpu(tmp_path: Path) -> None:
    """Verify maskrcnn coco_eval & engine import and run on CPU under PyTorch 2.x."""
    from pycocotools.coco import COCO

    from annolid.segmentation.maskrcnn import coco_eval as maskrcnn_coco_eval
    from annolid.segmentation.maskrcnn import engine as maskrcnn_engine

    # 1. CocoEvaluator + loadRes with JSON string path (previously crashed on torch._six)
    coco_gt = COCO()
    coco_gt.dataset = {
        "images": [{"id": 1, "width": 32, "height": 32}],
        "categories": [{"id": 1, "name": "mouse"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [4.0, 4.0, 12.0, 12.0],
                "area": 144.0,
                "iscrowd": 0,
                "segmentation": [[4.0, 4.0, 16.0, 4.0, 16.0, 16.0, 4.0, 16.0]],
            }
        ],
    }
    coco_gt.createIndex()

    res_json = tmp_path / "det_results.json"
    res_json.write_text(
        json.dumps(
            [
                {
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [4.0, 4.0, 12.0, 12.0],
                    "score": 0.95,
                }
            ]
        ),
        encoding="utf-8",
    )
    loaded = maskrcnn_coco_eval.loadRes(coco_gt, str(res_json))
    assert len(loaded.dataset["annotations"]) == 1

    # 2. engine.evaluate on CPU skips cuda.synchronize() and restores num_threads on error
    class _FakeDataset:
        def __init__(self) -> None:
            self.coco = coco_gt

        def __len__(self) -> int:
            return 1

        def __getitem__(self, idx: int):
            del idx
            img = torch.zeros((3, 32, 32), dtype=torch.float32)
            target = {
                "boxes": torch.tensor([[4.0, 4.0, 16.0, 16.0]], dtype=torch.float32),
                "labels": torch.tensor([1], dtype=torch.int64),
                "image_id": torch.tensor([1], dtype=torch.int64),
                "area": torch.tensor([144.0], dtype=torch.float32),
                "iscrowd": torch.tensor([0], dtype=torch.int64),
            }
            return img, target

    class _FakeLoader:
        def __init__(self, ds) -> None:
            self.dataset = ds

        def __len__(self) -> int:
            return 1

        def __iter__(self):
            img, target = self.dataset[0]
            yield ([img], [target])

    class _DummyModel(torch.nn.Module):
        def forward(self, images):
            del images
            return [
                {
                    "boxes": torch.tensor(
                        [[4.0, 4.0, 16.0, 16.0]], dtype=torch.float32
                    ),
                    "labels": torch.tensor([1], dtype=torch.int64),
                    "scores": torch.tensor([0.95], dtype=torch.float32),
                }
            ]

    orig_threads = torch.get_num_threads()
    evaluator = maskrcnn_engine.evaluate(
        _DummyModel(), _FakeLoader(_FakeDataset()), device=torch.device("cpu")
    )
    assert "bbox" in evaluator.coco_eval
    assert torch.get_num_threads() == orig_threads

    # Error path must still restore torch thread count via finally
    class _BoomModel(torch.nn.Module):
        def forward(self, images):
            del images
            raise RuntimeError("synthetic eval error")

    with pytest.raises(RuntimeError, match="synthetic eval error"):
        maskrcnn_engine.evaluate(
            _BoomModel(), _FakeLoader(_FakeDataset()), device=torch.device("cpu")
        )
    assert torch.get_num_threads() == orig_threads


def test_topdown_hrnet_cuda_fp16_executes_grad_scaler_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise CUDA fp16 GradScaler path deterministically even on CPU/macOS hosts."""
    import contextlib

    from annolid.annotation.pose_schema import PoseSchema
    from annolid.pose import hrnet
    from annolid.pose.dataset import PoseSample

    scaler_events: List[str] = []
    autocast_calls: List[Tuple[str, object]] = []

    class _CudaProxyDevice:
        type = "cuda"

        def __str__(self) -> str:
            return "cuda:0"

    cpu_dev = torch.device("cpu")
    orig_module_to = torch.nn.Module.to
    orig_tensor_to = torch.Tensor.to

    def _patched_module_to(self, *args, **kwargs):
        new_args = tuple(
            cpu_dev if isinstance(a, _CudaProxyDevice) else a for a in args
        )
        if isinstance(kwargs.get("device"), _CudaProxyDevice):
            kwargs = dict(kwargs, device=cpu_dev)
        return orig_module_to(self, *new_args, **kwargs)

    def _patched_tensor_to(self, *args, **kwargs):
        new_args = tuple(
            cpu_dev if isinstance(a, _CudaProxyDevice) else a for a in args
        )
        if isinstance(kwargs.get("device"), _CudaProxyDevice):
            kwargs = dict(kwargs, device=cpu_dev)
        return orig_tensor_to(self, *new_args, **kwargs)

    class _SpyGradScaler:
        def __init__(self, device_type: str = "cuda", *args, **kwargs) -> None:
            del args, kwargs
            scaler_events.append(f"init:{device_type}")

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            scaler_events.append("scale")
            return loss

        def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
            del optimizer
            scaler_events.append("unscale")

        def step(self, optimizer: torch.optim.Optimizer) -> None:
            scaler_events.append("step")
            optimizer.step()

        def update(self) -> None:
            scaler_events.append("update")

    @contextlib.contextmanager
    def _spy_autocast(device_type: str, dtype=None, **kwargs):
        del kwargs
        autocast_calls.append((device_type, dtype))
        yield

    from annolid.pose import trainer as pose_trainer

    monkeypatch.setattr(
        pose_trainer, "resolve_torch_device", lambda _d: _CudaProxyDevice()
    )
    monkeypatch.setattr(torch.nn.Module, "to", _patched_module_to)
    monkeypatch.setattr(torch.Tensor, "to", _patched_tensor_to)
    monkeypatch.setattr(torch.amp, "GradScaler", _SpyGradScaler)
    monkeypatch.setattr(torch, "autocast", _spy_autocast)

    img_rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    kps = np.array([[[20.0, 20.0, 2.0], [44.0, 44.0, 2.0]]], dtype=np.float32)
    sample = PoseSample(
        image_path=None, frame_index=0, keypoints_xyv=kps, image_rgb=img_rgb
    )
    schema = PoseSchema(keypoints=["nose", "tail"], edges=[("nose", "tail")])

    res = hrnet.train_topdown_pose(
        [sample],
        [sample],
        tmp_path / "cuda_fp16_out",
        pose_schema=schema,
        config=hrnet.TopDownTrainConfig(
            backbone="shufflenet_v2",
            pretrained=False,
            input_size=(64, 64),
            epochs=1,
            batch_size=1,
            device="cuda",
            amp_dtype="fp16",
            grad_clip=1.0,
            export_onnx=False,
            val_interval=1,
        ),
    )
    assert res.best_checkpoint.is_file()
    assert autocast_calls and autocast_calls[0] == ("cuda", torch.float16)
    assert scaler_events == ["init:cuda", "scale", "unscale", "step", "update"]
