"""Regression tests for Wave 3A ML, OCR, audio, pose/QC, safe-load, and dataset fixes."""

from __future__ import annotations

import builtins
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import pickle
import stat
import sys
import threading
import time
from types import SimpleNamespace
import wave

import cv2
import numpy as np
from PIL import Image
import pytest
import torch


@dataclass
class _Wave3InertConfig:
    """Inert dataclass used to test streaming legacy checkpoint loading."""

    tag: str = "wave3"
    version: int = 3


# ---------------------------------------------------------------------------
# 1. dino_kpseg/train.py & data.py
# ---------------------------------------------------------------------------


def test_dino_kpseg_argmax_guards_padded_negative_neighbors() -> None:
    from annolid.segmentation.dino_kpseg.train import _argmax_coords_batched

    # Grid 3x4 where column 3 and row 2 are padded (valid_mask=False).
    # Peak sits at (y=1, x=2), right next to padded x=3 and y=2 (filled with -1.0).
    probs = torch.zeros((1, 1, 3, 4), dtype=torch.float32)
    probs[0, 0, 1, 2] = 0.8
    probs[0, 0, 1, 1] = 0.2
    probs[0, 0, 0, 2] = 0.2
    # Put large values in padded region that masked_fill turns into -1.0.
    probs[0, 0, 1, 3] = 0.99
    probs[0, 0, 2, 2] = 0.99

    valid_mask = torch.zeros((1, 1, 3, 4), dtype=torch.bool)
    valid_mask[0, 0, :2, :3] = True

    xy = _argmax_coords_batched(probs, patch_size=10, valid_mask_b1hw=valid_mask)
    # Without the guard, right=-1.0 / bottom=-1.0 would pull dx and dy negative.
    # With the guard, both x and y stay cleanly at bin center (2.5 * 10, 1.5 * 10).
    assert float(xy[0, 0, 0].item()) == pytest.approx(25.0, abs=1e-5)
    assert float(xy[0, 0, 1].item()) == pytest.approx(15.0, abs=1e-5)

    # When both neighbors are positive and valid, parabolic refinement still runs.
    probs_interior = torch.zeros((1, 1, 3, 4), dtype=torch.float32)
    probs_interior[0, 0, 1, 0] = 0.2
    probs_interior[0, 0, 1, 1] = 0.8
    probs_interior[0, 0, 1, 2] = 0.5
    xy_int = _argmax_coords_batched(
        probs_interior, patch_size=10, valid_mask_b1hw=valid_mask
    )
    # Peak at x=1 shifts right toward x=2 (0.5 > 0.2).
    assert float(xy_int[0, 0, 0].item()) > 15.0


def test_dino_kpseg_box_targets_and_pred_mask_padding() -> None:
    from annolid.segmentation.dino_kpseg.train import (
        _compute_supervised_losses,
        _instance_box_targets_from_masks,
    )

    # Batch of 2 padded to (8, 8):
    # sample 0 has valid region (4, 5) and mask covering entire valid region -> [0, 0, 1, 1].
    # sample 1 has valid region (8, 8) and mask covering [2..5, 1..6] -> [1/7, 2/7, 6/7, 5/7].
    valid_mask = torch.zeros((2, 1, 8, 8), dtype=torch.bool)
    valid_mask[0, 0, :4, :5] = True
    valid_mask[1, 0, :8, :8] = True

    inst_mask = torch.zeros((2, 1, 8, 8), dtype=torch.float32)
    inst_mask[0, 0, :4, :5] = 1.0
    inst_mask[1, 0, 2:6, 1:7] = 1.0

    boxes, has_box = _instance_box_targets_from_masks(
        inst_mask, valid_mask_b1hw=valid_mask
    )
    assert has_box.tolist() == [True, True]
    assert boxes[0].tolist() == pytest.approx([0.0, 0.0, 1.0, 1.0], abs=1e-5)
    assert boxes[1].tolist() == pytest.approx(
        [1.0 / 7.0, 2.0 / 7.0, 6.0 / 7.0, 5.0 / 7.0], abs=1e-5
    )

    # Verify _compute_supervised_losses masks padded box_logits (e.g., 0.0 -> sigmoid 0.5)
    # when pooling box_pred: if valid pixels predict exact target box [0.05, 0.05, 0.95, 0.95]
    # and padded pixels are 0.0, box_l1 must be unaffected by padded pixels.
    masks = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
    masks[0, 0, 0:4, 0:4] = 1.0
    vm = torch.zeros((1, 1, 8, 8), dtype=torch.bool)
    vm[0, 0, :4, :4] = True
    kpt_logits = torch.zeros((1, 1, 8, 8), dtype=torch.float32)

    box_logits_a = torch.zeros((1, 4, 8, 8), dtype=torch.float32)
    # Valid pixels strongly predict [0, 0, 1, 1]
    box_logits_a[0, 0, :4, :4] = -10.0
    box_logits_a[0, 1, :4, :4] = -10.0
    box_logits_a[0, 2, :4, :4] = 10.0
    box_logits_a[0, 3, :4, :4] = 10.0

    box_logits_b = box_logits_a.clone()
    # Corrupt padded region wildly; must NOT change loss_total at all.
    box_logits_b[0, :, 4:, :] = 10.0
    box_logits_b[0, :, :, 4:] = -10.0

    out_a = _compute_supervised_losses(
        logits=kpt_logits,
        pred_all={"box_logits": box_logits_a},
        masks=masks,
        valid_mask=vm,
        coords=torch.zeros((1, 1, 2)),
        coord_mask=torch.zeros((1, 1)),
        patch_size=16,
        bce_type="bce",
        balanced_bce=False,
        max_pos_weight=1.0,
        focal_alpha=0.25,
        focal_gamma=2.0,
        dice_loss_weight=0.0,
        coord_weight=0.0,
        coord_loss_type="smooth_l1",
        aux_scale=1.0,
        inst_loss_weight=0.0,
        obj_loss_weight=0.0,
        box_loss_weight=1.0,
    )
    out_b = _compute_supervised_losses(
        logits=kpt_logits,
        pred_all={"box_logits": box_logits_b},
        masks=masks,
        valid_mask=vm,
        coords=torch.zeros((1, 1, 2)),
        coord_mask=torch.zeros((1, 1)),
        patch_size=16,
        bce_type="bce",
        balanced_bce=False,
        max_pos_weight=1.0,
        focal_alpha=0.25,
        focal_gamma=2.0,
        dice_loss_weight=0.0,
        coord_weight=0.0,
        coord_loss_type="smooth_l1",
        aux_scale=1.0,
        inst_loss_weight=0.0,
        obj_loss_weight=0.0,
        box_loss_weight=1.0,
    )
    assert float(out_a["loss_total"].item()) == pytest.approx(
        float(out_b["loss_total"].item()), abs=1e-6
    )
    # And box_l1 contribution should be near 0 (sigmoid(-10) ~ 4.5e-5).
    diff = float(out_a["loss_total"].item() - out_a["loss_base"].item())
    assert diff < 1e-3


def test_dino_kpseg_clear_device_cache_accepts_cuda_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.segmentation.dino_kpseg.train import _clear_device_cache

    calls = {"cuda_empty": 0}
    monkeypatch.setattr(
        torch.cuda,
        "empty_cache",
        lambda: calls.__setitem__("cuda_empty", calls["cuda_empty"] + 1),
    )
    _clear_device_cache("cuda:0")
    assert calls["cuda_empty"] == 1


def test_dino_kpseg_lr_regularizers_mask_padding_and_invisible_keypoints() -> None:
    from annolid.segmentation.dino_kpseg.train import (
        _compute_lr_regularizer_losses,
        _spatial_softmax_from_logits,
    )

    # 1. _spatial_softmax_from_logits assigns exact 0 probability & gradient to padded cells
    logits = torch.full((1, 4, 4, 4), -20.0, dtype=torch.float32, requires_grad=True)
    valid_mask = torch.zeros((1, 1, 4, 4), dtype=torch.bool)
    valid_mask[0, 0, :2, :2] = True
    dist = _spatial_softmax_from_logits(logits, valid_mask_b1hw=valid_mask)
    assert torch.isfinite(dist).all()
    assert float(dist[:, :, 2:, :].sum().item()) == 0.0
    assert float(dist[:, :, :, 2:].sum().item()) == 0.0
    assert float(dist[0, 0, :2, :2].sum().item()) == pytest.approx(1.0, abs=1e-6)
    (dist[0, 0, 0, 0]).backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad[:, :, 2:, :].abs().sum().item()) == 0.0

    # All-invalid mask produces 0 without NaNs
    all_invalid = torch.zeros((1, 1, 4, 4), dtype=torch.bool)
    dist_empty = _spatial_softmax_from_logits(
        logits.detach(), valid_mask_b1hw=all_invalid
    )
    assert torch.isfinite(dist_empty).all()
    assert float(dist_empty.sum().item()) == 0.0

    # 2. Invisible keypoints (coord_mask == 0) are excluded from pair & side regularizers
    raw = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
    # Put both L (2) and R (3) on the exact same cell so penalty would be large if active.
    raw[0, 0, 0, 1] = 8.0  # anchor 0
    raw[0, 1, 3, 1] = 8.0  # anchor 1
    raw[0, 2, 1, 0] = 8.0  # left
    raw[0, 3, 1, 0] = 8.0  # right (same side & overlapping left!)
    vm_all = torch.ones((1, 1, 4, 4), dtype=torch.bool)

    # Invisible right keypoint (index 3 -> coord_mask=0): both pair and side must return None
    cm_invis = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
    po, pm, sl = _compute_lr_regularizer_losses(
        logits=raw,
        valid_mask=vm_all,
        coord_mask=cm_invis,
        patch_size=8,
        kpt_count=4,
        symmetric_pairs=[(2, 3)],
        pair_loss_weight=1.0,
        lr_pair_margin_px=16.0,
        lr_pairs=[(2, 3)],
        orientation_anchor_idx=[0, 1],
        side_loss_weight=1.0,
        lr_side_loss_margin=0.1,
    )
    assert po is None and pm is None and sl is None

    # All visible: both pair and side penalties are strictly positive
    cm_vis = torch.ones((1, 4), dtype=torch.float32)
    po2, pm2, sl2 = _compute_lr_regularizer_losses(
        logits=raw,
        valid_mask=vm_all,
        coord_mask=cm_vis,
        patch_size=8,
        kpt_count=4,
        symmetric_pairs=[(2, 3)],
        pair_loss_weight=1.0,
        lr_pair_margin_px=16.0,
        lr_pairs=[(2, 3)],
        orientation_anchor_idx=[0, 1],
        side_loss_weight=1.0,
        lr_side_loss_margin=0.1,
    )
    assert po2 is not None and float(po2.item()) > 0.5
    assert pm2 is not None and float(pm2.item()) > 10.0
    assert sl2 is not None and float(sl2.item()) > 0.0


def test_dino_kpseg_2col_keypoints_crop_and_targets() -> None:
    from annolid.segmentation.dino_kpseg.data import (
        _build_keypoint_targets,
        _crop_instance,
    )

    pil = Image.new("RGB", (100, 100), color=(20, 40, 60))
    bbox = np.array([0.5, 0.5, 0.4, 0.4], dtype=np.float32)
    kpts_2col = np.array(
        [
            [0.5, 0.5],  # inside crop
            [0.95, 0.95],  # outside crop
        ],
        dtype=np.float32,
    )
    _crop, cropped_kpts = _crop_instance(
        pil, bbox=bbox, keypoints=kpts_2col, bbox_scale=1.0
    )
    # Out-of-crop keypoint must be marked invisible (v=0), not kept visible on border!
    assert cropped_kpts.shape == (2, 3)
    assert float(cropped_kpts[0, 2]) == pytest.approx(2.0)
    assert float(cropped_kpts[1, 2]) == pytest.approx(0.0)

    # _build_keypoint_targets accepts 2-column (x, y) arrays directly
    masks, coords, coord_mask = _build_keypoint_targets(
        [np.array([[0.25, 0.5], [0.75, 0.5]], dtype=np.float32)],
        grid_hw=(8, 8),
        patch_size=16,
        resized_hw_px=(128, 128),
        radius_px=8.0,
        original_hw_px=(128, 128),
    )
    assert masks.shape == (2, 8, 8)
    assert coord_mask.tolist() == [1.0, 1.0]
    assert coords[0].tolist() == pytest.approx([32.0, 64.0], abs=1e-4)
    assert coords[1].tolist() == pytest.approx([96.0, 64.0], abs=1e-4)


# ---------------------------------------------------------------------------
# 2. body_parts.py
# ---------------------------------------------------------------------------


def test_body_part_processor_stop_checks_and_zero_num_frames_discovery(
    tmp_path: Path,
) -> None:
    from annolid.segmentation.body_parts import (
        BodyPartSegmentationConfig,
        InstanceBodyPartVideoProcessor,
    )
    from annolid.utils.annotation_store import AnnotationStore

    res_dir = tmp_path / "webm_clip"
    res_dir.mkdir()
    for fnum in (0, 2, 5):
        (res_dir / f"webm_clip_{fnum:09d}.json").write_text(
            json.dumps(
                {
                    "version": "5.0.1",
                    "shapes": [
                        {
                            "label": "mouse_1",
                            "shape_type": "polygon",
                            "points": [[10, 10], [40, 10], [40, 40], [10, 40]],
                        }
                    ],
                    "imagePath": f"webm_clip_{fnum:09d}.png",
                    "imageHeight": 64,
                    "imageWidth": 64,
                }
            ),
            encoding="utf-8",
        )
    store = AnnotationStore(res_dir / "webm_clip_annotations.ndjson")
    store.put_frame(
        7,
        {
            "frame": 7,
            "shapes": [
                {
                    "label": "mouse_1",
                    "shape_type": "polygon",
                    "points": [[10, 10], [40, 10], [40, 40], [10, 40]],
                }
            ],
            "imagePath": "webm_clip_000000007.png",
        },
    )

    proc = object.__new__(InstanceBodyPartVideoProcessor)
    proc.results_folder = res_dir
    proc.num_frames = 0  # WebM/MKV unknown container count
    proc.video_height = 64
    proc.video_width = 64
    proc._stop_event = None
    proc.pred_worker = None
    proc.config = BodyPartSegmentationConfig(
        mode="unsupervised", feature_backend="fast"
    )

    # 1. Standard worker.stop_event and worker.is_stopped() are respected.
    ev = threading.Event()
    proc.pred_worker = SimpleNamespace(stop_event=ev)
    assert proc._resolve_stop_event() is ev
    assert proc._should_stop() is False
    ev.set()
    assert proc._should_stop() is True

    proc.pred_worker = SimpleNamespace(is_stopped=lambda: True)
    assert proc._should_stop() is True
    proc.pred_worker = None

    # 2. _discover_annotated_frames does NOT drop frames >= 1 when num_frames == 0.
    discovered = proc._discover_annotated_frames()
    assert sorted(discovered.keys()) == [0, 2, 5, 7]

    # 3. _process_video_frames_impl with num_frames == 0 and explicit end_frame=7
    #    must not clamp end_frame down to 0!
    loaded_frames: list[int] = []

    class _FakeLoader:
        def load_frame(self, idx: int) -> np.ndarray:
            loaded_frames.append(int(idx))
            return np.full((64, 64, 3), 120, dtype=np.uint8)

        def release(self) -> None:
            pass

    class _FakeSegmenter:
        _extractor = None
        last_frame_diagnostics: dict = {}

        def reset_temporal_state(self) -> None:
            pass

        def segment_frame(self, *_args, **_kwargs):
            return {}

    proc.video_loader = _FakeLoader()
    proc.segmenter = _FakeSegmenter()
    proc.skeleton_edges = ()
    proc.last_summary = {}

    proc._process_video_frames_impl(start_frame=0, end_frame=7)
    assert sorted(loaded_frames) == [0, 2, 5, 7]


# ---------------------------------------------------------------------------
# 3. OCR adapters: ocria_nano_onnx.py & ocria_layout_onnx.py
# ---------------------------------------------------------------------------


def test_ocria_recognizer_skips_oob_char_confidence_and_tall_crop_word_boxes() -> None:
    from annolid.core.models.adapters import ocria_nano_onnx as ocria
    from annolid.domain.ocr import OCROptions

    # 1. Out-of-bounds char_idx must NOT append confidence to mean_conf.
    class _OobRecSession:
        def run(self, output_names, inputs):
            x = inputs["x"]
            b, _, _, w = x.shape
            t = max(1, int(w) // 4)
            if output_names == ["ids"]:
                return [np.zeros((b, t), dtype=np.int64)]
            ids = np.zeros((b, t), dtype=np.int64)
            conf = np.zeros((b, t), dtype=np.float32)
            # Token 1 -> 'A' (conf=0.80); Token 99 -> OOB (conf=0.10 must be ignored!)
            ids[0, 1] = 1
            conf[0, 1] = 0.80
            ids[0, 3] = 99
            conf[0, 3] = 0.10
            return [ids, conf]

    rec = ocria._OcriaRecognizer(_OobRecSession(), ["A", "B"])
    out = rec.read([np.full((32, 64, 3), 255, dtype=np.uint8)])
    assert out[0][0] == "A"
    assert out[0][1] == pytest.approx(0.80, abs=1e-5)

    # All-OOB tokens -> empty text and 0.0 confidence.
    class _AllOobRecSession:
        def run(self, output_names, inputs):
            x = inputs["x"]
            b, _, _, w = x.shape
            t = max(1, int(w) // 4)
            if output_names == ["ids"]:
                return [np.zeros((b, t), dtype=np.int64)]
            ids = np.zeros((b, t), dtype=np.int64)
            conf = np.zeros((b, t), dtype=np.float32)
            ids[0, 1] = 99
            conf[0, 1] = 0.99
            return [ids, conf]

    rec_oob = ocria._OcriaRecognizer(_AllOobRecSession(), ["A"])
    out_oob = rec_oob.read([np.full((32, 64, 3), 255, dtype=np.uint8)])
    assert out_oob[0][0] == ""
    assert out_oob[0][1] == 0.0

    # 2. Tall quad rotated 90 deg by _crop_quad must NOT emit horizontal word boxes.
    tall_quad = np.array(
        [[10.0, 10.0], [30.0, 10.0], [30.0, 110.0], [10.0, 110.0]], dtype=np.float32
    )
    wide_quad = np.array(
        [[10.0, 10.0], [210.0, 10.0], [210.0, 40.0], [10.0, 40.0]], dtype=np.float32
    )
    assert ocria._crop_quad_rotated_tall(tall_quad) is True
    assert ocria._crop_quad_rotated_tall(wide_quad) is False

    class _FakeDet:
        def __init__(self, quads):
            self._quads = quads

        def first_pass(self, _img):
            return (list(self._quads), 0.0, [])

        def detect_with_faint_from(self, _img, first):
            return (list(first[0]), [])

        def detect(self, _img):
            return list(self._quads)

    class _FakeRouter:
        def route(self, crops):
            return ([0 for _ in crops], False, 0.0)

    class _TwoWordRec:
        def read(self, crops):
            return [("HELLO WORLD", 0.95, [(0.0, 0.45), (0.55, 1.0)]) for _ in crops]

    img = np.full((160, 240, 3), 240, dtype=np.uint8)
    opts = OCROptions(
        adaptive_small_print=False,
        split_gutters=False,
        auto_orient=False,
        script_rescue=False,
        detect_faint=False,
    )
    rec_2w = _TwoWordRec()
    eng = ocria.OcriaNanoOnnxEngine(
        detector=_FakeDet([tall_quad, wide_quad]),
        router=_FakeRouter(),
        recognizers=[rec_2w, rec_2w, rec_2w, rec_2w],
        options=opts,
    )
    lines = eng._run_image_in(img, is_tile=False)
    assert len(lines) == 2
    assert lines[0].words == ()  # tall rotated crop suppresses horizontal word boxes
    assert len(lines[1].words) == 2  # wide upright crop retains word boxes


def test_ocria_layout_vertical_gap_check_is_symmetric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.core.models.adapters import ocria_layout_onnx as layout_mod
    from annolid.domain.ocr import OCRLine

    # Line A (tall: height=40, y=0..40) and Line B (short: height=10, y=32..42):
    # vgap = max(32 - 40, 0 - 42) = -8.
    # -0.5 * min(40, 10) = -5 (so vgap=-8 is NOT > -5 -> not stacked in EITHER order).
    # Previously, -0.5 * hh[a] was -20 when A came first (stacked=True) vs -5 when B came first!
    line_a = OCRLine(text="Tall", bbox=(0.0, 0.0, 50.0, 40.0), confidence=0.95)
    line_b = OCRLine(text="Short", bbox=(0.0, 32.0, 50.0, 42.0), confidence=0.95)
    node_logits = np.array([[2.0, 0.0], [2.0, 0.0]], dtype=np.float32)

    captured_mats: list[np.ndarray] = []
    captured_groups: list[list[list[int]]] = []
    orig_avg_link = layout_mod._avg_link

    def _spy_avg_link(mat: np.ndarray, thresh: float = 0.0) -> list[list[int]]:
        res = orig_avg_link(mat, thresh)
        if mat.shape == (2, 2):
            captured_mats.append(mat.copy())
            captured_groups.append(res)
        return res

    monkeypatch.setattr(layout_mod, "_avg_link", _spy_avg_link)

    def _pair_logits():
        pl = np.full((4, 2, 2), -2.0, dtype=np.float32)
        pl[1, :, :] = 3.0  # same-row
        pl[2, :, :] = 3.0  # same-col -> forced = 3.0 - 1.5 = +1.5 if stacked!
        pl[3, :, :] = -0.5  # negative cell logit unless forced
        return pl

    tbl_ab = layout_mod._decode_single_grid(
        [line_a, line_b], [0, 1], node_logits, _pair_logits()
    )
    tbl_ba = layout_mod._decode_single_grid(
        [line_b, line_a], [0, 1], node_logits, _pair_logits()
    )
    assert tbl_ab is not None and tbl_ba is not None
    # First _avg_link call in each _decode_single_grid is the cell clustering matrix cell_p.
    cell_p_ab = captured_mats[0]
    cell_p_ba = captured_mats[len(captured_mats) // 2]
    assert np.allclose(cell_p_ab, cell_p_ab.T)
    assert np.allclose(cell_p_ba, cell_p_ba.T)
    assert captured_groups[0] == [[0], [1]]
    assert captured_groups[len(captured_groups) // 2] == [[0], [1]]


# ---------------------------------------------------------------------------
# 4. track_qc.py, pose_filtering.py, identity_governor.py
# ---------------------------------------------------------------------------


def test_track_qc_sparse_span_strided_step_and_area_jump_gating(
    tmp_path: Path,
) -> None:
    from annolid.postprocessing.track_qc import evaluate_track_qc

    # 1. Sparse huge frame span (10,000,000 frames) runs in milliseconds without OOM
    sparse_csv = tmp_path / "sparse.csv"
    sparse_csv.write_text(
        "frame_number,x1,y1,x2,y2,instance_name,class_score,cx,cy\n"
        "0,10,10,30,30,mouse_1,0.95,20,20\n"
        "1,12,10,32,30,mouse_1,0.95,22,20\n"
        "10000000,10,10,50,50,mouse_1,0.95,30,30\n",
        encoding="utf-8",
    )
    t0 = time.perf_counter()
    sparse_rep = evaluate_track_qc(sparse_csv)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    gap_issues = [i for i in sparse_rep.issues if i.code == "missing_instance_gap"]
    assert len(gap_issues) == 1
    assert gap_issues[0].frame_start == 2
    assert gap_issues[0].frame_end == 9_999_999
    assert gap_issues[0].metrics["gap_frames"] == pytest.approx(9_999_998.0)
    # 4x area change across a 9,999,999-frame gap must NOT be flagged as an abrupt area_jump!
    assert not any(i.code == "area_jump" for i in sparse_rep.issues)

    # 2. Strided tracking (step=5) must not falsely flag intermediate frames 1..4, 6..9, ...
    stride_csv = tmp_path / "stride5.csv"
    rows = ["frame_number,x1,y1,x2,y2,instance_name,class_score,cx,cy"]
    for f in range(0, 30, 5):
        rows.append(f"{f},10,10,30,30,mouse_1,0.95,20,20")
        if f != 15:  # mouse_2 missing only on strided frame 15
            rows.append(f"{f},80,10,100,30,mouse_2,0.95,90,20")
    stride_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    stride_rep = evaluate_track_qc(stride_csv, expected_instances=2)
    m1_gaps = [
        i
        for i in stride_rep.issues
        if i.code == "missing_instance_gap" and "mouse_1" in i.instances
    ]
    m2_gaps = [
        i
        for i in stride_rep.issues
        if i.code == "missing_instance_gap" and "mouse_2" in i.instances
    ]
    assert m1_gaps == []
    assert len(m2_gaps) == 1
    assert m2_gaps[0].frame_start == 15
    assert m2_gaps[0].frame_end == 15
    assert m2_gaps[0].metrics["gap_frames"] == pytest.approx(1.0)

    # 3. Single-step 4x area change IS flagged, whereas 4x change across a 20-frame gap is NOT.
    area_csv = tmp_path / "area_gap.csv"
    area_rows = ["frame_number,x1,y1,x2,y2,instance_name,class_score,cx,cy"]
    for f in range(5):
        area_rows.append(f"{f},10,10,30,30,mouse_1,0.95,20,20")  # area=400
    # After 20-frame missing gap (f=25), area is 1600 (4x vs f=4) -> NOT abrupt
    area_rows.append("25,10,10,50,50,mouse_1,0.95,30,30")
    area_rows.append("26,10,10,30,30,mouse_1,0.95,20,20")  # back to median 400
    # At f=27 (dt=1), sudden jump from 400 to 1600 (4x in 1 frame, baseline 4x!) -> abrupt area_jump!
    area_rows.append("27,10,10,50,50,mouse_1,0.95,30,30")
    area_csv.write_text("\n".join(area_rows) + "\n", encoding="utf-8")
    area_rep = evaluate_track_qc(area_csv)
    area_issues = [i for i in area_rep.issues if i.code == "area_jump"]
    assert all(i.anchor_frame != 25 for i in area_issues)
    assert any(i.anchor_frame == 27 for i in area_issues)


def test_pose_filtering_nonuniform_cubic_fallback_and_per_instance_stage1_bones() -> (
    None
):
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.postprocessing.pose_filtering import (
        PoseFilterConfig,
        _interpolate_bounded_gaps,
        filter_pose_dataset,
    )

    # 1. Non-uniform outer spans (f=0, 20, [21 missing], 22, 23) on linear motion x = 10*f:
    #    uniform Catmull-Rom overshoots >220 at f=21; linear fallback returns exact 210.0!
    frame_indices = np.array([0, 20, 21, 22, 23], dtype=np.int64)
    xs = np.array([0.0, 200.0, np.nan, 220.0, 230.0], dtype=np.float64)
    ys = np.array([0.0, 0.0, np.nan, 0.0, 0.0], dtype=np.float64)
    valid = np.array([True, True, False, True, True], dtype=bool)
    ox, _oy, ov, interp = _interpolate_bounded_gaps(
        frame_indices, xs, ys, valid, mode="cubic", max_gap_frames=5
    )
    assert bool(ov[2]) is True and bool(interp[2]) is True
    assert float(ox[2]) == pytest.approx(210.0, abs=1e-6)

    # Uniform outer spans (f=0, 2, [3 missing], 4, 6) on quadratic y = f^2 still use Catmull-Rom.
    fi_u = np.array([0, 2, 3, 4, 6], dtype=np.int64)
    xs_u = np.array([0.0, 4.0, np.nan, 16.0, 36.0], dtype=np.float64)
    ys_u = np.zeros(5, dtype=np.float64)
    val_u = np.array([True, True, False, True, True], dtype=bool)
    ox_u, _, _, _ = _interpolate_bounded_gaps(
        fi_u, xs_u, ys_u, val_u, mode="cubic", max_gap_frames=5
    )
    # Linear would give 10.0; true quadratic is 9.0; uniform Catmull-Rom gives 9.0!
    assert float(ox_u[2]) == pytest.approx(9.0, abs=1e-6)

    # 2. Per-instance median_edge_len after Stage 1 confidence masking + global fallback.
    schema = PoseSchema(
        keypoints=["nose", "tail"],
        edges=[("nose", "tail")],
        instances=["adult", "pup", "brief"],
    )
    frames = []
    for f in range(6):
        insts = [
            # Adult: steady bone length 100px (plus 1 low-conf garbage frame f=5 at 500px)
            PoseInstance(
                instance_name="adult",
                keypoints={
                    "nose": PosePoint(
                        x=0.0, y=0.0, visibility=2, score=0.05 if f == 5 else 0.95
                    ),
                    "tail": PosePoint(
                        x=500.0 if f == 5 else 100.0,
                        y=0.0,
                        visibility=2,
                        score=0.05 if f == 5 else 0.95,
                    ),
                },
            ),
            # Pup: steady bone length 20px (would be 0.2x adult median -> falsely masked if global!)
            PoseInstance(
                instance_name="pup",
                keypoints={
                    "nose": PosePoint(x=0.0, y=50.0, visibility=2, score=0.95),
                    "tail": PosePoint(x=20.0, y=50.0, visibility=2, score=0.95),
                },
            ),
        ]
        # Brief instance appears only in 2 frames (< 3 -> falls back to global Stage-1 median ~60px)
        # with frame 1 having a 400px broken bone (> 2.5 * 60px).
        if f in (0, 1):
            insts.append(
                PoseInstance(
                    instance_name="brief",
                    keypoints={
                        "nose": PosePoint(x=0.0, y=100.0, visibility=2, score=0.95),
                        "tail": PosePoint(
                            x=400.0 if f == 1 else 60.0,
                            y=100.0,
                            visibility=2,
                            score=0.40 if f == 1 else 0.95,
                        ),
                    },
                )
            )
        frames.append(PoseFrame(frame_index=f, video_index=0, instances=insts))

    ds = PoseDataset(frames=frames, keypoints=["nose", "tail"])
    cfg = PoseFilterConfig(
        min_confidence=0.3,
        max_jump_px=None,
        jump_mad_multiplier=None,
        enforce_bone_bounds=True,
        max_edge_stretch_ratio=2.5,
        min_edge_shrink_ratio=0.30,
        interpolate="none",
        method="none",
    )
    filtered, report = filter_pose_dataset(ds, cfg, pose_schema=schema)
    # Pup's 20px bone must remain completely intact across all 6 frames!
    pup_tail_count = sum(
        1
        for fr in filtered.frames
        for inst in fr.instances
        if inst.instance_name == "pup" and "tail" in inst.keypoints
    )
    assert pup_tail_count == 6
    # Brief instance frame 1 broken bone (400px vs global median 60px) IS masked via global fallback!
    brief_f1 = [
        inst for inst in filtered.frames[1].instances if inst.instance_name == "brief"
    ]
    assert len(brief_f1) == 1
    assert "tail" not in brief_f1[0].keypoints
    assert report.masked_bone_outliers >= 1


def test_identity_governor_conflict_audit_respects_contradicting_row_evidence(
    tmp_path: Path,
) -> None:
    from annolid.postprocessing.identity_governor import run_identity_governor

    def _rect(cx: float, cy: float) -> list[list[float]]:
        return [[cx - 5, cy - 5], [cx + 5, cy - 5], [cx + 5, cy + 5], [cx - 5, cy + 5]]

    def _shape(label: str, tid: str, cx: float, cy: float) -> dict:
        return {
            "label": label,
            "instance_label": label,
            "shape_type": "polygon",
            "points": _rect(cx, cy),
            "track_id": tid,
            "tracking_id": tid,
            "group_id": tid,
            "flags": {"instance_label": label, "track_id": tid, "group_id": tid},
        }

    session = tmp_path / "gov_conflict"
    session.mkdir()
    # Frame 0: duplicate track_id="1" with two shapes:
    # - right shape (x=85): observed="beta", evidence="alpha" -> corrected to "alpha"
    # - left shape (x=15): observed="beta", evidence="beta" (contradicts "alpha") -> stays "beta"
    # Plus track_id="2" in the middle (x=50): observed="beta", no rule match -> stays "beta".
    # After repair, track "1" (left shape) AND track "2" BOTH have label "beta" -> real conflict!
    # Meanwhile track "1" (right shape) is the only "alpha" -> NO "alpha" conflict!
    (session / "session_000000000.json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "shapes": [
                    _shape("beta", "1", 85.0, 50.0),
                    _shape("beta", "1", 15.0, 50.0),
                    _shape("beta", "2", 50.0, 50.0),
                ],
                "imagePath": "",
            }
        ),
        encoding="utf-8",
    )
    policy = {
        "rules": [
            {
                "name": "right_is_alpha",
                "assign_label": "alpha",
                "conditions": [{"metric": "x", "op": "gte", "value": 70.0}],
            },
            {
                "name": "left_is_beta",
                "assign_label": "beta",
                "conditions": [{"metric": "x", "op": "lte", "value": 30.0}],
            },
        ],
    }
    res = run_identity_governor(session, policy, apply_changes=False)
    report_payload = json.loads(res.report_path.read_text(encoding="utf-8"))
    events = report_payload["quality_events"]
    assert any(
        ev["issue"] == "post_repair_duplicate_label"
        and ev["label"] == "beta"
        and ev["track_ids"] == ["1", "2"]
        for ev in events
    )


# ---------------------------------------------------------------------------
# 5. safe_torch_load.py
# ---------------------------------------------------------------------------


def test_safe_torch_load_rejects_obj_opcode_and_streams_legacy_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.utils.safe_torch_load import (
        _allowed_reduce_global_names,
        _inspect_pickle_bytes_for_inert_classes,
        safe_torch_load,
    )

    # 1. Protocol-1 OBJ opcode payload: MARK, GLOBAL builtins.dict, OBJ, STOP
    obj_pickle = b"(cbuiltins\ndict\no."
    with pytest.raises(pickle.UnpicklingError, match="OBJ"):
        _inspect_pickle_bytes_for_inert_classes(
            obj_pickle, _allowed_reduce_global_names()
        )
    obj_path = tmp_path / "obj_exploit.pt"
    obj_path.write_bytes(obj_pickle)
    with pytest.raises(pickle.UnpicklingError, match="OBJ"):
        safe_torch_load(obj_path, trust_checkpoint=True)

    # 2. Legacy non-zip PyTorch checkpoint streams pickle headers without .read_bytes()
    legacy_path = tmp_path / "legacy_nonzip.pt"
    torch.save(
        {"weights": torch.arange(16, dtype=torch.float32), "cfg": _Wave3InertConfig()},
        legacy_path,
        _use_new_zipfile_serialization=False,
    )

    def _forbid_read_bytes(self: Path) -> bytes:
        raise AssertionError("read_bytes() must not be called on non-zip checkpoints")

    monkeypatch.setattr(Path, "read_bytes", _forbid_read_bytes)
    loaded = safe_torch_load(legacy_path, trust_checkpoint=True)
    assert isinstance(loaded["cfg"], _Wave3InertConfig)
    assert loaded["cfg"].tag == "wave3"
    assert torch.equal(loaded["weights"], torch.arange(16, dtype=torch.float32))


def test_safe_torch_load_legacy_nonzip_fallback_under_strict_torch_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.utils.safe_torch_load import safe_torch_load

    legacy_path = tmp_path / "legacy_nonzip_211.pt"
    expected_payload = {
        "weights": torch.arange(16, dtype=torch.float32).reshape(4, 4),
        "ids": torch.tensor([1, -2, 3], dtype=torch.int64),
        "view": torch.arange(10, dtype=torch.float32)[2:7],
        "empty": torch.empty(0, dtype=torch.float32),
        "cfg": _Wave3InertConfig(),
    }
    torch.save(
        expected_payload,
        legacy_path,
        _use_new_zipfile_serialization=False,
    )

    tensors_only_path = tmp_path / "legacy_tensors_only.pt"
    torch.save(
        {"t": torch.tensor([1.25, -3.5], dtype=torch.float32)},
        tensors_only_path,
        _use_new_zipfile_serialization=False,
    )

    def _reject_nonzip_like_pytorch_211(*_args, **_kwargs):
        raise pickle.UnpicklingError(
            "Cannot use ``weights_only=True`` with a checkpoint that is not in "
            "the zipfile format, such as one saved before PyTorch 1.6 or with "
            "``_use_new_zipfile_serialization=False``."
        )

    def _forbid_read_bytes(self: Path) -> bytes:
        raise AssertionError("read_bytes() must not be called on non-zip checkpoints")

    monkeypatch.setattr(torch, "load", _reject_nonzip_like_pytorch_211)
    monkeypatch.setattr(Path, "read_bytes", _forbid_read_bytes)

    # 1. trust_checkpoint=True loads inert metadata + tensors strictly via weights-only unpickler
    loaded = safe_torch_load(legacy_path, trust_checkpoint=True)
    assert isinstance(loaded["cfg"], _Wave3InertConfig)
    assert loaded["cfg"].tag == "wave3"
    assert torch.equal(loaded["weights"], expected_payload["weights"])
    assert torch.equal(loaded["ids"], expected_payload["ids"])
    assert torch.equal(loaded["view"], expected_payload["view"])
    assert torch.equal(loaded["empty"], expected_payload["empty"])

    # 2. trust_checkpoint=False still enforces allowlist (rejects unapproved class, allows pure tensors)
    with pytest.raises(pickle.UnpicklingError):
        safe_torch_load(legacy_path, trust_checkpoint=False)
    loaded_tensors = safe_torch_load(tensors_only_path, trust_checkpoint=False)
    assert torch.equal(
        loaded_tensors["t"], torch.tensor([1.25, -3.5], dtype=torch.float32)
    )
    for map_loc in (
        torch.device("cpu"),
        {"cpu": "cpu", "cuda:0": "cpu"},
        lambda storage, _loc: storage,
    ):
        mapped = safe_torch_load(
            tensors_only_path, map_location=map_loc, trust_checkpoint=False
        )
        assert torch.equal(mapped["t"], torch.tensor([1.25, -3.5], dtype=torch.float32))

    # 3. Malicious legacy payload with os.system REDUCE is blocked even under fallback
    evil_path = tmp_path / "evil_legacy.pt"
    magic_bytes = pickle.dumps(torch.serialization.MAGIC_NUMBER, protocol=2)
    proto_bytes = pickle.dumps(torch.serialization.PROTOCOL_VERSION, protocol=2)
    sys_bytes = pickle.dumps(
        {"protocol_version": 1001, "little_endian": True}, protocol=2
    )

    class _EvilReduce:
        def __reduce__(self):
            return (os.system, ("echo SHOULD_NOT_RUN",))

    evil_path.write_bytes(
        magic_bytes
        + proto_bytes
        + sys_bytes
        + pickle.dumps(_EvilReduce(), protocol=2)
        + pickle.dumps([], protocol=2)
    )
    with pytest.raises(pickle.UnpicklingError):
        safe_torch_load(evil_path, trust_checkpoint=True)
    with pytest.raises(pickle.UnpicklingError):
        safe_torch_load(evil_path, trust_checkpoint=False)


# ---------------------------------------------------------------------------
# 6. audio.py & audio_analysis.py
# ---------------------------------------------------------------------------


def test_audio_antialiasing_short_multichannel_atomic_fsync_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.media import audio as core_audio
    from annolid.core.media.audio import (
        AudioBuffer,
        AudioTrackMixSpec,
        _resample_linear_float32,
        _to_mono_float32,
        mix_synchronized_audio_buffers,
        write_audio_file_atomic,
    )

    # 1. Anti-aliasing when downsampling 48 kHz -> 16 kHz (new Nyquist = 8 kHz):
    #    15 kHz tone would alias to 1 kHz without anti-aliasing; 2 kHz tone must survive.
    sr_in = 48_000
    sr_out = 16_000
    t = np.arange(sr_in, dtype=np.float64) / sr_in
    sig = (
        0.5 * np.sin(2.0 * np.pi * 2000.0 * t) + 0.5 * np.sin(2.0 * np.pi * 15000.0 * t)
    ).astype(np.float32)

    down = _resample_linear_float32(sig, sr_out)
    freqs = np.fft.rfftfreq(down.size, d=1.0 / sr_out)
    mag = np.abs(np.fft.rfft(down * np.hanning(down.size)))
    e_2khz = float(np.max(mag[(freqs >= 1900) & (freqs <= 2100)]))
    e_1khz_alias = float(np.max(mag[(freqs >= 900) & (freqs <= 1100)]))
    assert e_2khz > 50.0 * e_1khz_alias

    # Same anti-aliasing holds via mix_synchronized_audio_buffers downsampling.
    buf = AudioBuffer(audio_data=sig, sample_rate=sr_in, fps=30.0)
    mixed, out_sr = mix_synchronized_audio_buffers(
        [AudioTrackMixSpec(buffer=buf)],
        target_sample_rate=sr_out,
    )
    assert out_sr == sr_out
    mag_mix = np.abs(np.fft.rfft(mixed * np.hanning(mixed.size)))
    freqs_mix = np.fft.rfftfreq(mixed.size, d=1.0 / out_sr)
    assert float(np.max(mag_mix[(freqs_mix >= 1900) & (freqs_mix <= 2100)])) > (
        50.0 * float(np.max(mag_mix[(freqs_mix >= 900) & (freqs_mix <= 1100)]))
    )

    # 2. Short multi-channel (2, 4) clip with known channels=4 is NOT transposed to len 4!
    short_mc = np.array(
        [[0.2, 0.4, 0.6, 0.8], [-0.2, -0.4, -0.6, -0.8]], dtype=np.float32
    )
    mono = _to_mono_float32(short_mc, channels=4)
    assert mono.shape == (2,)
    assert mono.tolist() == pytest.approx([0.5, -0.5], abs=1e-6)

    # Native WAV reader with 2 samples x 4 channels returns 2 mono samples & channels=4.
    wav_4ch = tmp_path / "short_4ch.wav"
    pcm = np.clip(np.round(short_mc * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(wav_4ch), "wb") as wf:
        wf.setnchannels(4)
        wf.setsampwidth(2)
        wf.setframerate(16_000)
        wf.writeframes(pcm.tobytes())
    decoded = core_audio._load_audio_wav_native(str(wav_4ch))
    assert decoded is not None
    w_mono, w_sr, w_ch = decoded
    assert w_sr == 16_000 and w_ch == 4 and w_mono.shape == (2,)
    assert w_mono.tolist() == pytest.approx([0.5, -0.5], abs=1e-3)

    # 3. write_audio_file_atomic fsyncs and preserves existing file permissions.
    out_wav = tmp_path / "perm_test.wav"
    out_wav.write_bytes(b"old")
    os.chmod(out_wav, 0o640)
    fsync_calls = {"count": 0}
    orig_fsync = os.fsync

    def _counting_fsync(fd: int) -> None:
        fsync_calls["count"] += 1
        orig_fsync(fd)

    monkeypatch.setattr(os, "fsync", _counting_fsync)
    write_audio_file_atomic(out_wav, np.zeros(100, dtype=np.float32), 16_000)
    assert fsync_calls["count"] >= 1
    assert stat.S_IMODE(out_wav.stat().st_mode) == 0o640

    # 4. Librosa path preserves native sample rate & channels, and falls back on empty data.
    orig_import = builtins.__import__
    fake_mp3 = tmp_path / "clip.mp3"
    fake_mp3.write_bytes(b"fake")

    librosa_state: dict[str, object] = {}

    def _fake_librosa_load(path, *, sr=None, mono=True):
        librosa_state["sr_arg"] = sr
        librosa_state["mono_arg"] = mono
        # Stereo (2, 480) at native 48 kHz
        return np.full((2, 480), 0.25, dtype=np.float32), 48_000

    fake_librosa = SimpleNamespace(load=_fake_librosa_load)
    monkeypatch.setitem(sys.modules, "librosa", fake_librosa)

    def _block_sf(name, *args, **kwargs):
        if name == "soundfile":
            raise ImportError("no soundfile")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_sf)
    buf_lib = AudioBuffer.from_file(str(fake_mp3), sample_rate=16_000)
    assert librosa_state["sr_arg"] is None
    assert librosa_state["mono_arg"] is False
    assert buf_lib.sample_rate == 16_000
    assert buf_lib.native_sample_rate == 48_000
    assert buf_lib.num_channels == 2
    assert buf_lib.audio_data.shape == (160,)

    # Empty librosa output must fall through to ffmpeg (which probes metadata even with sample_rate!).
    monkeypatch.setitem(
        sys.modules,
        "librosa",
        SimpleNamespace(load=lambda _p, **_kw: (np.empty(0, dtype=np.float32), 48_000)),
    )
    probed = {"called": 0}

    def _fake_probe(_p):
        probed["called"] += 1
        return 96_000, 4

    monkeypatch.setattr(core_audio, "_probe_audio_stream_metadata", _fake_probe)
    monkeypatch.setattr(
        core_audio,
        "_load_audio_ffmpeg",
        lambda _p, *, sample_rate, channels=1: (
            np.ones(200, dtype=np.float32),
            sample_rate,
        ),
    )
    buf_ff = AudioBuffer.from_file(str(fake_mp3), sample_rate=16_000)
    assert probed["called"] == 1
    assert buf_ff.sample_rate == 16_000
    assert buf_ff.native_sample_rate == 96_000
    assert buf_ff.num_channels == 4


def test_audio_analysis_bandpass_boundaries_unclipped_dbfs_and_sr_guard(
    tmp_path: Path,
) -> None:
    from annolid.core.media.audio import AudioBuffer
    from annolid.services.audio_analysis import (
        AudioSegmentAnnotation,
        bandpass_filter_fft,
        compute_acoustic_metrics,
        export_segment_clips,
    )

    # 1. Overlap-add path (>524,288 samples) preserves boundary samples (not attenuated to 0)
    #    Choose n = 550_009 so 550_008 is a multiple of 12 samples (4 kHz period at 48 kHz),
    #    putting a cosine peak (+0.5) at both index 0 and index n - 1.
    sr = 48_000
    n = 550_009
    t = np.arange(n, dtype=np.float64) / sr
    tone = (0.5 * np.cos(2.0 * np.pi * 4000.0 * t)).astype(np.float32)
    filtered = bandpass_filter_fft(tone, sr, low_hz=2000.0, high_hz=6000.0)
    assert filtered.shape == (n,)
    assert abs(float(filtered[0]) - 0.5) < 0.01
    assert abs(float(filtered[-1]) - 0.5) < 0.01

    # 2. Unclipped float audio > 1.0 preserves true positive dBFS and crest_factor_db
    loud_t = np.arange(sr, dtype=np.float64) / sr
    loud = (2.0 * np.sin(2.0 * np.pi * 440.0 * loud_t)).astype(np.float32)
    metrics = compute_acoustic_metrics(loud, sr)
    assert metrics is not None
    assert metrics.peak_dbfs == pytest.approx(20.0 * math.log10(2.0), abs=0.1)
    assert metrics.rms_dbfs == pytest.approx(
        20.0 * math.log10(2.0 / math.sqrt(2.0)), abs=0.1
    )
    assert metrics.crest_factor_db == pytest.approx(
        20.0 * math.log10(math.sqrt(2.0)), abs=0.1
    )

    abuf = AudioBuffer(audio_data=loud, sample_rate=sr, fps=30.0)
    assert abuf.peak_dbfs() == pytest.approx(20.0 * math.log10(2.0), abs=0.1)
    assert abuf.rms_dbfs() == pytest.approx(
        20.0 * math.log10(2.0 / math.sqrt(2.0)), abs=0.1
    )

    # 3. export_segment_clips guards sr <= 0
    with pytest.raises(ValueError, match="sample rate"):
        export_segment_clips(
            loud,
            0,
            [AudioSegmentAnnotation(start_s=0.0, end_s=0.5)],
            tmp_path / "clips",
        )


# ---------------------------------------------------------------------------
# 7. video_dataset.py & mabe2022.py
# ---------------------------------------------------------------------------


def test_video_frame_dataset_guards_rewinds_cpu_default_context_and_save_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.datasets.video_dataset import VideoFrameDataset

    vid_path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (16, 12)
    )
    assert writer.isOpened()
    try:
        for i in range(4):
            writer.write(np.full((12, 16, 3), i * 50, dtype=np.uint8))
    finally:
        writer.release()

    with VideoFrameDataset(str(vid_path)) as ds:
        # First pass yields 3 consecutive pairs
        first_pass = list(ds)
        assert len(first_pass) == 3
        # Second pass rewinds cleanly and yields the exact same 3 pairs
        second_pass = list(ds)
        assert len(second_pass) == 3
        # transform_frame runs on CPU by default without .cuda()
        frames_t, stacked = ds.transform_frame(
            [first_pass[0][0], first_pass[0][1]],
            transform=lambda x: x * 2.0,
        )
        assert len(frames_t) == 2
        assert frames_t[0].device.type == "cpu"
        assert stacked.device.type == "cpu"

    # Guard not ret or frame is None inside __iter__
    class _BrokenCap:
        def __init__(self):
            self.calls = 0
            self.released = False

        def isOpened(self):
            return True

        def set(self, *_a):
            self.calls = 0

        def get(self, prop):
            return 5 if prop == cv2.CAP_PROP_FRAME_COUNT else 0

        def read(self):
            self.calls += 1
            if self.calls == 1:
                return True, np.zeros((4, 4, 3), dtype=np.uint8)
            return False, None

        def release(self):
            self.released = True

    ds_broken = object.__new__(VideoFrameDataset)
    ds_broken.cap = _BrokenCap()
    ds_broken.transform = None
    assert list(ds_broken) == []

    # save() always releases VideoWriter in finally even on write error
    released_writers = {"count": 0}

    class _FakeWriter:
        def write(self, _frame):
            raise RuntimeError("disk full")

        def release(self):
            released_writers["count"] += 1

    monkeypatch.setattr(cv2, "VideoWriter", lambda *_a, **_kw: _FakeWriter())
    with pytest.raises(RuntimeError, match="disk full"):
        ds_broken.save(
            str(tmp_path / "out.mp4"),
            10.0,
            16,
            12,
            frames=[np.zeros((12, 16, 3), dtype=np.uint8)],
        )
    assert released_writers["count"] == 1


def test_mabe2022_releases_captures_converts_rgb_to_bgr_and_loops_all_sequences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.datasets import mabe2022

    # 1. MabeVideoDataset.__getitem__ always releases cv2.VideoCapture in finally
    vid_dir = tmp_path / "vids"
    vid_dir.mkdir()
    (vid_dir / "seq_a.avi").write_bytes(b"placeholder")
    cap_state = {"released": 0}

    class _FakeCap:
        def isOpened(self):
            return True

        def set(self, *_a):
            pass

        def read(self):
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

        def release(self):
            cap_state["released"] += 1

    monkeypatch.setattr(cv2, "VideoCapture", lambda _p: _FakeCap())
    ds = mabe2022.MabeVideoDataset(
        str(vid_dir),
        {"seq_a": [0, 1]},
        frame_skip=0,
        num_frames_per_clip=2,
        image_size=(8, 8),
    )
    item = ds[0]
    assert item.shape == (2, 3, 8, 8)
    assert cap_state["released"] == 1

    # Even if transform raises, cap.release() still executes
    ds.transform = lambda _f: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        _ = ds[0]
    assert cap_state["released"] == 2

    # 2. points_to_labelme converts RGB->BGR before cv2.imwrite and releases CV2Video
    vfs_state = {"released": 0}

    class _FakeCV2Video:
        def __init__(self, _path):
            pass

        def get_width(self):
            return 16

        def get_height(self):
            return 16

        def total_frames(self):
            return 1

        def load_frame(self, _idx):
            # Pure RED in RGB = (255, 0, 0)
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            rgb[:, :, 0] = 255
            return rgb

        def release(self):
            vfs_state["released"] += 1

    monkeypatch.setattr(mabe2022, "CV2Video", _FakeCV2Video)
    monkeypatch.setattr(mabe2022, "keypoints_to_shapes", lambda _pose: [])
    monkeypatch.setattr(mabe2022, "save_labels", lambda *_a, **_kw: None)

    angles = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    ring = np.stack(
        [100.0 + 40.0 * np.cos(angles), 100.0 + 40.0 * np.sin(angles)], axis=1
    ).astype(np.float32)
    user_train = {
        "vocabulary": ["chase", "lights"],
        "sequences": {
            "seq1": {
                "keypoints": ring[None, None, :, :],
                "annotations": np.array([[1], [0]], dtype=np.int32),
            }
        },
    }
    dest = tmp_path / "out_lm"
    mabe2022.points_to_labelme("fake.avi", "seq1", user_train, dest_dir=str(dest))
    assert vfs_state["released"] == 1
    saved_png = dest / "seq1_0.png"
    assert saved_png.exists()
    bgr_loaded = cv2.imread(str(saved_png))
    assert bgr_loaded is not None
    # Pure red saved as BGR has B=0, G=0, R=255 (NOT swapped to blue!)
    assert bgr_loaded[0, 0].tolist() == [0, 0, 255]

    # 3. main() iterates and processes ALL sequences, not just the last one
    for seq_name in ("s1", "s2", "s3"):
        (vid_dir / f"{seq_name}.avi").write_bytes(b"v")
    converted_seqs: list[str] = []
    monkeypatch.setattr(
        mabe2022,
        "load_user_train",
        lambda _p: {"sequences": {"s1": {}, "s2": {}, "s3": {}}},
    )
    monkeypatch.setattr(
        mabe2022,
        "points_to_labelme",
        lambda _vf, seq, _ut, _dd: converted_seqs.append(seq),
    )
    mabe2022.main("train.npy", str(vid_dir), str(tmp_path / "all_out"))
    assert converted_seqs == ["s1", "s2", "s3"]
