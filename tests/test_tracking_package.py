"""Comprehensive offline regression tests for the ``annolid.tracking`` refactor."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from annolid.tracking.annotation_adapter import AnnotationAdapter
from annolid.tracking.bidirectional_cutie import (
    _build_index_mask_with_metadata,
    _index_mask_to_labelme_payload,
    _load_seed_payload,
    _read_video_segment_inclusive,
    run_bidirectional_vos_segment,
)
from annolid.tracking.configuration import CutieDinoTrackerConfig
from annolid.tracking.cutie_mask_manager import CutieMaskManager, MaskResult
from annolid.tracking.dino_keypoint_geometry import (
    handle_rejected_track_update,
    refine_keypoint_xy,
    refine_keypoint_xy_from_connected_peak,
    resolve_track_motion_and_prior,
    skeletal_stretch_ratio,
)
from annolid.tracking.dino_keypoint_scoring import (
    collect_appearance_codebook,
    evaluate_track_visibility_gates,
    preselect_region_candidates,
    resolve_assignments_greedy,
    support_scores_batch,
    update_accepted_track_state,
)
from annolid.tracking.dino_keypoint_tracker import (
    DinoKeypointTracker,
    _MAX_SVD_BASIS_CACHE_ENTRIES,
    _pil_to_gray,
)
from annolid.tracking.dino_keypoint_types import (
    BodyPrior,
    Candidate,
    FrameMotionEstimate,
    KeypointTrack,
    MotionPrior,
    PixelFlowEstimate,
    PixelRefineOptions,
    RefineRegion,
    SupportProbe,
)
from annolid.tracking.dino_kpseg_annotations import DinoKPSEGAnnotationParser
from annolid.tracking.dino_kpseg_tracker import DinoKPSEGVideoProcessor
from annolid.tracking.dino_mask_roi import (
    compute_active_mask_relations,
    compute_mask_descriptor,
    determine_roi,
    snap_point_to_mask,
)
from annolid.tracking.dino_motion_flow import (
    _run_lk_pixel_flow,
    compute_procrustes_angle,
    estimate_frame_motion,
    motion_prior_penalty,
    predict_constellation_xy,
    should_accept_jump,
)
from annolid.tracking.domain import (
    InstanceRegistry,
    InstanceState,
    KeypointState,
    MaskResult as DomainMaskResult,
    normalize_group_id,
)
from annolid.tracking.gaussian_region import (
    extract_gaussian_pixel_template,
    match_gaussian_pixel_template_oriented,
    pixel_to_continuous_patch,
    refine_patch_region_gaussian,
)
from annolid.tracking.identity_continuity import detect_centroid_assignment_ambiguity
from annolid.tracking.kpseg_smoothing import KeypointSmoother
from annolid.tracking.overlap_assignment import (
    OverlappingPointCandidate,
    _enumerate_injective_assignments,
    containing_instances_for_point,
    resolve_overlapping_point_instances,
)
from annolid.tracking.video_seed_utils import (
    apply_fallback_masks_to_registry,
    find_latest_tracked_frame_before,
    safe_load_frame,
    snapshot_cutie_masks,
)
from annolid.postprocessing.bidirectional_verification import (
    BidirectionalVerificationError,
)
from annolid.utils.annotation_store import AnnotationStore


# ---------------------------------------------------------------------------
# 1. Lean-install & layer-boundary import isolation
# ---------------------------------------------------------------------------


def test_tracking_lean_modules_import_without_torch_scipy_pandas_or_qt() -> None:
    """Every module in ``annolid/tracking`` must import cleanly without optional ML/SciPy/GUI stacks."""
    script = """
import importlib, pathlib, sys
import numpy as np

BLOCKED = ("torch", "scipy", "pandas", "qtpy", "PySide6", "PyQt5", "PyQt6", "annolid.gui")

class _Blocker:
    def find_spec(self, fullname, path, target=None):
        for prefix in BLOCKED:
            if fullname == prefix or fullname.startswith(prefix + "."):
                raise ModuleNotFoundError(f"Blocked optional import: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())

pkg_dir = pathlib.Path("annolid/tracking")
modules = ["annolid.tracking"] + [
    f"annolid.tracking.{p.stem}"
    for p in sorted(pkg_dir.glob("*.py"))
    if p.stem != "__init__"
]
assert len(modules) == 23, f"Unexpected tracking module count: {len(modules)}"
for mod in modules:
    importlib.import_module(mod)

# Verify pure-NumPy gaussian_region helpers execute without torch.
from annolid.tracking.gaussian_region import (
    pixel_to_continuous_patch,
    refine_patch_region_gaussian,
)
rc = pixel_to_continuous_patch(
    12.0, 12.0, roi_offset=(0.0, 0.0), roi_size=(32, 32),
    scale_x=1.0, scale_y=1.0, patch_size=8.0, grid_hw=(4, 4),
)
assert rc == (1.0, 1.0)
rx, ry, conf = refine_patch_region_gaussian(
    np.ones((3, 3), dtype=np.float32),
    center_rc=(1, 1), r_min=0, c_min=0, valid_mask=None,
    radius=1, sigma=1.0, temperature=0.3,
    patch_centers_x=np.array([4.0, 12.0, 20.0]),
    patch_centers_y=np.array([4.0, 12.0, 20.0]),
    fallback_xy=(12.0, 12.0),
)
assert abs(rx - 12.0) < 1e-5 and abs(ry - 12.0) < 1e-5 and conf > 0.0
print("OK", len(modules))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean import failed:\n{proc.stderr}\n{proc.stdout}"
    assert "OK 23" in proc.stdout
    assert MaskResult is DomainMaskResult


# ---------------------------------------------------------------------------
# 2. Domain, configuration, adapter & seed utils
# ---------------------------------------------------------------------------


def test_normalize_group_id_and_instance_registry_invariants() -> None:
    assert normalize_group_id(None) is None
    assert normalize_group_id(True) is None
    assert normalize_group_id(False) is None
    assert normalize_group_id(1.5) is None
    assert normalize_group_id(float("nan")) is None
    assert normalize_group_id("²") is None
    assert normalize_group_id(3.0) == 3
    assert normalize_group_id(" 42 ") == 42
    assert normalize_group_id("-7") == -7

    kp = KeypointState(key="k1", instance_label="m0", label="nose", x=5.0, y=6.0)
    inst0 = InstanceState(label="m0", keypoints={"k1": kp})
    inst_empty_mask = InstanceState(
        label="m1", mask_bitmap=np.zeros((4, 4), dtype=bool), polygon=[]
    )
    reg = InstanceRegistry(instances={"m0": inst0, "m1": inst_empty_mask})
    assert reg.get_keypoint("k1") is kp
    assert reg.instances_with_masks() == []

    # Re-registering k1 onto m1 must detach it from m0.
    moved = KeypointState(key="k1", instance_label="m1", label="nose", x=8.0, y=9.0)
    reg.register_keypoint(moved)
    assert "k1" not in reg.instances["m0"].keypoints
    assert reg.get_keypoint("k1") is moved

    # apply_tracker_results ignores malformed / non-finite records cleanly.
    reg.apply_tracker_results(
        [
            {"id": None, "x": 1.0, "y": 1.0},
            {"x": 2.0, "y": 2.0},
            {
                "id": "k1",
                "x": float("nan"),
                "y": float("inf"),
                "velocity": (float("nan"), 1.0),
                "confidence": float("nan"),
                "misses": 2,
                "visible": False,
            },
        ],
        frame_number=10,
    )
    assert moved.x == pytest.approx(8.0)
    assert moved.y == pytest.approx(9.0)
    assert moved.velocity_x == pytest.approx(0.0)
    assert moved.velocity_y == pytest.approx(0.0)
    assert moved.misses == 2

    reg.apply_tracker_results(
        [{"id": "k1", "x": 10.0, "y": 11.0, "velocity": (2.5, -1.5), "misses": 0}],
        frame_number=11,
    )
    assert moved.velocity_x == pytest.approx(2.5)
    assert moved.velocity_y == pytest.approx(-1.5)


def test_configuration_preset_overrides_and_clamping() -> None:
    cfg = CutieDinoTrackerConfig.from_preset(
        "rodent_30fps_occlusions",
        mask_enforce_search_radius=27,
        motion_search_gain=3.25,
        reject_suspicious_mask_jumps=True,
    )
    assert cfg.mask_enforce_search_radius == 27
    assert cfg.mask_enforce_snap_radius == 27
    assert cfg.motion_search_gain == pytest.approx(3.25)
    assert cfg.motion_search_flow_gain == pytest.approx(3.25)
    assert cfg.reject_suspicious_mask_jumps is True

    bad = CutieDinoTrackerConfig(
        cutie_mem_every=0,
        cutie_max_mem_frames=-5,
        kpseg_one_euro_beta=-2.0,
        motion_search_min_radius=8,
        motion_search_max_radius=3,
        kpseg_min_score=float("nan"),
    )
    assert bad.cutie_mem_every >= 1
    assert bad.cutie_max_mem_frames >= 1
    assert bad.kpseg_one_euro_beta == 0.0
    assert bad.motion_search_max_radius >= bad.motion_search_min_radius
    assert math.isfinite(bad.kpseg_min_score)


def test_annotation_adapter_null_shapes_nan_coords_and_motion_roundtrip(
    tmp_path: Path,
) -> None:
    adapter = AnnotationAdapter(image_height=32, image_width=32, persist_json=True)
    # Degenerate / non-finite polygons always return a bool bitmap without crashing.
    m_empty = adapter.mask_bitmap_from_polygon([(1.0, 2.0), (float("nan"), 3.0)])
    assert m_empty.dtype == np.bool_
    assert not np.any(m_empty)

    # Null shapes / malformed entries / duplicate instance_label polygons.
    bad_json = tmp_path / "null_shapes.json"
    bad_json.write_text(json.dumps({"shapes": None}), encoding="utf-8")
    reg_empty = adapter.read_annotation(bad_json)
    assert len(reg_empty.instances) == 0

    dup_json = tmp_path / "dup_polys.json"
    dup_json.write_text(
        json.dumps(
            {
                "shapes": [
                    "not-a-dict",
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "flags": {"instance_label": "mouse"},
                        "points": [
                            [2, 2],
                            [10, 2],
                            [float("nan"), 5],
                            [10, 10],
                            [2, 10],
                        ],
                    },
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "flags": {"instance_label": "mouse"},
                        "points": [[16, 16], [24, 16], [24, 24], [16, 24]],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    reg_dup = adapter.read_annotation(dup_json)
    assert len(reg_dup.instances) == 2

    # Velocity & misses survive write -> read round-trip.
    out_dir = tmp_path / "clip"
    out_dir.mkdir()
    reg_rt = InstanceRegistry()
    reg_rt.ensure_instance("mouse").set_mask(
        bitmap=None, polygon=[(2.0, 2.0), (14.0, 2.0), (14.0, 14.0), (2.0, 14.0)]
    )
    reg_rt.register_keypoint(
        KeypointState(
            key="mousenose",
            instance_label="mouse",
            label="nose",
            x=6.0,
            y=7.0,
            velocity_x=1.5,
            velocity_y=-0.5,
            misses=3,
        )
    )
    written = adapter.write_annotation(
        frame_number=5, registry=reg_rt, output_dir=out_dir
    )
    loaded = adapter.read_annotation(written)
    kp = loaded.get_keypoint("mousenose")
    assert kp is not None
    assert kp.velocity_x == pytest.approx(1.5)
    assert kp.velocity_y == pytest.approx(-0.5)
    assert kp.misses == 3


def test_video_seed_utils_write_session_and_fallback_helpers(tmp_path: Path) -> None:
    folder = tmp_path / "vid"
    folder.mkdir()
    # Zero-byte JSON must be ignored by find_latest_tracked_frame_before.
    (folder / "vid_000000004.json").write_bytes(b"")

    with AnnotationStore.write_session(folder):
        store = AnnotationStore.for_frame_path(folder / "vid_000000003.json")
        store.append_frame(
            {
                "frame": 3,
                "shapes": [
                    {"label": "m0", "shape_type": "polygon", "points": [[0, 0]]}
                ],
                "imagePath": "vid_000000003.png",
                "imageHeight": 16,
                "imageWidth": 16,
            }
        )
        found = find_latest_tracked_frame_before(folder, target_frame=5, min_frame=0)
        assert found is not None
        assert found[0] == 3

    class _KeyErrLoader:
        def load_frame(self, _idx: int):
            raise KeyError("missing")

    assert safe_load_frame(_KeyErrLoader(), 99) is None

    # snapshot_cutie_masks reads _last_results and apply_fallback_masks preserves manual polygons.
    mm = types.SimpleNamespace(
        _last_results={
            "m0": MaskResult("m0", np.ones((8, 8), dtype=bool), [(0.0, 0.0)]),
            "m1": MaskResult("m1", np.ones((8, 8), dtype=bool), [(1.0, 1.0)]),
        }
    )
    snap = snapshot_cutie_masks(mm)
    assert set(snap) == {"m0", "m1"}
    reg = InstanceRegistry()
    reg.ensure_instance("m0").set_mask(
        bitmap=None, polygon=[(2.0, 2.0), (5.0, 2.0), (5.0, 5.0)]
    )
    reg.ensure_instance("m1")
    apply_fallback_masks_to_registry(reg, snap)
    assert reg.instances["m0"].mask_bitmap is None  # manual polygon preserved
    assert reg.instances["m1"].mask_bitmap is not None


# ---------------------------------------------------------------------------
# 3. CutieMaskManager & bidirectional Cutie
# ---------------------------------------------------------------------------


def test_cutie_mask_manager_oom_cpu_guard_shape_and_polygon_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = AnnotationAdapter(image_height=10, image_width=12)
    errors: list[Exception] = []
    cfg = CutieDinoTrackerConfig(
        use_cutie_tracking=True,
        cutie_device="cpu",
        error_hook=errors.append,
    )
    mgr = CutieMaskManager(tmp_path / "v.mp4", adapter, cfg, results_folder=tmp_path)
    assert mgr._resolve_results_folder() == str(tmp_path)

    # Already targeting CPU: OOM must NOT attempt recursive CPU fallback.
    assert mgr._reinitialize_cpu_core_on_oom(RuntimeError("CPU out of memory")) is False

    # Degenerate 1-pixel mask must yield empty polygon (not <3 vertices).
    one_px = np.zeros((10, 12), dtype=bool)
    one_px[5, 6] = True
    assert mgr._mask_to_polygon(one_px) == []

    # Mismatched mask shape in registry is skipped without crashing.
    reg = InstanceRegistry()
    reg.ensure_instance("bad").set_mask(
        bitmap=np.ones((4, 4), dtype=bool), polygon=None
    )
    assert mgr._build_initial_mask(reg) == {}

    # Thin 1-pixel-wide previous bbox still allows full-frame artifact sanitization.
    prev_thin = np.zeros((10, 12), dtype=bool)
    prev_thin[2:6, 4] = True
    mgr._last_results = {"thin": MaskResult("thin", prev_thin, [])}
    mgr._last_bboxes = {"thin": (4, 2, 5, 6)}
    full_mask = np.ones((10, 12), dtype=bool)
    # Single component covers everything -> sanitized returns unchanged (not crashing).
    cleaned, _ = mgr._sanitize_full_frame_artifact("thin", full_mask)
    assert cleaned.shape == (10, 12)

    # OOM fallback failure during prime routes cleanly to _handle_failure (no uncaught crash).
    cfg_mps = CutieDinoTrackerConfig(
        use_cutie_tracking=True, cutie_device="mps", error_hook=errors.append
    )
    mgr2 = CutieMaskManager(tmp_path / "v.mp4", adapter, cfg_mps)

    class _AlwaysFailProc:
        def __init__(self, *_a, **_kw):
            raise RuntimeError("MPS out of memory")

    monkeypatch.setattr(
        "annolid.tracking.cutie_mask_manager.CutieCoreVideoProcessor", _AlwaysFailProc
    )
    reg_ok = InstanceRegistry()
    reg_ok.ensure_instance("m0").set_mask(
        bitmap=np.ones((10, 12), dtype=bool), polygon=None
    )
    mgr2.prime(0, np.zeros((10, 12, 3), dtype=np.uint8), reg_ok)
    assert mgr2.enabled is False
    assert len(errors) == 1


def test_bidirectional_cutie_alignment_dual_storage_and_group_ids(
    tmp_path: Path,
) -> None:
    # 1. _build_index_mask_with_metadata uses int32 & separates duplicate labels by group_id.
    seed_payload = {
        "shapes": [
            {
                "label": "mouse",
                "group_id": 10,
                "shape_type": "polygon",
                "points": [[2, 2], [12, 2], [12, 12], [2, 12]],
            },
            {
                "label": "mouse",
                "group_id": 25,
                "shape_type": "polygon",
                "points": [[20, 20], [30, 20], [30, 30], [20, 30]],
            },
        ]
    }
    idx_mask, id_to_label, id_to_gid = _build_index_mask_with_metadata(
        seed_payload, 40, 40
    )
    assert idx_mask.dtype == np.int32
    assert len(id_to_label) == 2
    assert set(id_to_gid.values()) == {10, 25}
    out_payload = _index_mask_to_labelme_payload(
        3,
        idx_mask,
        id_to_label,
        video_stem="clip",
        id_to_group_id=id_to_gid,
    )
    assert {s["group_id"] for s in out_payload["shapes"]} == {10, 25}

    # 2. _load_seed_payload resolves AnnotationStore-backed JSONs and raises FileNotFoundError when missing.
    store_dir = tmp_path / "stored_vid"
    store_dir.mkdir()
    store_frame = store_dir / "stored_vid_000000000.json"
    AnnotationStore.for_frame_path(store_frame).append_frame(
        {
            "frame": 0,
            "shapes": seed_payload["shapes"],
            "imagePath": "stored_vid_000000000.png",
            "imageHeight": 40,
            "imageWidth": 40,
        }
    )
    loaded = _load_seed_payload(store_frame)
    assert len(loaded["shapes"]) == 2
    with pytest.raises(FileNotFoundError):
        _load_seed_payload(tmp_path / "nonexistent_000000001.json")

    # 3. _read_video_segment_inclusive rejects end_frame < -1 and truncated end_frame alignment.
    vid_path = tmp_path / "short.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 32)
    )
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()

    with pytest.raises(BidirectionalVerificationError):
        _read_video_segment_inclusive(vid_path, 0, -2)
    with pytest.raises(BidirectionalVerificationError):
        _read_video_segment_inclusive(vid_path, 0, 10)

    # 4. Stale JSONs in forward/backward are cleared on re-run.
    out_dir = tmp_path / "bidir_out"
    (out_dir / "forward").mkdir(parents=True)
    stale = out_dir / "forward" / "short_000000999.json"
    stale.write_text("{}", encoding="utf-8")
    seed_file = tmp_path / "seed.json"
    seed_file.write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "flags": {},
                "shapes": [
                    {
                        "label": "mouse_1",
                        "shape_type": "polygon",
                        "points": [[2, 2], [12, 2], [12, 12], [2, 12]],
                        "flags": {},
                    }
                ],
                "imageHeight": 32,
                "imageWidth": 32,
            }
        ),
        encoding="utf-8",
    )
    run_bidirectional_vos_segment(
        vid_path,
        start_seed_json=seed_file,
        end_seed_json=seed_file,
        output_dir=out_dir,
        start_frame=0,
        end_frame=3,
        propagate_fn=lambda seq, seed, _d: {f: dict(seed) for f, _ in seq},
    )
    assert not stale.exists()


# ---------------------------------------------------------------------------
# 4. Identity continuity, smoothing, overlap assignment & Gaussian region
# ---------------------------------------------------------------------------


def test_identity_continuity_per_cycle_swap_not_diluted_by_many_animals() -> None:
    prev: Dict[str, Tuple[float, float]] = {}
    curr: Dict[str, Tuple[float, float]] = {}
    # 12 non-swapping mice moving 15 px each -> previously diluted relative improvement < 0.35!
    for idx in range(12):
        prev[f"mouse_{idx}"] = (float(idx * 40), 50.0)
        curr[f"mouse_{idx}"] = (float(idx * 40) + 15.0, 50.0)
    # Two mice swap cleanly across 40 px.
    prev["mouse_swap_a"] = (100.0, 200.0)
    prev["mouse_swap_b"] = (140.0, 200.0)
    curr["mouse_swap_a"] = (139.0, 200.0)
    curr["mouse_swap_b"] = (101.0, 200.0)

    amb = detect_centroid_assignment_ambiguity(prev, curr, frame_shape=(480, 640))
    assert amb is not None
    assert amb.changed_assignments == (
        ("mouse_swap_a", "mouse_swap_b"),
        ("mouse_swap_b", "mouse_swap_a"),
    )

    with pytest.raises(ValueError):
        detect_centroid_assignment_ambiguity(
            prev, curr, frame_shape=(480, 640), min_relative_improvement=float("nan")
        )


def test_kpseg_smoothing_occlusion_reset_and_joseph_kalman_stability() -> None:
    # Consecutive occluded frames > max_gap_frames reset EMA and OneEuro on recovery.
    ema = KeypointSmoother(mode="ema", fps=30.0, ema_alpha=0.2, max_gap_frames=3)
    assert ema.smooth("k", (10.0, 10.0), score=1.0, mask_ok=True, frame_index=0) == (
        10.0,
        10.0,
    )
    for f in range(1, 6):
        ema.smooth("k", (0.0, 0.0), score=0.0, mask_ok=False, frame_index=f)
    # Recovered at frame 6 (6 - 0 = 6 > max_gap_frames=3): snaps straight to (200, 200).
    assert ema.smooth("k", (200.0, 200.0), score=1.0, mask_ok=True, frame_index=6) == (
        200.0,
        200.0,
    )

    oe = KeypointSmoother(
        mode="one_euro",
        fps=30.0,
        one_euro_beta=-5.0,  # clamped to >= 0
        max_gap_frames=3,
    )
    assert oe.one_euro_beta == 0.0
    oe.smooth("k", (10.0, 10.0), score=1.0, mask_ok=True, frame_index=0)
    for f in range(1, 6):
        oe.smooth("k", (0.0, 0.0), score=0.0, mask_ok=False, frame_index=f)
    assert oe.smooth("k", (150.0, 150.0), score=1.0, mask_ok=True, frame_index=6) == (
        150.0,
        150.0,
    )

    # Joseph-form float64 Kalman stays symmetric PSD and rejects singular/non-finite gates safely.
    kf = KeypointSmoother(
        mode="kalman",
        fps=30.0,
        kalman_gate_sigma=3.0,
        kalman_process_noise=1e-4,
        kalman_measurement_noise=1e-4,
    )
    for step in range(200):
        kf.smooth(
            "k",
            (float(step) * 0.5, float(step) * 0.25),
            score=1.0,
            mask_ok=True,
            frame_index=step,
        )
    st = kf._kalman_state["k"]
    assert st.cov.dtype == np.float64
    assert np.allclose(st.cov, st.cov.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(st.cov)
    assert float(eigvals.min()) >= -1e-12


def test_overlap_assignment_murty_scaling_duplicate_masks_and_three_poly_nesting() -> (
    None
):
    # 1. NaN coordinates never crash containing_instances_for_point.
    base_mask = np.ones((20, 20), dtype=bool)
    assert containing_instances_for_point(float("nan"), 5.0, [("a", base_mask)]) == []

    # 2. Bounded enumeration cap prevents combinatorial blowup.
    avail_huge = [[f"m{i}" for i in range(15)] for _ in range(6)]
    limited = _enumerate_injective_assignments(avail_huge, max_results=25)
    assert len(limited) == 25

    # 3. Murty top-2 solves K=10 overlapping animals with M=8 landmarks fast & accurately.
    masks = []
    assigned = {}
    cands = []
    for idx in range(10):
        m = np.zeros((100, 300), dtype=bool)
        x0 = idx * 25
        m[10:90, x0 : min(300, x0 + 60)] = True
        masks.append((f"a{idx}", m))
        assigned[f"a{idx}"] = [("tail", float(x0 + 15), 50.0)]
    for idx in range(8):
        x0 = idx * 25
        containing = tuple(
            f"a{j}" for j in range(10) if masks[j][1][50, min(299, x0 + 16)]
        )
        cands.append(
            OverlappingPointCandidate(
                index=idx,
                keypoint_label="nose",
                x=float(x0 + 16),
                y=50.0,
                containing_instances=containing,
            )
        )
    resolved = resolve_overlapping_point_instances(
        polygon_masks=masks,
        assigned_keypoints=assigned,
        candidates=cands,
    )
    assert resolved == {idx: f"a{idx}" for idx in range(8)}

    # 4. Pass 4 3-polygon check requires nesting inside ALL enclosing masks (not just 2nd smallest).
    small = np.zeros((60, 60), dtype=bool)
    small[20:30, 20:30] = True  # area 100
    medium = np.zeros((60, 60), dtype=bool)
    medium[10:40, 10:40] = True  # area 900, encloses small (100%)
    large_partial = np.zeros((60, 60), dtype=bool)
    large_partial[25:58, 25:58] = True  # area 1089, only overlaps small by 25%
    cand_three = OverlappingPointCandidate(
        index=0,
        keypoint_label="nose",
        x=26.0,
        y=26.0,
        containing_instances=("small", "medium", "large_partial"),
    )
    assert (
        resolve_overlapping_point_instances(
            polygon_masks=[
                ("small", small),
                ("medium", medium),
                ("large_partial", large_partial),
            ],
            assigned_keypoints={},
            candidates=[cand_three],
        )
        == {}
    )


def test_gaussian_region_inference_mode_bright_bg_border_and_nan_guards() -> None:
    rng = np.random.default_rng(7)
    # Bright background around intensity 240 tests mean-shifted ZNCC precision.
    gray = (235.0 + rng.normal(0.0, 6.0, size=(48, 48))).clip(0, 255).astype(np.float32)
    tpl = extract_gaussian_pixel_template(
        gray, (24.0, 24.0), window_px=11, sigma_px=3.0, num_orientations=8
    )
    assert tpl is not None
    assert not tpl.norm_intensity_kernel.requires_grad

    matched = match_gaussian_pixel_template_oriented(
        gray, tpl, center_xy=(25.0, 23.0), search_radius_px=4
    )
    assert matched is not None
    assert matched[0] == pytest.approx(24.0, abs=0.35)
    assert matched[1] == pytest.approx(24.0, abs=0.35)
    assert matched[2] > 0.9

    # Out-of-frame center_xy uses clamped base coords rather than drifting off-frame.
    border_tpl = extract_gaussian_pixel_template(
        gray, (2.0, 2.0), window_px=7, sigma_px=2.0, num_orientations=1
    )
    assert border_tpl is not None
    border_match = match_gaussian_pixel_template_oriented(
        gray, border_tpl, center_xy=(-5.0, -5.0), search_radius_px=4
    )
    assert border_match is not None
    assert border_match[0] == pytest.approx(2.0, abs=0.5)
    assert border_match[1] == pytest.approx(2.0, abs=0.5)

    # NaN in logits does not poison refine_patch_region_gaussian.
    logits = np.array([[0.2, float("nan"), 0.1], [0.3, 0.9, 0.4], [0.1, 0.2, 0.1]])
    px = np.array([10.0, 20.0, 30.0])
    py = np.array([10.0, 20.0, 30.0])
    rx, ry, conf = refine_patch_region_gaussian(
        logits,
        center_rc=(1, 1),
        r_min=0,
        c_min=0,
        valid_mask=None,
        radius=1,
        sigma=1.0,
        temperature=0.3,
        patch_centers_x=px,
        patch_centers_y=py,
        fallback_xy=(20.0, 20.0),
    )
    assert math.isfinite(rx) and math.isfinite(ry) and 0.0 <= conf <= 1.0
    assert pixel_to_continuous_patch(
        float("nan"),
        10.0,
        roi_offset=(0.0, 0.0),
        roi_size=(32, 32),
        scale_x=1.0,
        scale_y=1.0,
        patch_size=8.0,
        grid_hw=(4, 4),
    ) == (0.0, 0.0)


# ---------------------------------------------------------------------------
# 5. Mask ROI, motion flow & KPSEG annotations
# ---------------------------------------------------------------------------


def test_dino_mask_roi_and_motion_flow_edge_cases() -> None:
    # Off-frame polygon must never produce an inverted ROI (left >= right).
    roi = determine_roi(
        100,
        80,
        mask_lookup=None,
        polygons=[[(-200.0, -200.0), (-150.0, -200.0), (-150.0, -150.0)]],
        patch_size=16,
        prev_roi_box=(0, 0, 0, 0),
        has_tracks=False,
    )
    assert 0 <= roi[0] < roi[2] <= 100
    assert 0 <= roi[1] < roi[3] <= 80

    # Exact Euclidean snap picks (10 + 4, 10) at dist 4 over Chebyshev closer corner (10 + 3, 10 + 3) at dist 4.24.
    snap_mask = np.zeros((30, 30), dtype=bool)
    snap_mask[13, 13] = True  # Chebyshev r=3, Euclidean sqrt(18) ~= 4.243
    snap_mask[10, 14] = True  # Chebyshev r=4, Euclidean 4.000
    sx, sy, ok = snap_point_to_mask(10.0, 10.0, snap_mask, search_radius=5)
    assert ok is True
    assert sx == pytest.approx(14.001, abs=0.05)
    assert sy == pytest.approx(10.001, abs=0.05)

    # O(N) compute_active_mask_relations matches per-instance exclusive other masks.
    m_a = np.zeros((10, 10), dtype=bool)
    m_a[0:4, 0:4] = True
    m_b = np.zeros((10, 10), dtype=bool)
    m_b[2:6, 2:6] = True
    m_c = np.zeros((10, 10), dtype=bool)
    m_c[7:9, 7:9] = True
    _, excl, _ = compute_active_mask_relations({"a": m_a, "b": m_b, "c": m_c}, {})
    assert np.array_equal(excl["a"], (m_b | m_c) & (~m_a))
    assert np.array_equal(excl["b"], (m_a | m_c) & (~m_b))
    assert np.array_equal(excl["c"], (m_a | m_b) & (~m_c))

    # Non-contiguous feature slice works with compute_mask_descriptor.
    feats = torch.randn(4, 6, 6).permute(0, 2, 1)  # non-contiguous
    assert not feats.is_contiguous()
    pm = np.ones((6, 6), dtype=bool)
    desc = compute_mask_descriptor(feats, pm)
    assert desc is not None and desc.shape == (4,)

    # Motion flow guards NaN inputs and window=0.
    trk = KeypointTrack(
        key="k",
        storage_label="k",
        instance_label="m0",
        display_label="nose",
        patch_rc=(0, 0),
        descriptor=torch.ones(4),
        reference_descriptor=torch.ones(4),
        last_position=(float("nan"), 5.0),
        velocity=(float("nan"), 1.0),
        seed_position=(float("nan"), 5.0),
    )
    est = estimate_frame_motion(
        trk,
        prev_gray=None,
        frame_gray=np.zeros((16, 16), dtype=np.uint8),
        pixel_flow_fn=lambda *_: None,
    )
    assert est.predicted_xy == (0.0, 0.0)
    assert (
        compute_procrustes_angle(
            [((float("nan"), 0.0), (1.0, 1.0)), ((0.0, 1.0), (1.0, 2.0))]
        )
        is None
    )
    assert predict_constellation_xy(trk, {"k": trk}, {}) is None
    prior = MotionPrior(
        predicted_xy=(10.0, 10.0),
        predicted_rc=(1, 1),
        base_xy=(10.0, 10.0),
        flow_vec=None,
        flow_speed=0.0,
        velocity_speed=0.0,
        radius=2,
        radius_px=8.0,
        confidence=1.0,
    )
    assert (
        should_accept_jump(
            trk,
            candidate_xy=(float("nan"), 10.0),
            prior=prior,
            similarity_confidence=1.0,
            runtime_config=CutieDinoTrackerConfig(),
        )
        is False
    )
    assert math.isfinite(
        motion_prior_penalty(
            trk,
            (float("nan"), 10.0),
            prior,
            runtime_config=CutieDinoTrackerConfig(),
        )
    )
    lk_out = _run_lk_pixel_flow(
        np.zeros((16, 16), dtype=np.uint8),
        np.zeros((16, 16), dtype=np.uint8),
        [(float("nan"), 5.0), (8.0, 8.0)],
        PixelRefineOptions(
            enabled=True, weight=0.5, window=0, max_error=10.0, max_jump_px=10.0
        ),
    )
    assert lk_out[0] is None


def test_dino_kpseg_annotations_multi_animal_group_id_stability(tmp_path: Path) -> None:
    adapter = AnnotationAdapter(image_height=64, image_width=64, persist_json=False)
    parser = DinoKPSEGAnnotationParser(image_height=64, image_width=64, adapter=adapter)

    # Frame 0: two animals sharing identical class label "mouse" (group_id 0 and 1).
    f0 = tmp_path / "clip_000000000.json"
    f0.write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "group_id": 0,
                        "points": [[4, 4], [14, 4], [14, 14], [4, 14]],
                    },
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "group_id": 1,
                        "points": [[40, 40], [54, 40], [54, 54], [40, 54]],
                    },
                    # Contour nose 2px outside polygon 0 with explicit non-duplicated group_id=0
                    # (closer to polygon 1 if we put it near border? Place at (16, 9), outside both).
                    {
                        "label": "nose",
                        "shape_type": "point",
                        "group_id": 0,
                        "points": [[38, 45]],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    m0 = parser.read_manual_annotation(0, f0)
    assert set(m0.registry.instances) == {"0", "1"}
    # Explicit non-duplicated group_id=0 on point outside all polygons is honored (not stolen by 1).
    assert m0.keypoints_by_instance["0"]["nose"] == (38.0, 45.0)
    assert "mouse" not in parser._polygon_label_to_gid

    # Frame 5: two unlabeled "mouse" polygons must stay {0, 1} rather than drifting to {1, 2}!
    f5 = tmp_path / "clip_000000005.json"
    f5.write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "points": [[5, 5], [15, 5], [15, 15], [5, 15]],
                    },
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "points": [[41, 41], [55, 41], [55, 55], [41, 55]],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    m5 = parser.read_manual_annotation(5, f5)
    assert set(m5.registry.instances) == {"0", "1"}


# ---------------------------------------------------------------------------
# 6. DINO keypoint geometry, scoring & tracker
# ---------------------------------------------------------------------------


def test_dino_geometry_scoring_and_tracker_robustness() -> None:
    # BodyPrior.signature handles NaN coords without crashing.
    bp = BodyPrior(
        centroid_rc=(2.0, 2.0),
        axis_rc=(1.0, 0.0),
        perp_rc=(0.0, 1.0),
        sigma_axis=1.0,
        sigma_perp=1.0,
        thickness_map=np.ones((5, 5), dtype=np.float32),
        sigma_thickness=1.0,
    )
    assert bp.signature((float("nan"), 2.0)) == (0.0, 0.0, 0.0)

    # refine_keypoint_xy and connected peak ignore NaN logits/similarities.
    rx, ry, conf = refine_keypoint_xy(
        center_rc=(1, 1),
        fallback_xy=(10.0, 10.0),
        candidate_cloud=[
            ((1, 1), (10.0, 10.0), 0.9, 0.9),
            ((1, 2), (20.0, 10.0), float("nan"), 0.5),
        ],
        radius=1,
        sigma=1.0,
        temperature=0.3,
    )
    assert (rx, ry) == pytest.approx((10.0, 10.0)) and math.isfinite(conf)

    rr_nan = RefineRegion(
        logits=np.array([[float("nan"), 0.5], [0.5, 0.5]], dtype=np.float32),
        r_min=0,
        c_min=0,
    )
    assert refine_keypoint_xy_from_connected_peak(
        center_rc=(0, 0),
        fallback_xy=(5.0, 6.0),
        refine_region=rr_nan,
        patch_centers_x=np.array([5.0, 15.0]),
        patch_centers_y=np.array([6.0, 16.0]),
        radius=1,
        drop=0.2,
        sigma=1.0,
        temperature=0.3,
    ) == (5.0, 6.0, 0.0)

    # skeletal_stretch_ratio ignores seeded_occluded siblings.
    t_vis = KeypointTrack(
        key="a",
        storage_label="a",
        instance_label="m0",
        display_label="nose",
        patch_rc=(0, 0),
        descriptor=torch.ones(4),
        reference_descriptor=torch.ones(4),
        struct_refs={"b": 10.0},
    )
    t_occ = KeypointTrack(
        key="b",
        storage_label="b",
        instance_label="m0",
        display_label="ear",
        patch_rc=(0, 0),
        descriptor=torch.ones(4),
        reference_descriptor=torch.ones(4),
        seeded_occluded=True,
    )
    assert (
        skeletal_stretch_ratio(
            t_vis, {"a": t_vis, "b": t_occ}, (100.0, 0.0), {"b": (0.0, 0.0)}
        )
        is None
    )

    # All-False mask_pixels must NOT reject LK flow or visibility gates.
    empty_mask = np.zeros((16, 16), dtype=bool)
    _, _, pflow, _ = resolve_track_motion_and_prior(
        track=t_vis,
        base_x=4.0,
        base_y=4.0,
        mask_pixels=empty_mask,
        collapsed_masks=set(),
        previous_positions={},
        prev_gray=None,
        frame_gray=np.zeros((16, 16), dtype=np.uint8),
        dense_flow_provider=lambda: None,
        batched_lk_by_track=None,
        scale_x=1.0,
        scale_y=1.0,
        grid_hw=(4, 4),
        predict_constellation_fn=lambda *_: None,
        estimate_frame_motion_fn=lambda *_a, **_kw: FrameMotionEstimate(
            predicted_xy=(5.0, 5.0),
            flow_vec=(1.0, 1.0),
            pixel_flow=PixelFlowEstimate(xy=(5.0, 5.0), error=1.0),
        ),
        snap_point_to_mask_fn=lambda x, y, *_a, **_kw: (x, y, False),
        pixel_to_patch_fn=lambda *_a: (1, 1),
        prepare_motion_prior_fn=lambda *_a, **_kw: MotionPrior(
            predicted_xy=(5.0, 5.0),
            predicted_rc=(1, 1),
            base_xy=(4.0, 4.0),
            flow_vec=(1.0, 1.0),
            flow_speed=1.4,
            velocity_speed=0.0,
            radius=2,
            radius_px=8.0,
            confidence=1.0,
        ),
    )
    assert pflow is not None

    _, _, vis, _, _ = evaluate_track_visibility_gates(
        track=t_vis,
        x=5.0,
        y=5.0,
        quality=0.9,
        effective_min_similarity=0.2,
        mask_pixels=empty_mask,
        other_excl=None,
        collapsed_masks=set(),
        mask_enforce_position=True,
        mask_enforce_snap_radius=5,
        mask_enforce_reject_outside=True,
        accepted_visible_by_inst={},
        assignment_prior=None,
        tracking_enabled=False,
        is_fresh_start=True,
        current_visible_positions={},
        instance_context={},
        body_prior=None,
        scale_x=1.0,
        scale_y=1.0,
        grid_hw=(4, 4),
        point_in_mask_fn=lambda *_: False,
        enforce_mask_position_fn=lambda x, y, *_a, **_kw: (x, y, False),
        should_accept_jump_fn=lambda *_a, **_kw: True,
        satisfies_tracking_constraints_fn=lambda *_a, **_kw: True,
        pixel_to_patch_fn=lambda *_: (1, 1),
        should_accept_body_prior_fn=lambda *_a, **_kw: True,
    )
    assert vis is True

    # handle_rejected_track_update uses snapped coordinates & updates patch_rc on miss fallback.
    m_snap = np.zeros((20, 20), dtype=bool)
    m_snap[10, 10] = True
    sx, sy, svis, _ = handle_rejected_track_update(
        track=t_vis,
        body_prior_rejected=True,
        current_visible_positions={},
        mask_pixels=m_snap,
        other_excl=None,
        tracking_enabled=False,
        predict_constellation_fn=lambda *_: (12.0, 10.0),
        point_in_mask_fn=lambda *_: False,
        snap_point_to_mask_fn=lambda *_a, **_kw: (10.0, 10.0, True),
        handle_miss_limits_fn=lambda *_a, **_kw: None,
    )
    assert (sx, sy, svis) == (10.0, 10.0, True)

    # collect_appearance_codebook deduplicates border coordinates.
    cb = collect_appearance_codebook(
        torch.randn(4, 3, 3), (0, 0), radius=1, max_samples=9
    )
    assert (
        cb is not None and cb.shape[0] == 4
    )  # only 4 distinct in-bounds cells around (0, 0)

    # support_scores_batch handles mismatched patch_mask shape cleanly.
    t_vis.support_probes = [
        SupportProbe(offset_rc=(0, 1), descriptor=torch.ones(4), weight=1.0)
    ]
    scores = support_scores_batch(
        t_vis,
        np.array([1], dtype=np.int64),
        np.array([1], dtype=np.int64),
        torch.ones(4, 4, 4),
        patch_mask=np.ones((2, 2), dtype=bool),  # mismatched shape
        weight=1.0,
        mask_bonus=0.2,
    )
    assert scores.shape == (1,) and math.isfinite(float(scores[0]))

    # Deep preemption chain in iterative resolve_assignments_greedy never hits RecursionError.
    n_chain = 1200
    chain_cands: Dict[str, List[Candidate]] = {}
    dummy_desc = torch.ones(2)
    for i in range(n_chain):
        c_list = [
            Candidate(
                rc=(0, i),
                xy=(0.0, float(i)),
                score=float(i + 1),
                similarity=0.9,
                descriptor=dummy_desc,
            ),
            Candidate(
                rc=(0, i + 1),
                xy=(0.0, float(i + 1)),
                score=float(i) + 0.5,
                similarity=0.8,
                descriptor=dummy_desc,
            ),
        ]
        if i == 0:
            c_list.append(
                Candidate(
                    rc=(9, 9),
                    xy=(9.0, 9.0),
                    score=float("nan"),
                    similarity=0.1,
                    descriptor=dummy_desc,
                )
            )
        chain_cands[f"t{i}"] = c_list
    assigned = resolve_assignments_greedy(
        chain_cands, track_cell_key_fn=lambda _k, rc: ("m0", rc[0], rc[1])
    )
    assert len(assigned) == n_chain
    assert all(v is not None for v in assigned.values())

    # preselect_region_candidates & update_accepted_track_state align mismatched dtypes cleanly.
    t_f64 = KeypointTrack(
        key="k_dtype",
        storage_label="k_dtype",
        instance_label="m0",
        display_label="nose",
        patch_rc=(1, 1),
        descriptor=torch.ones(4, dtype=torch.float64),
        reference_descriptor=torch.ones(4, dtype=torch.float64),
        context_descriptor=torch.ones(4, dtype=torch.float64),
        appearance_codebook=torch.ones(2, 4, dtype=torch.float64),
        seeded_occluded=True,
    )
    feats_f32 = torch.ones(4, 4, 4, dtype=torch.float32)
    batch = preselect_region_candidates(
        track=t_f64,
        track_feats=feats_f32,
        r_min=0,
        r_max=3,
        c_min=0,
        c_max=3,
        shared_weight=0.0,
        shared_descriptor=None,
        manual_weight=0.0,
        manual_codebook=None,
        patch_mask=None,
        restrict_to_mask=False,
        similarity_bonus=0.0,
        context_map=feats_f32,
        use_context=True,
        use_appearance=True,
        appearance_weight=0.5,
        preselect_count_fn=lambda _t, n: n,
        build_refine_region=False,
        collapsed_masks=set(),
    )
    assert len(batch.candidate_indices_list) == 16

    rng = np.random.default_rng(1)
    tex_gray = (rng.uniform(0, 255, size=(32, 32))).astype(np.uint8)
    update_accepted_track_state(
        track=t_f64,
        x=16.0,
        y=16.0,
        similarity_conf=0.9,
        aux_conf=0.8,
        momentum=0.2,
        reference_weight=0.5,
        velocity_smoothing=0.5,
        track_feats=feats_f32,
        context_map=feats_f32,
        mask_descriptor=None,
        patch_mask=None,
        body_prior=None,
        frame_gray=tex_gray,
        use_pixel_region=True,
        runtime_config=CutieDinoTrackerConfig(),
        scale_x=1.0,
        scale_y=1.0,
        grid_hw=(4, 4),
        pixel_to_patch_fn=lambda *_: (1, 1),
        sample_point_descriptor_fn=lambda f, **_kw: f[:, 1, 1].clone(),
        apply_mask_descriptor_fn=lambda d, _m: d,
        sample_support_probes_fn=lambda *_: [],
        update_part_shared_fn=lambda *_a, **_kw: None,
        update_appearance_codebook_fn=lambda *_a, **_kw: None,
        refresh_support_probes_fn=lambda *_a, **_kw: None,
        update_support_probe_mask_flags_fn=lambda *_a, **_kw: None,
        instance_angle_rad=1.25,
    )
    assert t_f64.pixel_template is not None
    assert t_f64.template_heading_rad == pytest.approx(1.25)

    # _pil_to_gray handles RGBA and L images without crashing OpenCV.
    assert _pil_to_gray(Image.new("RGBA", (12, 10), (10, 20, 30, 255))).shape == (
        10,
        12,
    )
    assert _pil_to_gray(Image.new("L", (12, 10), 128)).shape == (10, 12)


def test_dino_tracker_preserves_stop_and_bounds_svd_cache() -> None:
    tracker = object.__new__(DinoKeypointTracker)
    tracker.tracks = {}
    tracker._stop_requested = True
    tracker.request_stop()
    called = False

    def _boom(*_a, **_kw):
        nonlocal called
        called = True
        raise AssertionError("Should not run when stopped")

    tracker._prepare_roi_inputs = _boom  # type: ignore[method-assign]
    tracker.start(Image.new("RGB", (16, 16)), InstanceRegistry())
    assert called is False
    assert tracker.is_stopped() is True

    # reset_state(preserve_manual_anchors=True) keeps _stop_requested intact, while False clears it.
    tracker._manual_anchor_codebooks = {}
    tracker._manual_pixel_templates = {}
    tracker.reset_state(preserve_manual_anchors=True)
    assert tracker.is_stopped() is True
    tracker.reset_state(preserve_manual_anchors=False)
    assert tracker.is_stopped() is False

    # release_transient_caches clears SVD cache cleanly.
    from collections import OrderedDict

    tracker._svd_positional_basis_cache = OrderedDict(
        {
            ("m", i, 4, 4, 2): torch.zeros(4, 2)
            for i in range(_MAX_SVD_BASIS_CACHE_ENTRIES + 5)
        }
    )
    tracker.release_transient_caches()
    assert len(tracker._svd_positional_basis_cache) == 0


# ---------------------------------------------------------------------------
# 7. DinoKPSEGVideoProcessor P0 raw-before-projection gating & corrections
# ---------------------------------------------------------------------------


def test_kpseg_evaluates_reliability_before_projection_and_gates_external_corrections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @dataclass
    class _Pred:
        keypoints_xy: List[Tuple[float, float]]
        keypoint_scores: List[float]

    class _Video:
        def __init__(self, _p: str) -> None:
            self._frame = np.zeros((40, 40, 3), dtype=np.uint8)
            self.released = False

        def get_first_frame(self):
            return self._frame.copy()

        def total_frames(self) -> int:
            return 3

        def load_frame(self, _idx: int):
            return self._frame.copy()

        def get_fps(self) -> float:
            return 30.0

        def release(self) -> None:
            self.released = True

    class _MM:
        def __init__(self, _v, adapter, config) -> None:
            self.enabled = True
            self._mask = np.zeros((40, 40), dtype=bool)
            self._mask[5:20, 5:20] = True
            self._poly = [(5.0, 5.0), (19.0, 5.0), (19.0, 19.0), (5.0, 19.0)]

        def reset_state(self) -> None:
            pass

        def prime(self, *_a) -> None:
            pass

        def update_masks(self, _f, _img, reg):
            return {
                str(inst.label): MaskResult(
                    str(inst.label), self._mask.copy(), list(self._poly)
                )
                for inst in reg
            }

    class _Predictor:
        def __init__(self, _w, device=None, temporal_fusion=None) -> None:
            self.keypoint_names = ["nose", "tail"]
            self.meta = types.SimpleNamespace(short_side=32, model_name=None)
            self.device = None

        def reset_state(self) -> None:
            pass

        def seed_instance_state(self, *_a, **_kw) -> None:
            pass

        def predict(self, *_a, **_kw):
            return _Pred(
                keypoints_xy=[(10.0, 10.0), (14.0, 14.0)], keypoint_scores=[0.9, 0.9]
            )

    recorded_corrections: List[Dict[str, Tuple[float, float]]] = []

    class _FakeTracker:
        def __init__(self, **_kw) -> None:
            self.started = False
            self.caches_released = False

        def reset_state(self, **_kw) -> None:
            pass

        def start(self, *_a) -> None:
            self.started = True

        def update(self, *_a):
            return [
                {
                    "id": "0:nose",
                    "x": 10.0,
                    "y": 10.0,
                    "visible": True,
                    "confidence": 0.9,
                },
                {
                    "id": "0:tail",
                    "x": 14.0,
                    "y": 14.0,
                    "visible": True,
                    "confidence": 0.9,
                },
            ]

        def apply_external_corrections(self, corrections) -> None:
            recorded_corrections.append(dict(corrections))

        def release_transient_caches(self) -> None:
            self.caches_released = True

    monkeypatch.setattr("annolid.tracking.dino_kpseg_tracker.CV2Video", _Video)
    monkeypatch.setattr("annolid.tracking.dino_kpseg_tracker.CutieMaskManager", _MM)
    monkeypatch.setattr(
        "annolid.tracking.dino_kpseg_tracker.DinoKPSEGPredictor", _Predictor
    )
    monkeypatch.setattr(
        "annolid.tracking.dino_kpseg_tracker.DinoKeypointTracker", _FakeTracker
    )
    monkeypatch.setattr(
        "annolid.tracking.dino_kpseg_tracker.build_instance_crops",
        lambda _f, masks, **_kw: list(masks),
    )

    # Frame 1: nose is inside mask (reliable), tail is wildly outside mask at (38, 38) (unreliable!).
    monkeypatch.setattr(
        "annolid.tracking.dino_kpseg_tracker.predict_on_instance_crops",
        lambda _p, crops, **_kw: [
            (
                int(gid),
                _Pred(
                    keypoints_xy=[(11.0, 11.0), (38.0, 38.0)],
                    keypoint_scores=[0.95, 0.95],
                ),
            )
            for gid, _m in crops
        ],
    )

    out_dir = tmp_path / "clip"
    out_dir.mkdir()
    # Store-only seed (no on-disk JSON file!) tests _load_initial_state AnnotationStore fallback.
    AnnotationStore.for_frame_path(out_dir / "clip_000000000.json").append_frame(
        {
            "frame": 0,
            "shapes": [
                {
                    "label": "mouse",
                    "shape_type": "polygon",
                    "group_id": 0,
                    "points": [[5, 5], [19, 5], [19, 19], [5, 19]],
                },
                {
                    "label": "nose",
                    "shape_type": "point",
                    "group_id": 0,
                    "points": [[10, 10]],
                },
                {
                    "label": "tail",
                    "shape_type": "point",
                    "group_id": 0,
                    "points": [[14, 14]],
                },
            ],
            "imagePath": "clip_000000000.png",
            "imageHeight": 40,
            "imageWidth": 40,
        }
    )
    (out_dir / "clip_000000000.png").write_bytes(b"")

    # 1. With kpseg_apply_mode="always", only the reliable in-mask nose updates external tracker!
    proc = DinoKPSEGVideoProcessor(
        video_path=str(tmp_path / "clip.mp4"),
        result_folder=out_dir,
        kpseg_weights="dummy.pt",
        runtime_config=CutieDinoTrackerConfig(
            kpseg_apply_mode="always",
            persist_labelme_json=True,
        ),
    )
    assert proc._tracker_name == ""
    assert proc._tracker_device is None
    proc.process_video(start_frame=0, end_frame=1, step=1)
    assert proc.video_loader.released is True
    assert (
        proc._keypoint_tracker is not None
        and proc._keypoint_tracker.caches_released is True
    )
    assert len(recorded_corrections) == 1
    assert "0:nose" in recorded_corrections[0]
    assert "0:tail" not in recorded_corrections[0]

    # 2. With kpseg_apply_mode="auto" and target=0.8, 1/2 reliable (0.5 < 0.8) must NOT enable KPSEG!
    recorded_corrections.clear()
    proc_auto = DinoKPSEGVideoProcessor(
        video_path=str(tmp_path / "clip.mp4"),
        result_folder=out_dir,
        kpseg_weights="dummy.pt",
        runtime_config=CutieDinoTrackerConfig(
            kpseg_apply_mode="auto",
            kpseg_reliable_ratio=0.8,
            kpseg_min_reliable_frames=1,
            persist_labelme_json=True,
        ),
    )
    proc_auto.process_video(start_frame=0, end_frame=2, step=1)
    assert proc_auto._kpseg_enabled_by_instance.get("0", False) is False
    assert recorded_corrections == []


def test_bidirectional_default_cutie_propagate_reuses_processor_and_handles_oom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default Cutie bidirectional runner reuses one backbone, enforces inference_mode, and recovers on OOM."""
    from annolid.tracking import bidirectional_cutie as bc

    vid_path = tmp_path / "seg.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (40, 40)
    )
    assert writer.isOpened()
    for i in range(4):
        writer.write(np.full((40, 40, 3), i * 20, dtype=np.uint8))
    writer.release()

    seed_payload = {
        "version": "5.0.1",
        "flags": {},
        "shapes": [
            {
                "label": "mouse_1",
                "group_id": 7,
                "shape_type": "polygon",
                "points": [[6, 6], [18, 6], [18, 18], [6, 18]],
                "flags": {},
            }
        ],
        "imageHeight": 40,
        "imageWidth": 40,
    }
    seed_start = tmp_path / "seed_0.json"
    seed_end = tmp_path / "seed_3.json"
    seed_start.write_text(json.dumps(seed_payload), encoding="utf-8")
    seed_end.write_text(json.dumps(seed_payload), encoding="utf-8")

    # 1. Single-load processor reuse + inference_mode + output_prob_to_mask + cache cleanup.
    created_procs: List[object] = []
    created_cores: List[object] = []
    cache_clears: List[int] = []
    inference_flags: List[bool] = []

    class _FakeProc:
        def __init__(self, *, video_name: str, results_folder=None, use_cpu_only=False):
            self.video_name = video_name
            self.results_folder = results_folder
            self.device = "cpu" if use_cpu_only else "mps"
            self.cutie = object()
            self.cfg = types.SimpleNamespace(amp=False)
            created_procs.append(self)

        def _prepare_frame_tensor(self, rgb: np.ndarray) -> torch.Tensor:
            return torch.zeros((3, rgb.shape[0], rgb.shape[1]), dtype=torch.float32)

    class _FakeCore:
        def __init__(self, cutie: object, cfg: object = None) -> None:
            self.cutie = cutie
            self.cfg = cfg
            self.steps = 0
            created_cores.append(self)

        def step(self, frame: torch.Tensor, mask: torch.Tensor | None = None, **_kw):
            inference_flags.append(bool(torch.is_inference_mode_enabled()))
            self.steps += 1
            out = torch.zeros((40, 40), dtype=torch.int64)
            out[6:19, 6:19] = 1
            return out

        def output_prob_to_mask(self, prob: torch.Tensor) -> torch.Tensor:
            return prob

    monkeypatch.setattr(bc, "CutieCoreVideoProcessor", _FakeProc)
    monkeypatch.setattr(bc, "InferenceCore", _FakeCore)
    monkeypatch.setattr(bc, "torch_prob_to_numpy_mask", lambda t: t.cpu().numpy())
    monkeypatch.setattr(bc, "_clear_accelerator_cache", lambda: cache_clears.append(1))

    res = run_bidirectional_vos_segment(
        vid_path,
        start_seed_json=seed_start,
        end_seed_json=seed_end,
        output_dir=tmp_path / "run_ok",
        start_frame=0,
        end_frame=3,
        device="cpu",
    )
    assert res.total_frames == 4
    assert res.agreed_frames == 4
    assert len(created_procs) == 1  # Backbone loaded ONCE for both passes!
    assert len(created_cores) == 2  # Distinct InferenceCore per direction
    assert inference_flags and all(inference_flags)
    assert len(cache_clears) == 1

    # Preserved group_id=7 on propagated frames
    f1 = json.loads(
        (tmp_path / "run_ok" / "forward" / "seg_000000001.json").read_text(
            encoding="utf-8"
        )
    )
    assert f1["shapes"][0]["group_id"] == 7

    # 2. Accelerator OOM during forward pass migrates to CPU and reuses CPU for backward pass.
    created_procs.clear()
    created_cores.clear()
    cache_clears.clear()
    oom_devices: List[str] = []

    class _OomCore(_FakeCore):
        def step(self, frame: torch.Tensor, mask: torch.Tensor | None = None, **_kw):
            cur_dev = created_procs[-1].device
            oom_devices.append(cur_dev)
            if cur_dev != "cpu" and mask is None:
                raise RuntimeError("MPS backend out of memory")
            return super().step(frame, mask, **_kw)

    monkeypatch.setattr(bc, "InferenceCore", _OomCore)
    res_oom = run_bidirectional_vos_segment(
        vid_path,
        start_seed_json=seed_start,
        end_seed_json=seed_end,
        output_dir=tmp_path / "run_oom",
        start_frame=0,
        end_frame=3,
        device="mps",
    )
    assert res_oom.agreed_frames == 4
    # Initial mps processor + 1 migrated cpu processor reused for backward pass (NOT 3).
    assert [p.device for p in created_procs] == ["mps", "cpu"]
    assert len(cache_clears) >= 2  # OOM clear + finally clear

    # 3. Mid-segment frame shape mismatch raises BidirectionalVerificationError.
    with pytest.raises(BidirectionalVerificationError):
        bc._default_cutie_propagate(
            [
                (0, np.zeros((40, 40, 3), dtype=np.uint8)),
                (1, np.zeros((20, 40, 3), dtype=np.uint8)),
            ],
            seed_payload,
            "forward",
            device="cpu",
        )


def test_real_inference_core_end_to_end_with_cutie_manager_and_bidirectional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise REAL Cutie InferenceCore (ObjectManager + resize + output_prob_to_mask) end-to-end."""
    from annolid.segmentation.cutie_vos.inference.inference_core import InferenceCore
    from annolid.segmentation.cutie_vos.inference.object_manager import ObjectManager
    from annolid.tracking import bidirectional_cutie as bc

    class _MiniFeatureStore:
        def get_features(self, _index, _image):
            return (), torch.zeros((1, 1, 1, 1))

        def get_key(self, _index, _image):
            z = torch.zeros((1, 1, 1, 1))
            return z, z, z

        def delete(self, _index) -> None:
            pass

    def _make_real_core(_cutie: object, cfg: object = None) -> InferenceCore:
        core = InferenceCore.__new__(InferenceCore)
        core.max_internal_size = -1
        core.curr_ti = -1
        core.last_mem_ti = 0
        core.mem_every = 5
        core.stagger_ti = set()
        core.flip_aug = False
        core.object_manager = ObjectManager()
        core.image_feature_store = _MiniFeatureStore()
        core._add_memory = lambda *_a, **_kw: None

        def _segment(_key, _selection, _pix_feat, _ms_feat, **_kw):
            # 1 background + 2 foreground objects on a 32x32 padded grid
            probs = torch.full((3, 32, 32), 0.05, dtype=torch.float32)
            probs[0] = 0.85
            probs[1, 4:14, 4:14] = 0.95
            probs[2, 18:28, 18:28] = 0.95
            return probs

        core._segment = _segment  # type: ignore[method-assign]
        return core

    class _RealCoreProc:
        def __init__(self, *_a, **_kw) -> None:
            self.device = "cpu"
            self.cutie = object()
            self.cfg = types.SimpleNamespace(amp=False)

    # 1. CutieMaskManager with real InferenceCore + mismatched-shape resize + maskless re-prime reset.
    adapter = AnnotationAdapter(image_height=32, image_width=32)
    cfg = CutieDinoTrackerConfig(use_cutie_tracking=True, cutie_device="cpu")
    mgr = CutieMaskManager(tmp_path / "clip.mp4", adapter, cfg)
    monkeypatch.setattr(
        "annolid.tracking.cutie_mask_manager.CutieCoreVideoProcessor", _RealCoreProc
    )
    monkeypatch.setattr(
        "annolid.tracking.cutie_mask_manager.InferenceCore", _make_real_core
    )

    reg = InstanceRegistry()
    m1 = np.zeros((32, 32), dtype=bool)
    m1[4:14, 4:14] = True
    m2 = np.zeros((32, 32), dtype=bool)
    m2[18:28, 18:28] = True
    reg.ensure_instance("m1").set_mask(bitmap=m1, polygon=None)
    reg.ensure_instance("m2").set_mask(bitmap=m2, polygon=None)

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    mgr.prime(0, frame, reg)
    assert mgr.ready() is True
    out = mgr.update_masks(1, frame, reg)
    assert set(out) == {"m1", "m2"}
    assert out["m1"].mask_bitmap.shape == (32, 32)
    assert out["m1"].mask_bitmap[8, 8] and not out["m1"].mask_bitmap[22, 22]
    assert out["m2"].mask_bitmap[22, 22] and not out["m2"].mask_bitmap[8, 8]

    # Maskless re-prime clears _initialized instead of keeping stale masks alive.
    mgr.prime(2, frame, InstanceRegistry())
    assert mgr.ready() is False

    # 2. run_bidirectional_vos_segment with REAL InferenceCore on duplicate class label ("mouse") + group_ids.
    vid_path = tmp_path / "two_mice.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 32)
    )
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()

    seed = {
        "version": "5.0.1",
        "flags": {},
        "shapes": [
            {
                "label": "mouse",
                "group_id": 1,
                "shape_type": "polygon",
                "points": [[4, 4], [13, 4], [13, 13], [4, 13]],
                "flags": {},
            },
            {
                "label": "mouse",
                "group_id": 2,
                "shape_type": "polygon",
                "points": [[18, 18], [27, 18], [27, 27], [18, 27]],
                "flags": {},
            },
        ],
        "imageHeight": 32,
        "imageWidth": 32,
    }
    s0 = tmp_path / "s0.json"
    s3 = tmp_path / "s3.json"
    s0.write_text(json.dumps(seed), encoding="utf-8")
    s3.write_text(json.dumps(seed), encoding="utf-8")

    monkeypatch.setattr(bc, "CutieCoreVideoProcessor", _RealCoreProc)
    monkeypatch.setattr(bc, "InferenceCore", _make_real_core)
    res = run_bidirectional_vos_segment(
        vid_path,
        start_seed_json=s0,
        end_seed_json=s3,
        output_dir=tmp_path / "bidir_real",
        start_frame=0,
        end_frame=3,
        device="cpu",
    )
    assert res.total_frames == 4
    assert res.agreed_frames == 4


def test_bidirectional_verification_duplicate_class_label_swap_and_repair(
    tmp_path: Path,
) -> None:
    """Two animals sharing label 'mouse' with distinct group_id must detect and repair swaps."""
    from annolid.postprocessing.bidirectional_verification import (
        compare_bidirectional_tracks,
        swap_span_identities,
    )

    fwd_dir = tmp_path / "fwd"
    bwd_dir = tmp_path / "bwd"
    merged_dir = tmp_path / "merged"
    fwd_dir.mkdir()
    bwd_dir.mkdir()

    box_a = [[4, 4], [16, 4], [16, 16], [4, 16]]
    box_b = [[24, 24], [36, 24], [36, 36], [24, 36]]

    def _frame_payload(gid_a: int, gid_b: int) -> dict:
        return {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse",
                    "group_id": gid_a,
                    "shape_type": "polygon",
                    "points": box_a,
                    "flags": {},
                },
                {
                    "label": "mouse",
                    "group_id": gid_b,
                    "shape_type": "polygon",
                    "points": box_b,
                    "flags": {},
                },
            ],
            "imageHeight": 40,
            "imageWidth": 40,
        }

    for f in range(3):
        (fwd_dir / f"clip_{f:09d}.json").write_text(
            json.dumps(_frame_payload(1, 2)), encoding="utf-8"
        )
        # Backward frame 1 swaps group_id 1 <-> 2!
        (bwd_dir / f"clip_{f:09d}.json").write_text(
            json.dumps(_frame_payload(2, 1) if f == 1 else _frame_payload(1, 2)),
            encoding="utf-8",
        )

    res = compare_bidirectional_tracks(fwd_dir, bwd_dir, merged_output_dir=merged_dir)
    assert res.identity_swap_frames == 1
    assert res.spans[0].kind == "identity_swap"
    assert res.spans[0].swapped_pairs == (("mouse#1", "mouse#2"),)

    # Swapping composite keys mouse#1 <-> mouse#2 swaps group_id on frame 1 cleanly.
    updated = swap_span_identities(
        merged_dir,
        bwd_dir,
        frame_start=1,
        frame_end=1,
        label_a="mouse#1",
        label_b="mouse#2",
    )
    assert updated == 1
    fixed = json.loads((merged_dir / "clip_000000001.json").read_text(encoding="utf-8"))
    by_points = {tuple(map(tuple, s["points"])): s["group_id"] for s in fixed["shapes"]}
    assert by_points[tuple(map(tuple, box_a))] == 1
    assert by_points[tuple(map(tuple, box_b))] == 2


def test_kpseg_fallback_to_track_false_and_smoother_nan_guards() -> None:
    """fallback_to_track=False projects to mask rather than prev_xy; NaN tracker coords never crash."""
    from annolid.tracking.dino_keypoint_processor import DinoKeypointVideoProcessor
    from annolid.tracking.dino_kpseg_tracker import _KPSEGInstanceContext

    proc = object.__new__(DinoKPSEGVideoProcessor)
    proc.keypoint_names = ["nose"]
    mask = np.zeros((30, 30), dtype=bool)
    mask[5:16, 5:16] = True
    ys, xs = np.nonzero(mask)
    inst = InstanceState(label="0")
    inst.keypoints["0:nose"] = KeypointState(
        key="0:nose", instance_label="0", label="nose", x=6.0, y=6.0, confidence=0.9
    )
    ctx = _KPSEGInstanceContext(
        gid=0,
        instance_key="0",
        instance=inst,
        mask=mask,
        max_jump_px=5.0,
        mask_points_xy=np.column_stack((xs, ys)).astype(np.float32),
        mask_centroid_xy=(10.0, 10.0),
    )

    # Prediction at (25, 10) is outside mask -> unreliable.
    # With fallback_to_track=False it projects to nearest mask edge (15, 10), NOT prev (6, 6)!
    coords_no_fb, _scores, ok_flags = proc._combine_pred_with_track(
        context=ctx,
        coords=[(25.0, 10.0)],
        scores=[0.9],
        min_score=0.25,
        blend_alpha=1.0,
        fallback_to_track=False,
        fallback_mode="per_keypoint",
        fallback_ratio=0.5,
    )
    assert ok_flags == [False]
    assert coords_no_fb[0] == pytest.approx((15.0, 10.0))

    # DinoKeypointVideoProcessor._apply_smoother_to_results guards NaN coords cleanly.
    kp_proc = object.__new__(DinoKeypointVideoProcessor)
    kp_proc.config = CutieDinoTrackerConfig(mask_enforce_position=True)
    kp_proc._smoother = KeypointSmoother(mode="ema", fps=30.0, ema_alpha=0.5)
    reg = InstanceRegistry()
    reg.register_keypoint(
        KeypointState(key="k1", instance_label="m0", label="nose", x=5.0, y=5.0)
    )
    results = [
        {"id": "k1", "x": 5.0, "y": 5.0, "visible": True, "confidence": 0.9},
        {
            "id": "k1",
            "x": float("nan"),
            "y": float("inf"),
            "visible": True,
            "confidence": 0.9,
        },
    ]
    kp_proc._apply_smoother_to_results(results, {"m0": mask}, reg, frame_number=1)
    assert math.isfinite(float(results[1]["x"]))
    assert math.isfinite(float(results[1]["y"]))
