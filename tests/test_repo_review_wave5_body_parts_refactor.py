"""Wave 5A regression tests: body_parts.py decomposition, re-export parity,
lean-install safety, silent-catch triage, and direct helper smoke coverage.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
import subprocess
import sys
import textwrap
from typing import Any

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SEG_DIR = REPO_ROOT / "annolid" / "segmentation"


def _assert_sorted_literal_all(module_path: Path, module_obj: Any) -> None:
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


# ---------------------------------------------------------------------------
# 1. Direct imports, sorted literal __all__, re-export parity & LOC reduction
# ---------------------------------------------------------------------------


def test_body_parts_new_modules_all_and_reexport_parity() -> None:
    from annolid.segmentation import (
        body_parts,
        body_parts_geometry,
        body_parts_pose,
        body_parts_scoring,
    )

    _assert_sorted_literal_all(SEG_DIR / "body_parts_geometry.py", body_parts_geometry)
    _assert_sorted_literal_all(SEG_DIR / "body_parts_pose.py", body_parts_pose)
    _assert_sorted_literal_all(SEG_DIR / "body_parts_scoring.py", body_parts_scoring)
    _assert_sorted_literal_all(SEG_DIR / "body_parts.py", body_parts)

    geometry_reexports = (
        "_FullFrameInstanceTrack",
        "_InstanceCrop",
        "_bridge_disconnected_mask_islands",
        "_build_csr_geodesic_graph",
        "_clean_part_components",
        "_compute_crop_edge_strength",
        "_l2_normalize_channels",
        "_l2_normalize_vec",
        "_largest_valid_polygon",
        "_mask_to_largest_polygon",
        "_polygonize_crop_parts",
        "_prepare_instance_crop",
        "_rasterize_polygon",
        "_scale_keypoints_to_work",
        "_split_merged_parent_blob",
        "compute_masked_geodesic_distances",
        "parse_frame_instances_and_seed_parts",
    )
    for sym in geometry_reexports:
        assert getattr(body_parts, sym) is getattr(body_parts_geometry, sym), (
            f"body_parts.{sym} must re-export body_parts_geometry.{sym}"
        )

    pose_reexports = (
        "BodyFramePose",
        "_compute_geodesic_spine_pair",
        "_estimate_intrinsic_appearance_dipole",
        "_trace_medial_bone_on_canvas",
        "estimate_body_frame_pose",
    )
    for sym in pose_reexports:
        assert getattr(body_parts, sym) is getattr(body_parts_pose, sym), (
            f"body_parts.{sym} must re-export body_parts_pose.{sym}"
        )

    scoring_reexports = (
        "BodyPartPrototype",
        "_FAST_CHROMA_STRUCT_WEIGHTS",
        "_TemporalInstanceState",
        "_UNASSIGNED_PART",
        "_apply_area_guardrail_and_disjoint_assignment",
        "_build_prototype_from_mask",
        "_default_unsupervised_part_names",
        "_extract_fast_crop_features",
        "_fit_ridge_seed_probe",
        "_foreground_lab_l_mean",
        "_merge_posture_archetypes",
        "_merge_prototype_lists",
        "_postprocess_dino_crop_tensor",
        "_potts_smooth_probabilities",
        "_project_temporal_prior",
        "_prototype_pixel_similarity",
        "_score_keypoint_guided_parts",
        "_score_seeded_parts",
        "_score_unsupervised_parts",
        "_select_diverse_prototypes",
        "guided_filter_probabilities",
    )
    for sym in scoring_reexports:
        assert getattr(body_parts, sym) is getattr(body_parts_scoring, sym), (
            f"body_parts.{sym} must re-export body_parts_scoring.{sym}"
        )

    # Verify Segmenter and VideoProcessor retain all legacy methods.
    for method in (
        "fit_seed_frame",
        "segment_instance",
        "segment_frame",
        "reset_temporal_state",
        "_postprocess_dino_crop_tensor",
        "_fit_ridge_seed_probe",
        "_scale_keypoints_to_work",
        "_build_prototype_from_mask",
        "_merge_prototype_lists",
        "_resolve_mode_for_instance",
        "_project_temporal_prior",
        "_score_seeded_parts",
        "_score_keypoint_guided_parts",
        "_default_unsupervised_part_names",
        "_score_unsupervised_parts",
        "_apply_area_guardrail_and_disjoint_assignment",
        "_clean_part_components",
        "_polygonize_crop_parts",
        "_mask_to_largest_polygon",
        "_split_merged_parent_blob",
    ):
        assert hasattr(body_parts.InstanceBodyPartSegmenter, method)


def test_body_parts_loc_reduction_and_zero_broad_silent_except_pass() -> None:
    body_parts_path = SEG_DIR / "body_parts.py"
    loc = len(body_parts_path.read_text(encoding="utf-8").splitlines())
    # Original monolithic file was 5,225 LOC.
    assert loc < 2500, f"Expected body_parts.py LOC < 2500, got {loc}"

    triaged_paths = (
        SEG_DIR / "body_parts.py",
        SEG_DIR / "body_parts_geometry.py",
        SEG_DIR / "body_parts_pose.py",
        SEG_DIR / "body_parts_scoring.py",
    )
    silent_broad: list[str] = []
    any_broad: list[str] = []
    for path in triaged_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id == "Exception"
            )
            if is_broad:
                any_broad.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
                if is_pass:
                    silent_broad.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert silent_broad == [], f"Found broad silent except-pass: {silent_broad}"
    assert any_broad == [], f"Found untriaged broad except Exception: {any_broad}"


# ---------------------------------------------------------------------------
# 2. Lean-install import safety & triaged exception debug logging
# ---------------------------------------------------------------------------


def test_body_parts_modules_lean_install_import_safety() -> None:
    """All 4 body_parts modules must import cleanly without optional ML/SciPy deps."""
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "torch", "torchvision", "torchaudio", "ultralytics",
            "matplotlib", "scipy", "sklearn", "skimage", "h5py",
            "pandas", "transformers", "onnxruntime", "diffusers",
            "lancedb", "fitz", "gdown", "tensorboard", "openai",
            "anthropic", "sounddevice", "librosa", "pyvips",
            "openslide", "ffpyplayer",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(
                        f"Blocked optional dep: {fullname}", name=fullname
                    )
                return None

        sys.meta_path.insert(0, Blocker())

        for mod in (
            "annolid.segmentation.body_parts_geometry",
            "annolid.segmentation.body_parts_pose",
            "annolid.segmentation.body_parts_scoring",
            "annolid.segmentation.body_parts",
        ):
            importlib.import_module(mod)
        print("WAVE5A_BODY_PARTS_LEAN_OK")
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
    assert "WAVE5A_BODY_PARTS_LEAN_OK" in proc.stdout


def test_triaged_exception_handlers_emit_debug_logs_without_crashing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from annolid.segmentation import body_parts, body_parts_geometry

    class _BrokenLoader:
        def release(self) -> None:
            raise RuntimeError("simulated video release error")

    class _BrokenSignal:
        def emit(self, _value: Any) -> None:
            raise RuntimeError("simulated signal error")

    class _BrokenWorker:
        progress_reported = _BrokenSignal()
        message_reported = _BrokenSignal()

        def is_stopped(self) -> bool:
            raise RuntimeError("simulated worker state error")

    proc = object.__new__(body_parts.InstanceBodyPartVideoProcessor)
    proc.video_loader = _BrokenLoader()
    proc.pred_worker = _BrokenWorker()
    proc._stop_event = None
    proc.results_folder = tmp_path
    proc.config = body_parts.BodyPartSegmentationConfig()

    bad_json_path = tmp_path / "clip_000000000.json"
    bad_json_path.write_text("{corrupt json", encoding="utf-8")

    # Malformed parent polygon triggers narrowed Shapely/Type/Value handler in geometry module.
    crop_mask = np.zeros((32, 32), dtype=bool)
    crop_mask[4:28, 4:28] = True
    part_masks = {"head": crop_mask.copy()}

    annolid_root_logger = logging.getLogger("annolid")
    prev_propagate = annolid_root_logger.propagate
    annolid_root_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger=annolid_root_logger.name):
            proc.cleanup()
            assert proc._should_stop() is False
            proc._report_progress(50, "halfway")
            proc._write_updated_frame_payload(
                0,
                bad_json_path,
                {
                    "version": "5.0.1",
                    "shapes": [],
                    "imageHeight": 32,
                    "imageWidth": 32,
                },
            )
            polys = body_parts_geometry.polygonize_crop_parts(
                part_masks,
                {"head": 0.9},
                crop_mask,
                (0, 0, 32, 32),
                parent_polygon=[("bad", "coord"), (1.0, 2.0), (3.0, 4.0)],  # type: ignore[list-item]
            )
    finally:
        annolid_root_logger.propagate = prev_propagate

    assert "head" in polys and len(polys["head"]) >= 1
    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Failed to release video loader during cleanup" in messages
    assert "Failed to query worker stop state via is_stopped" in messages
    assert "Failed to emit progress_reported signal" in messages
    assert "Failed to emit message_reported signal" in messages
    assert "Failed to inspect existing frame JSON stub" in messages
    assert "Failed to construct parent polygon geometry" in messages


# ---------------------------------------------------------------------------
# 3. Direct smoke tests for extracted geometry, pose, and scoring helpers
# ---------------------------------------------------------------------------


def _make_synthetic_rodent_frame() -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, tuple[float, float]],
]:
    """Create a 120x160 RGB frame with a horizontal color-distinct head/torso/tail rodent."""
    H, W = 120, 160
    frame = np.full((H, W, 3), 25, dtype=np.uint8)
    head_mask = np.zeros((H, W), dtype=bool)
    torso_mask = np.zeros((H, W), dtype=bool)
    tail_mask = np.zeros((H, W), dtype=bool)

    cv2.ellipse(head_mask.view(np.uint8), (112, 60), (14, 12), 0, 0, 360, 1, -1)
    cv2.ellipse(torso_mask.view(np.uint8), (74, 60), (28, 18), 0, 0, 360, 1, -1)
    cv2.rectangle(tail_mask.view(np.uint8), (22, 57), (48, 63), 1, -1)

    head_mask &= ~torso_mask
    tail_mask &= ~torso_mask
    inst_mask = head_mask | torso_mask | tail_mask

    frame[head_mask] = (210, 90, 80)
    frame[torso_mask] = (120, 175, 110)
    frame[tail_mask] = (90, 120, 215)

    kps = {
        "nose": (124.0, 60.0),
        "neck": (98.0, 60.0),
        "body_center": (74.0, 60.0),
        "tail_base": (48.0, 60.0),
        "tail_tip": (24.0, 60.0),
    }
    return (
        frame,
        inst_mask,
        {"head": head_mask, "torso": torso_mask, "tail": tail_mask},
        kps,
    )


def test_body_parts_geometry_helpers_smoke() -> None:
    from annolid.segmentation import body_parts_geometry as geom

    frame, inst_mask, part_masks_full, kps = _make_synthetic_rodent_frame()
    crop = geom.prepare_instance_crop(
        frame, inst_mask, crop_size=128, padding_ratio=0.12
    )
    assert crop is not None
    assert crop.work_mask.any()

    kps_work = geom.scale_keypoints_to_work(kps, crop)
    assert set(kps_work.keys()) == set(kps.keys())

    # Bridge narrow occluder gap between two disconnected fragments.
    split_mask = np.zeros((40, 80), dtype=bool)
    split_mask[14:26, 10:34] = True
    split_mask[14:26, 42:66] = True
    bridged = geom.bridge_disconnected_mask_islands(split_mask, max_gap_px=15)
    n_cc, _ = cv2.connectedComponents(bridged.astype(np.uint8), connectivity=8)
    assert n_cc == 2  # background + 1 connected foreground component

    # Geodesic distance and edge strength inside crop.
    edge = geom.compute_crop_edge_strength(crop.work_rgb, crop.work_mask)
    assert edge.shape == crop.work_mask.shape
    seed0 = np.zeros_like(crop.work_mask, dtype=bool)
    ys, xs = np.nonzero(crop.work_mask)
    seed0[int(ys[0]), int(xs[0])] = True
    dists = geom.compute_masked_geodesic_distances(
        [seed0], crop.work_mask, edge_strength=edge, edge_weight=2.0
    )
    assert dists.shape == (1, *crop.work_mask.shape)
    assert np.isfinite(dists[0, crop.work_mask]).all()
    assert np.isinf(dists[0, ~crop.work_mask]).all()

    # Polygonization produces disjoint polygons strictly within parent bbox.
    cx0, cy0, cx1, cy1 = crop.crop_bbox
    crop_parts = {
        k: m[cy0:cy1, cx0:cx1] & crop.crop_mask for k, m in part_masks_full.items()
    }
    polys = geom.polygonize_crop_parts(
        crop_parts,
        {"head": 0.95, "torso": 0.90, "tail": 0.85},
        crop.crop_mask,
        crop.crop_bbox,
        min_part_area_px=6,
        polygon_epsilon=1.0,
    )
    assert set(polys.keys()) == {"head", "torso", "tail"}
    for plist in polys.values():
        assert len(plist) >= 1 and len(plist[0]) >= 3

    # Split merged parent blob across two adjacent animals.
    H, W = 100, 140
    rgb_two = np.full((H, W, 3), 20, dtype=np.uint8)
    m_two = np.zeros((H, W), dtype=bool)
    cv2.ellipse(m_two.view(np.uint8), (45, 50), (24, 16), 0, 0, 360, 1, -1)
    cv2.ellipse(m_two.view(np.uint8), (85, 50), (24, 16), 0, 0, 360, 1, -1)
    rgb_two[m_two] = (150, 140, 130)
    tracks = {
        "mouse_1": geom.FullFrameInstanceTrack(
            centroid_x=42.0,
            centroid_y=50.0,
            vel_x=0.0,
            vel_y=0.0,
            ema_area=1100.0,
            mean_lab=np.array([140.0, 128.0, 128.0], dtype=np.float32),
            last_group_id=1,
        ),
        "mouse_2": geom.FullFrameInstanceTrack(
            centroid_x=88.0,
            centroid_y=50.0,
            vel_x=0.0,
            vel_y=0.0,
            ema_area=1100.0,
            mean_lab=np.array([140.0, 128.0, 128.0], dtype=np.float32),
            last_group_id=2,
        ),
    }
    split = geom.split_merged_parent_blob(
        rgb_two, m_two, ["mouse_1", "mouse_2"], full_frame_tracks=tracks
    )
    assert split is not None
    assert set(split.keys()) == {"mouse_1", "mouse_2"}
    assert not np.any(split["mouse_1"] & split["mouse_2"])
    assert int(np.count_nonzero(split["mouse_1"])) > 200
    assert int(np.count_nonzero(split["mouse_2"])) > 200

    # LabelMe payload parsing with nested seed part + visible keypoint.
    payload = {
        "imageHeight": 100,
        "imageWidth": 100,
        "shapes": [
            {
                "label": "mouse_1",
                "shape_type": "polygon",
                "group_id": 1,
                "points": [[10, 10], [80, 10], [80, 80], [10, 80]],
            },
            {
                "label": "head",
                "shape_type": "polygon",
                "group_id": 1,
                "points": [[55, 20], [75, 20], [75, 70], [55, 70]],
            },
            {
                "label": "nose",
                "shape_type": "point",
                "group_id": 1,
                "points": [[72, 45]],
            },
        ],
    }
    p_masks, _p_polys, _p_gids, s_parts, kps_inst = (
        geom.parse_frame_instances_and_seed_parts(
            payload, default_height=100, default_width=100, infer_nested_seeds=True
        )
    )
    assert "mouse_1" in p_masks
    assert "head" in s_parts.get("mouse_1", {})
    assert "nose" in kps_inst.get("mouse_1", {})


def test_body_parts_pose_helpers_smoke() -> None:
    from annolid.segmentation import body_parts_geometry as geom
    from annolid.segmentation import body_parts_pose as pose_mod

    frame, inst_mask, _parts, kps = _make_synthetic_rodent_frame()
    crop = geom.prepare_instance_crop(
        frame, inst_mask, crop_size=128, padding_ratio=0.12
    )
    assert crop is not None
    kps_work = geom.scale_keypoints_to_work(kps, crop)

    pose = pose_mod.estimate_body_frame_pose(crop.work_mask, keypoints_work=kps_work)
    # Nose is on the right (+x), tail is on the left (-x), so axial_vec.x > 0.8.
    assert pose.axial_vec[0] > 0.8
    assert pose.aspect_ratio > 1.3
    assert pose.u_map.shape == crop.work_mask.shape

    # Keypoint-guided skeleton geometry produces valid seed masks for head, torso, tail.
    kp_geom = pose_mod.build_keypoint_guided_seed_geometry(
        crop.work_mask, pose, kps_work, keypoint_granularity="coarse"
    )
    assert kp_geom is not None
    assert set(kp_geom.part_labels) == {"head", "torso", "tail"}
    assert len(kp_geom.seed_masks) == 3
    assert all(np.any(sm) for sm in kp_geom.seed_masks)

    # C-shaped silhouette triggers medial-axis curving and tortuosity > 1.18.
    c_mask = np.zeros((80, 80), dtype=bool)
    cv2.ellipse(c_mask.view(np.uint8), (40, 40), (26, 26), 0, 35, 325, 1, thickness=9)
    c_pose = pose_mod.estimate_body_frame_pose(c_mask)
    assert c_pose.tortuosity > 1.18

    canvas = np.zeros((80, 80), dtype=np.uint8)
    pose_mod.trace_medial_bone_on_canvas(
        canvas,
        c_mask,
        c_pose.thickness_map,
        p0=(61.0, 25.0),
        p1=(61.0, 55.0),
        radius=1,
        prefer_thin=False,
    )
    assert np.any(canvas > 0)


def test_body_parts_scoring_helpers_smoke() -> None:
    from annolid.segmentation.body_parts import BodyPartSegmentationConfig
    from annolid.segmentation import body_parts_geometry as geom
    from annolid.segmentation import body_parts_pose as pose_mod
    from annolid.segmentation import body_parts_scoring as scoring

    frame, inst_mask, part_masks_full, kps = _make_synthetic_rodent_frame()
    cfg = BodyPartSegmentationConfig(mode="auto", feature_backend="fast")
    crop = geom.prepare_instance_crop(
        frame, inst_mask, crop_size=cfg.crop_size, padding_ratio=cfg.crop_padding_ratio
    )
    assert crop is not None
    kps_work = geom.scale_keypoints_to_work(kps, crop)
    feats = scoring.extract_fast_crop_features(crop.work_rgb, crop.work_mask)
    assert feats.shape == (11, *crop.work_mask.shape)

    pose = pose_mod.estimate_body_frame_pose(
        crop.work_mask, keypoints_work=kps_work, features=feats
    )
    l_mean = scoring.foreground_lab_l_mean(crop.work_rgb, crop.work_mask)
    assert 0.0 <= l_mean <= 255.0

    # Build prototypes + closed-form ridge seed probe.
    cx0, cy0, cx1, cy1 = crop.crop_bbox
    seed_work = {
        k: m[cy0:cy1, cx0:cx1] & crop.work_mask for k, m in part_masks_full.items()
    }
    protos = []
    for pname, pm in seed_work.items():
        pr = scoring.build_prototype_from_mask(
            part_label=pname,
            part_work_mask=pm,
            instance_work_mask=crop.work_mask,
            features=feats,
            pose=pose,
            coat_l_mean=l_mean,
        )
        assert pr is not None
        protos.append(pr)

    part_order = tuple(p.part_label for p in protos)
    w_ridge = scoring.fit_ridge_seed_probe(
        feats, pose, crop.work_mask, part_order, seed_work
    )
    assert w_ridge is not None
    assert w_ridge.shape == (3, feats.shape[0] + 4)
    assert np.isfinite(w_ridge).all()

    # Seeded scorer + Potts + guided filter + disjoint assignment.
    inst_protos = {"mouse_1": protos}
    labels_s, probs_s, used_s = scoring.score_seeded_parts(
        "mouse_1",
        crop,
        feats,
        pose,
        kps_work,
        config=cfg,
        instance_prototypes=inst_protos,
        shared_prototypes=[],
        instance_ridge_probes={"mouse_1": (part_order, w_ridge, l_mean)},
        temporal_states={},
    )
    assert labels_s == list(part_order)
    assert used_s is protos
    assert probs_s.shape == (3, *crop.work_mask.shape)
    assert np.allclose(probs_s[:, crop.work_mask].sum(axis=0), 1.0, atol=1e-4)
    assert np.all(probs_s[:, ~crop.work_mask] == 0.0)

    gf_probs = scoring.guided_filter_probabilities(
        crop.work_rgb, probs_s, crop.work_mask, radius=3, eps=1e-3
    )
    potts_probs = scoring.potts_smooth_probabilities(
        crop.work_rgb, gf_probs, crop.work_mask, labels_s, iterations=2, weight=0.25
    )
    assert np.allclose(potts_probs[:, crop.work_mask].sum(axis=0), 1.0, atol=1e-4)
    assert np.all(potts_probs[:, ~crop.work_mask] == 0.0)

    part_masks_out, confs_out = scoring.apply_area_guardrail_and_disjoint_assignment(
        labels_s,
        potts_probs,
        crop.crop_rgb,
        crop.crop_mask,
        used_s,
        config=cfg,
        full_partition=True,
    )
    assert set(part_masks_out.keys()) == {"head", "torso", "tail"}
    assert all(0.0 <= c <= 1.0 for c in confs_out.values())
    # Mutual exclusivity check.
    union = np.zeros_like(crop.crop_mask, dtype=np.int32)
    for pm in part_masks_out.values():
        union += pm.astype(np.int32)
    assert int(union.max()) == 1

    # Keypoint-guided & unsupervised scorers directly.
    labels_kp, probs_kp = scoring.score_keypoint_guided_parts(
        "mouse_1",
        crop,
        feats,
        pose,
        kps_work,
        config=cfg,
        temporal_states={},
    )
    assert set(labels_kp) == {"head", "torso", "tail"}
    assert probs_kp.shape == (3, *crop.work_mask.shape)

    unsup_protos: dict[str, list[scoring.BodyPartPrototype]] = {}
    labels_u, probs_u = scoring.score_unsupervised_parts(
        "mouse_1",
        crop,
        feats,
        pose,
        config=cfg,
        unsupervised_prototypes=unsup_protos,
        temporal_states={},
    )
    assert labels_u == ["head", "torso", "tail"]
    assert probs_u.shape == (3, *crop.work_mask.shape)
    assert "mouse_1" in unsup_protos
