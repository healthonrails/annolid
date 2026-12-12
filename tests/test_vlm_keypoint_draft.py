"""Tests for zero-shot VLM Keypoint Draft workflow (Kawakita 2026, arXiv:2612.13460v1)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import pytest

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_schema import (
    PoseSchema,
    default_keypoint_descriptions,
    get_pose_schema_preset,
)
from annolid.services.vlm_keypoint_draft import (
    KeypointDefinition,
    KeypointDraftConfig,
    SESSION_FILENAME,
    TargetAnimalSpec,
    VLMKeypointPrediction,
    VLMModelSpec,
    apply_multi_model_consensus,
    build_keypoint_draft_prompt,
    calibrate_disagreement_cutoff,
    draft_keypoints_for_image,
    estimate_request_cost_usd,
    evaluate_vlm_draft_against_reference,
    export_keypoint_draft_dataset,
    is_shape_manually_verified,
    mark_session_keypoint_verified,
    parse_vlm_keypoint_response,
    read_image_dimensions,
    resolve_coord_scale,
    run_vlm_keypoint_draft_batch,
)


def _write_minimal_png(path: Path, width: int = 200, height: int = 100) -> Path:
    """Write a valid RGB PNG using stdlib only (no PIL/cv2 required)."""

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
# 1. PoseSchema descriptions & paper presets
# ---------------------------------------------------------------------------


def test_pose_schema_descriptions_backward_compat_and_presets(tmp_path: Path) -> None:
    plain = PoseSchema(keypoints=["nose", "tail_base"], edges=[("nose", "tail_base")])
    assert "keypoint_descriptions" not in plain.to_dict()

    ap10k = get_pose_schema_preset("Quadruped AP-10K (17 keypoints)")
    assert len(ap10k.keypoints) == 17
    assert "stifle" in ap10k.keypoint_descriptions["left_hip"].lower()
    assert "hock" in ap10k.keypoint_descriptions["left_knee"].lower()

    mars_frontal = get_pose_schema_preset("Mouse MARS Frontal (11 keypoints)")
    assert len(mars_frontal.keypoints) == 11
    assert "snout" in mars_frontal.keypoint_descriptions["nose"].lower()

    mirror = get_pose_schema_preset("Mouse Mirror-Mouse Dual-View (14 keypoints)")
    assert len(mirror.keypoints) == 14
    assert "mirror" in mirror.keypoint_descriptions["nose_bottom"].lower()

    saved = ap10k.save(tmp_path / "pose_schema.json")
    reloaded = PoseSchema.load(saved)
    assert reloaded.keypoint_descriptions == ap10k.keypoint_descriptions

    filled = default_keypoint_descriptions(
        ["nose", "custom_whisker_pad"], existing={"nose": "Custom nose tip."}
    )
    assert filled["nose"] == "Custom nose tip."
    assert "custom whisker pad" in filled["custom_whisker_pad"].lower()


# ---------------------------------------------------------------------------
# 2. Coordinate scales, prompting, and JSON response parsing
# ---------------------------------------------------------------------------


def test_resolve_coord_scale_follows_kawakita_2026_protocol() -> None:
    gemini = VLMModelSpec(provider="gemini", model="gemini-4-neon")
    openai_spec = VLMModelSpec(provider="openai", model="gpt-4o")
    anthropic_spec = VLMModelSpec(provider="anthropic", model="claude-opus-4")

    # Confidence study uses 0-1000 for all models.
    assert resolve_coord_scale(openai_spec, request_confidence=True) == "norm_1000"
    assert resolve_coord_scale(anthropic_spec, request_confidence=True) == "norm_1000"
    assert resolve_coord_scale(gemini, request_confidence=True) == "norm_1000"

    # Non-confidence protocol: pixels for OpenAI/Anthropic, 0-1000 for Gemini/Qwen/Gemma.
    assert resolve_coord_scale(openai_spec, request_confidence=False) == "pixels"
    assert resolve_coord_scale(anthropic_spec, request_confidence=False) == "pixels"
    assert resolve_coord_scale(gemini, request_confidence=False) == "norm_1000"
    assert (
        resolve_coord_scale(
            VLMModelSpec(provider="openrouter", model="qwen/qwen3.8-27b"),
            request_confidence=False,
        )
        == "norm_1000"
    )

    # Explicit scale overrides always win.
    assert (
        resolve_coord_scale(gemini, requested_scale="pixels", request_confidence=True)
        == "pixels"
    )


def test_prompt_builder_and_response_parser_norm1000_and_confidence() -> None:
    kps = [
        KeypointDefinition("nose", "Tip of the snout"),
        KeypointDefinition("left_front_paw", "Center of the left forepaw"),
        KeypointDefinition("tail_base", "Junction of tail and rump"),
        KeypointDefinition("tail_tip", "Distal end of the tail"),
    ]
    prompt = build_keypoint_draft_prompt(
        keypoints=kps,
        image_width=400,
        image_height=200,
        coord_scale="norm_1000",
        occlusion_policy="visible_occluded_unknown",
        request_confidence=True,
        target_animal=TargetAnimalSpec("black_mouse", "the black-coated mouse"),
        view_context="overhead open-field arena",
    )
    assert "0-1000 normalized" in prompt
    assert "PCK@10%" in prompt
    assert "the black-coated mouse" in prompt
    assert "`nose`: Tip of the snout" in prompt

    raw_response = """Here are the coordinates:
```json
{
  "keypoints": {
    "nose": {"x": 500, "y": 250, "status": "visible", "confidence": 0.94},
    "left_front_paw": {"x": 400, "y": 500, "status": "occluded", "confidence": "65%"},
    "tail_base": {"x": 2000, "y": 500, "status": "visible", "confidence": 0.9},
    "tail_tip": {"x": null, "y": null, "status": "unknown", "confidence": 0.0}
  }
}
```"""
    preds, warnings = parse_vlm_keypoint_response(
        raw_response,
        keypoints=kps,
        image_width=400,
        image_height=200,
        coord_scale="norm_1000",
        confidence_threshold=0.70,
    )
    assert preds["nose"].has_coords
    assert preds["nose"].x == pytest.approx(200.0)
    assert preds["nose"].y == pytest.approx(50.0)
    assert preds["nose"].confidence == pytest.approx(0.94)
    assert not preds["nose"].needs_review

    assert preds["left_front_paw"].has_coords
    assert preds["left_front_paw"].visibility == int(KeypointVisibility.OCCLUDED)
    assert preds["left_front_paw"].confidence == pytest.approx(0.65)
    assert preds["left_front_paw"].needs_review
    assert "low_confidence" in preds["left_front_paw"].review_reasons

    # Out-of-range norm_1000 coordinate rejected cleanly.
    assert not preds["tail_base"].has_coords
    assert "invalid_coordinates" in preds["tail_base"].review_reasons
    assert warnings

    # AP-10K unknown landmark produces visibility 0 and unknown status.
    assert not preds["tail_tip"].has_coords
    assert preds["tail_tip"].status == "unknown"
    assert preds["tail_tip"].visibility == int(KeypointVisibility.MISSING)


# ---------------------------------------------------------------------------
# 3. Multi-model consensus, disagreement flagging & cutoff calibration
# ---------------------------------------------------------------------------


def test_multi_model_consensus_and_cutoff_calibration() -> None:
    primary = {
        "nose": VLMKeypointPrediction(name="nose", x=100.0, y=100.0, confidence=0.95),
        "tail_base": VLMKeypointPrediction(
            name="tail_base", x=200.0, y=100.0, confidence=0.92
        ),
        "left_paw": VLMKeypointPrediction(
            name="left_paw", x=150.0, y=120.0, confidence=0.90
        ),
    }
    verifier_a = {
        "nose": VLMKeypointPrediction(name="nose", x=103.0, y=104.0),  # d=5 px
        "tail_base": VLMKeypointPrediction(
            name="tail_base", x=280.0, y=100.0
        ),  # d=80 px
        "left_paw": VLMKeypointPrediction(
            name="left_paw",
            x=None,
            y=None,
            visibility=int(KeypointVisibility.MISSING),
            status="missing",
        ),
    }
    verifier_b = {
        "nose": VLMKeypointPrediction(name="nose", x=99.0, y=100.0),  # d=1 px
        "tail_base": VLMKeypointPrediction(name="tail_base", x=270.0, y=100.0),
        "left_paw": VLMKeypointPrediction(name="left_paw", x=151.0, y=120.0),
    }
    diag = 1000.0
    out_primary = apply_multi_model_consensus(
        primary,
        {"carbon": verifier_a, "astra": verifier_b},
        reference_diagonal=diag,
        disagreement_cutoff=0.05,
        consensus_mode="primary",
    )
    assert not out_primary["nose"].needs_review
    assert out_primary["nose"].disagreement_norm == pytest.approx(0.005)
    assert out_primary["tail_base"].needs_review
    assert "model_disagreement" in out_primary["tail_base"].review_reasons
    assert out_primary["left_paw"].needs_review
    assert "verifier_missing" in out_primary["left_paw"].review_reasons

    # Median consensus mode takes coordinate-wise median across valid models.
    out_median = apply_multi_model_consensus(
        primary,
        {"carbon": verifier_a, "astra": verifier_b},
        reference_diagonal=diag,
        disagreement_cutoff=0.05,
        consensus_mode="median",
    )
    assert out_median["nose"].x == pytest.approx(100.0)
    assert out_median["tail_base"].x == pytest.approx(270.0)

    # Disagreement cutoff calibration (largest cutoff achieving >= 95% PCK@10%).
    calib_records = []
    for i in range(40):
        # 36 low-disagreement correct points across 4 groups, 4 high-disagreement wrong points.
        calib_records.append(
            {
                "disagreement_norm": 0.01 + (i * 0.001 if i < 36 else 0.15),
                "correct": 1.0 if i < 36 else 0.0,
                "group": f"rec_{i % 4}",
            }
        )
    cal = calibrate_disagreement_cutoff(
        calib_records, target_precision=0.95, min_accepted=30, min_groups=3
    )
    assert cal.qualified
    assert cal.calibrated_cutoff is not None
    assert cal.calibrated_cutoff < 0.10
    assert cal.achieved_precision >= 0.95
    assert cal.accepted_count >= 36


# ---------------------------------------------------------------------------
# 4. Crop-from-shapes projection & manual-edit preservation + resumable batch
# ---------------------------------------------------------------------------


def test_crop_from_shapes_projects_back_to_full_frame_pixels(tmp_path: Path) -> None:
    img = _write_minimal_png(tmp_path / "frame_0001.png", width=200, height=100)
    assert read_image_dimensions(img) == (200, 100)

    # Existing animal box covering x=[100, 150], y=[20, 70] with zero padding -> crop is 50x50.
    existing_payload = {
        "shapes": [
            {
                "label": "black_mouse",
                "shape_type": "rectangle",
                "points": [[100.0, 20.0], [150.0, 70.0]],
                "flags": {},
            }
        ]
    }
    cfg = KeypointDraftConfig(
        keypoints=[KeypointDefinition("nose", "Tip of nose")],
        primary_model=VLMModelSpec("gemini", "gemini-4-neon"),
        crop_from_shapes=True,
        crop_padding_ratio=0.0,
        coord_scale="norm_1000",
    )

    def _stub_vlm(_prompt: str, crop_path: str, _spec: VLMModelSpec):
        cw, ch = read_image_dimensions(crop_path)
        assert (cw, ch) == (50, 50)
        # Center of crop (500, 500) -> (25, 25) in crop -> (125, 45) in full image.
        return json.dumps(
            {
                "keypoints": {
                    "nose": {"x": 500, "y": 500, "status": "visible", "confidence": 0.9}
                }
            }
        )

    draft = draft_keypoints_for_image(
        img, cfg, existing_payload=existing_payload, vlm_callable=_stub_vlm
    )
    assert len(draft.instances) == 1
    assert draft.instances[0].instance_label == "black_mouse"
    assert draft.instances[0].crop_bbox == (100.0, 20.0, 150.0, 70.0)
    nose = draft.instances[0].keypoints["nose"]
    assert nose.x == pytest.approx(125.0)
    assert nose.y == pytest.approx(45.0)


def test_resumable_batch_preserves_manual_edits_and_tracks_cost(tmp_path: Path) -> None:
    img0 = _write_minimal_png(tmp_path / "000000000.png", width=200, height=100)
    img1 = _write_minimal_png(tmp_path / "000000001.png", width=200, height=100)

    # Pre-seed frame 0 with an existing polygon mask that MUST never be clobbered.
    (tmp_path / "000000000.json").write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "flags": {},
                "shapes": [
                    {
                        "label": "arena_roi",
                        "points": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
                        "shape_type": "polygon",
                        "flags": {},
                    }
                ],
                "imagePath": img0.name,
                "imageData": None,
                "imageWidth": 200,
                "imageHeight": 100,
            }
        ),
        encoding="utf-8",
    )

    calls: list[str] = []

    def _stub_vlm(_prompt: str, image_path: str, _spec: VLMModelSpec):
        calls.append(Path(image_path).name)
        if Path(image_path).name == img0.name:
            payload = {
                "keypoints": {
                    "nose": {
                        "x": 500,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.92,
                    },
                    "tail_base": {
                        "x": 200,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.55,
                    },
                }
            }
        else:
            payload = {
                "keypoints": {
                    "nose": {
                        "x": 600,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.95,
                    },
                    "tail_base": {
                        "x": 300,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.88,
                    },
                }
            }
        return json.dumps(payload), {"input_tokens": 1000, "output_tokens": 200}

    cfg = KeypointDraftConfig(
        keypoints=[
            KeypointDefinition("nose", "Tip of snout"),
            KeypointDefinition("tail_base", "Junction of tail and rump"),
        ],
        primary_model=VLMModelSpec("gemini", "gemini-4-neon"),
        targets=[TargetAnimalSpec("mouse", "white mouse")],
        confidence_threshold=0.70,
        preserve_manual_edits=True,
    )

    session = run_vlm_keypoint_draft_batch(
        tmp_path, cfg, output_dir=tmp_path, resume=True, vlm_callable=_stub_vlm
    )
    assert calls == [img0.name, img1.name]
    assert (tmp_path / SESSION_FILENAME).is_file()
    assert (tmp_path / "pose_schema.json").is_file()

    # Cost accounting check.
    cost = session.cost_summary()
    assert cost.frames_completed == 2
    assert cost.total_input_tokens == 2000
    assert cost.total_output_tokens == 400
    expected_single = estimate_request_cost_usd(
        provider="gemini", model="gemini-4-neon", input_tokens=1000, output_tokens=200
    )
    assert cost.total_cost_usd == pytest.approx(expected_single * 2.0)

    # Selective review queue prioritizes frame 0 tail_base (conf 0.55 < 0.70).
    queue = session.review_queue(only_flagged=True)
    assert len(queue) == 1
    assert queue[0].keypoint_name == "tail_base"
    assert queue[0].frame_index == 0

    # Resuming without redrafting makes ZERO new VLM calls.
    calls.clear()
    run_vlm_keypoint_draft_batch(
        tmp_path, cfg, output_dir=tmp_path, resume=True, vlm_callable=_stub_vlm
    )
    assert calls == []

    # Manually edit & verify frame 0 tail_base -> confidence cleared, locked against re-runs.
    assert mark_session_keypoint_verified(
        session,
        frame_key_or_image=img0.name,
        instance_label="mouse",
        keypoint_name="tail_base",
        new_xy=(42.0, 58.0),
    )
    j0 = json.loads((tmp_path / "000000000.json").read_text(encoding="utf-8"))
    tail_shapes = [s for s in j0["shapes"] if s["label"] == "tail_base"]
    assert len(tail_shapes) == 1
    assert tail_shapes[0]["points"] == [[42.0, 58.0]]
    assert "score" not in tail_shapes[0]
    assert is_shape_manually_verified(tail_shapes[0])

    # Re-run fresh (resume=False) with different VLM coords -> manual tail_base & polygon MUST survive!
    def _stub_vlm_rerun(_prompt: str, _image_path: str, _spec: VLMModelSpec):
        return json.dumps(
            {
                "keypoints": {
                    "nose": {
                        "x": 700,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.97,
                    },
                    "tail_base": {
                        "x": 999,
                        "y": 999,
                        "status": "visible",
                        "confidence": 0.99,
                    },
                }
            }
        )

    session2 = run_vlm_keypoint_draft_batch(
        tmp_path, cfg, output_dir=tmp_path, resume=False, vlm_callable=_stub_vlm_rerun
    )
    assert session2.frames[img0.name].preserved_manual_keypoints == 1
    j0_after = json.loads((tmp_path / "000000000.json").read_text(encoding="utf-8"))
    labels_after = {s["label"]: s for s in j0_after["shapes"]}
    assert "arena_roi" in labels_after  # existing polygon preserved
    assert labels_after["tail_base"]["points"] == [
        [42.0, 58.0]
    ]  # manual edit preserved!
    assert labels_after["nose"]["points"] == [
        [140.0, 50.0]
    ]  # unverified VLM draft updated!


# ---------------------------------------------------------------------------
# 5. Audit / Calibration / Selective-Review Simulation + Export
# ---------------------------------------------------------------------------


def test_audit_calibration_selective_review_and_export(tmp_path: Path) -> None:
    draft_dir = tmp_path / "draft"
    ref_dir = tmp_path / "ref"
    draft_dir.mkdir()
    ref_dir.mkdir()

    # Build 5 frames with nose, paw, tail_base (body length L = 100 px -> PCK@10% tol = 10 px).
    for idx in range(5):
        img_name = f"{idx:09d}.png"
        _write_minimal_png(draft_dir / img_name, width=200, height=100)
        ref_shapes = [
            {
                "label": "nose",
                "points": [[150.0, 50.0]],
                "shape_type": "point",
                "flags": {"kp_visibility": 2},
            },
            {
                "label": "paw",
                "points": [[100.0, 70.0]],
                "shape_type": "point",
                "flags": {"kp_visibility": 2},
            },
            {
                "label": "tail_base",
                "points": [[50.0, 50.0]],
                "shape_type": "point",
                "flags": {"kp_visibility": 2},
            },
        ]
        # Accurate nose & paw (high conf, low disagreement); wrong tail_base on 3 frames (low conf, high disagreement).
        tail_err = 25.0 if idx < 3 else 2.0
        tail_conf = 0.40 if idx < 3 else 0.92
        tail_dis = 0.12 if idx < 3 else 0.01
        draft_shapes = [
            {
                "label": "nose",
                "points": [[151.0, 50.0]],
                "shape_type": "point",
                "flags": {
                    "kp_visibility": 2,
                    "vlm_draft": True,
                    "vlm_needs_review": False,
                },
                "score": 0.95,
                "vlm_confidence": 0.95,
                "vlm_disagreement_norm": 0.008,
            },
            {
                "label": "paw",
                "points": [[102.0, 70.0]],
                "shape_type": "point",
                "flags": {
                    "kp_visibility": 2,
                    "vlm_draft": True,
                    "vlm_needs_review": False,
                },
                "score": 0.90,
                "vlm_confidence": 0.90,
                "vlm_disagreement_norm": 0.012,
            },
            {
                "label": "tail_base",
                "points": [[50.0 + tail_err, 50.0]],
                "shape_type": "point",
                "flags": {
                    "kp_visibility": 2,
                    "vlm_draft": True,
                    "vlm_needs_review": idx < 3,
                },
                "score": tail_conf,
                "vlm_confidence": tail_conf,
                "vlm_disagreement_norm": tail_dis,
            },
        ]
        for folder, shapes in ((ref_dir, ref_shapes), (draft_dir, draft_shapes)):
            (folder / f"{idx:09d}.json").write_text(
                json.dumps(
                    {
                        "version": "5.0.0",
                        "flags": {},
                        "shapes": shapes,
                        "imagePath": img_name,
                        "imageData": None,
                        "imageWidth": 200,
                        "imageHeight": 100,
                        "instance_label": "mouse",
                    }
                ),
                encoding="utf-8",
            )

    report = evaluate_vlm_draft_against_reference(
        draft_dir,
        ref_dir,
        review_fraction=0.20,
        target_calibration_precision=0.95,
        min_calibration_accepted=5,
    )
    assert report["total_keypoints"] == 15
    assert report["valid_keypoints"] == 15
    assert report["pck"]["PCK@10%"] == pytest.approx(12.0 / 15.0)
    assert report["per_keypoint"]["tail_base"]["mean_pixel_error"] > 10.0
    assert report["per_keypoint"]["nose"]["mean_pixel_error"] == pytest.approx(1.0)
    assert report["brier_score"] is not None
    assert report["selective_review"]["confidence_gain_vs_random_pp"] > 0.0
    assert report["selective_review"]["disagreement_gain_vs_random_pp"] > 0.0
    assert report["disagreement_calibration"]["qualified"] is True
    assert report["disagreement_calibration"]["calibrated_cutoff"] < 0.10

    # Export to DeepLabCut CSV and COCO JSON (and verify flagged exclusion works).
    dlc_csv = export_keypoint_draft_dataset(
        draft_dir, tmp_path / "out_dlc.csv", target_format="deeplabcut_csv"
    )
    assert Path(dlc_csv["output_path"]).is_file()

    coco_filtered = export_keypoint_draft_dataset(
        draft_dir,
        tmp_path / "out_coco.json",
        target_format="coco_json",
        exclude_unverified_flagged=True,
    )
    coco_data = json.loads(
        Path(coco_filtered["output_path"]).read_text(encoding="utf-8")
    )
    # Unverified flagged tail_base points (frames 0..2) should be excluded.
    total_vis = sum(
        sum(1 for v in ann["keypoints"][2::3] if v > 0)
        for ann in coco_data["annotations"]
    )
    assert total_vis == 12


# ---------------------------------------------------------------------------
# 6. CLI & Sandboxed Agent Tool
# ---------------------------------------------------------------------------


def test_cli_vlm_keypoint_draft_and_audit(tmp_path: Path, monkeypatch, capsys) -> None:
    from annolid.engine.cli import _cmd_vlm_keypoint_audit, _cmd_vlm_keypoint_draft
    from annolid.engine.cli_commands.parser_builders import build_root_parser

    monkeypatch.setenv("HOME", str(tmp_path))

    img = _write_minimal_png(tmp_path / "frame_0000.png", width=200, height=100)
    parser = build_root_parser()
    args = parser.parse_args(
        [
            "vlm-keypoint-draft",
            str(img),
            "--keypoint-desc",
            "nose=Tip of nose",
            "--keypoint-desc",
            "tail_base=Base of tail",
            "--provider",
            "gemini",
            "--model",
            "gemini-4-neon",
            "--output-dir",
            str(tmp_path / "out"),
            "--json",
        ]
    )

    def _stub(_p: str, _img: str, _spec: VLMModelSpec):
        return json.dumps(
            {
                "keypoints": {
                    "nose": {
                        "x": 750,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.91,
                    },
                    "tail_base": {
                        "x": 250,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.62,
                    },
                }
            }
        )

    rc = _cmd_vlm_keypoint_draft(args, vlm_callable=_stub)
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["summary"]["frames_completed"] == 1
    assert out_json["flagged_count"] == 1

    # Self-audit against same dir -> 100% PCK@10%.
    audit_args = parser.parse_args(
        [
            "vlm-keypoint-audit",
            str(tmp_path / "out"),
            str(tmp_path / "out"),
            "--json",
        ]
    )
    rc2 = _cmd_vlm_keypoint_audit(audit_args)
    assert rc2 == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["pck"]["PCK@10%"] == pytest.approx(1.0)


def test_agent_tool_lazy_export_and_sandbox_boundaries(
    tmp_path: Path, monkeypatch
) -> None:
    from annolid.core.agent.tools import VLMKeypointDraftTool

    monkeypatch.setenv("HOME", str(tmp_path))

    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    img_in = _write_minimal_png(workspace / "frame_0.png", width=200, height=100)
    img_out = _write_minimal_png(outside / "secret.png", width=200, height=100)

    def _stub(_p: str, _img: str, _spec: VLMModelSpec):
        return json.dumps(
            {
                "keypoints": {
                    "nose": {
                        "x": 500,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.88,
                    }
                }
            }
        )

    tool = VLMKeypointDraftTool(allowed_dir=workspace, vlm_callable=_stub)

    # Reading outside workspace must be blocked.
    blocked_res = json.loads(asyncio.run(tool.execute(source_path=str(img_out))))
    assert "error" in blocked_res

    # Writing outside workspace must be blocked.
    blocked_write = json.loads(
        asyncio.run(
            tool.execute(
                source_path=str(img_in),
                output_dir=str(outside / "leak"),
            )
        )
    )
    assert "error" in blocked_write

    # Inside workspace succeeds.
    ok_res = json.loads(
        asyncio.run(
            tool.execute(
                source_path=str(img_in),
                output_dir=str(workspace / "draft_out"),
                keypoint_descriptions={"nose": "Tip of nose"},
                provider="gemini",
                model="gemini-4-neon",
            )
        )
    )
    assert "error" not in ok_res
    assert ok_res["summary"]["frames_completed"] == 1


# ---------------------------------------------------------------------------
# 7. Headless Qt GUI, Review Halo, & Canvas Manual-Edit Undo Integration
# ---------------------------------------------------------------------------


def test_gui_dialog_canvas_halo_and_manual_edit_clears_confidence(
    tmp_path: Path, monkeypatch
) -> None:
    import time

    from qtpy import QtCore, QtGui, QtWidgets

    from annolid.gui.shape import Shape
    from annolid.gui.widgets.canvas import Canvas
    from annolid.gui.widgets.vlm_keypoint_draft_dialog import VLMKeypointDraftDialog

    monkeypatch.setenv("HOME", str(tmp_path))
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    # 1. Verify Shape label badge & review halo rendering (offscreen QImage).
    sh = Shape(
        label="left_front_paw",
        shape_type="point",
        flags={
            "predicted": True,
            "vlm_draft": True,
            "vlm_needs_review": True,
            "vlm_manual_verified": False,
            "kp_visibility": 2,
            "kp_visible": True,
        },
    )
    sh.points = [QtCore.QPointF(50.0, 50.0)]
    sh.other_data = {"score": 0.65, "vlm_model": "gemini-4-neon"}
    assert "65% !" in sh._format_canvas_label_text()

    canvas_img = QtGui.QImage(120, 120, QtGui.QImage.Format_ARGB32)
    canvas_img.fill(QtCore.Qt.black)
    painter = QtGui.QPainter(canvas_img)
    sh.paint(painter, 120, 120)
    painter.end()

    # 2. Verify Canvas manual move clears confidence & review flag, and Undo restores it.
    canvas = Canvas()
    pm = QtGui.QPixmap(200, 100)
    pm.fill(QtCore.Qt.black)
    canvas.loadPixmap(pm)
    canvas.loadShapes([sh])
    assert len(canvas.shapesBackups) >= 1

    # Simulate user moving the point and finalizing move via CanvasInteractionMixin helper.
    moved = canvas.shapes[0]
    moved.points[0] = QtCore.QPointF(62.0, 55.0)
    assert canvas._mark_vlm_draft_shapes_manually_verified([moved]) == 1
    canvas.storeShapes()

    assert moved.flags["vlm_manual_verified"] is True
    assert moved.flags["vlm_needs_review"] is False
    assert moved.flags["predicted"] is False
    assert "score" not in moved.other_data
    assert "65%" not in moved._format_canvas_label_text()

    # Undo restores original flagged VLM draft state cleanly!
    canvas.restoreShape()
    restored = canvas.shapes[0]
    assert restored.flags["vlm_needs_review"] is True
    assert restored.flags["vlm_manual_verified"] is False
    assert restored.other_data.get("score") == pytest.approx(0.65)
    canvas.close()

    # 3. Verify VLMKeypointDraftDialog instantiates and drafts via stubbed callable.
    img = _write_minimal_png(tmp_path / "pilot.png", width=200, height=100)

    def _stub(_p: str, _img: str, _spec: VLMModelSpec):
        return json.dumps(
            {
                "keypoints": {
                    "nose": {
                        "x": 500,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.91,
                    },
                    "left_ear": {
                        "x": 450,
                        "y": 420,
                        "status": "visible",
                        "confidence": 0.52,
                    },
                }
            }
        )

    dlg = VLMKeypointDraftDialog(vlm_callable=_stub)
    try:
        dlg.studio.source_edit.setText(str(img))
        dlg.studio.output_dir_edit.setText(str(tmp_path))
        dlg.studio._load_schema_into_table(
            PoseSchema(
                keypoints=["nose", "left_ear"],
                keypoint_descriptions={
                    "nose": "Tip of snout",
                    "left_ear": "Base of left ear",
                },
            )
        )
        assert "Tip of snout" in dlg.studio.prompt_preview.toPlainText()

        # Run batch via dialog worker and wait for completion.
        dlg.studio._on_run_batch_clicked()
        deadline = time.monotonic() + 5.0
        while dlg.studio._active_worker is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()

        assert dlg.studio._active_worker is None
        assert dlg.studio._session is not None
        assert dlg.studio.review_table.rowCount() == 1
        assert dlg.studio.review_table.item(0, 3).text() == "left_ear"

        # Mark selected row verified -> disappears from flagged-only queue.
        dlg.studio.review_table.selectRow(0)
        dlg.studio._on_mark_selected_verified()
        assert dlg.studio.review_table.rowCount() == 0
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 8. Lean-install import safety (no eager optional ML / SDK imports)
# ---------------------------------------------------------------------------


def test_lean_install_vlm_keypoint_draft_imports_without_optional_extras() -> None:
    code = """
import builtins, sys

BLOCKED = {
    "torch", "torchvision", "ultralytics", "matplotlib", "scipy",
    "sklearn", "skimage", "h5py", "onnxruntime", "transformers",
    "diffusers", "lancedb", "fitz", "openai", "anthropic",
    "google", "pandas", "cv2", "PIL",
}
real_import = builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    root = str(name).split(".", 1)[0]
    if root in BLOCKED:
        raise ImportError(f"Blocked optional dependency in lean test: {name}")
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = guarded

import annolid.services.vlm_keypoint_draft
import annolid.services.vlm_keypoint_draft_eval
import annolid.services.vlm_keypoint_draft_providers
import annolid.services.vlm_keypoint_draft_types
import annolid.core.agent.tools
from annolid.core.agent.tools import VLMKeypointDraftTool
import annolid.engine.cli
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean import failed:\n{proc.stdout}\n{proc.stderr}"
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 9. Provider adapters (Gemini, OpenAI, Anthropic, Ollama, Antigravity CLI)
# ---------------------------------------------------------------------------


def test_provider_adapters_reasoning_effort_and_usage_extraction(
    tmp_path: Path, monkeypatch
) -> None:
    import types as pytypes

    from annolid.services.vlm_keypoint_draft import call_vlm_for_keypoint_draft

    monkeypatch.setenv("HOME", str(tmp_path))
    img = _write_minimal_png(tmp_path / "sample.png", width=160, height=120)
    sample_json = json.dumps(
        {
            "keypoints": {
                "nose": {"x": 500, "y": 500, "status": "visible", "confidence": 0.9}
            }
        }
    )

    # --- 1. Gemini (google-genai SDK with ThinkingConfig + thoughts_token_count) ---
    gemini_captured: dict = {}

    class _FakeThinkingConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeGenConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakePart:
        @staticmethod
        def from_bytes(*, data, mime_type):
            return {"bytes": len(data), "mime_type": mime_type}

        @staticmethod
        def from_text(*, text):
            return {"text": text}

    class _FakeContent:
        def __init__(self, *, role, parts):
            self.role = role
            self.parts = parts

    class _FakeGeminiClient:
        def __init__(self, **kwargs):
            gemini_captured["init"] = kwargs
            self.models = self

        def generate_content(self, **kwargs):
            gemini_captured["call"] = kwargs
            usage = pytypes.SimpleNamespace(
                prompt_token_count=1200,
                candidates_token_count=150,
                thoughts_token_count=350,
            )
            return pytypes.SimpleNamespace(text=sample_json, usage_metadata=usage)

    fake_google = pytypes.ModuleType("google")
    fake_genai = pytypes.ModuleType("google.genai")
    fake_genai_types = pytypes.ModuleType("google.genai.types")
    fake_genai.Client = _FakeGeminiClient
    fake_genai_types.Part = _FakePart
    fake_genai_types.Content = _FakeContent
    fake_genai_types.GenerateContentConfig = _FakeGenConfig
    fake_genai_types.ThinkingConfig = _FakeThinkingConfig
    fake_google.genai = fake_genai
    fake_genai.types = fake_genai_types
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_genai_types)

    text_g, usage_g = call_vlm_for_keypoint_draft(
        prompt="locate nose",
        image_path=img,
        model_spec=VLMModelSpec("gemini", "gemini-4-neon", reasoning_effort="high"),
        settings={"gemini": {"api_key": "fake-key"}},
    )
    assert text_g == sample_json
    assert usage_g.usage_source == "api"
    assert usage_g.pricing_source == "table"
    assert usage_g.input_tokens == 1200
    assert usage_g.output_tokens == 500  # 150 candidates + 350 thoughts
    assert (
        gemini_captured["call"]["config"]
        .kwargs["thinking_config"]
        .kwargs["thinking_level"]
        == "high"
    )

    # --- 2. OpenAI-compatible (response_format + reasoning_effort + fallback) ---
    openai_calls: list[dict] = []

    class _FakeOpenAIClient:
        def __init__(self, **_kwargs):
            self.chat = pytypes.SimpleNamespace(completions=self)

        def create(self, **kwargs):
            openai_calls.append(kwargs)
            if "response_format" in kwargs:
                raise RuntimeError("response_format unsupported")
            msg = pytypes.SimpleNamespace(content=sample_json)
            usage = pytypes.SimpleNamespace(prompt_tokens=900, completion_tokens=110)
            return pytypes.SimpleNamespace(
                choices=[pytypes.SimpleNamespace(message=msg)], usage=usage
            )

    fake_openai = pytypes.ModuleType("openai")
    fake_openai.OpenAI = _FakeOpenAIClient
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    text_o, usage_o = call_vlm_for_keypoint_draft(
        prompt="locate nose",
        image_path=img,
        model_spec=VLMModelSpec("openai", "gpt-4o", reasoning_effort="medium"),
        settings={"openai": {"api_key": "fake-key"}},
    )
    assert text_o == sample_json
    assert len(openai_calls) == 2
    assert openai_calls[0]["response_format"] == {"type": "json_object"}
    assert openai_calls[0]["reasoning_effort"] == "medium"
    assert usage_o.input_tokens == 900
    assert usage_o.output_tokens == 110
    assert usage_o.usage_source == "api"

    # --- 3. Anthropic (base64 image + usage) ---
    anthropic_calls: list[dict] = []

    class _FakeAnthropicClient:
        def __init__(self, **_kwargs):
            self.messages = self

        def create(self, **kwargs):
            anthropic_calls.append(kwargs)
            return pytypes.SimpleNamespace(
                content=[pytypes.SimpleNamespace(text=sample_json)],
                usage=pytypes.SimpleNamespace(input_tokens=800, output_tokens=95),
            )

    fake_anthropic = pytypes.ModuleType("anthropic")
    fake_anthropic.Anthropic = _FakeAnthropicClient
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic)

    text_a, usage_a = call_vlm_for_keypoint_draft(
        prompt="locate nose",
        image_path=img,
        model_spec=VLMModelSpec("anthropic", "claude-sonnet-4-5"),
        settings={"anthropic": {"api_key": "fake-key"}},
    )
    assert text_a == sample_json
    assert anthropic_calls[0]["messages"][0]["content"][0]["type"] == "image"
    assert usage_a.input_tokens == 800
    assert usage_a.output_tokens == 95
    assert usage_a.pricing_source == "table"

    # --- 4. Ollama (local free + exact eval counts) ---
    ollama_calls: list[dict] = []

    class _FakeOllamaClient:
        def __init__(self, **_kwargs):
            pass

        def chat(self, **kwargs):
            ollama_calls.append(kwargs)
            return {
                "message": {"content": sample_json},
                "prompt_eval_count": 640,
                "eval_count": 88,
            }

    fake_ollama = pytypes.ModuleType("ollama")
    fake_ollama.Client = _FakeOllamaClient
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

    text_ol, usage_ol = call_vlm_for_keypoint_draft(
        prompt="locate nose",
        image_path=img,
        model_spec=VLMModelSpec("ollama", "qwen3-vl"),
        settings={"ollama": {"host": "http://localhost:11434"}},
    )
    assert text_ol == sample_json
    assert ollama_calls[0]["format"] == "json"
    assert usage_ol.usage_source == "api"
    assert usage_ol.pricing_source == "local_free"
    assert usage_ol.estimated_cost_usd == 0.0
    assert usage_ol.input_tokens == 640
    assert usage_ol.output_tokens == 88

    # --- 5. Antigravity CLI (image_paths + reasoning_effort + usage) ---
    agy_calls: list[dict] = []

    def _fake_agy(**kwargs):
        agy_calls.append(kwargs)
        return {
            "text": sample_json,
            "usage": {"input_tokens": 1100, "output_tokens": 210},
        }

    import annolid.core.agent.providers.antigravity_cli_provider as agy_mod

    monkeypatch.setattr(agy_mod, "run_antigravity_cli_prompt", _fake_agy)
    text_ag, usage_ag = call_vlm_for_keypoint_draft(
        prompt="locate nose",
        image_path=img,
        model_spec=VLMModelSpec(
            "antigravity_cli", "gemini-4-neon-xhigh", reasoning_effort="xhigh"
        ),
        settings={"antigravity_cli": {"cli_path": "agy"}},
    )
    assert text_ag == sample_json
    assert agy_calls[0]["reasoning_effort"] == "xhigh"
    assert str(img.resolve()) in agy_calls[0]["image_paths"]
    assert usage_ag.input_tokens == 1100
    assert usage_ag.output_tokens == 210


# ---------------------------------------------------------------------------
# 10. Pricing transparency, user pricing file & CLI rate overrides
# ---------------------------------------------------------------------------


def test_pricing_unknown_detection_user_file_and_cli_overrides(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from annolid.engine.cli import _cmd_vlm_keypoint_draft
    from annolid.engine.cli_commands.parser_builders import build_root_parser
    from annolid.services.vlm_keypoint_draft import (
        call_vlm_for_keypoint_draft,
        lookup_model_pricing_with_source,
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    img = _write_minimal_png(tmp_path / "f0.png", width=160, height=120)

    # Unknown cloud model must be explicitly flagged rather than silently $0.00.
    rates, source = lookup_model_pricing_with_source("openai", "custom-unlisted-vlm-9")
    assert rates == (0.0, 0.0)
    assert source == "unknown"

    _txt, usage_unknown = call_vlm_for_keypoint_draft(
        prompt="p",
        image_path=img,
        model_spec=VLMModelSpec("openai", "custom-unlisted-vlm-9"),
        vlm_callable=lambda _p, _i, _s: (
            '{"keypoints":{}}',
            {"input_tokens": 1000, "output_tokens": 500},
        ),
    )
    assert usage_unknown.pricing_source == "unknown"

    # ~/.annolid/vlm_pricing.json overrides rates transparently.
    pricing_file = tmp_path / ".annolid" / "vlm_pricing.json"
    pricing_file.parent.mkdir(parents=True, exist_ok=True)
    pricing_file.write_text(
        json.dumps({"openai:custom-unlisted-vlm-9": [4.0, 20.0]}),
        encoding="utf-8",
    )
    rates2, source2 = lookup_model_pricing_with_source(
        "openai", "custom-unlisted-vlm-9"
    )
    assert rates2 == (4.0, 20.0)
    assert source2 == "user_file"

    # CLI --price-input / --price-output overrides everything cleanly.
    parser = build_root_parser()
    args = parser.parse_args(
        [
            "vlm-keypoint-draft",
            str(img),
            "--keypoint-desc",
            "nose=Tip of nose",
            "--provider",
            "openai",
            "--model",
            "brand-new-vlm",
            "--price-input",
            "10.0",
            "--price-output",
            "30.0",
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--json",
        ]
    )
    rc = _cmd_vlm_keypoint_draft(
        args,
        vlm_callable=lambda _p, _i, _s: (
            json.dumps(
                {
                    "keypoints": {
                        "nose": {
                            "x": 500,
                            "y": 500,
                            "status": "visible",
                            "confidence": 0.9,
                        }
                    }
                }
            ),
            {"input_tokens": 1_000_000, "output_tokens": 1_000_000},
        ),
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["summary"]["cost"]["has_unknown_pricing"] is False
    assert out["summary"]["cost"]["total_cost_usd"] == pytest.approx(40.0)


# ---------------------------------------------------------------------------
# 11. Dual annotation storage (AnnotationStore NDJSON + per-frame disk JSON)
# ---------------------------------------------------------------------------


def test_dual_storage_annotation_store_batch_audit_and_filtered_export(
    tmp_path: Path,
) -> None:
    from annolid.utils.annotation_store import AnnotationStore

    draft_dir = tmp_path / "dual_draft"
    ref_dir = tmp_path / "dual_ref"
    draft_dir.mkdir()
    ref_dir.mkdir()

    img0 = _write_minimal_png(draft_dir / "000000000.png", width=200, height=100)
    img1 = _write_minimal_png(draft_dir / "000000001.png", width=200, height=100)

    # Seed frame 0 in AnnotationStore (*_annotations.ndjson) with a manual tail_base point.
    draft_store = AnnotationStore(draft_dir / "session_annotations.ndjson")
    draft_store.put_frame(
        0,
        {
            "version": "5.0.0",
            "flags": {},
            "shapes": [
                {
                    "label": "tail_base",
                    "points": [[50.0, 50.0]],
                    "shape_type": "point",
                    "flags": {"kp_visibility": 2, "kp_visible": True},
                }
            ],
            "imagePath": img0.name,
            "imageData": None,
            "imageWidth": 200,
            "imageHeight": 100,
            "instance_label": "mouse",
        },
    )
    # Seed frame 1 in AnnotationStore with one accepted + one unverified flagged VLM point.
    draft_store.put_frame(
        1,
        {
            "version": "5.0.0",
            "flags": {},
            "shapes": [
                {
                    "label": "nose",
                    "points": [[150.0, 50.0]],
                    "shape_type": "point",
                    "flags": {
                        "kp_visibility": 2,
                        "vlm_draft": True,
                        "vlm_needs_review": False,
                    },
                    "score": 0.94,
                    "vlm_confidence": 0.94,
                },
                {
                    "label": "tail_base",
                    "points": [[52.0, 50.0]],
                    "shape_type": "point",
                    "flags": {
                        "kp_visibility": 2,
                        "vlm_draft": True,
                        "vlm_needs_review": True,
                    },
                    "score": 0.45,
                    "vlm_confidence": 0.45,
                },
            ],
            "imagePath": img1.name,
            "imageData": None,
            "imageWidth": 200,
            "imageHeight": 100,
            "instance_label": "mouse",
        },
    )

    # Reference labels also stored in AnnotationStore NDJSON.
    ref_store = AnnotationStore(ref_dir / "ref_annotations.ndjson")
    for fidx, img_name in ((0, img0.name), (1, img1.name)):
        ref_store.put_frame(
            fidx,
            {
                "version": "5.0.0",
                "flags": {},
                "shapes": [
                    {
                        "label": "nose",
                        "points": [[150.0, 50.0]],
                        "shape_type": "point",
                        "flags": {"kp_visibility": 2},
                    },
                    {
                        "label": "tail_base",
                        "points": [[50.0, 50.0]],
                        "shape_type": "point",
                        "flags": {"kp_visibility": 2},
                    },
                ],
                "imagePath": img_name,
                "imageData": None,
                "imageWidth": 200,
                "imageHeight": 100,
                "instance_label": "mouse",
            },
        )

    # 1. Filtered export must read NDJSON frames and exclude unverified flagged frame-1 tail_base.
    coco_res = export_keypoint_draft_dataset(
        draft_dir,
        tmp_path / "dual_filtered_coco.json",
        target_format="coco_json",
        exclude_unverified_flagged=True,
    )
    coco_data = json.loads(Path(coco_res["output_path"]).read_text(encoding="utf-8"))
    # Frame 0 has 1 manual point (tail_base); Frame 1 has 1 non-flagged point (nose) -> 2 visible total.
    total_vis = sum(
        sum(1 for v in ann["keypoints"][2::3] if v > 0)
        for ann in coco_data["annotations"]
    )
    assert total_vis == 2

    # 2. Batch drafting on frame 0 preserves the manual NDJSON tail_base even before any disk JSON existed.
    cfg = KeypointDraftConfig(
        keypoints=[
            KeypointDefinition("nose", "Tip of snout"),
            KeypointDefinition("tail_base", "Base of tail"),
        ],
        primary_model=VLMModelSpec("gemini", "gemini-4-neon"),
        targets=[TargetAnimalSpec("mouse", "")],
        preserve_manual_edits=True,
    )
    session = run_vlm_keypoint_draft_batch(
        draft_dir,
        cfg,
        output_dir=draft_dir,
        frame_indices=[0],
        resume=False,
        vlm_callable=lambda _p, _i, _s: json.dumps(
            {
                "keypoints": {
                    "nose": {
                        "x": 750,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.93,
                    },
                    "tail_base": {
                        "x": 950,
                        "y": 500,
                        "status": "visible",
                        "confidence": 0.99,
                    },
                }
            }
        ),
    )
    assert session.frames[img0.name].preserved_manual_keypoints == 1
    j0 = json.loads((draft_dir / "000000000.json").read_text(encoding="utf-8"))
    pts_by_lbl = {s["label"]: s["points"][0] for s in j0["shapes"]}
    assert pts_by_lbl["tail_base"] == [50.0, 50.0]
    assert pts_by_lbl["nose"] == [150.0, 50.0]

    # 3. Audit reads both disk JSON (frame 0) and NDJSON (frame 1) against NDJSON reference!
    audit = evaluate_vlm_draft_against_reference(draft_dir, ref_dir)
    assert audit["total_keypoints"] == 4
    assert audit["valid_keypoints"] == 4
    assert audit["pck"]["PCK@10%"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 12. Dialog safe close during an active worker thread
# ---------------------------------------------------------------------------


def test_dialog_close_safely_cancels_active_worker(tmp_path: Path, monkeypatch) -> None:
    import threading
    import time

    from qtpy import QtWidgets

    from annolid.gui.widgets.vlm_keypoint_draft_dialog import VLMKeypointDraftDialog

    monkeypatch.setenv("HOME", str(tmp_path))
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    img0 = _write_minimal_png(tmp_path / "000.png", width=100, height=100)
    _write_minimal_png(tmp_path / "001.png", width=100, height=100)
    started = threading.Event()

    def _slow_stub(_p: str, _i: str, _s: VLMModelSpec):
        started.set()
        time.sleep(0.15)
        return json.dumps(
            {
                "keypoints": {
                    "nose": {"x": 500, "y": 500, "status": "visible", "confidence": 0.9}
                }
            }
        )

    dlg = VLMKeypointDraftDialog(vlm_callable=_slow_stub)
    dlg.studio.source_edit.setText(str(tmp_path))
    dlg.studio.output_dir_edit.setText(str(tmp_path))
    dlg.studio._load_schema_into_table(PoseSchema(keypoints=["nose"]))
    dlg.studio._on_run_batch_clicked()
    assert started.wait(timeout=3.0)
    dlg.close()
    app.processEvents()
    # Worker thread must have cleanly finished without QThread destruction errors.
    assert (
        dlg.studio._active_worker is None or not dlg.studio._active_worker.isRunning()
    )
    assert img0.exists()


# ---------------------------------------------------------------------------
# 13. Multi-scale fusion, chirality audit, thinking-token composite uncertainty,
#     and Antigravity CLI xhigh timeout/prompt hardening
# ---------------------------------------------------------------------------


def test_multiscale_fusion_chirality_and_composite_uncertainty(tmp_path: Path) -> None:
    from annolid.services.vlm_keypoint_draft import (
        FrameKeypointDraft,
        InstanceKeypointDraft,
        VLMCallUsage,
        VLMKeypointPrediction,
        build_review_queue,
        check_dorsal_chirality,
        compute_composite_uncertainty_scores,
        crop_image_for_bbox,
        fuse_multiscale_instance_drafts,
        read_image_dimensions,
    )

    # 1. Dorsal chirality check (facing up: tail_base=(100,150), nose=(100,50) -> left is smaller x)
    good = {
        "nose": VLMKeypointPrediction("nose", 100.0, 50.0, 0.9),
        "tail_base": VLMKeypointPrediction("tail_base", 100.0, 150.0, 0.9),
        "left_ear": VLMKeypointPrediction("left_ear", 85.0, 70.0, 0.9),
        "right_ear": VLMKeypointPrediction("right_ear", 115.0, 70.0, 0.9),
        "left_hip": VLMKeypointPrediction("left_hip", 80.0, 120.0, 0.9),
        "right_hip": VLMKeypointPrediction("right_hip", 120.0, 120.0, 0.9),
    }
    assert check_dorsal_chirality(good) == (True, True)

    swapped_ears = dict(good)
    swapped_ears["left_ear"] = VLMKeypointPrediction("left_ear", 115.0, 70.0, 0.95)
    swapped_ears["right_ear"] = VLMKeypointPrediction("right_ear", 85.0, 70.0, 0.95)
    assert check_dorsal_chirality(swapped_ears) == (False, True)

    # 2. Multi-scale fusion discards chirality-violating local ear swap while blending hips!
    fused = fuse_multiscale_instance_drafts(good, swapped_ears, crop_diagonal=200.0)
    assert fused["left_ear"].x == pytest.approx(85.0)
    assert fused["right_ear"].x == pytest.approx(115.0)
    assert fused["left_ear"].multiscale_disagreement == pytest.approx(30.0 / 200.0)

    # 3. Polarity flip guard retains global heading & flags low confidence + review
    flipped_local = {
        "nose": VLMKeypointPrediction("nose", 100.0, 150.0, 0.9),
        "tail_base": VLMKeypointPrediction("tail_base", 100.0, 50.0, 0.9),
    }
    fused_flip = fuse_multiscale_instance_drafts(
        good, flipped_local, crop_diagonal=200.0
    )
    assert fused_flip["nose"].y == pytest.approx(50.0)
    assert "multiscale_polarity_flip" in fused_flip["nose"].review_reasons
    assert fused_flip["nose"].confidence is not None
    assert fused_flip["nose"].confidence <= 0.45

    # 4. Full-bleed 2x upscale + CLAHE crop preserves exact geometry
    img = _write_minimal_png(tmp_path / "mouse.png", width=200, height=160)
    crop_p, (x0, y0, x1, y1) = crop_image_for_bbox(
        img,
        (60.0, 40.0, 140.0, 120.0),
        tmp_path / "crop2x.png",
        padding_ratio=0.25,
        upscale_factor=2,
        enhance_clahe=True,
    )
    assert crop_p.is_file()
    cw, ch = read_image_dimensions(crop_p)
    assert cw == (x1 - x0) * 2
    assert ch == (y1 - y0) * 2

    # 5. Composite uncertainty ranks higher thinking_tokens frames higher for review
    f_easy = FrameKeypointDraft(
        frame_index=0,
        image_path="0.png",
        instances=[
            InstanceKeypointDraft(
                instance_label="black",
                keypoints={
                    "nose": VLMKeypointPrediction(
                        "nose", 50.0, 50.0, 0.80, needs_review=True
                    )
                },
            )
        ],
        usages=[
            VLMCallUsage(
                provider="antigravity_cli",
                model="gemini-4-neon-xhigh",
                thinking_tokens=15000,
            )
        ],
    )
    f_hard = FrameKeypointDraft(
        frame_index=1,
        image_path="1.png",
        instances=[
            InstanceKeypointDraft(
                instance_label="white",
                keypoints={
                    "nose": VLMKeypointPrediction(
                        "nose",
                        50.0,
                        50.0,
                        0.80,
                        needs_review=True,
                        multiscale_disagreement=0.12,
                    )
                },
            )
        ],
        usages=[
            VLMCallUsage(
                provider="antigravity_cli",
                model="gemini-4-neon-xhigh",
                thinking_tokens=95000,
            )
        ],
    )
    scores = compute_composite_uncertainty_scores([f_easy, f_hard])
    assert scores[(1, "white", "nose")] > scores[(0, "black", "nose")]
    q = build_review_queue([f_easy, f_hard], only_flagged=False)
    assert q[0].frame_index == 1


def test_multiscale_self_crop_end_to_end_and_antigravity_xhigh_hardening(
    tmp_path: Path, monkeypatch
) -> None:
    from annolid.services.vlm_keypoint_draft import (
        call_vlm_for_keypoint_draft,
        draft_keypoints_for_image,
        summarize_draft_costs,
    )

    img = _write_minimal_png(tmp_path / "arena.png", width=200, height=100)
    calls: list[dict] = []

    def _two_pass_stub(prompt: str, image_path: str, _spec: VLMModelSpec):
        is_crop = "cropped around the target animal" in prompt
        calls.append({"is_crop": is_crop, "image_path": image_path})
        if not is_crop:
            return (
                json.dumps(
                    {
                        "keypoints": {
                            "nose": {
                                "x": 500,
                                "y": 400,
                                "status": "visible",
                                "confidence": 0.9,
                            },
                            "tail_base": {
                                "x": 500,
                                "y": 800,
                                "status": "visible",
                                "confidence": 0.9,
                            },
                        }
                    }
                ),
                {"input_tokens": 1000, "output_tokens": 2000, "thinking_tokens": 1800},
            )
        return (
            json.dumps(
                {
                    "keypoints": {
                        "nose": {
                            "x": 500,
                            "y": 200,
                            "status": "visible",
                            "confidence": 0.95,
                        },
                        "tail_base": {
                            "x": 500,
                            "y": 800,
                            "status": "visible",
                            "confidence": 0.95,
                        },
                    }
                }
            ),
            {"input_tokens": 1000, "output_tokens": 1500, "thinking_tokens": 1200},
        )

    cfg = KeypointDraftConfig(
        keypoints=[KeypointDefinition("nose"), KeypointDefinition("tail_base")],
        primary_model=VLMModelSpec(
            provider="antigravity_cli", model="gemini-4-neon-xhigh"
        ),
        multiscale_fusion=True,
    )
    frame = draft_keypoints_for_image(img, cfg, vlm_callable=_two_pass_stub)
    assert len(calls) == 2
    assert calls[0]["is_crop"] is False
    assert calls[1]["is_crop"] is True
    assert frame.instances[0].keypoints["nose"].multiscale_disagreement is not None
    cost = summarize_draft_costs([frame])
    assert cost.total_thinking_tokens == 3000

    # Verify antigravity_cli adapter floors timeout >= 900s for xhigh, instructs read_file,
    # and records thinking_tokens.
    captured: dict = {}

    def _fake_agy(**kwargs):
        captured.update(kwargs)
        return {
            "text": '{"keypoints": {"nose": {"x": 500, "y": 500, "status": "visible", "confidence": 0.9}}}',
            "usage": {
                "input_tokens": 5000,
                "output_tokens": 41000,
                "thinking_tokens": 40500,
            },
        }

    import annolid.core.agent.providers.antigravity_cli_provider as agy_mod

    monkeypatch.setattr(agy_mod, "run_antigravity_cli_prompt", _fake_agy)
    _, usage = call_vlm_for_keypoint_draft(
        prompt="Locate nose.",
        image_path=img,
        model_spec=VLMModelSpec(
            provider="antigravity_cli",
            model="gemini-4-neon-xhigh",
            reasoning_effort="xhigh",
        ),
        settings={
            "provider": "antigravity_cli",
            "antigravity_cli": {"cli_path": "agy"},
        },
        timeout_s=120.0,
    )
    assert captured["timeout_seconds"] >= 900.0
    assert "read_file" in captured["prompt"]
    assert usage.thinking_tokens == 40500
