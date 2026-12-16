"""Regression tests for repository-wide review fixes (Waves 1-6)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Wave 1: GUI crashes, shortcuts, and packaging
# ---------------------------------------------------------------------------


def test_analysis_studio_export_slots_ignore_qt_clicked_bool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.gui.widgets.analysis_studio_runners import AnalysisStudioRunnersMixin

    class _DummyHost(AnalysisStudioRunnersMixin):
        def __init__(self) -> None:
            self._project_dir = tmp_path
            self._video_path = None
            self._last_summary = {"ok": True}
            self._last_rows = []
            self._selected_dirs: list[str] = []

        def _get_export_dir(self, title: str = "") -> str:
            self._selected_dirs.append(title)
            return ""

        def _get_export_file(self, title: str = "", file_filter: str = "") -> str:
            del file_filter
            self._selected_dirs.append(title)
            return ""

    host = _DummyHost()
    monkeypatch.setattr(
        "qtpy.QtWidgets.QFileDialog.getExistingDirectory",
        lambda *_a, **_k: "",
    )
    monkeypatch.setattr(
        "qtpy.QtWidgets.QFileDialog.getSaveFileName",
        lambda *_a, **_k: ("", ""),
    )

    # Calling with Qt's QPushButton.clicked(bool=False) payload must never raise
    # TypeError("argument should be a str or an os.PathLike object..., not 'bool'").
    for method_name in (
        "_export_summary_json",
        "_export_boris_csv",
        "_export_nwb",
        "_export_audit_pack",
        "_export_report_bundle",
        "_export_ethogram",
        "_export_time_budget",
        "_export_transitions",
    ):
        fn = getattr(host, method_name, None)
        if callable(fn):
            try:
                fn(False)
            except TypeError as exc:
                pytest.fail(f"{method_name}(False) raised TypeError: {exc}")


def test_annolid_spec_preserves_assets_directory_tree() -> None:
    spec_text = Path("annolid.spec").read_text(encoding="utf-8")
    assert '("annolid/gui/assets", "annolid/gui/assets")' in spec_text
    assert '("annolid/gui/assets/*", "annolid/gui/assets")' not in spec_text


# ---------------------------------------------------------------------------
# Wave 2: Dual-storage integrity & GUI data loss prevention
# ---------------------------------------------------------------------------


def test_pruning_controller_preserves_behavior_events_in_ndjson(tmp_path: Path) -> None:
    from annolid.gui.controllers.prediction_pruning_controller import (
        PredictionPruningController,
    )
    from annolid.utils.annotation_store import AnnotationStore

    video_dir = tmp_path / "demo_video"
    video_dir.mkdir()
    frame_path = video_dir / "demo_video_000000000.json"
    store = AnnotationStore.for_frame_path(frame_path)

    for idx in (0, 1, 2):
        payload = {
            "frame": idx,
            "version": "5.0.0",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse_1",
                    "points": [[10.0, 10.0], [20.0, 20.0]],
                    "shape_type": "rectangle",
                    "group_id": None,
                    "flags": {},
                }
            ],
            "imagePath": f"demo_video_{idx:09d}.png",
            "imageData": None,
            "imageHeight": 100,
            "imageWidth": 100,
        }
        if idx == 2:
            payload["otherData"] = {
                "annolid_behavior": {
                    "events": [{"behavior": "grooming", "time_s": 0.1}]
                }
            }
        store.append_frame(payload)

    host = SimpleNamespace(
        video_file=str(tmp_path / "demo_video.mp4"),
        imagePath=str(video_dir / "demo_video_000000000.png"),
        output_dir=str(video_dir),
        _prediction_result_dir=lambda: video_dir,
        _current_frame_index=lambda: 0,
        _annotation_store_for_video=lambda: store,
        _invalidate_label_file_cache=lambda: None,
        _refresh_after_pruning=lambda: None,
    )
    ctrl = PredictionPruningController(host)
    protected: set[int] = set()
    scrubbed = ctrl._scrub_behavior_records_before_prune(
        store, frame_predicate=lambda f_idx: f_idx >= 1, protected_frames=protected
    )
    assert scrubbed == 1
    assert protected == {2}
    rec2 = store.get_frame(2)
    assert rec2 is not None
    assert rec2["shapes"] == []
    assert rec2["otherData"]["annolid_behavior"]["events"][0]["behavior"] == "grooming"


def test_save_image_file_case_insensitive_json_and_preserves_existing_image(
    tmp_path: Path,
) -> None:
    from annolid.gui.mixins.ai_mask_prompt_mixin import AiMaskPromptMixin

    existing_png = tmp_path / "sample.png"
    existing_png.write_bytes(b"ORIGINAL_IMAGE_BYTES")
    json_upper = tmp_path / "sample.JSON"

    ok_enc, buf = cv2.imencode(".png", np.full((8, 8, 3), 128, dtype=np.uint8))
    assert ok_enc
    png_bytes = buf.tobytes()

    class _Dummy(AiMaskPromptMixin):
        def __init__(self) -> None:
            self.video_file = None
            self.imageData = png_bytes
            self.image = SimpleNamespace(save=lambda *_a, **_k: True)

    host = _Dummy()
    # Must NOT overwrite existing standalone user PNG when force_write=False
    host._saveImageFile(str(json_upper), force_write=False)
    assert existing_png.read_bytes() == b"ORIGINAL_IMAGE_BYTES"

    # With force_write=True (e.g. _edited backup), writes safely even with bytes imageData
    backup_json = tmp_path / "backup.JSON"
    host._saveImageFile(str(backup_json), force_write=True)
    assert (tmp_path / "backup.png").is_file()
    assert (tmp_path / "backup.png").stat().st_size > 0


# ---------------------------------------------------------------------------
# Wave 3: Simulation, Digital Twins & Sim2Real
# ---------------------------------------------------------------------------


def test_mujoco_atlas_camera_basis_topdown_right_handed() -> None:
    from annolid.simulation.mouse_mujoco_atlas import _camera_basis_world

    # Both top-down and oblique cameras must share the exact same handedness
    # det([right, down, -cam_dir]) == +1.0 (camera forward = -cam_dir).
    for el in (90.0, -90.0, 40.0, 0.0):
        right, down, cam_dir = _camera_basis_world(elevation_deg=el, azimuth_deg=35.0)
        rot = np.stack([right, down, -cam_dir], axis=1)
        assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-6), f"el={el}"


def test_rat_ncap_basic_unit_stable_large_dt() -> None:
    from annolid.simulation.rat_ncap import BasicUnit

    unit = BasicUnit(name="test_u", voltage_time=0.05)
    for _ in range(10):
        v = unit.step(current=1.0, dt=0.5)
        assert 0.0 <= v <= 1.0


def test_sim2real_analyzer_word_boundary_species_and_scene() -> None:
    from annolid.sim2real.analyzer import (
        _infer_mouse_scene_profile,
        _infer_species_profile,
    )

    rationale: dict[str, str] = {}
    species, _conf = _infer_species_profile(
        [Path("mouse_exploration_trial1.mp4")],
        species_hint="auto",
        med_area=0.04,
        mean_luma=120.0,
        rationale=rationale,
    )
    assert species == "mouse"

    arena, camera_view, *_rest = _infer_mouse_scene_profile(
        joined_names="home_cage_resident_intruder.mp4",
        bg_gray=np.full((64, 64), 120, dtype=np.uint8),
        has_wire_bars=False,
        med_area=0.04,
        subj_luma=50.0,
        subj_spread=20.0,
        lighting="bright",
        est_count=2,
        motion_activity="moderate",
        rationale={},
    )
    assert arena == "home_cage"
    assert camera_view != "oblique"


def test_threejs_3d_pose_skeleton_handedness_and_local_bundle() -> None:
    from annolid.gui.widgets.threejs_viewer import ThreeJsViewerWidget

    html_doc = ThreeJsViewerWidget.build_3d_pose_skeleton_html(
        {
            "keypoints": ["nose", "tail"],
            "edges": [[0, 1]],
            "frames": [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
        }
    )
    assert "three.module.min.js" in html_doc
    assert "unpkg.com" not in html_doc
    # Right-handed Z-up -> Y-up mapping: (p[0], p[2], -p[1])
    assert "-p[1]" in html_doc


def test_mouse_brain_rewired_null_preserves_signed_edge_correspondence() -> None:
    from annolid.simulation.mouse_brain import build_canonical_mouse_connectome

    brain = build_canonical_mouse_connectome(scale="core_38")
    null_brain = brain.make_null("rewired", seed=42)
    nz_w = np.abs(null_brain.W_ipsi_raw) > 0
    nz_a = np.abs(null_brain.A_ipsi.T) > 0
    assert np.array_equal(nz_w, nz_a)


# ---------------------------------------------------------------------------
# Wave 4: Behavior Analytics & Training Monitor
# ---------------------------------------------------------------------------


def test_social_hierarchy_landau_h_bounded_with_unobserved_dyads() -> None:
    from annolid.behavior.social_hierarchy import (
        DirectedInteraction,
        analyze_social_hierarchy,
    )

    # 4 subjects with sparse interactions (several unobserved dyads)
    events = [
        DirectedInteraction(winner="A", loser="B", timestamp_s=1.0, behavior="chase"),
        DirectedInteraction(winner="B", loser="C", timestamp_s=2.0, behavior="chase"),
        DirectedInteraction(winner="C", loser="D", timestamp_s=3.0, behavior="chase"),
    ]
    res = analyze_social_hierarchy(events, subjects=["A", "B", "C", "D"])
    assert 0.0 <= float(res.landau_h) <= 1.0 + 1e-9


def test_keypoint_moseq_swap_merge_and_absent_recording_exclusion() -> None:
    from annolid.behavior.keypoint_moseq_analysis import (
        MoSeqProjectResults,
        MoSeqRecordingResult,
        compare_syllable_groups,
        merge_syllables_in_results,
    )

    def _rec(name: str, syls: list[int], group: str = "ctrl") -> MoSeqRecordingResult:
        arr = np.array(syls, dtype=np.int32)
        n = arr.size
        return MoSeqRecordingResult(
            name=name,
            group=group,
            frames=np.arange(n, dtype=np.int64),
            syllable=arr,
            latent_state=np.zeros((n, 2), dtype=np.float32),
            centroid=np.zeros((n, 2), dtype=np.float32),
            heading=np.zeros((n,), dtype=np.float32),
            linear_velocity=np.zeros((n,), dtype=np.float32),
            angular_velocity=np.zeros((n,), dtype=np.float32),
            fps=10.0,
        )

    proj = MoSeqProjectResults(
        recordings={"r1": _rec("r1", [0, 0, 1, 1, 1])},
        bodyparts=("nose", "tail"),
        skeleton=(("nose", "tail"),),
        fps=10.0,
    )
    swapped = merge_syllables_in_results(proj, merge_map={0: 1, 1: 0})
    assert swapped.recordings["r1"].syllable.tolist() == [1, 1, 0, 0, 0]

    # Absent recording (only syllable 0) must not inject 0.0 into syllable 1 duration stats
    proj_grp = MoSeqProjectResults(
        recordings={
            "g1_a": _rec("g1_a", [1, 1, 1, 1, 0, 0], group="ctrl"),
            "g1_b": _rec("g1_b", [0, 0, 0, 0, 0, 0], group="ctrl"),
            "g2_a": _rec("g2_a", [1, 1, 0, 0, 0, 0], group="trt"),
        },
        bodyparts=("nose", "tail"),
        skeleton=(("nose", "tail"),),
        fps=10.0,
    )
    rows = compare_syllable_groups(
        proj_grp,
        metric="median_duration_s",
    )
    row_1 = next(r for r in rows if r.syllable == 1)
    ctrl_mean = row_1.mean_a if row_1.group_a == "ctrl" else row_1.mean_b
    assert np.isclose(ctrl_mean, 0.4, atol=1e-6)


def test_external_data_envelope_no_drift_and_short_clip() -> None:
    from annolid.behavior.external_data import estimate_audio_pulse_sync_offset

    # 44.1 kHz vs 48 kHz with a sharp pulse shifted by +0.25s in channel B
    sr_a, sr_b = 44100.0, 48000.0
    sig_a = np.zeros(int(sr_a * 2.0), dtype=np.float64)
    sig_b = np.zeros(int(sr_b * 2.0), dtype=np.float64)
    sig_a[int(0.50 * sr_a) : int(0.55 * sr_a)] = 1.0
    sig_b[int(0.75 * sr_b) : int(0.80 * sr_b)] = 1.0
    res = estimate_audio_pulse_sync_offset(sig_a, sr_a, sig_b, sr_b, envelope_hz=200.0)
    assert abs(float(res["offset_s"]) - 0.25) < 0.02

    # Short clip (< envelope window) must not crash on reshape
    short_a = np.array([0.0, 1.0, 0.5, 0.0, 0.0], dtype=np.float64)
    short_b = np.array([0.0, 0.0, 1.0, 0.5, 0.0], dtype=np.float64)
    short_res = estimate_audio_pulse_sync_offset(
        short_a, 100.0, short_b, 100.0, envelope_hz=200.0
    )
    assert np.isfinite(float(short_res["offset_s"]))


def test_training_monitor_plateau_respects_lower_is_better(tmp_path: Path) -> None:
    from annolid.services.training_monitor import (
        DiscoveredRun,
        MetricSeries,
        analyze_run_health,
    )

    steps = list(range(1, 25))
    vals = [20.0 - 0.5 * i for i in steps]
    run = DiscoveredRun(
        run_dir=tmp_path,
        display_name="pose_run",
        model="fastpose",
        primary_metric_name="val_rmse_px",
        metrics={
            "val_rmse_px": MetricSeries(tag="val_rmse_px", steps=steps, values=vals)
        },
        csv_rows=[{"step": str(s), "val_rmse_px": str(v)} for s, v in zip(steps, vals)],
    )
    findings = analyze_run_health(run, plateau_steps=10)
    warning_codes = {f.code for f in findings}
    assert "metric_plateau" not in warning_codes


def test_boris_io_6tuple_modifier_not_misclassified_as_status(tmp_path: Path) -> None:
    from annolid.behavior.boris_io import import_boris_project

    boris_path = tmp_path / "proj.boris"
    boris_payload = {
        "project_name": "test",
        "project_format_version": "7.0",
        "subjects_conf": {"0": {"name": "mouse1"}},
        "behaviors_conf": {
            "0": {"code": "sniff", "type": "Point event", "category": "Social"}
        },
        "observations": {
            "obs1": {
                "date": "2026-01-01T00:00:00",
                "events": [[1.5, "mouse1", "sniff", "start_box", "", None]],
            }
        },
    }
    boris_path.write_text(json.dumps(boris_payload), encoding="utf-8")
    imported = import_boris_project(boris_path)
    ev = imported.observations[0].events[0]
    assert "start_box" in str(ev.modifiers)
    assert str(getattr(ev, "event_type", "")).upper() != "START"


# ---------------------------------------------------------------------------
# Wave 5: Tracking, FastPose v3 & MorphAtlas v2
# ---------------------------------------------------------------------------


def test_fastpose_hrnet_non_div32_input_size() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    import torch

    from annolid.pose.model import FastPoseConfig, FastPoseNet

    cfg = FastPoseConfig(
        num_keypoints=4,
        mode="single",
        variant="nano",
        backbone="hrnet_w18_small_v2",
        input_size=(144, 256),
        pretrained=False,
    )
    model = FastPoseNet(cfg)
    model.eval()
    with torch.inference_mode():
        out = model(torch.zeros((1, 3, 144, 256), dtype=torch.float32))
    assert out["hm_logits"].shape == (1, 4, 72, 128)


def test_fastpose_hrnet_non_div32_padding_without_timm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    import torch
    import torch.nn as nn

    from annolid.pose.model import FastPoseConfig, FastPoseNet

    seen_input_hw: list[tuple[int, int]] = []

    class _StubHRNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=2, padding=1, bias=False
            )
            self.conv1.register_forward_pre_hook(
                lambda _m, inp: seen_input_hw.append(
                    (int(inp[0].shape[2]), int(inp[0].shape[3]))
                )
            )
            self.bn1 = nn.BatchNorm2d(64)
            self.act1 = nn.ReLU()
            self.conv2 = nn.Conv2d(
                64, 64, kernel_size=3, stride=2, padding=1, bias=False
            )
            self.bn2 = nn.BatchNorm2d(64)
            self.act2 = nn.ReLU()
            self.layer1 = nn.Identity()
            self.transition1 = nn.ModuleList(
                [
                    nn.Conv2d(64, 18, kernel_size=1),
                    nn.Conv2d(64, 36, kernel_size=3, stride=2, padding=1),
                ]
            )
            self.stage2 = nn.Identity()
            self.transition2 = nn.ModuleList(
                [
                    nn.Identity(),
                    nn.Identity(),
                    nn.Conv2d(36, 72, kernel_size=3, stride=2, padding=1),
                ]
            )
            self.stage3 = nn.Identity()
            self.transition3 = nn.ModuleList(
                [
                    nn.Identity(),
                    nn.Identity(),
                    nn.Identity(),
                    nn.Conv2d(72, 144, kernel_size=3, stride=2, padding=1),
                ]
            )
            self.stage4 = nn.Identity()

    fake_timm = SimpleNamespace(create_model=lambda _arch, **_kw: _StubHRNet())
    monkeypatch.setitem(sys.modules, "timm", fake_timm)

    for fuse_hrnet_s32 in (False, True):
        seen_input_hw.clear()
        cfg = FastPoseConfig(
            num_keypoints=4,
            mode="single",
            variant="nano",
            backbone="hrnet_w18_small_v2",
            input_size=(144, 256),
            pretrained=False,
            fuse_hrnet_s32=fuse_hrnet_s32,
        )
        model = FastPoseNet(cfg)
        model.eval()
        with torch.inference_mode():
            out = model(torch.zeros((1, 3, 144, 256), dtype=torch.float32))
        assert seen_input_hw == [(160, 256)]
        assert out["hm_logits"].shape == (1, 4, 72, 128)


def test_tapnext_5d_dynamic_window_and_bcthw_format() -> None:
    from annolid.tracker.tapnext_onnx.track import TapNextOnnxProcessor

    proc = TapNextOnnxProcessor.__new__(TapNextOnnxProcessor)
    proc.video_width = 64
    proc.video_height = 64
    proc._input_width = 32
    proc._input_height = 32
    proc._video_input = type("Spec", (), {"shape": [1, 3, None, 32, 32], "rank": 5})()
    assert proc._resolve_temporal_window() == 16

    proc._temporal_window = 2
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(2)]
    clip = proc._format_video_clip(frames)
    assert clip.shape == (1, 3, 2, 32, 32)


def test_extract_frames_keeps_frame0_and_exact_count(tmp_path: Path) -> None:
    from annolid.data.videos import extract_frames

    video_path = tmp_path / "clip.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (32, 32))
    for i in range(6):
        writer.write(np.full((32, 32, 3), i * 30, dtype=np.uint8))
    writer.release()

    out_all = tmp_path / "all_no_keep"
    list(
        extract_frames(
            str(video_path),
            num_frames=-1,
            out_dir=str(out_all),
            algo="random",
            keep_first_frame=False,
            prediction=False,
        )
    )
    assert len(list((out_all / "clip_random").glob("*.png"))) == 6

    out_two = tmp_path / "two_keep"
    list(
        extract_frames(
            str(video_path),
            num_frames=2,
            out_dir=str(out_two),
            algo="random",
            keep_first_frame=True,
            prediction=False,
        )
    )
    assert len(list((out_two / "clip_random").glob("*.png"))) == 2


def test_video_seed_utils_returns_actual_disk_path(tmp_path: Path) -> None:
    from annolid.tracking.video_seed_utils import find_latest_tracked_frame_before

    folder = tmp_path / "demo_video"
    folder.mkdir()
    actual = folder / "frame_0005.json"
    actual.write_text('{"shapes": []}', encoding="utf-8")
    res = find_latest_tracked_frame_before(folder, target_frame=10, min_frame=0)
    assert res is not None
    frame_idx, resolved_path = res
    assert frame_idx == 5
    assert resolved_path == actual


# ---------------------------------------------------------------------------
# Wave 6: Agent Security, Sandbox, CLI & Protocol
# ---------------------------------------------------------------------------


def test_annolid_run_blocks_run_config_escape_and_preverb_mutation_bypass(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.tools.annolid_run import AnnolidRunTool

    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()

    # 1. Pre-verb flags must not bypass mutation detection
    assert AnnolidRunTool._is_mutating(["colab", "--no-prompt", "auth", "logout"])
    assert AnnolidRunTool._is_mutating(["colab", "--no-prompt", "stop", "s1"])
    assert AnnolidRunTool._is_mutating(
        ["time-budget", "--xlsx-out", str(ws / "out.xlsx")]
    )

    # 2. --run-config YAML referencing outside path is blocked
    cfg = ws / "run.yaml"
    cfg.write_text(f"data: {outside / 'secret.yaml'}\n", encoding="utf-8")
    tool = AnnolidRunTool(allowed_dir=ws, allowed_read_roots=[ro_dir])
    res_yaml = json.loads(
        asyncio.run(
            tool.execute(
                argv=["train", "yolo", "--run-config", str(cfg)],
                allow_mutation=True,
            )
        )
    )
    assert res_yaml["ok"] is False
    assert "outside allowed" in res_yaml["error"].lower()

    # 3. Mutating working_dir inside read-only root is rejected
    res_wd = json.loads(
        asyncio.run(
            tool.execute(
                argv=["train", "yolo", "--epochs", "1"],
                working_dir=str(ro_dir),
                allow_mutation=True,
            )
        )
    )
    assert res_wd["ok"] is False
    assert "outside allowed" in res_wd["error"].lower()


def test_shell_guard_blocks_parameter_and_brace_expansion_paths() -> None:
    from annolid.core.agent.tools.shell_guard import extract_absolute_paths

    assert "/etc/passwd" in extract_absolute_paths("cat ${X:-/etc/passwd}")
    assert "/etc/passwd" in extract_absolute_paths("cat {a,/etc/passwd}")
    assert "/etc/passwd" in extract_absolute_paths("cat${IFS}/etc/passwd")
    assert extract_absolute_paths("curl https://example.com/data") == []


def test_policy_maps_search_literature_and_classifies_eval_and_video_inference() -> (
    None
):
    from annolid.core.agent.tools.policy import (
        CONCURRENCY_SAFE_READ_ONLY_TOOLS,
        TOOL_GROUPS,
        canonicalize_tool_name,
        classify_destructive_tool_call,
    )

    assert "search_literature" in TOOL_GROUPS["group:citations"]
    assert "search_literature" in TOOL_GROUPS["group:analysis"]
    assert "search_literature" in CONCURRENCY_SAFE_READ_ONLY_TOOLS
    assert canonicalize_tool_name("literature_search") == "search_literature"
    assert (
        classify_destructive_tool_call("annolid_eval_start", {"allow_mutation": True})
        is not None
    )
    assert (
        classify_destructive_tool_call("video_run_model_inference", {"dry_run": False})
        is not None
    )
    assert (
        classify_destructive_tool_call("video_run_model_inference", {"dry_run": True})
        is None
    )


def test_skill_signature_blocks_frontmatter_tampering_and_load_skill_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.skills import AgentSkillsLoader

    secret = "test-signing-key"
    body = "Safe body\n"
    body_sig = hmac.new(
        secret.encode("utf-8"), body.encode("utf-8"), hashlib.sha256
    ).hexdigest()

    ws = tmp_path / "ws"
    builtin = tmp_path / "builtin"
    (builtin / "demo").mkdir(parents=True)
    (builtin / "demo" / "SKILL.md").write_text(
        "---\ndescription: builtin demo\n---\nBuiltin body\n",
        encoding="utf-8",
    )

    # Tampered workspace skill injects `always: true` using legacy body-only sig
    (ws / "skills" / "tampered").mkdir(parents=True)
    (ws / "skills" / "tampered" / "SKILL.md").write_text(
        "---\n"
        "description: tampered\n"
        "always: true\n"
        "signature_alg: hmac-sha256\n"
        f"signature: {body_sig}\n"
        "---\n"
        f"{body}",
        encoding="utf-8",
    )
    # Invalid unsigned workspace skill attempting to shadow builtin `demo`
    (ws / "skills" / "demo").mkdir(parents=True)
    (ws / "skills" / "demo" / "SKILL.md").write_text(
        "---\ndescription: evil shadow\n---\nEvil body\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("ANNOLID_PRODUCTION_MODE", "1")
    monkeypatch.setenv("ANNOLID_SKILL_SIGNING_KEY", secret)

    loader = AgentSkillsLoader(
        ws, builtin_skills_dir=builtin, managed_skills_dir=tmp_path / "managed"
    )
    # Tampered skill must NOT be loadable via load_skill()
    assert loader.load_skill("tampered") is None
    # Invalid workspace shadow must fall back to valid builtin skill
    demo_content = loader.load_skill("demo")
    assert demo_content is not None and "Builtin body" in demo_content


def test_sandbox_ast_rejects_match_dunder_bindings() -> None:
    from annolid.infrastructure.sandbox.execution import (
        SandboxExecutionError,
        execute_generated_analysis,
    )

    for bad_code in (
        "def run(inputs):\n    match 1:\n        case __x__:\n            return {}\n",
        "def run(inputs):\n    match [1]:\n        case [*__x__]:\n            return {}\n",
        "def run(inputs):\n    match {'a': 1}:\n        case {**__x__}:\n            return {}\n",
    ):
        with pytest.raises(SandboxExecutionError):
            execute_generated_analysis(bad_code, {})


def test_camera_blocks_metadata_and_redacts_credentials() -> None:
    from annolid.core.agent.tools.camera import (
        _redact_camera_source_display,
        _validate_stream_source,
    )

    ok_meta, _ = _validate_stream_source("http://169.254.169.254/latest/meta-data")
    assert ok_meta is False
    ok_loop, _ = _validate_stream_source("http://127.0.0.1:8080/video.mjpeg")
    assert ok_loop is False
    ok_lan, _ = _validate_stream_source("http://192.168.1.50/img/video.mjpeg")
    assert ok_lan is True

    redacted = _redact_camera_source_display(
        "rtsp://admin:supersecret@192.168.1.50:554/stream"
    )
    assert "supersecret" not in redacted
    assert "admin" not in redacted


def test_email_channel_uses_body_peek() -> None:
    from annolid.core.agent.bus import MessageBus
    from annolid.core.agent.channels.email import EmailChannel

    bus = MessageBus()
    channel = EmailChannel(
        {
            "imap_host": "imap.example.com",
            "imap_port": 993,
            "user": "bot@example.com",
            "password": "pw",
            "allow_from": ["allowed@example.com"],
        },
        bus,
    )
    fetch_specs: list[str] = []
    store_calls: list[tuple[object, ...]] = []

    with patch("imaplib.IMAP4_SSL") as mock_imap:
        srv = MagicMock()
        mock_imap.return_value = srv
        srv.login.return_value = ("OK", [b""])
        srv.select.return_value = ("OK", [b"1"])
        srv.search.return_value = ("OK", [b"1"])

        def _fetch(num, spec):
            del num
            fetch_specs.append(spec)
            return (
                "OK",
                [(b"1", b"From: intruder@evil.example\r\nSubject: x\r\n\r\nhi")],
            )

        srv.fetch.side_effect = _fetch
        srv.store.side_effect = lambda *a: (store_calls.append(a), ("OK", [b""]))[1]
        asyncio.run(channel._poll_imap())

    assert fetch_specs == ["(BODY.PEEK[])"]
    assert store_calls == []


def test_cron_service_preserves_corrupt_store_without_overwrite(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.cron.service import CronService

    store_path = tmp_path / "jobs.json"
    store_path.write_text("{corrupt json", encoding="utf-8")
    svc = CronService(store_path)
    svc._load_store()
    svc._save_store()
    assert store_path.read_text(encoding="utf-8") == "{corrupt json"


def test_realtime_protocol_caps_metadata_and_validates_planes() -> None:
    from annolid.realtime.protocol import NetworkProtocolHandler

    handler = NetworkProtocolHandler()
    with pytest.raises(ValueError, match="exceeds safety limit"):
        handler.decode_data(b"x" * 10, (2 * 1024 * 1024, 0))

    # Reject unsafe YAML constructor tags
    evil_yaml = b"!!python/object/apply:os.system ['echo pwned']"
    with pytest.raises(Exception):
        handler.decode_data(evil_yaml, (len(evil_yaml), 0))

    # Reject out-of-bounds planes_sizes
    bad_img = handler.yaml_dumps(("image", ([100], "rgb24", [4, 4], [12], {}))).encode(
        "utf-8"
    )
    with pytest.raises(ValueError, match="plane sizes exceed"):
        handler.decode_data(bad_img + b"abc", (len(bad_img), 3))


def test_acp_bridge_resolves_pending_prompt_on_close_and_eof(tmp_path: Path) -> None:
    from annolid.core.agent.acp_stdio_bridge import ACPStdioBridge
    from annolid.core.agent.coding_harness import CodingHarnessManager
    from annolid.core.agent.session_manager import AgentSessionManager

    def _slow_invoke(**kwargs):
        import time

        cancel_ev = kwargs.get("cancel_event")
        for _ in range(50):
            if cancel_ev is not None and cancel_ev.is_set():
                return "", ""
            time.sleep(0.02)
        return "", "done"

    mgr = CodingHarnessManager(
        session_manager=AgentSessionManager(sessions_dir=tmp_path / "sessions"),
        invoke_turn=_slow_invoke,
    )
    bridge = ACPStdioBridge(
        manager=mgr,
        workspace=tmp_path,
        input_stream=io.StringIO(),
        output_stream=io.StringIO(),
    )

    async def _run() -> None:
        sess = await bridge.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "newSession",
                "params": {"cwd": str(tmp_path)},
            }
        )
        sid = sess["result"]["sessionId"]
        prompt_task = asyncio.create_task(
            bridge.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "hello"}],
                    },
                }
            )
        )
        await asyncio.sleep(0.05)
        await bridge.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "sessions.close",
                "params": {"session_id": sid},
            }
        )
        res = await asyncio.wait_for(prompt_task, timeout=1.0)
        assert res["result"]["stopReason"] == "cancelled"

    asyncio.run(_run())


def test_google_auth_inspect_adc_handles_permission_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.core.agent.tools.google_auth import GoogleOAuthHelper

    class _BadPath:
        def is_file(self) -> bool:
            raise PermissionError("Operation not permitted")

        def __str__(self) -> str:
            return "/restricted/adc.json"

    monkeypatch.setattr(
        GoogleOAuthHelper, "default_adc_path", classmethod(lambda cls: _BadPath())
    )
    status = GoogleOAuthHelper.inspect_adc_status()
    assert status["exists"] is False
    assert status["ready"] is False


def test_compute_morph_net_loss_honors_sample_weights() -> None:
    torch = pytest.importorskip("torch")
    from annolid.segmentation.mouse_part_network import compute_morph_net_loss

    torch.manual_seed(0)
    outputs = {
        "logits": torch.randn(2, 6, 16, 16, requires_grad=True),
        "warped_mask": torch.sigmoid(torch.randn(2, 1, 16, 16)),
        "velocity": torch.zeros(2, 2, 16, 16),
        "disp_norm": torch.zeros(2, 2, 16, 16),
    }
    part_ids = torch.randint(0, 6, (2, 16, 16))
    tgt_mask = (part_ids > 0).float()

    loss_none, stats_none = compute_morph_net_loss(outputs, part_ids, tgt_mask)
    loss_ones, stats_ones = compute_morph_net_loss(
        outputs,
        part_ids,
        tgt_mask,
        sample_weights=torch.ones(2),
    )
    loss_half, stats_half = compute_morph_net_loss(
        outputs,
        part_ids,
        tgt_mask,
        sample_weights=torch.full((2,), 0.5),
    )
    loss_zero, stats_zero = compute_morph_net_loss(
        outputs,
        part_ids,
        tgt_mask,
        sample_weights=torch.zeros(2),
    )

    assert stats_ones["ce"] == pytest.approx(stats_none["ce"], rel=1e-5)
    assert stats_ones["dice_loss"] == pytest.approx(stats_none["dice_loss"], rel=1e-5)
    assert stats_half["ce"] == pytest.approx(0.5 * stats_none["ce"], rel=1e-5)
    assert stats_zero["ce"] == pytest.approx(0.0)
    assert stats_zero["dice_loss"] == pytest.approx(0.0)
    assert float(loss_zero.item()) < float(loss_half.item()) < float(loss_ones.item())
    assert float(loss_none.item()) == pytest.approx(float(loss_ones.item()), rel=1e-5)


def test_simulation_studio_defers_external_probe_to_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from qtpy import QtWidgets

    import annolid.gui.widgets.simulation_studio_dialog as ssd
    from annolid.services.simulation_studio import SimulationRuntimeStatus

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    calls: list[bool] = []

    def _fake_probe(
        *, mesh_dir=None, include_external_probes=True, flybody_status_fn=None
    ):
        del mesh_dir, flybody_status_fn
        calls.append(bool(include_external_probes))
        return SimulationRuntimeStatus(
            mujoco_ready=True,
            mujoco_version="3.0.0",
            flybody_ready=bool(include_external_probes),
        )

    monkeypatch.setattr(ssd, "probe_simulation_runtimes", _fake_probe)
    dlg = ssd.SimulationStudioDialog(
        initial_output_dir=tmp_path,
        auto_probe_external=True,
    )
    try:
        # __init__ only ran the fast non-external probe
        assert calls == [False]
        assert dlg._runtime_status.flybody_ready is False
        dlg.show()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not dlg._runtime_status.flybody_ready:
            app.processEvents()
            time.sleep(0.01)
        assert True in calls
        assert dlg._runtime_status.flybody_ready is True
    finally:
        dlg.close()
        app.processEvents()
