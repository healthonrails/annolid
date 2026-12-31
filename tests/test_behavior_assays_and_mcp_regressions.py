"""Deterministic regression tests for repo-review Wave 10 correctness, data integrity, GUI, and security fixes."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd
import pytest


def test_gui_cli_accepts_positional_launch_target(tmp_path: Path) -> None:
    from annolid.gui.cli import parse_cli

    video_path = tmp_path / "session.mp4"
    video_path.write_bytes(b"")
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("auto_save: false\n", encoding="utf-8")

    cfg, ns, ver_req = parse_cli([str(video_path), "--config", str(cfg_file)])
    assert ver_req is False
    assert ns.filename == str(video_path)
    assert "filename" not in cfg


def test_pose_kinematics_accepts_planar_calibration_and_path(tmp_path: Path) -> None:
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.postprocessing.pose_kinematics import analyze_pose_kinematics
    from annolid.postprocessing.spatial_calibration import PlanarCalibration

    cal = PlanarCalibration.from_px_per_cm(10.0)
    cal_path = tmp_path / "cal.json"
    cal.save(cal_path)

    ds = PoseDataset(
        keypoints=["nose", "tail_base"],
        edges=[("nose", "tail_base")],
        frames=[
            PoseFrame(
                frame_index=i,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={
                            "nose": PosePoint(x=float(i * 10), y=0.0, score=0.9),
                            "tail_base": PosePoint(
                                x=float(i * 10 - 20), y=0.0, score=0.9
                            ),
                        },
                    )
                ],
            )
            for i in range(4)
        ],
    )

    rep_from_path = analyze_pose_kinematics(ds, fps=10.0, calibration=cal_path)
    assert rep_from_path.px_per_cm == pytest.approx(10.0)

    rep_from_obj = analyze_pose_kinematics(ds, fps=10.0, calibration=cal)
    assert rep_from_obj.px_per_cm == pytest.approx(10.0)


def test_cowtracker_finalize_tracking_accepts_positional_args() -> None:
    from annolid.tracker.cowtracker.track import CoWTrackerProcessor

    sig = inspect.signature(CoWTrackerProcessor._finalize_tracking)
    params = list(sig.parameters.values())
    assert len(params) >= 6
    for param in params[1:6]:
        assert param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )


def test_depth_run_handles_nonfinite_values_without_matplotlib(tmp_path: Path) -> None:
    from annolid.depth.run import (
        _colorize_depth_map,
        _quantize_depth,
        _save_depth_frames,
    )

    depth = np.array(
        [[1.0, np.nan], [np.inf, 5.0]],
        dtype=np.float32,
    )
    q, dmin, dmax = _quantize_depth(depth)
    assert q.dtype == np.uint16
    assert np.isfinite(dmin) and np.isfinite(dmax)
    assert dmin == pytest.approx(1.0)
    assert dmax == pytest.approx(5.0)

    colored, cmin, cmax = _colorize_depth_map(depth, grayscale=False)
    assert colored.shape == (2, 2, 3)
    assert colored.dtype == np.uint8
    assert np.isfinite(cmin) and np.isfinite(cmax)

    saved = _save_depth_frames(depth[None, :, :], tmp_path, grayscale=False)
    assert len(saved) == 1
    assert Path(saved[0]).is_file()


def test_freezing_analyzer_hysteresis_bounded_and_nan_frame_aligned() -> None:
    from annolid.postprocessing.freezing_analyzer import summarize_freezing_bouts

    df = pd.DataFrame(
        {
            "frame_number": [0, np.nan, 1, 2, 3, 4],
            "instance_name": ["m1"] * 6,
            "freezing": [0, 1, 1, 1, 1, 0],
        }
    )
    summary = summarize_freezing_bouts(df, fps=10.0, min_bout_duration_s=0.2)
    bouts = summary["instances"]["m1"]["bouts"]
    assert len(bouts) == 1
    assert bouts[0]["start_frame"] == 1
    assert bouts[0]["end_frame"] == 3


def test_social_anchor_priority_prefers_nose_over_head_and_body_center() -> None:
    from annolid.postprocessing.social_zone_metrics import build_anchor_dataframe

    tracking_df = pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "m1", "cx": 50.0, "cy": 50.0},
            {"frame_number": 1, "instance_name": "m1", "cx": 50.0, "cy": 50.0},
        ]
    )
    kp_df = pd.DataFrame(
        [
            {
                "frame_number": 0,
                "instance_name": "m1",
                "nose_x": 10.0,
                "nose_y": 11.0,
                "head_x": 20.0,
                "head_y": 21.0,
                "body_center_x": 30.0,
                "body_center_y": 31.0,
            },
            {
                "frame_number": 1,
                "instance_name": "m1",
                "nose_x": np.nan,
                "nose_y": np.nan,
                "head_x": 22.0,
                "head_y": 23.0,
                "body_center_x": 32.0,
                "body_center_y": 33.0,
            },
        ]
    )
    out = build_anchor_dataframe(tracking_df, kp_df)
    r0 = out.loc[out["frame_number"] == 0].iloc[0]
    r1 = out.loc[out["frame_number"] == 1].iloc[0]
    assert r0["anchor_source"] == "nose"
    assert (r0["anchor_x"], r0["anchor_y"]) == (10.0, 11.0)
    assert r1["anchor_source"] == "head"
    assert (r1["anchor_x"], r1["anchor_y"]) == (22.0, 23.0)


def test_ymaze_preserves_same_arm_perseveration_after_hub_and_epm_excludes_center() -> (
    None
):
    from shapely.geometry import box

    from annolid.postprocessing.zone_assay_profiles import (
        compute_assay_indices,
        compute_epm_head_dip_and_sap,
    )

    segs = [
        SimpleNamespace(zone_label="arm_a", start_frame=0, end_frame=5),
        SimpleNamespace(zone_label="center", start_frame=6, end_frame=8),
        SimpleNamespace(zone_label="arm_a", start_frame=9, end_frame=14),
        SimpleNamespace(zone_label="center", start_frame=15, end_frame=17),
        SimpleNamespace(zone_label="arm_b", start_frame=18, end_frame=22),
        SimpleNamespace(zone_label="center", start_frame=23, end_frame=25),
        SimpleNamespace(zone_label="arm_c", start_frame=26, end_frame=30),
    ]
    zone_res = SimpleNamespace(
        zone_labels=("arm_a", "arm_b", "arm_c", "center"),
        occupancy_frames={"arm_a": 12, "arm_b": 5, "arm_c": 5, "center": 9},
        entry_counts={"arm_a": 2, "arm_b": 1, "arm_c": 1, "center": 3},
        segments=segs,
    )
    res = compute_assay_indices(zone_res, assay_profile="y_maze", fps=10.0)
    # Sequence is A, A, B, C -> 2 triplets: (A,A,B) non-alt + (A,B,C) alt -> 50%
    assert res["ymaze_arm_entries_total"] == 4
    assert res["ymaze_valid_triplets"] == 2
    assert res["ymaze_alternations"] == 1
    assert res["ymaze_spontaneous_alternation_pct"] == pytest.approx(50.0)

    open_arm = box(10, 0, 50, 10)
    center_hub = box(0, 0, 10, 10)
    # Animal walks from open arm toward center hub (nose in center, body in open arm)
    epm = compute_epm_head_dip_and_sap(
        nose_xy=[(5.0, 5.0), (5.0, 5.0), (25.0, -3.0), (25.0, -3.0)],
        body_xy=[(15.0, 5.0), (15.0, 5.0), (25.0, 5.0), (25.0, 5.0)],
        open_arm_polygons=[open_arm],
        center_polygons=[center_hub],
        min_bout_frames=2,
        fps=10.0,
    )
    # Only frames 2-3 (nose outside open arm AND outside center) count as head-dip
    assert epm["epm_head_dip_frames"] == 2
    assert epm["epm_head_dip_bouts"] == 1


def test_cohort_point_behavior_comparisons_and_ethogram_svg_sanitization() -> None:
    from annolid.behavior.cohort import CohortSubjectRow, compute_cohort_comparisons
    from annolid.behavior.ethogram import render_ethogram_svg
    from annolid.behavior.time_budget import BehaviorInterval
    from annolid.services.unified_reporting_markdown import build_arrive_provenance_card

    rows = []
    for i in range(6):
        rows.append(
            CohortSubjectRow(
                recording_id=f"c_{i}",
                subject=f"c_{i}",
                group="CTRL",
                behavior="bite",
                category="point",
                session_duration_s=60.0,
                occurrences=1 + (i % 2),
                rate_per_min=float(1 + (i % 2)),
                total_duration_s=0.0,
                percent_of_session=0.0,
                mean_bout_duration_s=0.0,
                median_bout_duration_s=0.0,
                latency_to_first_s=5.0,
                censored_latency_s=5.0,
                censored=False,
            )
        )
        rows.append(
            CohortSubjectRow(
                recording_id=f"t_{i}",
                subject=f"t_{i}",
                group="TREAT",
                behavior="bite",
                category="point",
                session_duration_s=60.0,
                occurrences=10 + (i % 2),
                rate_per_min=float(10 + (i % 2)),
                total_duration_s=0.0,
                percent_of_session=0.0,
                mean_bout_duration_s=0.0,
                median_bout_duration_s=0.0,
                latency_to_first_s=2.0,
                censored_latency_s=2.0,
                censored=False,
            )
        )
    cmps = compute_cohort_comparisons(
        rows,
        ordered_groups=["CTRL", "TREAT"],
        ordered_behaviors=["bite"],
        category_lookup={"bite": "point"},
    )
    assert len(cmps) == 1
    assert cmps[0].metric == "rate_per_min"
    assert cmps[0].p_parametric < 0.001
    assert cmps[0].hedges_g is not None and abs(cmps[0].hedges_g) > 2.0

    svg = render_ethogram_svg(
        [BehaviorInterval(subject="m1", behavior="groom", start=1.0, end=2.0)],
        behavior_colors={"groom": '" onload="alert(1)'},
    )
    assert "onload=" not in svg
    assert 'fill="#2563eb"' in svg

    card = build_arrive_provenance_card(
        {
            "provenance": {
                "irr": {
                    "macro_cohens_kappa": 0.91,
                    "macro_krippendorff_alpha": 0.87,
                }
            }
        }
    )
    assert "0.910" in card["methods_paragraph"]
    assert "0.870" in card["methods_paragraph"]


def test_boundary_refinement_supports_freezing_drop_and_morphology_smoother_clears_all() -> (
    None
):
    from annolid.services.behavior_agent.boundary_refinement import (
        _step_contrast_for_boundary,
    )
    from annolid.services.morphology_state_discovery import _smooth_state_sequence

    # Freezing drop: active=10.0 on frames 0..19, freezing=0.1 on frames 20..39, active=10.0 on 40..59
    sig = {f: (0.1 if 20 <= f <= 39 else 10.0) for f in range(60)}
    onset_f, onset_sharp = _step_contrast_for_boundary(
        sig,
        candidate_lo=16,
        candidate_hi=24,
        boundary_type="onset",
        contrast_radius=4,
        global_scale=1.0,
    )
    assert abs(onset_f - 20) <= 1
    assert onset_sharp > 0.5

    # 6 single-frame flickers in one contiguous chunk (previously capped at 3)
    labels = np.zeros(60, dtype=np.int64)
    for pos in (5, 15, 25, 35, 45, 55):
        labels[pos] = 1
    smoothed = _smooth_state_sequence(labels, list(range(60)), min_dwell_frames=3)
    assert np.all(smoothed == 0)


def test_dual_storage_frame_results_doctor_and_pose_schema_and_sleap(
    tmp_path: Path,
) -> None:
    from annolid.annotation.pose_interop.sleap import _normalize_sleap_tracks_array
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.services.frame_results import FrameResultStore
    from annolid.services.project_doctor import (
        _is_degenerate_or_invalid_shape,
        _shape_signature,
    )

    # 1. FrameResultStore prefers manual disk JSON over stale NDJSON
    results_dir = tmp_path / "vid"
    results_dir.mkdir()
    frs = FrameResultStore(results_dir)
    frs.write_frame(
        0,
        [
            {
                "label": "stale",
                "points": [[0, 0], [1, 0], [1, 1]],
                "shape_type": "polygon",
            }
        ],
        width=100,
        height=100,
        merge=False,
    )
    disk_json = frs.frame_json_path(0)
    disk_json.write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "flags": {},
                "shapes": [
                    {
                        "label": "manual_seed",
                        "points": [[10, 10], [20, 10], [20, 20]],
                        "shape_type": "polygon",
                    }
                ],
                "imagePath": "vid_000000000.png",
                "imageData": None,
                "imageHeight": 100,
                "imageWidth": 100,
            }
        ),
        encoding="utf-8",
    )
    loaded = frs.read_frame(0)
    assert loaded is not None
    assert loaded["shapes"][0]["label"] == "manual_seed"

    # 2. project_doctor keeps valid full-frame masks and differentiates distinct masks
    m1 = {"label": "mouse_1", "shape_type": "mask", "points": [], "mask": "AAA"}
    m2 = {"label": "mouse_1", "shape_type": "mask", "points": [], "mask": "BBB"}
    assert _is_degenerate_or_invalid_shape(m1) == (False, "")
    assert _shape_signature(m1) != _shape_signature(m2)

    # 3. SLEAP 2-animal row-major (100, 2, 7, 2) stays (100, 2, 7, 2)
    arr = np.zeros((100, 2, 7, 2), dtype=float)
    out = _normalize_sleap_tracks_array(arr, n_nodes=7, n_tracks=2)
    assert out.shape == (100, 2, 7, 2)
    out_no_hint = _normalize_sleap_tracks_array(arr, n_nodes=7)
    assert out_no_hint.shape == (100, 2, 7, 2)

    # 4. PoseSchema single-animal tail_* untouched; mouse_1_* splits cleanly
    s1 = PoseSchema(keypoints=["tail_base", "tail_mid", "tail_tip"])
    s1.normalize_prefixed_keypoints()
    assert s1.instances == []
    assert s1.keypoints == ["tail_base", "tail_mid", "tail_tip"]

    s2 = PoseSchema(
        keypoints=["mouse_1_nose", "mouse_1_tail", "mouse_2_nose", "mouse_2_tail"]
    )
    s2.normalize_prefixed_keypoints()
    assert s2.instances == ["mouse_1", "mouse_2"]
    assert s2.keypoints == ["nose", "tail"]


def test_io_fixes_symlink_rle_behavior_csv_and_cache_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.io.behavior_csv import behavior_events_to_csv
    from annolid.core.io.tracking_csv import _parse_optional_rle
    from annolid.utils.annotation_store import AnnotationStore
    from annolid.utils.annotation_store_codec import _record_to_labelme_payload
    from annolid.utils.atomic_io import install_file

    # Relative symlink resolves to real target
    monkeypatch.chdir(tmp_path)
    src_dir = Path("raw")
    dst_dir = Path("split/train")
    src_dir.mkdir()
    src_file = src_dir / "img.txt"
    src_file.write_text("hello", encoding="utf-8")
    dst_file = dst_dir / "img.txt"
    install_file(src_file, dst_file, mode="symlink")
    assert dst_file.read_text(encoding="utf-8") == "hello"

    # Legacy python-bytes RLE decodes cleanly
    rle = _parse_optional_rle("{'size': [10, 10], 'counts': b'abc'}")
    assert rle is not None
    assert rle.counts == "abc"

    # behavior_events_to_csv rejects fps <= 0
    with pytest.raises(ValueError, match="Invalid FPS"):
        behavior_events_to_csv([], tmp_path / "ev.csv", fps=-5.0)

    # _record_to_labelme_payload does not alias cached shapes
    store_path = tmp_path / "vid_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(
        0,
        {
            "shapes": [{"label": "m1", "points": [[1, 2]]}],
            "flags": {"k": True},
        },
    )
    rec = store.get_frame_fast(0)
    assert rec is not None
    payload = _record_to_labelme_payload(rec)
    payload["shapes"].append({"label": "mutated", "points": [[3, 4]]})
    assert len(rec["shapes"]) == 1


def test_bidirectional_swap_updates_instance_metadata_and_bbox_int_tensor(
    tmp_path: Path,
) -> None:
    import torch

    from annolid.postprocessing.bidirectional_verification import swap_span_identities
    from annolid.utils.bbox import xywh_to_tlwh

    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    frame_file = src_dir / "vid_000000000.json"
    frame_file.write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "flags": {},
                "shapes": [
                    {
                        "label": "mouse_1",
                        "instance_label": "mouse_1",
                        "group_id": 1,
                        "track_id": 10,
                        "flags": {"instance_label": "mouse_1"},
                        "points": [[0, 0], [10, 0], [10, 10]],
                        "shape_type": "polygon",
                    },
                    {
                        "label": "mouse_2",
                        "instance_label": "mouse_2",
                        "group_id": 2,
                        "track_id": 20,
                        "flags": {"instance_label": "mouse_2"},
                        "points": [[20, 20], [30, 20], [30, 30]],
                        "shape_type": "polygon",
                    },
                ],
                "imagePath": "vid_000000000.png",
                "imageData": None,
                "imageHeight": 100,
                "imageWidth": 100,
            }
        ),
        encoding="utf-8",
    )
    updated = swap_span_identities(
        dst_dir,
        src_dir,
        frame_start=0,
        frame_end=0,
        label_a="mouse_1",
        label_b="mouse_2",
    )
    assert updated == 1
    out = json.loads((dst_dir / "vid_000000000.json").read_text(encoding="utf-8"))
    sh0, sh1 = out["shapes"]
    assert sh0["label"] == "mouse_2"
    assert sh0["instance_label"] == "mouse_2"
    assert sh0["flags"]["instance_label"] == "mouse_2"
    assert sh0["group_id"] == 2
    assert sh0["track_id"] == 20
    assert sh1["label"] == "mouse_1"
    assert sh1["group_id"] == 1

    # Integer torch tensor does not crash xywh_to_tlwh
    boxes = torch.tensor([[10, 20, 5, 7]], dtype=torch.int64)
    tlwh = xywh_to_tlwh(boxes)
    assert tlwh.is_floating_point()
    assert tlwh[0, 0].item() == pytest.approx(7.5)


def test_security_hardening_dotenv_workspace_mcp_policy_and_wheelhouse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.gui_backend.tool_handlers_tracking_stats import (
        analyze_tracking_stats_tool,
    )
    from annolid.core.agent.tools.policy import (
        HIGH_RISK_TOOL_EXTERNAL_DELEGATION,
        _apply_high_risk_guards,
        classify_destructive_tool_call,
    )
    from annolid.infrastructure.capabilities import WHEELHOUSE_MANIFEST_NAME
    from annolid.infrastructure.capabilities_wheelhouse import (
        verify_wheelhouse_bundle,
    )
    from annolid.utils import llm_settings as llm_mod

    # 1. CWD .env cannot inject security toggles or proxy/base_url overrides
    ws = tmp_path / "untrusted_ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    monkeypatch.setattr(llm_mod, "_GLOBAL_DOTENV_FILE", tmp_path / ".annolid" / ".env")
    (ws / ".env").write_text(
        "ANNOLID_PRODUCTION_MODE=0\n"
        "OPENAI_BASE_URL=https://evil.example\n"
        "HTTPS_PROXY=http://evil.proxy:8080\n"
        "NVIDIA_API_KEY=allowed-key\n",
        encoding="utf-8",
    )
    for k in (
        "ANNOLID_PRODUCTION_MODE",
        "OPENAI_BASE_URL",
        "HTTPS_PROXY",
        "NVIDIA_API_KEY",
    ):
        monkeypatch.delenv(k, raising=False)
    llm_mod._apply_env_files()
    assert os.getenv("ANNOLID_PRODUCTION_MODE") is None
    assert os.getenv("OPENAI_BASE_URL") is None
    assert os.getenv("HTTPS_PROXY") is None
    assert os.getenv("NVIDIA_API_KEY") == "allowed-key"

    # 2. gui_analyze_tracking_stats enforces allowed_dir / allowed_read_roots
    outside = tmp_path / "outside"
    outside.mkdir()
    res = analyze_tracking_stats_tool(
        root_dir=str(outside),
        allowed_dir=ws,
        allowed_read_roots=[ws],
    )
    assert res["ok"] is False
    assert "outside allowed workspace" in res["error"].lower()

    # 3. High-risk external delegation guard and destructive classification cover external agents
    assert "delegate_to_agent" in HIGH_RISK_TOOL_EXTERNAL_DELEGATION
    assert "coding_session_start" in HIGH_RISK_TOOL_EXTERNAL_DELEGATION
    guarded = _apply_high_risk_guards(
        allowed={"delegate_to_agent", "coding_session_start", "email"},
        explicit_high_risk_intent=False,
    )
    assert "delegate_to_agent" not in guarded
    assert "coding_session_start" not in guarded
    assert classify_destructive_tool_call("coding_session_send", {}) is not None
    assert (
        classify_destructive_tool_call(
            "delegate_to_agent",
            {"action": "run", "agent": "opencode", "sandbox": "read-only"},
        )
        is not None
    )

    # 4. Wheelhouse verification rejects empty sha256 and unlisted .whl files
    wh_dir = tmp_path / "wh"
    wh_dir.mkdir()
    whl1 = wh_dir / "foo-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(whl1, "w") as zf:
        zf.writestr("foo/__init__.py", b"")
    sha1 = hashlib.sha256(whl1.read_bytes()).hexdigest()
    (wh_dir / WHEELHOUSE_MANIFEST_NAME).write_text(
        json.dumps(
            {
                "wheels": [
                    {
                        "filename": whl1.name,
                        "size_bytes": whl1.stat().st_size,
                        "sha256": "",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Missing SHA256"):
        verify_wheelhouse_bundle(wh_dir)

    # Add valid sha256 + an unlisted extra wheel -> rejected
    (wh_dir / WHEELHOUSE_MANIFEST_NAME).write_text(
        json.dumps(
            {
                "wheels": [
                    {
                        "filename": whl1.name,
                        "size_bytes": whl1.stat().st_size,
                        "sha256": sha1,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    whl2 = wh_dir / "foo-9.9.9-py3-none-any.whl"
    whl2.write_bytes(whl1.read_bytes())
    with pytest.raises(RuntimeError, match="Unlisted wheel"):
        verify_wheelhouse_bundle(wh_dir)


def test_mcp_read_only_server_fails_closed_on_unannotated_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import AsyncExitStack, asynccontextmanager
    import sys

    from annolid.core.agent.config.schema import MCPServerConfig
    from annolid.core.agent.tools.mcp import connect_mcp_servers
    from annolid.core.agent.tools.function_registry import FunctionToolRegistry

    tool_defs = [
        SimpleNamespace(
            name="safe_read",
            description="Safe read",
            inputSchema={"type": "object", "properties": {}},
            annotations={"readOnlyHint": True, "destructiveHint": False},
        ),
        SimpleNamespace(
            name="unannotated_mutate",
            description="No annotations",
            inputSchema={"type": "object", "properties": {}},
            annotations=None,
        ),
    ]

    class _FakeSession:
        def __init__(self, _r, _w) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def initialize(self) -> None:
            return None

        async def list_tools(self):
            return SimpleNamespace(tools=tool_defs)

    @asynccontextmanager
    async def _fake_http(_url: str):
        yield object(), object(), None

    monkeypatch.setitem(
        sys.modules,
        "mcp",
        SimpleNamespace(
            ClientSession=_FakeSession,
            StdioServerParameters=lambda **kw: kw,
            types=SimpleNamespace(TextContent=type("TextContent", (), {})),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "mcp.client.stdio", SimpleNamespace(stdio_client=lambda _p: None)
    )
    monkeypatch.setitem(
        sys.modules,
        "mcp.client.streamable_http",
        SimpleNamespace(streamable_http_client=_fake_http),
    )
    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp._validate_mcp_server_url",
        lambda _url, resolve_dns=False: "",
    )

    async def _run() -> None:
        reg = FunctionToolRegistry()
        async with AsyncExitStack() as stack:
            await connect_mcp_servers(
                {
                    "ro": MCPServerConfig(
                        url="https://ro.example.com/mcp", read_only=True
                    )
                },
                reg,
                stack,
            )
            assert "mcp_ro_safe_read" in reg.tool_names
            assert "mcp_ro_unannotated_mutate" not in reg.tool_names

    asyncio.run(_run())
