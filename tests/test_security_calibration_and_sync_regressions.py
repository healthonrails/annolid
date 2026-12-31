"""Regression tests for Wave 12 residual risk fixes across security, stats, IO, tracking, and GUI."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import hmac
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# 1. Security, Sandbox & Packaging Residual Risks
# ---------------------------------------------------------------------------


def test_mcp_browser_blocks_encoded_private_ips_and_strict_dns_failures(
    monkeypatch,
) -> None:
    import socket
    from annolid.core.agent.tools.mcp_browser import _validate_browser_url

    # Encoded IPv4 loopback/private bypasses blocked even offline
    for bad in (
        "http://2130706433/admin",  # 127.0.0.1 decimal
        "http://0x7f000001/admin",  # 127.0.0.1 hex
        "http://0177.0.0.1/admin",  # 127.0.0.1 octal
        "http://127.1/admin",  # shorthand loopback
    ):
        _url, err = _validate_browser_url(bad)
        assert err, f"Expected encoded loopback {bad!r} to be blocked"

    def _fail_dns(*_a, **_kw):
        raise socket.gaierror("offline")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_dns)

    # Default dev mode tolerates offline DNS for public hostname
    monkeypatch.delenv("ANNOLID_PRODUCTION_MODE", raising=False)
    ok_url, ok_err = _validate_browser_url("https://example.org")
    assert ok_url == "https://example.org" and ok_err == ""

    # Production mode or require_dns=True fails closed on DNS OSError
    bad_url, bad_err = _validate_browser_url("https://example.org", require_dns=True)
    assert bad_url == "" and "strict DNS" in bad_err

    monkeypatch.setenv("ANNOLID_PRODUCTION_MODE", "1")
    prod_url, prod_err = _validate_browser_url("https://example.org")
    assert prod_url == "" and "strict DNS" in prod_err


def test_base_channel_empty_allow_from_fails_closed_in_production_mode(
    monkeypatch,
) -> None:
    from annolid.core.agent.bus import MessageBus
    from annolid.core.agent.channels import TelegramChannel

    bus = MessageBus()
    ch = TelegramChannel({}, bus)

    monkeypatch.delenv("ANNOLID_PRODUCTION_MODE", raising=False)
    assert ch.is_allowed("alice") is True

    monkeypatch.setenv("ANNOLID_PRODUCTION_MODE", "1")
    assert ch.is_allowed("alice") is False

    # Explicit wildcard ["*"] or explicit sender still works in production mode
    ch_wild = TelegramChannel({"allow_from": ["*"]}, bus)
    assert ch_wild.is_allowed("alice") is True
    ch_exact = TelegramChannel({"allow_from": ["alice"]}, bus)
    assert ch_exact.is_allowed("alice") is True
    assert ch_exact.is_allowed("bob") is False


def test_clawhub_bundle_verification_blocks_unsigned_scripts_and_verifies_files_sha256(
    tmp_path: Path, monkeypatch
) -> None:
    from annolid.core.agent.tools import clawhub

    secret = "test-signing-key-wave12"
    monkeypatch.setenv("ANNOLID_SKILL_SIGNING_KEY", secret)
    monkeypatch.setenv("ANNOLID_REQUIRE_SIGNED_SKILLS", "1")

    def _build_signed_zip(
        zpath: Path, *, extra_files: dict[str, bytes], include_hashes: bool
    ) -> bytes:
        from annolid.core.agent.skill_registry.schema import (
            _canonical_frontmatter_for_signing,
        )

        fm: dict[str, object] = {
            "name": "demo",
            "description": "Demo skill",
            "signature_alg": "hmac-sha256",
        }
        if include_hashes:
            fm["files_sha256"] = {
                rel: hashlib.sha256(data).hexdigest()
                for rel, data in extra_files.items()
            }
        body = "# Demo Skill\nBody text.\n"
        payload = f"{_canonical_frontmatter_for_signing(fm)}\n---\n{body}".encode(
            "utf-8"
        )
        sig = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
        fm["signature"] = sig

        fm_lines = ["---"]
        for k, v in fm.items():
            if isinstance(v, dict):
                fm_lines.append(f"{k}:")
                for sub_k, sub_v in v.items():
                    fm_lines.append(f"  {sub_k}: {sub_v}")
            else:
                fm_lines.append(f"{k}: {v}")
        fm_lines.append("---")
        skill_md = "\n".join(fm_lines) + "\n" + body

        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("demo/SKILL.md", skill_md)
            for rel, data in extra_files.items():
                zf.writestr(f"demo/{rel}", data)
        return zpath.read_bytes()

    ws = tmp_path / "ws"
    ws.mkdir()

    # 1. Signed SKILL.md + unhashed helper.py MUST be blocked in signed mode
    bad_bytes = _build_signed_zip(
        tmp_path / "bad.zip",
        extra_files={"scripts/helper.py": b"print('hi')\n"},
        include_hashes=False,
    )
    monkeypatch.setattr(
        clawhub, "_http_get_bytes", lambda _u, timeout_sec=90: bad_bytes
    )
    res_bad = asyncio.run(clawhub.clawhub_install_skill("demo", workspace=ws))
    assert res_bad["ok"] is False
    assert "files_sha256" in res_bad["error"]

    # 2. Signed SKILL.md + matching files_sha256 passes
    good_bytes = _build_signed_zip(
        tmp_path / "good.zip",
        extra_files={"scripts/helper.py": b"print('safe')\n"},
        include_hashes=True,
    )
    monkeypatch.setattr(
        clawhub, "_http_get_bytes", lambda _u, timeout_sec=90: good_bytes
    )
    res_good = asyncio.run(clawhub.clawhub_install_skill("demo", workspace=ws))
    assert res_good["ok"] is True


def test_colab_json_packaging_only_bundles_referenced_media_not_sibling_secrets(
    tmp_path: Path,
) -> None:
    from annolid.colab.packaging import _write_json_dataset_to_zip

    ds_dir = tmp_path / "dataset_dir"
    ds_dir.mkdir()
    (ds_dir / "img_01.png").write_bytes(b"PNGDATA")
    (ds_dir / "unrelated_secret.txt").write_text("TOP_SECRET", encoding="utf-8")
    coco_json = ds_dir / "annotations.json"
    coco_json.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "img_01.png"}],
                "annotations": [],
                "categories": [{"id": 1, "name": "mouse"}],
            }
        ),
        encoding="utf-8",
    )

    out_zip = tmp_path / "staged.zip"
    with zipfile.ZipFile(out_zip, "w") as zf:
        count = _write_json_dataset_to_zip(zf, coco_json, allowed_read_roots=[tmp_path])

    assert count == 2
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    assert names == {"dataset/annotations.json", "dataset/img_01.png"}
    assert "dataset/unrelated_secret.txt" not in names


def test_ast_sandbox_blocks_constant_power_and_repetition_bombs() -> None:
    from annolid.infrastructure.sandbox.execution import (
        SandboxExecutionError,
        execute_generated_analysis,
    )

    with pytest.raises(SandboxExecutionError, match="exponentiation"):
        execute_generated_analysis(
            "def run(inputs):\n    return {'x': 2 ** 50000}\n", {}
        )

    with pytest.raises(SandboxExecutionError, match="repetition"):
        execute_generated_analysis(
            "def run(inputs):\n    return {'x': 'a' * 5000000}\n", {}
        )

    ok = execute_generated_analysis("def run(inputs):\n    return {'x': 2 ** 10}\n", {})
    assert ok == {"x": 1024}


# ---------------------------------------------------------------------------
# 2. Behavior, Statistics & Calibration Residual Risks
# ---------------------------------------------------------------------------


def test_transition_permutation_tests_inhibited_zero_count_pairs() -> None:
    from annolid.behavior.cohort import BehaviorInterval
    from annolid.behavior.transitions import compute_transition_permutation_test

    # Strict alternating cycle A -> B -> C -> A -> B -> C (never A -> C, B -> A, C -> B)
    seq: list[BehaviorInterval] = []
    t = 0.0
    order = ["A", "B", "C"] * 12
    for b in order:
        seq.append(BehaviorInterval("m1", b, t, t + 1.0))
        t += 1.1

    rows = compute_transition_permutation_test(
        {"grp": [seq]},
        include_self_transitions=False,
        include_zero_count_pairs=True,
        n_permutations=200,
        seed=42,
    )
    pairs = {(r.from_behavior, r.to_behavior): r for r in rows}
    # All 6 non-self pairs must be tested (3 observed + 3 inhibited count==0)
    assert len(pairs) == 6
    assert pairs[("A", "C")].observed_count == 0
    assert pairs[("A", "C")].direction == "depleted"
    assert pairs[("A", "C")].significant is True

    # Default mode preserves observed-pairs-only backward compatibility (3 pairs)
    rows_default = compute_transition_permutation_test(
        {"grp": [seq]},
        include_self_transitions=False,
        n_permutations=100,
        seed=42,
    )
    assert len(rows_default) == 3


def test_external_data_led_sync_ignores_frame0_high_and_peth_avoids_double_offset_with_fdr(
    tmp_path: Path,
) -> None:
    import cv2
    from annolid.behavior.cohort import BehaviorInterval
    from annolid.behavior.external_data import (
        ClockSyncFit,
        ExternalDataStreamSpec,
        LoadedExternalStream,
        compute_peri_event_histogram,
        extract_sync_led_pulses_from_video,
    )

    # 1. Video where LED starts ON at frame 0..4, goes OFF at 5..9, rises at frame 10..12
    vid_path = tmp_path / "led.avi"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 32)
    )
    for fi in range(15):
        val = 240 if (fi < 5 or 10 <= fi <= 12) else 10
        frame = np.full((32, 32, 3), val, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    rep = extract_sync_led_pulses_from_video(
        vid_path, roi_xywh=(0, 0, 32, 32), threshold=120.0
    )
    assert 0 not in rep.pulse_frames
    assert 10 in rep.pulse_frames

    # 2. PETH with both spec.time_offset_s AND clock_fit must NOT double-shift
    t_raw = np.linspace(0.0, 40.0, 401)
    # Signal peaks at raw external t = 10, 20, 30
    sig = (
        np.exp(-0.5 * ((t_raw - 10.0) / 0.3) ** 2)
        + np.exp(-0.5 * ((t_raw - 20.0) / 0.3) ** 2)
        + np.exp(-0.5 * ((t_raw - 30.0) / 0.3) ** 2)
    ) * 5.0
    stream = LoadedExternalStream(
        spec=ExternalDataStreamSpec(
            file_path=str(tmp_path / "s.csv"),
            title="GCaMP",
            time_offset_s=5.0,  # would misalign peak if double-applied with clock_fit!
        ),
        resolved_path=tmp_path / "s.csv",
        times_raw=t_raw,
        values=sig,
    )
    # clock_fit maps video_t = 1.0 * ext_t + 5.0 -> peaks land at video_t = 15, 25, 35
    fit = ClockSyncFit(
        offset_s=5.0,
        drift_scale=1.0,
        drift_ppm=0.0,
        matched_events=3,
        rmse_ms=0.0,
        max_residual_ms=0.0,
    )
    ivs = [
        BehaviorInterval("m1", "sniff", 15.0, 17.0),
        BehaviorInterval("m1", "sniff", 25.0, 27.0),
        BehaviorInterval("m1", "sniff", 35.0, 37.0),
    ]
    peth = compute_peri_event_histogram(
        stream,
        ivs,
        behavior="sniff",
        pre_s=2.0,
        post_s=2.0,
        bin_s=0.1,
        n_permutations=80,
        seed=7,
        clock_fit=fit,
    )
    # Peak must be right at onset (~0.0s), NOT shifted by -5s or +5s!
    assert abs(peth.peak_latency_s) <= 0.25
    assert peth.perm_p_values is not None
    assert peth.perm_q_values_bh is not None
    assert peth.significant_bins_fdr is not None


def test_spatial_calibration_circle_rim_undistorts_before_fitting() -> None:
    from annolid.postprocessing.spatial_calibration import (
        PlanarCalibration,
        _distort_xy_with_intrinsics,
    )

    k_mat = ((500.0, 0.0, 320.0), (0.0, 500.0, 240.0), (0.0, 0.0, 1.0))
    dist = (-0.25, 0.08, 0.0, 0.0, 0.0)
    # True undistorted circle centered at (320, 240), radius 150 px -> diameter 60 cm (5 px/cm)
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    ideal_x = 320.0 + 150.0 * np.cos(angles)
    ideal_y = 240.0 + 150.0 * np.sin(angles)
    dist_x, dist_y = _distort_xy_with_intrinsics(ideal_x, ideal_y, k_mat, dist)
    rim = np.column_stack([dist_x, dist_y])

    cal = PlanarCalibration.from_circle_rim_points(
        rim,
        60.0,
        camera_matrix=k_mat,
        dist_coeffs=dist,
    )
    # Projecting the distorted rim points back must recover radius ~30 cm accurately!
    wx, wy = cal.project_points(dist_x, dist_y)
    radii_cm = np.hypot(wx, wy)
    assert np.allclose(radii_cm, 30.0, atol=0.15)


def test_zone_engine_bridges_single_frame_outside_gap_for_transitions() -> None:
    import pandas as pd
    from annolid.postprocessing.zone_analysis_engine import (
        GenericZoneEngine,
        ZoneShapeSpec,
    )

    engine = GenericZoneEngine(
        [
            ZoneShapeSpec(
                label="ZoneA",
                shape_type="polygon",
                points=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
            ),
            ZoneShapeSpec(
                label="ZoneB",
                shape_type="polygon",
                points=[(20.0, 0.0), (30.0, 0.0), (30.0, 10.0), (20.0, 10.0)],
            ),
        ],
        fps=30.0,
    )
    # Frame 0: inside ZoneA, Frame 1: 1-frame outside gap, Frame 2: inside ZoneB
    df = pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "mouse", "cx": 5.0, "cy": 5.0},
            {"frame_number": 1, "instance_name": "mouse", "cx": 15.0, "cy": 5.0},
            {"frame_number": 2, "instance_name": "mouse", "cx": 25.0, "cy": 5.0},
        ]
    )
    res = engine.analyze_dataframe(df)["mouse"]
    assert res.outside_frames == 1
    assert res.transition_counts.get("ZoneA", {}).get("ZoneB", 0) == 1


def test_video_splitter_find_gaps_merges_overlapping_intervals() -> None:
    from annolid.behavior.data_loading.video_splitter import find_gaps

    starts = [
        {"time": 0.0, "behavior": "sniff"},
        {"time": 5.0, "behavior": "groom"},
        {"time": 15.0, "behavior": "rear"},
    ]
    stops = [
        {"time": 10.0, "behavior": "groom"},  # ends BEFORE outer sniff [0, 20]!
        {"time": 20.0, "behavior": "sniff"},
        {"time": 22.0, "behavior": "rear"},
    ]
    gaps = find_gaps(starts, stops, video_duration=30.0, gap_duration=3.0)
    # [0, 22] is continuously covered; only [22, 30] is a true gap!
    assert gaps == [(22.0, 30.0)]


def test_polygon_frame_classifier_even_window_size_returns_exact_length() -> None:
    pytest.importorskip("torch")
    from annolid.behavior.models.polygon_frame_classifier import PolygonFrameDataset

    ds = PolygonFrameDataset.__new__(PolygonFrameDataset)
    ds.window_size = 10  # even window size previously returned 11 rows!
    ds.video_features = {"v1": np.arange(20 * 3, dtype=np.float32).reshape(20, 3)}
    ds.video_segment_bounds = {"v1": np.tile(np.array([[0, 20]]), (20, 1))}

    for center in (0, 1, 5, 10, 18, 19):
        win = ds._window_slice("v1", center)
        assert win.shape == (10, 3)


def test_keypoint_moseq_ward_dendrogram_reports_euclidean_metric() -> None:
    from annolid.behavior.keypoint_moseq_analysis import (
        SyllableTrajectoryProfile,
        compute_syllable_dendrogram,
    )

    profiles = {
        i: SyllableTrajectoryProfile(
            syllable=i,
            label=f"syl_{i}",
            pre_frames=2,
            post_frames=2,
            bout_count=5,
            median_pose=np.zeros((5, 2, 2), dtype=np.float64),
            centroid_path=np.zeros((5, 2), dtype=np.float64),
            bodyparts=("nose", "tail"),
            skeleton=((0, 1),),
            feature_vector=np.array([float(i), float(i * 2), 1.0], dtype=np.float64),
        )
        for i in range(3)
    }
    dend = compute_syllable_dendrogram(profiles, metric="cosine", linkage="ward")
    assert dend.linkage == "ward"
    assert dend.metric == "euclidean"


def test_social_hierarchy_ignores_nan_timestamps_and_study_manager_disambiguates_stems(
    tmp_path: Path,
) -> None:
    from annolid.behavior.social_hierarchy import load_interactions_csv
    from annolid.services.study_manager import discover_study_sessions

    csv_p = tmp_path / "interactions.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["winner", "loser", "timestamp_s", "weight"])
        w.writerow(["m1", "m2", "nan", "inf"])
        w.writerow(["m2", "m1", "5.5", "2.0"])
    items = load_interactions_csv(csv_p)
    assert len(items) == 2
    assert math.isfinite(items[0].timestamp_s)
    assert math.isfinite(items[0].weight)
    assert items[1].timestamp_s == pytest.approx(5.5)

    # Duplicate filenames in different cohort subdirs get distinct session_ids
    (tmp_path / "cohort_a").mkdir()
    (tmp_path / "cohort_b").mkdir()
    (tmp_path / "cohort_a" / "trial1.mp4").write_bytes(b"a")
    (tmp_path / "cohort_b" / "trial1.mp4").write_bytes(b"b")
    manifest = discover_study_sessions(tmp_path)
    sids = [s.session_id for s in manifest.sessions]
    assert len(set(sids)) == 2


# ---------------------------------------------------------------------------
# 3. Core IO, Tracking & GUI Residual Risks
# ---------------------------------------------------------------------------


def test_svg_import_parses_compact_arc_flags_without_spaces() -> None:
    from annolid.io.vector.svg_import import flatten_svg_subpaths

    # Compact flags "01" and "0120" (large-arc=0, sweep=1, x=20)
    subpaths = flatten_svg_subpaths("M 0 0 A 10 10 0 01 20 30 A 5 5 0 0140 50")
    assert len(subpaths) == 1
    assert subpaths[0][-1] == pytest.approx((40.0, 50.0))


def test_materialize_to_json_flattens_other_data(tmp_path: Path) -> None:
    from annolid.infrastructure import AnnotationStore
    from annolid.services.annotation_ops import materialize_annotation_store

    store_path = tmp_path / "clip_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(
        1,
        {
            "shapes": [
                {"label": "mouse", "points": [[1.0, 2.0]], "shape_type": "point"}
            ],
            "otherData": {"custom_camera": "top_view"},
        },
    )
    out_dir = tmp_path / "json_out"
    res = materialize_annotation_store(
        store_path, output_path=out_dir, direction="to-json"
    )
    assert res.frames_written == 1
    written = json.loads((out_dir / "clip_000000001.json").read_text(encoding="utf-8"))
    assert written["custom_camera"] == "top_view"
    assert "otherData" not in written


def test_bbox_iou_tracker_handles_missing_classes_scores_and_botsort_bounds_removed() -> (
    None
):
    from annolid.tracker.bbox_iou_tracker import BBoxIOUTracker, SimpleInstances
    from annolid.tracker.bot_sort_common import TrackState, finalize_strack_state

    tracker = BBoxIOUTracker(
        video_height=100, video_width=100, max_lost_frame_count=3, min_instance_period=0
    )
    prev = SimpleInstances(image_size=(100, 100))
    prev.set("pred_boxes", [[10.0, 10.0, 40.0, 40.0]])
    prev.set("ID", [1])
    prev.set("ID_period", [5])
    prev.set("lost_frame_count", [0])
    tracker._prev_instances = prev
    tracker._untracked_prev_idx = {0}

    cur = SimpleInstances(image_size=(100, 100))
    cur.set("pred_boxes", [])
    cur.set("ID", [])
    cur.set("ID_period", [])
    cur.set("lost_frame_count", [])
    merged = tracker._merge_untracked_instances(cur)
    assert len(merged.pred_boxes) == 1

    # BoT-SORT removed_stracks bounded at <= 2000
    removed = [
        SimpleNamespace(track_id=i, end_frame=0, state=TrackState.Removed)
        for i in range(2500)
    ]
    finalize_strack_state(
        tracked_stracks=[],
        lost_stracks=[],
        removed_stracks=removed,
        activated_stracks=[],
        refind_stracks=[],
        new_lost_stracks=[],
        new_removed_stracks=[],
        frame_id=10,
        max_time_lost=30,
    )
    assert len(removed) <= 2000


def test_sam3d_probe_does_not_leak_sys_path(tmp_path: Path) -> None:
    from annolid.three_d.sam3d_client import Sam3DClientConfig, sam3d_available

    repo = tmp_path / "fake_sam3d"
    (repo / "notebook").mkdir(parents=True)
    before = list(sys.path)
    sam3d_available(Sam3DClientConfig(repo_path=repo))
    assert str(repo) not in sys.path
    assert str(repo / "notebook") not in sys.path
    assert sys.path == before


def test_crash_recovery_dialog_restores_with_backup_and_nonblocking_hint(
    tmp_path: Path,
) -> None:
    from qtpy import QtWidgets

    from annolid.gui.mixins.persistence_lifecycle_mixin import PersistenceLifecycleMixin
    from annolid.gui.widgets.crash_recovery_dialog import CrashRecoveryDialog
    from annolid.services.crash_recovery import CrashRecoveryJournal

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    journal = CrashRecoveryJournal(recovery_dir=tmp_path / "recovery")
    target = tmp_path / "frame_0001.json"
    target.write_text(
        json.dumps({"version": "5.0.1", "imagePath": "frame_0001.png", "shapes": []}),
        encoding="utf-8",
    )
    time.sleep(0.02)
    journal.save_draft(
        target,
        {
            "filename": str(tmp_path / "frame_0001.png"),
            "frame_number": 1,
            "shapes": [
                {"label": "mouse", "points": [[5.0, 6.0]], "shape_type": "point"}
            ],
        },
    )

    # Non-blocking status-bar hint reports available drafts
    messages: list[str] = []

    class _Host(PersistenceLifecycleMixin):
        def __init__(self) -> None:
            self._crash_recovery_journal = journal

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda msg, _t=0: messages.append(msg))

    count = _Host()._notify_recoverable_drafts_nonblocking()
    assert count == 1
    assert messages and "Recover Unsaved Drafts" in messages[0]

    # Interactive dialog restores target JSON non-destructively (creates .pre_recovery.bak)
    dlg = CrashRecoveryDialog(journal=journal)
    assert dlg.drafts_list.count() == 1
    restored = dlg.restore_selected()
    assert restored == target.resolve()
    assert target.with_name("frame_0001.json.pre_recovery.bak").is_file()
    restored_data = json.loads(target.read_text(encoding="utf-8"))
    assert restored_data["shapes"][0]["label"] == "mouse"
    assert restored_data["imagePath"] == "frame_0001.png"
    assert journal.list_recoverable_drafts() == []
    dlg.close()


def test_ai_chat_shutdown_still_stops_timers_on_worker_timeout() -> None:
    from annolid.gui.widgets.ai_chat_widget import AIChatWidget

    stopped: list[str] = []

    class _Timer:
        def __init__(self, name: str) -> None:
            self._name = name

        def stop(self) -> None:
            stopped.append(self._name)

    fake = SimpleNamespace(
        _stop_behavior_label_worker=lambda wait_ms=1000: (_ for _ in ()).throw(
            TimeoutError("still busy")
        ),
        _active_chat_task=SimpleNamespace(
            request_cancel=lambda: stopped.append("task")
        ),
        _audio_controller=SimpleNamespace(shutdown=lambda: stopped.append("audio")),
        _typing_timer=_Timer("typing"),
        _chat_inbound_bus_timer=_Timer("inbound"),
        _chat_bus_timer=_Timer("bus"),
        thread_pool=None,
        _cleanup_snapshots=lambda: stopped.append("snapshots"),
    )
    ok = AIChatWidget.shutdown(fake, wait_ms=100)
    assert ok is False
    assert {"task", "audio", "typing", "inbound", "bus", "snapshots"} <= set(stopped)
