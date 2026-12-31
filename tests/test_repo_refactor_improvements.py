"""Focused regression tests for repository refactoring and hardening improvements."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess

from PIL import Image
import pytest

from annolid.core.agent.gui_backend import router as gui_router
from annolid.core.agent.tools import common as tool_common
from annolid.core.agent.tools import function_video
from annolid.datasets.polygon_dataset import process_sequence
from annolid.gui import flybody_support
from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.atomic_io import atomic_save_pil_image


def test_function_video_uses_canonical_common_path_guards(tmp_path: Path) -> None:
    assert function_video._resolve_read_path is tool_common._resolve_read_path
    assert function_video._resolve_write_path is tool_common._resolve_write_path
    assert (
        function_video._normalize_allowed_read_roots
        is tool_common._normalize_allowed_read_roots
    )

    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"")
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    with pytest.raises(PermissionError, match="outside allowed read roots"):
        function_video._resolve_read_path(str(outside), allowed_dir=allowed)


def test_probe_flybody_runtime_handles_timeout_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_python = tmp_path / "python"
    fake_python.write_text("", encoding="utf-8")
    flybody_support._PROBE_CACHE.clear()

    seen_timeout: list[float | None] = []

    def _timeout_run(cmd, **kwargs):
        seen_timeout.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1.0))

    monkeypatch.setattr(flybody_support.subprocess, "run", _timeout_run)

    result = flybody_support.probe_flybody_runtime(fake_python, timeout=2.5)
    assert seen_timeout == [2.5]
    assert result["ready"] is False
    assert result["returncode"] == -1
    assert "timed out" in str(result.get("stderr", "")).lower()


def test_polygon_dataset_process_sequence_merges_ndjson_with_disk_precedence(
    tmp_path: Path,
) -> None:
    seq_dir = tmp_path / "seq_demo"
    seq_dir.mkdir()

    # Frame 0 on disk (manual seed) must take precedence over stale frame 0 in NDJSON.
    disk_frame0 = {
        "version": "5.0.0",
        "shapes": [
            {
                "label": "mouse_a",
                "shape_type": "polygon",
                "points": [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]],
            }
        ],
        "imagePath": "seq_demo_000000000.png",
    }
    (seq_dir / "seq_demo_000000000.json").write_text(
        json.dumps(disk_frame0), encoding="utf-8"
    )

    store = AnnotationStore(seq_dir / f"seq_demo{AnnotationStore.STORE_SUFFIX}")
    store.put_frame(
        0,
        {
            "version": "5.0.0",
            "shapes": [
                {
                    "label": "stale_mouse",
                    "shape_type": "polygon",
                    "points": [
                        [100.0, 100.0],
                        [110.0, 100.0],
                        [110.0, 110.0],
                        [100.0, 110.0],
                    ],
                }
            ],
            "imagePath": "seq_demo_000000000.png",
        },
    )
    store.put_frame(
        1,
        {
            "version": "5.0.0",
            "shapes": [
                {
                    "label": "mouse_a",
                    "shape_type": "polygon",
                    "points": [[30.0, 30.0], [40.0, 30.0], [40.0, 40.0], [30.0, 40.0]],
                }
            ],
            "imagePath": "seq_demo_000000001.png",
        },
    )

    result = process_sequence(seq_dir, num_points=4)
    kps = result["keypoints"]
    assert len(kps) == 2
    # Frame 0 coordinates come from disk JSON (~10-20), not stale NDJSON (~100-110).
    assert max(kps[0][0][0]) <= 25.0
    # Frame 1 coordinates come from NDJSON (~30-40).
    assert min(kps[1][0][0]) >= 25.0


def test_atomic_save_pil_image_replaces_atomically_without_tmp_leftovers(
    tmp_path: Path,
) -> None:
    dest = tmp_path / "nested" / "out.png"
    img = Image.new("RGB", (8, 8), color=(12, 34, 56))
    saved = atomic_save_pil_image(img, dest)
    assert saved == dest
    assert dest.is_file()
    leftovers = [p for p in dest.parent.iterdir() if ".tmp" in p.name]
    assert leftovers == []


def test_swarm_progress_callback_binds_agent_name_per_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.core.agent.swarm import SwarmAgent, SwarmManager
    from annolid.gui.widgets import threejs_viewer_server as srv

    recorded_callbacks: list = []
    visualizer_events: list[tuple[str, str]] = []

    def _fake_update_node(node_id: str, status: str, task: str, **kwargs):
        _ = (status, kwargs)
        visualizer_events.append((node_id, task))

    class _FakeLoop:
        async def run(self, prompt, *, on_progress=None, **kwargs):
            _ = (prompt, kwargs)
            if on_progress is not None:
                recorded_callbacks.append(on_progress)

            class _Res:
                content = "step done"

            return _Res()

        async def close(self) -> None:
            return None

    monkeypatch.setattr(srv, "update_swarm_node", _fake_update_node)
    manager = SwarmManager()
    manager.register_agent(
        SwarmAgent(
            name="Planner",
            role="planner",
            system_prompt="plan",
            loop_factory=lambda: _FakeLoop(),
        )
    )
    manager.register_agent(
        SwarmAgent(
            name="Reviewer",
            role="reviewer",
            system_prompt="review",
            loop_factory=lambda: _FakeLoop(),
        )
    )

    asyncio.run(manager.run_swarm("Check progress binding", max_turns=1))
    assert len(recorded_callbacks) == 2

    # Invoke the first agent's callback AFTER the loop has already moved to Reviewer.
    visualizer_events.clear()
    recorded_callbacks[0]("late progress tick")
    assert visualizer_events
    assert visualizer_events[0][0] == "planner"


def test_router_dispatch_registry_handles_empty_and_unknown_commands() -> None:
    noop = lambda *a, **kw: {"ok": True}  # noqa: E731
    kwargs = {
        k: noop
        for k in (
            "open_video",
            "describe_image",
            "open_url",
            "open_in_browser",
            "open_threejs",
            "open_threejs_example",
            "open_pdf",
            "pdf_summarize",
            "set_frame",
            "track_next_frames",
            "segment_track_video",
            "label_behavior_segments",
            "process_video_behaviors",
            "score_aggression_bouts",
            "sam3_agent_video_track",
            "correct_tracking_ndjson",
            "behavior_catalog",
            "start_realtime_stream",
            "stop_realtime_stream",
            "get_realtime_status",
            "list_realtime_models",
            "list_realtime_logs",
            "git_status",
            "git_diff",
            "git_log",
            "github_pr_status",
            "github_pr_checks",
            "list_logs",
            "open_log_folder",
            "remove_log_folder",
            "list_log_files",
            "read_log_file",
            "search_logs",
            "check_stream_source",
            "list_pdfs",
            "clawhub_search_skills",
            "clawhub_install_skill",
            "set_chat_model",
            "rename_file",
            "list_citations",
            "verify_citations",
            "add_citation_raw",
            "save_citation",
            "generate_annolid_tutorial",
            "automation_schedule",
            "cron",
            "list_dir",
            "read_file",
            "exec_command",
            "annolid_run",
            "exec_start",
            "exec_process",
        )
    }
    assert len(gui_router._COMMAND_DISPATCH) == 69
    assert {
        "doctor_slash",
        "compact_slash",
        "diff_slash",
        "materialize_slash",
        "merge_slash",
        "snapshot_slash",
        "split_slash",
    }.issubset(gui_router._COMMAND_DISPATCH)
    assert asyncio.run(gui_router.execute_direct_gui_command({}, **kwargs)) == {
        "message": "",
        "payload": {},
    }
    assert (
        asyncio.run(
            gui_router.execute_direct_gui_command(
                {"name": "nonexistent_cmd", "args": {}}, **kwargs
            )
        )
        == ""
    )


def test_labelme_collection_and_stats_support_ndjson_with_disk_precedence(
    tmp_path: Path,
) -> None:
    from annolid.datasets.label_index_stats import build_stats_from_label_index
    from annolid.datasets.labelme_collection import (
        collect_labelme_pair,
        index_labelme_dataset,
        iter_labelme_json_files,
    )

    clip_dir = tmp_path / "clip_ndjson"
    clip_dir.mkdir()
    img0 = clip_dir / "clip_ndjson_000000000.png"
    img1 = clip_dir / "clip_ndjson_000000001.png"
    img0.write_bytes(b"PNG0")
    img1.write_bytes(b"PNG1")

    # Disk seed for frame 0 takes precedence over stale NDJSON frame 0.
    disk_frame0 = {
        "version": "5.0.0",
        "flags": {"annotator": "alice"},
        "shapes": [
            {
                "label": "seed_mouse",
                "shape_type": "polygon",
                "points": [[1, 1], [5, 1], [5, 5]],
                "flags": {},
            }
        ],
        "imagePath": img0.name,
        "imageHeight": 16,
        "imageWidth": 16,
    }
    (clip_dir / "clip_ndjson_000000000.json").write_text(
        json.dumps(disk_frame0), encoding="utf-8"
    )

    store = AnnotationStore(clip_dir / f"clip_ndjson{AnnotationStore.STORE_SUFFIX}")
    store.put_frame(
        0,
        {
            "version": "5.0.0",
            "flags": {"annotator": "stale"},
            "shapes": [
                {
                    "label": "stale_mouse",
                    "shape_type": "polygon",
                    "points": [[2, 2], [6, 2], [6, 6]],
                    "flags": {},
                }
            ],
            "imagePath": img0.name,
            "imageHeight": 16,
            "imageWidth": 16,
        },
    )
    store.put_frame(
        1,
        {
            "version": "5.0.0",
            "flags": {"annotator": "bob"},
            "shapes": [
                {
                    "label": "ndjson_mouse",
                    "shape_type": "polygon",
                    "points": [[3, 3], [8, 3], [8, 8]],
                    "flags": {},
                }
            ],
            "imagePath": img1.name,
            "imageHeight": 16,
            "imageWidth": 16,
        },
    )

    discovered = sorted(p.name for p in iter_labelme_json_files(clip_dir))
    assert discovered == [
        "clip_ndjson_000000000.json",
        "clip_ndjson_000000001.json",
    ]

    index_file = tmp_path / "logs" / "annolid_dataset.jsonl"
    summary = index_labelme_dataset([clip_dir], index_file=index_file, dedupe=True)
    assert summary["appended"] == 2
    assert summary["skipped"] == 0

    stats = build_stats_from_label_index(index_file=index_file, project_root=tmp_path)
    assert stats["total_annotation_files"] == 2
    assert stats["labeled_files"] == 2
    assert stats["total_shapes"] == 2
    labels = {name for name, _ in stats["top_labels"]}
    assert labels == {"seed_mouse", "ndjson_mouse"}
    annotators = {name for name, _ in stats["annotator_file_counts"]}
    assert annotators == {"alice", "bob"}

    # Collecting an NDJSON-only virtual frame materializes dest_json cleanly.
    dest_root = tmp_path / "collected"
    pair = collect_labelme_pair(
        clip_dir / "clip_ndjson_000000001.json",
        dest_root,
        mode="copy",
    )
    assert pair is not None
    assert pair.dest_json.is_file()
    materialized = json.loads(pair.dest_json.read_text(encoding="utf-8"))
    assert materialized["shapes"][0]["label"] == "ndjson_mouse"


def test_skeletonization_updates_ndjson_store_frames_without_orphan_json(
    tmp_path: Path,
) -> None:
    from annolid.postprocessing import skeletonization as skel_mod

    clip_dir = tmp_path / "skel_clip"
    clip_dir.mkdir()
    store = AnnotationStore(clip_dir / f"skel_clip{AnnotationStore.STORE_SUFFIX}")
    store.put_frame(
        1,
        {
            "version": "5.0.0",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse",
                    "shape_type": "polygon",
                    "points": [
                        [10.0, 20.0],
                        [50.0, 20.0],
                        [50.0, 35.0],
                        [10.0, 35.0],
                    ],
                    "flags": {},
                }
            ],
            "imagePath": "skel_clip_000000001.png",
            "imageHeight": 64,
            "imageWidth": 64,
        },
    )

    result = skel_mod.main(str(clip_dir), ["mouse"])
    assert result["processed_files"] == 1
    assert result["points_written"] > 0
    # Must update AnnotationStore rather than leaving an orphaned standalone JSON file.
    assert not (clip_dir / "skel_clip_000000001.json").exists()
    updated = store.get_frame(1)
    assert updated is not None
    point_shapes = [
        s for s in updated.get("shapes", []) if s.get("shape_type") == "point"
    ]
    assert len(point_shapes) == result["points_written"]


def test_open_or_start_file_passes_explicit_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from annolid.utils import files as files_mod

    target = tmp_path / "sample.txt"
    target.write_text("hi", encoding="utf-8")
    recorded: list[tuple[tuple, dict]] = []

    def _fake_run(cmd, **kwargs):
        recorded.append((tuple(cmd), dict(kwargs)))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(files_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(files_mod.subprocess, "run", _fake_run)

    files_mod.open_or_start_file(target, timeout=7.5)
    assert len(recorded) == 1
    cmd, kwargs = recorded[0]
    assert cmd[0] == "open"
    assert cmd[1] == str(target.resolve())
    assert kwargs["timeout"] == 7.5
    assert kwargs["check"] is False


def test_iter_dual_source_frame_paths_and_records_precedence(tmp_path: Path) -> None:
    from annolid.infrastructure import (
        iter_dual_source_frame_paths as infra_iter_paths,
        iter_dual_source_frame_records as infra_iter_records,
    )
    from annolid.utils.annotation_store import (
        iter_dual_source_frame_paths,
        iter_dual_source_frame_records,
    )

    assert infra_iter_paths is iter_dual_source_frame_paths
    assert infra_iter_records is iter_dual_source_frame_records

    clip = tmp_path / "demo_clip"
    clip.mkdir()
    disk0 = clip / "demo_clip_000000000.json"
    disk0.write_text(
        json.dumps(
            {"shapes": [{"label": "disk_seed"}], "imagePath": "demo_clip_000000000.png"}
        ),
        encoding="utf-8",
    )
    store = AnnotationStore(clip / f"demo_clip{AnnotationStore.STORE_SUFFIX}")
    store.put_frame(
        0,
        {"shapes": [{"label": "ndjson_stale"}], "imagePath": "demo_clip_000000000.png"},
    )
    store.put_frame(
        2,
        {
            "shapes": [{"label": "ndjson_frame2"}],
            "imagePath": "demo_clip_000000002.png",
        },
    )

    paths = list(iter_dual_source_frame_paths(clip, recursive=True))
    assert [p.name for p in paths] == [
        "demo_clip_000000000.json",
        "demo_clip_000000002.json",
    ]

    records = list(iter_dual_source_frame_records(clip, recursive=True))
    assert len(records) == 2
    assert records[0][0].name == "demo_clip_000000000.json"
    assert records[0][1] == 0
    assert records[0][2]["shapes"][0]["label"] == "disk_seed"
    assert records[1][0].name == "demo_clip_000000002.json"
    assert records[1][1] == 2
    assert records[1][2]["shapes"][0]["label"] == "ndjson_frame2"


def test_legacy_annotation_scripts_atomic_and_deterministic(tmp_path: Path) -> None:
    from annolid.annotation.fix_shapes import fix_image_path
    from annolid.annotation.mot2coco import mot_to_coco
    from annolid.annotation.qvheighlights import write_jsonl_file

    # fix_shapes rewrites imagePath to basename atomically
    anno_dir = tmp_path / "annos"
    anno_dir.mkdir()
    js = anno_dir / "frame_0001.json"
    js.write_text(
        json.dumps({"imagePath": "/old/machine/frame_0001.png", "shapes": []}),
        encoding="utf-8",
    )
    updated = fix_image_path(anno_dir)
    assert updated == 1
    assert json.loads(js.read_text(encoding="utf-8"))["imagePath"] == "frame_0001.png"
    assert [p for p in anno_dir.iterdir() if ".tmp" in p.name] == []

    # qvheighlights writes UTF-8 JSONL atomically
    jsonl_out = tmp_path / "highlights.jsonl"
    write_jsonl_file(
        [{"qid": 1, "query": "café"}, {"qid": 2, "query": "run"}], jsonl_out
    )
    parsed_lines = [
        json.loads(line) for line in jsonl_out.read_text(encoding="utf-8").splitlines()
    ]
    assert [item["qid"] for item in parsed_lines] == [1, 2]
    assert parsed_lines[0]["query"] == "café"

    # mot2coco produces deterministic sorted image IDs across repeated calls
    mot_file = tmp_path / "gt.txt"
    mot_file.write_text(
        "frame,id,x,y,w,h\n000010,1,1,2,3,4\n000002,2,5,6,7,8\n000010,2,9,10,11,12\n",
        encoding="utf-8",
    )
    coco = mot_to_coco(str(mot_file), str(tmp_path))
    assert [img["file_name"] for img in coco["images"]] == ["000002", "000010"]
    assert [img["id"] for img in coco["images"]] == [1, 2]
    assert [ann["image_id"] for ann in coco["annotations"]] == [2, 1, 2]


def test_behavior_labeling_service_helpers(tmp_path: Path) -> None:
    from annolid.services.behavior_labeling import (
        build_behavior_label_action_payload,
        build_uniform_intervals,
        filter_resumed_intervals,
        is_placeholder_behavior_label,
        normalize_committed_behavior_prediction,
        save_behavior_segment_labeling_log,
        save_behavior_timestamps_csv,
        select_label_by_motion_affinity,
    )

    assert is_placeholder_behavior_label("behavior_1") is True
    assert is_placeholder_behavior_label("grooming") is False

    intervals = build_uniform_intervals(total_frames=65, segment_frames=30)
    assert intervals == [
        {"start_frame": 0, "end_frame": 29, "subject": None, "seed_behavior": None},
        {"start_frame": 30, "end_frame": 59, "subject": None, "seed_behavior": None},
        {"start_frame": 60, "end_frame": 64, "subject": None, "seed_behavior": None},
    ]

    remaining, resumed_preds, resumed_skipped = filter_resumed_intervals(
        intervals,
        resumed_predictions=[
            {"start_frame": 0, "end_frame": 29, "label": "walking", "subject": "Agent"}
        ],
        resumed_skipped_predictions=[
            {
                "start_frame": 30,
                "end_frame": 59,
                "label": "no_behavior",
                "subject": "Agent",
            }
        ],
        default_subject="Agent",
    )
    assert remaining == [
        {"start_frame": 60, "end_frame": 64, "subject": None, "seed_behavior": None}
    ]
    assert len(resumed_preds) == 1
    assert len(resumed_skipped) == 1

    assert (
        select_label_by_motion_affinity(
            labels=["resting", "running"], motion_score=12.0
        )
        == "running"
    )
    assert (
        select_label_by_motion_affinity(labels=["resting", "running"], motion_score=0.5)
        == "resting"
    )

    norm = normalize_committed_behavior_prediction(
        {
            "start_frame": 10,
            "end_frame": 25,
            "label": "grooming",
            "confidence": 0.92,
            "description": "Mouse grooms face.",
        },
        resolved_subject="resident",
    )
    assert norm["subject"] == "resident"
    assert norm["classification"] == "grooming"

    class _FakeBehaviorController:
        def export_rows(self, *, timestamp_fallback):
            _ = timestamp_fallback
            return [[0.333, 0.333, "resident", "grooming", "start"]]

    video = tmp_path / "trial.mp4"
    csv_res = save_behavior_timestamps_csv(
        str(video),
        _FakeBehaviorController(),
        timestamp_estimator=lambda frame: float(frame) / 30.0,
    )
    assert csv_res["ok"] is True
    assert Path(csv_res["path"]).is_file()

    log_res = save_behavior_segment_labeling_log(
        str(video),
        mode="uniform",
        labels_used=["grooming"],
        segment_frames=30,
        segment_seconds=1.0,
        sample_frames_per_segment=4,
        evaluated_segments=3,
        skipped_segments=0,
        predictions=[norm],
        skipped_predictions=[],
    )
    assert log_res["ok"] is True
    assert Path(log_res["path"]).is_file()

    payload = build_behavior_label_action_payload(
        {
            "mode": "uniform",
            "evaluated_segments": 3,
            "predictions": [norm],
            "skipped_segments": 1,
            "resumed_segments": 1,
            "segment_frames": 30,
            "segment_seconds": 1.0,
            "sample_frames_per_segment": 4,
            "labels": ["grooming"],
        },
        queued=False,
        in_progress=False,
        timestamp_result=csv_res,
        behavior_log_result=log_res,
    )
    assert payload["ok"] is True
    assert payload["labeled_segments"] == 1
    assert payload["remaining_segments"] == 2


def test_body_parts_pipeline_pure_helpers() -> None:
    from annolid.segmentation.body_parts_pipeline import (
        plan_bidirectional_sweeps,
        preserve_and_merge_existing_shapes,
        strip_atlas_keypoints_from_payload,
    )

    payload = {
        "shapes": [
            {
                "label": "mouse",
                "shape_type": "polygon",
                "points": [[0, 0], [5, 0], [5, 5]],
            },
            {
                "label": "nose",
                "shape_type": "point",
                "points": [[2, 2]],
                "description": "Mouse3DAtlasKeypoint",
            },
        ]
    }
    stripped = strip_atlas_keypoints_from_payload(payload)
    assert [s["label"] for s in stripped["shapes"]] == ["mouse"]
    # Original payload must remain unmutated
    assert len(payload["shapes"]) == 2

    sweeps = plan_bidirectional_sweeps(
        [0, 1, 2, 3, 4], seed_snapshots={2: {}}, polarity_anchor_frame=None
    )
    assert sweeps == [(2, [2, 3, 4]), (2, [1, 0])]

    kept = preserve_and_merge_existing_shapes(
        payload["shapes"],
        has_png=False,
        emit_estimated_keypoints=True,
        s_parts={},
        p_gids={},
        split_sources_set=set(),
        rec_parents_list=[],
        resolved_polys={},
        resolved_gids={},
    )
    assert [s["label"] for s in kept] == ["mouse"]


def test_dual_source_iterators_handle_single_file_exclude_and_mixed_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.utils import annotation_store as store_mod

    clip = tmp_path / "edge_clip"
    clip.mkdir()
    single_json = clip / "edge_clip_000000000.json"
    single_json.write_text(
        json.dumps(
            {"shapes": [{"label": "a"}], "imagePath": "edge_clip_000000000.png"}
        ),
        encoding="utf-8",
    )

    # Single-file symmetry for iter_dual_source_frame_records
    single_recs = list(store_mod.iter_dual_source_frame_records(single_json))
    assert len(single_recs) == 1
    assert single_recs[0][0] == single_json
    assert single_recs[0][1] == 0
    assert single_recs[0][2]["shapes"][0]["label"] == "a"

    # Mixed legacy/string + int keys in AnnotationStore.iter_records() must not crash
    # and exclude_json must apply to virtual NDJSON paths too.
    store_file = clip / f"edge_clip{AnnotationStore.STORE_SUFFIX}"
    store_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        AnnotationStore,
        "iter_records",
        lambda self: {
            "legacy_frameless": {"shapes": [{"label": "ignored"}]},
            2: {
                "shapes": [{"label": "keep_me"}],
                "imagePath": "edge_clip_000000002.png",
            },
            5: {
                "shapes": [{"label": "skip_me"}],
                "imagePath": "edge_clip_000000005.png",
            },
        },
    )

    exclude_frame5 = lambda p: p.name.endswith("000000005.json")  # noqa: E731
    paths = list(
        store_mod.iter_dual_source_frame_paths(
            clip, recursive=False, exclude_json=exclude_frame5
        )
    )
    assert [p.name for p in paths] == [
        "edge_clip_000000000.json",
        "edge_clip_000000002.json",
    ]
    records = list(
        store_mod.iter_dual_source_frame_records(
            clip, recursive=False, exclude_json=exclude_frame5
        )
    )
    assert [rec[0].name for rec in records] == [
        "edge_clip_000000000.json",
        "edge_clip_000000002.json",
    ]


def test_polygon_dataset_ignores_non_labelme_metadata_json(tmp_path: Path) -> None:
    seq_dir = tmp_path / "seq_meta"
    seq_dir.mkdir()
    (seq_dir / "dataset_summary.json").write_text(
        json.dumps({"total_frames": 10, "status": "ok"}), encoding="utf-8"
    )
    (seq_dir / "seq_meta_000000000.json").write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "shapes": [
                    {
                        "label": "mouse_a",
                        "shape_type": "polygon",
                        "points": [[1, 1], [10, 1], [10, 10], [1, 10]],
                    }
                ],
                "imagePath": "seq_meta_000000000.png",
            }
        ),
        encoding="utf-8",
    )
    result = process_sequence(seq_dir, num_points=4)
    assert len(result["keypoints"]) == 1


def test_legacy_scripts_handle_empty_and_malformed_inputs(tmp_path: Path) -> None:
    from annolid.annotation.mot2coco import mot_to_coco
    from annolid.annotation.qvheighlights import convert_csv_to_json

    # Empty CSV and orphan event_end rows in qvheighlights
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    empty_out = tmp_path / "empty.jsonl"
    assert convert_csv_to_json(str(empty_csv), output_file_path=str(empty_out)) == []
    assert empty_out.read_text(encoding="utf-8") == ""

    orphan_csv = tmp_path / "orphan.csv"
    orphan_csv.write_text(
        "timestamp,frame\n00:00:01, (1, 'event_end')\n\n",
        encoding="utf-8",
    )
    orphan_out = tmp_path / "orphan.jsonl"
    assert convert_csv_to_json(str(orphan_csv), output_file_path=str(orphan_out)) == []

    # Empty and short lines in mot2coco
    mot_file = tmp_path / "malformed.txt"
    mot_file.write_text(
        "frame,id,x,y,w,h\nbad_line\n000001,1,2,3\n000002,1,1,2,3,4\n",
        encoding="utf-8",
    )
    coco = mot_to_coco(str(mot_file), str(tmp_path))
    assert [img["file_name"] for img in coco["images"]] == ["000002"]
    assert len(coco["annotations"]) == 1


def test_new_helper_modules_have_sorted_all_and_lean_imports() -> None:
    import ast

    from annolid.segmentation import body_parts_pipeline
    from annolid.services import behavior_labeling, frame_selection_scoring

    for mod in (behavior_labeling, frame_selection_scoring, body_parts_pipeline):
        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        all_names = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        all_names = [elt.value for elt in node.value.elts]
        assert all_names is not None and all_names == sorted(all_names)
        assert list(mod.__all__) == all_names
        for sym in all_names:
            assert hasattr(mod, sym)


def test_direct_command_router_typed_contract_and_legacy_compat() -> None:
    import asyncio

    from annolid.core.agent.gui_backend import (
        DirectCommandHandlers,
        DirectCommandResult,
        dispatch_direct_gui_command,
        execute_direct_gui_command,
    )
    from annolid.services import chat_widget_bridge

    assert chat_widget_bridge.DirectCommandHandlers is DirectCommandHandlers
    assert chat_widget_bridge.DirectCommandResult is DirectCommandResult

    # Result normalization covers DirectCommandResult, dict, and plain string returns.
    res_obj = DirectCommandResult(message="done", payload={"frame": 42})
    assert DirectCommandResult.from_raw(res_obj) is res_obj
    assert res_obj.to_dict() == {"message": "done", "payload": {"frame": 42}}
    assert DirectCommandResult.from_raw({"message": "ok", "payload": {"a": 1}}) == (
        DirectCommandResult(message="ok", payload={"a": 1})
    )
    assert DirectCommandResult.from_raw("plain text") == DirectCommandResult(
        message="plain text", payload={}
    )

    seen: list[int] = []

    def _set_frame(frame: int) -> dict[str, object]:
        seen.append(int(frame))
        return {"ok": True, "frame_index": int(frame)}

    handlers = DirectCommandHandlers(set_frame=_set_frame)
    assert handlers["set_frame"] is not None
    assert "open_video" in handlers.as_mapping()

    dispatched = asyncio.run(
        dispatch_direct_gui_command(
            {"name": "set_frame", "args": {"frame_index": 12}},
            handlers,
        )
    )
    assert isinstance(dispatched, DirectCommandResult)
    assert seen == [12]
    assert "12" in dispatched.message

    bridge_dispatched = asyncio.run(
        chat_widget_bridge.dispatch_chat_direct_gui_command(
            prompt="go to frame 19",
            parse_direct_gui_command=lambda _p: {
                "name": "set_frame",
                "args": {"frame_index": 19},
            },
            handlers=handlers,
        )
    )
    assert isinstance(bridge_dispatched, DirectCommandResult)
    assert seen == [12, 19]
    assert "19" in bridge_dispatched.message

    # Legacy execute_direct_gui_command merges additive handlers with kwargs override.
    override_seen: list[int] = []

    def _override_set_frame(frame: int) -> dict[str, object]:
        override_seen.append(int(frame))
        return {"ok": True, "frame_index": int(frame)}

    raw_reply = asyncio.run(
        execute_direct_gui_command(
            {"name": "set_frame", "args": {"frame_index": 7}},
            handlers=handlers,
            set_frame=_override_set_frame,
        )
    )
    assert override_seen == [7]
    assert "7" in str(raw_reply)


def test_services_chat_subpackage_and_large_image_deprecation() -> None:
    import ast

    import annolid.large_image as large_image_shim
    from annolid.services import (
        chat as chat_pkg,
        chat_arxiv,
        chat_bus,
        chat_citations,
        chat_controls,
        chat_filesystem,
        chat_realtime,
        chat_shape_files,
        chat_shapes,
        chat_tracking_correction,
    )
    from annolid.services.chat import tools as chat_tools

    # tools.__all__ must be a sorted literal list matching exported symbols.
    tools_path = Path(chat_tools.__file__)
    tree = ast.parse(tools_path.read_text(encoding="utf-8"), filename=str(tools_path))
    literal_all = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    literal_all = [elt.value for elt in node.value.elts]
    assert literal_all is not None and literal_all == sorted(literal_all)
    assert list(chat_tools.__all__) == literal_all

    # Legacy thin shims preserve exact object identity with annolid.services.chat.tools.
    assert chat_filesystem.rename_file_tool is chat_tools.rename_file_tool
    assert chat_shapes.list_shapes_tool is chat_tools.list_shapes_tool
    assert (
        chat_shape_files.list_shapes_in_annotation_tool
        is chat_tools.list_shapes_in_annotation_tool
    )
    assert chat_arxiv.arxiv_search_tool is chat_tools.arxiv_search_tool
    assert chat_bus.MessageBus is chat_tools.MessageBus
    assert (
        chat_tracking_correction.correct_chat_tracking_ndjson_tool
        is chat_tools.correct_chat_tracking_ndjson_tool
    )
    assert (
        chat_controls.select_annotation_model_tool
        is chat_tools.select_annotation_model_tool
    )
    assert chat_citations.list_citations_tool is chat_tools.list_citations_tool
    assert (
        chat_realtime.start_realtime_stream_tool
        is chat_tools.start_realtime_stream_tool
    )

    # Lazy package namespace exposes both consolidated tools and sibling facades,
    # caching resolved submodules in module globals.
    assert chat_pkg.tools is chat_tools
    assert chat_pkg.filesystem is chat_filesystem
    assert chat_pkg.__dict__["tools"] is chat_tools
    assert chat_pkg.__dict__["filesystem"] is chat_filesystem

    # Top-level annolid.services exposes typed direct-command exports lazily.
    import annolid.services as services_pkg
    from annolid.services import chat_widget_bridge

    assert (
        services_pkg.DirectCommandHandlers is chat_widget_bridge.DirectCommandHandlers
    )
    assert services_pkg.DirectCommandResult is chat_widget_bridge.DirectCommandResult
    assert (
        services_pkg.dispatch_chat_direct_gui_command
        is chat_widget_bridge.dispatch_chat_direct_gui_command
    )

    # Deprecated large_image shim documents deprecation while preserving exports.
    assert "Deprecated" in (large_image_shim.__doc__ or "")
    assert hasattr(large_image_shim, "LargeImageDocument")


def test_gui_widget_mixins_avoid_sys_modules_backpatching(tmp_path: Path) -> None:
    cleaned_modules = [
        "annolid/gui/widgets/caption_ai_tasks_mixin.py",
        "annolid/gui/widgets/caption_chat_mixin.py",
        "annolid/gui/widgets/caption_voice_tts_mixin.py",
        "annolid/gui/widgets/ai_chat_streaming_mixin.py",
        "annolid/gui/widgets/ai_chat_viewer_mixin.py",
        "annolid/gui/widgets/ai_chat_behavior_mixin.py",
        "annolid/gui/widgets/ai_chat_composer_mixin.py",
        "annolid/gui/widgets/ai_chat_backend_pdf_mixin.py",
        "annolid/gui/widgets/ai_chat_backend_video_mixin.py",
        "annolid/gui/widgets/ai_chat_providers.py",
        "annolid/gui/widgets/ai_chat_tool_runner.py",
        "annolid/gui/widgets/analysis_studio_runners.py",
        "annolid/gui/widgets/canvas_ai_prompts.py",
        "annolid/gui/widgets/canvas_interaction.py",
        "annolid/gui/widgets/training_dashboard_charts.py",
        "annolid/gui/window_state_mixin.py",
        "annolid/gui/mixins/annotation_brain3d_mixin.py",
    ]
    repo_root = Path(__file__).resolve().parents[1]
    for rel_path in cleaned_modules:
        text = (repo_root / rel_path).read_text(encoding="utf-8")
        assert 'sys.modules.get("annolid.' not in text, (
            f"Unexpected sys.modules back-patching in {rel_path}"
        )

    # BehaviorNarrativeTask supports explicit describe_fn DI cleanly.
    from annolid.gui.widgets.behavior_describe_tasks import BehaviorNarrativeTask

    img = tmp_path / "frame.png"
    img.write_bytes(b"fake-png")
    captured: list[str] = []

    def _fake_describe(**kwargs):
        captured.append(str(kwargs.get("prompt") or ""))
        return "explicit di description"

    task = BehaviorNarrativeTask(
        image_paths=[str(img)],
        widget=None,
        prompt="Describe posture",
        model="demo-vlm",
        provider="openai",
        describe_fn=_fake_describe,
    )
    task.run()
    assert captured == ["Describe posture"]


def test_tracking_segment_and_model_identity_controllers(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from annolid.gui.controllers import (
        ModelIdentityController,
        TrackingSegmentController,
    )
    from annolid.gui.mixins.model_identity_mixin import ModelIdentityMixin
    from annolid.gui.mixins.tracking_segment_mixin import TrackingSegmentMixin
    from annolid.jobs.tracking_jobs import TrackingSegment

    class _ToggleStub:
        def __init__(self) -> None:
            self.enabled: bool | None = None

        def setEnabled(self, value: bool) -> None:
            self.enabled = bool(value)

    video = tmp_path / "session.mp4"
    video.write_bytes(b"")
    received_segments: list[list[TrackingSegment]] = []

    class _TrackingHost(TrackingSegmentMixin):
        def __init__(self) -> None:
            self.video_file = str(video)
            self.fps = 25.0
            self.config = {"use_cpu_only": True}
            self._current_video_defined_segments = [
                TrackingSegment(
                    video_path=video,
                    fps=25.0,
                    annotated_frame=5,
                    segment_start_frame=0,
                    segment_end_frame=20,
                )
            ]
            self.caption_widget = SimpleNamespace(
                set_video_segments=lambda segs: received_segments.append(list(segs))
            )
            self.open_segment_editor_action = _ToggleStub()
            self.actions = SimpleNamespace(
                open=_ToggleStub(),
                openDir=_ToggleStub(),
                openVideo=_ToggleStub(),
            )
            self.video_manager_widget = SimpleNamespace(track_all_button=_ToggleStub())

    host = _TrackingHost()
    assert isinstance(host.tracking_segment_controller, TrackingSegmentController)
    host._save_segments_for_active_video()
    sidecar = TrackingSegmentController.sidecar_path_for(video)
    assert sidecar.is_file()

    host._current_video_defined_segments = []
    host._load_segments_for_active_video()
    assert len(host._current_video_defined_segments) == 1
    assert host._current_video_defined_segments[0].annotated_frame == 5
    assert len(received_segments) == 1 and len(received_segments[0]) == 1

    dev = host._get_tracking_device()
    assert str(dev) == "cpu"

    host.set_tracking_ui_state(True)
    assert host.open_segment_editor_action.enabled is False
    assert host.actions.open.enabled is False
    assert host.video_manager_widget.track_all_button.enabled is False
    host.set_tracking_ui_state(False)
    assert host.open_segment_editor_action.enabled is True
    assert host.actions.open.enabled is True
    assert host.video_manager_widget.track_all_button.enabled is True

    # ModelIdentityController & ModelIdentityMixin
    ckpt = tmp_path / "dino_best.pt"
    ckpt.write_bytes(b"ckpt")

    class _ModelHost(ModelIdentityMixin):
        def __init__(self) -> None:
            self.ai_model_manager = SimpleNamespace(
                get_current_model=lambda: SimpleNamespace(
                    identifier="yolo11n", weight_file="yolo11n.pt"
                ),
                get_current_weight=lambda: "yolo11n.pt",
            )
            self.settings = SimpleNamespace(value=lambda *_a, **_kw: "")

    model_host = _ModelHost()
    assert isinstance(model_host.model_identity_controller, ModelIdentityController)
    assert model_host._resolve_model_family() == "yolo"
    assert model_host._resolve_dino_kpseg_weight(str(ckpt)) == str(ckpt.resolve())

    direct_ctrl = ModelIdentityController(
        SimpleNamespace(settings=SimpleNamespace(value=lambda *_a, **_kw: "")),
        find_latest_checkpoint_fn=lambda **_kw: ckpt,
    )
    assert direct_ctrl.resolve_dino_kpseg_weight("") == str(ckpt)
    assert ModelIdentityController.is_model_family("yolo11n", "yolo11n.pt", "yolo")


def test_utils_files_cluster_folders_default_and_dataset_wizard_theme_base() -> None:
    import inspect

    from annolid.gui.widgets.dataset_wizard import (
        SelectFormatPage,
        _TonedLabelsWizardPage,
    )
    from annolid.utils.files import create_cluster_folders

    sig = inspect.signature(create_cluster_folders)
    assert sig.parameters["dest_dir"].default == "/data/video_embeddings"
    assert issubclass(SelectFormatPage, _TonedLabelsWizardPage)
    assert "changeEvent" not in SelectFormatPage.__dict__


def test_direct_command_handlers_mapping_protocol_and_extended_keys() -> None:
    import asyncio
    from collections.abc import Mapping

    from annolid.core.agent.gui_backend import (
        DirectCommandHandlers,
        execute_direct_gui_command as router_execute,
    )
    from annolid.core.agent.gui_backend.direct_commands import (
        execute_direct_gui_command as flow_execute,
    )

    seen: list[int] = []
    handlers = DirectCommandHandlers(
        set_frame=lambda frame: (
            seen.append(int(frame)) or {"ok": True, "frame_index": int(frame)}
        ),
        custom_extension=lambda: {"ok": True},
    )
    assert isinstance(handlers, Mapping)
    assert "set_frame" in handlers
    assert "custom_extension" in handlers
    assert len(handlers) >= 63
    assert dict(handlers)["set_frame"] is handlers["set_frame"]
    assert {**handlers}["custom_extension"] is handlers["custom_extension"]

    # Default router dispatch via direct_commands handles extended keys cleanly
    # without failing on unexpected keyword argument splatting.
    result = asyncio.run(
        flow_execute(
            prompt="go to frame 23",
            parse_direct_gui_command=lambda _p: {
                "name": "set_frame",
                "args": {"frame_index": 23},
            },
            route_direct_gui_command=router_execute,
            handlers=handlers,
        )
    )
    assert seen == [23]
    assert "23" in result["message"]


def test_controllers_handle_corrupt_sidecars_and_partial_hosts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging
    from types import SimpleNamespace

    from annolid.gui.controllers import (
        ModelIdentityController,
        TrackingSegmentController,
    )

    video = tmp_path / "corrupt.mp4"
    video.write_bytes(b"")
    sidecar = TrackingSegmentController.sidecar_path_for(video)

    # Non-list JSON sidecar and missing open_segment_editor_action must not crash.
    sidecar.write_text('{"unexpected": true}', encoding="utf-8")
    partial_window = SimpleNamespace(
        video_file=str(video),
        fps=30.0,
        _current_video_defined_segments=[],
        caption_widget=None,
    )
    seg_ctrl = TrackingSegmentController(partial_window)
    assert seg_ctrl.load_segments_for_active_video() == []
    seg_ctrl.set_tracking_ui_state(True)

    # Mixed list with non-dict entry skips bad entry and loads valid entry cleanly.
    sidecar.write_text(
        json.dumps(
            [
                "bad-entry",
                {
                    "annotated_frame": 3,
                    "segment_start_frame": 0,
                    "segment_end_frame": 10,
                },
            ]
        ),
        encoding="utf-8",
    )
    loaded = seg_ctrl.load_segments_for_active_video()
    assert len(loaded) == 1
    assert loaded[0].annotated_frame == 3

    # ModelIdentityController gracefully handles missing ai_model_manager and
    # logs settings lookup errors at DEBUG instead of swallowing silently.
    broken_settings = SimpleNamespace(
        value=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("settings boom"))
    )
    model_ctrl = ModelIdentityController(
        SimpleNamespace(settings=broken_settings),
        find_latest_checkpoint_fn=lambda **_kw: None,
    )
    assert model_ctrl.get_current_model_config() is None
    assert model_ctrl.get_current_model_weight_file() == ""
    annolid_logger = logging.getLogger("annolid")
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            assert model_ctrl.resolve_dino_kpseg_weight("") is None
    finally:
        annolid_logger.propagate = prev_propagate
    assert any("ai/dino_kpseg_last_best" in rec.message for rec in caplog.records)


def test_second_pass_controllers_depth_csv_and_time_budget() -> None:
    from types import SimpleNamespace

    from annolid.gui.controllers import (
        BehaviorTimeBudgetController,
        CsvConversionController,
        DepthSamProxyController,
    )
    from annolid.gui.controllers.behavior_time_budget_controller import (
        build_time_budget_json_payload,
    )
    from annolid.gui.mixins.behavior_time_budget_mixin import BehaviorTimeBudgetMixin
    from annolid.gui.mixins.csv_conversion_mixin import CsvConversionMixin
    from annolid.gui.mixins.depth_sam_proxy_mixin import DepthSamProxyMixin

    # DepthSamProxyController + lazy manager init + overlay toggle
    overlay_state = {"visible": False}

    class _FakeDepthManager:
        def is_overlay_visible(self) -> bool:
            return overlay_state["visible"]

        def set_overlay_visible(self, flag: bool) -> None:
            overlay_state["visible"] = bool(flag)

    class _DepthHost(DepthSamProxyMixin):
        def __init__(self) -> None:
            self.canvas = SimpleNamespace(
                selectedShapes=[SimpleNamespace(group_id=4, label="mouse_1")]
            )
            self.depth_manager = None

        def ensure_depth_manager(self) -> _FakeDepthManager:
            self.depth_manager = _FakeDepthManager()
            return self.depth_manager

    depth_host = _DepthHost()
    assert isinstance(depth_host.depth_sam_proxy_controller, DepthSamProxyController)
    assert depth_host._default_sam3_obj_id_from_selection() == 4
    depth_host.toggleDepthOverlayVisible()
    assert overlay_state["visible"] is True
    depth_host.toggleDepthOverlayVisible(False)
    assert overlay_state["visible"] is False

    # CsvConversionController stop clears queue & worker handles cleanly
    stopped = [False]

    class _CsvHost(CsvConversionMixin):
        def __init__(self) -> None:
            self._csv_conversion_queue = [("a", "b", True, False)]
            self.csv_worker = SimpleNamespace(
                request_stop=lambda: stopped.__setitem__(0, True)
            )
            self.csv_thread = None

    csv_host = _CsvHost()
    assert isinstance(csv_host.csv_conversion_controller, CsvConversionController)
    csv_host._stop_csv_worker()
    assert stopped[0] is True
    assert csv_host._csv_conversion_queue == []
    assert csv_host.csv_worker is None

    # BehaviorTimeBudgetController + pure JSON export payload builder
    class _BudgetHost(BehaviorTimeBudgetMixin):
        pass

    budget_host = _BudgetHost()
    assert isinstance(
        budget_host.behavior_time_budget_controller, BehaviorTimeBudgetController
    )
    fake_report = SimpleNamespace(
        summary=[
            SimpleNamespace(
                subject="mouse_1",
                behavior="grooming",
                occurrences=2,
                total_duration=4.5,
                mean_duration=2.25,
                std_duration=0.25,
                median_duration=2.25,
                min_duration=2.0,
                max_duration=2.5,
                rate_per_min=6.0,
                latency_to_first=1.0,
                inter_event_interval_mean=3.0,
                inter_event_interval_std=0.0,
                percent_of_session=22.5,
            )
        ],
        warnings=["demo warning"],
        cooccurrence_summary=[
            SimpleNamespace(
                behavior_a="grooming",
                behavior_b="rearing",
                overlap_bouts=1,
                overlap_duration=0.5,
                jaccard_index=0.1,
            )
        ],
    )
    payload = build_time_budget_json_payload(fake_report, video_file="/tmp/clip.mp4")
    assert payload["schema"] == "behavior_time_budget/v1"
    assert payload["video_file"] == "/tmp/clip.mp4"
    assert payload["rows"][0]["behavior"] == "grooming"
    assert payload["cooccurrences"][0]["jaccard_index"] == 0.1


def test_second_pass_module_splits_sorted_all_and_parity() -> None:
    import argparse
    import ast
    import importlib

    from annolid.core.agent.gui_backend import commands
    from annolid.engine.cli_commands import arg_helpers
    from annolid.utils import file_downloads, files, frame_files

    module_names = [
        "annolid.engine.cli_commands.arg_helpers",
        "annolid.utils.files",
        "annolid.utils.frame_files",
        "annolid.utils.file_downloads",
        "annolid.core.agent.gui_backend.commands_extractors",
        "annolid.core.agent.gui_backend.commands_system_parsers",
        "annolid.gui.widgets.ai_chat_behavior_helpers",
        "annolid.gui.controllers.depth_sam_proxy_controller",
        "annolid.gui.controllers.csv_conversion_controller",
        "annolid.gui.controllers.behavior_time_budget_controller",
    ]
    for mod_name in module_names:
        mod = importlib.import_module(mod_name)
        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        all_names = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        all_names = [elt.value for elt in node.value.elts]
        assert all_names is not None and all_names == sorted(all_names), mod_name
        assert list(mod.__all__) == all_names
        for sym in all_names:
            assert hasattr(mod, sym), f"{mod_name} missing {sym}"

    # Facade identity parity for annolid.utils.files re-exports
    assert files.find_most_recent_file is frame_files.find_most_recent_file
    assert (
        files.find_manual_labeled_json_files
        is frame_files.find_manual_labeled_json_files
    )
    assert files.clone_git_repository is file_downloads.clone_git_repository
    assert files.download_file is file_downloads.download_file

    # arg_helpers smoke test
    parser = argparse.ArgumentParser()
    arg_helpers.add_json_argument(parser)
    arg_helpers.add_fps_argument(parser, default=25.0)
    arg_helpers.add_frame_range_arguments(parser)
    arg_helpers.add_spatial_calibration_arguments(parser, include_timestamps=True)
    ns = parser.parse_args(
        ["--json", "--fps", "30", "--start-frame", "1", "--end-frame", "50"]
    )
    assert ns.json is True
    assert ns.fps == 30.0
    assert ns.start_frame == 1
    assert ns.end_frame == 50

    # commands.py routes both local media/citation and system parsers seamlessly
    assert commands.parse_direct_gui_command("go to frame 42") == {
        "name": "set_frame",
        "args": {"frame_index": 42},
    }
    assert commands.parse_direct_gui_command("git status") == {
        "name": "git_status",
        "args": {"short": True},
    }

    # Verify dino_kpseg/train_phases.py has a sorted literal __all__ via AST
    # (without eagerly importing torch).
    phases_path = (
        Path(__file__).resolve().parents[1]
        / "annolid"
        / "segmentation"
        / "dino_kpseg"
        / "train_phases.py"
    )
    phases_tree = ast.parse(
        phases_path.read_text(encoding="utf-8"), filename=str(phases_path)
    )
    phases_all = None
    for node in phases_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    phases_all = [elt.value for elt in node.value.elts]
    assert phases_all is not None and phases_all == sorted(phases_all)


def test_second_pass_controller_partial_host_guards_and_mro_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from qtpy import QtWidgets

    from annolid.gui.controllers import (
        BehaviorTimeBudgetController,
        CsvConversionController,
    )
    from annolid.gui.mixins.annotation_loading_mixin import AnnotationLoadingMixin
    from annolid.gui.widgets.ai_chat_backend import StreamingChatTask
    from annolid.gui.widgets.analysis_studio_dialog import AnalysisStudioWidget
    from annolid.gui.widgets.training_dashboard import TrainingDashboardWidget
    from annolid.gui.window_base import AnnolidWindowBase

    # CsvConversionController partial-host safety (missing statusBar / seekbar)
    csv_window = SimpleNamespace(
        csv_worker=None,
        csv_thread=None,
        _csv_conversion_queue=[],
    )
    csv_ctrl = CsvConversionController(csv_window)
    csv_ctrl._show_status_message("queued")
    csv_ctrl.cleanup_csv_worker()

    # BehaviorTimeBudgetController handles missing behavior_controller cleanly
    info_calls: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda _parent, _title, text: info_calls.append(str(text)),
    )
    budget_ctrl = BehaviorTimeBudgetController(SimpleNamespace())
    budget_ctrl.show_dialog()
    assert len(info_calls) == 1 and "No behavior events" in info_calls[0]

    # Host classes win MRO for collaborator hooks over mixin defaults
    assert (
        StreamingChatTask._resolve_backend_attr.__module__
        == "annolid.gui.widgets.ai_chat_backend"
    )
    assert (
        AnalysisStudioWidget._resolve_studio_symbol.__module__
        == "annolid.gui.widgets.analysis_studio_dialog"
    )
    assert (
        TrainingDashboardWidget._resolve_dashboard_symbol.__module__
        == "annolid.gui.widgets.training_dashboard"
    )
    assert (
        AnnolidWindowBase._resolve_is_large_tiff_path.__module__
        == "annolid.gui.window_base"
    )
    assert (
        AnnotationLoadingMixin._resolve_label_file_cls.__module__
        == "annolid.gui.mixins.annotation_loading_mixin"
    )


def test_zero_sys_modules_annolid_lookups_repo_wide() -> None:
    import re

    repo_root = Path(__file__).resolve().parents[1]
    pattern = re.compile(r"sys\.modules(?:\.get\(\s*|\[)\s*['\"]annolid\.")
    offenders: list[str] = []
    for py_path in sorted((repo_root / "annolid").rglob("*.py")):
        text = py_path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{py_path.relative_to(repo_root)}:{lineno}")
    assert offenders == [], f"Found remaining sys.modules annolid lookups: {offenders}"


def test_namespace_and_listener_registrations_replace_sys_modules_lookups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.behavior import cohort, stats
    from annolid.engine import cli as engine_cli
    from annolid.engine.cli_commands._common import resolve_cli_callable
    from annolid.engine.cli_commands.parser_builders import _make_handler_resolver
    from annolid.gui.widgets import (
        behavior_describe_tasks,
        behavior_describe_widget,
        pdf_viewer_impl,
        pdf_web_bridge,
    )
    from annolid.infrastructure import (
        capabilities,
        capabilities_installer,
        capabilities_wheelhouse,
    )
    from annolid.postprocessing import track_qc, track_qc_checks
    from annolid.tracking import dino_keypoint_processor

    # 1. stats -> cohort namespace registration
    fake_scipy = object()
    monkeypatch.setattr(cohort, "_scipy_stats", fake_scipy)
    assert stats._get_scipy_stats() is fake_scipy

    # 2. track_qc_checks -> track_qc namespace registration
    fake_poly = object()
    monkeypatch.setattr(track_qc, "_ShapelyPolygon", fake_poly)
    assert track_qc_checks._get_shapely_polygon() is fake_poly

    # 3. dino_keypoint_processor -> registered tracker namespace (without importing torch)
    prev_tracker_ns = dino_keypoint_processor._tracker_namespace
    fake_cv2_video = object()
    try:
        dino_keypoint_processor._register_tracker_namespace(
            {"CV2Video": fake_cv2_video}
        )
        assert (
            dino_keypoint_processor._resolve_runtime_symbol("CV2Video", lambda: None)
            is fake_cv2_video
        )
    finally:
        dino_keypoint_processor._register_tracker_namespace(prev_tracker_ns)

    # 4. behavior_describe_tasks -> behavior_describe_widget namespace registration
    fake_widget_video = object()
    monkeypatch.setattr(behavior_describe_widget, "CV2Video", fake_widget_video)
    assert behavior_describe_tasks._widget_module_attr("CV2Video", None) is (
        fake_widget_video
    )

    # 5. pdf_web_bridge -> pdf_viewer_impl listener sync
    sentinel_widgets = object()
    prev_bridge_widgets = pdf_web_bridge.QtWebEngineWidgets
    prev_impl_widgets = pdf_viewer_impl.QtWebEngineWidgets
    try:
        pdf_web_bridge.QtWebEngineWidgets = sentinel_widgets
        pdf_web_bridge._sync_compat_webengine_globals()
        assert pdf_viewer_impl.QtWebEngineWidgets is sentinel_widgets
    finally:
        pdf_web_bridge.QtWebEngineWidgets = prev_bridge_widgets
        pdf_web_bridge._sync_compat_webengine_globals()
        pdf_viewer_impl.QtWebEngineWidgets = prev_impl_widgets

    # 6. capabilities_installer & capabilities_wheelhouse -> capabilities namespace proxy
    fake_shutil = object()
    monkeypatch.setattr(capabilities, "shutil", fake_shutil)
    assert capabilities_installer._capabilities_module(load=False).shutil is fake_shutil
    assert (
        capabilities_wheelhouse._capabilities_module(load=False).shutil is fake_shutil
    )

    # 7. cli_commands -> lazy import of annolid.engine.cli honors monkeypatches
    fake_handler = lambda *_a, **_kw: 7  # noqa: E731
    monkeypatch.setattr(engine_cli, "_cmd_list_models", fake_handler)
    assert resolve_cli_callable(None, "_cmd_list_models", lambda: 0) is fake_handler
    assert _make_handler_resolver()("_cmd_list_models") is fake_handler


def test_third_pass_gui_controllers_exports_unbound_safety_and_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ast
    import importlib
    from types import SimpleNamespace

    from qtpy import QtWidgets

    from annolid.domain import default_behavior_spec
    from annolid.gui import controllers as gui_controllers
    from annolid.gui.mixins.color_timeline_mixin import ColorTimelineMixin
    from annolid.gui.mixins.prediction_execution_mixin import PredictionExecutionMixin
    from annolid.gui.mixins.project_workflow_mixin import ProjectWorkflowMixin
    from annolid.gui.mixins.schema_behavior_loader_mixin import (
        SchemaBehaviorLoaderMixin,
    )

    # Lazy controller index stays alphabetically sorted.
    assert list(gui_controllers.__all__) == sorted(gui_controllers.__all__)

    new_controller_specs = (
        ("BehaviorCatalogController", "behavior_catalog_controller"),
        ("ColorTimelineController", "color_timeline_controller"),
        ("PredictionProcessorController", "prediction_processor_controller"),
        ("SchemaBehaviorLoaderController", "schema_behavior_loader_controller"),
        ("TrainingWizardController", "training_wizard_controller"),
    )
    forbidden_eager = ("pandas", "matplotlib", "annolid.core.agent")
    for cls_name, mod_stem in new_controller_specs:
        cls_from_pkg = getattr(gui_controllers, cls_name)
        mod = importlib.import_module(f"annolid.gui.controllers.{mod_stem}")
        assert cls_from_pkg is getattr(mod, cls_name)

        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        literal_all = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        literal_all = [elt.value for elt in node.value.elts]
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_eager)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_eager)
        assert literal_all is not None and literal_all == sorted(literal_all), mod_stem
        assert list(mod.__all__) == literal_all

    # Unbound mixin calls on raw SimpleNamespace hosts work cleanly.
    schema_ns = SimpleNamespace(_df_deeplabcut=object())
    SchemaBehaviorLoaderMixin._clear_deeplabcut_table(schema_ns)
    assert schema_ns._df_deeplabcut is None

    color_ns = SimpleNamespace(_config={}, settings=None)
    assert ColorTimelineMixin._set_label_color_override(color_ns, "mouse", "#112233")
    assert ColorTimelineMixin._get_rgb_by_label(color_ns, "mouse") == (17, 34, 51)
    assert ColorTimelineMixin._reset_label_color_override(color_ns, "mouse")

    schema_path = tmp_path / "project.annolid.json"
    catalog_ns = SimpleNamespace(
        project_schema=default_behavior_spec(),
        project_schema_path=schema_path,
    )
    created = ProjectWorkflowMixin.create_behavior_catalog_item(
        catalog_ns, code="sniff", name="Sniffing", save=True
    )
    assert created["ok"] is True and created["saved"] is True
    assert schema_path.is_file()
    updated = ProjectWorkflowMixin.update_behavior_catalog_item(
        catalog_ns, code="sniff", updates={"name": "Active Sniffing"}, save=False
    )
    assert updated["ok"] is True
    assert updated["behavior"]["name"] == "Active Sniffing"
    deleted = ProjectWorkflowMixin.delete_behavior_catalog_item(
        catalog_ns, code="sniff", save=False
    )
    assert deleted["ok"] is True

    pred_ns = SimpleNamespace(
        _pose_schema=SimpleNamespace(
            keypoints=["left_ear", "right_ear"],
            symmetry_pairs=[("left_ear", "right_ear")],
            instances=["mouse_1"],
            instance_prefix=lambda inst: f"{inst}_",
        ),
        _pose_schema_path=str(tmp_path / "pose_schema.json"),
    )
    kp_names, kp_path = PredictionExecutionMixin._resolve_pose_schema_args(pred_ns)
    assert kp_names == ["left_ear", "right_ear"]
    assert kp_path == str(tmp_path / "pose_schema.json")

    tracker_cfg = SimpleNamespace(symmetry_pairs=(), normalize=lambda: None)
    PredictionExecutionMixin._apply_pose_schema_to_tracker_config(pred_ns, tracker_cfg)
    assert ("left_ear", "right_ear") in tracker_cfg.symmetry_pairs
    assert ("mouse_1_left_ear", "mouse_1_right_ear") in tracker_cfg.symmetry_pairs

    # TrainingWizardController partial-host guard (missing launcher & missing statusBar)
    warnings: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, _t, text: warnings.append(str(text)),
    )
    tw_ctrl = gui_controllers.TrainingWizardController(SimpleNamespace())
    assert tw_ctrl.start_rcnn_training_from_wizard("maskrcnn", {}) is False
    tw_ctrl_with_launcher = gui_controllers.TrainingWizardController(
        SimpleNamespace(_launch_rcnn_training=lambda **_kw: True)
    )
    assert (
        tw_ctrl_with_launcher.start_rcnn_training_from_wizard("maskrcnn", {}) is False
    )
    assert len(warnings) == 1 and "COCO dataset" in warnings[0]


def test_residual_risk_hardening_binding_listeners_proxies_and_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from qtpy import QtWidgets

    from annolid.domain import default_behavior_spec
    from annolid.gui.controllers._binding import resolve_window_controller
    from annolid.gui.mixins.behavior_time_budget_mixin import BehaviorTimeBudgetMixin
    from annolid.gui.mixins.csv_conversion_mixin import CsvConversionMixin
    from annolid.gui.mixins.depth_sam_proxy_mixin import DepthSamProxyMixin
    from annolid.gui.mixins.model_identity_mixin import ModelIdentityMixin
    from annolid.gui.mixins.project_workflow_mixin import ProjectWorkflowMixin
    from annolid.gui.mixins.tracking_segment_mixin import TrackingSegmentMixin
    from annolid.gui.widgets import pdf_web_bridge
    from annolid.infrastructure import (
        capabilities,
        capabilities_installer,
        capabilities_wheelhouse,
    )

    # 1. resolve_window_controller honors subclass property override, SimpleNamespace
    #    property override, and read-only __slots__ hosts without crashing.
    calls: list[str] = []
    override_sentinel = SimpleNamespace(show_dialog=lambda: calls.append("override"))

    class _OverridingHost(BehaviorTimeBudgetMixin):
        @property
        def behavior_time_budget_controller(self):
            return override_sentinel

    _OverridingHost().show_behavior_time_budget_dialog()
    assert calls == ["override"]

    injected_calls: list[str] = []
    ns_injected = SimpleNamespace(
        csv_conversion_controller=SimpleNamespace(
            cleanup_csv_worker=lambda: injected_calls.append("injected")
        )
    )
    CsvConversionMixin._cleanup_csv_worker(ns_injected)
    assert injected_calls == ["injected"]

    class _SlotsOnlyHost:
        __slots__ = ()

    transient = resolve_window_controller(
        _SlotsOnlyHost(),
        mixin_cls=BehaviorTimeBudgetMixin,
        prop_name="behavior_time_budget_controller",
        cache_attr="_behavior_time_budget_controller",
        factory=lambda host: ("transient", host),
    )
    assert transient[0] == "transient"

    # 2. All 5 earlier controller-backed mixins now handle unbound SimpleNamespace calls.
    info_msgs: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda _p, _t, text: info_msgs.append(str(text)),
    )
    BehaviorTimeBudgetMixin.show_behavior_time_budget_dialog(SimpleNamespace())
    assert len(info_msgs) == 1

    CsvConversionMixin._cleanup_csv_worker(
        SimpleNamespace(csv_worker=None, csv_thread=None, _csv_conversion_queue=[])
    )
    assert (
        DepthSamProxyMixin._default_sam3_obj_id_from_selection(SimpleNamespace()) == 1
    )
    assert ModelIdentityMixin._resolve_model_family(SimpleNamespace()) == ""
    TrackingSegmentMixin.set_tracking_ui_state(SimpleNamespace(), False)

    # 3. pdf_web_bridge keyed listener deduplicates on re-registration (e.g. reload).
    listener_hits: list[str] = []
    test_key = "test.reload.dedup"
    try:
        pdf_web_bridge._register_webengine_sync_listener(
            lambda *_a: listener_hits.append("first"),
            key=test_key,
        )
        pdf_web_bridge._register_webengine_sync_listener(
            lambda *_a: listener_hits.append("second"),
            key=test_key,
        )
        pdf_web_bridge._sync_compat_webengine_globals()
        assert listener_hits == ["second"]
    finally:
        pdf_web_bridge._WEBENGINE_SYNC_LISTENERS.pop(test_key, None)

    # 4. Capabilities _NamespaceProxy supports dir() and repr() like a module.
    _ = capabilities
    inst_proxy = capabilities_installer._capabilities_module(load=False)
    whl_proxy = capabilities_wheelhouse._capabilities_module(load=False)
    for proxy in (inst_proxy, whl_proxy):
        assert "check_capability" in dir(proxy)
        assert "annolid.infrastructure.capabilities" in repr(proxy)

    # 5. BehaviorCatalogController.delete_item updates pinned_flags even without loadFlags.
    partial_host = SimpleNamespace(
        project_schema=default_behavior_spec(),
        pinned_flags={"groom": False, "rear": False},
    )
    created = ProjectWorkflowMixin.create_behavior_catalog_item(
        partial_host, code="groom", name="Grooming", save=False
    )
    assert created["ok"] is True
    deleted = ProjectWorkflowMixin.delete_behavior_catalog_item(
        partial_host, code="groom", save=False
    )
    assert deleted["ok"] is True
    assert "groom" not in partial_host.pinned_flags
    assert "rear" in partial_host.pinned_flags


def test_fourth_pass_gui_controllers_exports_unbound_safety_and_behavior() -> None:
    import ast
    import importlib
    from types import SimpleNamespace

    from annolid.gui import controllers as gui_controllers
    from annolid.gui.mixins.persistence_lifecycle_mixin import PersistenceLifecycleMixin
    from annolid.gui.mixins.prediction_execution_mixin import PredictionExecutionMixin
    from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
    from annolid.gui.mixins.vector_overlay_mixin import VectorOverlayMixin

    assert list(gui_controllers.__all__) == sorted(gui_controllers.__all__)

    fourth_pass_specs = (
        ("PredictionPruningController", "prediction_pruning_controller"),
        ("PredictionRunController", "prediction_run_controller"),
        ("StudioDialogsController", "studio_dialogs_controller"),
        ("VectorOverlayDockController", "vector_overlay_dock_controller"),
    )
    forbidden_eager = ("pandas", "matplotlib", "annolid.core.agent")
    for cls_name, mod_stem in fourth_pass_specs:
        cls_from_pkg = getattr(gui_controllers, cls_name)
        mod = importlib.import_module(f"annolid.gui.controllers.{mod_stem}")
        assert cls_from_pkg is getattr(mod, cls_name)

        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        literal_all = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        literal_all = [elt.value for elt in node.value.elts]
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_eager)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_eager)
        assert literal_all is not None and literal_all == sorted(literal_all), mod_stem
        assert list(mod.__all__) == literal_all

    # Unbound SimpleNamespace hosts work cleanly on all 4 refactored mixins.
    assert (
        VectorOverlayMixin._overlay_id_for_pair_id(
            SimpleNamespace(otherData={}), "pair-1"
        )
        == ""
    )
    assert (
        VectorOverlayMixin._overlay_id_for_pair_id(
            SimpleNamespace(
                listVectorOverlays=lambda: [
                    {
                        "id": "ov-1",
                        "landmark_summary": {"explicit_pairs": [{"pair_id": "pair-1"}]},
                    }
                ]
            ),
            "pair-1",
        )
        == "ov-1"
    )
    VectorOverlayMixin._syncVectorOverlayActionState(SimpleNamespace())

    assert PersistenceLifecycleMixin._frame_in_prune_window(
        5, start_frame=3, end_frame=7, protected_frames={4}
    )
    assert not PersistenceLifecycleMixin._frame_in_prune_window(
        4, start_frame=3, end_frame=7, protected_frames={4}
    )
    PersistenceLifecycleMixin.deleteAllFuturePredictions(
        SimpleNamespace(video_loader=None, video_results_folder=None)
    )

    PredictionExecutionMixin.reset_predict_button(SimpleNamespace())

    jumped: list[int] = []
    ToolingDialogsMixin._on_identity_governor_jump_to_frame(
        SimpleNamespace(set_frame_number=lambda idx: jumped.append(idx)),
        42,
    )
    assert jumped == [42]


def test_option3_decomposed_services_and_cli_registrars() -> None:
    import argparse
    import ast

    from annolid.engine.cli_commands.parsers_agent_runtime import (
        register_agent_runtime_subparsers,
    )
    from annolid.engine.cli_commands.parsers_data_io import register_data_io_subparsers
    from annolid.services import fastpose_studio, fastpose_studio_reports
    from annolid.services.unified_reporting_html import _compose_html_report

    # 1. fastpose_studio_reports has sorted literal __all__, lean imports, and
    #    exact identity parity with fastpose_studio re-exports.
    rep_path = Path(fastpose_studio_reports.__file__)
    rep_tree = ast.parse(rep_path.read_text(encoding="utf-8"), filename=str(rep_path))
    literal_all = None
    forbidden_ml = ("torch", "pandas", "matplotlib", "scipy", "onnxruntime")
    for node in rep_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    literal_all = [elt.value for elt in node.value.elts]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_ml)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_ml)
    assert literal_all is not None and literal_all == sorted(literal_all)
    assert list(fastpose_studio_reports.__all__) == literal_all
    for symbol in literal_all:
        assert getattr(fastpose_studio, symbol) is getattr(
            fastpose_studio_reports, symbol
        )

    # 2. Decomposed unified HTML report renders all 9 sections and escapes HTML.
    html_doc = _compose_html_report(
        {
            "title": "Demo <Report>",
            "overall_status": "PASS",
            "status_reasons": ["All checks ok"],
            "source": {
                "input_path": "/tmp/demo",
                "total_frames": 100,
                "fps": 30.0,
                "px_per_cm": 10.0,
            },
            "provenance": {"annolid_version": "test"},
            "arrive_provenance": {
                "checklist": [{"item": "Species", "value": "Mus musculus"}],
                "methods_paragraph": "Tracked with <Annolid>.",
            },
            "sections": {
                "track_qc": {
                    "instances": [
                        {
                            "instance": "mouse_1",
                            "observed_frames": 100,
                            "missing_frames": 0,
                            "coverage_ratio": 1.0,
                            "duplicate_frames": 0,
                            "median_speed_px_per_frame": 1.5,
                            "max_speed_px_per_frame": 4.0,
                        }
                    ],
                    "error_count": 0,
                    "warning_count": 0,
                    "review_queue": [],
                },
                "kinematics": {
                    "instances": [
                        {
                            "instance": "mouse_1",
                            "total_distance_px": 125.0,
                            "total_distance_cm": 12.5,
                            "mean_speed_px_s": 10.0,
                            "mean_speed_cm_s": 1.0,
                        }
                    ],
                },
                "zone_analysis": {
                    "zone_labels": ["center"],
                    "summary_rows": [
                        {
                            "instance": "mouse_1",
                            "frame_count": 100,
                            "pct_time_in_zone__center": 30.0,
                            "entries__center": 2,
                            "time_in_zone_seconds__center": 3.0,
                        }
                    ],
                },
                "body_part_ethogram": {
                    "summary": {"nose_coverage_pct": 95.0},
                },
                "behavior_time_budget": {
                    "rows": [
                        {
                            "subject": "mouse_1",
                            "behavior": "sniff",
                            "occurrences": 2,
                            "total_duration": 4.0,
                            "mean_duration": 2.0,
                            "percent_of_session": 40.0,
                        }
                    ]
                },
                "behavior_qc": {"error_count": 0, "warning_count": 0, "issues": []},
                "tracking_stats": {
                    "rows": [
                        {
                            "video_id": "demo_vid",
                            "manual_frames": 5,
                            "manual_segments": 1,
                        }
                    ]
                },
                "social_hierarchy": {
                    "individuals": [
                        {
                            "rank": 1,
                            "subject": "mouse_1",
                            "elo_rating": 1050.0,
                            "norm_davids_score": 0.8,
                            "wins": 3,
                            "losses": 1,
                        }
                    ]
                },
                "usv_coupling": {
                    "rows": [
                        {
                            "behavior": "sniff",
                            "call_count": 3,
                            "call_rate_hz": 0.75,
                            "enrichment_ratio": 1.4,
                            "mean_peak_freq_khz": 62.5,
                        }
                    ]
                },
            },
        }
    )
    assert "Demo &lt;Report&gt;" in html_doc
    assert "Tracked with &lt;Annolid&gt;." in html_doc
    for expected_heading in (
        "1. Track Quality Control",
        "2. Calibrated Kinematics",
        "3. Spatial Zone",
        "4. Body-Part Ethogram Summary",
        "5. Behavior Time Budget",
        "6. Tracking Telemetry Overview",
        "Social Hierarchy",
        "USV–Behavior Coupling",
        "ARRIVE 2.0 Methods",
    ):
        assert expected_heading in html_doc

    # 3. Decomposed CLI subparser registrars register all expected commands.
    data_parser = argparse.ArgumentParser()
    data_sub = data_parser.add_subparsers(dest="command")
    register_data_io_subparsers(data_sub, resolve_handler=lambda name: lambda _a: name)
    expected_data_cmds = {
        "collect-labels",
        "index-to-yolo",
        "import-deeplabcut-training-data",
        "import-pose",
        "export-pose",
        "extract-frames",
        "extract-outliers",
        "dino-kpseg-embeddings",
        "dino-kpseg-audit",
        "dino-kpseg-split",
        "dino-kpseg-precompute",
    }
    assert expected_data_cmds.issubset(set(data_sub.choices.keys()))

    agent_parser = argparse.ArgumentParser()
    agent_sub = agent_parser.add_subparsers(dest="command")
    register_agent_runtime_subparsers(
        agent_sub, resolve_handler=lambda name: lambda _a: name
    )
    expected_agent_cmds = {
        "agent",
        "agent-behavior",
        "agent-onboard",
        "agent-status",
        "agent-capabilities",
        "agent-skill-pool",
        "agent-meta-learning-status",
        "agent-security-check",
        "agent-secrets-audit",
        "agent-box-auth-url",
        "agent-update",
        "agent-eval",
        "agent-cron-list",
        "agent-cron-run",
    }
    assert expected_agent_cmds.issubset(set(agent_sub.choices.keys()))


def test_ruff_guardrails_enforced_in_pyproject_toml() -> None:
    import tomllib

    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    )
    lint_cfg = pyproject["tool"]["ruff"]["lint"]
    selected = set(lint_cfg["select"])
    for rule in ("B002", "B012", "B025", "PIE794", "RUF019", "RUF024", "RUF033"):
        assert rule in selected

    test_ignores = set(lint_cfg["per-file-ignores"].get("tests/**", []))
    assert {"ASYNC110", "B023", "PLW1510"}.isdisjoint(test_ignores)


def test_safe_urlopen_bypasses_env_proxy_by_default_for_loopback_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.utils import safe_http

    seen_trust_env: list[tuple[str, bool]] = []

    class _FakeOpener:
        def __init__(self, trust_env: bool) -> None:
            self._trust_env = trust_env

        def open(self, req, timeout=None):  # noqa: ARG002
            seen_trust_env.append((req.full_url, self._trust_env))
            return "ok"

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setattr(
        safe_http,
        "_build_safe_opener",
        lambda **kwargs: _FakeOpener(bool(kwargs["trust_env"])),
    )

    for loopback_url in (
        "http://127.0.0.1:6006/data/plugins_listing",
        "http://localhost:6006/data/plugins_listing",
        "http://[::1]:6006/data/plugins_listing",
    ):
        assert (
            safe_http.safe_urlopen(
                loopback_url,
                allow_private=True,
                allow_redirects=False,
            )
            == "ok"
        )

    assert (
        safe_http.safe_urlopen(
            "http://10.0.0.5:8080/status",
            allow_private=True,
            allow_redirects=False,
        )
        == "ok"
    )
    assert (
        safe_http.safe_urlopen(
            "http://127.0.0.1:6006/explicit",
            allow_private=True,
            allow_redirects=False,
            trust_env=True,
        )
        == "ok"
    )

    assert seen_trust_env == [
        ("http://127.0.0.1:6006/data/plugins_listing", False),
        ("http://localhost:6006/data/plugins_listing", False),
        ("http://[::1]:6006/data/plugins_listing", False),
        ("http://10.0.0.5:8080/status", True),
        ("http://127.0.0.1:6006/explicit", True),
    ]


def test_fifth_pass_gui_controllers_exports_unbound_safety_and_behavior() -> None:
    import ast
    import importlib
    from types import SimpleNamespace

    from annolid.gui import controllers as gui_controllers
    from annolid.gui.controllers import (
        project_lifecycle_controller,
        video_background_workers_controller,
    )
    from annolid.gui.mixins import (
        project_workflow_mixin,
        video_workflow_mixin,
    )
    from annolid.gui.mixins.annotation_loading_mixin import AnnotationLoadingMixin
    from annolid.gui.mixins.project_workflow_mixin import ProjectWorkflowMixin
    from annolid.gui.mixins.shape_editing_mixin import ShapeEditingMixin
    from annolid.gui.mixins.video_workflow_mixin import VideoWorkflowMixin

    assert list(gui_controllers.__all__) == sorted(gui_controllers.__all__)

    fifth_pass_specs = (
        ("FrameAnnotationCacheController", "frame_annotation_cache_controller"),
        ("ProjectLifecycleController", "project_lifecycle_controller"),
        ("ShapeCreationController", "shape_creation_controller"),
        ("VideoBackgroundWorkersController", "video_background_workers_controller"),
    )
    forbidden_eager = ("pandas", "matplotlib", "annolid.core.agent")
    for cls_name, mod_stem in fifth_pass_specs:
        cls_from_pkg = getattr(gui_controllers, cls_name)
        mod = importlib.import_module(f"annolid.gui.controllers.{mod_stem}")
        assert cls_from_pkg is getattr(mod, cls_name)

        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        literal_all = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        literal_all = [elt.value for elt in node.value.elts]
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_eager)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_eager)
        assert literal_all is not None and literal_all == sorted(literal_all), mod_stem
        assert list(mod.__all__) == literal_all

    # Backwards-compatible worker/callback class re-exports stay identical.
    assert (
        project_workflow_mixin._ProjectExportWorker
        is project_lifecycle_controller._ProjectExportWorker
    )
    assert (
        project_workflow_mixin._ProjectExportBridge
        is project_lifecycle_controller._ProjectExportBridge
    )
    for worker_attr in (
        "_VideoOpenSidecarWorker",
        "_VideoOpenSidecarCallbacks",
        "_SeekProxyBuildWorker",
        "_SeekProxyBuildCallbacks",
    ):
        assert getattr(video_workflow_mixin, worker_attr) is getattr(
            video_background_workers_controller, worker_attr
        )

    # Unbound SimpleNamespace hosts work cleanly on all 4 refactored mixins.
    assert ShapeEditingMixin._shape_point_xy((3.0, 4.0)) == (3.0, 4.0)
    assert ShapeEditingMixin._point_in_polygon(
        5.0, 5.0, [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    )
    assert (
        ShapeEditingMixin._collect_preselected_polygons(SimpleNamespace(), None) == []
    )

    assert (
        AnnotationLoadingMixin._tracking_shape_cache_token(
            SimpleNamespace(video_file="demo.mp4")
        )
        == "video:demo.mp4"
    )
    cache_ns = SimpleNamespace(_frame_label_prefetch_active=True)
    AnnotationLoadingMixin._clear_frame_annotation_caches(cache_ns)
    assert cache_ns._frame_label_prefetch_active is False

    assert ProjectWorkflowMixin.get_recent_projects(SimpleNamespace()) == []
    ProjectWorkflowMixin.close_active_project(SimpleNamespace())

    video_ns = SimpleNamespace(_seek_proxy_token="tok", _seek_proxy_video_filename="a")
    VideoWorkflowMixin._handle_seek_proxy_progress(video_ns, 5, 10, "stale")
    VideoWorkflowMixin._cancel_seek_proxy_worker(video_ns)
    assert video_ns._seek_proxy_token == ""


def test_wave2_unified_markdown_behavior_parsers_and_benchmark_decomposition(
    tmp_path: Path,
) -> None:
    import argparse
    import ast
    import inspect

    from annolid.engine.cli_commands.parsers_behavior import (
        register_behavior_subparsers,
    )
    from annolid.segmentation import body_part_benchmark, body_part_benchmark_plots
    from annolid.services import unified_reporting, unified_reporting_markdown

    # 1. unified_reporting_markdown has sorted literal __all__, lean imports, and
    #    exact identity parity with unified_reporting re-exports.
    md_path = Path(unified_reporting_markdown.__file__)
    md_tree = ast.parse(md_path.read_text(encoding="utf-8"), filename=str(md_path))
    literal_all = None
    forbidden_ml = ("torch", "pandas", "matplotlib", "scipy", "onnxruntime")
    for node in md_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    literal_all = [elt.value for elt in node.value.elts]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_ml)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_ml)
    assert literal_all is not None and literal_all == sorted(literal_all)
    assert list(unified_reporting_markdown.__all__) == literal_all
    for symbol in literal_all:
        assert getattr(unified_reporting, symbol) is getattr(
            unified_reporting_markdown, symbol
        )

    payload = {
        "title": "Wave 2 Markdown Smoke",
        "overall_status": "PASS",
        "status_reasons": ["Clean"],
        "source": {
            "input_path": "/tmp/demo",
            "total_frames": 60,
            "fps": 30.0,
            "px_per_cm": 12.0,
        },
        "provenance": {"annolid_version": "test", "generated_at_utc": "2026-01-01"},
        "sections": {
            "track_qc": {
                "instances": [{"instance": "mouse_1", "coverage_ratio": 1.0}],
                "error_count": 0,
                "warning_count": 0,
            },
            "kinematics": {
                "instances": [{"instance": "mouse_1", "total_distance_cm": 5.0}]
            },
            "zone_analysis": {
                "zone_labels": ["center"],
                "summary_rows": [
                    {"instance": "mouse_1", "pct_time_in_zone__center": 50.0}
                ],
            },
            "body_part_ethogram": {"summary": {"nose": 0.9}},
            "behavior_time_budget": {
                "rows": [{"subject": "mouse_1", "behavior": "sniff", "occurrences": 3}]
            },
            "tracking_stats": {"videos_count": 1, "manual_frames": 2},
            "social_hierarchy": {
                "individuals": [{"rank": 1, "subject": "mouse_1", "elo_rating": 1000}]
            },
            "usv_coupling": {"rows": [{"behavior": "sniff", "call_count": 2}]},
        },
        "notes": ["Example note"],
    }
    payload["arrive_provenance"] = unified_reporting.build_arrive_provenance_card(
        payload
    )
    md_text = unified_reporting._compose_markdown_report(payload)
    for heading in (
        "# Wave 2 Markdown Smoke",
        "## 1. Track Quality Control",
        "## 2. Calibrated Kinematics",
        "## 3. Spatial Zone",
        "## 4. Body-Part Ethogram Summary",
        "## 5. Behavior Time Budget",
        "## 6. Tracking Telemetry Summary",
        "## Social Hierarchy & Dominance",
        "## USV–Behavior Coupling",
        "## ARRIVE 2.0 Methods & Reproducibility Card",
        "## Notes",
    ):
        assert heading in md_text

    # 2. Decomposed parsers_behavior still registers all behavior analytics commands.
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    register_behavior_subparsers(sub, resolve_handler=lambda name: lambda _a: name)
    for cmd in (
        "time-budget",
        "behavior-qc",
        "behavior-irr",
        "behavior-cohort",
        "behavior-search",
    ):
        assert cmd in sub.choices
        assert callable(sub.choices[cmd].get_default("_handler"))

    # 3. Decomposed benchmark & plot orchestrators stay concise and render Fig 0 cleanly.
    bench_lines = len(
        inspect.getsourcelines(body_part_benchmark.run_body_part_paper_benchmark)[0]
    )
    plot_lines = len(
        inspect.getsourcelines(body_part_benchmark_plots.generate_publication_figures)[
            0
        ]
    )
    assert bench_lines < 220, f"run_body_part_paper_benchmark grew to {bench_lines} LOC"
    assert plot_lines < 120, f"generate_publication_figures grew to {plot_lines} LOC"
    assert (
        body_part_benchmark_plots._short_pareto_label({"method_id": "ants_syn_plus"})
        == "ANTs SyN+ (0-shot)"
    )
    figs = body_part_benchmark_plots.generate_publication_figures({}, tmp_path)
    assert Path(figs["fig0_png"]).is_file()
    assert Path(figs["fig0_pdf"]).is_file()


def test_wave2_residual_risk_controller_fallbacks_and_benchmark_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ast
    import json
    from types import SimpleNamespace

    import numpy as np

    from annolid.gui.controllers.prediction_run_controller import (
        PredictionRunController,
    )
    from annolid.gui.controllers.project_lifecycle_controller import (
        ProjectLifecycleController,
    )
    from annolid.gui.controllers.shape_creation_controller import (
        ShapeCreationController,
    )
    from annolid.gui.controllers.vector_overlay_dock_controller import (
        VectorOverlayDockController,
    )
    from annolid.segmentation import body_part_benchmark
    from annolid.segmentation.body_part_benchmark_metrics import (
        BodyPartEvalSample,
        InstanceEvalRecord,
        MethodBenchmarkSummary,
    )

    # 1. All 8 extracted Wave 1 & Wave 2 controllers must never make unguarded
    #    direct `win.<delegated>` calls to methods owned by the same controller.
    repo_root = Path(__file__).resolve().parents[1]
    controller_pairs = (
        (
            "annolid/gui/mixins/vector_overlay_mixin.py",
            "annolid/gui/controllers/vector_overlay_dock_controller.py",
        ),
        (
            "annolid/gui/mixins/persistence_lifecycle_mixin.py",
            "annolid/gui/controllers/prediction_pruning_controller.py",
        ),
        (
            "annolid/gui/mixins/prediction_execution_mixin.py",
            "annolid/gui/controllers/prediction_run_controller.py",
        ),
        (
            "annolid/gui/mixins/tooling_dialogs_mixin.py",
            "annolid/gui/controllers/studio_dialogs_controller.py",
        ),
        (
            "annolid/gui/mixins/shape_editing_mixin.py",
            "annolid/gui/controllers/shape_creation_controller.py",
        ),
        (
            "annolid/gui/mixins/annotation_loading_mixin.py",
            "annolid/gui/controllers/frame_annotation_cache_controller.py",
        ),
        (
            "annolid/gui/mixins/project_workflow_mixin.py",
            "annolid/gui/controllers/project_lifecycle_controller.py",
        ),
        (
            "annolid/gui/mixins/video_workflow_mixin.py",
            "annolid/gui/controllers/video_background_workers_controller.py",
        ),
    )
    for mixin_rel, ctrl_rel in controller_pairs:
        m_tree = ast.parse((repo_root / mixin_rel).read_text(encoding="utf-8"))
        c_tree = ast.parse((repo_root / ctrl_rel).read_text(encoding="utf-8"))
        ctrl_stem = Path(ctrl_rel).stem
        delegated: set[str] = set()
        for node in ast.walk(m_tree):
            if isinstance(node, ast.FunctionDef):
                if f"_{ctrl_stem}_for(self)" in ast.unparse(node):
                    delegated.add(node.name)
        assert delegated, ctrl_stem
        unguarded: list[tuple[int, str]] = []
        for node in ast.walk(c_tree):
            if isinstance(node, ast.Attribute) and node.attr in delegated:
                if (isinstance(node.value, ast.Name) and node.value.id == "win") or (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "_window"
                ):
                    unguarded.append((node.lineno, node.attr))
        assert unguarded == [], (
            f"{ctrl_stem} has unguarded same-controller calls: {unguarded}"
        )

    # 2. VectorOverlayDockController: partial SimpleNamespace host + override precedence.
    bare_overlay_host = SimpleNamespace(otherData={})
    ov_ctrl = VectorOverlayDockController(bare_overlay_host)
    assert ov_ctrl.set_all_overlays_visible(False) == 0
    ov_ctrl.toggle_overlays_visible(False)
    ov_ctrl.refresh_dock()
    ov_ctrl.set_selected_landmark_pair(None)
    ov_ctrl.set_selected_landmark_pair("pair-missing")
    assert (
        ov_ctrl.selected_pair_from_shapes(
            [
                SimpleNamespace(
                    shape_type="point",
                    points=[(1.0, 2.0)],
                    other_data={"overlay_landmark_pair_id": "pair-missing"},
                )
            ]
        )
        is None
    )
    override_calls: list[bool] = []
    VectorOverlayDockController(
        SimpleNamespace(setAllVectorOverlaysVisible=override_calls.append)
    ).toggle_overlays_visible(True)
    assert override_calls == [True]

    # 3. ShapeCreationController: partial SimpleNamespace host exercises fallbacks.
    added_shapes: list[object] = []
    dirty_calls: list[bool] = []
    created_shape = SimpleNamespace(
        label="nose",
        shape_type="point",
        points=[SimpleNamespace(x=lambda: 5.0, y=lambda: 6.0)],
        flags={},
        other_data={},
        group_id=None,
        description="",
    )
    fake_canvas = SimpleNamespace(
        createMode="point",
        shapes=[created_shape],
        selectedShapes=[],
        shapesBackups=[],
        setLastLabel=lambda text, flags: [created_shape],
        undoLastLine=lambda: None,
    )
    bare_shape_host = SimpleNamespace(
        canvas=fake_canvas,
        labelList=SimpleNamespace(clearSelection=lambda: None),
        uniqLabelList=SimpleNamespace(
            selectedItems=lambda: [SimpleNamespace(data=lambda _role: "nose")]
        ),
        _config={"display_label_popup": False, "validate_label": None},
        validateLabel=lambda _text: True,
        addLabel=added_shapes.append,
        actions=SimpleNamespace(
            editMode=SimpleNamespace(setEnabled=lambda _v: None),
            undoLastPoint=SimpleNamespace(setEnabled=lambda _v: None),
            undo=SimpleNamespace(setEnabled=lambda _v: None),
        ),
        setDirty=lambda: dirty_calls.append(True),
    )
    shape_ctrl = ShapeCreationController(bare_shape_host)
    assert shape_ctrl._active_editor() is fake_canvas
    shape_ctrl.new_shape()
    assert added_shapes == [created_shape]
    assert dirty_calls == [True]

    # 4. PredictionRunController: partial host fallback + win override precedence.
    btn_texts: list[str] = []
    pred_host = SimpleNamespace(
        stepSizeWidget=SimpleNamespace(
            predict_button=SimpleNamespace(
                setText=btn_texts.append,
                setStyleSheet=lambda _css: None,
                setEnabled=lambda _enabled: None,
            )
        )
    )
    PredictionRunController(pred_host).predict_is_ready("Stopped")
    assert btn_texts == ["Pred", "Pred"]

    override_reset: list[str] = []
    PredictionRunController(
        SimpleNamespace(reset_predict_button=lambda: override_reset.append("win"))
    ).predict_is_ready("Stopped")
    assert override_reset == ["win"]

    # 5. ProjectLifecycleController: wizard signal falls back to self.on_project_created.
    import annolid.gui.widgets.project_wizard as pw_mod

    created_args: list[tuple[object, ...]] = []

    class _FakeSignal:
        def __init__(self) -> None:
            self._cb = None

        def connect(self, cb) -> None:
            self._cb = cb

        def emit(self, *args) -> None:
            assert self._cb is not None
            self._cb(*args)

    class _FakeWizard:
        def __init__(self, parent=None) -> None:
            _ = parent
            self.project_created = _FakeSignal()

        def should_open_video(self) -> bool:
            return False

        def exec_(self) -> None:
            self.project_created.emit("/tmp/proj", None, [])

    monkeypatch.setattr(pw_mod, "ProjectWizard", _FakeWizard)
    plc = ProjectLifecycleController(SimpleNamespace())
    monkeypatch.setattr(
        plc,
        "on_project_created",
        lambda path, schema, videos, open_first_video=True: created_args.append(
            (path, schema, videos, open_first_video)
        ),
    )
    plc.open_new_project_wizard()
    assert created_args == [("/tmp/proj", None, [], False)]

    # 6. run_body_part_paper_benchmark end-to-end stage wiring with fast stubs.
    dummy_sample = BodyPartEvalSample(
        scenario="arena_explore",
        frame_id=0,
        instance_id="m0",
        camera_view="top",
        rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        inst_mask=np.ones((32, 32), dtype=bool),
        gt_semantic=np.ones((32, 32), dtype=np.uint8),
    )

    # Verify _make_unet_eval_predictor tuple contract.
    probs_5 = np.zeros((5, 32, 32), dtype=np.float32)
    probs_5[0] = 1.0
    unet_eval_fn = body_part_benchmark._make_unet_eval_predictor(
        SimpleNamespace(predict_probs=lambda _rgb, _mask: probs_5)
    )
    pred_map, folded_ratio, unc = unet_eval_fn(dummy_sample)
    assert pred_map.shape == (32, 32)
    assert int(pred_map[0, 0]) == 1
    assert folded_ratio == 0.0
    assert 0.0 <= unc <= 1.0

    def _make_summary(
        method_id: str, family: str, miou: float
    ) -> MethodBenchmarkSummary:
        rec = InstanceEvalRecord(
            scenario="arena_explore",
            frame_id=0,
            instance_id="m0",
            sem5_miou=miou,
            coarse3_miou=min(1.0, miou + 0.05),
            davis_j=miou,
            davis_f=miou,
            davis_jf=miou,
            pixel_acc=miou,
            per_part_iou={"head": miou},
            polarity_checked=True,
            polarity_correct=True,
            containment_violation_px=0,
            overlap_violation_px=0,
            folded_pixel_ratio=0.0,
            pose_mae_norm=0.05,
            pose_pck_020=1.0,
            pose_chirality_ok=True,
            runtime_ms=5.0,
            uncertainty_score=0.1,
        )
        return MethodBenchmarkSummary(
            method_id=method_id,
            display_name=method_id,
            family=family,
            num_labeled_instances=0 if family != "supervised" else 2,
            num_parameters=1000,
            model_size_kb=25.0,
            train_seconds=0.1,
            backend="torch",
            n_instances=1,
            sem5_miou=miou,
            sem5_miou_ci=(miou - 0.02, miou + 0.02),
            coarse3_miou=min(1.0, miou + 0.05),
            coarse3_miou_ci=(miou, min(1.0, miou + 0.08)),
            davis_j=miou,
            davis_f=miou,
            davis_jf=miou,
            davis_jf_ci=(miou - 0.02, miou + 0.02),
            pixel_acc=miou,
            per_part_miou={"head": miou},
            per_scenario_sem5={"arena_explore": miou, "ir_night_explore": miou * 0.9},
            per_scenario_coarse3={"arena_explore": min(1.0, miou + 0.05)},
            polarity_accuracy=1.0,
            polarity_checked=1,
            containment_violation_px=0,
            overlap_violation_px=0,
            mean_folded_ratio=0.0,
            pose_mae_norm=0.05,
            pose_p50_norm=0.05,
            pose_pck_020=1.0,
            pose_chirality_acc=1.0,
            ms_per_instance=5.0,
            fps=200.0,
            mean_uncertainty=0.1,
            instance_records=[rec],
        )

    def _dummy_pred(sample: BodyPartEvalSample):
        return (np.ones_like(sample.gt_semantic), 0.0, 0.1)

    def _dummy_reset() -> None:
        return None

    monkeypatch.setattr(
        body_part_benchmark,
        "generate_synthetic_benchmark_samples",
        lambda num_per_scenario=4, seed=42: [dummy_sample],
    )
    monkeypatch.setattr(
        body_part_benchmark,
        "_run_exp1_zero_shot_and_ablations",
        lambda eval_samples, *, log_fn: {
            "res_unsup": _make_summary("unsupervised_pca", "zero_shot_reg", 0.45),
            "res_rigid": _make_summary("ants_rigid_only", "ablation", 0.50),
            "res_syn_v1": _make_summary("ants_syn_v1", "ablation", 0.55),
            "res_syn_bridge": _make_summary("ants_syn_bridge", "ablation", 0.60),
            "res_syn_rgb": _make_summary("ants_syn_rgb", "ablation", 0.65),
            "res_syn_plus": _make_summary("ants_syn_plus", "zero_shot_reg", 0.72),
            "pred_syn_plus": _dummy_pred,
            "rst_syn_plus": _dummy_reset,
            "res_seeded": _make_summary("seeded_1frame", "seeded", 0.70),
        },
    )
    monkeypatch.setattr(
        body_part_benchmark,
        "_run_exp2_morphnet_and_hybrid_ablations",
        lambda eval_samples, train_pool, **kwargs: {
            "ckpt_zs": kwargs["ckpt_dir"] / "morph_zs.pt",
            "onnx_parity": 1.25e-6,
            "res_morph_ort": _make_summary(
                "morphnet_v3_zs_onnx", "zero_shot_net", 0.74
            ),
            "res_morph_zs": _make_summary("morphnet_v3_zs", "zero_shot_net", 0.74),
            "p_mzs": _dummy_pred,
            "r_mzs": _dummy_reset,
            "res_morph_v2_abl": _make_summary(
                "morphnet_v2_no_diffeo_cov", "ablation", 0.62
            ),
            "res_morph_svf": _make_summary("morphnet_svf_only", "ablation", 0.66),
            "res_morph_dir": _make_summary("morphnet_direct_only", "ablation", 0.61),
            "res_morph_distill": _make_summary(
                "morphnet_v3_distilled", "zero_shot_net", 0.77
            ),
            "res_hybrid_linear": _make_summary(
                "atlas_hybrid_linear_zs", "ablation", 0.76
            ),
            "res_hybrid_logop": _make_summary(
                "atlas_hybrid_logop_zs", "ablation", 0.78
            ),
            "res_hybrid_zs": _make_summary("atlas_hybrid_zs", "hybrid", 0.81),
            "p_hyb": _dummy_pred,
        },
    )
    res_ft_full = _make_summary("morphnet_v3_ft_n2", "hybrid", 0.84)
    res_unet_full = _make_summary("sup_unet_large_n2", "supervised", 0.68)
    monkeypatch.setattr(
        body_part_benchmark,
        "_run_exp3_label_efficiency_scaling",
        lambda eval_samples, train_pool, indomain_val_pool, **kwargs: (
            [{**res_ft_full.to_dict(), "series": "MorphNet-v3"}],
            {"morph_ft_full": res_ft_full, "unet_lg_full": res_unet_full},
            {"morph_ft_full": _dummy_pred, "unet_lg_full": _dummy_pred},
            [res_ft_full.to_dict()],
        ),
    )

    bench_out = tmp_path / "bench_wiring"
    report = body_part_benchmark.run_body_part_paper_benchmark(
        output_dir=bench_out,
        device="cpu",
        seed=7,
        quick=True,
        budgets=(2,),
        render_figures=False,
        verbose=False,
    )
    assert report["schema_version"] == 2
    assert report["onnx_max_abs_logit_diff"] == pytest.approx(1.25e-6)
    main_ids = [row["method_id"] for row in report["main_comparison"]]
    assert {
        "ants_syn_plus",
        "atlas_hybrid_zs",
        "morphnet_v3_ft_n2",
        "sup_unet_large_n2",
    }.issubset(set(main_ids))
    assert len(report["ablations"]) == 13
    assert len(report["ood_generalization"]) == 5
    assert report["figures"] == {}
    results_json = bench_out / "benchmark_results.json"
    assert results_json.is_file()
    persisted = json.loads(results_json.read_text(encoding="utf-8"))
    assert persisted["schema_version"] == 2
    assert len(persisted["main_comparison"]) == len(report["main_comparison"])


def test_wave2_second_pass_residual_risk_guards_and_benchmark_figures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from types import SimpleNamespace

    import cv2
    import numpy as np
    from qtpy import QtWidgets

    from annolid.gui.controllers.prediction_run_controller import (
        PredictionRunController,
    )
    from annolid.gui.controllers.vector_overlay_dock_controller import (
        VectorOverlayDockController,
    )
    from annolid.segmentation import body_part_benchmark, body_part_benchmark_plots
    from annolid.segmentation.body_part_benchmark_metrics import (
        BodyPartEvalSample,
        InstanceEvalRecord,
        MethodBenchmarkSummary,
    )

    # 1. PredictionRunController.predict_is_ready(Exception) guards missing
    #    _finalize_prediction_progress and always resets stop flags via finally.
    warnings_seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, title, body: warnings_seen.append((str(title), str(body))),
    )
    err_host = SimpleNamespace(
        _prediction_stop_requested=True,
        _skip_tracking_csv_overwrite_for_keypoint_round=True,
    )
    PredictionRunController(err_host).predict_is_ready(RuntimeError("worker boom"))
    assert err_host._prediction_stop_requested is False
    assert err_host._skip_tracking_csv_overwrite_for_keypoint_round is False
    assert warnings_seen and "worker boom" in warnings_seen[0][1]

    def _boom_warning(_parent, _title, _body):
        raise ValueError("dialog boom")

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _boom_warning)
    err_host_2 = SimpleNamespace(
        _prediction_stop_requested=True,
        _skip_tracking_csv_overwrite_for_keypoint_round=True,
    )
    with pytest.raises(ValueError, match="dialog boom"):
        PredictionRunController(err_host_2).predict_is_ready(
            RuntimeError("worker boom")
        )
    assert err_host_2._prediction_stop_requested is False
    assert err_host_2._skip_tracking_csv_overwrite_for_keypoint_round is False

    # 2. VectorOverlayDockController partial-host status & large-image refresh guards.
    overlay_host = SimpleNamespace(
        otherData={
            "svg_overlays": [
                {
                    "id": "ov-1",
                    "transform": {
                        "tx": 0.0,
                        "ty": 0.0,
                        "sx": 1.0,
                        "sy": 1.0,
                        "rotation_deg": 0.0,
                        "opacity": 0.5,
                        "visible": True,
                        "z_order": 0,
                    },
                    "metadata": {},
                }
            ]
        },
        _iter_overlay_shapes=lambda _oid: [],
    )
    assert (
        VectorOverlayDockController(overlay_host).set_all_overlays_visible(False) == 1
    )
    assert overlay_host.otherData["svg_overlays"][0]["transform"]["visible"] is False

    status_messages: list[str] = []
    dock_host = SimpleNamespace(
        statusBar=lambda: SimpleNamespace(
            showMessage=lambda msg, _ms=0: status_messages.append(str(msg))
        ),
        alignVectorOverlayFromLandmarks=lambda _oid: 3,
        pairSelectedVectorOverlayLandmarks=lambda _oid: "pair-1",
        removeVectorOverlayLandmarkPair=lambda _oid, _pid: True,
        clearVectorOverlayLandmarkPairs=lambda _oid: 2,
    )
    dock_ctrl = VectorOverlayDockController(dock_host)
    dock_ctrl.align_from_dock("ov-1")
    dock_ctrl.pair_from_dock("ov-1")
    dock_ctrl.remove_pair_from_dock("ov-1", "pair-1")
    dock_ctrl.clear_pairs_from_dock("ov-1")
    assert len(status_messages) == 4

    # 3. Plot guards: empty qualitative panels and sparse Fig 6 selective coverage keys.
    empty_q_figs = body_part_benchmark_plots.generate_publication_figures(
        {},
        tmp_path / "empty_qual",
        qualitative_rows=[{"label": "Empty", "panels": {}}],
    )
    assert "fig5_png" not in empty_q_figs

    import matplotlib.axes

    plotted_xs: list[list[float]] = []
    orig_plot = matplotlib.axes.Axes.plot

    def _spy_plot(self_ax, *args, **kwargs):
        if len(args) >= 2 and isinstance(args[0], list):
            plotted_xs.append(list(args[0]))
        return orig_plot(self_ax, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", _spy_plot)
    sparse_figs = body_part_benchmark_plots.generate_publication_figures(
        {
            "main_comparison": [
                {
                    "method_id": "atlas_hybrid_zs",
                    "display_name": "Hybrid",
                    "family": "hybrid",
                    "sem5_miou": 0.75,
                    "sem5_miou_ci": [0.70, 0.80],
                    "per_part_miou": {"head": 0.75},
                    "ms_per_instance": 5.0,
                    "failure_detection_auroc": 0.85,
                    "selective_miou_curve": {"100%": 0.75, "80%": 0.84},
                    "temporal_part_stability": 0.92,
                }
            ]
        },
        tmp_path / "sparse_fig6",
    )
    monkeypatch.setattr(matplotlib.axes.Axes, "plot", orig_plot)
    assert Path(sparse_figs["fig6_png"]).is_file()
    assert [100, 80] in plotted_xs

    # 4. End-to-end run_body_part_paper_benchmark(..., render_figures=True) exercising
    #    real _build_exp5_qualitative_rows and all 7 publication figures (fig0..fig6).
    mask_u8 = np.zeros((64, 64), dtype=np.uint8)
    cv2.ellipse(mask_u8, (32, 32), (18, 8), 0.0, 0.0, 360.0, 255, -1)
    inst_mask = mask_u8 > 0
    gt_sem = np.zeros((64, 64), dtype=np.uint8)
    gt_sem[inst_mask] = 4
    gt_sem[inst_mask & (np.arange(64)[None, :] > 40)] = 1
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    rgb[inst_mask] = (60, 60, 60)
    qual_sample = BodyPartEvalSample(
        scenario="arena_explore",
        frame_id=0,
        instance_id="m0",
        camera_view="top",
        rgb=rgb,
        inst_mask=inst_mask,
        gt_semantic=gt_sem,
    )

    def _make_rich_summary(
        method_id: str, family: str, miou: float
    ) -> MethodBenchmarkSummary:
        rec = InstanceEvalRecord(
            scenario="arena_explore",
            frame_id=0,
            instance_id="m0",
            sem5_miou=miou,
            coarse3_miou=min(1.0, miou + 0.05),
            davis_j=miou,
            davis_f=miou,
            davis_jf=miou,
            pixel_acc=miou,
            per_part_iou={"head": miou, "torso": miou},
            polarity_checked=True,
            polarity_correct=True,
            containment_violation_px=0,
            overlap_violation_px=0,
            folded_pixel_ratio=0.0,
            pose_mae_norm=0.05,
            pose_pck_020=1.0,
            pose_chirality_ok=True,
            runtime_ms=5.0,
            uncertainty_score=0.12,
        )
        return MethodBenchmarkSummary(
            method_id=method_id,
            display_name=method_id,
            family=family,
            num_labeled_instances=0 if family != "supervised" else 2,
            num_parameters=1000,
            model_size_kb=25.0,
            train_seconds=0.1,
            backend="torch",
            n_instances=1,
            sem5_miou=miou,
            sem5_miou_ci=(miou - 0.02, miou + 0.02),
            coarse3_miou=min(1.0, miou + 0.05),
            coarse3_miou_ci=(miou, min(1.0, miou + 0.08)),
            davis_j=miou,
            davis_f=miou,
            davis_jf=miou,
            davis_jf_ci=(miou - 0.02, miou + 0.02),
            pixel_acc=miou,
            per_part_miou={"head": miou, "torso": miou},
            per_scenario_sem5={"arena_explore": miou, "ir_night_explore": miou * 0.9},
            per_scenario_coarse3={"arena_explore": min(1.0, miou + 0.05)},
            polarity_accuracy=1.0,
            polarity_checked=1,
            containment_violation_px=0,
            overlap_violation_px=0,
            mean_folded_ratio=0.0,
            pose_mae_norm=0.05,
            pose_p50_norm=0.05,
            pose_pck_020=1.0,
            pose_chirality_acc=1.0,
            ms_per_instance=5.0,
            fps=200.0,
            mean_uncertainty=0.12,
            failure_detection_auroc=0.82,
            selective_miou_curve={"100%": miou, "90%": miou + 0.02, "80%": miou + 0.04},
            temporal_part_stability=0.94,
            temporal_head_jitter_norm=0.03,
            instance_records=[rec],
        )

    def _sample_pred(sample: BodyPartEvalSample):
        return (sample.gt_semantic.copy(), 0.0, 0.1)

    def _noop_reset() -> None:
        return None

    monkeypatch.setattr(
        body_part_benchmark,
        "generate_synthetic_benchmark_samples",
        lambda num_per_scenario=4, seed=42: [qual_sample],
    )
    monkeypatch.setattr(
        body_part_benchmark,
        "_run_exp1_zero_shot_and_ablations",
        lambda eval_samples, *, log_fn: {
            "res_unsup": _make_rich_summary("unsupervised_pca", "zero_shot_reg", 0.45),
            "res_rigid": _make_rich_summary("ants_rigid_only", "ablation", 0.50),
            "res_syn_v1": _make_rich_summary("ants_syn_v1", "ablation", 0.55),
            "res_syn_bridge": _make_rich_summary("ants_syn_bridge", "ablation", 0.60),
            "res_syn_rgb": _make_rich_summary("ants_syn_rgb", "ablation", 0.65),
            "res_syn_plus": _make_rich_summary("ants_syn_plus", "zero_shot_reg", 0.72),
            "pred_syn_plus": _sample_pred,
            "rst_syn_plus": _noop_reset,
            "res_seeded": _make_rich_summary("seeded_1frame", "seeded", 0.70),
        },
    )
    monkeypatch.setattr(
        body_part_benchmark,
        "_run_exp2_morphnet_and_hybrid_ablations",
        lambda eval_samples, train_pool, **kwargs: {
            "ckpt_zs": kwargs["ckpt_dir"] / "morph_zs.pt",
            "onnx_parity": 1.0e-6,
            "res_morph_ort": _make_rich_summary(
                "morphnet_v3_zs_onnx", "zero_shot_net", 0.74
            ),
            "res_morph_zs": _make_rich_summary("morphnet_v3_zs", "zero_shot_net", 0.74),
            "p_mzs": _sample_pred,
            "r_mzs": _noop_reset,
            "res_morph_v2_abl": _make_rich_summary(
                "morphnet_v2_no_diffeo_cov", "ablation", 0.62
            ),
            "res_morph_svf": _make_rich_summary("morphnet_svf_only", "ablation", 0.66),
            "res_morph_dir": _make_rich_summary(
                "morphnet_direct_only", "ablation", 0.61
            ),
            "res_morph_distill": _make_rich_summary(
                "morphnet_v3_distilled", "zero_shot_net", 0.77
            ),
            "res_hybrid_linear": _make_rich_summary(
                "atlas_hybrid_linear_zs", "ablation", 0.76
            ),
            "res_hybrid_logop": _make_rich_summary(
                "atlas_hybrid_logop_zs", "ablation", 0.78
            ),
            "res_hybrid_zs": _make_rich_summary("atlas_hybrid_zs", "hybrid", 0.81),
            "p_hyb": _sample_pred,
        },
    )
    res_ft_full = _make_rich_summary("morphnet_v3_ft_n2", "hybrid", 0.84)
    res_unet_aug = _make_rich_summary("sup_unet_large_aug_n2", "supervised", 0.70)
    monkeypatch.setattr(
        body_part_benchmark,
        "_run_exp3_label_efficiency_scaling",
        lambda eval_samples, train_pool, indomain_val_pool, **kwargs: (
            [{**res_ft_full.to_dict(), "series": "MorphNet-v3"}],
            {"morph_ft_full": res_ft_full, "unet_lg_aug_full": res_unet_aug},
            {"morph_ft_full": _sample_pred, "unet_lg_aug_full": _sample_pred},
            [res_ft_full.to_dict()],
        ),
    )

    fig_bench_out = tmp_path / "bench_with_figures"
    fig_report = body_part_benchmark.run_body_part_paper_benchmark(
        output_dir=fig_bench_out,
        device="cpu",
        seed=7,
        quick=True,
        budgets=(2,),
        render_figures=True,
        verbose=False,
    )
    for fig_idx in range(7):
        assert Path(fig_report["figures"][f"fig{fig_idx}_png"]).is_file()
        assert Path(fig_report["figures"][f"fig{fig_idx}_pdf"]).is_file()
    persisted = json.loads(
        (fig_bench_out / "benchmark_results.json").read_text(encoding="utf-8")
    )
    assert set(persisted["figures"].keys()) == set(fig_report["figures"].keys())


def test_wave3_all_gui_controllers_parent_and_tr_hygiene() -> None:
    """Enforce dialog-parent, tr(), and same-controller hygiene across all GUI controllers."""
    import ast
    from types import SimpleNamespace

    from qtpy import QtWidgets

    from annolid.gui.controllers.behavior_time_budget_controller import (
        BehaviorTimeBudgetController,
    )
    from annolid.gui.controllers.csv_conversion_controller import (
        CsvConversionController,
    )
    from annolid.gui.controllers.depth_sam_proxy_controller import (
        DepthSamProxyController,
    )
    from annolid.gui.controllers.dino import DinoController
    from annolid.gui.controllers import menu_view_analysis
    from annolid.gui.controllers.tracking import TrackingController

    repo_root = Path(__file__).resolve().parents[1]
    ctrl_dir = repo_root / "annolid" / "gui" / "controllers"
    raw_window_names = {"win", "w", "window"}
    qt_dialog_owners = {
        "QMessageBox",
        "QFileDialog",
        "QInputDialog",
        "QProgressDialog",
    }

    def _is_raw_window_expr(node: ast.AST) -> bool:
        if isinstance(node, ast.Name) and node.id in raw_window_names:
            return True
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr == "_window"
        )

    violations: list[str] = []
    for path in sorted(ctrl_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls_methods: set[str] = set()
        for top in tree.body:
            if isinstance(top, ast.ClassDef):
                for item in top.body:
                    if isinstance(item, ast.FunctionDef) and not item.name.startswith(
                        "_"
                    ):
                        cls_methods.add(item.name)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            # 1. Raw window passed as dialog parent
            if isinstance(func, ast.Attribute):
                owner = func.value
                owner_name = (
                    owner.id
                    if isinstance(owner, ast.Name)
                    else (owner.attr if isinstance(owner, ast.Attribute) else "")
                )
                if owner_name in qt_dialog_owners and node.args:
                    if _is_raw_window_expr(node.args[0]):
                        violations.append(
                            f"{path.name}:{node.lineno} raw dialog parent in {owner_name}.{func.attr}"
                        )
                if func.attr == "tr" and not path.name.startswith("menu"):
                    if _is_raw_window_expr(owner):
                        violations.append(
                            f"{path.name}:{node.lineno} raw window .tr() call"
                        )
                if (
                    isinstance(owner, ast.Name)
                    and owner.id in raw_window_names
                    and func.attr in cls_methods
                ):
                    violations.append(
                        f"{path.name}:{node.lineno} unguarded same-controller call {owner.id}.{func.attr}"
                    )
            elif isinstance(func, ast.Name) and func.id.endswith("Dialog"):
                for kw in node.keywords:
                    if kw.arg == "parent" and _is_raw_window_expr(kw.value):
                        violations.append(
                            f"{path.name}:{node.lineno} raw parent= in {func.id}"
                        )
                if node.args and _is_raw_window_expr(node.args[-1]):
                    violations.append(
                        f"{path.name}:{node.lineno} raw positional parent in {func.id}"
                    )

    assert violations == []

    # Verify hardened pre-existing controllers handle non-QWidget partial hosts safely
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert _app is not None
    partial_host = SimpleNamespace()
    assert BehaviorTimeBudgetController(partial_host)._parent_widget() is None
    assert CsvConversionController(partial_host)._parent_widget() is None
    assert DepthSamProxyController(partial_host)._parent_widget() is None
    dino_ctrl = DinoController(partial_host)
    assert dino_ctrl._parent_widget() is None
    assert dino_ctrl._tr("hello") == "hello"
    tracking_ctrl = TrackingController(partial_host)
    assert tracking_ctrl._parent_widget() is None
    menu_mixin = menu_view_analysis.MenuViewAnalysisMixin()
    menu_mixin._window = partial_host
    assert menu_mixin._parent_widget() is None
    assert menu_mixin._tr("hello") == "hello"


def test_wave3_extracted_controllers_exports_invariants_and_partial_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave 3 extracted controllers' lazy exports, AST hygiene, and partial-host safety."""
    import ast
    from types import SimpleNamespace

    from qtpy import QtWidgets

    from annolid.gui import controllers as gui_controllers
    from annolid.gui.controllers.boris_sync_controller import BorisSyncController
    from annolid.gui.controllers.brain3d_reconstruction_controller import (
        Brain3dReconstructionController,
    )
    from annolid.gui.controllers.label_visibility_list_controller import (
        LabelVisibilityListController,
    )
    from annolid.gui.controllers.simulation_viewer_controller import (
        SimulationViewerController,
    )

    repo_root = Path(__file__).resolve().parents[1]
    assert list(gui_controllers.__all__) == sorted(gui_controllers.__all__)
    expected = {
        "BorisSyncController": BorisSyncController,
        "Brain3dReconstructionController": Brain3dReconstructionController,
        "LabelVisibilityListController": LabelVisibilityListController,
        "SimulationViewerController": SimulationViewerController,
    }
    for name, cls in expected.items():
        assert name in gui_controllers.__all__
        assert getattr(gui_controllers, name) is cls

    # Zero forbidden eager top-level imports in extracted Wave 3 controllers
    ctrl_files = (
        "boris_sync_controller.py",
        "brain3d_reconstruction_controller.py",
        "label_visibility_list_controller.py",
        "simulation_viewer_controller.py",
    )
    for fname in ctrl_files:
        tree = ast.parse(
            (repo_root / "annolid" / "gui" / "controllers" / fname).read_text(
                encoding="utf-8"
            )
        )
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    assert alias.name.split(".")[0] not in {"pandas", "matplotlib"}
                    assert not alias.name.startswith("annolid.core.agent")
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                assert stmt.module.split(".")[0] not in {"pandas", "matplotlib"}
                assert not stmt.module.startswith("annolid.core.agent")

    # Partial host safety across all 4 newly extracted controllers
    boris_host = SimpleNamespace(fps=30.0, num_frames=100, seekbar=object())
    boris_ctrl = BorisSyncController(boris_host)
    assert boris_ctrl._parent_widget() is None
    assert boris_ctrl._tr("BORIS") == "BORIS"
    assert boris_ctrl._estimate_time(15) == pytest.approx(0.5)
    boris_ctrl.jump_to_time_from_sync_widget(1.0)  # no _jump_to_frame_from_log

    brain_host = SimpleNamespace(otherData=None, threejs_manager=None)
    brain_ctrl = Brain3dReconstructionController(brain_host)
    assert brain_ctrl._parent_widget() is None
    assert brain_ctrl.open_mesh_preview() is False
    assert brain_ctrl.apply_current_coronal_edits() is False
    brain_ctrl.on_mesh_region_picked("CA1")
    assert getattr(brain_host, "_brain3d_pending_region_id") == "CA1"

    warnings_seen: list[tuple[object, str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(
            lambda parent, title, msg: warnings_seen.append((parent, title, msg))
        ),
    )
    sim_ctrl = SimulationViewerController(SimpleNamespace())
    assert sim_ctrl._parent_widget() is None
    sim_ctrl.start_live_flybody_behavior_example(
        behavior="walk_imitation", label="FlyBody Walk"
    )
    assert len(warnings_seen) == 1
    assert warnings_seen[0][0] is None
    assert warnings_seen[0][1] == "FlyBody Walk"

    label_host = SimpleNamespace(
        canvas=None,
        large_image_view=None,
        _pending_shape_visibility={1: ("s", True)},
        _shape_visibility_apply_pending=True,
    )
    label_ctrl = LabelVisibilityListController(label_host)
    assert label_ctrl.checked_file_paths() == []
    assert label_ctrl.nearest_checked_file_path(0) is None
    assert label_ctrl.try_open_pdf_from_file_list_path("manual.pdf") is False
    label_ctrl.cancel_pending_shape_visibility_apply()
    assert label_host._shape_visibility_apply_pending is False
    assert label_host._pending_shape_visibility == {}


def test_wave3_decomposed_monolithic_functions_invariants_and_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Step 4 function decompositions stay concise and preserve full runtime behavior."""
    import ast

    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.core.agent.tools.function_registry import FunctionToolRegistry
    from annolid.core.agent.tools.nanobot import register_nanobot_style_tools
    from annolid.postprocessing.body_part_ethogram import analyze_body_part_ethogram
    from annolid.segmentation.dino_kpseg.cli import build_arg_parser

    repo_root = Path(__file__).resolve().parents[1]
    max_lines = {
        (
            "annolid/gui/widgets/advanced_parameters_dialog.py",
            "_build_tracker_tab",
        ): 80,
        ("annolid/segmentation/dino_kpseg/cli.py", "build_arg_parser"): 40,
        (
            "annolid/postprocessing/body_part_ethogram.py",
            "analyze_body_part_ethogram",
        ): 100,
        (
            "annolid/core/agent/tools/nanobot.py",
            "register_nanobot_style_tools",
        ): 140,
    }
    for (rel_path, fn_name), limit in max_lines.items():
        tree = ast.parse((repo_root / rel_path).read_text(encoding="utf-8"))
        matched = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == fn_name
        ]
        assert len(matched) == 1
        span = (matched[0].end_lineno or 0) - matched[0].lineno + 1
        assert span <= limit, f"{rel_path}::{fn_name} grew to {span} lines (> {limit})"

    # 1. dino_kpseg CLI parser flags and defaults
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--data", "dataset.yaml", "--no-balanced-bce", "--batch", "8"]
    )
    assert args.data == "dataset.yaml"
    assert args.balanced_bce is False
    assert args.cos_lr is True
    assert args.batch == 8
    assert isinstance(args.head_type, str)

    # 2. body_part_ethogram multi-stage pipeline on synthetic 2-mouse sequence
    frames = []
    for fnum in range(4):
        frames.append(
            (
                fnum,
                {
                    "shapes": [
                        {
                            "label": "mouse1",
                            "shape_type": "polygon",
                            "points": [
                                [10.0, 20.0],
                                [60.0, 20.0],
                                [60.0, 50.0],
                                [10.0, 50.0],
                            ],
                        },
                        {
                            "label": "mouse1_head",
                            "shape_type": "polygon",
                            "shape_category": "body_part",
                            "parent_instance": "mouse1",
                            "part_name": "head",
                            "points": [
                                [45.0, 22.0],
                                [60.0, 22.0],
                                [60.0, 48.0],
                                [45.0, 48.0],
                            ],
                        },
                        {
                            "label": "mouse1_torso",
                            "shape_type": "polygon",
                            "shape_category": "body_part",
                            "parent_instance": "mouse1",
                            "part_name": "torso",
                            "points": [
                                [20.0, 22.0],
                                [44.0, 22.0],
                                [44.0, 48.0],
                                [20.0, 48.0],
                            ],
                        },
                        {
                            "label": "mouse1_tail",
                            "shape_type": "polygon",
                            "shape_category": "body_part",
                            "parent_instance": "mouse1",
                            "part_name": "tail",
                            "points": [
                                [10.0, 32.0],
                                [19.0, 32.0],
                                [19.0, 38.0],
                                [10.0, 38.0],
                            ],
                        },
                        {
                            "label": "mouse2",
                            "shape_type": "polygon",
                            "points": [
                                [61.0, 20.0],
                                [111.0, 20.0],
                                [111.0, 50.0],
                                [61.0, 50.0],
                            ],
                        },
                        {
                            "label": "mouse2_head",
                            "shape_type": "polygon",
                            "shape_category": "body_part",
                            "parent_instance": "mouse2",
                            "part_name": "head",
                            "points": [
                                [61.0, 22.0],
                                [76.0, 22.0],
                                [76.0, 48.0],
                                [61.0, 48.0],
                            ],
                        },
                        {
                            "label": "mouse2_torso",
                            "shape_type": "polygon",
                            "shape_category": "body_part",
                            "parent_instance": "mouse2",
                            "part_name": "torso",
                            "points": [
                                [77.0, 22.0],
                                [101.0, 22.0],
                                [101.0, 48.0],
                                [77.0, 48.0],
                            ],
                        },
                    ]
                },
            )
        )
    report = analyze_body_part_ethogram(
        frames, fps=30.0, contact_margin_px=6.0, min_bout_frames=2
    )
    assert len(report.kinematics_df) == 8
    assert set(report.kinematics_df["instance_name"]) == {"mouse1", "mouse2"}
    assert "posture_state" in report.kinematics_df.columns
    assert not report.contacts_df.empty
    assert len(report.bouts) >= 1

    # 3. nanobot tool registration respects ignored_tools and registers core domains
    registry = FunctionToolRegistry()
    asyncio.run(
        register_nanobot_style_tools(
            registry,
            allowed_dir=tmp_path,
            ignored_tools=["web_search"],
        )
    )
    registered = set(registry.tool_names)
    assert {"read_file", "write_file", "list_dir", "video_info"}.issubset(registered)
    assert "web_search" not in registered


def test_wave3_residual_risk_fixes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify Wave 3 residual-risk fixes across simulation, Brain 3D, BORIS, label-list, time-budget, and CSV controllers."""
    from types import SimpleNamespace

    from qtpy import QtCore, QtWidgets

    from annolid.behavior.boris_io import (
        BorisObservation,
        write_boris_project,
    )
    from annolid.domain import default_behavior_spec
    from annolid.gui.controllers import simulation_viewer_controller as sim_mod
    from annolid.gui.controllers.behavior_time_budget_controller import (
        BehaviorTimeBudgetController,
    )
    from annolid.gui.controllers.boris_sync_controller import BorisSyncController
    from annolid.gui.controllers.brain3d_reconstruction_controller import (
        Brain3dReconstructionController,
    )
    from annolid.gui.controllers.csv_conversion_controller import (
        CsvConversionController,
    )
    from annolid.gui.controllers.label_visibility_list_controller import (
        LabelVisibilityListController,
    )
    from annolid.gui.controllers.simulation_viewer_controller import (
        SimulationViewerController,
    )

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert _app is not None

    # 1. SimulationViewerController: cancel/timeout/re-entry/stop must not double-fire failure dialogs
    class _FakeSignal:
        def __init__(self) -> None:
            self._slots: list[object] = []

        def connect(self, fn) -> None:
            self._slots.append(fn)

        def disconnect(self) -> None:
            self._slots.clear()

        def emit(self, *args) -> None:
            for fn in list(self._slots):
                fn(*args)

    created_procs: list[object] = []
    created_timers: list[object] = []
    created_progress: list[object] = []

    class _FakeProcess:
        def __init__(self, _parent=None) -> None:
            self.finished = _FakeSignal()
            self._state = QtCore.QProcess.NotRunning
            self.killed = False
            self.deleted = False
            created_procs.append(self)

        def setWorkingDirectory(self, _d) -> None:
            return None

        def setProgram(self, _p) -> None:
            return None

        def setArguments(self, _a) -> None:
            return None

        def setProcessChannelMode(self, _m) -> None:
            return None

        def setStandardOutputFile(self, _f) -> None:
            return None

        def start(self) -> None:
            self._state = QtCore.QProcess.Running

        def state(self):
            return self._state

        def kill(self) -> None:
            self.killed = True
            self._state = QtCore.QProcess.NotRunning

        def deleteLater(self) -> None:
            self.deleted = True

    class _FakeTimer:
        def __init__(self, _parent=None) -> None:
            self.timeout = _FakeSignal()
            self.stopped = False
            created_timers.append(self)

        def setSingleShot(self, _flag: bool) -> None:
            return None

        def start(self, _ms: int) -> None:
            return None

        def stop(self) -> None:
            self.stopped = True

        def deleteLater(self) -> None:
            return None

    class _FakeProgress:
        def __init__(self, *_args, **_kwargs) -> None:
            self.canceled = _FakeSignal()
            self.closed = False
            self.deleted = False
            created_progress.append(self)

        def setWindowTitle(self, _t) -> None:
            return None

        def setCancelButton(self, _b) -> None:
            return None

        def setMinimumDuration(self, _d) -> None:
            return None

        def setWindowModality(self, _m) -> None:
            return None

        def setLabelText(self, _t) -> None:
            return None

        def setCancelButtonText(self, _t) -> None:
            return None

        def setAutoClose(self, _b) -> None:
            return None

        def setAutoReset(self, _b) -> None:
            return None

        def show(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

        def deleteLater(self) -> None:
            self.deleted = True

    warnings_seen: list[tuple[object, str, str]] = []
    fallbacks_seen: list[object] = []
    orig_qprocess = QtCore.QProcess
    _FakeProcess.NotRunning = orig_qprocess.NotRunning
    _FakeProcess.Running = orig_qprocess.Running
    _FakeProcess.MergedChannels = orig_qprocess.MergedChannels
    _FakeProcess.NormalExit = orig_qprocess.NormalExit
    _FakeProcess.CrashExit = orig_qprocess.CrashExit
    monkeypatch.setattr(sim_mod.QtCore, "QProcess", _FakeProcess)
    monkeypatch.setattr(sim_mod.QtCore, "QTimer", _FakeTimer)
    monkeypatch.setattr(sim_mod.QtWidgets, "QProgressDialog", _FakeProgress)
    monkeypatch.setattr(
        sim_mod.QtWidgets.QMessageBox,
        "warning",
        staticmethod(lambda p, t, m: warnings_seen.append((p, t, m))),
    )

    sim_host = SimpleNamespace()
    sim_ctrl = SimulationViewerController(sim_host)
    dummy_mgr = SimpleNamespace(
        show_simulation_in_viewer=lambda path: fallbacks_seen.append(path),
        update_simulation_in_viewer=lambda path, title="": None,
    )

    def _launch() -> bool:
        return sim_ctrl.start_live_flybody_process(
            dummy_mgr,
            behavior="walk_imitation",
            label="FlyBody Walk",
            is_recent_payload_fn=lambda *a, **k: False,
            pick_runtime_fn=lambda: (tmp_path / "python", {}),
            generate_example_fn=lambda name, out_dir: str(out_dir / f"{name}.json"),
            prepare_payload_fn=lambda path, base_dir: str(path),
            read_log_tail_fn=lambda _p: "boom",
        )

    # 1a. Cancel followed by CrashExit finished must not emit any failure warning
    assert _launch() is True
    p0, pr0 = created_procs[-1], created_progress[-1]
    pr0.canceled.emit()
    p0.finished.emit(9, _FakeProcess.CrashExit)
    assert p0.killed is True
    assert pr0.deleted is True
    assert warnings_seen == []
    assert fallbacks_seen == []

    # 1b. Timeout followed by CrashExit finished must warn exactly once
    assert _launch() is True
    p1, t1 = created_procs[-1], created_timers[-1]
    t1.timeout.emit()
    p1.finished.emit(9, _FakeProcess.CrashExit)
    assert len(warnings_seen) == 1
    assert len(fallbacks_seen) == 1

    # 1c. Re-entry kills prior process without letting its stale finished clobber new one
    warnings_seen.clear()
    assert _launch() is True
    first_proc = created_procs[-1]
    assert _launch() is True
    second_proc = created_procs[-1]
    assert first_proc.killed is True
    first_proc.finished.emit(9, _FakeProcess.CrashExit)
    assert sim_host._flybody_live_process is second_proc
    assert warnings_seen == []

    # 1d. Explicit stop followed by CrashExit finished emits no failure warning
    sim_ctrl.stop_live_flybody_example()
    second_proc.finished.emit(9, _FakeProcess.CrashExit)
    assert second_proc.killed is True
    assert sim_host._flybody_live_process is None
    assert warnings_seen == []

    # 2. Brain3dReconstructionController: plane_index=0 & radius=0, None config values, partial large-image host
    brain_host = SimpleNamespace(
        frame_number=5,
        _config={
            "brain3d_coronal_spacing": None,
            "brain3d_coronal_plane_count": None,
            "brain3d_point_count": None,
            "brain3d_interpolation_density": None,
            "brain3d_smoothing_longitudinal": None,
            "brain3d_smoothing_inplane": None,
            "brain3d_snapping_strength": None,
            "brain3d_snapping_max_distance": None,
        },
        _has_large_image_page_navigation=lambda: True,
        large_image_backend=SimpleNamespace(get_page_count=lambda: 2),
        canvas=SimpleNamespace(shapes=["shape_page0"]),
    )
    brain_ctrl = Brain3dReconstructionController(brain_host)
    fake_model = SimpleNamespace(
        metadata={
            "local_regeneration_requests": [{"plane_index": 0, "radius": 0}],
        }
    )
    assert brain_ctrl.target_planes_for_local_regeneration(fake_model) == {0}
    assert fake_model.metadata["local_regeneration_requests"] == []

    monkeypatch.setattr(
        QtWidgets.QDialog, "exec_", lambda self: QtWidgets.QDialog.Rejected
    )
    assert brain_ctrl.prompt_reconstruction_config() is None

    brain_host.frame_number = 0
    assert brain_ctrl.collect_sagittal_pages() == [
        {"page_index": 0, "shapes": ["shape_page0"]}
    ]

    # 3. BorisSyncController: missing behavior_controller on save and import
    info_seen: list[tuple[object, str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(lambda p, t, m: info_seen.append((p, t, m))),
    )
    boris_host = SimpleNamespace(behavior_controller=None)
    boris_ctrl = BorisSyncController(boris_host)
    boris_ctrl.save_timestamp_list()
    assert len(info_seen) == 1
    assert info_seen[0][0] is None

    boris_path = tmp_path / "sample.boris"
    write_boris_project(
        boris_path,
        default_behavior_spec(),
        observations=[BorisObservation(observation_id="obs1", events=())],
        project_name="Demo",
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *a, **k: (str(boris_path), "BORIS Project (*.boris)")),
    )
    boris_ctrl.import_boris_dialog()
    assert getattr(boris_host, "project_schema", None) is not None

    # 4. LabelVisibilityListController: missing widgets & non-QWidget labelList double
    empty_label_host = SimpleNamespace()
    empty_label_ctrl = LabelVisibilityListController(empty_label_host)
    empty_label_ctrl.setup_label_list_connections()
    assert not getattr(empty_label_host, "_label_list_connections_setup", False)
    empty_label_ctrl.setup_file_list_connections()
    assert not getattr(empty_label_host, "_file_list_connections_setup", False)

    fake_label_list = SimpleNamespace(
        itemSelectionChanged=_FakeSignal(),
        itemDoubleClicked=_FakeSignal(),
        selectedItems=lambda: [],
    )
    partial_label_host = SimpleNamespace(labelList=fake_label_list)
    LabelVisibilityListController(partial_label_host).setup_label_list_connections()
    assert partial_label_host._label_list_connections_setup is True
    assert not hasattr(partial_label_host, "_label_list_shortcuts")

    # 5. BehaviorTimeBudgetController: _estimate_time fallback without _estimate_recording_time
    assert BehaviorTimeBudgetController(SimpleNamespace(fps=30.0))._estimate_time(
        30
    ) == pytest.approx(1.0)
    assert BehaviorTimeBudgetController(SimpleNamespace())._estimate_time(
        30
    ) == pytest.approx(30.0 / 29.97)

    # 6. CsvConversionController: null worker/thread guard
    CsvConversionController(SimpleNamespace()).connect_worker_signals()


def test_wave3_controller_qthread_lifecycle_and_gui_thread_delivery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Enforce unparented anchored QThreads, zero silent except:pass in controllers, and GUI-thread delivery."""
    import ast
    import time
    from types import SimpleNamespace

    from qtpy import QtCore, QtWidgets

    from annolid.annotation import labelme2csv
    from annolid.gui.controllers.csv_conversion_controller import (
        CsvConversionController,
    )
    from annolid.gui.controllers.project_lifecycle_controller import (
        ProjectLifecycleController,
        _ProjectExportBridge,
    )

    repo_root = Path(__file__).resolve().parents[1]
    ctrl_dir = repo_root / "annolid" / "gui" / "controllers"
    violations: list[str] = []
    for path in sorted(ctrl_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "QThread"
                    and (node.args or node.keywords)
                ):
                    violations.append(
                        f"{path.name}:{node.lineno} parented QThread(...) call"
                    )
                if (
                    isinstance(func, ast.Name)
                    and func.id == "QThread"
                    and (node.args or node.keywords)
                ):
                    violations.append(
                        f"{path.name}:{node.lineno} parented QThread(...) call"
                    )
            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    violations.append(f"{path.name}:{node.lineno} bare except")
                elif len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    violations.append(f"{path.name}:{node.lineno} silent except: pass")
    assert violations == []

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    def _pump_until(pred, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if pred():
                return True
            time.sleep(0.01)
        app.processEvents()
        return bool(pred())

    # 1. _ProjectExportBridge.deactivate() blocks subsequent slot dispatch
    seen_bridge: list[tuple[str, object]] = []
    bridge = _ProjectExportBridge(
        on_progress=lambda d, t, lbl: seen_bridge.append(("p", (d, t, lbl))),
        on_finished=lambda ok, msg: seen_bridge.append(("f", (ok, msg))),
    )
    bridge.handle_progress(1, 2, "a")
    bridge.deactivate()
    bridge.handle_progress(2, 2, "b")
    bridge.handle_finished(True, "done")
    assert seen_bridge == [("p", (1, 2, "a"))]

    # 2. ProjectLifecycleController creates an unparented QThread and cleans up cleanly
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    (project_dir / "project.annolid.json").write_text('{"name":"P"}', encoding="utf-8")
    out_zip = tmp_path / "bundle.zip"
    owner_widget = QtWidgets.QWidget()
    proj_controller = SimpleNamespace(
        is_project_loaded=lambda: True,
        get_project_info=lambda: {"name": "P", "directories": {}},
        get_current_project_path=lambda: project_dir,
    )
    export_host = SimpleNamespace(
        project_controller=proj_controller,
        _refresh_project_hub=lambda context="": None,
    )
    lifecycle_ctrl = ProjectLifecycleController(export_host)
    monkeypatch.setattr(lifecycle_ctrl, "_parent_widget", lambda: owner_widget)
    monkeypatch.setattr(lifecycle_ctrl, "_parent_qobject", lambda: owner_widget)
    assert lifecycle_ctrl.export_current_project(target_path=out_zip) is True
    export_thread = getattr(export_host, "_project_export_thread", None)
    assert export_thread is None or export_thread.parent() is None
    assert _pump_until(
        lambda: getattr(export_host, "_project_export_thread", None) is None
        and out_zip.is_file()
    )
    assert getattr(export_host, "_project_export_worker", None) is None
    assert getattr(export_host, "_project_export_bridge", None) is None
    owner_widget.close()

    # 3. CsvConversionController delivers finished callback strictly on the GUI thread with unparented QThread
    json_dir = tmp_path / "preds"
    json_dir.mkdir()
    csv_out = tmp_path / "preds_tracking.csv"
    finished_threads: list[tuple[bool, object]] = []

    def _fake_convert(json_folder, csv_file, **_kwargs):
        Path(csv_file).write_text("frame\n0\n", encoding="utf-8")
        return str(csv_file)

    monkeypatch.setattr(labelme2csv, "convert_json_to_csv", _fake_convert)
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(lambda *_a, **_k: None),
    )

    csv_host = SimpleNamespace(fps=30.0)
    csv_ctrl = CsvConversionController(csv_host)

    orig_finish = csv_ctrl.on_csv_conversion_finished

    def _recording_finish(result=None) -> None:
        finished_threads.append(
            (QtCore.QThread.currentThread() == app.thread(), result)
        )
        orig_finish(result)

    csv_host._on_csv_conversion_finished = _recording_finish
    csv_ctrl.start_csv_conversion(json_dir, csv_out, include_tracked_output=False)
    started_thread = getattr(csv_host, "csv_thread", None)
    assert isinstance(started_thread, QtCore.QThread)
    assert started_thread.parent() is None
    assert _pump_until(
        lambda: len(finished_threads) == 1
        and getattr(csv_host, "csv_thread", None) is None
    )
    assert finished_threads == [(True, str(csv_out))]
    assert getattr(csv_host, "csv_worker", None) is None
    assert getattr(csv_host, "_csv_bridge", None) is None


def test_wave4_zero_parented_qthreads_and_premature_worker_delete_later_repo_wide() -> (
    None
):
    """AST-guard zero parented QThread(...) calls and zero premature non-QThread worker.deleteLater across annolid/."""
    import ast

    repo_root = Path(__file__).resolve().parents[1]
    vendored_prefixes = (
        "annolid/detector/countgd/",
        "annolid/detector/yolov5/",
        "annolid/segmentation/SAM/",
        "annolid/segmentation/cutie_vos/",
        "annolid/segmentation/yolact/",
        "annolid/segmentation/MEDIAR/",
        "annolid/depth/video_depth_anything/",
        "annolid/tracker/cowtracker/cowtracker/thirdparty/",
        "annolid/gui/assets/pdfjs/",
    )

    parented_qthreads: list[str] = []
    premature_worker_del: list[str] = []

    for py_path in sorted((repo_root / "annolid").rglob("*.py")):
        rel = py_path.relative_to(repo_root).as_posix()
        if any(rel.startswith(prefix) for prefix in vendored_prefixes):
            continue
        text = py_path.read_text(encoding="utf-8")
        if "QThread" not in text and "deleteLater" not in text:
            continue
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (
                (isinstance(func, ast.Attribute) and func.attr == "QThread")
                or (isinstance(func, ast.Name) and func.id == "QThread")
            ) and (node.args or node.keywords):
                parented_qthreads.append(f"{rel}:{node.lineno}")
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "connect"
                and isinstance(func.value, ast.Attribute)
                and func.value.attr.startswith("finished")
                and len(node.args) >= 1
                and isinstance(node.args[0], ast.Attribute)
                and node.args[0].attr == "deleteLater"
            ):
                sig_obj = ast.unparse(func.value.value)
                del_obj = ast.unparse(node.args[0].value)
                if (
                    sig_obj == del_obj
                    and "thread" not in sig_obj.lower()
                    and rel != "annolid/gui/controllers/inference_controller.py"
                ):
                    premature_worker_del.append(f"{rel}:{node.lineno}")

    assert parented_qthreads == [], (
        f"Found parented QThread(...) calls: {parented_qthreads}"
    )
    assert premature_worker_del == [], (
        f"Found premature non-QThread worker finished->deleteLater: {premature_worker_del}"
    )

    # Confirm the single allowed exception (`inference_controller.py`) actually uses a QThread subclass.
    from qtpy import QtCore

    from annolid.gui.controllers.inference_controller import InferenceWorker

    assert issubclass(InferenceWorker, QtCore.QThread)


def test_wave4_extracted_controllers_exports_ast_and_partial_hosts() -> None:
    """Verify Wave 4 controller lazy exports, sorted __all__, import hygiene, and partial-host safety."""
    import ast
    import importlib
    from types import SimpleNamespace

    from qtpy import QtWidgets

    from annolid.gui import controllers as controllers_pkg
    from annolid.gui.controllers import (
        ExportWorkflowController,
        PredictionFolderMonitorController,
        RasterLayerController,
        TrainingLauncherController,
    )
    from annolid.gui.controllers.export_workflow_controller import (
        _Glitter2ExportBridge,
        _QualityControlExportBridge,
    )
    from annolid.gui.mixins.prediction_progress_mixin import PredictionProgressMixin
    from annolid.gui.mixins.raster_layer_mixin import RasterLayerMixin
    from annolid.gui.mixins.training_workflow_mixin import TrainingWorkflowMixin
    from annolid.gui.mixins.workflow_actions_mixin import WorkflowActionsMixin

    repo_root = Path(__file__).resolve().parents[1]
    assert list(controllers_pkg.__all__) == sorted(controllers_pkg.__all__)
    for expected_name in (
        "ExportWorkflowController",
        "PredictionFolderMonitorController",
        "RasterLayerController",
        "TrainingLauncherController",
    ):
        assert expected_name in controllers_pkg.__all__

    forbidden_top_level = {"pandas", "matplotlib", "torch", "annolid.core.agent"}
    controller_modules = [
        "annolid.gui.controllers.export_workflow_controller",
        "annolid.gui.controllers.training_launcher_controller",
        "annolid.gui.controllers.prediction_folder_monitor_controller",
        "annolid.gui.controllers.raster_layer_controller",
    ]
    for mod_name in controller_modules:
        mod = importlib.import_module(mod_name)
        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        all_names = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        all_names = [elt.value for elt in node.value.elts]
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_top_level, mod_name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_top_level, mod_name
                assert not node.module.startswith("annolid.core.agent"), mod_name
        assert all_names is not None and all_names == sorted(all_names), mod_name
        assert list(mod.__all__) == all_names

    # Verify mixin properties resolve to the right controller instances
    class _ExportHost(WorkflowActionsMixin):
        pass

    class _TrainHost(TrainingWorkflowMixin):
        pass

    class _PredHost(PredictionProgressMixin):
        pass

    class _RasterHost(RasterLayerMixin):
        pass

    assert isinstance(
        _ExportHost().export_workflow_controller, ExportWorkflowController
    )
    assert isinstance(
        _TrainHost().training_launcher_controller, TrainingLauncherController
    )
    assert isinstance(
        _PredHost().prediction_folder_monitor_controller,
        PredictionFolderMonitorController,
    )
    assert isinstance(_RasterHost().raster_layer_controller, RasterLayerController)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # ExportWorkflowController bridges suppress callbacks after deactivate()
    qc_seen: list[tuple[object, ...]] = []
    qc_bridge = _QualityControlExportBridge(
        on_progress=lambda p, lbl: qc_seen.append(("p", p, lbl)),
        on_finished=lambda c, canc, err: qc_seen.append(("f", c, canc, err)),
    )
    qc_bridge.handle_progress(10, "frame_0.json")
    qc_bridge.deactivate()
    qc_bridge.handle_progress(20, "frame_1.json")
    qc_bridge.handle_finished(1, False, "")
    assert qc_seen == [("p", 10, "frame_0.json")]

    g2_seen: list[tuple[object, ...]] = []
    g2_bridge = _Glitter2ExportBridge(
        on_progress=lambda d, t, msg: g2_seen.append(("p", d, t, msg)),
        on_finished=lambda res, err: g2_seen.append(("f", res, err)),
    )
    g2_bridge.handle_progress(1, 5, "ok")
    g2_bridge.deactivate()
    g2_bridge.handle_progress(2, 5, "ignored")
    g2_bridge.handle_finished({"ok": True}, "")
    assert g2_seen == [("p", 1, 5, "ok")]

    # TrainingLauncherController partial host helpers
    train_ctrl = TrainingLauncherController(SimpleNamespace())
    assert train_ctrl._parent_widget() is None
    assert train_ctrl._tr("hello") == "hello"

    # PredictionFolderMonitorController partial host safety
    pred_host = SimpleNamespace(
        stop_prediction_flag=True,
        _prediction_progress_bar=None,
        _prediction_watcher=None,
        _prediction_watcher_timer=None,
        _prediction_store_watcher_timer=None,
        _prediction_folder_dir=None,
    )
    pred_ctrl = PredictionFolderMonitorController(pred_host)
    pred_ctrl.stop_prediction_folder_watcher()
    pred_ctrl.finalize_prediction_progress("done")
    assert pred_host.stop_prediction_flag is False

    # RasterLayerController partial host safety
    raster_ctrl = RasterLayerController(SimpleNamespace())
    assert raster_ctrl._get_records() == []
    assert raster_ctrl.remove_layer("nonexistent") is False
    assert raster_ctrl.rename_layer("nonexistent", "Renamed") is False
    assert raster_ctrl.translate_layer("nonexistent", 5.0, -3.0) is False
    assert (repo_root / "annolid" / "gui" / "controllers" / "__init__.py").is_file()


def test_wave4_decomposed_monolithic_functions_invariants_and_behavior(
    tmp_path: Path,
) -> None:
    """Verify Step 5 decomposed monolithic functions stay concise and preserve exact behavior."""
    import ast
    from types import SimpleNamespace

    import cv2
    import numpy as np
    from PIL import Image
    from qtpy import QtGui, QtWidgets

    from annolid.annotation import labelme2coco
    from annolid.gui.widgets.canvas_context_menu import build_canvas_context_menu
    from annolid.segmentation.body_parts_pose import estimate_body_frame_pose
    from annolid.sim2real.analyzer import analyze_example_videos

    repo_root = Path(__file__).resolve().parents[1]
    caps = {
        ("annolid/sim2real/analyzer.py", "analyze_example_videos"): 230,
        ("annolid/segmentation/body_parts_pose.py", "estimate_body_frame_pose"): 220,
        ("annolid/gui/widgets/canvas_context_menu.py", "build_canvas_context_menu"): 40,
        ("annolid/annotation/labelme2coco.py", "convert"): 230,
    }
    for (rel_path, fn_name), max_lines in caps.items():
        tree = ast.parse((repo_root / rel_path).read_text(encoding="utf-8"))
        fn_nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == fn_name
        ]
        assert len(fn_nodes) == 1, f"Missing {rel_path}::{fn_name}"
        loc = fn_nodes[0].end_lineno - fn_nodes[0].lineno + 1
        assert loc <= max_lines, (
            f"{rel_path}::{fn_name} grew to {loc} > {max_lines} LOC"
        )

    # 1. estimate_body_frame_pose on empty + elongated keypoint-oriented mask
    empty_pose = estimate_body_frame_pose(np.zeros((24, 32), dtype=bool))
    assert empty_pose.axial_vec == (1.0, 0.0)

    mask = np.zeros((48, 80), dtype=bool)
    mask[18:30, 12:68] = True
    pose = estimate_body_frame_pose(
        mask,
        keypoints_work={"nose": (64.0, 24.0), "tail_base": (16.0, 24.0)},
    )
    assert pose.axial_vec[0] > 0.95
    assert abs(pose.axial_vec[1]) < 0.2
    assert pose.aspect_ratio > 2.0
    assert np.isfinite(pose.u_map).all() and np.isfinite(pose.v_map).all()

    # 2. build_canvas_context_menu on lightweight stub canvas/window
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    canvas_widget = QtWidgets.QWidget()
    canvas_widget.selectedShapes = []
    canvas_widget.selectedShapesCopy = []
    canvas_widget._icon = lambda _name: QtGui.QIcon()
    canvas_widget._ensure_action_icon = lambda *_a, **_kw: None
    canvas_widget.cancelCurrentDrawing = lambda **_kw: None
    canvas_widget.isNegativeFrame = lambda: False

    edit_act = QtWidgets.QAction("Edit Polygons", canvas_widget)
    poly_act = QtWidgets.QAction("Create Polygons", canvas_widget)
    stub_window = SimpleNamespace(
        actions=SimpleNamespace(editMode=edit_act, createMode=poly_act),
        reset_sam3_session=lambda: None,
        toggleNegativeFrame=lambda: None,
    )
    menu = build_canvas_context_menu(canvas_widget, stub_window)
    action_texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert "Edit Polygons" in action_texts
    assert "Create Polygons" in action_texts
    assert "Reset SAM3 Session" in action_texts
    assert "Mark as Negative (Background) Frame" in action_texts
    canvas_widget.close()

    # 3. labelme2coco.convert in both segmentation and keypoints modes
    in_dir = tmp_path / "lm_in"
    in_dir.mkdir()
    for idx in range(2):
        img_name = f"frame_{idx:03d}.png"
        Image.fromarray(np.full((40, 50, 3), 120 + idx * 10, dtype=np.uint8)).save(
            in_dir / img_name
        )
        payload = {
            "version": "5.0.1",
            "flags": {},
            "imagePath": img_name,
            "imageData": None,
            "imageHeight": 40,
            "imageWidth": 50,
            "shapes": [
                {
                    "label": "mouse_1",
                    "group_id": 1,
                    "shape_type": "polygon",
                    "points": [[8.0, 8.0], [30.0, 8.0], [30.0, 28.0], [8.0, 28.0]],
                    "flags": {},
                },
                {
                    "label": "nose",
                    "group_id": 1,
                    "shape_type": "point",
                    "points": [[28.0, 18.0]],
                    "flags": {},
                },
                {
                    "label": "tail_base",
                    "group_id": 1,
                    "shape_type": "point",
                    "points": [[10.0, 18.0]],
                    "flags": {},
                },
            ],
        }
        (in_dir / f"frame_{idx:03d}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    seg_out = tmp_path / "coco_seg"
    seg_events = list(
        labelme2coco.convert(
            str(in_dir), str(seg_out), labels_file=None, output_mode="segmentation"
        )
    )
    assert seg_events and seg_events[-1][0] == 100
    assert (seg_out / "train" / "annotations.json").is_file()
    assert (seg_out / "valid" / "annotations.json").is_file()
    assert (seg_out / "data.yaml").is_file()

    kp_out = tmp_path / "coco_kp"
    kp_events = list(
        labelme2coco.convert(
            str(in_dir), str(kp_out), labels_file=None, output_mode="keypoints"
        )
    )
    assert kp_events and kp_events[-1][0] == 100
    kp_train = json.loads(
        (kp_out / "train" / "annotations.json").read_text(encoding="utf-8")
    )
    assert kp_train["categories"][0]["keypoints"] == ["nose", "tail_base"]

    # 4. analyze_example_videos on a synthetic mouse image directory
    frames_dir = tmp_path / "mouse_arena_frames"
    frames_dir.mkdir()
    for i in range(4):
        img = np.full((64, 80, 3), 180, dtype=np.uint8)
        cv2.circle(img, (20 + i * 10, 32), 7, (30, 30, 30), -1)
        cv2.imwrite(str(frames_dir / f"f_{i:03d}.png"), img)
    analysis_out = tmp_path / "analysis_out"
    profile = analyze_example_videos(
        [frames_dir],
        species_hint="mouse",
        output_dir=analysis_out,
        max_samples_per_video=4,
    )
    assert profile.species == "mouse"
    assert profile.sampled_frames == 4
    assert (analysis_out / "reference_background.png").is_file()
    assert (analysis_out / "example_samples.png").is_file()
    assert (analysis_out / "sampled_frames_manifest.json").is_file()


def test_wave5_zero_functions_at_or_above_500_loc_repo_wide() -> None:
    """AST-guard zero functions/methods >= 500 LOC across all non-vendored annolid/."""
    import ast

    repo_root = Path(__file__).resolve().parents[1]
    vendored_prefixes = (
        "annolid/detector/countgd/",
        "annolid/detector/yolov5/",
        "annolid/segmentation/SAM/",
        "annolid/segmentation/cutie_vos/",
        "annolid/segmentation/yolact/",
        "annolid/segmentation/MEDIAR/",
        "annolid/depth/video_depth_anything/",
        "annolid/tracker/cowtracker/cowtracker/thirdparty/",
        "annolid/gui/assets/pdfjs/",
    )

    oversized: list[str] = []
    for py_path in sorted((repo_root / "annolid").rglob("*.py")):
        rel = py_path.relative_to(repo_root).as_posix()
        if any(rel.startswith(prefix) for prefix in vendored_prefixes):
            continue
        text = py_path.read_text(encoding="utf-8")
        if text.count("\n") + 1 < 500:
            continue
        tree = ast.parse(text, filename=rel)
        stack: list[ast.AST] = list(tree.body)
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                loc = node.end_lineno - node.lineno + 1
                if loc >= 500:
                    oversized.append(f"{rel}:{node.lineno}::{node.name} ({loc} LOC)")
                stack.extend(node.body)
            else:
                for attr in ("body", "orelse", "finalbody", "handlers", "cases"):
                    children = getattr(node, attr, None)
                    if isinstance(children, list):
                        stack.extend(children)

    assert oversized == [], f"Found functions >= 500 LOC: {oversized}"


def test_wave5_dino_patch_service_and_progressing_dialog_thread_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DinoPatchSimilarityService, DinoPCAMapService, and ProgressingWindow retire unparented QThreads cleanly."""
    import time

    from PIL import Image
    from qtpy import QtCore, QtWidgets

    from annolid.gui import dino_patch_service as dps_mod
    from annolid.gui.widgets.progressing_dialog import ProgressingWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    def _pump_until(pred, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if pred():
                return True
            time.sleep(0.01)
        app.processEvents()
        return bool(pred())

    def _boom_extractor(*_a, **_kw):
        raise RuntimeError("synthetic extractor failure")

    monkeypatch.setattr(dps_mod, "_get_or_create_extractor", _boom_extractor)

    # 1. DinoPatchSimilarityService delivers error on GUI thread and clears thread refs
    patch_errors: list[tuple[bool, str]] = []
    patch_svc = dps_mod.DinoPatchSimilarityService()
    patch_svc.error.connect(
        lambda msg: patch_errors.append(
            (QtCore.QThread.currentThread() == app.thread(), str(msg))
        )
    )
    img = Image.new("RGB", (16, 16), (120, 130, 140))
    assert patch_svc.request(
        dps_mod.DinoPatchRequest(image=img, click_xy=(8, 8), model_name="fake-dino")
    )
    assert patch_svc._thread is None or patch_svc._thread.parent() is None
    assert _pump_until(lambda: len(patch_errors) == 1 and patch_svc._thread is None)
    assert patch_errors[0][0] is True
    assert "synthetic extractor failure" in patch_errors[0][1]
    patch_svc.close()

    # 2. DinoPCAMapService delivers error on GUI thread and clears thread refs
    pca_errors: list[tuple[bool, str]] = []
    pca_svc = dps_mod.DinoPCAMapService()
    pca_svc.error.connect(
        lambda msg: pca_errors.append(
            (QtCore.QThread.currentThread() == app.thread(), str(msg))
        )
    )
    assert pca_svc.request(dps_mod.DinoPCARequest(image=img, model_name="fake-dino"))
    assert pca_svc._thread is None or pca_svc._thread.parent() is None
    assert _pump_until(lambda: len(pca_errors) == 1 and pca_svc._thread is None)
    assert pca_errors[0][0] is True
    pca_svc.close()

    # 3. ProgressingWindow retires its unparented QThread cleanly on close
    dlg = ProgressingWindow(iter([(25, "step 1"), (100, "done")]))
    try:
        assert dlg.runner_thread is not None
        assert dlg.runner_thread.parent() is None
        dlg.close()
        assert dlg.runner_thread is None
        assert dlg.runner is None
    finally:
        dlg.stop_runner()
        dlg.deleteLater()


def test_wave5_canvas_enrichment_and_frame_playback_controllers_and_decompositions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave 5 controllers (exports, AST, partial hosts) and decomposed pipeline functions."""
    import ast
    import importlib
    from types import SimpleNamespace

    import pandas as pd

    from annolid.behavior.qc import validate_behavior_events
    from annolid.core.agent.security_audit import run_agent_security_audit
    from annolid.gui import controllers as controllers_pkg
    from annolid.gui.controllers import (
        CanvasEnrichmentController,
        FramePlaybackController,
    )
    from annolid.gui.mixins.canvas_workflow_mixin import CanvasWorkflowMixin
    from annolid.gui.mixins.frame_playback_mixin import FramePlaybackMixin
    from annolid.postprocessing.kinematics_stats import analyze_kinematics

    assert list(controllers_pkg.__all__) == sorted(controllers_pkg.__all__)
    for expected_name in ("CanvasEnrichmentController", "FramePlaybackController"):
        assert expected_name in controllers_pkg.__all__

    forbidden_top_level = {"pandas", "matplotlib", "torch", "annolid.core.agent"}
    for mod_name in (
        "annolid.gui.controllers.canvas_enrichment_controller",
        "annolid.gui.controllers.frame_playback_controller",
    ):
        mod = importlib.import_module(mod_name)
        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        all_names = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        all_names = [elt.value for elt in node.value.elts]
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_top_level, mod_name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_top_level, mod_name
                assert not node.module.startswith("annolid.core.agent"), mod_name
        assert all_names is not None and all_names == sorted(all_names), mod_name
        assert list(mod.__all__) == all_names

    # Mixin properties and partial-host safety
    class _CanvasHost(CanvasWorkflowMixin):
        pass

    class _PlaybackHost(FramePlaybackMixin):
        pass

    assert isinstance(
        _CanvasHost().canvas_enrichment_controller, CanvasEnrichmentController
    )
    assert isinstance(
        _PlaybackHost().frame_playback_controller, FramePlaybackController
    )

    bc_host = SimpleNamespace(
        video_file=str(tmp_path / "clip.mp4"),
        video_brightness_contrast_values={},
        settings=None,
    )
    canvas_ctrl = CanvasEnrichmentController(bc_host)
    assert canvas_ctrl.get_video_brightness_contrast_values() == (0, 0)
    canvas_ctrl.set_video_brightness_contrast_values(25, -15)
    assert canvas_ctrl.get_video_brightness_contrast_values() == (25, -15)

    pb_host = SimpleNamespace(
        frame_number=5,
        _last_rendered_token=(2, 10),
        frame_loader=SimpleNamespace(current_generation=2),
    )
    pb_ctrl = FramePlaybackController(pb_host)
    assert pb_ctrl.is_stale_frame_token((1, 99)) is True
    assert pb_ctrl.is_stale_frame_token((2, 9)) is True
    assert pb_ctrl.is_stale_frame_token((2, 11)) is False
    assert pb_ctrl.frame_image_path(5) == Path()
    pb_ctrl.on_frame_load_error(5, "decode glitch", generation=2, request_seq=12)

    # Decomposed behavior QC round-trip
    qc_report = validate_behavior_events(
        [
            {
                "Recording time": "0.0",
                "Subject": "m1",
                "Behavior": "groom",
                "Event": "start",
            },
            {
                "Recording time": "1.0",
                "Subject": "m1",
                "Behavior": "groom",
                "Event": "stop",
            },
            {
                "Recording time": "1.0",
                "Subject": "m1",
                "Behavior": "groom",
                "Event": "start",
            },
            {
                "Recording time": "2.5",
                "Subject": "m1",
                "Behavior": "groom",
                "Event": "stop",
            },
            {
                "Recording time": "3.0",
                "Subject": "m1",
                "Behavior": "rear",
                "Event": "stop",
            },
        ]
    )
    assert qc_report.valid_interval_count == 2
    assert any(issue.code == "orphan_state_end" for issue in qc_report.issues)

    # Decomposed kinematics analysis round-trip
    track_csv = tmp_path / "demo_tracking.csv"
    rows = []
    for f in range(10):
        rows.append(
            {
                "frame_number": f,
                "instance_name": "mouse_a",
                "cx": float(10 + f * 5),
                "cy": 20.0,
                "x1": float(5 + f * 5),
                "y1": 15.0,
                "x2": float(15 + f * 5),
                "y2": 25.0,
            }
        )
        rows.append(
            {
                "frame_number": f,
                "instance_name": "mouse_b",
                "cx": float(12 + f * 5),
                "cy": 22.0,
                "x1": float(7 + f * 5),
                "y1": 17.0,
                "x2": float(17 + f * 5),
                "y2": 27.0,
            }
        )
    pd.DataFrame(rows).to_csv(track_csv, index=False)
    kin = analyze_kinematics(track_csv, fps=10.0)
    assert len(kin.instances) == 2
    assert len(kin.pairwise) == 1
    assert kin.pairwise[0].close_contact_frames == 10

    # Decomposed agent security audit round-trip in isolated HOME
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_dir = tmp_path / ".annolid" / "agent"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "config.json"
    cfg_file.write_text("{}", encoding="utf-8")
    audit = run_agent_security_audit(config_path=cfg_file, fix=False)
    assert audit["status"] in {"ok", "warning"}
    assert "findings" in audit and "resolved_tool_policy" in audit


def test_wave5_residual_risk_fixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave 5 residual-risk fixes across DINO services, ProgressingWindow, and Wave 4-5 controllers."""
    import time
    from types import SimpleNamespace

    import pandas as pd
    from PIL import Image
    from qtpy import QtCore, QtGui, QtWidgets

    from annolid.gui import dino_patch_service as dps_mod
    from annolid.gui.controllers.canvas_enrichment_controller import (
        CanvasEnrichmentController,
    )
    from annolid.gui.controllers.dino import DinoController
    from annolid.gui.controllers.frame_playback_controller import (
        FramePlaybackController,
    )
    from annolid.gui.controllers.prediction_folder_monitor_controller import (
        PredictionFolderMonitorController,
    )
    from annolid.gui.mixins.lifecycle_mixin import LifecycleMixin
    from annolid.gui.widgets.progressing_dialog import ProgressingWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    def _pump_until(pred, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if pred():
                return True
            time.sleep(0.01)
        app.processEvents()
        return bool(pred())

    # 1. DINO services allow synchronous chained request() inside error callback
    #    without spurious is_busy() drops, and DinoController + LifecycleMixin close them.
    call_counter = {"n": 0}

    def _counting_boom(*_a, **_kw):
        call_counter["n"] += 1
        raise RuntimeError(f"boom-{call_counter['n']}")

    monkeypatch.setattr(dps_mod, "_get_or_create_extractor", _counting_boom)
    img = Image.new("RGB", (16, 16), (80, 90, 100))

    patch_svc = dps_mod.DinoPatchSimilarityService()
    patch_errors: list[str] = []
    patch_chain_accepted: list[bool] = []

    def _on_patch_err(msg: str) -> None:
        patch_errors.append(msg)
        if len(patch_errors) == 1:
            patch_chain_accepted.append(
                patch_svc.request(
                    dps_mod.DinoPatchRequest(
                        image=img, click_xy=(4, 4), model_name="fake-dino"
                    )
                )
            )

    patch_svc.error.connect(_on_patch_err)
    assert patch_svc.request(
        dps_mod.DinoPatchRequest(image=img, click_xy=(8, 8), model_name="fake-dino")
    )
    assert _pump_until(
        lambda: len(patch_errors) == 2
        and patch_svc._thread is None
        and not patch_svc.is_busy()
    )
    assert patch_chain_accepted == [True]
    patch_svc.close()

    pca_svc = dps_mod.DinoPCAMapService()
    pca_errors: list[str] = []
    pca_chain_accepted: list[bool] = []

    def _on_pca_err(msg: str) -> None:
        pca_errors.append(msg)
        if len(pca_errors) == 1:
            pca_chain_accepted.append(
                pca_svc.request(
                    dps_mod.DinoPCARequest(image=img, model_name="fake-dino")
                )
            )

    pca_svc.error.connect(_on_pca_err)
    assert pca_svc.request(dps_mod.DinoPCARequest(image=img, model_name="fake-dino"))
    assert _pump_until(
        lambda: len(pca_errors) == 2
        and pca_svc._thread is None
        and not pca_svc.is_busy()
    )
    assert pca_chain_accepted == [True]
    pca_svc.close()

    closed_services: list[str] = []
    dino_ctrl = DinoController(SimpleNamespace())
    monkeypatch.setattr(
        dino_ctrl.patch_similarity_service,
        "close",
        lambda: closed_services.append("patch"),
    )
    monkeypatch.setattr(
        dino_ctrl.pca_map_service,
        "close",
        lambda: closed_services.append("pca"),
    )
    dino_ctrl.close()
    assert closed_services == ["patch", "pca"]

    lifecycle_closed: list[str] = []

    class _LifecycleStub(LifecycleMixin):
        def __init__(self) -> None:
            self.dino_controller = SimpleNamespace(
                close=lambda: lifecycle_closed.append("dino")
            )
            self.video_loader = None
            self.frame_loader = None
            self.audio_loader = None
            self.label_list_thread = None
            self.seg_pred_thread = None
            self.train_thread = None
            self.csv_thread = None
            self.active_threads = []

    _LifecycleStub().clean_up()
    assert lifecycle_closed == ["dino"]

    # 2. ProgressingWindow catches raising generators, shows an Error row, retires
    #    its thread automatically on finish, and clear_running does not re-run.
    run_count = {"n": 0}

    def _failing_gen():
        run_count["n"] += 1
        yield (10, "started")
        raise RuntimeError("synthetic job crash")

    dlg = ProgressingWindow(_failing_gen())
    try:
        err_msgs: list[str] = []
        if dlg.runner is not None:
            dlg.runner.error.connect(err_msgs.append)
        assert _pump_until(
            lambda: dlg.runner_thread is None
            and any(
                dlg.results.item(r, 0) is not None
                and dlg.results.item(r, 0).text() == "Error"
                for r in range(dlg.results.rowCount())
            )
        )
        error_rows = [
            dlg.results.item(r, 1).text()
            for r in range(dlg.results.rowCount())
            if dlg.results.item(r, 0) is not None
            and dlg.results.item(r, 0).text() == "Error"
        ]
        assert any("synthetic job crash" in text for text in error_rows)
        dlg.clear_running()
        app.processEvents()
        assert dlg.results.rowCount() == 0
        assert run_count["n"] == 1
    finally:
        dlg.stop_runner()
        dlg.close()
        dlg.deleteLater()
        app.processEvents()

    # 3. Destroyed QWidget hosts never raise RuntimeError in delayed callbacks.
    dead_canvas_win = QtWidgets.QWidget()
    canvas_ctrl_dead = CanvasEnrichmentController(dead_canvas_win)
    dead_canvas_win.deleteLater()
    app.processEvents()
    canvas_ctrl_dead.run_cold_store_enrichment_fallback(
        token="tok", frame_number=0, filename="frame_0.png"
    )
    canvas_ctrl_dead.apply_pending_initial_store_enrichment()
    canvas_ctrl_dead.run_scheduled_scrub_enrichment(
        token="tok", frame_number=0, filename=Path("frame_0.png"), qimage=QtGui.QImage()
    )
    canvas_ctrl_dead.run_scheduled_frame_enrichment(
        token="tok", frame_number=0, filename=Path("frame_0.png"), qimage=QtGui.QImage()
    )

    dead_pb_win = QtWidgets.QWidget()
    pb_ctrl_dead = FramePlaybackController(dead_pb_win)
    dead_pb_win.deleteLater()
    app.processEvents()
    pb_ctrl_dead.on_seek_status_timeout()
    pb_ctrl_dead.on_frame_seek_progress(5, 2, 2000)
    pb_ctrl_dead.on_frame_loaded(5, QtGui.QImage())
    pb_ctrl_dead.on_frame_load_error(5, "err")

    dead_pred_win = QtWidgets.QWidget()
    pred_ctrl_dead = PredictionFolderMonitorController(dead_pred_win)
    dead_pred_win.deleteLater()
    app.processEvents()
    pred_ctrl_dead.force_stop_prediction_thread()
    pred_ctrl_dead.cleanup_prediction_worker()
    pred_ctrl_dead.finalize_prediction_progress("after destroy")
    pred_ctrl_dead.handle_prediction_folder_change()

    # 4. Partial-host safety in CanvasEnrichmentController and FramePlaybackController
    #    plus non-int playback index guard in FramePlaybackController.on_frame_loaded.
    minimal_canvas_host = SimpleNamespace()
    minimal_canvas_ctrl = CanvasEnrichmentController(minimal_canvas_host)
    minimal_canvas_ctrl.image_to_canvas(
        QtGui.QImage(4, 4, QtGui.QImage.Format_RGB888), tmp_path / "f0.png", 0
    )
    assert minimal_canvas_host._last_rendered_frame_number == 0
    assert (
        minimal_canvas_ctrl.run_fast_annotation_enrichment(
            frame_number=0, filename=tmp_path / "f0.png"
        )
        is False
    )

    rendered: list[int] = []
    pb_non_int_host = SimpleNamespace(
        frame_number="bad-current",
        isPlaying=True,
        image_to_canvas=lambda _img, _path, idx: rendered.append(idx),
    )
    pb_non_int_ctrl = FramePlaybackController(pb_non_int_host)
    valid_qimg = QtGui.QImage(4, 4, QtGui.QImage.Format_RGB888)
    valid_qimg.fill(QtCore.Qt.black)
    pb_non_int_ctrl.on_frame_loaded(7, valid_qimg)
    assert rendered == [7]
    pb_non_int_ctrl.on_frame_loaded("bad-frame", valid_qimg)
    assert rendered == [7]

    partial_pb_ctrl = FramePlaybackController(SimpleNamespace(isPlaying=False))
    partial_pb_ctrl.toggle_play()
    partial_pb_ctrl_playing = FramePlaybackController(SimpleNamespace(isPlaying=True))
    partial_pb_ctrl_playing.toggle_play()

    dlc_cols = pd.MultiIndex.from_tuples(
        [
            ("scorer", "nose", "x"),
            ("scorer", "nose", "y"),
            ("scorer", "nose", "likelihood"),
        ],
        names=["scorer", "bodyparts", "coords"],
    )
    dlc_df = pd.DataFrame([[10.0, 20.0, 0.9]], index=[0], columns=dlc_cols)
    FramePlaybackController(
        SimpleNamespace(_df_deeplabcut=dlc_df)
    ).load_deeplabcut_results(0)
