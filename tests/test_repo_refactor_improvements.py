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
    assert len(gui_router._COMMAND_DISPATCH) == 62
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
