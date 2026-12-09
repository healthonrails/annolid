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
