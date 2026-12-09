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
