import json
import os
import subprocess
import sys
import threading

import pytest

from annolid.utils.annotation_store import AnnotationStore, load_labelme_json


def _append_dummy_record(store: AnnotationStore, frame: int) -> None:
    store.append_frame(
        {
            "frame": frame,
            "shapes": [],
            "flags": {},
            "imagePath": "",
            "imageHeight": 1,
            "imageWidth": 1,
        }
    )


def test_remove_frames_after_prunes_future_frames(tmp_path):
    frame_path = tmp_path / "clip" / "clip_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)

    for frame in range(5):
        _append_dummy_record(store, frame)

    removed = store.remove_frames_after(2)
    assert removed == 2
    assert set(store.iter_frames()) == {0, 1, 2}


def test_remove_frames_after_respects_protected_frames(tmp_path):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)

    for frame in range(7):
        _append_dummy_record(store, frame)

    removed = store.remove_frames_after(3, protected_frames={5})
    assert removed == 2  # frames 4 and 6 removed, 5 preserved
    assert set(store.iter_frames()) == {0, 1, 2, 3, 5}


def test_legacy_store_rows_skip_manual_seed_frames(tmp_path):
    results_dir = tmp_path / "mouse"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "mouse_000000000.png").write_bytes(b"")
    (results_dir / "mouse_000000000.json").write_text(
        json.dumps({"version": "annolid", "shapes": []}),
        encoding="utf-8",
    )
    store = AnnotationStore(results_dir / "mouse_annotations.ndjson")
    store.store_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {"shapes": [{"label": "box"}], "imageHeight": 1, "imageWidth": 1}
                ),
                json.dumps(
                    {"shapes": [{"label": "box"}], "imageHeight": 1, "imageWidth": 1}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert set(store.iter_frames()) == {1, 2}
    assert store.get_frame(0) is None
    assert store.get_frame(1)["shapes"][0]["label"] == "box"
    assert store.get_frame(2)["shapes"][0]["label"] == "box"
    migrated_rows = [
        json.loads(line)
        for line in store.store_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["frame"] for row in migrated_rows] == [1, 2]


def test_update_frame_rewrites_legacy_store_using_inferred_frames(tmp_path):
    results_dir = tmp_path / "mouse"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "mouse_000000000.png").write_bytes(b"")
    (results_dir / "mouse_000000000.json").write_text(
        json.dumps({"version": "annolid", "shapes": []}),
        encoding="utf-8",
    )
    store = AnnotationStore(results_dir / "mouse_annotations.ndjson")
    store.store_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "shapes": [{"label": "teaball"}],
                        "imageHeight": 1,
                        "imageWidth": 1,
                    }
                ),
                json.dumps(
                    {"shapes": [{"label": "mouse"}], "imageHeight": 1, "imageWidth": 1}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    store.update_frame(
        2,
        {
            "version": "annolid",
            "flags": {},
            "shapes": [{"label": "box"}],
            "imagePath": None,
            "imageData": None,
            "imageHeight": 1,
            "imageWidth": 1,
            "caption": None,
            "otherData": {},
        },
    )

    rows = [
        json.loads(line)
        for line in store.store_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["frame"] for row in rows] == [1, 2]
    assert rows[0]["shapes"][0]["label"] == "teaball"
    assert rows[1]["shapes"][0]["label"] == "box"


def test_update_frames_rewrites_multiple_records_once(tmp_path, monkeypatch):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    for frame in range(4):
        _append_dummy_record(store, frame)

    writes = {"count": 0}
    original_write_lines = store._write_lines_atomically

    def _counting_write_lines(lines):
        writes["count"] += 1
        original_write_lines(lines)

    monkeypatch.setattr(store, "_write_lines_atomically", _counting_write_lines)

    store.update_frames(
        {
            1: {"version": "annolid", "shapes": [{"label": "a"}]},
            3: {"version": "annolid", "shapes": [{"label": "b"}]},
        }
    )

    assert writes["count"] == 1
    assert store.get_frame(1)["frame"] == 1
    assert store.get_frame(1)["shapes"][0]["label"] == "a"
    assert store.get_frame(3)["frame"] == 3
    assert store.get_frame(3)["shapes"][0]["label"] == "b"


def test_get_frame_uses_cache_without_rerunning_migration(tmp_path, monkeypatch):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    store.store_path.write_text(
        json.dumps(
            {
                "frame": 0,
                "shapes": [{"label": "mouse"}],
                "imageHeight": 1,
                "imageWidth": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    calls = {"count": 0}

    def _count_migration():
        calls["count"] += 1

    monkeypatch.setattr(store, "_ensure_explicit_frame_metadata", _count_migration)

    assert store.get_frame(0)["shapes"][0]["label"] == "mouse"
    assert store.get_frame(0)["shapes"][0]["label"] == "mouse"
    assert calls["count"] == 1


def test_legacy_store_migration_falls_back_to_memory_on_permission_error(
    tmp_path, monkeypatch
):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    store.store_path.write_text(
        json.dumps(
            {
                "shapes": [{"label": "mouse"}],
                "imageHeight": 1,
                "imageWidth": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def _deny_replace(_lines):
        raise PermissionError("locked")

    monkeypatch.setattr(store, "_write_lines_atomically", _deny_replace)

    record = store.get_frame(0)
    assert record is not None
    assert record["frame"] == 0
    assert record["shapes"][0]["label"] == "mouse"


def test_load_labelme_json_prefers_fast_single_frame_lookup(tmp_path, monkeypatch):
    frame_path = tmp_path / "video" / "video_000000007.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    for frame in range(20):
        _append_dummy_record(store, frame)

    def _fail_full_parse(_frame):
        raise AssertionError("Full-store get_frame should not be required here.")

    monkeypatch.setattr(AnnotationStore, "get_frame", _fail_full_parse)

    payload = load_labelme_json(frame_path)
    assert isinstance(payload, dict)
    assert payload.get("shapes") == []
    assert payload.get("imageHeight") == 1
    assert payload.get("imageWidth") == 1


def test_get_frame_fast_returns_latest_appended_record_without_full_parse(
    tmp_path, monkeypatch
):
    frame_path = tmp_path / "video" / "video_000000005.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    store.append_frame(
        {
            "frame": 5,
            "shapes": [{"label": "old"}],
            "flags": {},
            "imagePath": "",
            "imageHeight": 1,
            "imageWidth": 1,
        }
    )
    store.append_frame(
        {
            "frame": 5,
            "shapes": [{"label": "new"}],
            "flags": {},
            "imagePath": "",
            "imageHeight": 1,
            "imageWidth": 1,
        }
    )
    AnnotationStore._CACHE.pop(store.store_path, None)

    def _fail_full_parse(_force_reload=False):
        raise AssertionError("Single-frame lookup should not parse all records.")

    monkeypatch.setattr(store, "_load_records", _fail_full_parse)

    record = store.get_frame_fast(5)

    assert record is not None
    assert record["shapes"][0]["label"] == "new"


def test_get_frames_fast_reads_many_records_in_one_scan(tmp_path, monkeypatch):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    for frame in range(20):
        _append_dummy_record(store, frame)

    def _fail_full_parse(_force_reload=False):
        raise AssertionError("Bulk lookup should not require full-store parsing.")

    monkeypatch.setattr(store, "_load_records", _fail_full_parse)

    records = store.get_frames_fast([3, 7, 12])

    assert sorted(records) == [3, 7, 12]
    assert all(record["imageHeight"] == 1 for record in records.values())


def test_iter_frame_numbers_fast_avoids_full_record_parse(tmp_path, monkeypatch):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    for frame in range(5):
        _append_dummy_record(store, frame)
    AnnotationStore._CACHE.pop(store.store_path, None)

    def _fail_load_records(_force_reload=False):
        raise AssertionError("Frame-number scan should not parse full records.")

    monkeypatch.setattr(store, "_load_records", _fail_load_records)

    assert set(store.iter_frame_numbers_fast()) == {0, 1, 2, 3, 4}


def test_append_frame_handles_fast_scan_only_cache_state(tmp_path):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    _append_dummy_record(store, 0)

    # Prime fast-scan cache without building full `records` cache.
    assert store.get_frame_fast(0) is not None

    # Appending should not fail even when cache entry lacks a `records` dict.
    _append_dummy_record(store, 1)
    cached = AnnotationStore._CACHE.get(store.store_path) or {}
    offsets = cached.get("latest_frame_offsets") or {}
    assert 1 in offsets
    assert store.get_frame_fast(1) is not None


def test_append_frame_avoids_full_record_cache_growth_for_uncached_frames(tmp_path):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    _append_dummy_record(store, 0)

    # Prime the lightweight offset cache and cache only frame 0's full payload.
    assert store.get_frame_fast(0) is not None

    for frame in range(1, 50):
        _append_dummy_record(store, frame)

    cached = AnnotationStore._CACHE.get(store.store_path) or {}
    offsets = cached.get("latest_frame_offsets") or {}
    latest_cache = cached.get("latest_frame_cache") or {}
    assert set(range(50)).issubset(offsets)
    assert set(latest_cache) == {0}

    # The uncached appended frame remains retrievable through the offset index.
    assert store.get_frame_fast(49) is not None


def test_append_frame_invalidates_stale_fast_offset_cache(tmp_path):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    _append_dummy_record(store, 0)

    # Prime fast-scan cache, then simulate another process rewriting the store.
    assert store.get_frame_fast(0) is not None
    store.store_path.write_text(
        json.dumps(
            {
                "frame": 0,
                "shapes": [{"label": "external"}],
                "flags": {},
                "imagePath": "",
                "imageHeight": 1,
                "imageWidth": 1,
            },
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )

    _append_dummy_record(store, 1)

    assert store.store_path not in AnnotationStore._CACHE
    frame_zero = store.get_frame_fast(0)
    assert frame_zero is not None
    assert frame_zero["shapes"][0]["label"] == "external"
    assert store.get_frame_fast(1) is not None


def test_append_frame_updates_complete_cache_without_copying_records(tmp_path):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    for frame in range(3):
        _append_dummy_record(store, frame)

    records = store._load_records()
    records_id = id(records)

    _append_dummy_record(store, 3)

    cached = AnnotationStore._CACHE.get(store.store_path) or {}
    assert id(cached.get("records")) == records_id
    assert set(store.iter_frames()) == {0, 1, 2, 3}


def test_get_frame_handles_fast_scan_only_cache_state(tmp_path):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    _append_dummy_record(store, 0)

    # Prime fast-scan cache without building full `records` cache.
    assert store.get_frame_fast(0) is not None
    cached = AnnotationStore._CACHE.get(store.store_path) or {}
    assert "records" not in cached

    # Full lookup should gracefully treat this as stale cache and reload records.
    loaded = store.get_frame(0)
    assert loaded is not None
    assert loaded.get("frame") == 0


def test_append_after_fast_scan_keeps_full_get_frame_consistent(tmp_path):
    frame_path = tmp_path / "video" / "video_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)
    _append_dummy_record(store, 0)

    # Prime the fast-scan cache shape first.
    assert store.get_frame_fast(0) is not None

    # Append another frame after fast-scan cache has been created.
    _append_dummy_record(store, 1)

    # Full get_frame path must still return both frames, not just the appended one.
    frame0 = store.get_frame(0)
    frame1 = store.get_frame(1)
    assert frame0 is not None and int(frame0.get("frame")) == 0
    assert frame1 is not None and int(frame1.get("frame")) == 1


def test_prune_explicit_store_uses_frame_metadata_without_full_json_decode(
    tmp_path,
    monkeypatch,
):
    store_path = tmp_path / "video_annotations.ndjson"
    store_path.write_text(
        "\n".join(
            [
                '{"frame":1,"shapes":[{"label":"a"}]}',
                '{"frame":2,"shapes":[{"label":"b"}]}',
                '{"frame":3,"shapes":[{"label":"c"}]}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    store = AnnotationStore(store_path)

    monkeypatch.setattr(
        "annolid.utils.annotation_store.json.loads",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("unambiguous frame rows must not be fully decoded")
        ),
    )

    assert store.remove_frames_after(1) == 2
    assert store_path.read_text(encoding="utf-8") == (
        '{"frame":1,"shapes":[{"label":"a"}]}\n'
    )


def test_prune_ambiguous_nested_frame_uses_top_level_frame(tmp_path):
    store_path = tmp_path / "video_annotations.ndjson"
    store_path.write_text(
        '{"shapes":[{"frame":999}],"frame":1}\n{"shapes":[{"frame":1}],"frame":999}\n',
        encoding="utf-8",
    )
    store = AnnotationStore(store_path)

    assert store.remove_frames_after(10) == 1
    assert store_path.read_text(encoding="utf-8") == (
        '{"shapes":[{"frame":999}],"frame":1}\n'
    )


def test_prune_unusual_top_level_frame_layout_falls_back_safely(tmp_path):
    store_path = tmp_path / "video_annotations.ndjson"
    store_path.write_text(
        '{"shapes":[],"frame":1,"flags":{}}\n{"shapes":[],"frame":99,"flags":{}}\n',
        encoding="utf-8",
    )
    store = AnnotationStore(store_path)

    assert store.remove_frames_after(10) == 1
    assert store_path.read_text(encoding="utf-8") == (
        '{"shapes":[],"frame":1,"flags":{}}\n'
    )


def test_append_frames_and_put_frame_apis_and_stats(tmp_path):
    frame_path = tmp_path / "clip" / "clip_000000000.json"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(frame_path)

    written = store.append_frames(
        [
            {"frame": 0, "shapes": [{"label": "a"}], "imageHeight": 1, "imageWidth": 1},
            {"frame": 1, "shapes": [{"label": "b"}], "imageHeight": 1, "imageWidth": 1},
        ]
    )
    assert written == 2
    assert store.has_frame_fast(0)
    assert store.has_frame_fast(1)
    assert not store.has_frame_fast(2)

    store.put_frame(
        1,
        {"shapes": [{"label": "b_updated"}], "imageHeight": 1, "imageWidth": 1},
    )
    assert (
        store.put_frames(
            {
                2: {"shapes": [{"label": "c"}], "imageHeight": 1, "imageWidth": 1},
                0: {
                    "shapes": [{"label": "a_updated"}],
                    "imageHeight": 1,
                    "imageWidth": 1,
                },
            }
        )
        == 2
    )

    assert store.get_frame_fast(0)["shapes"][0]["label"] == "a_updated"
    assert store.get_frame_fast(1)["shapes"][0]["label"] == "b_updated"
    assert store.get_frame_fast(2)["shapes"][0]["label"] == "c"
    assert set(store.iter_records().keys()) == {0, 1, 2}

    metrics = store.stats()
    assert metrics["exists"] is True
    assert metrics["unique_frames"] == 3
    assert metrics["total_lines"] == 5
    assert metrics["redundant_lines"] == 2


def test_append_frame_recovers_missing_trailing_newline(tmp_path):
    store_path = tmp_path / "clip_annotations.ndjson"
    store_path.write_text(
        '{"frame":0,"shapes":[{"label":"first"}],"imageHeight":1,"imageWidth":1}',
        encoding="utf-8",
    )
    store = AnnotationStore(store_path)

    store.append_frame(
        {
            "frame": 1,
            "shapes": [{"label": "second"}],
            "imageHeight": 1,
            "imageWidth": 1,
        }
    )

    lines = store_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["frame"] == 0
    assert json.loads(lines[1])["frame"] == 1
    assert store.get_frame_fast(0)["shapes"][0]["label"] == "first"
    assert store.get_frame_fast(1)["shapes"][0]["label"] == "second"


def test_fast_paths_handle_nested_frame_key_accurately(tmp_path):
    store_path = tmp_path / "nested_annotations.ndjson"
    store_path.write_text(
        "\n".join(
            [
                '{"shapes":[{"frame":999,"label":"nested"}],"frame":1}',
                '{"shapes":[{"frame":1,"label":"other"}],"frame":999}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    store = AnnotationStore(store_path)

    assert set(store.iter_frame_numbers_fast()) == {1, 999}
    assert store.has_frame_fast(1)
    assert store.has_frame_fast(999)
    assert store.get_frame_fast(1)["shapes"][0]["label"] == "nested"
    assert store.get_frame_fast(999)["shapes"][0]["label"] == "other"
    batch = store.get_frames_fast([1, 999])
    assert batch[1]["shapes"][0]["label"] == "nested"
    assert batch[999]["shapes"][0]["label"] == "other"


def test_same_size_atomic_rewrite_invalidates_cached_records(tmp_path):
    store_path = tmp_path / "atomic_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.append_frame({"frame": 0, "shapes": [{"label": "aaa"}]})

    assert store.get_frame(0)["shapes"][0]["label"] == "aaa"
    orig_stat = store_path.stat()

    # Replace atomically with a new file of identical byte length and identical mtime.
    tmp_file = tmp_path / "replacement.ndjson"
    tmp_file.write_text('{"frame":0,"shapes":[{"label":"bbb"}]}\n', encoding="utf-8")
    os.utime(tmp_file, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    assert tmp_file.stat().st_size == orig_stat.st_size
    tmp_file.replace(store_path)

    assert store.get_frame_fast(0)["shapes"][0]["label"] == "bbb"
    assert store.get_frame(0)["shapes"][0]["label"] == "bbb"


def test_update_frames_deduplicates_superseded_rows_and_preserves_order(
    tmp_path, monkeypatch
):
    store_path = tmp_path / "dedup_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.append_frame({"frame": 0, "shapes": [{"label": "f0_v1"}]})
    store.append_frame({"frame": 1, "shapes": [{"label": "f1_v1"}]})
    store.append_frame({"frame": 0, "shapes": [{"label": "f0_v2"}]})
    store.append_frame({"frame": 2, "shapes": [{"label": "f2_v1"}]})

    # Prime complete cache so update_frames updates cache in-place without reloading.
    assert store.get_frame(0)["shapes"][0]["label"] == "f0_v2"

    store.update_frames({0: {"shapes": [{"label": "f0_v3"}]}})

    rows = [
        json.loads(line)
        for line in store_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["frame"] for row in rows] == [1, 0, 2]
    assert rows[1]["shapes"][0]["label"] == "f0_v3"
    assert store.get_frame(0)["shapes"][0]["label"] == "f0_v3"


def test_compact_reclaims_redundant_rows_and_supports_sorting(tmp_path):
    store_path = tmp_path / "compact_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.append_frames(
        [
            {"frame": 5, "shapes": [{"label": "f5_old"}]},
            {"frame": 1, "shapes": [{"label": "f1_old"}]},
            {"frame": 5, "shapes": [{"label": "f5_new"}]},
            {"frame": 3, "shapes": [{"label": "f3_only"}]},
            {"frame": 1, "shapes": [{"label": "f1_new"}]},
        ]
    )

    assert store.compact(min_redundant_lines=5) == 0
    assert store.compact(min_redundant_ratio=0.9) == 0

    removed = store.compact(sort_by_frame=True)
    assert removed == 2
    rows = [
        json.loads(line)
        for line in store_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["frame"] for row in rows] == [1, 3, 5]
    assert rows[0]["shapes"][0]["label"] == "f1_new"
    assert rows[1]["shapes"][0]["label"] == "f3_only"
    assert rows[2]["shapes"][0]["label"] == "f5_new"

    metrics = store.stats()
    assert metrics["unique_frames"] == 3
    assert metrics["total_lines"] == 3
    assert metrics["redundant_lines"] == 0


def test_fast_frame_cache_is_bounded_lru(tmp_path, monkeypatch):
    monkeypatch.setattr(AnnotationStore, "_MAX_FAST_FRAME_CACHE_ENTRIES", 4)
    store_path = tmp_path / "lru_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.append_frames(
        [{"frame": idx, "shapes": [{"label": f"l{idx}"}]} for idx in range(10)]
    )

    for idx in range(10):
        rec = store.get_frame_fast(idx)
        assert rec is not None and rec["frame"] == idx

    cached = AnnotationStore._CACHE.get(store.store_path) or {}
    latest_cache = cached.get("latest_frame_cache") or {}
    assert len(latest_cache) <= 4
    assert set(latest_cache.keys()) == {6, 7, 8, 9}


def test_fast_methods_support_legacy_frameless_store(tmp_path):
    results_dir = tmp_path / "legacy_clip"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "legacy_clip_000000000.png").write_bytes(b"")
    (results_dir / "legacy_clip_000000000.json").write_text(
        json.dumps({"version": "annolid", "shapes": []}),
        encoding="utf-8",
    )
    store = AnnotationStore(results_dir / "legacy_clip_annotations.ndjson")
    store.store_path.write_text(
        json.dumps({"shapes": [{"label": "pred1"}], "imageHeight": 1, "imageWidth": 1})
        + "\n",
        encoding="utf-8",
    )

    assert store.has_frame_fast(1) is True
    assert store.has_frame_fast(0) is False
    assert set(store.iter_frame_numbers_fast()) == {1}
    assert store.get_frame_fast(1)["shapes"][0]["label"] == "pred1"


def test_concurrent_append_compact_and_reads_remain_valid(tmp_path):
    store_path = tmp_path / "concurrent_annotations.ndjson"
    store = AnnotationStore(store_path)
    errors: list[Exception] = []

    def _writer(worker_id: int) -> None:
        try:
            for idx in range(25):
                frame = worker_id * 100 + idx
                store.put_frame(
                    frame,
                    {"shapes": [{"label": f"w{worker_id}_{idx}"}], "imageHeight": 1},
                )
        except Exception as exc:  # pragma: no cover - surfaced by assert below
            errors.append(exc)

    def _compactor() -> None:
        try:
            for _ in range(5):
                store.compact(min_redundant_lines=1)
        except Exception as exc:  # pragma: no cover - surfaced by assert below
            errors.append(exc)

    def _reader() -> None:
        try:
            for _ in range(30):
                frames = list(store.iter_frame_numbers_fast())
                if frames:
                    _ = store.get_frame_fast(frames[-1])
        except Exception as exc:  # pragma: no cover - surfaced by assert below
            errors.append(exc)

    threads = [
        threading.Thread(target=_writer, args=(0,)),
        threading.Thread(target=_writer, args=(1,)),
        threading.Thread(target=_compactor),
        threading.Thread(target=_reader),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    records = store.iter_records()
    expected = set(range(0, 25)) | set(range(100, 125))
    assert expected.issubset(records.keys())
    for line in store_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            assert "frame" in payload


def test_prediction_store_watcher_recovers_on_shrink_and_partial_line(tmp_path):
    from annolid.gui.mixins.prediction_progress_mixin import PredictionProgressMixin

    class _DummyHost(PredictionProgressMixin):
        pass

    store_path = tmp_path / "watch_annotations.ndjson"
    store_path.write_text(
        '{"frame":0,"shapes":[]}\n{"frame":1,"shapes":[]}\n',
        encoding="utf-8",
    )

    host = _DummyHost()
    host._prediction_store_path = store_path
    host._prediction_store_baseline_size = store_path.stat().st_size
    host._prediction_appended_frames = set()

    # Append a complete nested-frame row plus an incomplete partial line without \n.
    with store_path.open("ab") as fh:
        fh.write(b'{"shapes":[{"frame":999}],"frame":2}\n{"frame":3,"shapes":')

    frames = host._scan_prediction_store_updates()
    assert frames == {2}
    # Complete the partial line and ensure frame 3 is picked up on the next scan.
    with store_path.open("ab") as fh:
        fh.write(b"[]}\n")
    frames = host._scan_prediction_store_updates()
    assert frames == {2, 3}

    # Shrink/compact the store to smaller than baseline_size and ensure rescan works.
    store_path.write_text('{"frame":7,"shapes":[]}\n', encoding="utf-8")
    frames = host._scan_prediction_store_updates()
    assert frames == {7}


def test_write_session_batches_deduplicates_and_preserves_read_your_own_writes(
    tmp_path, monkeypatch
):
    store_path = tmp_path / "buffered_annotations.ndjson"
    store = AnnotationStore(store_path)

    disk_writes = {"count": 0}
    orig_disk_write = AnnotationStore._write_encoded_frames_to_disk

    def _counting_disk_write(self, entries):
        disk_writes["count"] += 1
        return orig_disk_write(self, entries)

    monkeypatch.setattr(
        AnnotationStore, "_write_encoded_frames_to_disk", _counting_disk_write
    )

    with store.buffered_writer(
        flush_every=8, flush_interval_s=60.0, auto_compact=False
    ) as session:
        for frame in range(5):
            store.append_frame({"frame": frame, "shapes": [{"label": f"v1_{frame}"}]})
        # Update frame 2 in memory before hitting disk.
        store.put_frame(2, {"shapes": [{"label": "v2_2"}]})

        # Nothing flushed to disk yet, yet all fast readers see latest buffered state.
        assert disk_writes["count"] == 0
        assert not store_path.exists()
        assert session.buffered_count == 5
        assert store.has_frame_fast(2) is True
        assert store.get_frame_fast(2)["shapes"][0]["label"] == "v2_2"
        batch = store.get_frames_fast([0, 2, 4])
        assert batch[2]["shapes"][0]["label"] == "v2_2"
        assert set(store.iter_frame_numbers_fast()) == {0, 1, 2, 3, 4}

        # Three more unique frames reach flush_every=8 -> single disk write.
        for frame in range(5, 8):
            store.append_frame({"frame": frame, "shapes": [{"label": f"v1_{frame}"}]})
        assert disk_writes["count"] == 1
        assert session.buffered_count == 0
        assert session.flushed_count == 8

    # Frame 2 was deduplicated in memory, so only 8 lines exist on disk.
    lines = [
        json.loads(line)
        for line in store_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 8
    assert store.get_frame_fast(2)["shapes"][0]["label"] == "v2_2"


def test_write_session_flushes_on_exception_and_skips_compaction(tmp_path):
    store_path = tmp_path / "crash_safe_annotations.ndjson"
    store = AnnotationStore(store_path)
    # Pre-seed redundant rows so auto-compact would normally trigger on clean exit.
    for _ in range(2):
        for frame in range(10):
            store.append_frame({"frame": frame, "shapes": [{"label": "seed"}]})

    with pytest.raises(RuntimeError, match="simulated crash"):
        with store.buffered_writer(
            flush_every=100,
            flush_interval_s=60.0,
            auto_compact=True,
            compact_min_redundant_lines=5,
            compact_min_redundant_ratio=0.1,
        ) as session:
            store.append_frame({"frame": 99, "shapes": [{"label": "before_crash"}]})
            raise RuntimeError("simulated crash")

    # Buffered frame 99 was durably flushed even though an exception occurred.
    assert store.get_frame_fast(99)["shapes"][0]["label"] == "before_crash"
    # Compaction is skipped on abnormal exit to avoid extra work while unwinding.
    assert session.compacted_lines == 0


def test_write_session_auto_compacts_when_bloated_and_skips_when_clean(tmp_path):
    store_path = tmp_path / "autocompact_annotations.ndjson"
    store = AnnotationStore(store_path)

    # First pass: clean unique frames -> zero redundant lines, no compaction.
    with store.buffered_writer(
        flush_every=8,
        flush_interval_s=60.0,
        auto_compact=True,
        compact_min_redundant_lines=10,
        compact_min_redundant_ratio=0.25,
    ) as session1:
        for frame in range(20):
            store.append_frame({"frame": frame, "shapes": [{"label": "pass1"}]})
    assert session1.compacted_lines == 0
    assert store.stats()["redundant_lines"] == 0

    # Second pass: overwrite all 20 frames -> 50% bloat triggers auto-compaction.
    with store.buffered_writer(
        flush_every=8,
        flush_interval_s=60.0,
        auto_compact=True,
        compact_min_redundant_lines=10,
        compact_min_redundant_ratio=0.25,
    ) as session2:
        for frame in range(20):
            store.put_frame(frame, {"shapes": [{"label": "pass2"}]})
    assert session2.compacted_lines == 20
    metrics = store.stats()
    assert metrics["unique_frames"] == 20
    assert metrics["total_lines"] == 20
    assert metrics["redundant_lines"] == 0
    assert store.get_frame_fast(19)["shapes"][0]["label"] == "pass2"


def test_write_session_nested_and_mid_session_prune_consistency(tmp_path):
    store_path = tmp_path / "nested_session_annotations.ndjson"
    store = AnnotationStore(store_path)

    with AnnotationStore.write_session(
        tmp_path,
        flush_every=50,
        flush_interval_s=60.0,
        auto_compact=False,
    ):
        with AnnotationStore.write_session(
            store,
            flush_every=50,
            flush_interval_s=60.0,
            auto_compact=False,
        ):
            for frame in range(6):
                store.append_frame({"frame": frame, "shapes": []})
        # Inner session exit flushed all 6 records durably.
        assert store_path.exists()
        store.append_frame({"frame": 10, "shapes": []})
        # Pruning mid-session flushes buffered frame 10 first so it is pruned cleanly.
        removed = store.remove_frames_after(3)
        assert removed == 3  # frames 4, 5, 10

    assert set(store.iter_frame_numbers_fast()) == {0, 1, 2, 3}


def test_write_session_flushes_by_byte_budget(tmp_path, monkeypatch):
    store_path = tmp_path / "byte_budget_annotations.ndjson"
    store = AnnotationStore(store_path)

    disk_writes = {"count": 0}
    orig_disk_write = AnnotationStore._write_encoded_frames_to_disk

    def _counting_disk_write(self, entries):
        disk_writes["count"] += 1
        return orig_disk_write(self, entries)

    monkeypatch.setattr(
        AnnotationStore, "_write_encoded_frames_to_disk", _counting_disk_write
    )

    with store.buffered_writer(
        flush_every=1000,
        flush_interval_s=60.0,
        max_buffer_bytes=200,
        auto_compact=False,
    ):
        store.append_frame({"frame": 0, "shapes": [{"label": "x" * 250}]})
        assert disk_writes["count"] == 1


def test_cross_process_locking_serializes_concurrent_subprocesses(tmp_path):
    project_dir = tmp_path / "clip"
    project_dir.mkdir(parents=True, exist_ok=True)
    store_path = project_dir / "clip_annotations.ndjson"

    worker_code = (
        "import sys\n"
        "from annolid.utils.annotation_store import AnnotationStore\n"
        "store = AnnotationStore(sys.argv[1])\n"
        "worker_id = int(sys.argv[2])\n"
        "for i in range(25):\n"
        "    frame = worker_id * 100 + i\n"
        "    store.put_frame(frame, {'shapes': [{'label': f'p{worker_id}_{i}'}]})\n"
        "    if i % 10 == 0:\n"
        "        store.put_frame(frame, {'shapes': [{'label': f'p{worker_id}_{i}_v2'}]})\n"
        "        store.compact(min_redundant_lines=1)\n"
    )

    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code, str(store_path), str(wid)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for wid in (0, 1)
    ]
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=30)
        assert proc.returncode == 0, f"Child failed: stdout={stdout} stderr={stderr}"

    # No stray lockfiles created inside the user's project directory.
    assert [p.name for p in project_dir.iterdir()] == ["clip_annotations.ndjson"]

    store = AnnotationStore(store_path)
    records = store.iter_records()
    expected_frames = set(range(0, 25)) | set(range(100, 125))
    assert set(records.keys()) == expected_frames
    assert records[0]["shapes"][0]["label"] == "p0_0_v2"
    assert records[120]["shapes"][0]["label"] == "p1_20_v2"
    for line in store_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            assert "frame" in payload
