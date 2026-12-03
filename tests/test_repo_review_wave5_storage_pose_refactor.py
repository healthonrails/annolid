"""Wave 5B regression tests for AnnotationStore and pose_interop.labelme decomposition."""

from __future__ import annotations

import ast
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

NEW_MODULES: tuple[tuple[str, str], ...] = (
    (
        "annolid.utils.annotation_store_codec",
        "annolid/utils/annotation_store_codec.py",
    ),
    (
        "annolid.utils.annotation_store_locking",
        "annolid/utils/annotation_store_locking.py",
    ),
    (
        "annolid.annotation.pose_interop.labelme_body_parts",
        "annolid/annotation/pose_interop/labelme_body_parts.py",
    ),
    (
        "annolid.annotation.pose_interop.labelme_coco_csv",
        "annolid/annotation/pose_interop/labelme_coco_csv.py",
    ),
)

REFACTORED_MODULES: tuple[tuple[str, str], ...] = (
    (
        "annolid.utils.annotation_store",
        "annolid/utils/annotation_store.py",
    ),
    (
        "annolid.annotation.pose_interop.labelme",
        "annolid/annotation/pose_interop/labelme.py",
    ),
)


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))


def _extract_literal_all(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    assert isinstance(node.value, (ast.List, ast.Tuple)), (
                        f"__all__ in {path} must be a literal list/tuple"
                    )
                    items: list[str] = []
                    for elt in node.value.elts:
                        assert isinstance(elt, ast.Constant) and isinstance(
                            elt.value, str
                        ), f"Non-literal __all__ entry in {path}"
                        items.append(elt.value)
                    return items
    raise AssertionError(f"Missing literal __all__ assignment in {path}")


# ---------------------------------------------------------------------------
# 1. Direct imports, sorted literal __all__, re-export parity, LOC reductions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("module_name", "rel_path"), NEW_MODULES + REFACTORED_MODULES)
def test_modules_import_and_have_sorted_literal_all(
    module_name: str, rel_path: str
) -> None:
    path = REPO_ROOT / rel_path
    assert path.is_file()
    declared = _extract_literal_all(path)
    assert declared, f"__all__ in {rel_path} must be non-empty"
    assert declared == sorted(declared), f"__all__ in {rel_path} must be sorted"
    assert len(declared) == len(set(declared)), (
        f"__all__ in {rel_path} contains duplicates"
    )

    mod = importlib.import_module(module_name)
    assert list(mod.__all__) == declared
    for symbol in declared:
        assert hasattr(mod, symbol), f"{module_name} missing declared symbol {symbol!r}"


def test_annotation_store_reexport_parity_and_loc_reduction() -> None:
    from annolid.utils import (
        annotation_store as store_mod,
        annotation_store_codec as codec_mod,
        annotation_store_locking as lock_mod,
    )

    store_path = REPO_ROOT / "annolid" / "utils" / "annotation_store.py"
    store_loc = len(store_path.read_text(encoding="utf-8").splitlines())
    # Previously 2,843 LOC before extracting locking and codec modules.
    assert store_loc < 2100, (
        f"Expected reduced annotation_store.py (<2100 LOC), got {store_loc}"
    )

    for sym in codec_mod.__all__:
        assert getattr(store_mod, sym) is getattr(codec_mod, sym), (
            f"annotation_store.{sym} must re-export annotation_store_codec.{sym}"
        )

    for sym in lock_mod.__all__:
        assert getattr(store_mod, sym) is getattr(lock_mod, sym), (
            f"annotation_store.{sym} must re-export annotation_store_locking.{sym}"
        )

    # Shared lock/registry state must be identical objects on AnnotationStore.
    for attr in (
        "_ACTIVE_BUFFERS",
        "_ACTIVE_BUFFERS_LOCK",
        "_LIVE_SESSIONS",
        "_PATH_LOCKS",
        "_PATH_LOCKS_GUARD",
        "_THREAD_LOCK_STATE",
        "_THREAD_SESSIONS",
    ):
        assert getattr(store_mod.AnnotationStore, attr) is getattr(lock_mod, attr), (
            f"AnnotationStore.{attr} must share exact state object with annotation_store_locking"
        )

    # Key backward-compatible public & private symbols on annotation_store.
    for sym in (
        "AnnotationStore",
        "AnnotationStoreError",
        "AnnotationStoreWriteSession",
        "_StoreWriteBuffer",
        "_ORIGINAL_JSON_LOAD",
        "_acquire_file_lock",
        "_release_file_lock",
        "_flush_live_sessions_on_exit",
        "_record_to_labelme_payload",
        "_load_from_store",
        "_resolve_stub",
        "_patched_json_load",
        "load_labelme_json",
        "install_labelme_json_store_hook",
    ):
        assert hasattr(store_mod, sym), f"Missing required symbol {sym!r}"


def test_labelme_reexport_parity_and_loc_reduction() -> None:
    from annolid.annotation import pose_interop
    from annolid.annotation.pose_interop import (
        labelme,
        labelme_body_parts,
        labelme_coco_csv,
    )

    labelme_path = REPO_ROOT / "annolid" / "annotation" / "pose_interop" / "labelme.py"
    labelme_loc = len(labelme_path.read_text(encoding="utf-8").splitlines())
    # Previously 2,672 LOC before extracting body_parts and coco_csv modules.
    assert labelme_loc < 1200, (
        f"Expected slim pose_interop/labelme.py (<1200 LOC), got {labelme_loc}"
    )

    for sym in labelme_body_parts.__all__:
        assert getattr(labelme, sym) is getattr(labelme_body_parts, sym), (
            f"labelme.{sym} must re-export labelme_body_parts.{sym}"
        )

    for sym in labelme_coco_csv.__all__:
        assert getattr(labelme, sym) is getattr(labelme_coco_csv, sym), (
            f"labelme.{sym} must re-export labelme_coco_csv.{sym}"
        )

    # Public API preserved on both labelme and pose_interop package.
    for sym in (
        "build_label_mapper",
        "build_labelme_point_shape",
        "read_pose_from_coco_json",
        "read_pose_from_labelme_dir",
        "read_pose_from_tracking_csv",
        "write_pose_to_coco_json",
        "write_pose_to_labelme_dir",
        "write_pose_to_tracking_csv",
    ):
        assert getattr(pose_interop, sym) is getattr(labelme, sym)


# ---------------------------------------------------------------------------
# 2. Lean-install safety (zero eager optional ML/scientific imports)
# ---------------------------------------------------------------------------


def test_lean_install_import_safety_for_storage_and_pose_modules() -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "torch", "torchvision", "torchaudio", "ultralytics",
            "pandas", "matplotlib", "scipy", "sklearn", "skimage", "h5py",
            "gdown", "tensorboard", "openai", "anthropic",
            "lancedb", "pyarrow", "tantivy", "fitz",
            "pyvips", "openslide", "ffpyplayer", "onnxruntime",
            "transformers", "diffusers", "accelerate", "safetensors",
            "sounddevice", "librosa", "numba", "pocket_tts",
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

        for mod_name in (
            "annolid.utils.annotation_store_codec",
            "annolid.utils.annotation_store_locking",
            "annolid.utils.annotation_store",
            "annolid.annotation.pose_interop.labelme_body_parts",
            "annolid.annotation.pose_interop.labelme_coco_csv",
            "annolid.annotation.pose_interop.labelme",
        ):
            importlib.import_module(mod_name)
        print("WAVE5B_LEAN_OK")
        """
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "WAVE5B_LEAN_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 3. Direct smoke tests for codec, locking, and concurrent deadlock safety
# ---------------------------------------------------------------------------


def test_annotation_store_codec_and_locking_direct_smoke(tmp_path: Path) -> None:
    from annolid.utils.annotation_store import AnnotationStore
    from annolid.utils.annotation_store_codec import (
        build_labelme_stub_payload,
        encode_frame_records,
        filter_records_by_byte_needles,
        frame_number_from_path,
        frame_number_from_raw_bytes,
        install_labelme_json_store_hook,
    )
    from annolid.utils.annotation_store_locking import (
        _ACTIVE_BUFFERS_LOCK,
        _LIVE_SESSIONS,
        AnnotationStoreWriteSession,
        store_write_lock,
    )

    assert frame_number_from_path("clip_000000042.json") == 42
    assert frame_number_from_raw_bytes(b'{"frame":17,"shapes":[]}\n') == 17
    # Hook is already installed by annotation_store import -> idempotent False.
    assert install_labelme_json_store_hook() is False

    encoded = encode_frame_records([{"shapes": [{"label": "rat"}], "frame": 3}])
    assert len(encoded) == 1
    assert encoded[0][0] == 3
    assert encoded[0][3].startswith(b'{"frame":3,')

    filtered = filter_records_by_byte_needles(
        {
            0: {"frame": 0, "shapes": [{"label": "alpha"}]},
            1: {"frame": 1, "shapes": [{"label": "target"}]},
        },
        (b"target",),
        buffered={
            1: {"frame": 1, "shapes": [{"label": "cleared"}]},
            2: {"frame": 2, "shapes": [{"label": "target"}]},
        },
    )
    assert set(filtered.keys()) == {2}

    stub = build_labelme_stub_payload(
        "clip_annotations.ndjson",
        5,
        {"imagePath": "clip_000000005.png", "imageHeight": 100, "imageWidth": 200},
    )
    assert stub["annotation_store"] == "clip_annotations.ndjson"
    assert stub["frame"] == 5

    store_path = tmp_path / "clip" / "clip_annotations.ndjson"
    # Reentrant per-thread store_write_lock must not self-deadlock.
    with store_write_lock(store_path):
        with store_write_lock(store_path):
            pass

    store = AnnotationStore(store_path)
    session = AnnotationStoreWriteSession(
        store, flush_every=16, flush_interval_s=60.0, auto_compact=False
    )
    with session:
        with _ACTIVE_BUFFERS_LOCK:
            assert session in _LIVE_SESSIONS
        store.put_frame(1, {"shapes": [{"label": "buffered_mouse"}]})
        assert session.buffered_count == 1
        assert store.get_frame_fast(1)["shapes"][0]["label"] == "buffered_mouse"

    with _ACTIVE_BUFFERS_LOCK:
        assert session not in _LIVE_SESSIONS
    assert store.get_frame(1)["shapes"][0]["label"] == "buffered_mouse"


def test_concurrent_write_session_and_update_frames_no_deadlock(
    tmp_path: Path,
) -> None:
    from annolid.utils.annotation_store import (
        AnnotationStore,
        AnnotationStoreError,
        AnnotationStoreWriteSession,
    )
    from annolid.utils.annotation_store_locking import (
        _ACTIVE_BUFFERS_LOCK,
        _LIVE_SESSIONS,
    )

    store_path = tmp_path / "stress" / "stress_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frames({i: {"shapes": [{"label": f"seed_{i}"}]} for i in range(12)})

    errors: list[BaseException] = []
    stop_event = threading.Event()

    def _writer(worker_id: int) -> None:
        try:
            with AnnotationStoreWriteSession(
                store,
                flush_every=3,
                flush_interval_s=0.005,
                auto_compact=False,
            ) as sess:
                for step in range(45):
                    frame_idx = (worker_id * 5 + step) % 16
                    store.put_frame(
                        frame_idx,
                        {"shapes": [{"label": f"w{worker_id}_{step}"}]},
                    )
                    if step % 4 == 0:
                        sess.flush()
                    if step % 7 == 0:
                        AnnotationStore.flush_active_buffers(store_path)
        except BaseException as exc:
            errors.append(exc)

    def _updater() -> None:
        try:
            step = 0
            while not stop_event.is_set() and step < 30:
                step += 1
                try:
                    store.update_frames(
                        {
                            0: {"shapes": [{"label": f"upd0_{step}"}]},
                            1: {"shapes": [{"label": f"upd1_{step}"}]},
                        }
                    )
                except AnnotationStoreError:
                    pass
                store.compact(min_redundant_lines=1)
        except BaseException as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            step = 0
            while not stop_event.is_set() and step < 40:
                step += 1
                _ = store.get_frame_fast(step % 12)
                _ = store.scan_records_containing_bytes((b"upd0_", b"w0_"))
        except BaseException as exc:
            errors.append(exc)

    w0 = threading.Thread(target=_writer, args=(0,))
    w1 = threading.Thread(target=_writer, args=(1,))
    upd = threading.Thread(target=_updater)
    rdr = threading.Thread(target=_reader)

    for th in (w0, w1, upd, rdr):
        th.start()
    w0.join(timeout=15.0)
    w1.join(timeout=15.0)
    stop_event.set()
    upd.join(timeout=15.0)
    rdr.join(timeout=15.0)

    for name, th in (
        ("writer-0", w0),
        ("writer-1", w1),
        ("updater", upd),
        ("reader", rdr),
    ):
        assert not th.is_alive(), f"Thread {name} deadlocked!"

    assert errors == []
    assert AnnotationStore._active_buffers_for_path(store_path) == []
    with _ACTIVE_BUFFERS_LOCK:
        assert not any(
            sess.target_canonical == AnnotationStore._canonical_path_key(store_path)
            for sess in _LIVE_SESSIONS
        )

    # Every persisted line must be valid JSON with an explicit integer frame.
    lines = [
        line
        for line in store_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert lines
    for line in lines:
        rec = json.loads(line)
        assert isinstance(rec.get("frame"), int)


# ---------------------------------------------------------------------------
# 4. Direct smoke tests for labelme_body_parts and labelme_coco_csv
# ---------------------------------------------------------------------------


def test_labelme_body_parts_and_coco_csv_direct_roundtrip(tmp_path: Path) -> None:
    from annolid.annotation.pose_interop.labelme_body_parts import (
        _build_body_part_pose_dataset,
        _extract_shape_centroid,
        _infer_underscore_instance_splits,
        _polygon_centroid,
        _resolve_unprefixed_entity_plan,
    )
    from annolid.annotation.pose_interop.labelme_coco_csv import (
        read_pose_from_coco_json,
        read_pose_from_tracking_csv,
        write_pose_to_coco_json,
        write_pose_to_tracking_csv,
    )
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )

    assert _polygon_centroid([[0, 0], [10, 0], [10, 10], [0, 10]]) == pytest.approx(
        (5.0, 5.0)
    )
    assert _extract_shape_centroid(
        {"shape_type": "rectangle", "points": [[2.0, 4.0], [12.0, 14.0]]}
    ) == pytest.approx((7.0, 9.0))

    splits = _infer_underscore_instance_splits(
        ["mouse_1_nose", "mouse_2_nose", "mouse_1_left_ear", "mouse_2_left_ear"]
    )
    assert splits["mouse_1_nose"] == ("mouse_1", "nose")
    assert splits["mouse_2_left_ear"] == ("mouse_2", "left_ear")

    plan = _resolve_unprefixed_entity_plan(
        [("nose", 1), ("tail_base", 2)],
        schema_obj=None,
        default_instance="mouse",
        tid_prefix="track",
    )
    assert plan[("nose", 1)] == ("mouse", "nose")
    assert plan[("tail_base", 2)] == ("mouse", "tail_base")

    # Body-part mask-to-pose synthesis on synthetic mouse polygons.
    body_payload = {
        "imageHeight": 120,
        "imageWidth": 160,
        "shapes": [
            {
                "label": "mouse_1:head",
                "shape_type": "polygon",
                "points": [[70, 45], [95, 45], [95, 65], [70, 65]],
            },
            {
                "label": "mouse_1:torso",
                "shape_type": "polygon",
                "points": [[35, 42], [72, 42], [72, 68], [35, 68]],
            },
            {
                "label": "mouse_1:tail",
                "shape_type": "polygon",
                "points": [[12, 52], [36, 52], [36, 58], [12, 58]],
            },
        ],
    }
    bp_ds = _build_body_part_pose_dataset(
        [(0, body_payload, None, "clip")],
        source_path=tmp_path,
        source_format="labelme_dir",
        pose_schema=None,
    )
    assert bp_ds.metadata["shape_mode_used"] == "body_parts"
    assert len(bp_ds.frames) == 1
    assert bp_ds.frames[0].instances[0].instance_name == "mouse_1"
    assert "nose" in bp_ds.frames[0].instances[0].keypoints

    # Tracking CSV and COCO JSON direct round-trip via labelme_coco_csv.
    sample_ds = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                image_path="clip_000000000.png",
                image_width=160,
                image_height=120,
                video_name="clip",
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        track_id=1,
                        keypoints={
                            "nose": PosePoint(x=80.0, y=50.0, score=0.95),
                            "tail_base": PosePoint(x=30.0, y=55.0, score=0.9),
                        },
                    )
                ],
            )
        ],
        keypoints=["nose", "tail_base"],
        edges=[("nose", "tail_base")],
        instances=["mouse_1"],
    )

    csv_path = tmp_path / "clip_tracking.csv"
    csv_summary = write_pose_to_tracking_csv(sample_ds, csv_path)
    assert csv_summary["rows_exported"] == 2
    from_csv = read_pose_from_tracking_csv(csv_path)
    assert len(from_csv.frames) == 1
    assert from_csv.frames[0].instances[0].keypoints["nose"].x == pytest.approx(80.0)
    assert from_csv.frames[0].instances[0].keypoints["tail_base"].y == pytest.approx(
        55.0
    )

    coco_path = tmp_path / "clip_coco.json"
    coco_summary = write_pose_to_coco_json(sample_ds, coco_path)
    assert coco_summary["annotations_exported"] == 1
    from_coco = read_pose_from_coco_json(coco_path)
    assert len(from_coco.frames) == 1
    assert from_coco.frames[0].instances[0].keypoints["nose"].x == pytest.approx(80.0)
    assert from_coco.frames[0].instances[0].keypoints["tail_base"].y == pytest.approx(
        55.0
    )
