"""Regression tests for AI model registration, background prediction, and result I/O."""

from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import pytest

from annolid.annotation.shape_io import deserialize_shape_record, serialize_shape
from annolid.services.frame_results import (
    BaseVideoFrameProcessor,
    FramePredictionOutput,
    FrameResultStore,
)
from annolid.utils.annotation_store import AnnotationStore


def _make_sample_video(path: Path, *, num_frames: int = 6, fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (160, 120))
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            frame = np.full((120, 160, 3), 20 + idx * 15, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def _wait_for_thread(
    app: Any, thread: Any, predicate: Any, timeout_s: float = 10.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        try:
            running = thread.isRunning()
        except RuntimeError:
            running = False
        if predicate() and not running:
            break
        time.sleep(0.02)
    try:
        assert thread.wait(2000)
    except RuntimeError:
        pass
    app.processEvents()


def test_register_ai_model_family_description_and_manager_ttl_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("qtpy")
    from qtpy import QtCore, QtWidgets

    from annolid.gui.mixins.model_identity_mixin import ModelIdentityMixin
    from annolid.gui.model_manager import AIModelManager
    from annolid.gui.models_registry import (
        ModelConfig,
        get_model_description,
        infer_model_family,
        register_ai_model,
        unregister_ai_model,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    cfg = ModelConfig(
        display_name="Custom Detector v1",
        identifier="custom_det_v1",
        weight_file="custom_det_v1.onnx",
        family="custom_detector",
        category="Experimental detectors",
        recommended=True,
        requires_seed_shapes=False,
        supports_video=True,
        supports_image=True,
        description="Lightweight custom ONNX detector.",
        status_provider=lambda _m: "Ready locally (test)",
    )
    register_ai_model(cfg, replace=True)
    try:
        with pytest.raises(ValueError, match="already registered"):
            register_ai_model(cfg, replace=False)

        assert (
            infer_model_family("custom_det_v1", "custom_det_v1.onnx")
            == "custom_detector"
        )
        assert not ModelIdentityMixin._is_yolo_model(
            "custom_det_v1", "custom_det_v1.onnx"
        )
        desc = get_model_description(cfg)
        assert "Lightweight custom ONNX detector." in desc
        assert "Status: Ready locally (test)" in desc

        settings = QtCore.QSettings(
            str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat
        )
        parent = QtWidgets.QWidget()
        combo = QtWidgets.QComboBox(parent)
        mgr = AIModelManager(
            parent=parent,
            combo=combo,
            settings=settings,
            base_config={"ai": {"default": "Cutie"}},
            canvas_getter=lambda: None,
        )

        # Count underlying disk scans during TTL-cached refreshes vs forced refreshes.
        import annolid.services.model_zoo as model_zoo_mod
        import annolid.yolo as yolo_mod

        run_scans = {"count": 0}
        zoo_scans = {"count": 0}

        def _fake_yolo_discover(*_a: Any, **_kw: Any) -> list[Any]:
            run_scans["count"] += 1
            return []

        def _fake_zoo_discover(*_a: Any, **_kw: Any) -> list[Any]:
            zoo_scans["count"] += 1
            return []

        monkeypatch.setattr(yolo_mod, "discover_yolo_checkpoints", _fake_yolo_discover)
        monkeypatch.setattr(
            model_zoo_mod, "discover_installed_zoo_weights", _fake_zoo_discover
        )
        monkeypatch.setattr("annolid.utils.runs.shared_runs_root", lambda: tmp_path)

        mgr.initialize()
        assert combo.findText("Custom Detector v1") >= 0
        assert mgr._model_group_label(cfg) == "Experimental detectors"
        assert run_scans["count"] == 1
        assert zoo_scans["count"] == 1

        # Rapid non-forced refreshes (like dropdown clicks) reuse TTL cache.
        mgr.refresh(force_discovery=False)
        mgr.refresh(force_discovery=False)
        assert run_scans["count"] == 1
        assert zoo_scans["count"] == 1

        # Explicit forced refresh or cache invalidation triggers a fresh scan.
        mgr.refresh(force_discovery=True)
        assert run_scans["count"] == 2
        assert zoo_scans["count"] == 2

        mgr.invalidate_discovery_cache()
        mgr.refresh(force_discovery=False)
        assert run_scans["count"] == 3
        assert zoo_scans["count"] == 3
    finally:
        assert unregister_ai_model("custom_det_v1") is True
        assert unregister_ai_model("custom_det_v1") is False


def test_frame_result_store_uses_o1_get_frame_fast_and_preserves_existing_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results_dir = tmp_path / "trial"
    results_dir.mkdir()

    # Frame 0 lives in AnnotationStore with a manual shape, a stale auto shape, and a caption.
    raw_store = AnnotationStore.for_frame_path(results_dir / "trial_000000000.json")
    raw_store.put_frame(
        0,
        {
            "version": "5.0.1",
            "flags": {"manual_flag": True},
            "caption": "Keep manual caption",
            "shapes": [
                {
                    "label": "mouse_1",
                    "points": [[1.0, 1.0], [10.0, 1.0], [10.0, 10.0]],
                    "shape_type": "polygon",
                    "flags": {},
                },
                {
                    "label": "stale_auto",
                    "points": [[2.0, 2.0], [8.0, 8.0]],
                    "shape_type": "rectangle",
                    "flags": {"auto_det": True},
                },
            ],
            "imagePath": "trial_000000000.png",
            "imageWidth": 160,
            "imageHeight": 120,
        },
    )

    # Frame 1 exists only as a per-frame JSON on disk (dual-storage check).
    (results_dir / "trial_000000001.json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "flags": {},
                "shapes": [
                    {
                        "label": "seed_only",
                        "points": [[3.0, 3.0], [9.0, 9.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    }
                ],
                "imagePath": "trial_000000001.png",
                "imageWidth": 160,
                "imageHeight": 120,
            }
        ),
        encoding="utf-8",
    )

    # Fail hard if the slow O(N) full-file scan get_frame() is ever called!
    def _forbid_full_scan(self: Any, frame_index: int) -> Any:
        raise AssertionError(f"Slow AnnotationStore.get_frame({frame_index}) called")

    monkeypatch.setattr(AnnotationStore, "get_frame", _forbid_full_scan)

    frame_store = FrameResultStore(results_dir, persist_json=True)
    with frame_store.session(flush_every=4):
        frame_store.write_frame(
            0,
            [
                {
                    "label": "fresh_auto",
                    "points": [[20.0, 20.0], [40.0, 40.0]],
                    "shape_type": "rectangle",
                    "flags": {"auto_det": True},
                    "confidence": 0.95,
                }
            ],
            width=160,
            height=120,
            replace_predicate=lambda s: bool((s.get("flags") or {}).get("auto_det")),
            caption="Auto caption should not overwrite manual",
            other_data={"custom_meta": {"model": "demo"}},
        )
        frame_store.write_frame(
            1,
            [
                {
                    "label": "fresh_auto",
                    "points": [[30.0, 30.0], [50.0, 50.0]],
                    "shape_type": "rectangle",
                    "flags": {"auto_det": True},
                }
            ],
            width=160,
            height=120,
            caption="Frame 1 auto caption",
        )

    rec0 = frame_store.read_frame(0)
    rec1 = frame_store.read_frame(1)
    assert rec0 is not None and rec1 is not None
    assert [s["label"] for s in rec0["shapes"]] == ["mouse_1", "fresh_auto"]
    assert rec0["caption"] == "Keep manual caption"
    assert rec0["flags"]["manual_flag"] is True
    assert rec0["custom_meta"] == {"model": "demo"}
    assert [s["label"] for s in rec1["shapes"]] == ["seed_only", "fresh_auto"]
    assert rec1["caption"] == "Frame 1 auto caption"
    assert (results_dir / "trial_000000000.json").is_file()
    assert (results_dir / "trial_000000001.json").is_file()


def test_base_video_frame_processor_sequential_strided_and_cooperative_stop(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "clip.mp4"
    _make_sample_video(video_path, num_frames=6, fps=10.0)
    results_dir = tmp_path / "clip"

    class _CountingProcessor(BaseVideoFrameProcessor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.seen_frames: list[int] = []

        def infer_frame(
            self,
            frame_rgb: Any,
            *,
            frame_index: int,
            timestamp_s: float,
            fps: float,
        ) -> FramePredictionOutput:
            del frame_rgb, fps
            self.seen_frames.append(frame_index)
            return FramePredictionOutput(
                shapes=[
                    {
                        "label": "det_box",
                        "points": [[5.0, 5.0], [25.0, 25.0]],
                        "shape_type": "rectangle",
                        "flags": {"demo_model": True},
                        "score": 0.9,
                    }
                ],
                caption=f"t={timestamp_s:.1f}s",
            )

    # 1. Inclusive end_frame with step=2 -> frames 0, 2, 4 (with end_frame=4)
    proc = _CountingProcessor(
        video_path,
        results_folder=results_dir,
        replace_predicate=lambda s: bool((s.get("flags") or {}).get("demo_model")),
    )
    msg = proc.process_video_frames(start_frame=0, end_frame=4, step=2)
    assert "3 frame(s)" in msg
    assert proc.seen_frames == [0, 2, 4]
    assert proc.last_frames_processed == 3
    assert proc.last_shapes_count == 3

    # 2. Sequential step=1 starting at frame 3 -> frames 3, 4, 5
    proc_seq = _CountingProcessor(video_path, results_folder=results_dir)
    msg_seq = proc_seq.process_video_frames(start_frame=3, end_frame=-1, step=1)
    assert "3 frame(s)" in msg_seq
    assert proc_seq.seen_frames == [3, 4, 5]

    # 3. Cooperative stop after 1 frame
    class _StopAfterOneWorker:
        def __init__(self) -> None:
            self.calls = 0
            self.progress: list[int] = []

        def is_stopped(self) -> bool:
            self.calls += 1
            return self.calls > 1

        def report_progress(self, pct: int) -> None:
            self.progress.append(int(pct))

    stop_worker = _StopAfterOneWorker()
    proc_stop = _CountingProcessor(video_path, results_folder=results_dir)
    proc_stop.set_pred_worker(stop_worker)
    stop_msg = proc_stop.process_video_frames(start_frame=0, end_frame=-1, step=1)
    assert stop_msg == "Stopped"
    assert proc_stop.last_stopped is True
    assert proc_stop.seen_frames == [0]
    assert stop_worker.progress == [17]


def test_register_video_frame_model_end_to_end_gui_pred_and_image_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("qtpy")
    from qtpy import QtGui, QtWidgets

    from annolid.gui.mixins.model_identity_mixin import ModelIdentityMixin
    from annolid.gui.mixins.prediction_execution_mixin import PredictionExecutionMixin
    from annolid.gui.models_registry import ModelConfig
    from annolid.gui.prediction_adapters import (
        register_video_frame_model,
        unregister_video_frame_model,
    )
    from annolid.gui.widgets.step_size_widget import StepSizeWidget

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **kw: None)

    video_path = tmp_path / "arena.mp4"
    _make_sample_video(video_path, num_frames=4, fps=10.0)
    results_dir = tmp_path / "arena"
    results_dir.mkdir()

    # Pre-seed frame 0 with a manual shape to verify non-destructive merge.
    seed_store = AnnotationStore.for_frame_path(results_dir / "arena_000000000.json")
    seed_store.put_frame(
        0,
        {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "manual_roi",
                    "points": [[1.0, 1.0], [15.0, 15.0]],
                    "shape_type": "rectangle",
                    "flags": {},
                }
            ],
            "imagePath": "arena_000000000.png",
            "imageWidth": 160,
            "imageHeight": 120,
        },
    )

    class _DemoVideoProcessor(BaseVideoFrameProcessor):
        def infer_frame(
            self,
            frame_rgb: Any,
            *,
            frame_index: int,
            timestamp_s: float,
            fps: float,
        ) -> FramePredictionOutput:
            del frame_rgb, timestamp_s, fps
            return FramePredictionOutput(
                shapes=[
                    {
                        "label": f"demo_f{frame_index}",
                        "points": [[10.0, 10.0], [40.0, 40.0]],
                        "shape_type": "rectangle",
                        "flags": {"demo_plugin": True},
                        "demo_score": 0.88,
                    }
                ]
            )

    def _demo_image_infer(image: Any, ctx: Any) -> list[dict[str, Any]]:
        del image, ctx
        return [
            {
                "label": "img_det",
                "points": [[2.0, 2.0], [32.0, 32.0]],
                "shape_type": "rectangle",
                "flags": {"demo_plugin": True},
                "demo_score": 0.99,
            }
        ]

    cfg, _adapter = register_video_frame_model(
        ModelConfig(
            display_name="Demo Frame Plugin",
            identifier="demo_frame_plugin",
            weight_file="demo_frame_plugin.onnx",
            family="demo_plugin",
            category="Custom models",
            recommended=True,
            requires_seed_shapes=False,
            supports_video=True,
            supports_image=True,
        ),
        processor_factory=lambda ctx: _DemoVideoProcessor(
            video_path=str(ctx.video_file),
            results_folder=ctx.video_results_folder,
            persist_json=ctx.persist_json,
            replace_predicate=lambda s: bool((s.get("flags") or {}).get("demo_plugin")),
        ),
        image_infer_fn=_demo_image_infer,
        replace=True,
    )

    class _DummyCanvas:
        def __init__(self) -> None:
            self.shapes: list[Any] = []

    class _DummyHost(
        QtWidgets.QMainWindow, ModelIdentityMixin, PredictionExecutionMixin
    ):
        def __init__(self) -> None:
            super().__init__()
            self.canvas = _DummyCanvas()
            self.stepSizeWidget = StepSizeWidget(value=2)
            self.step_size = 2
            self.video_file: str | None = str(video_path)
            self.video_results_folder = results_dir
            self.video_loader = object()
            self.num_frames = 4
            self.frame_number = 0
            self.dirty = False
            self.image = QtGui.QImage(64, 64, QtGui.QImage.Format_RGB888)
            self.image.fill(QtGui.QColor(40, 80, 120))
            self.filename = str(tmp_path / "single.png")
            self.pred_worker = None
            self.stop_prediction_flag = False
            self.seg_pred_thread = None
            self.tracker_runtime_config = None
            self.caches_cleared = 0
            self.reloaded_frames: list[int] = []
            self.finalized_msgs: list[str] = []
            self.loaded_canvas_shapes: list[Any] = []

        def _get_current_model_config(self) -> ModelConfig:
            return cfg

        def _current_text_prompt(self) -> str:
            return ""

        def _scan_prediction_folder(self, _folder: str) -> None:
            pass

        def _setup_prediction_folder_watcher(
            self, _folder: str, start_frame: int | None = None
        ) -> None:
            del start_frame

        def _update_progress_bar(self, _progress: int) -> None:
            pass

        def _cleanup_prediction_worker(self) -> None:
            self.pred_worker = None
            self.seg_pred_thread = None

        def _finalize_prediction_progress(self, msg: str = "") -> None:
            self.finalized_msgs.append(msg)

        def _clear_frame_annotation_caches(self) -> None:
            self.caches_cleared += 1

        def _show_frame_on_canvas(self, frame_idx: int) -> None:
            self.reloaded_frames.append(int(frame_idx))

        def loadShapes(self, shapes: list[Any], replace: bool = True) -> None:
            del replace
            self.loaded_canvas_shapes = list(shapes)
            self.canvas.shapes = list(shapes)

        def setDirty(self) -> None:
            self.dirty = True

    try:
        host = _DummyHost()
        # 1. Video Pred with zero seed shapes
        host.predict_from_next_frame()
        thread = host.seg_pred_thread
        assert thread is not None
        _wait_for_thread(app, thread, lambda: bool(host.reloaded_frames))

        assert host.caches_cleared == 1
        assert host.reloaded_frames == [0]
        assert host.finalized_msgs == ["demo_frame_plugin prediction worker finished."]
        assert host.stepSizeWidget.predict_button.text() == "Pred"

        reloaded = AnnotationStore.for_frame_path(results_dir / "arena_000000000.json")
        rec0 = reloaded.get_frame_fast(0)
        rec2 = reloaded.get_frame_fast(2)
        assert rec0 is not None and rec2 is not None
        assert [s["label"] for s in rec0["shapes"]] == ["manual_roi", "demo_f0"]
        assert rec2["shapes"][0]["label"] == "demo_f2"

        # 2. Standalone image Pred mode
        host.video_file = None
        host.predict_from_next_frame()
        img_thread = host.seg_pred_thread
        assert img_thread is not None
        _wait_for_thread(app, img_thread, lambda: bool(host.loaded_canvas_shapes))
        assert [s.label for s in host.loaded_canvas_shapes] == ["img_det"]
        assert host.loaded_canvas_shapes[0].other_data["demo_score"] == 0.99
        assert host.dirty is True
        host.close()
    finally:
        assert unregister_video_frame_model("demo_frame_plugin") is True


def test_predict_is_ready_finalizes_progress_watcher_on_worker_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("qtpy")
    from qtpy import QtWidgets

    from annolid.gui.mixins.prediction_execution_mixin import PredictionExecutionMixin
    from annolid.gui.widgets.step_size_widget import StepSizeWidget

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((str(title), str(text))),
    )

    class _Host(QtWidgets.QMainWindow, PredictionExecutionMixin):
        def __init__(self) -> None:
            super().__init__()
            self.stepSizeWidget = StepSizeWidget(value=1)
            self.stop_prediction_flag = True
            self._prediction_stop_requested = False
            self.finalized: list[str] = []

        def _finalize_prediction_progress(self, msg: str = "") -> None:
            self.finalized.append(msg)

    host = _Host()
    # Non-adapter built-in video model exception must still stop the progress watcher!
    host._active_prediction_adapter_run = None
    host.predict_is_ready(RuntimeError("simulated tracker crash"))
    assert host.finalized == ["Prediction failed."]
    assert host.stop_prediction_flag is False
    assert host.stepSizeWidget.predict_button.text() == "Pred"
    assert len(warnings) == 1
    assert "simulated tracker crash" in warnings[0][1]
    host.close()


def test_store_backed_label_file_deserialization_parity_and_bounded_probe_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.gui.mixins import annotation_loading_mixin as alm
    from annolid.gui.mixins.annotation_loading_mixin import AnnotationLoadingMixin
    from annolid.gui.shape import Shape

    # Verify deserialize_shape_record flattens pre-nested other_data without double-nesting.
    flat = deserialize_shape_record(
        {
            "label": "tag",
            "points": [[1.0, 2.0], [3.0, 4.0]],
            "shape_type": "rectangle",
            "other_data": {"nested_key": 1},
            "top_key": 2,
        }
    )
    assert flat["other_data"] == {"nested_key": 1, "top_key": 2}

    results_dir = tmp_path / "vid"
    results_dir.mkdir()
    frame0_json = results_dir / "vid_000000000.json"
    store = AnnotationStore.for_frame_path(frame0_json)

    raw_mask = np.zeros((8, 8), dtype=bool)
    raw_mask[2:6, 2:6] = True
    mask_shape = Shape(
        label="mask_obj",
        shape_type="mask",
        mask=raw_mask,
        locked=True,
    )
    mask_shape.points = [(2.0, 2.0), (5.0, 5.0)]
    encoded_mask_dict = serialize_shape(mask_shape)
    assert isinstance(encoded_mask_dict["mask"], str)

    store.put_frame(
        0,
        {
            "version": "5.0.1",
            "flags": {"has_ocr": True},
            "caption": "FRAME 0 CAPTION",
            "imagePath": "vid_000000000.png",
            "imageWidth": 160,
            "imageHeight": 120,
            "ocr": {"model_id": "llamaindex/OCRia-nano-1", "text": "HELLO"},
            "shapes": [
                {
                    "label": "ocr_text",
                    "points": [[10.0, 10.0], [50.0, 10.0], [50.0, 25.0], [10.0, 25.0]],
                    "shape_type": "polygon",
                    "group_id": "7",
                    "flags": {"ocr": True},
                    "description": "HELLO",
                    "ocr_confidence": 0.97,
                    "ocr_model": "llamaindex/OCRia-nano-1",
                    "ocr_script": "latin",
                },
                encoded_mask_dict,
            ],
        },
    )

    class _LoaderHost(AnnotationLoadingMixin):
        _FRAME_STORE_HAS_FRAME_CACHE_MAX_ENTRIES = 3
        _pred_res_folder_suffix = "_pred"

        def __init__(self) -> None:
            self._config = {"label_flags": {}, "keep_prev": False}
            self.video_results_folder = results_dir
            self.annotation_dir = None
            self.caption_widget = None
            self.video_file = ""
            self.num_frames = 10
            self.frame_number = 0
            self.labelFile = None
            self.loaded_shapes: list[Shape] = []
            self.canvas = type(
                "_C",
                (),
                {
                    "setBehaviorText": lambda self, _t: None,
                    "setNegativeFrame": lambda self, _v: None,
                    "shapesBackups": [],
                },
            )()

        def loadShapes(self, shapes: list[Shape], replace: bool = True) -> None:
            del replace
            self.loaded_shapes = list(shapes)

        def update_flags_from_file(self, _lf: Any) -> None:
            pass

    host = _LoaderHost()

    # 1. Store-backed load preserves top-level metadata, decodes mask, normalizes group_id/locked, and preserves otherData.
    lf = host._load_store_backed_label_file(frame0_json)
    assert lf is not None
    assert lf.otherData == {
        "ocr": {"model_id": "llamaindex/OCRia-nano-1", "text": "HELLO"}
    }
    assert lf.get_caption() == "FRAME 0 CAPTION"
    shapes = host._materialize_label_shapes(lf.shapes)
    assert len(shapes) == 2
    ocr_shp, loaded_mask_shp = shapes
    assert ocr_shp.group_id == 7
    assert ocr_shp.other_data["ocr_confidence"] == 0.97
    assert ocr_shp.other_data["ocr_model"] == "llamaindex/OCRia-nano-1"
    assert ocr_shp.other_data["ocr_script"] == "latin"
    assert isinstance(loaded_mask_shp.mask, np.ndarray)
    assert loaded_mask_shp.mask.dtype == bool
    assert np.array_equal(loaded_mask_shp.mask, raw_mask)
    assert loaded_mask_shp.locked is True

    # 2. _label_candidate_cache_token probes get_frame_fast AT MOST ONCE on a miss.
    orig_fast = AnnotationStore.get_frame_fast
    probe_calls = {"count": 0}

    def _counting_fast(self: AnnotationStore, frame_idx: int) -> Any:
        probe_calls["count"] += 1
        return orig_fast(self, frame_idx)

    monkeypatch.setattr(AnnotationStore, "get_frame_fast", _counting_fast)
    missing_candidate = results_dir / "vid_000000005.json"
    assert host._label_candidate_cache_token(missing_candidate) is None
    assert probe_calls["count"] == 1

    # 3. Probe cache is a bounded OrderedDict evicting LRU entries beyond max size (3).
    for idx in range(1, 6):
        host._annotation_store_has_frame(str(results_dir / f"vid_{idx:09d}.json"))
    cache = getattr(host, host._FRAME_STORE_HAS_FRAME_CACHE_KEY)
    assert isinstance(cache, OrderedDict)
    assert len(cache) <= 3

    # 4. loadPredictShapes uses _load_store_backed_label_file even when token_kind == "store".
    class _FailLabelFile:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            raise AssertionError("LabelFile should not be constructed for store frames")

    monkeypatch.setattr(alm, "LabelFile", _FailLabelFile)
    host._PREFER_ANNOTATION_STORE_OVER_FRAME_JSON = False
    host._clear_frame_annotation_caches()
    assert host.loadPredictShapes(0, str(results_dir / "vid_000000000.png")) is True
    assert len(host.loaded_shapes) == 2
    assert host.loaded_shapes[0].other_data["ocr_confidence"] == 0.97


def test_infer_model_family_ignores_ancestor_dir_keywords_and_prioritizes_yolo_leaf() -> (
    None
):
    from annolid.gui.mixins.model_identity_mixin import ModelIdentityMixin
    from annolid.gui.models_registry import infer_model_family

    # Ancestor folder names like "sam", "dino", "cutie", or "ocr" must not hijack custom YOLO checkpoints.
    assert (
        infer_model_family("/Users/sam/weights/best.pt", "/Users/sam/weights/best.pt")
        == "yolo"
    )
    assert ModelIdentityMixin._is_yolo_model(
        "/Users/sam/weights/best.pt", "/Users/sam/weights/best.pt"
    )
    assert (
        infer_model_family("/data/dino_study/yolo11n.pt", "/data/dino_study/yolo11n.pt")
        == "yolo"
    )
    assert (
        infer_model_family(
            "/data/cutie_vs_yolo/yolo_best.pt", "/data/cutie_vs_yolo/yolo_best.pt"
        )
        == "yolo"
    )
    assert (
        infer_model_family("/data/ocr_study/best.pt", "/data/ocr_study/best.pt")
        == "yolo"
    )

    # Explicit non-YOLO identifiers and managed run paths still resolve accurately.
    assert (
        infer_model_family(
            "runs/dino_kpseg/train/weights/best.pt",
            "runs/dino_kpseg/train/weights/best.pt",
        )
        == "dino_kpseg"
    )
    assert (
        infer_model_family(
            "cutie_custom:/Users/alice/yolo_dir/my_cutie.pth",
            "/Users/alice/yolo_dir/my_cutie.pth",
        )
        == "cutie"
    )
    assert infer_model_family("CoWTracker", "facebook/cowtracker") == "cowtracker"


def test_probe_annotation_store_sees_unflushed_live_session_and_isolates_corrupt_shapes(
    tmp_path: Path,
) -> None:
    from annolid.gui.mixins.annotation_loading_mixin import AnnotationLoadingMixin

    results_dir = tmp_path / "live"
    results_dir.mkdir()
    frame0_json = results_dir / "live_000000000.json"
    store = AnnotationStore.for_frame_path(frame0_json)

    class _Host(AnnotationLoadingMixin):
        def __init__(self) -> None:
            self._config = {"label_flags": {}, "keep_prev": False}
            self.video_results_folder = results_dir

    host = _Host()

    # Before any writes, store does not exist on disk and probe returns False.
    assert host._annotation_store_has_frame(str(frame0_json)) is False

    # Inside an active write_session with a large flush interval, frame 0 sits ONLY
    # in memory; live buffer signature must invalidate the negative cache immediately.
    with AnnotationStore.write_session(
        results_dir, flush_every=64, flush_interval_s=60.0
    ):
        store.put_frame(
            0,
            {
                "version": "5.0.1",
                "flags": {},
                "imagePath": "live_000000000.png",
                "imageWidth": 100,
                "imageHeight": 80,
                "shapes": [
                    {
                        "label": "valid_box",
                        "points": [[1.0, 2.0], [10.0, 20.0]],
                        "shape_type": "rectangle",
                        "flags": {},
                    },
                    # Malformed shape missing required "label" key must be skipped,
                    # not wipe out valid_box.
                    {
                        "points": [[3.0, 4.0], [8.0, 9.0]],
                        "shape_type": "rectangle",
                    },
                ],
            },
        )
        assert not store.store_path.exists()
        assert host._annotation_store_has_frame(str(frame0_json)) is True
        token = host._label_candidate_cache_token(frame0_json)
        assert token is not None and token[0] == "store_preferred"

        lf = host._load_store_backed_label_file(frame0_json)
        assert lf is not None
        assert len(lf.shapes) == 1
        assert lf.shapes[0]["label"] == "valid_box"


def test_frame_result_store_mask_validation_eof_streaming_and_ocr_stop_preserves_sidecars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.domain.ocr import OCRLine, OCRPageResult
    from annolid.gui.shape import Shape
    from annolid.services import ocr_service

    results_dir = tmp_path / "stream"
    fs = FrameResultStore(results_dir, persist_json=False)
    with pytest.raises(ValueError, match="non-negative"):
        fs.read_frame(-1)
    with pytest.raises(ValueError, match="non-negative"):
        fs.write_frame(-1, [], width=10, height=10)

    # Raw NumPy mask in dict + Shape instance both serialize cleanly without crashing JSON.
    mask_arr = np.zeros((6, 6), dtype=bool)
    mask_arr[1:4, 1:4] = True
    shp_obj = Shape(label="from_shape_obj", shape_type="rectangle")
    shp_obj.points = [(1.0, 1.0), (5.0, 5.0)]
    fs.write_frame(
        0,
        [
            {
                "label": "raw_mask_dict",
                "points": [[1.0, 1.0], [4.0, 4.0]],
                "shape_type": "mask",
                "mask": mask_arr,
                "flags": {},
            },
            shp_obj,
        ],
        width=64,
        height=64,
    )
    saved0 = fs.read_frame(0)
    assert saved0 is not None
    assert [s["label"] for s in saved0["shapes"]] == ["raw_mask_dict", "from_shape_obj"]
    assert isinstance(saved0["shapes"][0]["mask"], str)

    # Unknown container frame count (CAP_PROP_FRAME_COUNT == 0) streams until EOF.
    dummy_vid = tmp_path / "vfr.webm"
    dummy_vid.write_bytes(b"fake")

    class _FakeCap:
        def __init__(self, total_reported: int, actual_frames: int) -> None:
            self._reported = total_reported
            self._actual = actual_frames
            self._pos = 0
            self.read_calls = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(self._reported)
            if prop == cv2.CAP_PROP_FPS:
                return 10.0
            return 0.0

        def set(self, prop: int, val: float) -> bool:
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self._pos = int(val)
            return True

        def grab(self) -> bool:
            if self._pos >= self._actual:
                return False
            self._pos += 1
            return True

        def read(self) -> tuple[bool, Any]:
            self.read_calls += 1
            if self._pos >= self._actual:
                return False, None
            self._pos += 1
            return True, np.zeros((32, 48, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    class _Recorder(BaseVideoFrameProcessor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.frames: list[int] = []

        def infer_frame(
            self,
            frame_rgb: Any,
            *,
            frame_index: int,
            timestamp_s: float,
            fps: float,
        ) -> FramePredictionOutput:
            del frame_rgb, timestamp_s, fps
            self.frames.append(frame_index)
            return FramePredictionOutput(shapes=[])

    # 1) CAP_PROP_FRAME_COUNT == 0 -> streams frames 0, 2, 4 with step=2.
    monkeypatch.setattr(cv2, "VideoCapture", lambda _p: _FakeCap(0, 5))
    rec_vfr = _Recorder(dummy_vid, results_folder=tmp_path / "vfr_out")
    rec_vfr.process_video_frames(start_frame=0, end_frame=-1, step=2)
    assert rec_vfr.frames == [0, 2, 4]
    assert rec_vfr.last_end_frame == 4

    # 2) Truncated video reporting 1000 frames (actually 2) stops cleanly after EOF.
    trunc_cap = _FakeCap(1000, 2)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _p: trunc_cap)
    rec_trunc = _Recorder(dummy_vid, results_folder=tmp_path / "trunc_out")
    rec_trunc.process_video_frames(start_frame=0, end_frame=-1, step=1)
    assert rec_trunc.frames == [0, 1]
    assert trunc_cap.read_calls <= 12  # stopped after 8 consecutive EOFs, not 1000

    # 3) OcriaVideoProcessor stopped early does NOT overwrite existing complete _ocr.csv.
    ocr_dir = tmp_path / "ocr_sidecar"
    ocr_dir.mkdir()
    existing_csv = ocr_dir / "ocr_sidecar_ocr.csv"
    existing_csv.write_text("KEEP_FULL_EXPORT\n", encoding="utf-8")

    monkeypatch.setattr(cv2, "VideoCapture", lambda _p: _FakeCap(5, 5))

    class _FakeEngine:
        def recognize_page(
            self, *_a: Any, frame_index: int = 0, **_kw: Any
        ) -> OCRPageResult:
            return OCRPageResult(
                source_type="video_frame",
                source_path=str(dummy_vid),
                frame_index=frame_index,
                width=48,
                height=32,
                lines=(OCRLine(text="PARTIAL", bbox=(1, 1, 10, 10), confidence=0.9),),
                text="PARTIAL",
                markdown="PARTIAL",
                backend="ocria-nano-onnx",
            )

    class _StopAfterOne:
        def __init__(self) -> None:
            self.n = 0

        def is_stopped(self) -> bool:
            self.n += 1
            return self.n > 1

    proc = ocr_service.OcriaVideoProcessor(
        video_path=dummy_vid,
        results_folder=ocr_dir,
        engine=_FakeEngine(),
        save_sidecars=True,
    )
    proc.set_pred_worker(_StopAfterOne())
    assert proc.process_video_frames(start_frame=0, end_frame=-1, step=1) == "Stopped"
    assert existing_csv.read_text(encoding="utf-8") == "KEEP_FULL_EXPORT\n"


def test_adapter_error_isolation_start_failure_cleanup_and_image_mask_fidelity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("qtpy")
    from qtpy import QtCore, QtGui, QtWidgets

    from annolid.gui.mixins.prediction_execution_mixin import PredictionExecutionMixin
    from annolid.gui.prediction_adapters import (
        PredictionContext,
        PredictionModelAdapter,
        PredictionPlan,
        VideoFrameProcessorAdapter,
        _apply_shape_dicts_to_canvas,
    )
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.step_size_widget import StepSizeWidget
    from annolid.gui.workers import FlexibleWorker

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((str(title), str(text))),
    )

    # 1. compute_frame_window preserves end_frame=-1 when num_frames is unknown (0).
    unknown_ctx = PredictionContext(
        window=None,
        model_config=None,
        model_identifier="demo",
        model_weight="demo.onnx",
        model_family="demo",
        frame_number=0,
        num_frames=0,
        step_size=2,
    )
    assert unknown_ctx.compute_frame_window() == (0, -1, 2, -1)

    # 2. _apply_shape_dicts_to_canvas decodes base64 masks, normalizes locked/group_id, and skips corrupt shapes.
    raw_mask = np.zeros((6, 6), dtype=bool)
    raw_mask[1:5, 1:5] = True
    encoded_mask = serialize_shape(
        Shape(label="seg_mask", shape_type="mask", mask=raw_mask, locked=True)
    )
    encoded_mask["points"] = [[1.0, 1.0], [5.0, 5.0]]
    encoded_mask["group_id"] = "4"

    class _CanvasHost:
        def __init__(self) -> None:
            self.canvas = type("_C", (), {"shapes": []})()
            self.loaded: list[Shape] = []
            self.dirty = False

        def loadShapes(self, shapes: list[Shape], replace: bool = True) -> None:
            del replace
            self.loaded = list(shapes)

        def setDirty(self) -> None:
            self.dirty = True

    c_host = _CanvasHost()
    added = _apply_shape_dicts_to_canvas(
        c_host,
        [encoded_mask, {"points": [[1, 1]]}],  # 2nd entry is malformed (missing label)
    )
    assert added == 1
    assert c_host.loaded[0].group_id == 4
    assert c_host.loaded[0].locked is True
    assert isinstance(c_host.loaded[0].mask, np.ndarray)
    assert np.array_equal(c_host.loaded[0].mask, raw_mask)

    # 3. 1-arg image_infer_fn returning FramePredictionOutput works seamlessly.
    img_host = _CanvasHost()
    img_host.image = QtGui.QImage(32, 32, QtGui.QImage.Format_RGB888)
    img_host.filename = str(tmp_path / "img.png")
    adapter_1arg = VideoFrameProcessorAdapter(
        name="one_arg_model",
        processor_factory=lambda _c: None,
        identifiers=("one_arg_model",),
        image_infer_fn=lambda img: FramePredictionOutput(
            shapes=[
                {
                    "label": f"h{img.shape[0]}",
                    "points": [[1.0, 1.0], [10.0, 10.0]],
                    "shape_type": "rectangle",
                }
            ]
        ),
    )
    img_ctx = PredictionContext(
        window=img_host,
        model_config=None,
        model_identifier="one_arg_model",
        model_weight="one_arg_model.onnx",
        model_family="one_arg_model",
    )
    plan = adapter_1arg.build_image_plan(img_ctx)
    assert plan is not None
    out = plan.task_function(**plan.task_kwargs)
    adapter_1arg.on_completed(img_ctx, plan, out, stopped=False)
    assert [s.label for s in img_host.loaded] == ["h32"]

    # 4. Failing adapter.on_completed() is isolated (no fallthrough, resets flags)
    #    and failing QThread.start() finalizes the progress watcher.
    class _BrokenAdapter(PredictionModelAdapter):
        name = "broken_adapter"

        def matches(self, ctx: PredictionContext) -> bool:
            del ctx
            return True

        def on_completed(self, ctx, plan, result, *, stopped: bool) -> None:
            del ctx, plan, result, stopped
            raise RuntimeError("hook exploded")

    class _ExecHost(QtWidgets.QMainWindow, PredictionExecutionMixin):
        def __init__(self) -> None:
            super().__init__()
            self.stepSizeWidget = StepSizeWidget(value=1)
            self.video_results_folder = tmp_path
            self.stop_prediction_flag = True
            self._prediction_stop_requested = True
            self._skip_tracking_csv_overwrite_for_keypoint_round = True
            self.seg_pred_thread = None
            self.pred_worker = None
            self.finalized: list[str] = []
            self.reloaded: list[int] = []
            self.frame_number = 0
            self.video_loader = None

        def _setup_prediction_folder_watcher(
            self, _folder: str, start_frame=None
        ) -> None:
            del start_frame

        def _finalize_prediction_progress(self, msg: str = "") -> None:
            self.finalized.append(msg)

        def _show_frame_on_canvas(self, idx: int) -> None:
            self.reloaded.append(int(idx))

        def _update_progress_bar(self, _pct: int) -> None:
            pass

        def _cleanup_prediction_worker(self) -> None:
            pass

    host = _ExecHost()
    host._active_prediction_adapter_run = (
        _BrokenAdapter(),
        PredictionContext(
            window=host,
            model_config=None,
            model_identifier="broken",
            model_weight="broken.onnx",
            model_family="broken",
        ),
        PredictionPlan(task_function=lambda: "ok", is_video=True),
    )
    host.predict_is_ready("ok")
    assert host._prediction_stop_requested is False
    assert host._skip_tracking_csv_overwrite_for_keypoint_round is False
    assert host.finalized == ["Prediction worker finished."]
    assert any("hook exploded" in text for _title, text in warnings)

    # Simulate QThread.start() failure -> watcher must be finalized.
    host.finalized.clear()

    def _boom_start(self: Any) -> None:
        raise RuntimeError("cannot start thread")

    monkeypatch.setattr(QtCore.QThread, "start", _boom_start)
    with pytest.raises(RuntimeError, match="cannot start thread"):
        host._launch_prediction_worker(
            FlexibleWorker(task_function=lambda: "ok"),
            watch_start_frame=0,
            is_video=True,
        )
    assert host.finalized == ["Prediction failed to start."]
    assert host.stop_prediction_flag is False
    host.close()


def _make_sample_pdf(path: Path) -> Path:
    """Create a 3-page PDF: digital page 1, scanned image-only page 2, digital page 3."""
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    try:
        # Page 1 (0-based idx 0): born-digital text (>= 20 chars)
        p0 = doc.new_page(width=360, height=240)
        p0.insert_text((36, 60), "EXPERIMENT PROTOCOL PAGE ONE", fontsize=14)
        p0.insert_text((36, 120), "SUBJECT MOUSE 42 COHORT A", fontsize=12)

        # Page 2 (0-based idx 1): scanned raster-only page (0 embedded text chars)
        p1 = doc.new_page(width=360, height=240)
        img = np.full((120, 180, 3), 240, dtype=np.uint8)
        img[30:70, 20:160] = 30
        ok, png_bytes = cv2.imencode(".png", img)
        assert ok
        p1.insert_image(pymupdf.Rect(20, 20, 340, 220), stream=png_bytes.tobytes())

        # Page 3 (0-based idx 2): born-digital text (>= 20 chars)
        p2 = doc.new_page(width=360, height=240)
        p2.insert_text((36, 80), "RESULTS TABLE SUMMARY PAGE THREE", fontsize=14)

        doc.save(str(path))
    finally:
        doc.close()
    return path


def test_pdf_page_stack_video_loader_and_video_workflow_factory(tmp_path: Path) -> None:
    from annolid.data.videos import DEFAULT_PDF_PAGE_DPI, PdfPageStackVideo
    from annolid.gui.mixins.video_workflow_mixin import VideoWorkflowMixin

    pdf_path = _make_sample_pdf(tmp_path / "study.pdf")

    loader = VideoWorkflowMixin._create_video_loader(str(pdf_path))
    assert isinstance(loader, PdfPageStackVideo)
    assert loader.dpi == DEFAULT_PDF_PAGE_DPI
    assert loader.total_frames() == 3
    assert loader.get_fps() == 1.0

    f0 = loader.load_frame(0)
    f1 = loader.load_frame(1)
    f2 = loader.load_frame(2)
    assert f0.dtype == np.uint8 and f0.ndim == 3 and f0.shape[2] == 3
    assert f0.shape == (loader.get_height(), loader.get_width(), 3)
    assert f1.shape == f0.shape and f2.shape == f0.shape
    # Expected 200 DPI render of 360x240 pt page -> 1000x667 px
    assert abs(loader.get_width() - round(360 * 200 / 72.0)) <= 1
    assert abs(loader.get_height() - round(240 * 200 / 72.0)) <= 1

    batch = loader.get_frames_between(0, 2)
    assert batch.shape == (2, loader.get_height(), loader.get_width(), 3)

    loader.release()
    with pytest.raises(RuntimeError, match="released"):
        loader.load_frame(0)


def test_ocria_pdf_processor_auto_ocr_only_roi_merge_and_stop(tmp_path: Path) -> None:
    from annolid.data.videos import PdfPageStackVideo
    from annolid.domain.ocr import OCRLine, OCRPageResult
    from annolid.services.ocr_service import OcriaPdfProcessor

    pdf_path = _make_sample_pdf(tmp_path / "protocol.pdf")
    results_dir = tmp_path / "protocol"
    results_dir.mkdir()

    # Pre-seed page 0 with a manual annotation and caption to verify non-destructive merge.
    seed_store = AnnotationStore.for_frame_path(results_dir / "protocol_000000000.json")
    seed_store.put_frame(
        0,
        {
            "version": "5.0.1",
            "flags": {},
            "caption": "Manual PDF page note",
            "shapes": [
                {
                    "label": "manual_highlight",
                    "points": [[5.0, 5.0], [50.0, 50.0]],
                    "shape_type": "rectangle",
                    "flags": {},
                }
            ],
            "imagePath": "protocol_000000000.png",
            "imageWidth": 1000,
            "imageHeight": 667,
        },
    )

    class _FakePdfOcrEngine:
        def __init__(self) -> None:
            self.called_pages: list[int] = []

        def recognize_page(
            self,
            rgb: np.ndarray,
            *,
            source_type: str = "pdf_page",
            source_path: str | None = None,
            page_index: int | None = None,
            frame_index: int | None = None,
            roi: tuple[int, int, int, int] | None = None,
            **_extra: Any,
        ) -> OCRPageResult:
            del roi
            pnum = int(page_index or 1)
            self.called_pages.append(pnum)
            text = f"SCANNED PAGE {pnum}"
            return OCRPageResult(
                source_type="pdf_page" if source_type == "pdf_page" else "image",
                source_path=source_path,
                page_index=pnum,
                frame_index=frame_index,
                width=int(rgb.shape[1]),
                height=int(rgb.shape[0]),
                lines=(
                    OCRLine(
                        text=text,
                        bbox=(40.0, 50.0, 320.0, 95.0),
                        confidence=0.96,
                        polygon=(
                            (40.0, 50.0),
                            (320.0, 50.0),
                            (320.0, 95.0),
                            (40.0, 95.0),
                        ),
                        script="latin",
                    ),
                ),
                text=text,
                markdown=text,
                backend="ocria-nano-onnx",
                used_ocr=True,
            )

    fake_engine = _FakePdfOcrEngine()
    proc = OcriaPdfProcessor(
        pdf_path=pdf_path,
        results_folder=results_dir,
        dpi=200,
        mode="auto",
        engine=fake_engine,
        persist_json=False,
    )
    msg = proc.process_pdf_pages(start_frame=0, end_frame=-1, step=1)
    assert "PDF OCR completed" in msg
    assert proc.last_frames_processed == 3
    assert proc.last_digital_pages == 2
    assert proc.last_ocr_pages == 1
    assert fake_engine.called_pages == [2]  # only scanned page 2 needed ONNX OCR

    # Verify page dimensions align with PdfPageStackVideo at 200 DPI and manual shapes survive.
    with PdfPageStackVideo(pdf_path, dpi=200) as stack:
        reloaded = AnnotationStore.for_frame_path(
            results_dir / "protocol_000000000.json"
        )
        rec0 = reloaded.get_frame_fast(0)
        rec1 = reloaded.get_frame_fast(1)
        rec2 = reloaded.get_frame_fast(2)
        assert rec0 is not None and rec1 is not None and rec2 is not None
        assert abs(int(rec0["imageWidth"]) - stack.get_width()) <= 1
        assert abs(int(rec0["imageHeight"]) - stack.get_height()) <= 1
        assert rec0["caption"] == "Manual PDF page note"
        labels0 = [s["label"] for s in rec0["shapes"]]
        assert "manual_highlight" in labels0 and "ocr_text" in labels0
        assert any(
            "EXPERIMENT PROTOCOL" in str(s.get("description", ""))
            for s in rec0["shapes"]
        )
        assert rec1["shapes"][0]["description"] == "SCANNED PAGE 2"
        assert rec1["caption"] == "SCANNED PAGE 2"
        assert any(
            "RESULTS TABLE" in str(s.get("description", "")) for s in rec2["shapes"]
        )

    assert (results_dir / "protocol_ocr.md").is_file()
    assert (results_dir / "protocol_ocr.csv").is_file()
    assert (results_dir / "protocol_ocr.json").is_file()

    # ocr_only mode forces ONNX OCR on every page and replaces previous OCR shapes while keeping manual_highlight.
    fake_engine2 = _FakePdfOcrEngine()
    proc_ocr = OcriaPdfProcessor(
        pdf_path=pdf_path,
        results_folder=results_dir,
        dpi=200,
        mode="ocr_only",
        engine=fake_engine2,
        replace_existing_ocr=True,
    )
    proc_ocr.process_pdf_pages(start_frame=0, end_frame=1, step=1)
    assert fake_engine2.called_pages == [1, 2]
    rec0_after = AnnotationStore.for_frame_path(
        results_dir / "protocol_000000000.json"
    ).get_frame_fast(0)
    assert rec0_after is not None
    assert [s["label"] for s in rec0_after["shapes"]] == [
        "manual_highlight",
        "ocr_text",
    ]
    assert rec0_after["shapes"][1]["description"] == "SCANNED PAGE 1"

    # ROI filter on digital page 0 keeps only top text line.
    roi_dir = tmp_path / "protocol_roi"
    proc_roi = OcriaPdfProcessor(
        pdf_path=pdf_path,
        results_folder=roi_dir,
        dpi=200,
        mode="auto",
        roi=(0, 0, 1000, 220),
        engine=_FakePdfOcrEngine(),
    )
    proc_roi.process_pdf_pages(start_frame=0, end_frame=0, step=1)
    rec_roi = AnnotationStore.for_frame_path(
        roi_dir / "protocol_roi_000000000.json"
    ).get_frame_fast(0)
    assert rec_roi is not None
    descriptions_roi = [str(s.get("description", "")) for s in rec_roi["shapes"]]
    assert any("EXPERIMENT PROTOCOL" in d for d in descriptions_roi)
    assert not any("SUBJECT MOUSE 42" in d for d in descriptions_roi)

    # Cooperative stop returns "Stopped" and preserves existing _ocr.md sidecar.
    md_path = results_dir / "protocol_ocr.md"
    md_path.write_text("KEEP_COMPLETE_PDF_MD\n", encoding="utf-8")

    class _StopAfterOne:
        def __init__(self) -> None:
            self.n = 0

        def is_stopped(self) -> bool:
            self.n += 1
            return self.n > 1

    proc_stop = OcriaPdfProcessor(
        pdf_path=pdf_path,
        results_folder=results_dir,
        dpi=200,
        mode="auto",
        engine=_FakePdfOcrEngine(),
    )
    proc_stop.set_pred_worker(_StopAfterOne())
    assert proc_stop.process_pdf_pages(start_frame=0, end_frame=-1, step=1) == "Stopped"
    assert proc_stop.last_frames_processed == 1
    assert md_path.read_text(encoding="utf-8") == "KEEP_COMPLETE_PDF_MD\n"


def test_predict_mixin_pdf_ocr_canvas_stack_viewer_mode_and_pdf_controls_button(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("qtpy")
    from qtpy import QtWidgets

    from annolid.data.videos import PdfPageStackVideo
    from annolid.domain.ocr import OCRLine, OCRPageResult
    from annolid.gui.mixins.annotation_loading_mixin import AnnotationLoadingMixin
    from annolid.gui.mixins.model_identity_mixin import ModelIdentityMixin
    from annolid.gui.mixins.prediction_execution_mixin import PredictionExecutionMixin
    from annolid.gui.models_registry import ModelConfig
    from annolid.gui.widgets.pdf_controls import PdfControlsWidget
    from annolid.gui.widgets.pdf_manager import PdfManager
    from annolid.gui.widgets.step_size_widget import StepSizeWidget
    from annolid.services import ocr_service

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    pdf_path = _make_sample_pdf(tmp_path / "paper.pdf")
    results_dir = tmp_path / "paper"
    results_dir.mkdir()

    class _FakeEngine:
        def recognize_page(
            self,
            rgb: np.ndarray,
            *,
            source_path: str | None = None,
            page_index: int | None = None,
            frame_index: int | None = None,
            **_kw: Any,
        ) -> OCRPageResult:
            pnum = int(page_index or 1)
            txt = f"OCR PAGE {pnum}"
            return OCRPageResult(
                source_type="pdf_page",
                source_path=source_path,
                page_index=pnum,
                frame_index=frame_index,
                width=int(rgb.shape[1]),
                height=int(rgb.shape[0]),
                lines=(
                    OCRLine(
                        text=txt,
                        bbox=(20.0, 20.0, 220.0, 60.0),
                        confidence=0.94,
                        script="latin",
                    ),
                ),
                text=txt,
                markdown=txt,
                backend="ocria-nano-onnx",
                used_ocr=True,
            )

    monkeypatch.setattr(
        ocr_service, "get_cached_ocria_engine", lambda *a, **kw: _FakeEngine()
    )
    info_dialogs: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda _p, title, text: info_dialogs.append((str(title), str(text))),
    )

    class _DummyCanvas:
        def __init__(self) -> None:
            self.shapes: list[Any] = []
            self.shapesBackups: list[Any] = []

        def setBehaviorText(self, _text: Any) -> None:
            pass

        def setNegativeFrame(self, _val: bool) -> None:
            pass

    class _PdfPredHost(
        QtWidgets.QMainWindow,
        ModelIdentityMixin,
        PredictionExecutionMixin,
        AnnotationLoadingMixin,
    ):
        _pred_res_folder_suffix = "_pred"

        def __init__(self, loader: PdfPageStackVideo) -> None:
            super().__init__()
            self._config = {"label_flags": {}, "keep_prev": False}
            self.canvas = _DummyCanvas()
            self.stepSizeWidget = StepSizeWidget(value=1)
            self.step_size = 1
            self.video_file: str | None = str(pdf_path)
            self.video_results_folder: Path | None = results_dir
            self.annotation_dir: Path | None = results_dir
            self.video_loader: Any = loader
            self.num_frames = loader.total_frames()
            self.frame_number = 0
            self.dirty = False
            self.caption_widget = None
            self.labelFile = None
            self.pred_worker = None
            self.stop_prediction_flag = False
            self.seg_pred_thread = None
            self.tracker_runtime_config = None
            self.caches_cleared = 0
            self.reloaded_frames: list[int] = []
            self.finalized_msgs: list[str] = []
            self.loaded_shapes: list[Any] = []
            self.opened_videos: list[str] = []
            self.pdf_manager: Any = None

        def _get_current_model_config(self) -> ModelConfig:
            return ModelConfig(
                "OCRia-nano-1 (ONNX OCR)",
                "ocria_nano_ocr",
                "OCRIA_NANO_ONNX",
                family="ocr",
                requires_seed_shapes=False,
                supports_video=True,
                supports_image=True,
                supports_pdf=True,
            )

        def _current_text_prompt(self) -> str:
            return ""

        def _ensure_ocr_runtime_for_prediction(self) -> bool:
            return True

        def _scan_prediction_folder(self, _folder: str) -> None:
            pass

        def _setup_prediction_folder_watcher(
            self, _folder: str, start_frame: int | None = None
        ) -> None:
            del start_frame

        def _update_progress_bar(self, _progress: int) -> None:
            pass

        def _cleanup_prediction_worker(self) -> None:
            self.pred_worker = None
            self.seg_pred_thread = None

        def _finalize_prediction_progress(self, msg: str = "") -> None:
            self.finalized_msgs.append(msg)

        def _clear_frame_annotation_caches(self) -> None:
            self.caches_cleared += 1
            super()._clear_frame_annotation_caches()

        def _show_frame_on_canvas(self, frame_idx: int) -> None:
            self.reloaded_frames.append(int(frame_idx))

        def loadShapes(self, shapes: list[Any], replace: bool = True) -> None:
            del replace
            self.loaded_shapes = list(shapes)
            self.canvas.shapes = list(shapes)

        def update_flags_from_file(self, _lf: Any) -> None:
            pass

        def openVideo(
            self,
            _value: bool = False,
            from_video_list: bool = False,
            video_path: str | None = None,
            programmatic_call: bool = False,
        ) -> None:
            del _value, from_video_list, programmatic_call
            if video_path:
                self.opened_videos.append(str(video_path))
                self.video_file = str(video_path)

    # A. Canvas Page-Stack mode: open PDF as video loader, click Pred with 0 shapes.
    stack_loader = PdfPageStackVideo(pdf_path, dpi=200)
    try:
        host = _PdfPredHost(stack_loader)
        host.predict_from_next_frame()
        thread = host.seg_pred_thread
        assert thread is not None
        _wait_for_thread(app, thread, lambda: bool(host.reloaded_frames))

        assert host.caches_cleared >= 1
        assert host.reloaded_frames == [0]
        assert host.finalized_msgs == ["PDF OCR prediction worker finished."]
        assert any("3 page(s)" in text for _t, text in info_dialogs)

        # Scrubbing pages 0 and 1 loads saved OCR shapes with full metadata via AnnotationLoadingMixin.
        assert (
            host.loadPredictShapes(0, str(results_dir / "paper_000000000.png")) is True
        )
        assert any(
            "EXPERIMENT PROTOCOL" in str(getattr(s, "description", ""))
            for s in host.loaded_shapes
        )
        assert (
            host.loaded_shapes[0].other_data["ocr_model"] == "llamaindex/OCRia-nano-1"
        )

        assert (
            host.loadPredictShapes(1, str(results_dir / "paper_000000001.png")) is True
        )
        assert [s.description for s in host.loaded_shapes] == ["OCR PAGE 2"]
        assert host.loaded_shapes[0].other_data["ocr_confidence"] == 0.94

        # B. Active PDF Viewer mode (video_file=None, pdf_manager reports page 2).
        viewer_pdf = _make_sample_pdf(tmp_path / "viewer_doc.pdf")
        host.video_file = None
        host.video_results_folder = None
        host.reloaded_frames.clear()
        host.opened_videos.clear()
        closed_pdf_calls: list[int] = []
        host.pdf_manager = type(
            "_FakePdfMgr",
            (),
            {
                "get_pdf_state": lambda self: {
                    "ok": True,
                    "has_pdf": True,
                    "path": str(viewer_pdf),
                    "current_page": 2,
                    "total_pages": 3,
                },
                "close_pdf": lambda self: closed_pdf_calls.append(1),
            },
        )()

        host.predict_from_next_frame()
        vthread = host.seg_pred_thread
        assert vthread is not None
        _wait_for_thread(app, vthread, lambda: bool(host.opened_videos))

        assert closed_pdf_calls == [1]
        assert host.opened_videos == [str(viewer_pdf)]
        assert host.reloaded_frames == [1]  # jumped back to 0-based page 1 (Page 2)
        viewer_store = AnnotationStore.for_frame_path(
            tmp_path / "viewer_doc" / "viewer_doc_000000000.json"
        )
        assert viewer_store.get_frame_fast(0) is not None
        assert viewer_store.get_frame_fast(1) is not None
        assert viewer_store.get_frame_fast(2) is not None
        host.close()
    finally:
        stack_loader.release()

    # C. PdfControlsWidget "OCR Pages (Annotate)" button + PdfManager._ocr_current_pdf_in_canvas().
    controls = PdfControlsWidget()
    clicked = {"count": 0}
    controls.ocr_pages_requested.connect(
        lambda: clicked.__setitem__("count", clicked["count"] + 1)
    )
    controls.ocr_pages_button.click()
    assert clicked["count"] == 1
    controls.close()

    class _MgrWindow(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.video_file: str | None = None
            self.frame_number = 0
            self.opened: list[str] = []
            self.refreshed_model: list[str] = []
            self.predicted = 0
            self.shown: list[int] = []
            self.ai_model_manager = type(
                "_AIMgr",
                (),
                {
                    "refresh": lambda _self,
                    name,
                    force_discovery=True: self.refreshed_model.append(str(name))
                },
            )()

        def _set_active_view(self, _mode: str) -> None:
            pass

        def openVideo(
            self,
            _value: bool = False,
            from_video_list: bool = False,
            video_path: str | None = None,
            programmatic_call: bool = False,
        ) -> None:
            del _value, from_video_list, programmatic_call
            self.video_file = str(video_path or "")
            self.opened.append(self.video_file)

        def _show_frame_on_canvas(self, idx: int) -> None:
            self.shown.append(int(idx))
            self.frame_number = int(idx)

        def predict_from_next_frame(self) -> None:
            self.predicted += 1

    mgr_win = _MgrWindow()
    stack_w = QtWidgets.QStackedWidget(mgr_win)
    pdf_mgr = PdfManager(mgr_win, stack_w)
    monkeypatch.setattr(
        pdf_mgr,
        "get_pdf_state",
        lambda: {
            "ok": True,
            "has_pdf": True,
            "path": str(pdf_path),
            "current_page": 3,
            "total_pages": 3,
        },
    )
    pdf_mgr._ocr_current_pdf_in_canvas()
    assert mgr_win.opened == [str(pdf_path)]
    assert mgr_win.refreshed_model == ["OCRia-nano-1 (ONNX OCR)"]
    assert mgr_win.shown == [2]
    assert getattr(mgr_win, "_prediction_forced_start_frame", None) == 0
    assert mgr_win.predicted == 1
    mgr_win.close()
