"""Tests for GUI controller bindings, partial-host safety, parent/tr hygiene, and listener registrations."""

from __future__ import annotations
import json
from pathlib import Path
import pytest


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


def test_depth_csv_and_time_budget_controllers() -> None:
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


def test_controller_partial_host_guards_and_mro_hooks(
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


def test_prediction_and_project_gui_controllers_unbound_safety(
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


def test_controller_binding_listeners_proxies_and_delete(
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


def test_export_and_training_gui_controllers_unbound_safety() -> None:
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


def test_studio_and_raster_gui_controllers_unbound_safety() -> None:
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


def test_controller_fallbacks_and_benchmark_wiring(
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


def test_all_gui_controllers_parent_and_tr_hygiene() -> None:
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
