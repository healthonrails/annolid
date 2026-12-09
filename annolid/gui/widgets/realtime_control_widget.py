from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, Iterable, Optional, Tuple

from qtpy import QtCore, QtWidgets

from annolid.gui.models_registry import (
    ModelConfig,
    get_model_unavailable_reason,
    get_realtime_model_registry,
)
from annolid.gui.realtime_launch import (
    _split_tcp_address,
    build_realtime_launch_payload,
)
from annolid.realtime.config import Config as RealtimeConfig


class _CollapsibleSection(QtWidgets.QFrame):
    """Lightweight collapsible container that never mutates child enabled states."""

    toggled = QtCore.Signal(bool)

    def __init__(
        self,
        title: str,
        *,
        expanded: bool = True,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setFrameShadow(QtWidgets.QFrame.Plain)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 6)
        outer.setSpacing(4)

        self.toggle_button = QtWidgets.QToolButton(self)
        self.toggle_button.setText(title)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(bool(expanded))
        self.toggle_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(
            QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow
        )
        self.toggle_button.setAutoRaise(True)
        self.toggle_button.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        font = self.toggle_button.font()
        font.setBold(True)
        self.toggle_button.setFont(font)
        self.toggle_button.toggled.connect(self._on_toggled)
        outer.addWidget(self.toggle_button)

        self.content_widget = QtWidgets.QWidget(self)
        self.content_widget.setVisible(bool(expanded))
        outer.addWidget(self.content_widget)

    def set_content_layout(self, layout: QtWidgets.QLayout) -> None:
        layout.setContentsMargins(4, 2, 4, 2)
        self.content_widget.setLayout(layout)

    def is_expanded(self) -> bool:
        return bool(self.toggle_button.isChecked())

    def set_expanded(self, expanded: bool) -> None:
        self.toggle_button.setChecked(bool(expanded))

    def _on_toggled(self, checked: bool) -> None:
        self.toggle_button.setArrowType(
            QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow
        )
        self.content_widget.setVisible(bool(checked))
        self.toggled.emit(bool(checked))


class RealtimeControlWidget(QtWidgets.QWidget):
    """
    Control panel for configuring, probing, launching, and monitoring realtime
    inference or live camera viewing.

    Emits ``start_requested(RealtimeConfig, extras)`` and ``stop_requested()``
    so the embedding window / ``RealtimeManager`` manages the worker lifecycle.
    """

    start_requested = QtCore.Signal(object, dict)
    stop_requested = QtCore.Signal()
    google_auth_check_requested = QtCore.Signal()
    google_auth_login_requested = QtCore.Signal()
    probe_source_requested = QtCore.Signal(str, str)
    eye_control_toggled = QtCore.Signal(bool)
    hand_control_toggled = QtCore.Signal(bool)
    open_output_folder_requested = QtCore.Signal(str)
    active_camera_changed = QtCore.Signal(str)

    _STATE_STYLES: ClassVar[Dict[str, Tuple[str, str]]] = {
        "idle": ("Idle", "background-color: #6e7781; color: white;"),
        "starting": ("Starting", "background-color: #0969da; color: white;"),
        "running": ("Running", "background-color: #1a7f37; color: white;"),
        "reconnecting": ("Reconnecting", "background-color: #9a6700; color: white;"),
        "stopping": ("Stopping", "background-color: #6e7781; color: white;"),
        "error": ("Error", "background-color: #cf222e; color: white;"),
    }

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        config: Optional[dict] = None,
        label_provider: Optional[Callable[[], Iterable[str]]] = None,
    ):
        super().__init__(parent)
        self._config = config or {}
        self._label_provider = label_provider
        self._custom_model_path: Optional[Path] = None
        self._runtime_registry = get_realtime_model_registry(config=self._config)
        self._updating_model_combo = False
        self._running = False
        self._pre_viewer_only_publish_frames: Optional[bool] = None
        self._segments_saved_count = 0

        self._build_ui()
        self._load_defaults()
        self.set_running(False)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        main_layout.addWidget(self._build_telemetry_card())

        self.tabs = QtWidgets.QTabWidget(self)
        setup_scroll, setup_layout = self._make_scroll_tab()
        run_scroll, run_layout = self._make_scroll_tab()
        self._startup_locked_widgets: list[QtWidgets.QWidget] = []

        self._build_setup_tab(setup_layout)
        self._build_run_tab(run_layout)

        self.tabs.addTab(setup_scroll, self.tr("Setup"))
        self.tabs.addTab(run_scroll, self.tr("Run & Output"))
        main_layout.addWidget(self.tabs, 1)

        self._build_action_footer(main_layout)

    def _build_telemetry_card(self) -> QtWidgets.QFrame:
        telemetry_frame = QtWidgets.QFrame(self)
        telemetry_frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        telemetry_layout = QtWidgets.QVBoxLayout(telemetry_frame)
        telemetry_layout.setContentsMargins(8, 6, 8, 6)
        telemetry_layout.setSpacing(4)

        header_row = QtWidgets.QHBoxLayout()
        header_row.setSpacing(6)
        title_label = QtWidgets.QLabel(self.tr("Realtime Session"))
        title_font = title_label.font()
        title_font.setBold(True)
        title_label.setFont(title_font)

        self.state_badge_label = QtWidgets.QLabel(self.tr("Idle"))
        self.state_badge_label.setAlignment(QtCore.Qt.AlignCenter)
        self.state_badge_label.setMinimumWidth(84)

        header_row.addWidget(title_label)
        header_row.addStretch()
        header_row.addWidget(self.state_badge_label)
        telemetry_layout.addLayout(header_row)

        metrics_grid = QtWidgets.QGridLayout()
        metrics_grid.setContentsMargins(0, 0, 0, 0)
        metrics_grid.setHorizontalSpacing(10)
        metrics_grid.setVerticalSpacing(2)

        self.fps_metric_label = QtWidgets.QLabel(self.tr("FPS: —"))
        self.latency_metric_label = QtWidgets.QLabel(self.tr("Latency: —"))
        self.detections_metric_label = QtWidgets.QLabel(self.tr("Detections: 0"))
        self.source_metric_label = QtWidgets.QLabel(self.tr("Source: —"))
        self.segments_metric_label = QtWidgets.QLabel(self.tr("Clips: 0"))

        metrics_grid.addWidget(self.fps_metric_label, 0, 0)
        metrics_grid.addWidget(self.latency_metric_label, 0, 1)
        metrics_grid.addWidget(self.detections_metric_label, 1, 0)
        metrics_grid.addWidget(self.segments_metric_label, 1, 1)
        metrics_grid.addWidget(self.source_metric_label, 2, 0, 1, 2)
        telemetry_layout.addLayout(metrics_grid)

        self._camera_selector_row = QtWidgets.QWidget(telemetry_frame)
        cam_row_layout = QtWidgets.QHBoxLayout(self._camera_selector_row)
        cam_row_layout.setContentsMargins(0, 2, 0, 0)
        cam_row_layout.setSpacing(6)
        cam_row_layout.addWidget(QtWidgets.QLabel(self.tr("Display Camera")))
        self.active_camera_combo = QtWidgets.QComboBox(self._camera_selector_row)
        self.active_camera_combo.currentTextChanged.connect(
            self._on_active_camera_changed
        )
        cam_row_layout.addWidget(self.active_camera_combo, 1)
        self._camera_selector_row.setVisible(False)
        telemetry_layout.addWidget(self._camera_selector_row)
        return telemetry_frame

    def _build_setup_tab(self, setup_layout: QtWidgets.QVBoxLayout) -> None:
        # 1. Model section
        self.model_section = _CollapsibleSection(self.tr("Model"), expanded=True)
        model_layout = QtWidgets.QGridLayout()
        self.model_combo = QtWidgets.QComboBox()
        for model in self._runtime_registry:
            self.model_combo.addItem(model.display_name, model)
            idx = self.model_combo.count() - 1
            reason = get_model_unavailable_reason(model)
            if reason:
                self.model_combo.setItemData(idx, reason, QtCore.Qt.ToolTipRole)
                model_obj = self.model_combo.model()
                item = model_obj.item(idx) if hasattr(model_obj, "item") else None
                if item is not None:
                    item.setEnabled(False)
            else:
                self.model_combo.setItemData(
                    idx,
                    f"{model.display_name} ({model.weight_file})",
                    QtCore.Qt.ToolTipRole,
                )
        self.model_combo.addItem(self.tr("Custom…"), "__custom__")
        self.model_combo.currentIndexChanged.connect(self._on_model_combo_changed)

        self.model_path_edit = QtWidgets.QLineEdit()
        self.model_path_edit.setPlaceholderText(
            self.tr("YOLO (*.pt, *.onnx, *.engine, *.mlpackage) or mediapipe_*")
        )
        self.model_path_edit.textChanged.connect(self._on_model_path_text_changed)

        browse_model_btn = QtWidgets.QPushButton(self.tr("Browse…"))
        browse_model_btn.clicked.connect(self._browse_model_file)
        self._browse_model_btn = browse_model_btn

        self.viewer_only_check = QtWidgets.QCheckBox(
            self.tr("View only (no detection or inference)")
        )
        self.viewer_only_check.setToolTip(
            self.tr(
                "Open the camera or video stream and display frames without loading a model."
            )
        )
        self.viewer_only_check.toggled.connect(self._on_viewer_only_toggled)

        model_layout.addWidget(QtWidgets.QLabel(self.tr("Preset")), 0, 0)
        model_layout.addWidget(self.model_combo, 0, 1, 1, 2)
        model_layout.addWidget(QtWidgets.QLabel(self.tr("Model Path")), 1, 0)
        model_layout.addWidget(self.model_path_edit, 1, 1)
        model_layout.addWidget(browse_model_btn, 1, 2)
        model_layout.addWidget(self.viewer_only_check, 2, 0, 1, 3)
        self.model_section.set_content_layout(model_layout)
        setup_layout.addWidget(self.model_section)
        self._startup_locked_widgets.append(self.model_section.content_widget)

        # 2. Camera & Stream section
        self.source_section = _CollapsibleSection(
            self.tr("Camera & Stream"), expanded=True
        )
        source_form = QtWidgets.QFormLayout()

        self.camera_edit = QtWidgets.QLineEdit()
        self.camera_edit.setPlaceholderText(
            self.tr(
                "e.g. 0, rtsp://camera-host/stream, http://camera-host/img/video.mjpeg"
            )
        )
        browse_camera_btn = QtWidgets.QPushButton(self.tr("File…"))
        browse_camera_btn.setToolTip(self.tr("Browse for a local video file"))
        browse_camera_btn.clicked.connect(self._browse_camera_source)
        self._browse_camera_btn = browse_camera_btn

        self.probe_source_btn = QtWidgets.QPushButton(self.tr("Test"))
        self.probe_source_btn.setToolTip(
            self.tr("Probe the camera or network stream and verify frame reception")
        )
        self.probe_source_btn.clicked.connect(self._on_probe_source_clicked)

        camera_layout = QtWidgets.QHBoxLayout()
        camera_layout.setContentsMargins(0, 0, 0, 0)
        camera_layout.setSpacing(4)
        camera_layout.addWidget(self.camera_edit, 1)
        camera_layout.addWidget(browse_camera_btn)
        camera_layout.addWidget(self.probe_source_btn)

        self.probe_status_label = QtWidgets.QLabel("")
        self.probe_status_label.setWordWrap(True)
        self.probe_status_label.setVisible(False)

        self.rtsp_transport_combo = QtWidgets.QComboBox()
        self.rtsp_transport_combo.addItem(self.tr("Auto"), "auto")
        self.rtsp_transport_combo.addItem(self.tr("TCP"), "tcp")
        self.rtsp_transport_combo.addItem(self.tr("UDP"), "udp")

        self.targets_edit = QtWidgets.QLineEdit()
        self.targets_edit.setPlaceholderText(
            self.tr("Comma separated behaviours (leave blank for all)")
        )

        source_form.addRow(self.tr("Camera / Stream"), camera_layout)
        source_form.addRow("", self.probe_status_label)
        source_form.addRow(self.tr("RTSP Transport"), self.rtsp_transport_combo)
        source_form.addRow(self.tr("Target Behaviours"), self.targets_edit)

        source_tip = QtWidgets.QLabel(
            self.tr(
                "Tip: USB indices (0), local videos, RTSP/RTP URLs, and MJPEG URLs "
                "(e.g. http://camera-host/img/video.mjpeg) are supported."
            )
        )
        source_tip.setWordWrap(True)
        source_tip.setStyleSheet("color: #57606a; font-size: 11px;")
        source_form.addRow(source_tip)
        self.source_section.set_content_layout(source_form)
        setup_layout.addWidget(self.source_section)
        self._startup_locked_widgets.append(self.source_section.content_widget)

        # 3. Network & Endpoints section (collapsed by default for cleaner layout)
        self.endpoints_section = _CollapsibleSection(
            self.tr("Network & ZMQ Endpoints"), expanded=False
        )
        endpoints_form = QtWidgets.QFormLayout()

        self.server_edit = QtWidgets.QLineEdit()
        self.server_edit.setPlaceholderText("localhost")

        self.port_spin = QtWidgets.QSpinBox()
        self.port_spin.setRange(0, 65535)

        self.publisher_edit = QtWidgets.QLineEdit()
        self.publisher_edit.setPlaceholderText("tcp://*:5555")
        self.publisher_edit.textChanged.connect(self._update_endpoint_warning)

        self.subscriber_edit = QtWidgets.QLineEdit()
        self.subscriber_edit.setPlaceholderText("tcp://127.0.0.1:5555")
        self.subscriber_edit.textChanged.connect(self._update_endpoint_warning)

        self.endpoint_warning_label = QtWidgets.QLabel("")
        self.endpoint_warning_label.setWordWrap(True)
        self.endpoint_warning_label.setStyleSheet("color: #9a6700; font-size: 11px;")
        self.endpoint_warning_label.setVisible(False)

        endpoints_form.addRow(self.tr("Remote Server"), self.server_edit)
        endpoints_form.addRow(self.tr("Remote Port"), self.port_spin)
        endpoints_form.addRow(self.tr("Publisher Bind"), self.publisher_edit)
        endpoints_form.addRow(self.tr("Subscriber Address"), self.subscriber_edit)
        endpoints_form.addRow(self.endpoint_warning_label)
        self.endpoints_section.set_content_layout(endpoints_form)
        setup_layout.addWidget(self.endpoints_section)
        self._startup_locked_widgets.append(self.endpoints_section.content_widget)

        setup_layout.addStretch()

    def _build_run_tab(self, run_layout: QtWidgets.QVBoxLayout) -> None:
        # 1. Performance & Viewer
        self.perf_section = _CollapsibleSection(
            self.tr("Performance & Viewer"), expanded=True
        )
        perf_form = QtWidgets.QFormLayout()

        self.viewer_combo = QtWidgets.QComboBox()
        self.viewer_combo.addItem(self.tr("PyQt Canvas"), "pyqt")
        self.viewer_combo.addItem(self.tr("Three.js Viewer"), "threejs")

        self.width_spin = QtWidgets.QSpinBox()
        self.width_spin.setRange(160, 4096)
        self.height_spin = QtWidgets.QSpinBox()
        self.height_spin.setRange(120, 4096)

        size_row = QtWidgets.QHBoxLayout()
        size_row.setContentsMargins(0, 0, 0, 0)
        size_row.setSpacing(4)
        size_row.addWidget(self.width_spin)
        size_row.addWidget(QtWidgets.QLabel("×"))
        size_row.addWidget(self.height_spin)

        self.max_fps_spin = QtWidgets.QDoubleSpinBox()
        self.max_fps_spin.setRange(1.0, 120.0)
        self.max_fps_spin.setDecimals(1)
        self.max_fps_spin.setSuffix(" fps")

        self.confidence_spin = QtWidgets.QDoubleSpinBox()
        self.confidence_spin.setRange(0.0, 1.0)
        self.confidence_spin.setDecimals(3)
        self.confidence_spin.setSingleStep(0.05)

        self.publish_frames_check = QtWidgets.QCheckBox(
            self.tr("Publish frames to GUI")
        )
        self.publish_annotated_check = QtWidgets.QCheckBox(
            self.tr("Send annotated frames")
        )
        self.publish_frames_check.toggled.connect(self._on_publish_frames_toggled)

        perf_form.addRow(self.tr("Preferred Viewer"), self.viewer_combo)
        perf_form.addRow(self.tr("Frame Size"), size_row)
        perf_form.addRow(self.tr("Max FPS"), self.max_fps_spin)
        perf_form.addRow(self.tr("Confidence"), self.confidence_spin)
        perf_form.addRow(self.publish_frames_check)
        perf_form.addRow(self.publish_annotated_check)
        self.perf_section.set_content_layout(perf_form)
        run_layout.addWidget(self.perf_section)
        self._startup_locked_widgets.append(self.perf_section.content_widget)

        # 2. Interactive Controls (Eye/Hand control can toggle live while running)
        self.interactive_section = _CollapsibleSection(
            self.tr("Interactive & Blink Controls"), expanded=False
        )
        interactive_grid = QtWidgets.QGridLayout()

        self.enable_eye_control = QtWidgets.QCheckBox(self.tr("Enable Eye Control"))
        self.enable_hand_control = QtWidgets.QCheckBox(self.tr("Enable Hand Control"))
        self.enable_eye_control.toggled.connect(self.eye_control_toggled.emit)
        self.enable_hand_control.toggled.connect(self.hand_control_toggled.emit)

        self.classify_eye_blinks = QtWidgets.QCheckBox(self.tr("Classify Eye Blinks"))
        self.classify_eye_blinks.toggled.connect(self._update_blink_controls)

        self.blink_ear_threshold_spin = QtWidgets.QDoubleSpinBox()
        self.blink_ear_threshold_spin.setRange(0.05, 0.60)
        self.blink_ear_threshold_spin.setDecimals(3)
        self.blink_ear_threshold_spin.setSingleStep(0.005)

        self.blink_min_frames_spin = QtWidgets.QSpinBox()
        self.blink_min_frames_spin.setRange(1, 30)
        self.blink_min_frames_spin.setValue(2)

        interactive_grid.addWidget(self.enable_eye_control, 0, 0)
        interactive_grid.addWidget(self.enable_hand_control, 0, 1)
        interactive_grid.addWidget(self.classify_eye_blinks, 1, 0, 1, 2)
        interactive_grid.addWidget(
            QtWidgets.QLabel(self.tr("Blink EAR Threshold")), 2, 0
        )
        interactive_grid.addWidget(self.blink_ear_threshold_spin, 2, 1)
        interactive_grid.addWidget(QtWidgets.QLabel(self.tr("Blink Min Frames")), 3, 0)
        interactive_grid.addWidget(self.blink_min_frames_spin, 3, 1)
        self.interactive_section.set_content_layout(interactive_grid)
        run_layout.addWidget(self.interactive_section)

        # 3. Recording & Logging
        self.recording_section = _CollapsibleSection(
            self.tr("Recording & Logging"), expanded=True
        )
        rec_grid = QtWidgets.QGridLayout()

        self.log_check = QtWidgets.QCheckBox(self.tr("Log detections to NDJSON"))
        self.log_check.toggled.connect(self._on_log_toggled)

        self.log_path_edit = QtWidgets.QLineEdit()
        self.log_path_edit.setPlaceholderText(
            self.tr("Directory or *.ndjson file (optional)")
        )
        self.log_path_edit.setEnabled(False)

        browse_log_btn = QtWidgets.QPushButton(self.tr("Browse…"))
        browse_log_btn.clicked.connect(self._browse_log_path)
        browse_log_btn.setEnabled(False)
        self._log_browse_btn = browse_log_btn

        self.save_detection_segments_check = QtWidgets.QCheckBox(
            self.tr("Save MP4 segments on detections")
        )
        self.save_detection_segments_check.toggled.connect(
            self._on_detection_segment_toggled
        )

        self.detection_segment_targets_edit = QtWidgets.QLineEdit()
        self.detection_segment_targets_edit.setPlaceholderText(
            self.tr("animal,car,person")
        )

        self.detection_segment_output_dir_edit = QtWidgets.QLineEdit()
        self.detection_segment_output_dir_edit.setPlaceholderText(
            self.tr("Segment output directory (optional)")
        )
        browse_seg_dir_btn = QtWidgets.QPushButton(self.tr("Browse…"))
        browse_seg_dir_btn.clicked.connect(self._browse_segment_output_dir)
        self._segment_dir_browse_btn = browse_seg_dir_btn

        self.detection_segment_prebuffer_spin = QtWidgets.QDoubleSpinBox()
        self.detection_segment_prebuffer_spin.setRange(0.0, 30.0)
        self.detection_segment_prebuffer_spin.setDecimals(1)
        self.detection_segment_prebuffer_spin.setSingleStep(0.5)
        self.detection_segment_prebuffer_spin.setSuffix(" s")

        self.detection_segment_postbuffer_spin = QtWidgets.QDoubleSpinBox()
        self.detection_segment_postbuffer_spin.setRange(0.0, 30.0)
        self.detection_segment_postbuffer_spin.setDecimals(1)
        self.detection_segment_postbuffer_spin.setSingleStep(0.5)
        self.detection_segment_postbuffer_spin.setSuffix(" s")

        self.detection_segment_min_duration_spin = QtWidgets.QDoubleSpinBox()
        self.detection_segment_min_duration_spin.setRange(0.0, 120.0)
        self.detection_segment_min_duration_spin.setDecimals(1)
        self.detection_segment_min_duration_spin.setSingleStep(0.5)
        self.detection_segment_min_duration_spin.setSuffix(" s")

        self.detection_segment_max_duration_spin = QtWidgets.QDoubleSpinBox()
        self.detection_segment_max_duration_spin.setRange(1.0, 3600.0)
        self.detection_segment_max_duration_spin.setDecimals(1)
        self.detection_segment_max_duration_spin.setSingleStep(1.0)
        self.detection_segment_max_duration_spin.setSuffix(" s")

        rec_grid.addWidget(self.log_check, 0, 0, 1, 3)
        rec_grid.addWidget(self.log_path_edit, 1, 0, 1, 2)
        rec_grid.addWidget(browse_log_btn, 1, 2)
        rec_grid.addWidget(self.save_detection_segments_check, 2, 0, 1, 3)
        rec_grid.addWidget(QtWidgets.QLabel(self.tr("Segment Targets")), 3, 0)
        rec_grid.addWidget(self.detection_segment_targets_edit, 3, 1, 1, 2)
        rec_grid.addWidget(QtWidgets.QLabel(self.tr("Segment Output")), 4, 0)
        rec_grid.addWidget(self.detection_segment_output_dir_edit, 4, 1)
        rec_grid.addWidget(browse_seg_dir_btn, 4, 2)
        rec_grid.addWidget(QtWidgets.QLabel(self.tr("Prebuffer")), 5, 0)
        rec_grid.addWidget(self.detection_segment_prebuffer_spin, 5, 1, 1, 2)
        rec_grid.addWidget(QtWidgets.QLabel(self.tr("Postbuffer")), 6, 0)
        rec_grid.addWidget(self.detection_segment_postbuffer_spin, 6, 1, 1, 2)
        rec_grid.addWidget(QtWidgets.QLabel(self.tr("Min Duration")), 7, 0)
        rec_grid.addWidget(self.detection_segment_min_duration_spin, 7, 1, 1, 2)
        rec_grid.addWidget(QtWidgets.QLabel(self.tr("Max Duration")), 8, 0)
        rec_grid.addWidget(self.detection_segment_max_duration_spin, 8, 1, 1, 2)
        self.recording_section.set_content_layout(rec_grid)
        run_layout.addWidget(self.recording_section)
        self._startup_locked_widgets.append(self.recording_section.content_widget)

        # 4. Alerts & Cloud Upload (collapsed by default unless enabled)
        self.alerts_section = _CollapsibleSection(
            self.tr("Bot Reports & Cloud Upload"), expanded=False
        )
        alerts_grid = QtWidgets.QGridLayout()

        self.bot_report_check = QtWidgets.QCheckBox(
            self.tr("Send detection digests to Annolid Bot")
        )
        self.bot_report_interval_spin = QtWidgets.QSpinBox()
        self.bot_report_interval_spin.setRange(1, 3600)
        self.bot_report_interval_spin.setSuffix(" s")
        self.bot_report_watch_labels_edit = QtWidgets.QLineEdit()
        self.bot_report_watch_labels_edit.setPlaceholderText(
            self.tr("person, animal (blank = any detection)")
        )
        self.bot_email_report_check = QtWidgets.QCheckBox(
            self.tr("Ask bot to email report")
        )
        self.bot_email_to_edit = QtWidgets.QLineEdit()
        self.bot_email_to_edit.setPlaceholderText(self.tr("recipient@example.com"))
        self.bot_email_min_interval_spin = QtWidgets.QSpinBox()
        self.bot_email_min_interval_spin.setRange(10, 86400)
        self.bot_email_min_interval_spin.setSuffix(" s")
        self.bot_report_check.toggled.connect(self._on_bot_report_toggled)
        self.bot_email_report_check.toggled.connect(self._on_bot_report_toggled)

        self.gdrive_auth_status_label = QtWidgets.QLabel(
            self.tr("Google auth: unknown")
        )
        self.gdrive_auth_status_label.setWordWrap(True)
        self.gdrive_auth_check_btn = QtWidgets.QPushButton(self.tr("Check Auth"))
        self.gdrive_auth_login_btn = QtWidgets.QPushButton(self.tr("Login"))
        self.gdrive_auth_check_btn.clicked.connect(
            self.google_auth_check_requested.emit
        )
        self.gdrive_auth_login_btn.clicked.connect(
            self.google_auth_login_requested.emit
        )
        self.gdrive_auto_upload_check = QtWidgets.QCheckBox(
            self.tr("Auto-upload saved segments to Google Drive")
        )
        self.gdrive_auto_upload_delay_spin = QtWidgets.QSpinBox()
        self.gdrive_auto_upload_delay_spin.setRange(0, 3600)
        self.gdrive_auto_upload_delay_spin.setSuffix(" s")
        self.gdrive_remote_folder_edit = QtWidgets.QLineEdit()
        self.gdrive_remote_folder_edit.setPlaceholderText("annolid/realtime_detect")
        self.gdrive_skip_existing_check = QtWidgets.QCheckBox(
            self.tr("Skip if same file already exists")
        )
        self.gdrive_auto_upload_check.toggled.connect(
            self._on_gdrive_auto_upload_toggled
        )

        alerts_grid.addWidget(self.bot_report_check, 0, 0, 1, 3)
        alerts_grid.addWidget(QtWidgets.QLabel(self.tr("Report Interval")), 1, 0)
        alerts_grid.addWidget(self.bot_report_interval_spin, 1, 1, 1, 2)
        alerts_grid.addWidget(QtWidgets.QLabel(self.tr("Watch Labels")), 2, 0)
        alerts_grid.addWidget(self.bot_report_watch_labels_edit, 2, 1, 1, 2)
        alerts_grid.addWidget(self.bot_email_report_check, 3, 0, 1, 3)
        alerts_grid.addWidget(QtWidgets.QLabel(self.tr("Email Recipient")), 4, 0)
        alerts_grid.addWidget(self.bot_email_to_edit, 4, 1, 1, 2)
        alerts_grid.addWidget(QtWidgets.QLabel(self.tr("Email Min Interval")), 5, 0)
        alerts_grid.addWidget(self.bot_email_min_interval_spin, 5, 1, 1, 2)
        alerts_grid.addWidget(self.gdrive_auth_status_label, 6, 0, 1, 3)
        alerts_grid.addWidget(self.gdrive_auth_check_btn, 7, 0)
        alerts_grid.addWidget(self.gdrive_auth_login_btn, 7, 1, 1, 2)
        alerts_grid.addWidget(self.gdrive_auto_upload_check, 8, 0, 1, 3)
        alerts_grid.addWidget(QtWidgets.QLabel(self.tr("Upload Delay")), 9, 0)
        alerts_grid.addWidget(self.gdrive_auto_upload_delay_spin, 9, 1, 1, 2)
        alerts_grid.addWidget(QtWidgets.QLabel(self.tr("Drive Folder Path")), 10, 0)
        alerts_grid.addWidget(self.gdrive_remote_folder_edit, 10, 1, 1, 2)
        alerts_grid.addWidget(self.gdrive_skip_existing_check, 11, 0, 1, 3)
        self.alerts_section.set_content_layout(alerts_grid)
        run_layout.addWidget(self.alerts_section)
        self._startup_locked_widgets.append(self.alerts_section.content_widget)

        run_layout.addStretch()

    def _build_action_footer(self, main_layout: QtWidgets.QVBoxLayout) -> None:
        button_layout = QtWidgets.QHBoxLayout()
        button_layout.setSpacing(6)
        self.open_output_btn = QtWidgets.QPushButton(self.tr("Open Logs"))
        self.open_output_btn.setToolTip(
            self.tr("Open realtime logs or saved segments folder")
        )
        self.open_output_btn.clicked.connect(self._on_open_output_clicked)

        self.start_button = QtWidgets.QPushButton(self.tr("Start Realtime"))
        self.stop_button = QtWidgets.QPushButton(self.tr("Stop"))
        self.stop_button.setEnabled(False)

        self.start_button.clicked.connect(self._on_start_clicked)
        self.stop_button.clicked.connect(self.stop_requested.emit)

        button_layout.addWidget(self.open_output_btn)
        button_layout.addStretch()
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        main_layout.addLayout(button_layout)

        self.status_label = QtWidgets.QLabel(self.tr("Idle"))
        self.status_label.setWordWrap(True)
        main_layout.addWidget(self.status_label)

    def _make_scroll_tab(self) -> Tuple[QtWidgets.QScrollArea, QtWidgets.QVBoxLayout]:
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        content = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(2, 4, 2, 4)
        layout.setSpacing(6)
        scroll.setWidget(content)
        return scroll, layout

    # ------------------------------------------------------------------
    # Defaults & helpers
    # ------------------------------------------------------------------
    def _load_defaults(self) -> None:
        defaults = (self._config.get("realtime") or {}) if self._config else {}

        self._updating_model_combo = True
        try:
            initial_model = defaults.get("model_weight") or defaults.get("model")
            if initial_model:
                for index in range(self.model_combo.count()):
                    data = self.model_combo.itemData(index)
                    if (
                        isinstance(data, ModelConfig)
                        and data.weight_file == initial_model
                    ):
                        self.model_combo.setCurrentIndex(index)
                        self.model_path_edit.setText(str(data.weight_file))
                        break
                else:
                    self.model_combo.setCurrentIndex(self.model_combo.count() - 1)
                    self.model_path_edit.setText(str(initial_model))
            else:
                self.model_combo.setCurrentIndex(0)
                preset = self.model_combo.currentData()
                if isinstance(preset, ModelConfig):
                    self.model_path_edit.setText(str(preset.weight_file))
        finally:
            self._updating_model_combo = False

        self.camera_edit.setText(str(defaults.get("camera_index", "0")))
        self.server_edit.setText(str(defaults.get("server_address", "localhost")))
        self.port_spin.setValue(int(defaults.get("server_port", 5002)))
        self.publisher_edit.setText(
            str(defaults.get("publisher_address", "tcp://*:5555"))
        )
        self.subscriber_edit.setText(
            str(defaults.get("subscriber_address", "tcp://127.0.0.1:5555"))
        )
        rtsp_transport = str(defaults.get("rtsp_transport", "auto") or "auto").lower()
        rtsp_transport_index = self.rtsp_transport_combo.findData(rtsp_transport)
        if rtsp_transport_index < 0:
            rtsp_transport_index = self.rtsp_transport_combo.findData("auto")
        if rtsp_transport_index >= 0:
            self.rtsp_transport_combo.setCurrentIndex(rtsp_transport_index)

        targets = defaults.get("targets")
        if isinstance(targets, list):
            targets = ", ".join(map(str, targets))
        elif not targets and self._label_provider:
            possible = list(self._label_provider() or [])
            if possible:
                targets = ", ".join(possible)
        self.targets_edit.setText(str(targets or ""))

        self.width_spin.setValue(int(defaults.get("frame_width", 1280)))
        self.height_spin.setValue(int(defaults.get("frame_height", 960)))
        self.max_fps_spin.setValue(float(defaults.get("max_fps", 30.0)))
        self.confidence_spin.setValue(
            float(
                defaults.get("confidence_threshold", defaults.get("confidence", 0.25))
            )
        )
        viewer_type = str(defaults.get("viewer_type", "threejs") or "threejs")
        viewer_index = self.viewer_combo.findData(viewer_type)
        if viewer_index >= 0:
            self.viewer_combo.setCurrentIndex(viewer_index)

        self.publish_frames_check.setChecked(bool(defaults.get("publish_frames", True)))
        self.publish_annotated_check.setChecked(
            bool(
                defaults.get(
                    "publish_annotated_frames", defaults.get("publish_annotated", True)
                )
            )
        )
        self.viewer_only_check.setChecked(bool(defaults.get("viewer_only", False)))
        self.enable_eye_control.setChecked(
            bool(defaults.get("enable_eye_control", False))
        )
        self.enable_hand_control.setChecked(
            bool(defaults.get("enable_hand_control", False))
        )

        self.log_check.setChecked(bool(defaults.get("log_to_ndjson", False)))
        self.classify_eye_blinks.setChecked(
            bool(defaults.get("classify_eye_blinks", False))
        )
        self.bot_report_check.setChecked(
            bool(defaults.get("bot_report_enabled", False))
        )
        self.bot_report_interval_spin.setValue(
            int(defaults.get("bot_report_interval_sec", 5))
        )
        watch_labels = defaults.get("bot_watch_labels", "")
        if isinstance(watch_labels, list):
            watch_labels = ", ".join(map(str, watch_labels))
        self.bot_report_watch_labels_edit.setText(str(watch_labels or ""))
        self.bot_email_report_check.setChecked(
            bool(defaults.get("bot_email_report", False))
        )
        self.bot_email_to_edit.setText(str(defaults.get("bot_email_to", "") or ""))
        self.bot_email_min_interval_spin.setValue(
            int(defaults.get("bot_email_min_interval_sec", 60))
        )
        self.blink_ear_threshold_spin.setValue(
            float(defaults.get("blink_ear_threshold", 0.21))
        )
        self.blink_min_frames_spin.setValue(
            int(defaults.get("blink_min_consecutive_frames", 2))
        )
        self.save_detection_segments_check.setChecked(
            bool(defaults.get("save_detection_segments", False))
        )
        segment_targets = defaults.get(
            "detection_segment_targets_csv",
            defaults.get("detection_segment_targets", "animal,car,person"),
        )
        if isinstance(segment_targets, list):
            segment_targets = ",".join(
                str(v) for v in segment_targets if str(v).strip()
            )
        self.detection_segment_targets_edit.setText(
            str(segment_targets or "animal,car,person")
        )
        self.detection_segment_output_dir_edit.setText(
            str(defaults.get("detection_segment_output_dir", "") or "")
        )
        self.detection_segment_prebuffer_spin.setValue(
            float(defaults.get("detection_segment_prebuffer_sec", 2.0))
        )
        self.detection_segment_postbuffer_spin.setValue(
            float(defaults.get("detection_segment_postbuffer_sec", 3.0))
        )
        self.detection_segment_min_duration_spin.setValue(
            float(defaults.get("detection_segment_min_duration_sec", 1.0))
        )
        self.detection_segment_max_duration_spin.setValue(
            float(defaults.get("detection_segment_max_duration_sec", 120.0))
        )
        self.gdrive_auto_upload_check.setChecked(
            bool(defaults.get("gdrive_auto_upload_enabled", False))
        )
        self.gdrive_auto_upload_delay_spin.setValue(
            int(defaults.get("gdrive_auto_upload_delay_sec", 5) or 5)
        )
        self.gdrive_remote_folder_edit.setText(
            str(
                defaults.get(
                    "gdrive_auto_upload_remote_folder", "annolid/realtime_detect"
                )
                or "annolid/realtime_detect"
            )
        )
        self.gdrive_skip_existing_check.setChecked(
            bool(defaults.get("gdrive_auto_upload_skip_if_exists", True))
        )
        log_path = defaults.get("log_path") or defaults.get("ndjson_path") or ""
        if log_path:
            self.log_path_edit.setText(str(log_path))

        if (
            self.bot_report_check.isChecked()
            or self.gdrive_auto_upload_check.isChecked()
        ):
            self.alerts_section.set_expanded(True)
        if (
            self.enable_eye_control.isChecked()
            or self.enable_hand_control.isChecked()
            or self.classify_eye_blinks.isChecked()
        ):
            self.interactive_section.set_expanded(True)

        self._refresh_control_states()
        self._update_endpoint_warning()

    # ------------------------------------------------------------------
    # UI slots & reactivity
    # ------------------------------------------------------------------
    def _on_model_combo_changed(self, index: int) -> None:
        if self._updating_model_combo:
            return
        data = self.model_combo.itemData(index)
        if data == "__custom__":
            self._browse_model_file()
            self._update_blink_controls()
            return

        if isinstance(data, ModelConfig):
            self.model_path_edit.setText(str(data.weight_file))
            self._custom_model_path = None
        self._update_blink_controls()

    def _on_model_path_text_changed(self, _text: str) -> None:
        self._update_blink_controls()

    def _is_face_model_selected(self) -> bool:
        model_text = str(self.model_path_edit.text() or "").strip().lower()
        return "mediapipe_face" in model_text or "face_landmarker" in model_text

    def _update_blink_controls(self) -> None:
        viewer_only = self.viewer_only_check.isChecked()
        is_face_model = (not viewer_only) and self._is_face_model_selected()
        self.classify_eye_blinks.setEnabled(is_face_model and not self._running)
        if not is_face_model and not viewer_only:
            self.classify_eye_blinks.setChecked(False)
        spin_enabled = (
            is_face_model and self.classify_eye_blinks.isChecked() and not self._running
        )
        self.blink_ear_threshold_spin.setEnabled(spin_enabled)
        self.blink_min_frames_spin.setEnabled(spin_enabled)

    def _browse_model_file(self) -> None:
        last_path = self.model_path_edit.text().strip() or str(Path.home())
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Realtime Model"),
            last_path,
            self.tr(
                "Realtime Models (*.pt *.onnx *.engine *.mlpackage *.task);;All Files (*.*)"
            ),
        )
        if selected:
            self._custom_model_path = Path(selected)
            self.model_path_edit.setText(selected)
            custom_index = self.model_combo.count() - 1
            if self.model_combo.currentIndex() != custom_index:
                self._updating_model_combo = True
                try:
                    self.model_combo.setCurrentIndex(custom_index)
                finally:
                    self._updating_model_combo = False
            self._update_blink_controls()

    def _browse_camera_source(self) -> None:
        last_path = self.camera_edit.text().strip() or str(Path.home())
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Video File"),
            last_path,
            self.tr("Video Files (*.mp4 *.avi *.mov *.mkv *.wmv);;All Files (*.*)"),
        )
        if selected:
            self.camera_edit.setText(selected)

    def _browse_log_path(self) -> None:
        initial = self.log_path_edit.text().strip() or str(Path.home())
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select log directory"), initial
        )
        if directory:
            self.log_path_edit.setText(directory)

    def _browse_segment_output_dir(self) -> None:
        initial = self.detection_segment_output_dir_edit.text().strip() or str(
            Path.home()
        )
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select segment output directory"), initial
        )
        if directory:
            self.detection_segment_output_dir_edit.setText(directory)

    def _on_probe_source_clicked(self) -> None:
        source = self.camera_edit.text().strip() or "0"
        transport = str(self.rtsp_transport_combo.currentData() or "auto")
        self.set_probe_busy(True)
        self.probe_source_requested.emit(source, transport)

    def _on_open_output_clicked(self) -> None:
        hint = (
            self.detection_segment_output_dir_edit.text().strip()
            or self.log_path_edit.text().strip()
            or ""
        )
        self.open_output_folder_requested.emit(hint)

    def _update_endpoint_warning(self) -> None:
        pub = _split_tcp_address(self.publisher_edit.text().strip())
        sub = _split_tcp_address(self.subscriber_edit.text().strip())
        if pub is not None and sub is not None and pub[1] != sub[1]:
            self.endpoint_warning_label.setText(
                self.tr(
                    "Warning: Publisher port ({pub_port}) differs from Subscriber port ({sub_port})."
                ).format(pub_port=pub[1], sub_port=sub[1])
            )
            self.endpoint_warning_label.setVisible(True)
        else:
            self.endpoint_warning_label.setText("")
            self.endpoint_warning_label.setVisible(False)

    def _on_log_toggled(self, checked: bool) -> None:
        enabled = bool(checked) and not self.viewer_only_check.isChecked()
        self.log_path_edit.setEnabled(enabled)
        self._log_browse_btn.setEnabled(enabled)

    def _on_publish_frames_toggled(self, checked: bool) -> None:
        if self.viewer_only_check.isChecked():
            self.publish_annotated_check.setEnabled(False)
            return
        self.publish_annotated_check.setEnabled(bool(checked))
        if not checked:
            self.publish_annotated_check.setChecked(False)

    def _on_bot_report_toggled(self, _checked: bool = False) -> None:
        viewer_only = self.viewer_only_check.isChecked()
        self.bot_report_check.setEnabled(not viewer_only)
        enabled = self.bot_report_check.isChecked() and not viewer_only
        self.bot_report_interval_spin.setEnabled(enabled)
        self.bot_report_watch_labels_edit.setEnabled(enabled)
        self.bot_email_report_check.setEnabled(enabled)
        email_enabled = enabled and self.bot_email_report_check.isChecked()
        self.bot_email_to_edit.setEnabled(email_enabled)
        self.bot_email_min_interval_spin.setEnabled(email_enabled)

    def _on_detection_segment_toggled(self, _checked: bool = False) -> None:
        viewer_only = self.viewer_only_check.isChecked()
        self.save_detection_segments_check.setEnabled(not viewer_only)
        enabled = self.save_detection_segments_check.isChecked() and not viewer_only
        self.detection_segment_targets_edit.setEnabled(enabled)
        self.detection_segment_output_dir_edit.setEnabled(enabled)
        self._segment_dir_browse_btn.setEnabled(enabled)
        self.detection_segment_prebuffer_spin.setEnabled(enabled)
        self.detection_segment_postbuffer_spin.setEnabled(enabled)
        self.detection_segment_min_duration_spin.setEnabled(enabled)
        self.detection_segment_max_duration_spin.setEnabled(enabled)

    def _on_gdrive_auto_upload_toggled(self, _checked: bool = False) -> None:
        viewer_only = self.viewer_only_check.isChecked()
        self.gdrive_auto_upload_check.setEnabled(not viewer_only)
        enabled = self.gdrive_auto_upload_check.isChecked() and not viewer_only
        self.gdrive_auto_upload_delay_spin.setEnabled(enabled)
        self.gdrive_remote_folder_edit.setEnabled(enabled)
        self.gdrive_skip_existing_check.setEnabled(enabled)

    def _on_viewer_only_toggled(self, checked: bool) -> None:
        if checked:
            if self._pre_viewer_only_publish_frames is None:
                self._pre_viewer_only_publish_frames = (
                    self.publish_frames_check.isChecked()
                )
            self.publish_frames_check.setChecked(True)
        elif self._pre_viewer_only_publish_frames is not None:
            self.publish_frames_check.setChecked(self._pre_viewer_only_publish_frames)
            self._pre_viewer_only_publish_frames = None

        self._refresh_control_states()

    def _refresh_control_states(self) -> None:
        checked = self.viewer_only_check.isChecked()
        self.model_combo.setEnabled(not checked)
        self.model_path_edit.setEnabled(not checked)
        self._browse_model_btn.setEnabled(not checked)
        self.targets_edit.setEnabled(not checked)
        self.confidence_spin.setEnabled(not checked)
        self.enable_eye_control.setEnabled(not checked)
        self.enable_hand_control.setEnabled(not checked)
        self.log_check.setEnabled(not checked)
        self.publish_frames_check.setEnabled(not checked)

        self._on_publish_frames_toggled(self.publish_frames_check.isChecked())
        self._on_log_toggled(self.log_check.isChecked())
        self._on_bot_report_toggled()
        self._on_detection_segment_toggled()
        self._on_gdrive_auto_upload_toggled()
        self._update_blink_controls()

        if not self._running:
            self.start_button.setText(
                self.tr("Start Viewer") if checked else self.tr("Start Realtime")
            )

    def set_google_auth_status(self, text: str) -> None:
        self.gdrive_auth_status_label.setText(
            str(text or "").strip() or "Google auth: unknown"
        )

    def set_probe_busy(self, busy: bool) -> None:
        self.probe_source_btn.setEnabled(not busy and not self._running)
        if busy:
            self.probe_status_label.setStyleSheet("color: #0969da; font-size: 11px;")
            self.probe_status_label.setText(self.tr("Probing camera/stream…"))
            self.probe_status_label.setVisible(True)

    def set_probe_result(self, ok: bool, text: str) -> None:
        self.probe_source_btn.setEnabled(not self._running)
        color = "#1a7f37" if ok else "#cf222e"
        self.probe_status_label.setStyleSheet(f"color: {color}; font-size: 11px;")
        self.probe_status_label.setText(str(text or "").strip())
        self.probe_status_label.setVisible(bool(str(text or "").strip()))

    def sync_from_launch(
        self, realtime_config: RealtimeConfig, extras: Dict[str, Any]
    ) -> None:
        """Reflect programmatically started session parameters in the control panel."""
        self.camera_edit.setText(str(realtime_config.camera_index))
        if not realtime_config.viewer_only and realtime_config.model_base_name:
            self.model_path_edit.setText(str(realtime_config.model_base_name))
        self.viewer_only_check.setChecked(bool(realtime_config.viewer_only))
        viewer_type = str(extras.get("viewer_type") or "").strip().lower()
        idx = self.viewer_combo.findData(viewer_type)
        if idx >= 0:
            self.viewer_combo.setCurrentIndex(idx)
        rtsp_transport = str(extras.get("rtsp_transport") or "auto").strip().lower()
        rtsp_idx = self.rtsp_transport_combo.findData(rtsp_transport)
        if rtsp_idx >= 0:
            self.rtsp_transport_combo.setCurrentIndex(rtsp_idx)

    # ------------------------------------------------------------------
    # State & telemetry exposed to parent
    # ------------------------------------------------------------------
    def set_runtime_state(self, state: str, message: Optional[str] = None) -> None:
        key = str(state or "idle").strip().lower()
        label, style = self._STATE_STYLES.get(key, self._STATE_STYLES["idle"])
        self.state_badge_label.setText(self.tr(label))
        self.state_badge_label.setStyleSheet(
            f"{style} border-radius: 8px; padding: 2px 8px; font-weight: bold; font-size: 11px;"
        )
        if message is not None:
            self.set_status_text(message)

    def set_cameras(self, camera_ids: Iterable[str]) -> None:
        """Show a display-camera switcher when multiple realtime cameras are active."""
        items = [str(cid).strip() for cid in (camera_ids or []) if str(cid).strip()]
        self.active_camera_combo.blockSignals(True)
        try:
            self.active_camera_combo.clear()
            for cid in items:
                self.active_camera_combo.addItem(cid)
        finally:
            self.active_camera_combo.blockSignals(False)
        self._camera_selector_row.setVisible(len(items) > 1)
        if items:
            self.active_camera_changed.emit(items[0])

    def _on_active_camera_changed(self, camera_id: str) -> None:
        cid = str(camera_id or "").strip()
        if cid:
            self.active_camera_changed.emit(cid)

    def reset_telemetry(self) -> None:
        self._segments_saved_count = 0
        self.fps_metric_label.setText(self.tr("FPS: —"))
        self.latency_metric_label.setText(self.tr("Latency: —"))
        self.detections_metric_label.setText(self.tr("Detections: 0"))
        self.source_metric_label.setText(self.tr("Source: —"))
        self.segments_metric_label.setText(self.tr("Clips: 0"))

    def update_telemetry(
        self,
        *,
        fps: Optional[str] = None,
        latency_ms: Optional[str] = None,
        detections: Optional[int] = None,
        source_state: Optional[str] = None,
        increment_segments: bool = False,
    ) -> None:
        if fps is not None:
            self.fps_metric_label.setText(self.tr("FPS: {fps}").format(fps=fps))
        if latency_ms is not None:
            self.latency_metric_label.setText(
                self.tr("Latency: {ms} ms").format(ms=latency_ms)
            )
        if detections is not None:
            self.detections_metric_label.setText(
                self.tr("Detections: {count}").format(count=int(detections))
            )
        if source_state:
            self.source_metric_label.setText(
                self.tr("Source: {src}").format(src=source_state)
            )
        if increment_segments:
            self._segments_saved_count += 1
            self.segments_metric_label.setText(
                self.tr("Clips: {count}").format(count=self._segments_saved_count)
            )

    def set_running(self, running: bool) -> None:
        self._running = bool(running)
        self.start_button.setEnabled(not self._running)
        self.stop_button.setEnabled(self._running)
        for widget in self._startup_locked_widgets:
            widget.setEnabled(not self._running)
        self.probe_source_btn.setEnabled(not self._running)
        if self._running:
            self._update_blink_controls()
            self.set_runtime_state("running")
        else:
            self.set_cameras([])
            self._refresh_control_states()
            self.set_runtime_state("idle")

    def set_status_text(self, text: str) -> None:
        self.status_label.setText(text)

    def set_stopping(self) -> None:
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.set_runtime_state("stopping")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _on_start_clicked(self) -> None:
        try:
            config, extras = self._build_runtime_config()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(
                self, self.tr("Invalid Realtime Configuration"), str(exc)
            )
            return

        self.reset_telemetry()
        self.set_running(True)
        self.set_runtime_state(
            "starting",
            self.tr("Starting realtime viewer…")
            if config.viewer_only
            else self.tr("Starting realtime inference…"),
        )
        self.start_requested.emit(config, extras)

    def _build_runtime_config(self) -> Tuple[RealtimeConfig, dict]:
        selected_data = self.model_combo.currentData()
        viewer_only = self.viewer_only_check.isChecked()
        if isinstance(selected_data, ModelConfig) and not viewer_only:
            unavailable_reason = get_model_unavailable_reason(selected_data)
            if unavailable_reason:
                raise ValueError(
                    self.tr("Selected model is unavailable: {reason}").format(
                        reason=unavailable_reason
                    )
                )

        model_path = self.model_path_edit.text().strip()
        if not model_path and not viewer_only:
            raise ValueError(self.tr("Please select a realtime model file or preset."))
        if viewer_only and not model_path:
            model_path = "viewer_only"

        publisher = self.publisher_edit.text().strip() or "tcp://*:5555"
        subscriber = self.subscriber_edit.text().strip() or "tcp://127.0.0.1:5555"

        targets_text = self.targets_edit.text().strip()
        return build_realtime_launch_payload(
            camera_source=self.camera_edit.text().strip(),
            model_name=model_path,
            target_behaviors_csv=targets_text,
            confidence_threshold=float(self.confidence_spin.value()),
            viewer_type=str(self.viewer_combo.currentData() or "threejs"),
            enable_eye_control=False
            if viewer_only
            else self.enable_eye_control.isChecked(),
            enable_hand_control=False
            if viewer_only
            else self.enable_hand_control.isChecked(),
            classify_eye_blinks=False
            if viewer_only
            else self.classify_eye_blinks.isChecked(),
            blink_ear_threshold=float(self.blink_ear_threshold_spin.value()),
            blink_min_consecutive_frames=int(self.blink_min_frames_spin.value()),
            subscriber_address=subscriber,
            log_enabled=False if viewer_only else self.log_check.isChecked(),
            log_path=self.log_path_edit.text().strip(),
            server_address=self.server_edit.text().strip() or "localhost",
            server_port=int(self.port_spin.value()),
            publisher_address=publisher,
            frame_width=int(self.width_spin.value()),
            frame_height=int(self.height_spin.value()),
            max_fps=float(self.max_fps_spin.value()),
            publish_frames=True
            if viewer_only
            else self.publish_frames_check.isChecked(),
            publish_annotated_frames=False
            if viewer_only
            else self.publish_annotated_check.isChecked(),
            viewer_only=viewer_only,
            rtsp_transport=str(self.rtsp_transport_combo.currentData() or "auto"),
            bot_report_enabled=False
            if viewer_only
            else self.bot_report_check.isChecked(),
            bot_report_interval_sec=float(self.bot_report_interval_spin.value()),
            bot_watch_labels=self.bot_report_watch_labels_edit.text().strip(),
            bot_email_report=False
            if viewer_only
            else self.bot_email_report_check.isChecked(),
            bot_email_to=self.bot_email_to_edit.text().strip(),
            bot_email_min_interval_sec=float(self.bot_email_min_interval_spin.value()),
            save_detection_segments=False
            if viewer_only
            else self.save_detection_segments_check.isChecked(),
            detection_segment_targets_csv=self.detection_segment_targets_edit.text().strip(),
            detection_segment_output_dir=self.detection_segment_output_dir_edit.text().strip(),
            detection_segment_prebuffer_sec=float(
                self.detection_segment_prebuffer_spin.value()
            ),
            detection_segment_postbuffer_sec=float(
                self.detection_segment_postbuffer_spin.value()
            ),
            detection_segment_min_duration_sec=float(
                self.detection_segment_min_duration_spin.value()
            ),
            detection_segment_max_duration_sec=float(
                self.detection_segment_max_duration_spin.value()
            ),
            gdrive_auto_upload_enabled=False
            if viewer_only
            else self.gdrive_auto_upload_check.isChecked(),
            gdrive_auto_upload_delay_sec=float(
                self.gdrive_auto_upload_delay_spin.value()
            ),
            gdrive_auto_upload_remote_folder=self.gdrive_remote_folder_edit.text().strip(),
            gdrive_auto_upload_skip_if_exists=self.gdrive_skip_existing_check.isChecked(),
        )
