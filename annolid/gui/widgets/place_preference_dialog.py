from __future__ import annotations

from collections import Counter
import csv
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtWidgets import QApplication, QDialog, QFileDialog

from annolid.data.videos import CV2Video
from annolid.gui.theme import is_dark_theme
from annolid.gui.widgets.zone_manager_utils import (
    zone_file_for_source,
    zone_policy_file_for_zone_path,
)
from annolid.postprocessing.zone_assay_profiles import available_assay_profiles
from annolid.postprocessing.zone_schema import load_zone_shapes
from annolid.utils.files import find_manual_labeled_json_files

logger = logging.getLogger(__name__)

_MAX_ZONE_SUMMARY_BYTES = 25 * 1024 * 1024
_MAX_MARKDOWN_PREVIEW_BYTES = 2 * 1024 * 1024


def _build_analysis_dialog_stylesheet(*, dark: bool = False) -> str:
    """Build a contrast-safe Light or Dark stylesheet for Zone Analysis Studio."""
    if dark:
        bg_window = "#12151B"
        bg_card = "#181D25"
        bg_input = "#0F1319"
        bg_alt = "#151B23"
        bg_button = "#202733"
        bg_button_hover = "#273040"
        bg_button_disabled = "#161A22"
        bg_tab = "#151A22"
        bg_tab_sel = "#1E2633"
        bg_header = "#1E2530"
        border = "#2A3342"
        text = "#E9EEF5"
        text_muted = "#9BA7B8"
        text_disabled = "#667080"
        accent = "#2B7FFF"
        accent_hover = "#3B8BFF"
        accent_disabled_bg = "#1E3A5F"
        accent_disabled_text = "#9BA7B8"
    else:
        bg_window = "#F5F7FA"
        bg_card = "#FFFFFF"
        bg_input = "#FFFFFF"
        bg_alt = "#F6F8FB"
        bg_button = "#F2F5F9"
        bg_button_hover = "#E7EEF6"
        bg_button_disabled = "#F8FAFC"
        bg_tab = "#EBF0F5"
        bg_tab_sel = "#FFFFFF"
        bg_header = "#F1F5F9"
        border = "#D4DEE8"
        text = "#141D26"
        text_muted = "#526071"
        text_disabled = "#94A3B8"
        accent = "#2563EB"
        accent_hover = "#1D4ED8"
        accent_disabled_bg = "#93C5FD"
        accent_disabled_text = "#F8FAFC"

    return f"""
QDialog#zoneAnalysisDialog {{
    background: {bg_window};
    color: {text};
}}
QDialog#zoneAnalysisDialog QScrollArea,
QDialog#zoneAnalysisDialog QScrollArea > QWidget > QWidget {{
    background: {bg_window};
    color: {text};
}}
QDialog#zoneAnalysisDialog QLabel {{
    background: transparent;
    color: {text};
}}
QDialog#zoneAnalysisDialog QCheckBox {{
    background: {bg_card};
    color: {text};
    spacing: 6px;
}}
QDialog#zoneAnalysisDialog QCheckBox::indicator:unchecked {{
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid {border};
    background: {bg_input};
}}
QDialog#zoneAnalysisDialog QCheckBox::indicator:unchecked:hover {{
    border-color: {accent};
}}
QFrame[card="true"],
QFrame#zoneAnalysisHero,
QFrame#zoneAnalysisCard {{
    background: {bg_card};
    border: 1px solid {border};
    border-radius: 10px;
}}
QLabel[analysisHint="true"],
QLabel[analysisHeroSubtitle="true"] {{
    background: transparent;
    color: {text_muted};
    font-size: 11px;
}}
QLabel[analysisMetricTitle="true"] {{
    background: transparent;
    color: {text_muted};
    font-size: 11px;
    font-weight: 600;
}}
QLabel[analysisMetricValue="true"] {{
    background: transparent;
    color: {text};
    font-size: 15px;
    font-weight: 700;
}}
QLabel[analysisHeroTitle="true"] {{
    background: transparent;
    color: {text};
    font-size: 18px;
    font-weight: 700;
}}
QDialog#zoneAnalysisDialog QGroupBox {{
    border: 1px solid {border};
    border-radius: 10px;
    margin-top: 10px;
    padding: 8px;
    padding-top: 12px;
    font-weight: 600;
    color: {text};
    background: {bg_card};
}}
QDialog#zoneAnalysisDialog QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    background: transparent;
    color: {text};
}}
QDialog#zoneAnalysisDialog QLineEdit,
QDialog#zoneAnalysisDialog QComboBox,
QDialog#zoneAnalysisDialog QDoubleSpinBox,
QDialog#zoneAnalysisDialog QSpinBox,
QDialog#zoneAnalysisDialog QPlainTextEdit {{
    background: {bg_input};
    color: {text};
    border: 1px solid {border};
    border-radius: 7px;
    padding: 4px 8px;
}}
QDialog#zoneAnalysisDialog QLineEdit:focus,
QDialog#zoneAnalysisDialog QComboBox:focus,
QDialog#zoneAnalysisDialog QDoubleSpinBox:focus,
QDialog#zoneAnalysisDialog QSpinBox:focus {{
    border: 1px solid {accent};
}}
QDialog#zoneAnalysisDialog QPushButton {{
    background: {bg_button};
    color: {text};
    border: 1px solid {border};
    border-radius: 7px;
    padding: 5px 10px;
    font-weight: 600;
}}
QDialog#zoneAnalysisDialog QPushButton:hover {{
    background: {bg_button_hover};
    border-color: {accent};
}}
QDialog#zoneAnalysisDialog QPushButton:disabled {{
    background: {bg_button_disabled};
    color: {text_disabled};
}}
QDialog#zoneAnalysisDialog QPushButton[primary="true"] {{
    background: {accent};
    color: #FFFFFF;
    border: none;
    font-weight: 700;
}}
QDialog#zoneAnalysisDialog QPushButton[primary="true"]:hover {{
    background: {accent_hover};
}}
QDialog#zoneAnalysisDialog QPushButton[primary="true"]:disabled {{
    background: {accent_disabled_bg};
    color: {accent_disabled_text};
}}
QDialog#zoneAnalysisDialog QTableWidget {{
    border: 1px solid {border};
    border-radius: 8px;
    background: {bg_input};
    alternate-background-color: {bg_alt};
    color: {text};
    gridline-color: {border};
}}
QDialog#zoneAnalysisDialog QHeaderView::section {{
    background: {bg_header};
    color: {text};
    border: none;
    border-bottom: 1px solid {border};
    border-right: 1px solid {border};
    padding: 4px 6px;
    font-weight: 600;
}}
QDialog#zoneAnalysisDialog QTabWidget::pane {{
    border: 1px solid {border};
    border-radius: 8px;
    background: {bg_card};
    top: -1px;
}}
QDialog#zoneAnalysisDialog QTabBar::tab {{
    background: {bg_tab};
    border: 1px solid {border};
    border-bottom: none;
    padding: 5px 10px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    color: {text_muted};
}}
QDialog#zoneAnalysisDialog QTabBar::tab:selected {{
    background: {bg_tab_sel};
    color: {text};
    font-weight: 600;
}}
"""


class _ZoneExportResult(tuple):
    """3-tuple ``(primary_path, events_path, was_canceled)`` carrying optional ``pose_csv_path``."""

    pose_csv_path: str | None

    def __new__(
        cls,
        primary_path: str | None,
        events_path: str | None,
        was_canceled: bool,
        *,
        pose_csv_path: str | None = None,
    ) -> "_ZoneExportResult":
        obj = super().__new__(cls, (primary_path, events_path, was_canceled))
        obj.pose_csv_path = pose_csv_path
        return obj


def _execute_zone_export_job(
    job: dict[str, object],
    *,
    cancel_check: Callable[[], bool] | None = None,
) -> _ZoneExportResult:
    """Run a configured zone analysis export job.

    Returns ``(primary_output_path, events_csv_path, was_canceled)`` (with
    ``.pose_csv_path`` set when a multi-keypoint pose entry CSV is exported).
    Raises ``ValueError`` if export produces no output file.
    """
    if cancel_check and cancel_check():
        return _ZoneExportResult(None, None, True)

    from annolid.postprocessing.tracking_results_analyzer import (
        TrackingResultsAnalyzer,
    )

    analyzer = TrackingResultsAnalyzer(
        str(job["video_path"]),
        zone_file=job.get("zone_path"),
        fps=job.get("fps"),
        assay_profile=str(job.get("assay_profile") or "generic"),
        zone_policy_file=job.get("zone_policy_path"),
        anchor_part=job.get("anchor_part"),
        min_body_overlap_fraction=job.get("min_body_overlap_fraction"),
    )
    if cancel_check and cancel_check():
        return _ZoneExportResult(None, None, True)

    export_method = getattr(analyzer, str(job["export_method_name"]))
    latency_ref = job.get("latency_reference_frame")
    if latency_ref is None:
        output_path = export_method()
    else:
        output_path = export_method(latency_reference_frame=int(latency_ref))

    if cancel_check and cancel_check():
        return _ZoneExportResult(None, None, True)

    if not output_path or not Path(str(output_path)).is_file():
        raise ValueError(
            "Export produced no output. Check that the zone JSON defines matching "
            "zones and that a tracking CSV exists for this video."
        )

    events_output: str | None = None
    if bool(job.get("export_events_csv")):
        from annolid.services.zone_analytics import (
            export_zone_visits_to_behavior_events_csv,
        )

        primary_path = Path(str(output_path))
        video_stem = Path(str(job["video_path"])).stem
        events_dst = primary_path.parent / f"{video_stem}_zone_visits_events.csv"
        saved_events = export_zone_visits_to_behavior_events_csv(analyzer, events_dst)
        events_output = str(saved_events)

    pose_csv_output: str | None = None
    entry_rule = str(job.get("entry_rule") or "default").strip().lower()
    if entry_rule in {"all_paws_inside", "all_visible"}:
        from annolid.postprocessing.zone_analysis_engine import (
            compute_multi_keypoint_entry_events,
        )
        from annolid.utils.atomic_io import atomic_write_text

        video_p = Path(str(job["video_path"])).expanduser()
        pose_dir = video_p.parent / video_p.stem
        if not pose_dir.is_dir():
            pose_dir = video_p.parent
        zone_file_p = job.get("zone_path") or getattr(analyzer, "zone_file", None)
        if zone_file_p and Path(str(zone_file_p)).is_file():
            zone_specs = load_zone_shapes(
                json.loads(Path(str(zone_file_p)).read_text(encoding="utf-8"))
            )
            effective_fps = float(
                job.get("fps") or getattr(analyzer, "fps", None) or 30.0
            )
            pose_entries = compute_multi_keypoint_entry_events(
                pose_dir,
                zone_specs,
                entry_rule=entry_rule,
                fps=effective_fps,
            )
            if pose_entries:
                import io as _io

                primary_path = Path(str(output_path))
                pose_csv = primary_path.parent / f"{video_p.stem}_pose_zone_entries.csv"
                buf = _io.StringIO()
                writer = csv.DictWriter(
                    buf,
                    fieldnames=[
                        "instance_name",
                        "zone_label",
                        "entry_rule",
                        "first_entry_frame",
                        "first_entry_seconds",
                        "occupancy_frames",
                        "occupancy_seconds",
                        "entry_count",
                    ],
                )
                writer.writeheader()
                for inst_name, z_map in pose_entries.items():
                    for z_lbl, metrics in z_map.items():
                        writer.writerow(
                            {
                                "instance_name": inst_name,
                                "zone_label": z_lbl,
                                **metrics,
                            }
                        )
                atomic_write_text(pose_csv, buf.getvalue(), encoding="utf-8")
                pose_csv_output = str(pose_csv)

    return _ZoneExportResult(
        str(output_path),
        events_output,
        False,
        pose_csv_path=pose_csv_output,
    )


def _execute_contested_zones_job(
    *,
    zone_path: Path,
    csv_path: Path,
    output_csv: Path,
    fps: float,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, object] | None:
    """Run contested-zone occupancy and displacement extraction off the UI thread."""
    import io as _io

    if cancel_check and cancel_check():
        return None

    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Contested-zone analysis requires the 'pandas' runtime. "
            "Install it with: pip install pandas"
        ) from exc

    from annolid.postprocessing.zone_analysis_engine import analyze_contested_zones
    from annolid.utils.atomic_io import atomic_write_text

    payload = json.loads(zone_path.read_text(encoding="utf-8"))
    zone_specs = load_zone_shapes(payload)
    if not zone_specs:
        raise ValueError(f"No recognizable zone shapes found in {zone_path.name}.")
    if cancel_check and cancel_check():
        return None

    df = pd.read_csv(csv_path)
    if cancel_check and cancel_check():
        return None

    result = analyze_contested_zones(df, zone_specs, fps=fps)
    displacements = list(result.get("displacements") or [])
    summary_rows = list(result.get("summaries") or [])

    if cancel_check and cancel_check():
        return None

    buf = _io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["winner", "loser", "timestamp_s", "behavior", "zone"])
    for disp in displacements:
        writer.writerow(
            [
                disp.winner,
                disp.loser,
                f"{disp.timestamp_s:.3f}",
                disp.behavior,
                disp.zone_label,
            ]
        )
    atomic_write_text(output_csv, buf.getvalue(), encoding="utf-8")

    md_lines = [
        "### Contested Zone Occupancy & Displacements",
        "",
        f"- Source CSV: `{csv_path.name}`",
        f"- Exported Displacements: `{output_csv.name}` ({len(displacements)} events)",
        "",
    ]
    for row in summary_rows:
        md_lines.append(
            f"- **{row.zone_label} / {row.instance_name}**: "
            f"solo {row.solo_seconds:.2f}s, contested {row.contested_seconds:.2f}s "
            f"(wins={row.displacements_won}, losses={row.displacements_lost})"
        )

    return {
        "csv_path": str(output_csv),
        "displacements": displacements,
        "summary": summary_rows,
        "markdown": "\n".join(md_lines),
    }


class _ZoneExportWorker(QtCore.QObject):
    finished = QtCore.Signal(str, str, str)
    failed = QtCore.Signal(str)
    canceled = QtCore.Signal()

    def __init__(self, *, job: dict[str, object]) -> None:
        super().__init__()
        self._job = dict(job)
        self._cancel_requested = False

    @QtCore.Slot()
    def request_cancel(self) -> None:
        self._cancel_requested = True

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = _execute_zone_export_job(
                self._job,
                cancel_check=lambda: self._cancel_requested,
            )
            primary_path, events_path, was_canceled = result
            if was_canceled:
                self.canceled.emit()
                return
            self.finished.emit(
                str(primary_path or ""),
                str(events_path or ""),
                str(getattr(result, "pose_csv_path", None) or ""),
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class _ContestedZonesWorker(QtCore.QObject):
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    canceled = QtCore.Signal()

    def __init__(
        self,
        *,
        zone_path: Path,
        csv_path: Path,
        output_csv: Path,
        fps: float,
    ) -> None:
        super().__init__()
        self._zone_path = zone_path
        self._csv_path = csv_path
        self._output_csv = output_csv
        self._fps = float(fps)
        self._cancel_requested = False

    @QtCore.Slot()
    def request_cancel(self) -> None:
        self._cancel_requested = True

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = _execute_contested_zones_job(
                zone_path=self._zone_path,
                csv_path=self._csv_path,
                output_csv=self._output_csv,
                fps=self._fps,
                cancel_check=lambda: self._cancel_requested,
            )
            if result is None:
                self.canceled.emit()
                return
            self.finished.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class TrackingAnalyzerDialog(QDialog):
    """Zone Analysis Studio dialog for legacy, generic, assay, social, and policy exports."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        video_path: str | None = None,
        zone_path: str | None = None,
        zone_policy_path: str | None = None,
        fps: float | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("zoneAnalysisDialog")
        self.setWindowTitle("Zone Analysis Studio")
        self.resize(760, 740)

        self._assay_profiles = available_assay_profiles()
        self._mode_specs = self._build_mode_specs()
        self._owner_window = parent
        self._export_thread: QtCore.QThread | None = None
        self._export_worker: _ZoneExportWorker | None = None
        self._active_status_prefix: str | None = None
        self._active_export_started: float | None = None
        self._cancel_requested = False
        self._last_output_path: str | None = None
        self._loaded_video_path: str | None = None
        self._programmatic_path_update = False

        self._build_ui()
        self._bind_live_updates()
        self._prefill_from_context(
            video_path=video_path,
            zone_path=zone_path,
            zone_policy_path=zone_policy_path,
            fps=fps,
        )
        self._update_profile_hint()
        self._update_mode_hint()
        self._update_mode_button_state()
        self._update_latency_requirement()
        self._update_zone_file_summary()

    @staticmethod
    def _build_mode_specs() -> list[dict[str, object]]:
        return [
            {
                "key": "legacy_csv",
                "title": "Legacy Place-Preference CSV",
                "method": "save_all_instances_zone_time_to_csv",
                "status_prefix": "Legacy place-preference export",
                "description": "Historical one-column-per-zone export for older scripts.",
                "assay_profile": "generic",
                "requires_latency": False,
            },
            {
                "key": "zone_metrics",
                "title": "Generic Zone Metrics CSV",
                "method": "save_zone_metrics_to_csv",
                "status_prefix": "Generic zone metrics export",
                "description": "Exports occupancy, dwell, entry, transition, and barrier-adjacent metrics.",
                "assay_profile": "selected",
                "requires_latency": False,
            },
            {
                "key": "assay_summary",
                "title": "Assay Summary (Markdown + CSV)",
                "method": "save_assay_summary_report",
                "status_prefix": "Assay summary export",
                "description": "Profile-aware summary with included/blocked zones and computed assay indices.",
                "assay_profile": "selected",
                "requires_latency": False,
            },
            {
                "key": "social_summary",
                "title": "Social Summary (Markdown + CSV)",
                "method": "save_social_summary_report",
                "status_prefix": "Social summary export",
                "description": "Adds latency, door proximity, and pairwise centroid-neighbor metrics.",
                "assay_profile": "selected",
                "requires_latency": True,
            },
            {
                "key": "zone_corrected_tracked_csv",
                "title": "Zone-Corrected Tracked CSV",
                "method": "save_zone_corrected_tracked_csv",
                "status_prefix": "Zone-corrected tracked CSV export",
                "description": "Applies an optional zone occupancy policy without changing JSON or centroids.",
                "assay_profile": "selected",
                "requires_latency": False,
            },
        ]

    # ------------------------------------------------------------------ #
    # UI construction & theming
    # ------------------------------------------------------------------ #
    def _apply_theme_stylesheet(self) -> None:
        dark = is_dark_theme(self)
        if getattr(self, "_applied_dark_theme", None) is dark:
            return
        self._applied_dark_theme = dark
        self._applying_theme_stylesheet = True
        try:
            self.setStyleSheet(_build_analysis_dialog_stylesheet(dark=dark))
        finally:
            self._applying_theme_stylesheet = False

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if not getattr(self, "_applying_theme_stylesheet", False) and event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.StyleChange,
        ):
            self._apply_theme_stylesheet()

    def _build_ui(self) -> None:
        self._apply_theme_stylesheet()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(0)

        scroll = QtWidgets.QScrollArea(self)
        scroll.setObjectName("zoneAnalysisScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        layout.addWidget(scroll)

        content = QtWidgets.QWidget(scroll)
        scroll.setWidget(content)
        content_layout = QtWidgets.QVBoxLayout(content)
        content_layout.setContentsMargins(10, 10, 10, 10)
        content_layout.setSpacing(8)

        content_layout.addWidget(self._build_hero_card(content))
        content_layout.addWidget(self._build_summary_strip(content))
        content_layout.addWidget(self._build_session_inputs_box(content))
        content_layout.addWidget(self._build_scoring_options_box(content))
        content_layout.addWidget(self._build_profile_box(content))
        content_layout.addWidget(self._build_output_mode_box(content))
        content_layout.addLayout(self._build_action_row())

        self.progress = QtWidgets.QProgressBar(content)
        self.progress.setRange(0, 1)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        content_layout.addWidget(self.progress)

        self.status_label = QtWidgets.QLabel(content)
        self.status_label.setWordWrap(True)
        self.status_label.setProperty("analysisHint", True)
        content_layout.addWidget(self.status_label)

        content_layout.addWidget(self._build_preview_box(content))

    def _build_hero_card(self, parent: QtWidgets.QWidget) -> QtWidgets.QFrame:
        hero = QtWidgets.QFrame(parent)
        hero.setObjectName("zoneAnalysisHero")
        hero.setProperty("card", True)
        hero_layout = QtWidgets.QVBoxLayout(hero)
        hero_layout.setContentsMargins(14, 12, 14, 12)
        hero_layout.setSpacing(4)
        header_row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Zone Analysis Studio")
        title.setProperty("analysisHeroTitle", True)
        header_row.addWidget(title)
        header_row.addStretch(1)
        self.calibrate_scale_button = QtWidgets.QPushButton("Calibrate Scale…", hero)
        self.calibrate_scale_button.setToolTip(
            "Open Spatial Calibration (2-point ruler, circular arena 3+ rim points, or 4-corner homography)"
        )
        self.calibrate_scale_button.clicked.connect(
            self._open_spatial_calibrator_from_zone_studio
        )
        header_row.addWidget(self.calibrate_scale_button)
        self.open_zone_studio_button = QtWidgets.QPushButton("Edit Zones…", hero)
        self.open_zone_studio_button.setToolTip(
            "Open the Zone Studio dock in the main window to edit zone geometry or policies"
        )
        self.open_zone_studio_button.clicked.connect(self._open_zone_studio_dock)
        self.open_zone_studio_button.setVisible(
            callable(getattr(self._owner_window, "open_zone_manager", None))
        )
        header_row.addWidget(self.open_zone_studio_button)
        subtitle = QtWidgets.QLabel(
            "Run legacy, generic, assay-aware, policy-corrected, or social summaries from the same zone file and profile settings."
        )
        subtitle.setWordWrap(True)
        subtitle.setProperty("analysisHeroSubtitle", True)
        hero_layout.addLayout(header_row)
        hero_layout.addWidget(subtitle)
        return hero

    def _build_summary_strip(self, parent: QtWidgets.QWidget) -> QtWidgets.QFrame:
        summary_strip = QtWidgets.QFrame(parent)
        summary_strip.setProperty("card", True)
        summary_layout = QtWidgets.QHBoxLayout(summary_strip)
        summary_layout.setContentsMargins(10, 6, 10, 6)
        summary_layout.setSpacing(10)
        self.profile_card_value = self._create_inline_metric(
            summary_layout, "Profile", "Generic"
        )
        self.output_card_value = self._create_inline_metric(
            summary_layout, "Mode", "Zone metrics"
        )
        self.latency_card_value = self._create_inline_metric(
            summary_layout, "Latency", "Auto"
        )
        return summary_strip

    def _build_session_inputs_box(
        self, parent: QtWidgets.QWidget
    ) -> QtWidgets.QGroupBox:
        session_box = QtWidgets.QGroupBox("Session Inputs", parent)
        session_form = QtWidgets.QFormLayout(session_box)
        session_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)

        self.video_path_edit = QtWidgets.QLineEdit()
        self.video_path_edit.setMinimumWidth(0)
        self.video_path_edit.setPlaceholderText("Select a video path")
        self.video_path_button = QtWidgets.QPushButton("Browse")
        self.video_path_button.clicked.connect(self.browse_video)
        self.use_session_button = QtWidgets.QPushButton("Use Open Video")
        self.use_session_button.clicked.connect(self.apply_session_context)
        video_row = QtWidgets.QHBoxLayout()
        video_row.setSpacing(6)
        video_row.addWidget(self.video_path_edit, 1)
        video_row.addWidget(self.video_path_button)
        video_row.addWidget(self.use_session_button)

        self.zone_path_edit = QtWidgets.QLineEdit()
        self.zone_path_edit.setMinimumWidth(0)
        self.zone_path_edit.setPlaceholderText("Optional: select a zone JSON path")
        self.zone_path_button = QtWidgets.QPushButton("Browse")
        self.zone_path_button.clicked.connect(self.browse_zone)
        self.autodetect_zone_button = QtWidgets.QPushButton("Auto")
        self.autodetect_zone_button.clicked.connect(self.autodetect_zone_file)
        zone_row = QtWidgets.QHBoxLayout()
        zone_row.setSpacing(6)
        zone_row.addWidget(self.zone_path_edit, 1)
        zone_row.addWidget(self.zone_path_button)
        zone_row.addWidget(self.autodetect_zone_button)

        self.zone_summary_label = QtWidgets.QLabel("")
        self.zone_summary_label.setWordWrap(True)
        self.zone_summary_label.setMinimumWidth(0)
        self.zone_summary_label.setProperty("analysisHint", True)

        self.zone_policy_path_edit = QtWidgets.QLineEdit()
        self.zone_policy_path_edit.setMinimumWidth(0)
        self.zone_policy_path_edit.setPlaceholderText(
            "Optional: select a zone occupancy policy JSON"
        )
        self.zone_policy_path_button = QtWidgets.QPushButton("Browse")
        self.zone_policy_path_button.clicked.connect(self.browse_zone_policy)
        self.autodetect_zone_policy_button = QtWidgets.QPushButton("Auto")
        self.autodetect_zone_policy_button.setToolTip(
            "Auto-detect a sibling *_zones_policy.json file"
        )
        self.autodetect_zone_policy_button.clicked.connect(
            self.autodetect_zone_policy_file
        )
        zone_policy_row = QtWidgets.QHBoxLayout()
        zone_policy_row.setSpacing(6)
        zone_policy_row.addWidget(self.zone_policy_path_edit, 1)
        zone_policy_row.addWidget(self.zone_policy_path_button)
        zone_policy_row.addWidget(self.autodetect_zone_policy_button)

        self.fps_edit = QtWidgets.QLineEdit()
        self.fps_edit.setMinimumWidth(0)
        self.fps_edit.setPlaceholderText("Optional FPS (default 30)")
        self.fps_edit.setValidator(QtGui.QDoubleValidator(0.0, 1200.0, 3, self))

        self.latency_reference_edit = QtWidgets.QLineEdit()
        self.latency_reference_edit.setMinimumWidth(0)
        self.latency_reference_edit.setPlaceholderText(
            "Optional latency reference frame"
        )
        self.latency_reference_edit.setValidator(QtGui.QIntValidator(0, 2_147_483_647))
        self.latency_reference_edit.setInputMethodHints(QtCore.Qt.ImhDigitsOnly)
        self.latency_reference_edit.textChanged.connect(self._update_latency_card)

        session_form.addRow("Video", video_row)
        session_form.addRow("Zone JSON", zone_row)
        session_form.addRow("", self.zone_summary_label)
        session_form.addRow("Zone policy", zone_policy_row)
        session_form.addRow("FPS", self.fps_edit)
        session_form.addRow("Latency reference", self.latency_reference_edit)
        return session_box

    def _build_scoring_options_box(
        self, parent: QtWidgets.QWidget
    ) -> QtWidgets.QGroupBox:
        options_box = QtWidgets.QGroupBox("Scoring and Export Options", parent)
        form = QtWidgets.QFormLayout(options_box)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)

        self.anchor_part_combo = QtWidgets.QComboBox()
        self.anchor_part_combo.setMinimumWidth(0)
        self.anchor_part_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self.anchor_part_combo.setEditable(True)
        self.anchor_part_combo.addItems(["", "nose", "head", "body_center", "neck"])
        if self.anchor_part_combo.lineEdit() is not None:
            self.anchor_part_combo.lineEdit().setPlaceholderText(
                "Default (instance centroid), or e.g. nose"
            )
        self.anchor_part_combo.setToolTip(
            "Optional anatomical keypoint anchor used for zone membership instead of whole-body centroid"
        )

        self.min_body_overlap_spin = QtWidgets.QDoubleSpinBox()
        self.min_body_overlap_spin.setMinimumWidth(0)
        self.min_body_overlap_spin.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self.min_body_overlap_spin.setRange(0.0, 1.0)
        self.min_body_overlap_spin.setSingleStep(0.05)
        self.min_body_overlap_spin.setDecimals(2)
        self.min_body_overlap_spin.setSpecialValueText("Off (centroid)")
        self.min_body_overlap_spin.setValue(0.0)
        self.min_body_overlap_spin.setToolTip(
            "Require at least this fraction of the subject bounding box inside a zone (e.g. 0.50 to prevent EPM head-poke false entries)"
        )

        self.entry_rule_combo = QtWidgets.QComboBox()
        self.entry_rule_combo.setMinimumWidth(0)
        self.entry_rule_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self.entry_rule_combo.addItem(
            "Centroid / BBox Overlap (default)", userData="default"
        )
        self.entry_rule_combo.addItem(
            "All 4 Paws Inside (Pose / FPCT / EPM)", userData="all_paws_inside"
        )
        self.entry_rule_combo.addItem(
            "All Visible Keypoints Inside (Pose)", userData="all_visible"
        )
        self.entry_rule_combo.setToolTip(
            "When pose keypoints are available, require all 4 paws (or all visible keypoints) inside the zone before counting an entry"
        )

        self.export_events_csv_checkbox = QtWidgets.QCheckBox(
            "Export Behavior Events CSV (Time Budget / BORIS / PETH)"
        )
        self.export_events_csv_checkbox.setToolTip(
            "Also export zone visits as a standard behavior-events CSV compatible with Time Budget, BORIS, and PETH analytics"
        )
        self.export_events_csv_checkbox.setChecked(False)

        form.addRow("Anchor body part", self.anchor_part_combo)
        form.addRow("Min body overlap", self.min_body_overlap_spin)
        form.addRow("Pose entry rule", self.entry_rule_combo)
        form.addRow(self.export_events_csv_checkbox)
        return options_box

    def _build_profile_box(self, parent: QtWidgets.QWidget) -> QtWidgets.QGroupBox:
        profile_box = QtWidgets.QGroupBox("Assay Profile", parent)
        profile_layout = QtWidgets.QVBoxLayout(profile_box)
        self.profile_combo = QtWidgets.QComboBox()
        for profile in self._assay_profiles:
            self.profile_combo.addItem(profile.title, userData=profile.name)
        self.profile_combo.currentIndexChanged.connect(self._update_profile_hint)
        self.profile_combo.currentIndexChanged.connect(self._update_profile_card)
        self.profile_hint_label = QtWidgets.QLabel(
            "Selected profile controls how summaries filter zones."
        )
        self.profile_hint_label.setWordWrap(True)
        self.profile_hint_label.setProperty("analysisHint", True)
        profile_layout.addWidget(self.profile_combo)
        profile_layout.addWidget(self.profile_hint_label)
        return profile_box

    def _build_output_mode_box(self, parent: QtWidgets.QWidget) -> QtWidgets.QGroupBox:
        output_box = QtWidgets.QGroupBox("Output Mode", parent)
        output_layout = QtWidgets.QVBoxLayout(output_box)
        self.output_mode_combo = QtWidgets.QComboBox()
        for spec in self._mode_specs:
            self.output_mode_combo.addItem(
                str(spec["title"]),
                userData=str(spec["key"]),
            )
        self.output_mode_combo.currentIndexChanged.connect(self._update_mode_hint)
        self.output_mode_combo.currentIndexChanged.connect(self._update_output_card)
        self.output_mode_combo.currentIndexChanged.connect(
            self._update_latency_requirement
        )
        self.mode_hint_label = QtWidgets.QLabel("")
        self.mode_hint_label.setWordWrap(True)
        self.mode_hint_label.setProperty("analysisHint", True)
        output_layout.addWidget(self.output_mode_combo)
        output_layout.addWidget(self.mode_hint_label)
        return output_box

    def _build_action_row(self) -> QtWidgets.QHBoxLayout:
        action_row = QtWidgets.QHBoxLayout()
        self.run_export_button = QtWidgets.QPushButton("Run Selected Export")
        self.run_export_button.clicked.connect(self._run_selected_export)
        self.run_export_button.setProperty("primary", True)
        self.cancel_export_button = QtWidgets.QPushButton("Cancel Export")
        self.cancel_export_button.clicked.connect(self._cancel_running_export)
        self.cancel_export_button.setEnabled(False)
        self.mode_shortcut_button = QtWidgets.QPushButton("Set Mode")
        self.mode_shortcut_menu = QtWidgets.QMenu(self.mode_shortcut_button)
        for spec in self._mode_specs:
            action = self.mode_shortcut_menu.addAction(str(spec["title"]))
            action.triggered.connect(
                lambda _checked=False, key=str(spec["key"]): self._set_output_mode(key)
            )
        self.mode_shortcut_button.setMenu(self.mode_shortcut_menu)
        action_row.addWidget(self.run_export_button, 1)
        action_row.addWidget(self.cancel_export_button)
        action_row.addWidget(self.mode_shortcut_button)
        return action_row

    def _build_preview_box(self, parent: QtWidgets.QWidget) -> QtWidgets.QGroupBox:
        preview_box = QtWidgets.QGroupBox("Latest Export Preview", parent)
        preview_layout = QtWidgets.QVBoxLayout(preview_box)
        preview_btn_row = QtWidgets.QHBoxLayout()
        self.open_report_button = QtWidgets.QPushButton("Open Output")
        self.open_report_button.setEnabled(False)
        self.open_report_button.clicked.connect(self._open_last_output)
        self.open_folder_button = QtWidgets.QPushButton("Open Folder")
        self.open_folder_button.setEnabled(False)
        self.open_folder_button.clicked.connect(self._open_last_output_folder)
        self.contested_hierarchy_button = QtWidgets.QPushButton(
            "Contested Zones → Social Hierarchy…"
        )
        self.contested_hierarchy_button.setToolTip(
            "Extract solo vs. contested zone occupancy and directed displacements (e.g. Warm Spot / FPCT) and send to Analysis Studio Tab 7"
        )
        self.contested_hierarchy_button.clicked.connect(
            lambda _checked=False: self._start_contested_zones_export_async(
                open_studio=True
            )
        )
        preview_btn_row.addWidget(self.open_report_button)
        preview_btn_row.addWidget(self.open_folder_button)
        preview_btn_row.addWidget(self.contested_hierarchy_button)
        preview_btn_row.addStretch(1)
        preview_layout.addLayout(preview_btn_row)

        self.preview_tabs = QtWidgets.QTabWidget(preview_box)
        self.results_preview_table = QtWidgets.QTableWidget(0, 0, preview_box)
        self.results_preview_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.results_preview_table.setAlternatingRowColors(True)
        self.results_preview_table.setMinimumHeight(140)
        self.report_preview_text = QtWidgets.QPlainTextEdit(preview_box)
        self.report_preview_text.setReadOnly(True)
        self.report_preview_text.setMinimumHeight(140)
        self.report_preview_text.setPlaceholderText(
            "Markdown summary reports appear here after running Assay Summary or Social Summary."
        )
        self.preview_tabs.addTab(self.results_preview_table, "Table Preview")
        self.preview_tabs.addTab(self.report_preview_text, "Report Preview")
        preview_layout.addWidget(self.preview_tabs)
        return preview_box

    def _create_inline_metric(
        self,
        parent_layout: QtWidgets.QHBoxLayout,
        title: str,
        value: str,
    ) -> QtWidgets.QLabel:
        box = QtWidgets.QWidget(self)
        box.setStyleSheet("background: transparent;")
        box_layout = QtWidgets.QHBoxLayout(box)
        box_layout.setContentsMargins(0, 0, 0, 0)
        box_layout.setSpacing(6)
        title_label = QtWidgets.QLabel(f"{title}:")
        title_label.setProperty("analysisMetricTitle", True)
        value_label = QtWidgets.QLabel(value)
        value_label.setProperty("analysisMetricValue", True)
        box_layout.addWidget(title_label)
        box_layout.addWidget(value_label)
        box_layout.addStretch(1)
        parent_layout.addWidget(box)
        return value_label

    def _open_zone_studio_dock(self) -> None:
        opener = (
            getattr(self._owner_window, "open_zone_manager", None)
            if self._owner_window is not None
            else None
        )
        if callable(opener):
            opener()

    def _open_spatial_calibrator_from_zone_studio(self) -> None:
        from annolid.gui.widgets.spatial_calibration_dialog import (
            SpatialCalibrationDialog,
        )

        src = self.video_path_edit.text().strip() or None
        dlg = SpatialCalibrationDialog(source_path=src, parent=self)
        if dlg.exec() == QtWidgets.QDialog.Accepted and dlg.calibration is not None:
            cal = dlg.calibration
            saved = dlg.saved_path
            owner = getattr(self, "_owner_window", None)
            if owner is not None:
                owner._last_spatial_calibration = cal
                if saved is not None:
                    owner._last_spatial_calibration_path = str(saved)
                zone_panel = getattr(owner, "zone_panel", None)
                if zone_panel is None:
                    zone_dock = getattr(owner, "zone_dock", None) or getattr(
                        owner, "zone_dock_widget", None
                    )
                    zone_panel = (
                        getattr(zone_dock, "zone_panel", None)
                        if zone_dock is not None
                        else getattr(owner, "_zone_authoring_panel", None)
                    )
                if zone_panel is not None:
                    refresh_fn = getattr(
                        zone_panel, "refresh_from_current_canvas", None
                    )
                    if callable(refresh_fn):
                        refresh_fn()
                    else:
                        update_preview = getattr(
                            zone_panel, "_update_metrics_preview", None
                        )
                        if callable(update_preview):
                            update_preview()
            note = f" (saved to {saved.name})" if saved is not None else ""
            self._set_status(
                f"Calibrated ({cal.mode}): {cal.px_per_cm_nominal:.3f} px/cm{note}."
            )

    def _selected_entry_rule(self) -> str:
        combo = getattr(self, "entry_rule_combo", None)
        if combo is None:
            return "default"
        return str(combo.currentData() or "default").strip().lower()

    def _resolve_contested_zones_inputs(
        self,
        *,
        tracking_csv: Path | str | None = None,
        output_csv: Path | str | None = None,
    ) -> tuple[Path, Path, Path, float]:
        zone_path_str = self.zone_path_edit.text().strip()
        if not zone_path_str or not Path(zone_path_str).expanduser().is_file():
            raise ValueError(
                "Select a valid Zone JSON file before contested-zone analysis."
            )
        zone_p = Path(zone_path_str).expanduser()

        src_path_str = str(tracking_csv or self.video_path_edit.text().strip()).strip()
        if not src_path_str:
            raise ValueError(
                "Select a video or tracking CSV before contested-zone analysis."
            )
        src_p = Path(src_path_str).expanduser()
        if src_p.suffix.lower() == ".csv" and src_p.is_file():
            csv_p: Path | None = src_p
        else:
            cand_dir = src_p.parent / src_p.stem
            cands: list[Path] = []
            for pattern in ("*tracking*.csv", "*tracked*.csv"):
                if cand_dir.is_dir():
                    cands.extend(sorted(cand_dir.glob(pattern)))
                cands.extend(sorted(src_p.parent.glob(f"{src_p.stem}{pattern}")))
            seen: set[Path] = set()
            unique_cands: list[Path] = []
            for cand in cands:
                if cand not in seen:
                    seen.add(cand)
                    unique_cands.append(cand)
            csv_p = unique_cands[0] if unique_cands else None
        if csv_p is None or not csv_p.is_file():
            raise ValueError(
                f"No tracking CSV found for {src_p.name}. Run tracking or select a tracking CSV."
            )

        fps = self._parse_optional_fps(self.fps_edit.text()) or 30.0
        dst_csv = (
            Path(output_csv).expanduser()
            if output_csv is not None
            else csv_p.parent / f"{csv_p.stem}_contested_displacements.csv"
        )
        return zone_p, csv_p, dst_csv, float(fps)

    def _apply_contested_zones_result(
        self,
        payload: dict[str, object],
        *,
        open_studio: bool = False,
    ) -> dict[str, object]:
        dst_csv = Path(str(payload["csv_path"]))
        displacements = list(payload.get("displacements") or [])
        summary_rows = list(payload.get("summary") or [])
        markdown = str(payload.get("markdown") or "")

        self.report_preview_text.setPlainText(markdown)
        self.preview_tabs.setCurrentIndex(1)
        self._set_status(
            f"Exported {len(displacements)} contested-zone displacement(s) to {dst_csv.name}.",
            busy=False,
        )

        if open_studio and self._owner_window is not None:
            opener = getattr(self._owner_window, "open_analysis_studio", None)
            if callable(opener):
                opener(initial_tab="social_hierarchy")
                studio_dlg = getattr(
                    self._owner_window, "_analysis_studio_dialog", None
                )
                if studio_dlg is not None and hasattr(studio_dlg, "studio"):
                    studio_dlg.studio.hier_interactions_edit.setText(str(dst_csv))
                    studio_dlg.studio.hier_from_tracking_cb.setChecked(False)

        return {
            "csv_path": str(dst_csv),
            "displacements": displacements,
            "summary": summary_rows,
        }

    def _on_contested_zones_finished(
        self, payload: object, *, open_studio: bool = True
    ) -> None:
        if isinstance(payload, dict):
            self._apply_contested_zones_result(payload, open_studio=open_studio)
        self._maybe_cleanup_stopped_thread()

    def _start_contested_zones_export_async(
        self,
        *,
        tracking_csv: Path | str | None = None,
        output_csv: Path | str | None = None,
        open_studio: bool = True,
    ) -> None:
        if self._export_thread is not None:
            self._set_status("An export is already running. Please wait.", busy=True)
            return
        try:
            zone_p, csv_p, dst_csv, fps = self._resolve_contested_zones_inputs(
                tracking_csv=tracking_csv,
                output_csv=output_csv,
            )
        except Exception as exc:
            logger.warning("Contested-zone analysis input validation failed: %s", exc)
            self._set_status(f"Contested-zone analysis failed: {exc}", busy=False)
            return

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _ContestedZonesWorker(
            zone_path=zone_p,
            csv_path=csv_p,
            output_csv=dst_csv,
            fps=fps,
        )
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        thread.started.connect(worker.run)
        bridge.connect(
            worker.finished,
            lambda payload, _open=open_studio: self._on_contested_zones_finished(
                payload, open_studio=_open
            ),
            arity=1,
        )
        bridge.connect(worker.failed, self._on_export_failed, arity=1)
        bridge.connect(worker.canceled, self._on_export_canceled, arity=0)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.failed.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.canceled.connect(thread.quit, QtCore.Qt.DirectConnection)
        bridge.set_finished_callback(
            lambda t=thread: self._on_export_thread_finished(t)
        )

        self._export_thread = thread
        self._export_worker = worker
        self._export_bridge = bridge
        self._active_status_prefix = "Contested-zone analysis"
        self._active_export_started = time.monotonic()
        self._cancel_requested = False
        self._update_mode_button_state()
        self._set_status(
            "Contested-zone analysis: analyzing occupancy and displacements…",
            busy=True,
        )
        thread.start()

    def export_contested_zones_to_social_hierarchy(
        self,
        *,
        tracking_csv: Path | str | None = None,
        output_csv: Path | str | None = None,
        open_studio: bool = False,
    ) -> dict[str, object] | None:
        """Analyze contested multi-animal zone occupancy and export displacements for Tab 7."""
        try:
            zone_p, csv_p, dst_csv, fps = self._resolve_contested_zones_inputs(
                tracking_csv=tracking_csv,
                output_csv=output_csv,
            )
            payload = _execute_contested_zones_job(
                zone_path=zone_p,
                csv_path=csv_p,
                output_csv=dst_csv,
                fps=fps,
            )
        except Exception as exc:
            logger.warning("Contested-zone analysis failed: %s", exc)
            self._set_status(f"Contested-zone analysis failed: {exc}", busy=False)
            return None
        if payload is None:
            return None
        return self._apply_contested_zones_result(payload, open_studio=open_studio)

    # ------------------------------------------------------------------ #
    # File browsing & auto-detection
    # ------------------------------------------------------------------ #
    def _dialog_start_dir(self, preferred_path: str = "") -> str:
        for candidate in (
            preferred_path,
            self.zone_path_edit.text().strip(),
            self.video_path_edit.text().strip(),
            str(getattr(self._owner_window, "video_file", "") or "").strip()
            if self._owner_window is not None
            else "",
        ):
            if not candidate:
                continue
            path = Path(candidate).expanduser()
            target = path if path.is_dir() else path.parent
            if target.exists():
                return str(target)
        return str(Path.home())

    def browse_video(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            self._dialog_start_dir(self.video_path_edit.text().strip()),
            "Video Files (*.mp4 *.avi *.mkv *.mov *.m4v)",
        )
        if filename:
            self._set_line_edit_programmatic(self.video_path_edit, filename)
            self._refresh_input_defaults_from_video()
            self._set_status("Video selected. Updated FPS and suggested zone file.")

    def browse_zone(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select Zone JSON File",
            self._dialog_start_dir(self.zone_path_edit.text().strip()),
            "JSON Files (*.json)",
        )
        if filename:
            self.zone_path_edit.setText(filename)
            self._set_status(f"Using zone file: {filename}")

    def browse_zone_policy(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select Zone Occupancy Policy JSON",
            self._dialog_start_dir(self.zone_policy_path_edit.text().strip()),
            "JSON Files (*.json)",
        )
        if filename:
            self.zone_policy_path_edit.setText(filename)
            self._set_status(f"Using zone occupancy policy: {filename}")

    def _set_line_edit_programmatic(
        self, line_edit: QtWidgets.QLineEdit, value: str
    ) -> None:
        self._programmatic_path_update = True
        try:
            line_edit.setText(value)
        finally:
            self._programmatic_path_update = False

    def _bind_live_updates(self) -> None:
        self.video_path_edit.textChanged.connect(self._update_mode_button_state)
        self.video_path_edit.textChanged.connect(self._on_video_path_edited)
        self.zone_path_edit.textChanged.connect(self._update_mode_button_state)
        self.zone_path_edit.textChanged.connect(self._update_zone_file_summary)
        self.zone_policy_path_edit.textChanged.connect(self._update_mode_button_state)

    def _on_video_path_edited(self, *_args) -> None:
        if not self._programmatic_path_update:
            self._set_status("Video path changed. Click Auto to refresh zone.")

    def _update_zone_file_summary(self, *_args) -> None:
        label = getattr(self, "zone_summary_label", None)
        if label is None:
            return
        raw = self.zone_path_edit.text().strip()
        if not raw:
            label.setText(
                "No Zone JSON selected (Annolid will auto-search alongside the video)."
            )
            return
        path = Path(raw).expanduser()
        if not path.is_file():
            label.setText("Zone JSON file not found on disk.")
            return
        try:
            if path.stat().st_size > _MAX_ZONE_SUMMARY_BYTES:
                label.setText("Zone JSON is too large for live preview summary.")
                return
            payload = json.loads(path.read_text(encoding="utf-8"))
            specs = load_zone_shapes(payload) if isinstance(payload, dict) else []
        except (OSError, ValueError, TypeError) as exc:
            label.setText(f"Could not read Zone JSON: {exc}")
            return
        if not specs:
            label.setText("Warning: selected JSON contains 0 recognizable zone shapes.")
            return
        kinds = Counter(spec.zone_kind for spec in specs)
        kind_summary = ", ".join(f"{k}: {v}" for k, v in sorted(kinds.items()))
        label.setText(f"{len(specs)} zone(s) ready ({kind_summary}).")

    def _set_status(self, message: str, *, busy: bool = False) -> None:
        self.status_label.setText(str(message or ""))
        self.progress.setVisible(bool(busy))
        if busy:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)

    def _set_output_mode(self, mode_key: str) -> None:
        for index in range(self.output_mode_combo.count()):
            if str(self.output_mode_combo.itemData(index) or "") == str(mode_key):
                self.output_mode_combo.setCurrentIndex(index)
                break

    def _owner_session_context(
        self,
    ) -> tuple[str | None, str | None, str | None, float | None]:
        owner = self._owner_window
        if owner is None:
            return (None, None, None, None)
        video_path = str(getattr(owner, "video_file", "") or "").strip() or None
        zone_path = str(getattr(owner, "zone_path", "") or "").strip() or None
        zone_policy_path = (
            str(getattr(owner, "zone_policy_path", "") or "").strip() or None
        )
        fps_value = getattr(owner, "fps", None)
        try:
            fps = float(fps_value) if fps_value else None
        except (TypeError, ValueError):
            fps = None
        return (video_path, zone_path, zone_policy_path, fps)

    def _prefill_from_context(
        self,
        *,
        video_path: str | None,
        zone_path: str | None,
        zone_policy_path: str | None,
        fps: float | None,
    ) -> None:
        resolved_video = str(video_path or "").strip() or None
        resolved_zone = str(zone_path or "").strip() or None
        resolved_zone_policy = str(zone_policy_path or "").strip() or None
        resolved_fps = fps
        if (
            not resolved_video
            or not resolved_zone
            or not resolved_zone_policy
            or not resolved_fps
        ):
            (
                owner_video,
                owner_zone,
                owner_zone_policy,
                owner_fps,
            ) = self._owner_session_context()
            if not resolved_video:
                resolved_video = owner_video
            if not resolved_zone:
                resolved_zone = owner_zone
            if not resolved_zone_policy:
                resolved_zone_policy = owner_zone_policy
            if not resolved_fps:
                resolved_fps = owner_fps
        if resolved_video:
            self._set_line_edit_programmatic(self.video_path_edit, resolved_video)
            self._refresh_input_defaults_from_video(
                preferred_zone_file=resolved_zone,
                preferred_fps=resolved_fps,
                preferred_policy_file=resolved_zone_policy,
            )
            self._set_status("Loaded open session context for zone analysis.")
        else:
            if resolved_zone:
                self.zone_path_edit.setText(resolved_zone)
            if resolved_zone_policy:
                self.zone_policy_path_edit.setText(resolved_zone_policy)
            self._set_status("Select a video to begin zone analysis.")
        self._update_mode_button_state()

    def apply_session_context(self) -> None:
        video_path, zone_path, zone_policy_path, fps = self._owner_session_context()
        if not video_path:
            self._set_status("No open video in the main window.", busy=False)
            return
        self._set_line_edit_programmatic(self.video_path_edit, video_path)
        self._refresh_input_defaults_from_video(
            preferred_zone_file=zone_path,
            preferred_fps=fps,
            preferred_policy_file=zone_policy_path,
        )
        self._set_status("Applied open video/session zone settings.")

    def _update_mode_button_state(self, *args) -> None:
        _ = args
        has_video = bool(self.video_path_edit.text().strip())
        running = self._export_thread is not None
        self.run_export_button.setEnabled(has_video and not running)
        self.cancel_export_button.setEnabled(running and not self._cancel_requested)
        self.cancel_export_button.setText(
            "Canceling…" if self._cancel_requested and running else "Cancel Export"
        )
        self.mode_shortcut_button.setEnabled(not running)
        self.video_path_button.setEnabled(not running)
        self.use_session_button.setEnabled(
            (not running) and self._owner_window is not None
        )
        self.zone_path_button.setEnabled(not running)
        self.autodetect_zone_button.setEnabled(not running)
        self.zone_policy_path_button.setEnabled(not running)
        self.autodetect_zone_policy_button.setEnabled(not running)
        self.video_path_edit.setEnabled(not running)
        self.zone_path_edit.setEnabled(not running)
        self.zone_policy_path_edit.setEnabled(not running)
        self.fps_edit.setEnabled(not running)
        self.anchor_part_combo.setEnabled(not running)
        self.min_body_overlap_spin.setEnabled(not running)
        self.entry_rule_combo.setEnabled(not running)
        self.contested_hierarchy_button.setEnabled(not running)
        self.calibrate_scale_button.setEnabled(not running)
        self.export_events_csv_checkbox.setEnabled(not running)
        self.profile_combo.setEnabled(not running)
        self.output_mode_combo.setEnabled(not running)
        self.latency_reference_edit.setEnabled(
            (not running) and bool(self._selected_mode_spec().get("requires_latency"))
        )

    def _refresh_input_defaults_from_video(
        self,
        *,
        preferred_zone_file: str | None = None,
        preferred_fps: float | None = None,
        preferred_policy_file: str | None = None,
    ) -> None:
        video_path = self.video_path_edit.text().strip()
        if not video_path:
            return
        previous_video = self._loaded_video_path
        video_changed = bool(previous_video and previous_video != video_path)
        self._loaded_video_path = video_path
        fps, zone_file = self.extract_fps_and_find_zone_file(
            video_path, preferred_zone_file=preferred_zone_file
        )
        if preferred_fps:
            fps = preferred_fps
        if fps:
            self.fps_edit.setText(str(fps))
        if preferred_zone_file and str(preferred_zone_file).strip():
            self.zone_path_edit.setText(str(preferred_zone_file).strip())
        elif zone_file:
            self.zone_path_edit.setText(zone_file)
        elif video_changed:
            self.zone_path_edit.clear()
        if preferred_policy_file and str(preferred_policy_file).strip():
            self.zone_policy_path_edit.setText(str(preferred_policy_file).strip())
        else:
            inferred_policy = self._infer_zone_policy_file(
                video_path, zone_file=self.zone_path_edit.text().strip() or zone_file
            )
            if inferred_policy is not None:
                self.zone_policy_path_edit.setText(str(inferred_policy))
            elif video_changed:
                self.zone_policy_path_edit.clear()

    def autodetect_zone_file(self) -> None:
        video_path = self.video_path_edit.text().strip()
        if not video_path:
            self._set_status("Select a video first to auto-detect zone files.")
            return
        _, zone_file = self.extract_fps_and_find_zone_file(video_path)
        if zone_file:
            self.zone_path_edit.setText(zone_file)
            self._set_status(f"Detected zone file: {zone_file}")
        else:
            self._set_status("No zone JSON was auto-detected for this video.")

    def autodetect_zone_policy_file(self) -> None:
        video_path = self.video_path_edit.text().strip()
        zone_path = self.zone_path_edit.text().strip() or None
        if not video_path and not zone_path:
            self._set_status(
                "Select a video or zone JSON first to auto-detect a policy."
            )
            return
        detected = self._infer_zone_policy_file(video_path, zone_file=zone_path)
        if detected is not None:
            self.zone_policy_path_edit.setText(str(detected))
            self._set_status(f"Detected zone policy file: {detected}")
        else:
            self._set_status("No zone occupancy policy JSON was auto-detected.")

    # ------------------------------------------------------------------ #
    # Profile & mode helpers
    # ------------------------------------------------------------------ #
    def _selected_assay_profile(self) -> str:
        return self.profile_combo.currentData() or self.profile_combo.currentText()

    def _selected_mode_spec(self) -> dict[str, object]:
        mode_key = (
            self.output_mode_combo.currentData() or self.output_mode_combo.currentText()
        )
        for spec in self._mode_specs:
            if spec["key"] == mode_key:
                return spec
        return self._mode_specs[0]

    def _update_profile_card(self, *args) -> None:
        _ = args
        self.profile_card_value.setText(
            self.profile_combo.currentText().strip() or "Generic"
        )

    def _update_output_card(self, *args) -> None:
        _ = args
        self.output_card_value.setText(
            self.output_mode_combo.currentText().strip() or "Zone metrics"
        )

    def _update_latency_card(self, *args) -> None:
        _ = args
        value = self.latency_reference_edit.text().strip()
        self.latency_card_value.setText(value if value else "Auto")

    def _update_profile_hint(self, *args) -> None:
        _ = args
        profile_name = self._selected_assay_profile()
        profile = next(
            (item for item in self._assay_profiles if item.name == profile_name),
            None,
        )
        if profile is None:
            self.profile_hint_label.setText(
                "Selected profile controls how the summary filters zones and labels the output."
            )
            return
        self.profile_hint_label.setText(f"{profile.title}: {profile.description}")

    def _update_mode_hint(self, *args) -> None:
        _ = args
        spec = self._selected_mode_spec()
        self.mode_hint_label.setText(str(spec.get("description") or "").strip())

    def _update_latency_requirement(self, *args) -> None:
        _ = args
        spec = self._selected_mode_spec()
        requires_latency = bool(spec.get("requires_latency"))
        running = self._export_thread is not None
        self.latency_reference_edit.setEnabled((not running) and requires_latency)
        if requires_latency:
            self.latency_reference_edit.setPlaceholderText(
                "Optional latency reference frame (used by social summary)"
            )
        else:
            self.latency_reference_edit.setPlaceholderText(
                "Not required for this export mode"
            )

    @staticmethod
    def _parse_optional_fps(text: str) -> float | None:
        cleaned = str(text or "").strip()
        if not cleaned:
            return None
        try:
            fps = float(cleaned)
        except ValueError as exc:
            raise ValueError("FPS must be a positive number.") from exc
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("FPS must be a positive number.")
        return fps

    def _selected_anchor_part(self) -> str | None:
        combo = getattr(self, "anchor_part_combo", None)
        if combo is None:
            return None
        val = str(combo.currentText() or "").strip()
        return val or None

    def _selected_min_body_overlap(self) -> float | None:
        spin = getattr(self, "min_body_overlap_spin", None)
        if spin is None:
            return None
        val = float(spin.value())
        return val if val > 0.0 else None

    def _build_analyzer(self, assay_profile=None):
        video_path = self.video_path_edit.text().strip()
        zone_path = self.zone_path_edit.text().strip() or None
        zone_policy_path = self.zone_policy_path_edit.text().strip() or None
        fps = self._parse_optional_fps(self.fps_edit.text())
        selected_profile = (
            assay_profile
            if assay_profile is not None
            else self._selected_assay_profile()
        )
        if not video_path:
            raise ValueError("A video path is required.")
        from annolid.postprocessing.tracking_results_analyzer import (
            TrackingResultsAnalyzer,
        )

        return TrackingResultsAnalyzer(
            video_path,
            zone_file=zone_path,
            fps=fps,
            assay_profile=selected_profile,
            zone_policy_file=zone_policy_path,
            anchor_part=self._selected_anchor_part(),
            min_body_overlap_fraction=self._selected_min_body_overlap(),
        )

    def _build_export_job(
        self,
        *,
        export_method_name: str,
        assay_profile: str | None = None,
        latency_reference_frame: int | None = None,
    ) -> dict[str, object]:
        video_path = self.video_path_edit.text().strip()
        zone_path = self.zone_path_edit.text().strip() or None
        zone_policy_path = self.zone_policy_path_edit.text().strip() or None
        fps = self._parse_optional_fps(self.fps_edit.text())
        if not video_path:
            raise ValueError("A video path is required.")
        profile = assay_profile or self._selected_assay_profile()
        return {
            "video_path": video_path,
            "zone_path": zone_path,
            "fps": fps,
            "assay_profile": str(profile),
            "export_method_name": str(export_method_name),
            "latency_reference_frame": latency_reference_frame,
            "zone_policy_path": zone_policy_path,
            "anchor_part": self._selected_anchor_part(),
            "min_body_overlap_fraction": self._selected_min_body_overlap(),
            "entry_rule": self._selected_entry_rule(),
            "export_events_csv": bool(
                getattr(self, "export_events_csv_checkbox", None) is not None
                and self.export_events_csv_checkbox.isChecked()
            ),
        }

    @staticmethod
    def _parse_integer_frame_text(text: str) -> int | None:
        value = str(text or "").strip()
        if not value:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _latency_reference_frame(self):
        text = self.latency_reference_edit.text().strip()
        if not text:
            return None
        frame = self._parse_integer_frame_text(text)
        if frame is None:
            raise ValueError("Latency reference frame must be an integer frame number.")
        return frame

    # ------------------------------------------------------------------ #
    # FPS & file discovery
    # ------------------------------------------------------------------ #
    def extract_fps_and_find_zone_file(
        self, video_path, *, preferred_zone_file: str | None = None
    ):
        fps = None
        zone_file = None
        expanded_video_path = str(Path(str(video_path)).expanduser())
        if os.path.exists(expanded_video_path):
            video = None
            try:
                video = CV2Video(expanded_video_path)
                fps = video.get_fps()
            except Exception:
                fps = None
            finally:
                if video is not None:
                    try:
                        video.release()
                    except (OSError, RuntimeError, AttributeError, TypeError):
                        logger.debug(
                            "Failed to release video handle after FPS probe for %s",
                            expanded_video_path,
                            exc_info=True,
                        )
            zone_file = self._infer_zone_file_for_video(
                expanded_video_path, preferred_zone_file=preferred_zone_file
            )
        return fps, (str(zone_file) if zone_file else None)

    @staticmethod
    def _is_valid_zone_file(path_value: str | Path | None) -> bool:
        if not path_value:
            return False
        try:
            path = Path(path_value).expanduser()
        except (TypeError, ValueError, OSError):
            return False
        return path.exists() and path.is_file() and path.suffix.lower() == ".json"

    @staticmethod
    def _json_contains_zones(path: Path) -> bool:
        try:
            if path.stat().st_size > _MAX_ZONE_SUMMARY_BYTES:
                return False
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return False
        if not isinstance(payload, dict):
            return False
        return bool(load_zone_shapes(payload))

    def _infer_zone_file_for_video(
        self, video_path: str, *, preferred_zone_file: str | None = None
    ) -> Path | None:
        explicit_candidates: list[Path] = []
        fallback_manual_candidates: list[Path] = []

        def _append(target: list[Path], path_value: str | Path | None) -> None:
            if not path_value:
                return
            path = Path(path_value).expanduser()
            if path not in target:
                target.append(path)

        if self._is_valid_zone_file(preferred_zone_file):
            _append(explicit_candidates, preferred_zone_file)
        video_file = Path(video_path).expanduser()
        _append(explicit_candidates, zone_file_for_source(str(video_file)))
        _append(
            explicit_candidates, video_file.with_name(f"{video_file.stem}_zones.json")
        )

        video_dir = video_file.with_suffix("")
        if video_dir.exists():
            _append(
                explicit_candidates,
                zone_file_for_source(video_dir / f"{video_dir.name}_000000000.png"),
            )
            for path in sorted(video_dir.glob("*_zones.json")):
                _append(explicit_candidates, path)
            for filename in find_manual_labeled_json_files(str(video_dir)):
                _append(fallback_manual_candidates, video_dir / filename)

        for candidate in explicit_candidates:
            if self._is_valid_zone_file(candidate):
                return candidate
        for candidate in fallback_manual_candidates:
            if self._is_valid_zone_file(candidate) and self._json_contains_zones(
                candidate
            ):
                return candidate
        return None

    def _infer_zone_policy_file(
        self, video_path: str | None, *, zone_file: str | None = None
    ) -> Path | None:
        candidates: list[Path] = []
        if zone_file:
            derived = zone_policy_file_for_zone_path(Path(zone_file).expanduser())
            if derived is not None:
                candidates.append(derived)
        if video_path:
            expanded_video = Path(video_path).expanduser()
            video_zone = zone_file_for_source(str(expanded_video))
            if video_zone is not None:
                derived = zone_policy_file_for_zone_path(video_zone)
                if derived is not None and derived not in candidates:
                    candidates.append(derived)
            video_dir = expanded_video.with_suffix("")
            if video_dir.is_dir():
                for path in sorted(video_dir.glob("*_zones_policy.json")):
                    if path not in candidates:
                        candidates.append(path)
        for candidate in candidates:
            if self._is_valid_zone_file(candidate):
                return candidate
        return None

    # ------------------------------------------------------------------ #
    # Export execution (sync + async) & preview
    # ------------------------------------------------------------------ #
    def _run_export_sync(
        self,
        export_method_name: str,
        *,
        status_prefix: str,
        assay_profile=None,
        latency_reference_frame=None,
        show_error_dialog: bool = True,
    ) -> str | None:
        start = time.monotonic()
        try:
            self._set_status(
                f"{status_prefix}: preparing analyzer and inputs…",
                busy=True,
            )
            job = self._build_export_job(
                export_method_name=export_method_name,
                assay_profile=assay_profile,
                latency_reference_frame=latency_reference_frame,
            )
            self._set_status(f"{status_prefix}: running export…", busy=True)
            result = _execute_zone_export_job(job)
            output_path, events_path, _ = result
            pose_csv_path = getattr(result, "pose_csv_path", None)
        except Exception as exc:
            self._set_status(f"{status_prefix} failed: {exc}", busy=False)
            if show_error_dialog:
                QtWidgets.QMessageBox.warning(self, f"{status_prefix} failed", str(exc))
            else:
                logger.warning("%s failed: %s", status_prefix, exc)
            return None
        elapsed = time.monotonic() - start
        self._record_last_output(str(output_path))
        events_note = f" + events CSV ({Path(events_path).name})" if events_path else ""
        pose_note = (
            f" + pose entries CSV ({Path(pose_csv_path).name})" if pose_csv_path else ""
        )
        self._set_status(
            f"{status_prefix} saved to {output_path}{events_note}{pose_note} ({elapsed:.1f}s).",
            busy=False,
        )
        return output_path

    def _populate_csv_preview_table(self, csv_target: Path) -> None:
        try:
            with csv_target.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader, None)
                if not header:
                    self.results_preview_table.clear()
                    self.results_preview_table.setRowCount(0)
                    self.results_preview_table.setColumnCount(0)
                    return
                rows: list[list[str]] = []
                for idx, row in enumerate(reader):
                    if idx >= 50:
                        break
                    rows.append(row)
            cols = [str(c) for c in header]
            self.results_preview_table.clear()
            self.results_preview_table.setColumnCount(len(cols))
            self.results_preview_table.setRowCount(len(rows))
            self.results_preview_table.setHorizontalHeaderLabels(cols)
            for r_idx, row in enumerate(rows):
                for c_idx in range(len(cols)):
                    txt = str(row[c_idx]) if c_idx < len(row) else ""
                    self.results_preview_table.setItem(
                        r_idx, c_idx, QtWidgets.QTableWidgetItem(txt)
                    )
            self.results_preview_table.resizeColumnsToContents()
        except (OSError, ValueError, TypeError, RuntimeError, csv.Error):
            logger.debug(
                "Could not render CSV preview for %s",
                csv_target,
                exc_info=True,
            )

    def _record_last_output(self, output_path: str) -> None:
        out_p = Path(str(output_path or "").strip())
        self._last_output_path = str(out_p)
        exists = out_p.exists()
        self.open_report_button.setEnabled(exists)
        self.open_folder_button.setEnabled(exists or out_p.parent.exists())

        csv_target: Path | None = None
        md_target: Path | None = None
        if out_p.is_file() and out_p.suffix.lower() == ".csv":
            csv_target = out_p
        elif out_p.is_file() and out_p.suffix.lower() == ".md":
            md_target = out_p
            sibling_csv = out_p.with_suffix(".csv")
            if sibling_csv.is_file():
                csv_target = sibling_csv

        if csv_target is not None:
            self._populate_csv_preview_table(csv_target)

        if hasattr(self, "report_preview_text"):
            if md_target is not None:
                try:
                    if md_target.stat().st_size > _MAX_MARKDOWN_PREVIEW_BYTES:
                        with md_target.open("r", encoding="utf-8") as handle:
                            preview_text = (
                                handle.read(_MAX_MARKDOWN_PREVIEW_BYTES)
                                + "\n\n... (preview truncated; click Open Report to view full file)"
                            )
                    else:
                        preview_text = md_target.read_text(encoding="utf-8")
                    self.report_preview_text.setPlainText(preview_text)
                    if hasattr(self, "preview_tabs"):
                        self.preview_tabs.setCurrentIndex(1)
                except OSError:
                    logger.debug(
                        "Could not read Markdown preview for %s",
                        md_target,
                        exc_info=True,
                    )
            else:
                self.report_preview_text.clear()
                if hasattr(self, "preview_tabs"):
                    self.preview_tabs.setCurrentIndex(0)

    def _open_last_output(self) -> None:
        if self._last_output_path and Path(self._last_output_path).exists():
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(Path(self._last_output_path).resolve()))
            )

    def _open_last_output_folder(self) -> None:
        if not self._last_output_path:
            return
        folder = Path(self._last_output_path).resolve().parent
        if folder.exists():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

    def _cleanup_export_worker(self) -> None:
        self._export_thread = None
        self._export_worker = None
        self._active_status_prefix = None
        self._active_export_started = None
        self._cancel_requested = False
        self._update_mode_button_state()

    def _on_export_thread_finished(self, thread: QtCore.QThread) -> None:
        if self._export_thread is thread:
            self._cleanup_export_worker()

    def _maybe_cleanup_stopped_thread(self) -> None:
        thread = self._export_thread
        if thread is not None and (
            not isinstance(thread, QtCore.QThread) or not thread.isRunning()
        ):
            self._cleanup_export_worker()

    def _on_export_finished(
        self,
        output_path: str,
        events_path: str = "",
        pose_csv_path: str = "",
    ) -> None:
        status_prefix = self._active_status_prefix or "Zone analysis export"
        started = self._active_export_started
        elapsed = (time.monotonic() - started) if started is not None else None
        elapsed_suffix = f" ({elapsed:.1f}s)" if elapsed is not None else ""
        events_note = f" + events CSV ({Path(events_path).name})" if events_path else ""
        pose_note = (
            f" + pose entries CSV ({Path(pose_csv_path).name})" if pose_csv_path else ""
        )
        self._record_last_output(output_path)
        if self._cancel_requested:
            self._set_status(
                f"{status_prefix}: cancellation requested, but current step completed and saved {output_path}{events_note}{pose_note}{elapsed_suffix}.",
                busy=False,
            )
        else:
            self._set_status(
                f"{status_prefix} saved to {output_path}{events_note}{pose_note}{elapsed_suffix}.",
                busy=False,
            )
        self._maybe_cleanup_stopped_thread()

    def _on_export_failed(self, message: str) -> None:
        status_prefix = self._active_status_prefix or "Zone analysis export"
        self._set_status(f"{status_prefix} failed: {message}", busy=False)
        self._maybe_cleanup_stopped_thread()
        QtWidgets.QMessageBox.warning(self, f"{status_prefix} failed", str(message))

    def _on_export_canceled(self) -> None:
        status_prefix = self._active_status_prefix or "Zone analysis export"
        self._set_status(f"{status_prefix} canceled.", busy=False)
        self._maybe_cleanup_stopped_thread()

    def _cancel_running_export(self) -> None:
        if self._export_worker is None or self._export_thread is None:
            self._set_status("No active export to cancel.")
            return
        self._cancel_requested = True
        self._update_mode_button_state()
        self._set_status(
            "Cancellation requested. Waiting for the current export step to stop…",
            busy=True,
        )
        try:
            QtCore.QMetaObject.invokeMethod(
                self._export_worker,
                "request_cancel",
                QtCore.Qt.QueuedConnection,
            )
        except Exception:
            self._set_status(
                "Cancellation request could not be delivered. Export is still running.",
                busy=True,
            )

    def _run_export_async(
        self,
        export_method_name: str,
        *,
        status_prefix: str,
        assay_profile=None,
        latency_reference_frame=None,
    ) -> None:
        if self._export_thread is not None:
            self._set_status("An export is already running. Please wait.", busy=True)
            return
        try:
            job = self._build_export_job(
                export_method_name=export_method_name,
                assay_profile=assay_profile,
                latency_reference_frame=latency_reference_frame,
            )
        except Exception as exc:
            self._set_status(f"{status_prefix} failed: {exc}", busy=False)
            QtWidgets.QMessageBox.warning(self, f"{status_prefix} failed", str(exc))
            return

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _ZoneExportWorker(job=job)
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        thread.started.connect(worker.run)
        bridge.connect(worker.finished, self._on_export_finished, arity=3)
        bridge.connect(worker.failed, self._on_export_failed, arity=1)
        bridge.connect(worker.canceled, self._on_export_canceled, arity=0)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.failed.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.canceled.connect(thread.quit, QtCore.Qt.DirectConnection)
        bridge.set_finished_callback(
            lambda t=thread: self._on_export_thread_finished(t)
        )

        self._export_thread = thread
        self._export_worker = worker
        self._export_bridge = bridge
        self._active_status_prefix = status_prefix
        self._active_export_started = time.monotonic()
        self._cancel_requested = False
        self._update_mode_button_state()
        self._set_status(f"{status_prefix}: running export…", busy=True)
        thread.start()

    def _run_selected_export(self):
        spec = self._selected_mode_spec()
        status_prefix = str(spec["status_prefix"])
        profile_mode = str(spec.get("assay_profile") or "selected")
        assay_profile = (
            "generic" if profile_mode == "generic" else self._selected_assay_profile()
        )
        try:
            latency_reference = (
                self._latency_reference_frame()
                if bool(spec.get("requires_latency"))
                else None
            )
        except ValueError as exc:
            self._set_status(f"{status_prefix} failed: {exc}", busy=False)
            QtWidgets.QMessageBox.warning(self, f"{status_prefix} failed", str(exc))
            return
        self._run_export_async(
            str(spec["method"]),
            status_prefix=status_prefix,
            assay_profile=assay_profile,
            latency_reference_frame=latency_reference,
        )

    def export_legacy_csv(self):
        return self._run_export_sync(
            "save_all_instances_zone_time_to_csv",
            status_prefix="Legacy place-preference export",
            assay_profile="generic",
        )

    def export_zone_metrics_csv(self, *, show_error_dialog: bool = True):
        return self._run_export_sync(
            "save_zone_metrics_to_csv",
            status_prefix="Generic zone metrics export",
            assay_profile=self._selected_assay_profile(),
            show_error_dialog=show_error_dialog,
        )

    def export_assay_summary(self):
        return self._run_export_sync(
            "save_assay_summary_report",
            status_prefix="Assay summary export",
            assay_profile=self._selected_assay_profile(),
        )

    def export_social_summary(self):
        status_prefix = "Social summary export"
        try:
            latency_reference = self._latency_reference_frame()
        except ValueError as exc:
            self._set_status(f"{status_prefix} failed: {exc}", busy=False)
            QtWidgets.QMessageBox.warning(self, f"{status_prefix} failed", str(exc))
            return None
        return self._run_export_sync(
            "save_social_summary_report",
            status_prefix=status_prefix,
            assay_profile=self._selected_assay_profile(),
            latency_reference_frame=latency_reference,
        )

    def run_analysis_without_gui(self, video_path, zone_path=None, fps=None):
        self._set_line_edit_programmatic(self.video_path_edit, video_path)
        self._refresh_input_defaults_from_video(
            preferred_zone_file=zone_path,
            preferred_fps=fps,
        )
        return self.export_zone_metrics_csv(show_error_dialog=False)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._export_thread is not None:
            self._set_status(
                "Zone analysis export is still running. Wait for it to complete."
            )
            event.ignore()
            return
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    dialog = TrackingAnalyzerDialog()
    dialog.exec_()
    sys.exit(app.exec_())
