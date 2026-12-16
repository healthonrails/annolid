"""Reusable Qt widgets, background worker, and re-exported helpers for Google Colab Studio."""

from __future__ import annotations

import threading
import webbrowser
from typing import Any, Callable, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.colab import ColabAuthRequiredError, ColabMetricPoint
from annolid.colab.auth import sanitize_oauth_authorization_code
from annolid.gui.widgets.colab_dialog_helpers import (
    _format_duration as _format_duration,
    build_metrics_chart_series as build_metrics_chart_series,
    collect_monitor_plot_paths as collect_monitor_plot_paths,
    find_best_checkpoint as find_best_checkpoint,
    format_account_banner_fields as format_account_banner_fields,
    format_friendly_colab_error as format_friendly_colab_error,
    resolve_backend_for_sign_in_method as resolve_backend_for_sign_in_method,
    resolve_colab_open_target as resolve_colab_open_target,
)


class _ColabMetricsChartWidget(QtWidgets.QWidget):
    """Lightweight pure-Qt live training curves widget (Loss & mAP50)."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._points: list[ColabMetricPoint] = []
        self.setMinimumHeight(185)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Preferred,
        )

    def set_points(self, points: list[ColabMetricPoint]) -> None:
        self._points = list(points)
        self.update()

    def clear(self) -> None:
        self._points = []
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = self.rect().adjusted(2, 2, -2, -2)
        gap = 12
        half_w = max(120, (rect.width() - gap) // 2)
        left_rect = QtCore.QRect(rect.left(), rect.top(), half_w, rect.height())
        right_rect = QtCore.QRect(
            left_rect.right() + gap,
            rect.top(),
            max(120, rect.right() - (left_rect.right() + gap)),
            rect.height(),
        )

        raw_loss_series, raw_metric_series = build_metrics_chart_series(self._points)
        loss_series = [
            (name, QtGui.QColor(*rgb), pts) for name, rgb, pts in raw_loss_series
        ]
        metric_series = [
            (name, QtGui.QColor(*rgb), pts) for name, rgb, pts in raw_metric_series
        ]

        self._draw_panel(
            painter,
            left_rect,
            title="Training / Validation Loss",
            series=loss_series,
            empty_text="Waiting for epoch loss metrics…",
            fixed_unit_range=False,
        )
        self._draw_panel(
            painter,
            right_rect,
            title="Validation Metric (mAP50 / Dice)",
            series=metric_series,
            empty_text="Waiting for validation metrics…",
            fixed_unit_range=True,
        )
        painter.end()

    def _draw_panel(
        self,
        painter: QtGui.QPainter,
        panel: QtCore.QRect,
        *,
        title: str,
        series: list[tuple[str, QtGui.QColor, list[tuple[int, float]]]],
        empty_text: str,
        fixed_unit_range: bool,
    ) -> None:
        # Card background & border
        pal = self.palette()
        bg = pal.color(QtGui.QPalette.Base)
        fg = pal.color(QtGui.QPalette.Text)
        muted = QtGui.QColor(fg)
        muted.setAlpha(135)
        border = QtGui.QColor(fg)
        border.setAlpha(45)

        painter.setPen(QtGui.QPen(border, 1))
        painter.setBrush(bg)
        painter.drawRoundedRect(panel, 6, 6)

        header_font = painter.font()
        header_font.setBold(True)
        header_font.setPointSize(max(9, header_font.pointSize()))
        painter.setFont(header_font)
        painter.setPen(fg)
        painter.drawText(
            panel.adjusted(10, 6, -10, -panel.height() + 26),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            title,
        )

        # Latest values legend on top-right
        legend_font = painter.font()
        legend_font.setBold(False)
        legend_font.setPointSize(max(8, legend_font.pointSize() - 1))
        painter.setFont(legend_font)
        if series:
            summary_parts = [
                f"{name}: {pts[-1][1]:.4f}" for name, _c, pts in series if pts
            ]
            painter.setPen(muted)
            painter.drawText(
                panel.adjusted(10, 6, -10, -panel.height() + 26),
                QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                "  |  ".join(summary_parts),
            )

        plot = panel.adjusted(46, 30, -14, -24)
        if plot.width() < 20 or plot.height() < 20:
            return

        if not series:
            painter.setPen(muted)
            painter.drawText(plot, QtCore.Qt.AlignCenter, empty_text)
            return

        all_x = [x for _n, _c, pts in series for x, _y in pts]
        all_y = [y for _n, _c, pts in series for _x, y in pts]
        min_x = min(all_x)
        max_x = max(all_x)
        if max_x == min_x:
            max_x = min_x + 1

        if fixed_unit_range:
            min_y = 0.0
            max_y = max(1.0, max(all_y) * 1.05)
        else:
            min_y = min(all_y)
            max_y = max(all_y)
            span = max_y - min_y
            if span <= 1e-9:
                pad = max(0.1, abs(max_y) * 0.1)
                min_y = max(0.0, min_y - pad)
                max_y = max_y + pad
            else:
                min_y = max(0.0, min_y - span * 0.08)
                max_y = max_y + span * 0.08

        # Grid lines + Y-axis labels
        grid_pen = QtGui.QPen(border, 1, QtCore.Qt.DotLine)
        for frac in (0.0, 0.5, 1.0):
            y_px = int(plot.bottom() - frac * plot.height())
            painter.setPen(grid_pen)
            painter.drawLine(plot.left(), y_px, plot.right(), y_px)
            y_val = min_y + frac * (max_y - min_y)
            painter.setPen(muted)
            painter.drawText(
                QtCore.QRect(panel.left() + 4, y_px - 8, 38, 16),
                QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                f"{y_val:.2f}",
            )

        # X-axis endpoints
        painter.setPen(muted)
        painter.drawText(
            QtCore.QRect(plot.left(), plot.bottom() + 4, 60, 16),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            f"Ep {min_x}",
        )
        painter.drawText(
            QtCore.QRect(plot.right() - 60, plot.bottom() + 4, 60, 16),
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
            f"Ep {max(all_x)}",
        )

        # Draw curves
        for _name, color, pts in series:
            mapped: list[QtCore.QPointF] = []
            for x_val, y_val in pts:
                nx = (x_val - min_x) / float(max_x - min_x)
                ny = (y_val - min_y) / float(max_y - min_y)
                px = plot.left() + nx * plot.width()
                py = plot.bottom() - max(0.0, min(1.0, ny)) * plot.height()
                mapped.append(QtCore.QPointF(px, py))

            pen = QtGui.QPen(color, 2.0)
            painter.setPen(pen)
            if len(mapped) >= 2:
                poly = QtGui.QPolygonF(mapped)
                painter.drawPolyline(poly)
            painter.setBrush(color)
            for pt in mapped:
                painter.drawEllipse(pt, 3.0, 3.0)


class ColabAuthCodeDialog(QtWidgets.QDialog):
    """Friendly 3-step dialog for pasting Google's one-time sign-in code."""

    def __init__(
        self,
        auth_url: str = "",
        *,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._auth_url = str(auth_url or "").strip()
        self.setWindowTitle(self.tr("Finish Signing In with Google"))
        self.setMinimumWidth(520)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)

        heading = QtWidgets.QLabel(self.tr("Complete Your Personal Gmail Sign-In"))
        h_font = heading.font()
        h_font.setPointSize(max(11, h_font.pointSize() + 2))
        h_font.setBold(True)
        heading.setFont(h_font)
        layout.addWidget(heading)

        steps = QtWidgets.QLabel(
            self.tr(
                "1. Sign in with your personal Gmail account in the browser tab that just opened.\n"
                "2. Approve Google Colab & Drive access, then copy the authorization code shown by Google.\n"
                "3. Paste the code below and click Finish Sign-In."
            )
        )
        steps.setWordWrap(True)
        layout.addWidget(steps)

        if self._auth_url:
            link_row = QtWidgets.QHBoxLayout()
            self.open_browser_btn = QtWidgets.QPushButton(
                self.tr("Open Sign-In Page Again")
            )
            self.open_browser_btn.clicked.connect(
                lambda: webbrowser.open(self._auth_url)
            )
            self.copy_link_btn = QtWidgets.QPushButton(self.tr("Copy Sign-In Link"))
            self.copy_link_btn.clicked.connect(self._on_copy_link)
            link_row.addWidget(self.open_browser_btn)
            link_row.addWidget(self.copy_link_btn)
            link_row.addStretch()
            layout.addLayout(link_row)

        input_row = QtWidgets.QHBoxLayout()
        self.code_edit = QtWidgets.QLineEdit()
        self.code_edit.setPlaceholderText(
            self.tr("Paste authorization code here (e.g. 4/0A…)")
        )
        self.code_edit.textChanged.connect(self._on_code_changed)
        self.paste_btn = QtWidgets.QPushButton(self.tr("Paste from Clipboard"))
        self.paste_btn.clicked.connect(self._on_paste_clipboard)
        input_row.addWidget(self.code_edit, 1)
        input_row.addWidget(self.paste_btn)
        layout.addLayout(input_row)

        note = QtWidgets.QLabel(
            self.tr(
                "Tip: Each sign-in link works once — always copy the code from the newest browser tab."
            )
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #6b7280;")
        layout.addWidget(note)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        self._ok_btn = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        if self._ok_btn is not None:
            self._ok_btn.setText(self.tr("Finish Sign-In"))
            self._ok_btn.setEnabled(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.code_edit.setFocus()

    def _on_copy_link(self) -> None:
        if self._auth_url:
            QtWidgets.QApplication.clipboard().setText(self._auth_url)

    def _on_paste_clipboard(self) -> None:
        clip = QtWidgets.QApplication.clipboard().text()
        if clip:
            self.code_edit.setText(sanitize_oauth_authorization_code(clip))

    def _on_code_changed(self, text: str) -> None:
        if self._ok_btn is not None:
            self._ok_btn.setEnabled(bool(sanitize_oauth_authorization_code(text)))

    def authorization_code(self) -> str:
        return sanitize_oauth_authorization_code(self.code_edit.text())


class ColabSignInDialog(QtWidgets.QDialog):
    """Guided Google Colab sign-in prompt shown when credentials are missing or expired."""

    def __init__(
        self,
        *,
        reason: str,
        auth_status: dict[str, Any],
        allow_notebook_fallback: bool = True,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Sign In to Your Google Colab Account"))
        self.setMinimumWidth(600)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)

        title = QtWidgets.QLabel(self.tr("Sign In with Your Personal Gmail Account"))
        font = title.font()
        font.setPointSize(max(11, font.pointSize() + 2))
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)

        intro = QtWidgets.QLabel(
            self.tr(
                "Connect your personal Gmail account (Colab Free, Pro, or Pro+) to run "
                "GPU training/inference and save results to Google Drive — no Google Cloud account needed."
            )
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        if str(reason or "").strip():
            reason_label = QtWidgets.QLabel(str(reason).strip())
            reason_label.setWordWrap(True)
            reason_label.setStyleSheet("color: #6b7280;")
            layout.addWidget(reason_label)

        cli_installed = bool((auth_status.get("colab_cli") or {}).get("installed"))
        has_oauth_client = bool(
            (auth_status.get("oauth_colab") or {}).get("has_credentials_file")
        )
        has_gcloud = bool((auth_status.get("adc") or {}).get("gcloud_installed"))

        options_group = QtWidgets.QGroupBox(self.tr("Recommended"))
        opt_layout = QtWidgets.QVBoxLayout(options_group)
        self._button_group = QtWidgets.QButtonGroup(self)
        self._radios: list[tuple[str, QtWidgets.QRadioButton]] = []

        def _add_option(
            target_layout: QtWidgets.QVBoxLayout,
            key: str,
            text: str,
            checked: bool = False,
        ) -> None:
            rb = QtWidgets.QRadioButton(text)
            rb.setChecked(checked)
            self._button_group.addButton(rb)
            self._radios.append((key, rb))
            target_layout.addWidget(rb)

        personal_hint = (
            self.tr("Sign in with my personal Gmail (Colab + Drive — no Google Cloud)")
            if cli_installed
            else self.tr(
                "Sign in with my personal Gmail (auto-setup — no Google Cloud)"
            )
        )
        _add_option(opt_layout, "personal", personal_hint, checked=True)

        if allow_notebook_fallback:
            _add_option(
                opt_layout,
                "notebook",
                self.tr(
                    "Continue without signing in — save a Colab notebook (.ipynb) to open manually"
                ),
            )

        layout.addWidget(options_group)

        # Keep optional/advanced auth methods tucked away so first-time users see a clean choice
        self.advanced_toggle = QtWidgets.QToolButton()
        self.advanced_toggle.setText(
            self.tr("More sign-in options (Local Drive OAuth / Google Cloud)")
        )
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setChecked(False)
        self.advanced_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.advanced_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        layout.addWidget(self.advanced_toggle)

        self.advanced_group = QtWidgets.QGroupBox()
        self.advanced_group.setVisible(False)
        adv_layout = QtWidgets.QVBoxLayout(self.advanced_group)

        _add_option(
            adv_layout,
            "drive",
            self.tr(
                "Local Google Drive API sync only (requires Desktop OAuth client JSON)"
            )
            if not has_oauth_client
            else self.tr("Sign in for local Google Drive API sync (OAuth JSON ready)"),
        )

        oauth_label = (
            self.tr(
                "Shared Annolid Google OAuth2 — Local Drive + Colab REST API (OAuth JSON ready)"
            )
            if has_oauth_client
            else self.tr(
                "Shared Annolid Google OAuth2 — Local Drive + Colab REST API (requires OAuth JSON)"
            )
        )
        _add_option(adv_layout, "oauth2", oauth_label)

        adc_label = (
            self.tr("Google Cloud ADC [Optional / Advanced] (`gcloud` detected)")
            if has_gcloud
            else self.tr(
                "Google Cloud ADC [Optional / Advanced] (requires `gcloud` CLI)"
            )
        )
        _add_option(adv_layout, "adc", adc_label)

        self.advanced_toggle.toggled.connect(self._on_toggle_advanced)
        layout.addWidget(self.advanced_group)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        ok_btn = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        if ok_btn is not None:
            ok_btn.setText(self.tr("Sign In && Continue"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_toggle_advanced(self, checked: bool) -> None:
        self.advanced_group.setVisible(bool(checked))
        self.advanced_toggle.setArrowType(
            QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow
        )

    def selected_action(self) -> str:
        for key, rb in self._radios:
            if rb.isChecked():
                return key
        return "personal"


class _ColabTaskWorker(QtCore.QObject):
    """Background worker executing blocking Colab auth/runtime/job calls off the UI thread."""

    log_emitted = QtCore.Signal(str)
    progress_emitted = QtCore.Signal(int, str)
    auth_code_requested = QtCore.Signal(str, object, object)
    finished_ok = QtCore.Signal(str, object)
    finished_auth_required = QtCore.Signal(str, str)
    finished_error = QtCore.Signal(str, str)

    def __init__(
        self,
        task_name: str,
        fn: Callable[..., Any],
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__()
        self._task_name = task_name
        self._fn = fn
        self._cancel_event = cancel_event or threading.Event()

    def _request_auth_code(self, auth_url: str) -> Optional[str]:
        done = threading.Event()
        holder: dict[str, Optional[str]] = {"code": None}
        self.auth_code_requested.emit(str(auth_url or ""), holder, done)
        done.wait(timeout=300)
        return holder.get("code")

    @QtCore.Slot()
    def run(self) -> None:
        emitted = False
        try:
            result = self._fn(
                log_callback=self.log_emitted.emit,
                progress_callback=self.progress_emitted.emit,
                cancel_event=self._cancel_event,
                auth_code_callback=self._request_auth_code,
            )
        except ColabAuthRequiredError as exc:
            emitted = True
            self.finished_auth_required.emit(self._task_name, str(exc))
        except Exception as exc:
            emitted = True
            self.finished_error.emit(self._task_name, str(exc))
        else:
            emitted = True
            self.finished_ok.emit(self._task_name, result)
        finally:
            if not emitted:
                self.finished_error.emit(
                    self._task_name, "Colab task terminated unexpectedly."
                )


__all__ = [
    "ColabAuthCodeDialog",
    "ColabSignInDialog",
    "_ColabMetricsChartWidget",
    "_ColabTaskWorker",
    "_format_duration",
    "build_metrics_chart_series",
    "collect_monitor_plot_paths",
    "find_best_checkpoint",
    "format_account_banner_fields",
    "format_friendly_colab_error",
    "resolve_backend_for_sign_in_method",
    "resolve_colab_open_target",
]
