"""Reusable Qt widgets, background worker, and pure helpers for Google Colab Studio."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from qtpy import QtCore, QtGui, QtWidgets

from annolid.colab import ColabAuthRequiredError, ColabMetricPoint

_PREFERRED_PLOT_FILENAMES: tuple[str, ...] = (
    "results.png",
    "confusion_matrix_normalized.png",
    "confusion_matrix.png",
    "BoxPR_curve.png",
    "MaskPR_curve.png",
    "val_batch0_pred.jpg",
    "train_batch0.jpg",
)


def _format_duration(seconds: float) -> str:
    """Format elapsed seconds as ``HH:MM:SS``."""
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def build_metrics_chart_series(
    points: Sequence[ColabMetricPoint],
) -> tuple[
    list[tuple[str, tuple[int, int, int], list[tuple[int, float]]]],
    list[tuple[str, tuple[int, int, int], list[tuple[int, float]]]],
]:
    """Extract loss and mAP50 plotting series from Colab metric points."""
    loss_series: list[tuple[str, tuple[int, int, int], list[tuple[int, float]]]] = []
    train_pts = [
        (p.step, float(p.train_loss)) for p in points if p.train_loss is not None
    ]
    val_pts = [(p.step, float(p.val_loss)) for p in points if p.val_loss is not None]
    if train_pts:
        loss_series.append(("Train Loss", (37, 99, 235), train_pts))
    if val_pts:
        loss_series.append(("Val Loss", (234, 88, 12), val_pts))

    metric_series: list[tuple[str, tuple[int, int, int], list[tuple[int, float]]]] = []
    box_pts = [(p.step, float(p.map50)) for p in points if p.map50 is not None]
    mask_pts = [
        (p.step, float(p.mask_map50)) for p in points if p.mask_map50 is not None
    ]
    if box_pts:
        metric_series.append(("Box mAP50", (22, 163, 74), box_pts))
    if mask_pts:
        metric_series.append(("Mask mAP50", (13, 148, 136), mask_pts))

    return loss_series, metric_series


def collect_monitor_plot_paths(output_dir: Path) -> list[Path]:
    """Discover and rank generated training plot images under ``output_dir``."""
    if not output_dir.is_dir():
        return []
    imgs = [
        p
        for p in output_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    imgs.sort(
        key=lambda p: (
            _PREFERRED_PLOT_FILENAMES.index(p.name)
            if p.name in _PREFERRED_PLOT_FILENAMES
            else len(_PREFERRED_PLOT_FILENAMES),
            p.name,
        )
    )
    return imgs


def find_best_checkpoint(downloaded_files: Sequence[str]) -> Optional[str]:
    """Return the highest-priority trained checkpoint path from downloaded files."""
    candidates = [Path(p) for p in list(downloaded_files or ()) if str(p).strip()]
    preferred_names = ("best.pt", "model_final.pth", "best.pth", "last.pt")
    for target_name in preferred_names:
        for cand in candidates:
            if cand.name.lower() == target_name:
                return str(cand)
    for cand in candidates:
        if cand.suffix.lower() in {".pt", ".pth", ".ckpt", ".onnx"}:
            return str(cand)
    return None


def resolve_backend_for_sign_in_method(choice: str, *, has_colab_cli: bool) -> str:
    """Map a Colab sign-in dialog choice to the target execution backend."""
    return {
        "personal": "cli",
        "colab-cli": "cli",
        "oauth2": "api",
        "adc": "cli" if has_colab_cli else "api",
        "drive": "notebook",
    }.get(str(choice or "").strip().lower(), "auto")


def format_account_banner_fields(info: dict[str, Any]) -> dict[str, str]:
    """Normalize account-info payload into banner/tab display strings."""
    data = dict(info or {})
    signed_in = bool(data.get("signed_in"))
    email = str(data.get("email") or "").strip()
    provider = str(data.get("provider") or "").strip()
    balance = str(data.get("compute_balance") or "").strip()
    rate = str(data.get("usage_rate") or "").strip()
    expires = str(data.get("expires_in") or "").strip()
    active = data.get("active_assignments")

    if signed_in:
        who = email or "Connected Google Account"
        usage_bits = [b for b in (balance, rate) if b]
        if active is not None:
            usage_bits.append(f"{active} active")
        return {
            "signed_in": "1",
            "dot_style": "color: #16a34a;",
            "who": who,
            "usage": " · ".join(usage_bits) if usage_bits else (provider or ""),
            "provider": provider or "—",
            "balance": " · ".join(b for b in (balance, rate) if b) or "—",
            "expiry": f"Expires in {expires}" if expires else "Active",
        }
    return {
        "signed_in": "",
        "dot_style": "color: #d97706;",
        "who": "",
        "usage": "",
        "provider": provider or "—",
        "balance": "—",
        "expiry": "—",
    }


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
            title="Validation mAP50",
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
        self.setMinimumWidth(560)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)

        title = QtWidgets.QLabel(self.tr("Sign In to Google Colab"))
        font = title.font()
        font.setPointSize(max(11, font.pointSize() + 2))
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)

        reason_label = QtWidgets.QLabel(str(reason or ""))
        reason_label.setWordWrap(True)
        layout.addWidget(reason_label)

        cli_installed = bool((auth_status.get("colab_cli") or {}).get("installed"))
        has_oauth_client = bool(
            (auth_status.get("oauth_colab") or {}).get("has_credentials_file")
        )
        has_gcloud = bool((auth_status.get("adc") or {}).get("gcloud_installed"))

        options_group = QtWidgets.QGroupBox(self.tr("Choose how to sign in"))
        opt_layout = QtWidgets.QVBoxLayout(options_group)
        self._button_group = QtWidgets.QButtonGroup(self)
        self._radios: list[tuple[str, QtWidgets.QRadioButton]] = []

        def _add_option(key: str, text: str, checked: bool = False) -> None:
            rb = QtWidgets.QRadioButton(text)
            rb.setChecked(checked)
            self._button_group.addButton(rb)
            self._radios.append((key, rb))
            opt_layout.addWidget(rb)

        personal_hint = (
            self.tr(
                "Sign in with my personal Google Colab account — automatic browser sign-in (Recommended)"
            )
            if has_gcloud
            else (
                self.tr(
                    "Sign in with my personal Google Colab account — opens browser sign-in (Recommended)"
                )
                if cli_installed
                else self.tr(
                    "Sign in with my personal Google Colab account — installs official Colab CLI automatically, no GCP setup needed (Recommended)"
                )
            )
        )
        _add_option("personal", personal_hint, checked=True)

        cli_label = (
            self.tr(
                "Colab CLI OAuth2 (`colab --auth=oauth2` — browser + paste authorization code)"
            )
            if cli_installed
            else self.tr(
                "Install & sign in via Colab CLI OAuth2 (personal Google account, no `gcloud` required)"
            )
        )
        _add_option("colab-cli", cli_label)

        adc_label = (
            self.tr(
                "Google Cloud ADC (`gcloud` detected — automatic localhost browser sign-in)"
            )
            if has_gcloud
            else self.tr("Google Cloud ADC (requires `gcloud` CLI)")
        )
        _add_option("adc", adc_label)

        oauth_label = (
            self.tr(
                "Shared Annolid Google OAuth2 (Colab REST API + Drive — OAuth client JSON detected)"
            )
            if has_oauth_client
            else self.tr(
                "Shared Annolid Google OAuth2 (Colab REST API + Drive — requires OAuth client JSON)"
            )
        )
        _add_option("oauth2", oauth_label)

        _add_option(
            "drive",
            self.tr("Google Drive OAuth only (for Drive-synced notebooks)"),
        )

        if allow_notebook_fallback:
            _add_option(
                "notebook",
                self.tr(
                    "Continue without signing in — generate a Colab .ipynb notebook instead"
                ),
            )

        layout.addWidget(options_group)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        ok_btn = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        if ok_btn is not None:
            ok_btn.setText(self.tr("Sign In && Continue"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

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
    "ColabSignInDialog",
    "_ColabMetricsChartWidget",
    "_ColabTaskWorker",
    "_format_duration",
    "build_metrics_chart_series",
    "collect_monitor_plot_paths",
    "find_best_checkpoint",
    "format_account_banner_fields",
    "resolve_backend_for_sign_in_method",
]
