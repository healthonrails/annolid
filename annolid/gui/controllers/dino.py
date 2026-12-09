from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.dino_patch_service import (
    DinoPatchRequest,
    DinoPatchSimilarityService,
    DinoPCAMapService,
    DinoPCARequest,
)
from annolid.features.dino_models import resolve_dino_model_id
from annolid.gui.models_registry import PATCH_SIMILARITY_DEFAULT_MODEL
from annolid.gui.widgets.dino_training_ui_shared import (
    configure_dino_model_combo,
    selected_dino_model_identifier,
)
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from annolid.gui.app import AnnolidWindow


class DinoController(QtCore.QObject):
    """Encapsulate patch similarity and PCA map tooling built on DINO embeddings."""

    def __init__(self, window: "AnnolidWindow") -> None:
        parent_obj = window if isinstance(window, QtCore.QObject) else None
        super().__init__(parent_obj)
        self._window = window

        self.patch_similarity_service = DinoPatchSimilarityService(parent_obj)
        self.patch_similarity_service.started.connect(self._on_patch_similarity_started)
        self.patch_similarity_service.finished.connect(
            self._on_patch_similarity_finished
        )
        self.patch_similarity_service.error.connect(self._on_patch_similarity_error)

        self.pca_map_service = DinoPCAMapService(parent_obj)
        self.pca_map_service.started.connect(self._on_pca_map_started)
        self.pca_map_service.finished.connect(self._on_pca_map_finished)
        self.pca_map_service.error.connect(self._on_pca_map_error)

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _parent_widget(self) -> Optional[QtWidgets.QWidget]:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def close(self) -> None:
        """Retire active background DINO patch-similarity and PCA worker threads."""
        for svc_attr in ("patch_similarity_service", "pca_map_service"):
            svc = getattr(self, svc_attr, None)
            close_fn = getattr(svc, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed closing %s during DinoController shutdown: %s",
                        svc_attr,
                        exc,
                    )

    # ------------------------------------------------------------------ #
    # Initialization helpers
    # ------------------------------------------------------------------ #
    def initialize(self) -> None:
        window = self._window
        initialize_defaults = getattr(window, "_initialize_dino_defaults", None)
        if callable(initialize_defaults):
            initialize_defaults()
            return
        settings = window.settings

        window.patch_similarity_model = resolve_dino_model_id(
            settings.value("patch_similarity/model", PATCH_SIMILARITY_DEFAULT_MODEL)
        )
        window.patch_similarity_alpha = float(
            settings.value("patch_similarity/alpha", 0.55)
        )
        window.patch_similarity_alpha = min(
            max(window.patch_similarity_alpha, 0.05), 1.0
        )

        window.pca_map_model = resolve_dino_model_id(
            settings.value(
                "pca_map/model",
                window.patch_similarity_model or PATCH_SIMILARITY_DEFAULT_MODEL,
            )
        )
        window.pca_map_alpha = float(settings.value("pca_map/alpha", 0.65))
        window.pca_map_alpha = min(max(window.pca_map_alpha, 0.05), 1.0)
        window.pca_map_clusters = int(settings.value("pca_map/clusters", 0))
        if window.pca_map_clusters < 0:
            window.pca_map_clusters = 0

    # ------------------------------------------------------------------ #
    # Patch similarity public API
    # ------------------------------------------------------------------ #
    def toggle_patch_similarity(self, checked: Optional[bool] = None) -> None:
        window = self._window
        state = (
            bool(checked)
            if isinstance(checked, bool)
            else window.patch_similarity_action.isChecked()
        )
        if not state:
            self.deactivate_patch_similarity()
            return

        if window.canvas.pixmap is None or window.canvas.pixmap.isNull():
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("Patch Similarity"),
                self._tr(
                    "Load an image or video frame before starting patch similarity."
                ),
            )
            window.patch_similarity_action.setChecked(False)
            return

        if not window.patch_similarity_model:
            self.open_patch_similarity_settings()
            if not window.patch_similarity_model:
                window.patch_similarity_action.setChecked(False)
                return

        self.deactivate_pca_map()
        window.canvas.enablePatchSimilarityMode(self.request_patch_similarity)
        window.statusBar().showMessage(
            self._tr("Patch similarity active – click on the frame to query patches."),
            5000,
        )

    def deactivate_patch_similarity(self) -> None:
        window = self._window
        if hasattr(window, "patch_similarity_action"):
            window.patch_similarity_action.setChecked(False)
        if hasattr(window, "canvas") and window.canvas is not None:
            window.canvas.disablePatchSimilarityMode()
            window.canvas.setPatchSimilarityOverlay(None)

    def request_patch_similarity(self, x: int, y: int) -> None:
        window = self._window
        service = self.patch_similarity_service
        if service.is_busy():
            window.statusBar().showMessage(
                self._tr("Patch similarity is already running…"), 2000
            )
            return

        pil_image = self._grab_current_frame_image()
        if pil_image is None:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Patch Similarity"),
                self._tr("Failed to access the current frame."),
            )
            self.deactivate_patch_similarity()
            return

        window.canvas.setPatchSimilarityOverlay(None)
        request = DinoPatchRequest(
            image=pil_image,
            click_xy=(int(x), int(y)),
            model_name=window.patch_similarity_model,
            short_side=768,
            device=None,
            alpha=float(window.patch_similarity_alpha),
        )
        if not service.request(request):
            window.statusBar().showMessage(
                self._tr("Patch similarity is already running…"), 2000
            )

    def open_patch_similarity_settings(self) -> None:
        from annolid.gui.qt_compat import configure_compact_combo

        window = self._window
        dialog = QtWidgets.QDialog(self._parent_widget())
        dialog.setWindowTitle(self._tr("Patch Similarity Settings"))
        dialog.setMinimumWidth(420)
        layout = QtWidgets.QFormLayout(dialog)

        model_combo = QtWidgets.QComboBox(dialog)
        configure_dino_model_combo(
            model_combo,
            default_identifier=window.patch_similarity_model,
            editable=True,
        )
        configure_compact_combo(model_combo, min_chars=22, popup_min_width=400)

        alpha_spin = QtWidgets.QDoubleSpinBox(dialog)
        alpha_spin.setRange(0.05, 1.0)
        alpha_spin.setSingleStep(0.05)
        alpha_spin.setDecimals(2)
        alpha_spin.setValue(float(window.patch_similarity_alpha))
        alpha_spin.setToolTip(
            self._tr("Opacity of the patch similarity heatmap overlay (0.05–1.00).")
        )

        layout.addRow(self._tr("Model:"), model_combo)
        layout.addRow(self._tr("Overlay opacity:"), alpha_spin)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.RestoreDefaults
            | QtWidgets.QDialogButtonBox.Ok
            | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        reset_btn = buttons.button(QtWidgets.QDialogButtonBox.RestoreDefaults)
        if reset_btn is not None:
            reset_btn.clicked.connect(
                lambda: (
                    configure_dino_model_combo(
                        model_combo,
                        default_identifier=PATCH_SIMILARITY_DEFAULT_MODEL,
                        editable=True,
                    ),
                    alpha_spin.setValue(0.55),
                )
            )
        layout.addRow(buttons)

        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)

        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            window.patch_similarity_model = selected_dino_model_identifier(model_combo)
            window.patch_similarity_alpha = alpha_spin.value()
            window.settings.setValue(
                "patch_similarity/model", window.patch_similarity_model
            )
            window.settings.setValue(
                "patch_similarity/alpha", window.patch_similarity_alpha
            )
            window.statusBar().showMessage(
                self._tr("Patch similarity preferences updated."),
                3000,
            )

    def open_pca_map_settings(self) -> None:
        from annolid.gui.qt_compat import configure_compact_combo

        window = self._window
        dialog = QtWidgets.QDialog(self._parent_widget())
        dialog.setWindowTitle(self._tr("PCA Feature Map Settings"))
        dialog.setMinimumWidth(420)
        layout = QtWidgets.QFormLayout(dialog)

        model_combo = QtWidgets.QComboBox(dialog)
        configure_dino_model_combo(
            model_combo,
            default_identifier=window.pca_map_model,
            editable=True,
        )
        configure_compact_combo(model_combo, min_chars=22, popup_min_width=400)

        alpha_spin = QtWidgets.QDoubleSpinBox(dialog)
        alpha_spin.setRange(0.05, 1.0)
        alpha_spin.setSingleStep(0.05)
        alpha_spin.setDecimals(2)
        alpha_spin.setValue(float(window.pca_map_alpha))
        alpha_spin.setToolTip(
            self._tr("Opacity of the PCA feature map overlay (0.05–1.00).")
        )

        cluster_spin = QtWidgets.QSpinBox(dialog)
        cluster_spin.setRange(0, 32)
        cluster_spin.setSpecialValueText(self._tr("Continuous PCA (0)"))
        cluster_spin.setValue(max(0, int(getattr(window, "pca_map_clusters", 0))))
        cluster_spin.setToolTip(
            self._tr("0 = continuous RGB PCA coloring; >0 = k-means cluster count.")
        )

        layout.addRow(self._tr("Model:"), model_combo)
        layout.addRow(self._tr("Overlay opacity:"), alpha_spin)
        layout.addRow(self._tr("Cluster count:"), cluster_spin)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.RestoreDefaults
            | QtWidgets.QDialogButtonBox.Ok
            | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        reset_btn = buttons.button(QtWidgets.QDialogButtonBox.RestoreDefaults)
        if reset_btn is not None:
            reset_btn.clicked.connect(
                lambda: (
                    configure_dino_model_combo(
                        model_combo,
                        default_identifier=PATCH_SIMILARITY_DEFAULT_MODEL,
                        editable=True,
                    ),
                    alpha_spin.setValue(0.65),
                    cluster_spin.setValue(0),
                )
            )
        layout.addRow(buttons)

        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)

        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            window.pca_map_model = selected_dino_model_identifier(model_combo)
            window.pca_map_alpha = alpha_spin.value()
            window.pca_map_clusters = cluster_spin.value()
            window.settings.setValue("pca_map/model", window.pca_map_model)
            window.settings.setValue("pca_map/alpha", window.pca_map_alpha)
            window.settings.setValue("pca_map/clusters", window.pca_map_clusters)
            window.statusBar().showMessage(
                self._tr("PCA feature map preferences updated."),
                3000,
            )
            pca_action = getattr(window, "pca_map_action", None)
            if pca_action is not None and pca_action.isChecked():
                self.request_pca_map()

    # ------------------------------------------------------------------ #
    # PCA map public API
    # ------------------------------------------------------------------ #
    def toggle_pca_map(self, checked: Optional[bool] = None) -> None:
        window = self._window
        state = (
            bool(checked)
            if isinstance(checked, bool)
            else window.pca_map_action.isChecked()
        )
        if not state:
            self.deactivate_pca_map()
            return

        if window.canvas.pixmap is None or window.canvas.pixmap.isNull():
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("PCA Feature Map"),
                self._tr("Load an image or video frame before generating a PCA map."),
            )
            window.pca_map_action.setChecked(False)
            return

        if not window.pca_map_model:
            self.open_pca_map_settings()
            if not window.pca_map_model:
                window.pca_map_action.setChecked(False)
                return

        self.request_pca_map()

    def deactivate_pca_map(self) -> None:
        window = self._window
        if hasattr(window, "pca_map_action"):
            window.pca_map_action.setChecked(False)
        if hasattr(window, "canvas") and window.canvas is not None:
            window.canvas.setPCAMapOverlay(None)

    def request_pca_map(self) -> None:
        window = self._window
        service = self.pca_map_service
        if service.is_busy():
            window.statusBar().showMessage(
                self._tr("PCA map is already running…"), 2000
            )
            return

        window.canvas.setPCAMapOverlay(None)
        pil_image = self._grab_current_frame_image()
        if pil_image is None:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("PCA Feature Map"),
                self._tr("Failed to access the current frame."),
            )
            self.deactivate_pca_map()
            return

        device = None  # Let the service choose

        mask_bool = None
        selected_polygons = [
            shape
            for shape in getattr(window.canvas, "selectedShapes", [])
            if getattr(shape, "shape_type", "") == "polygon" and len(shape.points) >= 3
        ]
        if selected_polygons:
            mask_img = Image.new("L", pil_image.size, 0)
            draw = ImageDraw.Draw(mask_img)
            for polygon in selected_polygons:
                coords = [(float(pt.x()), float(pt.y())) for pt in polygon.points]
                draw.polygon(coords, fill=255)
            mask_bool = np.array(mask_img) > 0

        cluster_k = window.pca_map_clusters if window.pca_map_clusters > 1 else None
        request = DinoPCARequest(
            image=pil_image,
            model_name=window.pca_map_model,
            short_side=768,
            device=device,
            output_size="input",
            components=3,
            clip_percentile=1.0,
            alpha=float(window.pca_map_alpha),
            mask=mask_bool,
            cluster_k=cluster_k,
        )
        if not service.request(request):
            window.statusBar().showMessage(
                self._tr("PCA map is already running…"), 2000
            )

    # ------------------------------------------------------------------ #
    # Service callbacks
    # ------------------------------------------------------------------ #
    def _on_patch_similarity_started(self):
        self._window.statusBar().showMessage(self._tr("Computing patch similarity…"))

    def _on_patch_similarity_finished(self, payload: dict) -> None:
        overlay = payload.get("overlay_rgba")
        self._window.canvas.setPatchSimilarityOverlay(overlay)
        self._window.statusBar().showMessage(
            self._tr("Patch similarity ready."),
            4000,
        )

    def _on_patch_similarity_error(self, message: str) -> None:
        self._window.canvas.setPatchSimilarityOverlay(None)
        QtWidgets.QMessageBox.warning(
            self._parent_widget(),
            self._tr("Patch Similarity"),
            message,
        )
        self.deactivate_patch_similarity()

    def _on_pca_map_started(self):
        self._window.statusBar().showMessage(self._tr("Generating PCA feature map…"))

    def _on_pca_map_finished(self, payload: dict) -> None:
        overlay = payload.get("overlay_rgba")
        self._window.canvas.setPCAMapOverlay(overlay)
        self._window.statusBar().showMessage(
            self._tr("PCA feature map ready."),
            4000,
        )

    def _on_pca_map_error(self, message: str) -> None:
        self._window.canvas.setPCAMapOverlay(None)
        QtWidgets.QMessageBox.warning(
            self._parent_widget(),
            self._tr("PCA Feature Map"),
            message,
        )
        self.deactivate_pca_map()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _qimage_rgba_array(qimage: QtGui.QImage) -> Optional[np.ndarray]:
        if qimage is None or qimage.isNull():
            return None

        width = int(qimage.width())
        height = int(qimage.height())
        stride = int(qimage.bytesPerLine())
        if width <= 0 or height <= 0 or stride < width * 4:
            return None

        buffer = qimage.constBits()
        if hasattr(qimage, "sizeInBytes"):
            size_bytes = int(qimage.sizeInBytes())
        else:
            size_bytes = int(qimage.byteCount())
        try:
            if hasattr(buffer, "setsize"):
                buffer.setsize(size_bytes)
                raw_bytes = bytes(buffer)
            elif hasattr(buffer, "asstring"):
                raw_bytes = buffer.asstring(size_bytes)
            else:
                raw_bytes = bytes(buffer)
        except Exception as exc:
            logger.error("Failed to access current frame image buffer: %s", exc)
            return None

        try:
            array = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(height, stride)
            rgba = array[:, : width * 4].reshape(height, width, 4)
        except ValueError as exc:
            logger.error("Failed to reshape current frame image buffer: %s", exc)
            return None

        return np.asarray(rgba).copy()

    def _grab_current_frame_image(self):
        window = self._window
        if window.canvas.pixmap is None or window.canvas.pixmap.isNull():
            return None
        qimage = window.canvas.pixmap.toImage().convertToFormat(
            QtGui.QImage.Format_RGBA8888
        )
        array = self._qimage_rgba_array(qimage)
        if array is None:
            return None
        try:
            return Image.fromarray(array, mode="RGBA").convert("RGB")
        except Exception as exc:
            logger.error("Failed to grab current frame image: %s", exc)
            return None
