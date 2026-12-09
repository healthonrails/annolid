from __future__ import annotations

from pathlib import Path

from qtpy import QtGui

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.canvas_enrichment_controller import (
    CanvasEnrichmentController,
)
from annolid.utils.logger import logger
from annolid.utils.qt2cv import convert_qt_image_to_rgb_cv_image


def _canvas_enrichment_controller_for(window: object) -> CanvasEnrichmentController:
    return resolve_window_controller(
        window,
        mixin_cls=CanvasWorkflowMixin,
        prop_name="canvas_enrichment_controller",
        cache_attr="_canvas_enrichment_controller",
        factory=CanvasEnrichmentController,
    )


class CanvasWorkflowMixin:
    """Canvas rendering and brightness/contrast workflow mixin."""

    _FIRST_FRAME_ENRICHMENT_DELAY_MS = 150
    _SCRUB_ENRICHMENT_DELAY_MS = 60
    _COLD_STORE_DEFER_BYTES = 4 * 1024 * 1024
    _COLD_STORE_FALLBACK_DELAY_MS = 1500

    @property
    def canvas_enrichment_controller(self) -> CanvasEnrichmentController:
        return _canvas_enrichment_controller_for(self)

    def image_to_canvas(self, qimage, filename, frame_number):
        return _canvas_enrichment_controller_for(self).image_to_canvas(
            qimage, filename, frame_number
        )

    def _image_to_canvas_body(
        self,
        *,
        qimage,
        filename,
        frame_number,
        prev_shapes,
        render_started_ts: float,
    ) -> None:
        _canvas_enrichment_controller_for(self).image_to_canvas_body(
            qimage=qimage,
            filename=filename,
            frame_number=frame_number,
            prev_shapes=prev_shapes,
            render_started_ts=render_started_ts,
        )

    def _should_defer_cold_store_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
    ) -> bool:
        """Return True when frame 0 would stall on scanning a large cold NDJSON store."""
        return _canvas_enrichment_controller_for(
            self
        ).should_defer_cold_store_enrichment(
            frame_number=frame_number,
            filename=filename,
        )

    def _schedule_cold_store_enrichment_fallback(
        self,
        *,
        frame_number: int,
        filename: str,
    ) -> None:
        """Guard against orphaned cold-store deferral if no sidecar worker runs."""
        _canvas_enrichment_controller_for(self).schedule_cold_store_enrichment_fallback(
            frame_number=frame_number,
            filename=filename,
        )

    def _run_cold_store_enrichment_fallback(
        self,
        *,
        token: str,
        frame_number: int,
        filename: str,
    ) -> None:
        _canvas_enrichment_controller_for(self).run_cold_store_enrichment_fallback(
            token=token,
            frame_number=frame_number,
            filename=filename,
        )

    def _apply_pending_initial_store_enrichment(self) -> None:
        """Populate frame-0 annotations once background NDJSON indexing finishes."""
        _canvas_enrichment_controller_for(self).apply_pending_initial_store_enrichment()

    def _schedule_scrub_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
        delay_ms: int,
    ) -> None:
        _canvas_enrichment_controller_for(self).schedule_scrub_enrichment(
            frame_number=frame_number,
            filename=filename,
            qimage=qimage,
            delay_ms=delay_ms,
        )

    def _run_scheduled_scrub_enrichment(
        self,
        *,
        token: str,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
    ) -> None:
        _canvas_enrichment_controller_for(self).run_scheduled_scrub_enrichment(
            token=token,
            frame_number=frame_number,
            filename=filename,
            qimage=qimage,
        )

    def _run_fast_annotation_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
    ) -> bool:
        return _canvas_enrichment_controller_for(self).run_fast_annotation_enrichment(
            frame_number=frame_number,
            filename=filename,
        )

    def _schedule_frame_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
        delay_ms: int,
    ) -> None:
        _canvas_enrichment_controller_for(self).schedule_frame_enrichment(
            frame_number=frame_number,
            filename=filename,
            qimage=qimage,
            delay_ms=delay_ms,
        )

    def _run_scheduled_frame_enrichment(
        self,
        *,
        token: str,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
    ) -> None:
        _canvas_enrichment_controller_for(self).run_scheduled_frame_enrichment(
            token=token,
            frame_number=frame_number,
            filename=filename,
            qimage=qimage,
        )

    def _run_frame_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
    ) -> bool:
        return _canvas_enrichment_controller_for(self).run_frame_enrichment(
            frame_number=frame_number,
            filename=filename,
            qimage=qimage,
        )

    def _run_visual_overlay_enrichment(
        self,
        *,
        frame_number: int,
        qimage: QtGui.QImage,
    ) -> None:
        _canvas_enrichment_controller_for(self).run_visual_overlay_enrichment(
            frame_number=frame_number,
            qimage=qimage,
            rgb_converter=convert_qt_image_to_rgb_cv_image,
        )

    @staticmethod
    def _qimage_to_bytes(qimage: QtGui.QImage, fmt: str = "PNG"):
        """Serialize a QImage into raw bytes compatible with LabelMe utilities."""
        return CanvasEnrichmentController.qimage_to_bytes(qimage, fmt=fmt)

    @staticmethod
    def _sanitize_brightness_contrast_value(value: int | float | None) -> int:
        return CanvasEnrichmentController.sanitize_brightness_contrast_value(value)

    def _video_brightness_contrast_key(
        self, video_path: str | None = None
    ) -> str | None:
        return _canvas_enrichment_controller_for(self).video_brightness_contrast_key(
            video_path=video_path
        )

    @staticmethod
    def _video_brightness_contrast_settings_key(video_key: str) -> str:
        return CanvasEnrichmentController.video_brightness_contrast_settings_key(
            video_key
        )

    def get_video_brightness_contrast_values(
        self, video_path: str | None = None
    ) -> tuple[int, int]:
        return _canvas_enrichment_controller_for(
            self
        ).get_video_brightness_contrast_values(video_path=video_path)

    def set_video_brightness_contrast_values(
        self, brightness: int, contrast: int, video_path: str | None = None
    ) -> None:
        _canvas_enrichment_controller_for(self).set_video_brightness_contrast_values(
            brightness, contrast, video_path=video_path
        )

    def brightnessContrast(self, value):
        """Interactive brightness/contrast adjustment with live preview."""
        _canvas_enrichment_controller_for(self).brightness_contrast(value)

    def _apply_brightness_contrast_qimage(
        self, image: QtGui.QImage, brightness: int, contrast: int
    ) -> QtGui.QImage:
        """Apply brightness/contrast and return a new QImage."""
        return CanvasEnrichmentController.apply_brightness_contrast_qimage(
            image, brightness, contrast
        )

    def adjustScale(self, initial=False):
        """Safely adjust zoom while handling cases with no active pixmap."""
        if getattr(self, "_active_image_view", "canvas") == "tiled":
            if getattr(self, "large_image_view", None) is None:
                logger.debug("adjustScale skipped: tiled view is not available.")
                return False
            if getattr(self, "large_image_backend", None) is None:
                logger.debug("adjustScale skipped: tiled backend is not ready.")
                return False
            super().adjustScale(initial=initial)
            return True
        canvas_pixmap = getattr(self.canvas, "pixmap", None)
        if canvas_pixmap is None or canvas_pixmap.isNull():
            logger.debug("adjustScale skipped: canvas pixmap not ready.")
            return

        if not getattr(self, "filename", None):
            logger.debug("adjustScale skipped: no active filename.")
            return

        frame_number = getattr(self, "frame_number", None)
        filename = getattr(self, "filename", None)
        if frame_number is None or filename is None:
            logger.debug("adjustScale skipped: missing frame context.")
            return

        super().adjustScale(initial=initial)
        self.addRecentFile(self.filename)
        self.toggleActions(True)
        if self._df_deeplabcut is not None:
            self._load_deeplabcut_results(frame_number)
        return True
