"""Thin window mixin delegating CSV conversion workflows to CsvConversionController."""

from __future__ import annotations

from pathlib import Path

from annolid.gui.controllers.csv_conversion_controller import CsvConversionController


class CsvConversionMixin:
    """Background CSV conversion workflow and worker lifecycle."""

    @property
    def csv_conversion_controller(self) -> CsvConversionController:
        controller = getattr(self, "_csv_conversion_controller", None)
        if controller is None:
            controller = CsvConversionController(self)
            self._csv_conversion_controller = controller
        return controller

    def convert_json_to_tracked_csv(
        self,
        *,
        include_tracked_output=True,
        force_rewrite_tracking_csv=False,
    ):
        self.csv_conversion_controller.convert_json_to_tracked_csv(
            include_tracked_output=bool(include_tracked_output),
            force_rewrite_tracking_csv=bool(force_rewrite_tracking_csv),
        )

    def _start_csv_conversion(
        self,
        out_folder: Path,
        csv_output_path: Path,
        *,
        include_tracked_output=True,
        force_rewrite_tracking_csv=False,
    ):
        self.csv_conversion_controller.start_csv_conversion(
            out_folder,
            csv_output_path,
            include_tracked_output=bool(include_tracked_output),
            force_rewrite_tracking_csv=bool(force_rewrite_tracking_csv),
        )

    def _on_csv_conversion_finished(self, result=None):
        self.csv_conversion_controller.on_csv_conversion_finished(result)

    def _connect_worker_signals(self):
        self.csv_conversion_controller.connect_worker_signals()

    def _cleanup_csv_worker(self):
        self.csv_conversion_controller.cleanup_csv_worker()

    def _stop_csv_worker(self):
        self.csv_conversion_controller.stop_csv_worker()
