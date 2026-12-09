"""Thin window mixin delegating CSV conversion workflows to CsvConversionController."""

from __future__ import annotations

from pathlib import Path

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.csv_conversion_controller import CsvConversionController


def _controller_for(host: object) -> CsvConversionController:
    return resolve_window_controller(
        host,
        mixin_cls=CsvConversionMixin,
        prop_name="csv_conversion_controller",
        cache_attr="_csv_conversion_controller",
        factory=CsvConversionController,
    )


class CsvConversionMixin:
    """Background CSV conversion workflow and worker lifecycle."""

    @property
    def csv_conversion_controller(self) -> CsvConversionController:
        return _controller_for(self)

    def convert_json_to_tracked_csv(
        self,
        *,
        include_tracked_output=True,
        force_rewrite_tracking_csv=False,
    ):
        _controller_for(self).convert_json_to_tracked_csv(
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
        _controller_for(self).start_csv_conversion(
            out_folder,
            csv_output_path,
            include_tracked_output=bool(include_tracked_output),
            force_rewrite_tracking_csv=bool(force_rewrite_tracking_csv),
        )

    def _on_csv_conversion_finished(self, result=None):
        _controller_for(self).on_csv_conversion_finished(result)

    def _connect_worker_signals(self):
        _controller_for(self).connect_worker_signals()

    def _cleanup_csv_worker(self):
        _controller_for(self).cleanup_csv_worker()

    def _stop_csv_worker(self):
        _controller_for(self).stop_csv_worker()
