"""Thin window mixin delegating label colors and timeline catalog to ColorTimelineController."""

from __future__ import annotations

from typing import Any, List

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.color_timeline_controller import (
    LABEL_COLORMAP as LABEL_COLORMAP,
    ColorTimelineController,
    _hex_to_rgb as _hex_to_rgb,
    _normalize_rgb as _normalize_rgb,
    _rgb_to_hex as _rgb_to_hex,
)


def _controller_for(host: Any) -> ColorTimelineController:
    return resolve_window_controller(
        host,
        mixin_cls=ColorTimelineMixin,
        prop_name="color_timeline_controller",
        cache_attr="_color_timeline_controller",
        factory=ColorTimelineController,
    )


class ColorTimelineMixin:
    """Label color and timeline behavior catalog helpers."""

    LABEL_COLOR_OVERRIDES_KEY = ColorTimelineController.LABEL_COLOR_OVERRIDES_KEY

    @property
    def color_timeline_controller(self) -> ColorTimelineController:
        return _controller_for(self)

    def _load_label_color_overrides_from_settings(self) -> None:
        _controller_for(self).load_label_color_overrides_from_settings()

    def _persist_label_color_overrides(self) -> None:
        _controller_for(self).persist_label_color_overrides()

    def _set_label_color_override(self, label: str, color) -> bool:
        return _controller_for(self).set_label_color_override(label, color)

    def _reset_label_color_override(self, label: str) -> bool:
        return _controller_for(self).reset_label_color_override(label)

    def _get_rgb_by_label(self, label):
        return _controller_for(self).get_rgb_by_label(label)

    def _timeline_behavior_catalog(self) -> List[str]:
        return _controller_for(self).timeline_behavior_catalog()

    def _timeline_add_behavior(self, name: str) -> None:
        _controller_for(self).timeline_add_behavior(name)

    def _update_shape_color(self, shape):
        return _controller_for(self).update_shape_color(shape)
