"""Controller for label color persistence, resolution, and timeline behavior catalog."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, List, Optional, Tuple

import imgviz
from qtpy import QtGui

from annolid.core.behavior.catalog import behavior_catalog_entries

logger = logging.getLogger(__name__)

__all__ = [
    "ColorTimelineController",
    "LABEL_COLORMAP",
    "_hex_to_rgb",
    "_normalize_rgb",
    "_rgb_to_hex",
]

try:
    LABEL_COLORMAP = imgviz.label_colormap(value=200)
except TypeError:
    LABEL_COLORMAP = imgviz.label_colormap()


def _hex_to_rgb(color: str) -> Optional[Tuple[int, int, int]]:
    color = color.strip()
    if not color.startswith("#"):
        return None
    hex_value = color[1:]
    if len(hex_value) == 6:
        try:
            r = int(hex_value[0:2], 16)
            g = int(hex_value[2:4], 16)
            b = int(hex_value[4:6], 16)
            return (r, g, b)
        except ValueError:
            return None
    return None


def _normalize_rgb(value: Any) -> Optional[Tuple[int, int, int]]:
    if isinstance(value, QtGui.QColor):
        if value.isValid():
            return (int(value.red()), int(value.green()), int(value.blue()))
        return None
    if isinstance(value, str):
        return _hex_to_rgb(value)
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            rgb = tuple(max(0, min(255, int(v))) for v in value[:3])
        except (TypeError, ValueError):
            return None
        return rgb
    return None


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    r, g, b = _normalize_rgb(rgb) or (0, 255, 0)
    return f"#{r:02x}{g:02x}{b:02x}"


class ColorTimelineController:
    """Coordinate label color overrides, shape coloring, and timeline behavior catalog."""

    LABEL_COLOR_OVERRIDES_KEY = "labels/color_overrides_json"

    def __init__(self, window: Any) -> None:
        self._window = window

    def _overrides_key(self) -> str:
        return str(
            getattr(
                self._window,
                "LABEL_COLOR_OVERRIDES_KEY",
                self.LABEL_COLOR_OVERRIDES_KEY,
            )
        )

    def _config_dict(self) -> dict[str, Any]:
        config = getattr(self._window, "_config", None)
        if not isinstance(config, dict):
            config = {}
            self._window._config = config
        return config

    def load_label_color_overrides_from_settings(self) -> None:
        settings = getattr(self._window, "settings", None)
        if settings is None:
            return
        raw = ""
        try:
            raw = settings.value(self._overrides_key(), "", type=str) or ""
        except Exception:
            raw = ""
        overrides = {}
        if raw:
            try:
                payload = json.loads(raw)
            except (TypeError, ValueError):
                payload = {}
            if isinstance(payload, dict):
                for label, color in payload.items():
                    rgb = _normalize_rgb(color)
                    if str(label or "").strip() and rgb is not None:
                        overrides[str(label)] = rgb
        config = self._config_dict()
        config.setdefault("label_color_overrides", {})
        config["label_color_overrides"] = overrides

    def persist_label_color_overrides(self) -> None:
        settings = getattr(self._window, "settings", None)
        if settings is None:
            return
        config = self._config_dict()
        overrides = dict(config.get("label_color_overrides") or {})
        payload = {
            str(label): _rgb_to_hex(rgb)
            for label, rgb in sorted(
                overrides.items(), key=lambda item: item[0].lower()
            )
            if str(label or "").strip() and _normalize_rgb(rgb) is not None
        }
        try:
            settings.setValue(self._overrides_key(), json.dumps(payload))
            settings.sync()
        except (RuntimeError, OSError, TypeError, ValueError, AttributeError):
            logger.debug("Failed persisting label color overrides", exc_info=True)

    def set_label_color_override(self, label: str, color: Any) -> bool:
        label = str(label or "").strip()
        rgb = _normalize_rgb(color)
        if not label or rgb is None:
            return False
        config = self._config_dict()
        overrides = dict(config.get("label_color_overrides") or {})
        overrides[label] = rgb
        config["label_color_overrides"] = overrides
        persist = getattr(
            self._window,
            "_persist_label_color_overrides",
            self.persist_label_color_overrides,
        )
        persist()
        return True

    def reset_label_color_override(self, label: str) -> bool:
        label = str(label or "").strip()
        if not label:
            return False
        config = self._config_dict()
        overrides = dict(config.get("label_color_overrides") or {})
        if label not in overrides:
            return False
        overrides.pop(label, None)
        config["label_color_overrides"] = overrides
        persist = getattr(
            self._window,
            "_persist_label_color_overrides",
            self.persist_label_color_overrides,
        )
        persist()
        return True

    def get_rgb_by_label(self, label: Any) -> Tuple[int, int, int]:
        label = str(label or "").strip()
        config = self._config_dict()
        overrides = config.get("label_color_overrides") or {}
        rgb = _normalize_rgb(overrides.get(label))
        if rgb is not None:
            return rgb

        schema = getattr(self._window, "project_schema", None)
        if schema is not None:
            behavior = schema.behavior_map().get(label)
            if behavior is None:
                behavior = next(
                    (
                        beh
                        for beh in schema.behaviors
                        if beh.name.lower() == label.lower()
                    ),
                    None,
                )
            if behavior is not None and behavior.category_id:
                category = schema.category_map().get(behavior.category_id)
                if category and category.color:
                    rgb = _hex_to_rgb(category.color)
                    if rgb is not None:
                        return rgb

        if config.get("shape_color") == "auto":
            normalized_label = label.lower()
            hash_digest = hashlib.md5(
                normalized_label.encode("utf-8"), usedforsecurity=False
            ).hexdigest()
            hash_int = int(hash_digest, 16)
            shift_offset = config.get("shift_auto_shape_color", 0)
            index = (hash_int + shift_offset) % len(LABEL_COLORMAP)
            return (
                int(LABEL_COLORMAP[index][0]),
                int(LABEL_COLORMAP[index][1]),
                int(LABEL_COLORMAP[index][2]),
            )
        elif (
            config.get("shape_color") == "manual"
            and config.get("label_colors")
            and label in config["label_colors"]
        ):
            rgb = _normalize_rgb(config["label_colors"][label])
            if rgb is not None:
                return rgb
        elif config.get("default_shape_color"):
            rgb = _normalize_rgb(config["default_shape_color"])
            if rgb is not None:
                return rgb
        return (0, 255, 0)

    def timeline_behavior_catalog(self) -> List[str]:
        win = self._window
        behaviors: set[str] = set()
        schema = getattr(win, "project_schema", None)
        if schema is not None:
            try:
                entries = behavior_catalog_entries(schema)
                behaviors.update(
                    item["code"]
                    for item in entries
                    if str(item.get("code") or "").strip()
                )
                behaviors.update(
                    item["name"]
                    for item in entries
                    if str(item.get("name") or "").strip()
                )
            except (TypeError, ValueError, KeyError, AttributeError):
                logger.debug(
                    "Failed reading behavior catalog entries from project_schema",
                    exc_info=True,
                )
        try:
            behaviors.update(getattr(win, "pinned_flags", {}).keys())
        except (TypeError, AttributeError):
            logger.debug(
                "Failed reading pinned_flags keys for timeline catalog", exc_info=True
            )
        try:
            flag_widget = getattr(win, "flag_widget", None)
            if flag_widget is not None:
                if hasattr(flag_widget, "behavior_names"):
                    behaviors.update(flag_widget.behavior_names())
                else:
                    behaviors.update(flag_widget._get_existing_flag_names().keys())
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed reading behavior names from flag_widget", exc_info=True
            )
        behavior_controller = getattr(win, "behavior_controller", None)
        if behavior_controller is not None:
            try:
                behaviors.update(behavior_controller.behavior_names or set())
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed reading behavior_names from behavior_controller",
                    exc_info=True,
                )
        return sorted({b for b in behaviors if b})

    def timeline_add_behavior(self, name: str) -> None:
        win = self._window
        name = str(name).strip()
        if not name:
            return
        creator = getattr(win, "create_behavior_catalog_item", None)
        if callable(creator):
            try:
                creator(code=name, name=name, save=True)
            except (
                RuntimeError,
                OSError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
            ):
                logger.debug(
                    "Failed adding behavior %r to behavior catalog",
                    name,
                    exc_info=True,
                )
        current_flags = dict(getattr(win, "pinned_flags", {}) or {})
        if name not in current_flags:
            current_flags[name] = False
        try:
            win.loadFlags(current_flags)
        except Exception:
            try:
                win.pinned_flags = current_flags
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed setting pinned_flags fallback for behavior %r",
                    name,
                    exc_info=True,
                )
        timeline_panel = getattr(win, "timeline_panel", None)
        if timeline_panel is not None:
            try:
                timeline_panel.refresh_behavior_catalog()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed refreshing timeline_panel behavior catalog", exc_info=True
                )

    def update_shape_color(self, shape: Any) -> Tuple[int, int, int]:
        get_rgb = getattr(self._window, "_get_rgb_by_label", self.get_rgb_by_label)
        r, g, b = get_rgb(shape.label)
        shape.line_color = QtGui.QColor(r, g, b)
        if not shape.visible:
            shape.vertex_fill_color = QtGui.QColor(r, g, b, 0)
        else:
            shape.vertex_fill_color = QtGui.QColor(r, g, b)
        shape.hvertex_fill_color = QtGui.QColor(255, 255, 255)
        shape.fill_color = QtGui.QColor(r, g, b, 128)
        shape.select_line_color = QtGui.QColor(255, 255, 255)
        shape.select_fill_color = QtGui.QColor(r, g, b, 155)
        return r, g, b
