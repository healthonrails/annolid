"""
Settings Manager for Annolid GUI Application.

Handles configuration persistence, validation, and access to application settings.
"""

from __future__ import annotations

import base64
import json
import logging
from typing import Any, Dict, Mapping, Optional

from qtpy import QtCore

from annolid.infrastructure import atomic_write_json
from annolid.services.project_workspace import (
    prune_missing_recent_entries,
    upsert_recent_project_entries,
)

logger = logging.getLogger(__name__)


def coerce_setting_bool(value: Any, default: bool = False) -> bool:
    """Coerce QSettings values (bool, int, or string) reliably to ``bool``."""
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default)
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off", ""}:
            return False
        return bool(default)
    return bool(value)


def read_qsettings_json_dict(
    settings: Any,
    key: str,
    *,
    json_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Read a JSON-backed dictionary from QSettings with legacy dict fallback.

    Prefers ``json_key`` (or ``f"{key}_json"``) when present and valid JSON so
    nested payloads survive INI/plist/registry QSettings serialization cleanly.
    """
    if settings is None or not hasattr(settings, "value"):
        return {}
    result: Dict[str, Any] = {}
    keys_to_try = [key]
    effective_json_key = json_key if json_key is not None else f"{key}_json"
    if effective_json_key and effective_json_key != key:
        keys_to_try.append(effective_json_key)

    for candidate_key in keys_to_try:
        try:
            raw = settings.value(candidate_key, None)
        except Exception:
            continue
        if isinstance(raw, dict):
            result.update(raw)
        elif isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, dict):
                result.update(parsed)
    return result


def write_qsettings_json_dict(
    settings: Any,
    key: str,
    payload: Mapping[str, Any],
    *,
    json_key: Optional[str] = None,
) -> bool:
    """Persist a dictionary to QSettings under both legacy key and JSON mirror."""
    if settings is None or not hasattr(settings, "setValue"):
        return False
    data = dict(payload or {})
    effective_json_key = json_key if json_key is not None else f"{key}_json"
    try:
        settings.setValue(key, data)
        if effective_json_key and effective_json_key != key:
            settings.setValue(effective_json_key, json.dumps(data))
        return True
    except Exception as exc:
        logger.warning("Failed to persist JSON setting '%s': %s", key, exc)
        return False


class SettingsManager:
    """
    Centralized settings management for the Annolid application.

    Provides a clean interface for accessing and persisting application settings,
    with validation and type safety.
    """

    def __init__(
        self,
        organization: str = "Annolid",
        application: str = "Annolid",
        *,
        qt_settings: Optional[QtCore.QSettings] = None,
    ):
        """
        Initialize the settings manager.

        Args:
            organization: Organization name for QSettings
            application: Application name for QSettings
            qt_settings: Optional existing QSettings instance to wrap
        """
        self._qt_settings = (
            qt_settings
            if isinstance(qt_settings, QtCore.QSettings)
            else QtCore.QSettings(organization, application)
        )
        self._defaults: Dict[str, Any] = {
            "recentFiles": [],
            "recentProjects": "[]",
            "window/position": QtCore.QPoint(0, 0),
            "window/size": QtCore.QSize(1600, 900),
            "ui/theme": "",
            "ui/agent_mode": True,
            "ui/bot_autostart": True,
            "ui/show_embedding_search": False,
            "app/auto_save": False,
            "session/restore_last_worked_file": True,
            "pose/show_edges": True,
            "pose/show_bbox": True,
            "pose/save_bbox": True,
            "timeline/show_dock": False,
            "zones/display_on_all_frames": True,
            "large_image_cache/max_entries": 24,
            "large_image_cache/max_size_gb": 8,
        }

    @property
    def qt_settings(self) -> QtCore.QSettings:
        """Expose underlying QSettings for legacy integrations."""
        return self._qt_settings

    def get_setting(
        self, key: str, default: Any = None, value_type: Optional[type] = None
    ) -> Any:
        """
        Get a setting value with optional type conversion.

        Args:
            key: Setting key
            default: Default value if setting doesn't exist
            value_type: Expected type for the value

        Returns:
            The setting value, or default if not found
        """
        try:
            if default is None and key in self._defaults:
                default = self._defaults[key]

            if value_type is bool:
                raw = self._qt_settings.value(key, default)
                return coerce_setting_bool(raw, bool(default))
            if value_type is not None:
                return self._qt_settings.value(key, default, type=value_type)
            return self._qt_settings.value(key, default)
        except Exception as e:
            logger.warning(f"Failed to get setting '{key}': {e}")
            return default

    def set_setting(self, key: str, value: Any, *, sync: bool = True) -> bool:
        """
        Set a setting value.

        Args:
            key: Setting key
            value: Value to set
            sync: Flush to backing store immediately

        Returns:
            True if successful, False otherwise
        """
        try:
            self._qt_settings.setValue(key, value)
            if sync:
                self._qt_settings.sync()
            return True
        except Exception as e:
            logger.error(f"Failed to set setting '{key}': {e}")
            return False

    def get_json_dict(
        self,
        key: str,
        default: Optional[Mapping[str, Any]] = None,
        *,
        json_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Read a JSON-backed dictionary setting merged over ``default``."""
        merged: Dict[str, Any] = dict(default or {})
        merged.update(
            read_qsettings_json_dict(self._qt_settings, key, json_key=json_key)
        )
        return merged

    def set_json_dict(
        self,
        key: str,
        value: Mapping[str, Any],
        *,
        json_key: Optional[str] = None,
        sync: bool = True,
    ) -> bool:
        """Persist a JSON-backed dictionary setting."""
        ok = write_qsettings_json_dict(self._qt_settings, key, value, json_key=json_key)
        if ok and sync:
            try:
                self._qt_settings.sync()
            except (AttributeError, OSError, RuntimeError, TypeError):
                logger.debug(
                    "Failed to sync QSettings after updating JSON dict '%s'",
                    key,
                    exc_info=True,
                )
        return ok

    def has_setting(self, key: str) -> bool:
        """
        Check if a setting exists.

        Args:
            key: Setting key

        Returns:
            True if the setting exists
        """
        return self._qt_settings.contains(key)

    def remove_setting(self, key: str) -> bool:
        """
        Remove a setting.

        Args:
            key: Setting key

        Returns:
            True if successful, False otherwise
        """
        try:
            self._qt_settings.remove(key)
            self._qt_settings.sync()
            return True
        except Exception as e:
            logger.error(f"Failed to remove setting '{key}': {e}")
            return False

    def get_recent_files(self) -> list[str]:
        """Get the list of recent files."""
        files = self.get_setting("recentFiles", [], list)
        return [f for f in files if f] if files else []

    def add_recent_file(self, file_path: str) -> None:
        """Add a file to the recent files list."""
        if not file_path:
            return

        recent_files = self.get_recent_files()
        if file_path in recent_files:
            recent_files.remove(file_path)

        recent_files.insert(0, file_path)
        # Keep only the last 10 files
        recent_files = recent_files[:10]

        self.set_setting("recentFiles", recent_files)

    def clear_recent_files(self) -> None:
        """Clear persisted recent files list."""
        self.set_setting("recentFiles", [])

    def get_recent_projects(
        self, *, prune_missing: bool = False
    ) -> list[dict[str, str]]:
        """Return persisted recent projects as normalized dicts."""
        raw = self.get_setting("recentProjects", "[]")
        entries: list[Any] = []
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    entries = parsed
            except json.JSONDecodeError:
                entries = []
        elif isinstance(raw, list):
            entries = raw
        if prune_missing:
            cleaned = prune_missing_recent_entries(entries)
            if len(cleaned) != len(entries):
                self.set_setting("recentProjects", json.dumps(cleaned))
            return cleaned
        out: list[dict[str, str]] = []
        for item in entries:
            if isinstance(item, dict) and item.get("path"):
                out.append(
                    {
                        "name": str(item.get("name") or ""),
                        "path": str(item.get("path") or ""),
                        "last_opened": str(item.get("last_opened") or ""),
                    }
                )
            elif isinstance(item, str) and item.strip():
                out.append({"name": "", "path": item.strip(), "last_opened": ""})
        return out

    def add_recent_project(
        self, project_path: str, name: str = ""
    ) -> list[dict[str, str]]:
        """Record or bump a project in recent projects and persist it."""
        if not project_path:
            return self.get_recent_projects()
        updated = upsert_recent_project_entries(
            self.get_recent_projects(),
            project_path,
            name=name,
            max_entries=12,
        )
        self.set_setting("recentProjects", json.dumps(updated))
        return updated

    def clear_recent_projects(self) -> None:
        """Clear persisted recent projects list."""
        self.set_setting("recentProjects", "[]")

    def get_window_geometry(self) -> Dict[str, Any]:
        """Get window position and size."""
        return {
            "position": self.get_setting("window/position", QtCore.QPoint(0, 0)),
            "size": self.get_setting("window/size", QtCore.QSize(1600, 900)),
        }

    def set_window_geometry(self, position: QtCore.QPoint, size: QtCore.QSize) -> None:
        """Set window position and size."""
        self.set_setting("window/position", position)
        self.set_setting("window/size", size)

    def get_theme(self) -> str:
        """Get configured UI theme name ('' for system default)."""
        return str(self.get_setting("ui/theme", "", str) or "").strip().lower()

    def set_theme(self, theme: str) -> bool:
        """Persist UI theme selection."""
        cleaned = str(theme or "").strip().lower()
        if cleaned == "system":
            cleaned = ""
        return self.set_setting("ui/theme", cleaned)

    def get_ui_settings(self) -> Dict[str, Any]:
        """Get UI-related settings."""
        return {
            "theme": self.get_theme(),
            "agent_mode": self.get_setting("ui/agent_mode", True, bool),
            "bot_autostart": self.get_setting("ui/bot_autostart", True, bool),
            "show_embedding_search": self.get_setting(
                "ui/show_embedding_search", False, bool
            ),
        }

    def get_session_settings(self) -> Dict[str, Any]:
        """Get session and persistence behavior settings."""
        return {
            "auto_save": self.get_setting("app/auto_save", False, bool),
            "restore_last_worked_file": self.get_setting(
                "session/restore_last_worked_file", True, bool
            ),
        }

    def get_pose_settings(self) -> Dict[str, Any]:
        """Get pose-related settings."""
        return {
            "show_edges": self.get_setting("pose/show_edges", True, bool),
            "show_bbox": self.get_setting("pose/show_bbox", True, bool),
            "save_bbox": self.get_setting("pose/save_bbox", True, bool),
        }

    def get_timeline_settings(self) -> Dict[str, Any]:
        """Get timeline-related settings."""
        return {
            "show_dock": self.get_setting("timeline/show_dock", False, bool),
        }

    @staticmethod
    def _encode_setting_value(value: Any) -> Any:
        """Encode Qt geometry/binary types into lossless JSON-friendly structures."""
        if isinstance(value, QtCore.QPoint):
            return {"__qt_type__": "QPoint", "x": int(value.x()), "y": int(value.y())}
        if isinstance(value, QtCore.QSize):
            return {
                "__qt_type__": "QSize",
                "width": int(value.width()),
                "height": int(value.height()),
            }
        if isinstance(value, QtCore.QByteArray):
            raw = bytes(value.data())
            return {
                "__qt_type__": "QByteArray",
                "b64": base64.b64encode(raw).decode("ascii"),
            }
        return value

    @staticmethod
    def _decode_setting_value(value: Any) -> Any:
        """Restore tagged Qt structures produced by ``export_settings``."""
        if isinstance(value, dict):
            qt_type = value.get("__qt_type__")
            if qt_type == "QPoint" and "x" in value and "y" in value:
                return QtCore.QPoint(int(value["x"]), int(value["y"]))
            if qt_type == "QSize" and "width" in value and "height" in value:
                return QtCore.QSize(int(value["width"]), int(value["height"]))
            if qt_type == "QByteArray" and isinstance(value.get("b64"), str):
                raw = base64.b64decode(value["b64"].encode("ascii"))
                return QtCore.QByteArray(raw)
        return value

    def export_settings(self, file_path: str) -> bool:
        """
        Export settings to a JSON file.

        Args:
            file_path: Path to export settings to

        Returns:
            True if successful, False otherwise
        """
        try:
            settings_dict = {}
            for key in self._qt_settings.allKeys():
                settings_dict[key] = self._encode_setting_value(
                    self._qt_settings.value(key)
                )

            atomic_write_json(
                file_path,
                settings_dict,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

            return True
        except Exception as e:
            logger.error(f"Failed to export settings to '{file_path}': {e}")
            return False

    def import_settings(self, file_path: str) -> bool:
        """
        Import settings from a JSON file.

        Args:
            file_path: Path to import settings from

        Returns:
            True if successful, False otherwise
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                settings_dict = json.load(f)

            if not isinstance(settings_dict, dict):
                raise ValueError(
                    f"Expected JSON object in '{file_path}', got {type(settings_dict).__name__}"
                )

            for key, value in settings_dict.items():
                self._qt_settings.setValue(str(key), self._decode_setting_value(value))
            self._qt_settings.sync()

            return True
        except Exception as e:
            logger.error(f"Failed to import settings from '{file_path}': {e}")
            return False

    def reset_to_defaults(self) -> None:
        """Reset all settings to their default values."""
        try:
            # Clear all settings
            self._qt_settings.clear()

            # Set defaults in a single batch and sync once.
            for key, value in self._defaults.items():
                self._qt_settings.setValue(key, value)

            self._qt_settings.sync()
        except Exception as e:
            logger.error(f"Failed to reset settings to defaults: {e}")
