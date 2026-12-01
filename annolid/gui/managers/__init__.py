"""
Managers package for Annolid GUI.

This package contains infrastructure managers for cross-cutting concerns.
"""

from .settings_manager import (
    SettingsManager,
    coerce_setting_bool,
    read_qsettings_json_dict,
    write_qsettings_json_dict,
)

__all__ = [
    "SettingsManager",
    "coerce_setting_bool",
    "read_qsettings_json_dict",
    "write_qsettings_json_dict",
]
