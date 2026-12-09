"""Compatibility re-export of settings memory domain models."""

from annolid.domain.memory.settings_model import (
    SettingsProfile as SettingsProfile,
    SettingsSnapshot as SettingsSnapshot,
)

__all__ = ["SettingsProfile", "SettingsSnapshot"]
