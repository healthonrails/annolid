"""Runtime patching/environment adapters behind the infrastructure layer."""

from __future__ import annotations

import logging
import os
import sys
from importlib import util as importlib_util
from pathlib import Path
from typing import IO

from annolid.infrastructure.qt_env import configure_qt_api, sanitize_qt_plugin_env

logger = logging.getLogger(__name__)


_QT_PACKAGE_LAYOUTS = {
    "pyside6": ("PySide6", "PYSIDE6_QT_LIB", Path("Qt")),
}

_QTWEBENGINE_DEFAULT_CHROMIUM_FLAGS = ("--disable-skia-graphite",)

_QTWEBENGINE_UNSUPPORTED_CHROMIUM_FLAGS = ("--use-gl=desktop",)
_MACOS_SUPPRESSED_STDERR_SUBSTRINGS = (
    "TSMSendMessageToUIServer: CFMessagePortSendRequest FAILED(-1)",
    "to send to port com.apple.tsm.uiserver",
)


class _FilteredStderr:
    def __init__(self, stream: IO[str], suppressed: tuple[str, ...]) -> None:
        self._stream = stream
        self._suppressed = tuple(suppressed)

    def write(self, text: str) -> int:
        message = str(text or "")
        if message and any(token in message for token in self._suppressed):
            return len(message)
        return int(self._stream.write(message))

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(str(line))

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def _configure_macos_stderr_filter() -> None:
    if sys.platform != "darwin":
        return
    if os.environ.get("ANNOLID_SUPPRESS_MACOS_TSM_WARNING", "1") in {
        "0",
        "false",
        "False",
        "no",
    }:
        return
    current = sys.stderr
    if current is None or isinstance(current, _FilteredStderr):
        return
    sys.stderr = _FilteredStderr(current, _MACOS_SUPPRESSED_STDERR_SUBSTRINGS)


def _append_env_flags(var_name: str, flags: tuple[str, ...]) -> None:
    current = os.environ.get(var_name, "")
    active = current.split()
    to_add = [flag for flag in flags if flag and flag not in active]
    if to_add:
        os.environ[var_name] = f"{current} {' '.join(to_add)}".strip()


def _strip_env_flags(var_name: str, flags: tuple[str, ...]) -> None:
    current = os.environ.get(var_name, "")
    if not current:
        return
    blocked = set(flags)
    active = [flag for flag in current.split() if flag and flag not in blocked]
    if active:
        os.environ[var_name] = " ".join(active)
    else:
        os.environ.pop(var_name, None)


def _candidate_qt_package_configs() -> list[tuple[str, Path]]:
    configs: list[tuple[str, Path]] = []
    configure_qt_api(os.environ)
    selected_api = str(os.environ.get("QT_API", "")).strip().lower()
    ordered_layouts: list[tuple[str, str, str, Path]] = []
    if selected_api in _QT_PACKAGE_LAYOUTS:
        package_name, env_key, qt_folder = _QT_PACKAGE_LAYOUTS[selected_api]
        ordered_layouts.append((selected_api, package_name, env_key, qt_folder))
    for api_name, (package_name, env_key, qt_folder) in _QT_PACKAGE_LAYOUTS.items():
        if api_name != selected_api:
            ordered_layouts.append((api_name, package_name, env_key, qt_folder))

    for api_name, package_name, env_key, qt_folder in ordered_layouts:
        raw = str(os.environ.get(env_key, "")).strip()
        if raw:
            configs.append((api_name, Path(raw)))
            continue
        try:
            spec = importlib_util.find_spec(package_name)
        except Exception:
            spec = None
        origin = str(getattr(spec, "origin", "") or "").strip()
        if origin:
            configs.append((api_name, Path(origin).resolve().parent / qt_folder))
        if package_name == "PySide6":
            try:
                from annolid.infrastructure.capabilities import user_runtime_site_dir

                user_qt_root = user_runtime_site_dir() / "PySide6" / qt_folder
                if user_qt_root.is_dir():
                    configs.append((api_name, user_qt_root))
            except (ImportError, OSError, RuntimeError, TypeError, ValueError):
                logger.debug(
                    "Could not inspect user runtime site for PySide6 Qt paths",
                    exc_info=True,
                )
    return configs


def _candidate_qt_webengine_paths() -> list[tuple[Path, Path | None]]:
    candidates: list[tuple[Path, Path | None]] = []
    seen: set[tuple[str, str]] = set()
    for _, qt_root in _candidate_qt_package_configs():
        resource_candidates = [
            (qt_root / "resources", qt_root / "translations" / "qtwebengine_locales"),
            (
                qt_root / "lib" / "QtWebEngineCore.framework" / "Resources",
                qt_root
                / "lib"
                / "QtWebEngineCore.framework"
                / "Resources"
                / "qtwebengine_locales",
            ),
            (
                qt_root / "QtWebEngineCore.framework" / "Resources",
                qt_root
                / "QtWebEngineCore.framework"
                / "Resources"
                / "qtwebengine_locales",
            ),
        ]
        for resources_dir, locales_dir in resource_candidates:
            key = (str(resources_dir), str(locales_dir))
            if key in seen:
                continue
            seen.add(key)
            candidates.append((resources_dir, locales_dir))
    return candidates


def configure_qtwebengine_resource_paths() -> None:
    """
    Set Qt WebEngine resource paths when running from source/venv/user-runtime layouts.

    This avoids startup warnings like "Qt WebEngine resources not found at ..."
    and resolves ``QtWebEngineProcess`` when ``PySide6-Addons`` lives in an
    isolated user-runtime directory alongside bundled ``PySide6-Essentials``.
    """
    candidates = _candidate_qt_webengine_paths()
    if not candidates:
        return

    if not str(os.environ.get("QTWEBENGINE_RESOURCES_PATH", "")).strip():
        for resources_dir, _ in candidates:
            if resources_dir.is_dir():
                os.environ["QTWEBENGINE_RESOURCES_PATH"] = str(resources_dir)
                break

    if not str(os.environ.get("QTWEBENGINE_LOCALES_PATH", "")).strip():
        for _, locales_dir in candidates:
            if locales_dir is not None and locales_dir.is_dir():
                os.environ["QTWEBENGINE_LOCALES_PATH"] = str(locales_dir)
                break

    if not str(os.environ.get("QTWEBENGINEPROCESS_PATH", "")).strip():
        for _, qt_root in _candidate_qt_package_configs():
            helper_candidates = (
                qt_root / "libexec" / "QtWebEngineProcess",
                qt_root / "bin" / "QtWebEngineProcess.exe",
                qt_root
                / "lib"
                / "QtWebEngineCore.framework"
                / "Helpers"
                / "QtWebEngineProcess.app"
                / "Contents"
                / "MacOS"
                / "QtWebEngineProcess",
            )
            found = next((p for p in helper_candidates if p.is_file()), None)
            if found is not None:
                os.environ["QTWEBENGINEPROCESS_PATH"] = str(found)
                break


def configure_qtwebengine_chromium_flags() -> None:
    """Apply stable WebEngine flags before QtWebEngine is imported."""
    _strip_env_flags(
        "QTWEBENGINE_CHROMIUM_FLAGS",
        _QTWEBENGINE_UNSUPPORTED_CHROMIUM_FLAGS,
    )
    _append_env_flags(
        "QTWEBENGINE_CHROMIUM_FLAGS",
        _QTWEBENGINE_DEFAULT_CHROMIUM_FLAGS,
    )


def configure_qt_runtime() -> None:
    """
    Apply the Qt runtime environment consistently before importing qtpy/Qt.

    This keeps binding selection, plugin-path sanitizing, and WebEngine
    environment configuration in one place so launcher and GUI startup stay in
    sync across platforms.
    """
    if getattr(sys, "frozen", False):
        try:
            from annolid.infrastructure.capabilities import activate_user_runtime_site

            activate_user_runtime_site()
        except (ImportError, OSError, RuntimeError, TypeError, ValueError):
            logger.debug(
                "Could not activate user runtime site directory",
                exc_info=True,
            )
    configure_qt_api(os.environ)
    sanitize_qt_plugin_env(os.environ)
    configure_qtwebengine_chromium_flags()
    configure_qtwebengine_resource_paths()
    _configure_macos_stderr_filter()


def create_qapp(argv=None):
    """Create QApplication after QT_API has been selected deterministically."""
    configure_qt_runtime()
    from annolid.gui.application import create_qapp as _create_qapp

    return _create_qapp(argv)


__all__ = [
    "configure_qt_runtime",
    "configure_qtwebengine_chromium_flags",
    "configure_qtwebengine_resource_paths",
    "create_qapp",
    "sanitize_qt_plugin_env",
]
