"""Runtime patching/environment adapters behind the infrastructure layer."""

from __future__ import annotations

import atexit
import io
import logging
import os
import select
import sys
import threading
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
    "TSMSendMessageToUIServer: CFMessagePortSendRequest FAILED",
    "to send to port com.apple.tsm.uiserver",
)

_MACOS_FD_STDERR_LOCK = threading.Lock()
_MACOS_FD_STDERR_FILTER: _PosixStderrLineFilter | None = None


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        try:
            step = os.write(fd, view[written:])
        except InterruptedError:
            continue
        except OSError:
            return
        if step <= 0:
            return
        written += step


def _stream_targets_fd(stream: object, expected_fd: int) -> bool:
    if stream is None or isinstance(stream, io.StringIO):
        return False
    fileno_fn = getattr(stream, "fileno", None)
    if not callable(fileno_fn):
        return False
    try:
        return int(fileno_fn()) == expected_fd
    except (AttributeError, OSError, TypeError, ValueError, io.UnsupportedOperation):
        return False


class _PosixStderrLineFilter:
    """Redirect a POSIX file descriptor (fd 2) through a line-filtering pipe.

    macOS HIToolbox/CoreFoundation logs ``TSMSendMessageToUIServer`` directly to
    POSIX ``STDERR_FILENO`` via ``CFLog``/``NSLog``, bypassing Python's
    ``sys.stderr``. Filtering at the OS file-descriptor boundary drops those
    benign noise lines while forwarding all other native and Python stderr lines
    verbatim.
    """

    def __init__(
        self,
        suppressed: tuple[str, ...],
        *,
        target_fd: int = 2,
        coalesce_timeout_s: float = 0.03,
    ) -> None:
        self._target_fd = int(target_fd)
        self._suppressed_bytes = tuple(
            token.encode("utf-8", errors="ignore") for token in suppressed if token
        )
        self._coalesce_timeout_s = max(0.005, float(coalesce_timeout_s))
        self._lock = threading.Lock()
        self._stopped = False

        saved_fd = os.dup(self._target_fd)
        if hasattr(os, "set_inheritable"):
            os.set_inheritable(saved_fd, False)
        try:
            read_fd, write_fd = os.pipe()
        except Exception:
            os.close(saved_fd)
            raise
        if hasattr(os, "set_inheritable"):
            os.set_inheritable(read_fd, False)
            os.set_inheritable(write_fd, False)

        self._saved_fd = saved_fd
        self._read_fd = read_fd

        try:
            if sys.stderr is not None:
                sys.stderr.flush()
        except (OSError, ValueError):
            pass

        try:
            os.dup2(write_fd, self._target_fd)
        except Exception:
            os.close(read_fd)
            os.close(write_fd)
            os.close(saved_fd)
            raise
        os.close(write_fd)

        self._thread = threading.Thread(
            target=self._drain_loop,
            name="annolid-macos-stderr-filter",
            daemon=True,
        )
        self._thread.start()

    def _emit_if_allowed(self, data: bytes) -> None:
        if not data:
            return
        if any(token in data for token in self._suppressed_bytes):
            return
        _write_all_fd(self._saved_fd, data)

    def _drain_loop(self) -> None:
        pending = bytearray()
        read_fd = self._read_fd
        try:
            while True:
                if pending:
                    try:
                        ready, _, _ = select.select(
                            [read_fd], [], [], self._coalesce_timeout_s
                        )
                    except (OSError, ValueError):
                        ready = []
                    if not ready:
                        self._emit_if_allowed(bytes(pending))
                        pending.clear()
                        continue
                try:
                    chunk = os.read(read_fd, 4096)
                except InterruptedError:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                pending.extend(chunk)
                while True:
                    nl = pending.find(b"\n")
                    if nl < 0:
                        break
                    line = bytes(pending[: nl + 1])
                    del pending[: nl + 1]
                    self._emit_if_allowed(line)
            if pending:
                self._emit_if_allowed(bytes(pending))
        finally:
            try:
                os.close(read_fd)
            except OSError:
                pass

    def stop(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            try:
                if sys.stderr is not None:
                    sys.stderr.flush()
            except (OSError, ValueError):
                pass
            try:
                os.dup2(self._saved_fd, self._target_fd)
            except OSError:
                pass

        self._thread.join(timeout=0.25)
        if not self._thread.is_alive():
            try:
                os.close(self._saved_fd)
            except OSError:
                pass


class _FilteredStderr:
    def __init__(
        self,
        stream: IO[str],
        suppressed: tuple[str, ...],
        *,
        isatty_override: bool | None = None,
    ) -> None:
        self._stream = stream
        self._suppressed = tuple(suppressed)
        self._isatty_override = isatty_override

    def write(self, text: str) -> int:
        message = str(text or "")
        if not message:
            return 0
        if "\n" not in message:
            if any(token in message for token in self._suppressed):
                return len(message)
            return int(self._stream.write(message))
        kept = [
            line
            for line in message.splitlines(keepends=True)
            if not any(token in line for token in self._suppressed)
        ]
        if kept:
            self._stream.write("".join(kept))
        return len(message)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(str(line))

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        if self._isatty_override is not None:
            return self._isatty_override
        fn = getattr(self._stream, "isatty", None)
        return bool(fn()) if callable(fn) else False

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def _install_macos_fd_stderr_filter() -> None:
    global _MACOS_FD_STDERR_FILTER
    with _MACOS_FD_STDERR_LOCK:
        if _MACOS_FD_STDERR_FILTER is not None:
            return
        try:
            fd_filter = _PosixStderrLineFilter(
                _MACOS_SUPPRESSED_STDERR_SUBSTRINGS,
                target_fd=2,
            )
        except OSError:
            return
        _MACOS_FD_STDERR_FILTER = fd_filter
        atexit.register(fd_filter.stop)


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
    if current is None:
        return

    original_isatty: bool | None = None
    should_install_fd_filter = (
        "PYTEST_CURRENT_TEST" not in os.environ
        or os.environ.get("ANNOLID_FORCE_FD_STDERR_FILTER") == "1"
    ) and _stream_targets_fd(current, 2)
    if should_install_fd_filter:
        isatty_fn = getattr(current, "isatty", None)
        if callable(isatty_fn):
            try:
                original_isatty = bool(isatty_fn())
            except (OSError, ValueError):
                original_isatty = None
        _install_macos_fd_stderr_filter()

    if not isinstance(current, _FilteredStderr):
        sys.stderr = _FilteredStderr(
            current,
            _MACOS_SUPPRESSED_STDERR_SUBSTRINGS,
            isatty_override=original_isatty,
        )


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
    and resolves ``QtWebEngineProcess`` when ``PySide6-Addons`` /
    ``PySide6-WebEngine`` lives in an isolated user-runtime directory alongside
    bundled ``PySide6-Essentials``.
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


__all__ = [
    "configure_qt_runtime",
    "configure_qtwebengine_chromium_flags",
    "configure_qtwebengine_resource_paths",
    "sanitize_qt_plugin_env",
]
