from __future__ import annotations

import io
import os

from annolid.gui.qt_env import configure_qt_api
from annolid.infrastructure import runtime


def test_configure_qt_api_prefers_pyside6_when_both_available(monkeypatch) -> None:
    from annolid.gui import qt_env

    monkeypatch.delenv("QT_API", raising=False)

    def _fake_find_spec(name: str):
        if name in {"PyQt5", "PySide6"}:
            return object()
        return None

    monkeypatch.setattr(qt_env.importlib_util, "find_spec", _fake_find_spec)
    env = {}
    configure_qt_api(env)
    assert env["QT_API"] == "pyside6"


def test_configure_qt_api_leaves_env_unset_when_pyside6_missing(monkeypatch) -> None:
    from annolid.gui import qt_env

    monkeypatch.delenv("QT_API", raising=False)

    def _fake_find_spec(name: str):
        return None

    monkeypatch.setattr(qt_env.importlib_util, "find_spec", _fake_find_spec)
    env = {}
    configure_qt_api(env)
    assert "QT_API" not in env


def test_configure_qt_api_respects_existing_setting(monkeypatch) -> None:
    from annolid.gui import qt_env

    env = {"QT_API": "pyside6"}
    monkeypatch.setattr(qt_env.importlib_util, "find_spec", lambda _name: object())
    configure_qt_api(env)
    assert env["QT_API"] == "pyside6"


def test_sanitize_qt_plugin_env_removes_cv2_qt_entries_on_linux() -> None:
    env = {
        "QT_QPA_PLATFORM_PLUGIN_PATH": "/tmp/site-packages/cv2/qt/plugins",
        "QT_QPA_FONTDIR": "/tmp/site-packages/cv2/qt/plugins/fonts",
        "QT_PLUGIN_PATH": os.pathsep.join(
            [
                "/tmp/site-packages/cv2/qt/plugins",
                "/opt/qt/plugins",
            ]
        ),
    }

    from annolid.gui.qt_env import sanitize_qt_plugin_env

    sanitize_qt_plugin_env(env, is_linux=True)

    assert "QT_QPA_PLATFORM_PLUGIN_PATH" not in env
    assert "QT_QPA_FONTDIR" not in env
    assert env["QT_PLUGIN_PATH"] == "/opt/qt/plugins"


def test_configure_qt_runtime_applies_binding_and_webengine_env(monkeypatch) -> None:
    env: dict[str, str] = {
        "QT_PLUGIN_PATH": os.pathsep.join(
            [
                "/tmp/site-packages/cv2/qt/plugins",
                "/opt/qt/plugins",
            ]
        ),
        "QTWEBENGINE_CHROMIUM_FLAGS": "--use-gl=desktop",
    }
    monkeypatch.setattr(runtime.os, "environ", env, raising=False)
    monkeypatch.setattr(
        runtime,
        "configure_qt_api",
        lambda target_env: target_env.__setitem__("QT_API", "pyside6"),
    )
    monkeypatch.setattr(
        runtime,
        "sanitize_qt_plugin_env",
        lambda target_env: target_env.__setitem__("QT_PLUGIN_PATH", "/opt/qt/plugins"),
    )
    monkeypatch.setattr(
        runtime,
        "configure_qtwebengine_resource_paths",
        lambda: env.__setitem__("QTWEBENGINE_RESOURCES_PATH", "/opt/qt/resources"),
    )

    runtime.configure_qt_runtime()

    assert env["QT_API"] == "pyside6"
    assert env["QT_PLUGIN_PATH"] == "/opt/qt/plugins"
    assert env["QTWEBENGINE_CHROMIUM_FLAGS"] == "--disable-skia-graphite"
    assert env["QTWEBENGINE_RESOURCES_PATH"] == "/opt/qt/resources"


def test_filtered_stderr_suppresses_known_tsm_warning() -> None:
    sink = io.StringIO()
    filtered = runtime._FilteredStderr(
        sink,
        (
            "TSMSendMessageToUIServer: CFMessagePortSendRequest FAILED(-1)",
            "to send to port com.apple.tsm.uiserver",
        ),
    )
    filtered.write(
        "2026-04-02 19:54:10 python3 TSMSendMessageToUIServer: CFMessagePortSendRequest FAILED(-1) to send to port com.apple.tsm.uiserver\n"
    )
    filtered.write("normal warning line\n")
    assert sink.getvalue() == "normal warning line\n"


def test_filtered_stderr_filters_multiline_chunk_line_by_line() -> None:
    sink = io.StringIO()
    filtered = runtime._FilteredStderr(
        sink,
        runtime._MACOS_SUPPRESSED_STDERR_SUBSTRINGS,
    )
    filtered.write(
        "before line\n"
        "2026-12-13 20:21:32.470 python3[9190:61710059] TSMSendMessageToUIServer: CFMessagePortSendRequest FAILED(-1) to send to port com.apple.tsm.uiserver\n"
        "after line\n"
    )
    assert sink.getvalue() == "before line\nafter line\n"


def test_configure_qt_runtime_installs_macos_stderr_filter(monkeypatch) -> None:
    env: dict[str, str] = {}
    monkeypatch.setattr(runtime.os, "environ", env, raising=False)
    monkeypatch.setattr(runtime.sys, "platform", "darwin", raising=False)
    monkeypatch.setattr(runtime, "configure_qt_api", lambda target_env: None)
    monkeypatch.setattr(runtime, "sanitize_qt_plugin_env", lambda target_env: None)
    monkeypatch.setattr(runtime, "configure_qtwebengine_chromium_flags", lambda: None)
    monkeypatch.setattr(runtime, "configure_qtwebengine_resource_paths", lambda: None)
    fake_stderr = io.StringIO()
    monkeypatch.setattr(runtime.sys, "stderr", fake_stderr, raising=False)

    runtime.configure_qt_runtime()

    assert isinstance(runtime.sys.stderr, runtime._FilteredStderr)


def test_macos_fd_stderr_filter_suppresses_raw_posix_fd2_tsm_messages() -> None:
    import subprocess
    import sys

    if sys.platform != "darwin":
        return

    env = dict(os.environ)
    env.pop("PYTEST_CURRENT_TEST", None)
    env["ANNOLID_SUPPRESS_MACOS_TSM_WARNING"] = "1"
    code = (
        "import os, sys; "
        "from annolid.infrastructure.runtime import configure_qt_runtime; "
        "configure_qt_runtime(); "
        "os.write(2, b'2026-12-13 20:21:32.470 python3[9190:61710059] "
        "TSMSendMessageToUIServer: CFMessagePortSendRequest FAILED(-1) "
        "to send to port com.apple.tsm.uiserver\\n'); "
        "os.write(2, b'2026-12-13 20:21:32.471 python3[9190:61710059] '); "
        "os.write(2, b'TSMSendMessageToUIServer: CFMessagePortSendRequest FAILED(-1) "
        "to send to port com.apple.tsm.uiserver\\n'); "
        "os.write(2, b'real C stderr line\\n'); "
        "print('real python stderr line', file=sys.stderr)"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=30,
    )
    assert res.returncode == 0
    assert "TSMSendMessageToUIServer" not in res.stderr
    assert "com.apple.tsm.uiserver" not in res.stderr
    assert "real C stderr line" in res.stderr
    assert "real python stderr line" in res.stderr


def test_macos_fd_stderr_filter_can_be_disabled_via_env() -> None:
    import subprocess
    import sys

    if sys.platform != "darwin":
        return

    env = dict(os.environ)
    env.pop("PYTEST_CURRENT_TEST", None)
    env["ANNOLID_SUPPRESS_MACOS_TSM_WARNING"] = "0"
    code = (
        "import os; "
        "from annolid.infrastructure.runtime import configure_qt_runtime; "
        "configure_qt_runtime(); "
        "os.write(2, b'2026-12-13 20:21:32.470 python3[9190:61710059] "
        "TSMSendMessageToUIServer: CFMessagePortSendRequest FAILED(-1) "
        "to send to port com.apple.tsm.uiserver\\n')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=30,
    )
    assert res.returncode == 0
    assert "TSMSendMessageToUIServer" in res.stderr
