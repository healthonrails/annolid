"""
Lightweight entrypoint that parses CLI args before importing heavy GUI deps.

This keeps `annolid --help` and `annolid --version` fast by deferring the
heavy Qt/torch/OpenCV imports until the GUI actually launches.
"""

import importlib
from importlib import metadata
import os
import sys
from typing import Any, Optional, Sequence

from annolid.gui.cli import parse_cli
from annolid.infrastructure.runtime import configure_qt_runtime, sanitize_qt_plugin_env
from annolid.utils.logger import configure_logging


def _print_version() -> None:
    """Print the installed Annolid version without importing the full GUI."""
    try:
        version = metadata.version("annolid")
    except metadata.PackageNotFoundError:
        try:
            from annolid.version import __version__ as fallback_version

            version = str(fallback_version)
        except Exception:
            version = "unknown"
    print(version)


def main(argv: Optional[Sequence[str]] = None) -> Any:
    config, namespace, version_requested = parse_cli(argv)
    if version_requested:
        _print_version()
        return 0
    launch_target = getattr(namespace, "filename", None)

    # Windows: avoid OpenMP runtime conflicts between PyTorch and ONNX Runtime
    # (labelme's AI helpers import onnxruntime; annolid imports torch).
    if os.name == "nt":
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    configure_qt_runtime()
    sanitize_qt_plugin_env(os.environ)

    try:
        configure_logging(enable_file_logging=True)
    except TypeError:
        configure_logging()

    if not os.environ.get("ANNOLID_DISABLE_FAULTHANDLER") and not os.environ.get(
        "PYTEST_CURRENT_TEST"
    ):
        try:
            from annolid.services.diagnostics import enable_crash_faulthandler

            enable_crash_faulthandler()
        except (ImportError, OSError):
            pass

    # Import heavy dependencies only when actually launching the GUI.
    try:
        gui_app = importlib.import_module("annolid.gui.app")
    except Exception as exc:
        if exc.__class__.__name__ == "QtBindingsNotFoundError":
            print(
                (
                    "No Qt binding detected. Install GUI dependencies with:\n"
                    '  pip install -e ".[gui]"\n'
                    "or install a Qt binding directly (for example `PySide6`)."
                ),
                file=sys.stderr,
            )
            return 1
        raise

    if launch_target:
        return gui_app.main(argv=argv, config=config, filename=launch_target)
    return gui_app.main(argv=argv, config=config)


if __name__ == "__main__":
    raise SystemExit(main())
