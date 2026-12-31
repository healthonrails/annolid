"""Wave 9 permanent repo-wide invariant guards and behavioral regression checks.

Locks in the codebase-wide quality thresholds achieved across Waves 1–9:
1. Zero broad silent ``except`` / ``except Exception`` / ``except BaseException``
   handlers (``pass`` or ``...``) across all non-vendored ``annolid/**/*.py``.
2. Zero non-vendored ``annolid/**/*.py`` files exceeding 2,500 LOC.
3. Zero forbidden eager top-level ML/scientific/agent imports in ``annolid/gui/``.
4. Zero raw ``torch.load(`` calls (outside ``safe_torch_load.py``) and zero
   global ``torch.set_grad_enabled(False)`` calls in non-vendored ``annolid/``.
5. Zero PySide6 ``== Qt.Checked`` / ``== Qt.CheckState.Checked`` comparisons in
   ``annolid/gui/``.
"""

from __future__ import annotations

import ast
import logging
import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
ANNOLID_DIR = REPO_ROOT / "annolid"

VENDORED_PREFIXES: tuple[str, ...] = (
    "annolid/detector/countgd/",
    "annolid/detector/yolov5/",
    "annolid/segmentation/SAM/",
    "annolid/segmentation/cutie_vos/",
    "annolid/segmentation/yolact/",
    "annolid/segmentation/MEDIAR/",
    "annolid/depth/video_depth_anything/",
    "annolid/tracker/cowtracker/cowtracker/thirdparty/",
    "annolid/gui/assets/pdfjs/",
)

FORBIDDEN_GUI_TOP_LEVEL_ROOTS: frozenset[str] = frozenset(
    {
        "pandas",
        "matplotlib",
        "torch",
        "torchvision",
        "ultralytics",
        "scipy",
        "sklearn",
        "skimage",
        "h5py",
        "onnxruntime",
    }
)


def _iter_non_vendored_py() -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for path in sorted(ANNOLID_DIR.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if any(rel.startswith(prefix) for prefix in VENDORED_PREFIXES):
            continue
        files.append((path, rel))
    return files


_QT_CHECKED_CMP_RE = re.compile(r"==\s*Qt\.(CheckState\.)?Checked\b")


def test_repo_wide_zero_broad_silent_except_pass_in_non_vendored_annolid() -> None:
    offenders: list[str] = []
    files = _iter_non_vendored_py()
    assert len(files) >= 1000
    for path, rel in files:
        text = path.read_text(encoding="utf-8")
        if "except" not in text or ("pass" not in text and "..." not in text):
            continue
        tree = ast.parse(text, filename=rel)
        stack: list[ast.AST] = list(tree.body)
        while stack:
            node = stack.pop()
            if isinstance(node, ast.ExceptHandler):
                is_broad = (
                    node.type is None
                    or (
                        isinstance(node.type, ast.Name)
                        and node.type.id in {"Exception", "BaseException"}
                    )
                    or (
                        isinstance(node.type, ast.Tuple)
                        and any(
                            isinstance(elt, ast.Name)
                            and elt.id in {"Exception", "BaseException"}
                            for elt in node.type.elts
                        )
                    )
                )
                is_silent_body = len(node.body) == 1 and (
                    isinstance(node.body[0], ast.Pass)
                    or (
                        isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and node.body[0].value.value is Ellipsis
                    )
                )
                if is_broad and is_silent_body:
                    offenders.append(f"{rel}:{node.lineno}")
                stack.extend(node.body)
            else:
                for attr in ("body", "orelse", "finalbody", "handlers", "cases"):
                    children = getattr(node, attr, None)
                    if isinstance(children, list):
                        stack.extend(children)
    assert offenders == [], (
        f"Found {len(offenders)} broad silent except-pass handler(s): {offenders[:20]}"
    )


def test_repo_wide_non_vendored_module_loc_cap_and_ml_gui_hygiene() -> None:
    over_cap: list[str] = []
    gui_forbidden: list[str] = []
    raw_torch_load: list[str] = []
    global_grad_false: list[str] = []
    qt_checked_cmp: list[str] = []

    for path, rel in _iter_non_vendored_py():
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        if len(lines) > 2500:
            over_cap.append(f"{rel} ({len(lines)} LOC)")

        is_gui = rel.startswith("annolid/gui/")
        if is_gui:
            tree = ast.parse(text, filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".", 1)[0]
                        if (
                            root in FORBIDDEN_GUI_TOP_LEVEL_ROOTS
                            or alias.name.startswith("annolid.core.agent")
                        ):
                            gui_forbidden.append(f"{rel}:{node.lineno}:{alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".", 1)[0]
                    if root in FORBIDDEN_GUI_TOP_LEVEL_ROOTS or node.module.startswith(
                        "annolid.core.agent"
                    ):
                        gui_forbidden.append(f"{rel}:{node.lineno}:{node.module}")

        check_torch_load = (
            "torch.load(" in text and rel != "annolid/utils/safe_torch_load.py"
        )
        check_grad_false = "set_grad_enabled(False)" in text
        check_qt_checked = is_gui and "Checked" in text
        if check_torch_load or check_grad_false or check_qt_checked:
            for lineno, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if check_torch_load and "torch.load(" in stripped:
                    raw_torch_load.append(f"{rel}:{lineno}")
                if check_grad_false and "set_grad_enabled(False)" in stripped:
                    global_grad_false.append(f"{rel}:{lineno}")
                if check_qt_checked and _QT_CHECKED_CMP_RE.search(stripped):
                    qt_checked_cmp.append(f"{rel}:{lineno}")

    assert over_cap == [], f"Files exceeding 2,500 LOC: {over_cap}"
    assert gui_forbidden == [], (
        f"Forbidden eager GUI top-level imports: {gui_forbidden}"
    )
    assert raw_torch_load == [], f"Raw torch.load() calls: {raw_torch_load}"
    assert global_grad_false == [], (
        f"Global set_grad_enabled(False): {global_grad_false}"
    )
    assert qt_checked_cmp == [], f"PySide6 == Qt.Checked comparisons: {qt_checked_cmp}"


def test_wave9_project_wizard_pose_toggle_and_debug_logging_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    from qtpy import QtCore, QtWidgets

    from annolid.colab import monitor as colab_monitor
    from annolid.gui.widgets.project_wizard import PoseSchemaPage

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    page = PoseSchemaPage()
    try:
        page.enable_pose_check.setChecked(True)
        assert page.pose_container.isVisibleTo(page) is True
        page.enable_pose_check.setChecked(False)
        assert page.pose_container.isVisibleTo(page) is False

        # Direct slot calls with bool, int, Qt.CheckState, and None all work cleanly.
        page._toggle_pose_ui(True)
        assert page.pose_container.isVisibleTo(page) is True
        page._toggle_pose_ui(0)
        assert page.pose_container.isVisibleTo(page) is False
        page._toggle_pose_ui(QtCore.Qt.Checked)
        assert page.pose_container.isVisibleTo(page) is True
        page.enable_pose_check.setChecked(False)
        page._toggle_pose_ui(None)
        assert page.pose_container.isVisibleTo(page) is False
    finally:
        page.close()
        page.deleteLater()
        app.processEvents()

    # Verify narrowed Wave 9 handlers fall back cleanly and emit DEBUG logs.
    annolid_logger = logging.getLogger("annolid")
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            mon = colab_monitor.ColabLogMonitorParser()
            mon._feed_single_line("ANNOLID_COLAB_RESULT_JSON={broken")
    finally:
        annolid_logger.propagate = prev_propagate

    assert any(
        "Failed parsing ANNOLID_COLAB_RESULT_JSON payload" in rec.getMessage()
        for rec in caplog.records
    )
