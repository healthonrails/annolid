"""Wave 6C regression tests: PDF viewer & Colab Studio dialog decompositions."""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtCore, QtGui, QtWidgets

REPO_ROOT = Path(__file__).resolve().parents[1]

WAVE6C_FILES: tuple[Path, ...] = (
    REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_viewer_impl.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_web_bridge.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_annotation_overlay.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "colab_dialog.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "colab_dialog_widgets.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "colab_dialog_tabs.py",
)


def _qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _assert_sorted_literal_all(module_path: Path, module_obj: Any) -> list[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    all_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    all_node = node.value
                    break
    assert isinstance(all_node, ast.List), (
        f"{module_path} must define a literal list __all__"
    )
    literals: list[str] = []
    for elt in all_node.elts:
        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str), (
            f"{module_path} __all__ must contain only string literals"
        )
        literals.append(elt.value)
    assert literals == sorted(literals), (
        f"{module_path} __all__ must be sorted: {literals}"
    )
    assert list(module_obj.__all__) == literals
    for name in literals:
        assert hasattr(module_obj, name), (
            f"{module_path} __all__ entry {name!r} is not defined"
        )
    return literals


# ---------------------------------------------------------------------------
# 1. Structural, LOC, __all__, re-export, and AST invariants
# ---------------------------------------------------------------------------


def test_wave6c_loc_budgets_and_sorted_literal_all() -> None:
    from annolid.gui.widgets import (
        colab_dialog,
        colab_dialog_tabs,
        colab_dialog_widgets,
        pdf_annotation_overlay,
        pdf_viewer_impl,
        pdf_web_bridge,
    )

    pdf_impl_lines = (
        (REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_viewer_impl.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    colab_dlg_lines = (
        (REPO_ROOT / "annolid" / "gui" / "widgets" / "colab_dialog.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(pdf_impl_lines) < 2200, (
        f"pdf_viewer_impl.py has {len(pdf_impl_lines)} LOC (expected < 2200)"
    )
    assert len(colab_dlg_lines) < 1800, (
        f"colab_dialog.py has {len(colab_dlg_lines)} LOC (expected < 1800)"
    )

    module_pairs = (
        (
            REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_viewer_impl.py",
            pdf_viewer_impl,
        ),
        (
            REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_web_bridge.py",
            pdf_web_bridge,
        ),
        (
            REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_annotation_overlay.py",
            pdf_annotation_overlay,
        ),
        (REPO_ROOT / "annolid" / "gui" / "widgets" / "colab_dialog.py", colab_dialog),
        (
            REPO_ROOT / "annolid" / "gui" / "widgets" / "colab_dialog_widgets.py",
            colab_dialog_widgets,
        ),
        (
            REPO_ROOT / "annolid" / "gui" / "widgets" / "colab_dialog_tabs.py",
            colab_dialog_tabs,
        ),
    )
    for path, mod in module_pairs:
        _assert_sorted_literal_all(path, mod)


def test_wave6c_backward_compatible_reexports() -> None:
    from annolid.gui.widgets import (
        colab_dialog,
        colab_dialog_tabs,
        colab_dialog_widgets,
        pdf_annotation_overlay,
        pdf_user_state,
        pdf_viewer,
        pdf_viewer_impl,
        pdf_web_bridge,
    )

    assert pdf_viewer.PdfViewerWidget is pdf_viewer_impl.PdfViewerWidget
    assert issubclass(pdf_viewer_impl.PdfViewerWidget, pdf_web_bridge.PdfWebBridgeMixin)
    assert issubclass(
        pdf_viewer_impl.PdfViewerWidget,
        pdf_annotation_overlay.PdfAnnotationOverlayMixin,
    )

    for sym in (
        "PdfWebBridgeMixin",
        "_build_annolid_webengine_page_class",
        "_build_pdfjs_viewer_html",
        "_create_ephemeral_web_profile",
        "_ensure_webengine_loaded",
        "_is_benign_pdfjs_console_message",
        "_js_literal",
    ):
        assert getattr(pdf_viewer_impl, sym) is getattr(pdf_web_bridge, sym), (
            f"pdf_viewer_impl.{sym} must re-export pdf_web_bridge.{sym}"
        )

    assert (
        pdf_viewer_impl.PdfAnnotationOverlayMixin
        is pdf_annotation_overlay.PdfAnnotationOverlayMixin
    )
    for sym in pdf_user_state.__all__:
        assert getattr(pdf_viewer_impl, sym) is getattr(pdf_user_state, sym)

    assert issubclass(
        colab_dialog.ColabStudioDialog, colab_dialog_tabs.ColabStudioTabsMixin
    )
    for sym in (
        "ColabSignInDialog",
        "_ColabMetricsChartWidget",
        "_ColabTaskWorker",
        "_format_duration",
    ):
        assert getattr(colab_dialog, sym) is getattr(colab_dialog_widgets, sym), (
            f"colab_dialog.{sym} must re-export colab_dialog_widgets.{sym}"
        )
    assert colab_dialog.ColabStudioTabsMixin is colab_dialog_tabs.ColabStudioTabsMixin


def test_wave6c_zero_broad_silent_except_pass_and_zero_forbidden_imports() -> None:
    forbidden_top_level = (
        "pandas",
        "matplotlib",
        "annolid.core.agent",
        "torch",
        "torchvision",
        "ultralytics",
        "scipy",
        "sklearn",
        "skimage",
    )
    silent_offenders: list[str] = []
    import_offenders: list[str] = []
    agent_offenders: list[str] = []

    for path in WAVE6C_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(forbidden_top_level):
                        import_offenders.append(
                            f"{path.relative_to(REPO_ROOT)}:{alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(forbidden_top_level):
                    import_offenders.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.module}"
                    )

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "annolid.core.agent"
            ):
                agent_offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("annolid.core.agent"):
                        agent_offenders.append(
                            f"{path.relative_to(REPO_ROOT)}:{node.lineno}"
                        )
            elif isinstance(node, ast.ExceptHandler):
                is_broad = node.type is None or (
                    isinstance(node.type, ast.Name)
                    and node.type.id in {"Exception", "BaseException"}
                )
                is_silent = len(node.body) == 1 and (
                    isinstance(node.body[0], ast.Pass)
                    or (
                        isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and node.body[0].value.value is Ellipsis
                    )
                )
                if is_broad and is_silent:
                    silent_offenders.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno}"
                    )

    assert silent_offenders == [], f"Broad silent except-pass found: {silent_offenders}"
    assert import_offenders == [], f"Forbidden eager imports found: {import_offenders}"
    assert agent_offenders == [], f"Direct core.agent imports found: {agent_offenders}"


def test_pdf_viewer_mixin_slots_registered_on_meta_object() -> None:
    _qapp()
    from annolid.gui.widgets.pdf_viewer_impl import PdfViewerWidget

    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    QtWidgets.QWidget.__init__(widget)
    try:
        meta = widget.metaObject()
        assert meta.indexOfSlot("_on_speak_chunk_aligned(int,int,int,QString)") >= 0
        assert meta.indexOfSlot("_on_speak_chunk_for_session(int,int,int)") >= 0
        assert meta.indexOfSlot("_on_speak_error(int,QString)") >= 0
        assert meta.indexOfSlot("_on_speak_finished_for_session(int)") >= 0
        assert meta.indexOfSlot("_on_speak_finished()") >= 0
        assert meta.indexOfSlot("_on_speak_chunk(int)") >= 0
        assert meta.indexOfSlot("_on_speak_chunk_timing(int,int)") >= 0
        assert (
            meta.indexOfSlot(
                "_on_dictionary_lookup_finished(QString,QString,QString,QString)"
            )
            >= 0
        )
        assert meta.indexOfSlot("_show_web_context_menu(QPoint)") >= 0
    finally:
        widget.close()


# ---------------------------------------------------------------------------
# 2. Headless PDF web-bridge & annotation-overlay smoke tests
# ---------------------------------------------------------------------------


def test_pdf_web_bridge_html_builder_and_console_helpers() -> None:
    from annolid.gui.widgets.pdf_web_bridge import (
        _build_pdfjs_viewer_html,
        _is_benign_pdfjs_console_message,
        _js_literal,
    )

    escaped = _js_literal("<script>&\u2028\u2029</script>")
    assert "\\u003cscript\\u003e\\u0026\\u2028\\u2029\\u003c/script\\u003e" in escaped

    html = _build_pdfjs_viewer_html(
        asset_base_url="http://127.0.0.1:8123/",
        pdf_key="doc</script>&key",
        initial_state={"notes": [{"text": "a < b & c"}]},
        pdf_url="http://127.0.0.1:8123/pdf/tok",
        pdf_b64="",
        pdf_title='Study "A" </script>.pdf',
    )
    assert 'href="http://127.0.0.1:8123/pdfjs/annolid_viewer.css"' in html
    assert html.find("annolid_pdf_speech.js") < html.find("annolid_viewer.js")
    bootstrap_match = re.search(r"const bootstrap = (\{.*?\});", html)
    assert bootstrap_match is not None
    raw_bootstrap = bootstrap_match.group(1)
    assert "</script>" not in raw_bootstrap.lower()
    parsed = json.loads(raw_bootstrap)
    assert parsed["assetBaseUrl"] == "http://127.0.0.1:8123"
    assert parsed["pdfTitle"] == 'Study "A" </script>.pdf'

    # Non-serializable state falls back cleanly without crashing.
    fallback_html = _build_pdfjs_viewer_html(
        asset_base_url="http://127.0.0.1:8123",
        pdf_key="k",
        initial_state={"bad": object()},
        pdf_url="http://127.0.0.1:8123/pdf/tok",
        pdf_b64="",
        pdf_title="x.pdf",
    )
    assert '"initialUserState":{}' in fallback_html

    assert _is_benign_pdfjs_console_message("") is False
    assert _is_benign_pdfjs_console_message(
        "Warning: Error during font loading: invalid font name"
    )
    assert not _is_benign_pdfjs_console_message("Uncaught TypeError: boom")


def test_pdf_annotation_overlay_helpers_and_widget_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _qapp()
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.gui.widgets import pdf_user_state
    from annolid.gui.widgets.pdf_annotation_overlay import (
        effective_keywords_for_text,
        extract_single_word,
        make_text_extra_selection,
        parse_speech_segments_json,
    )
    from annolid.gui.widgets.pdf_viewer_impl import PdfViewerWidget
    from annolid.utils.logger import logger as annolid_logger

    state_dir = tmp_path / "pdf_states"
    state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pdf_user_state, "pdf_state_dir", lambda: state_dir)

    assert extract_single_word("  dopamine  ") == "dopamine"
    assert extract_single_word("state-of-the-art") == "state-of-the-art"
    assert extract_single_word("two words") == ""
    assert extract_single_word("") == ""

    assert parse_speech_segments_json("[[0, 250], [400, 900], [500, 100]]") == [
        (0, 250),
        (400, 900),
    ]
    assert parse_speech_segments_json("not-json") == []
    assert parse_speech_segments_json("{}") == []

    assert (
        effective_keywords_for_text(
            "Dopamine modulates exploration.",
            keywords=["dopamine"],
            enabled=False,
            auto_keywords=True,
        )
        == []
    )
    active_kws = effective_keywords_for_text(
        "Dopamine modulates hippocampal exploration during behavior.",
        keywords=["dopamine"],
        enabled=True,
        auto_keywords=True,
    )
    assert "dopamine" in active_kws

    doc = QtGui.QTextDocument("Dopamine rises fast.")
    sel = make_text_extra_selection(
        doc,
        0,
        8,
        QtGui.QColor(255, 87, 34, 185),
        underline_color=QtGui.QColor(216, 48, 0),
        bold=True,
    )
    assert sel.cursor.selectedText() == "Dopamine"
    assert sel.format.fontWeight() == QtGui.QFont.Bold
    assert sel.format.fontUnderline() is True

    # Headless widget smoke for keywords, bookmarks, notes, anchor dispatch, and debug logging.
    pdf_file = tmp_path / "demo.pdf"
    pdf_file.write_bytes(b"%PDF-1.7\n%%EOF\n")

    class _FakePage:
        def __init__(self, *, fail: bool = False) -> None:
            self.scripts: list[str] = []
            self.fail = fail

        def runJavaScript(self, script: str, callback=None) -> None:  # noqa: N802
            if self.fail:
                raise RuntimeError("page deleted")
            self.scripts.append(script)
            if callable(callback):
                callback(None)

    fake_page = _FakePage()
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    QtWidgets.QWidget.__init__(widget)
    widget.text_view = QtWidgets.QTextEdit(widget)
    widget.text_view.setPlainText("Dopamine drives open field exploration.")
    widget._doc = None
    widget._pdf_path = pdf_file
    widget._pdf_key = pdf_user_state.pdf_state_key(pdf_file)
    widget._pdf_user_state = {}
    widget._pdf_user_state_pending = None
    widget._pdf_user_state_timer = QtCore.QTimer(widget)
    widget._pdf_user_state_timer.setSingleShot(True)
    widget._reading_log = []
    widget._current_page = 2
    widget._web_view = SimpleNamespace(page=lambda: fake_page)
    widget._use_web_engine = True
    widget._pdfjs_active = True
    widget._reader_enabled = False
    widget._speaking = False
    widget._highlight_mode = None
    widget._highlight_keywords = []
    widget._keyword_highlighting_enabled = True
    widget._auto_keyword_highlighting_enabled = False
    widget._active_text_sentence_span = None
    widget._active_text_keyword_spans = []
    widget._word_highlight_timer = None
    widget._word_highlight_units = []
    widget._word_highlight_durations_ms = []
    widget._word_highlight_schedule = []
    widget._word_highlight_index = 0
    widget._word_highlight_active_idx = -1
    widget._word_highlight_started_at = 0.0

    try:
        kw_events: list[tuple[list[str], bool, bool]] = []
        widget.keyword_config_changed.connect(
            lambda kws, en, auto: kw_events.append((list(kws), bool(en), bool(auto)))
        )
        widget.set_highlight_keywords("dopamine, exploration", persist=True)
        assert kw_events[-1] == (["dopamine", "exploration"], True, False)
        assert len(widget.text_view.extraSelections()) == 2
        assert any("__annolidSetKeywordHighlightConfig" in s for s in fake_page.scripts)

        # Fallback bookmark toggle + reading log entry.
        widget._toggle_fallback_bookmark()
        assert len(widget._pdf_user_state.get("bookmarks") or []) == 1
        assert widget.reading_log()[0]["type"] == "bookmark_add"

        # Save dictionary HTML note cleanly.
        note_id = widget._save_dictionary_lookup_to_notes(
            "dopamine",
            html="<h2>dopamine</h2><p>A neurotransmitter.</p>",
            anchor={"pageNum": 3.0, "offsetFrac": 0.4},
        )
        assert note_id.startswith("note:")
        assert any("__annolidOpenNotesAndSelect" in s for s in fake_page.scripts)

        # Activate reading log entry dispatches anchor + note/reader JS helpers.
        fake_page.scripts.clear()
        widget.activate_log_entry(
            {"type": "note_add", "noteId": note_id, "pageNum": 3, "offsetFrac": 0.4}
        )
        assert any("__annolidScrollToAnchor(3, 0.4)" in s for s in fake_page.scripts)
        assert any("__annolidOpenNotesAndSelect" in s for s in fake_page.scripts)

        # Error guard logs DEBUG on logger="annolid" without crashing.
        fake_page.fail = True
        prev_propagate = annolid_logger.propagate
        annolid_logger.propagate = True
        try:
            with caplog.at_level(logging.DEBUG, logger="annolid"):
                widget._scroll_pdfjs_to_page(4)
                widget._apply_keyword_config_to_web()
        finally:
            annolid_logger.propagate = prev_propagate

        logged = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "Failed scrolling PDF.js to page 4" in logged
        assert "Failed applying keyword highlight config to PDF.js" in logged
    finally:
        widget._pdf_user_state_timer.stop()
        widget.close()


# ---------------------------------------------------------------------------
# 3. Headless Colab widgets, worker, and dialog helper smoke tests
# ---------------------------------------------------------------------------


def test_colab_dialog_widgets_pure_helpers_and_chart_signin_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _qapp()
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.colab import ColabMetricPoint
    from annolid.gui.widgets.colab_dialog_widgets import (
        ColabSignInDialog,
        _ColabMetricsChartWidget,
        _format_duration,
        build_metrics_chart_series,
        collect_monitor_plot_paths,
        find_best_checkpoint,
        format_account_banner_fields,
        resolve_backend_for_sign_in_method,
    )

    assert _format_duration(-5.0) == "00:00:00"
    assert _format_duration(3661.8) == "01:01:01"

    pts = [
        ColabMetricPoint(
            step=1, total_steps=3, train_loss=2.1, val_loss=2.4, map50=0.35
        ),
        ColabMetricPoint(
            step=2,
            total_steps=3,
            train_loss=1.3,
            val_loss=1.5,
            map50=0.62,
            mask_map50=0.58,
        ),
    ]
    loss_series, metric_series = build_metrics_chart_series(pts)
    assert [name for name, _rgb, _data in loss_series] == ["Train Loss", "Val Loss"]
    assert [name for name, _rgb, _data in metric_series] == [
        "Box mAP50",
        "Mask mAP50",
    ]

    # Plot discovery orders preferred filenames first and skips non-images.
    plots_dir = tmp_path / "run_out"
    plots_dir.mkdir()
    (plots_dir / "z_custom.png").write_bytes(b"png")
    (plots_dir / "confusion_matrix.png").write_bytes(b"png")
    (plots_dir / "results.png").write_bytes(b"png")
    (plots_dir / "notes.txt").write_text("ignore", encoding="utf-8")
    discovered = [p.name for p in collect_monitor_plot_paths(plots_dir)]
    assert discovered == ["results.png", "confusion_matrix.png", "z_custom.png"]

    assert find_best_checkpoint(["/tmp/last.pt", "/tmp/best.pt"]) == "/tmp/best.pt"
    assert find_best_checkpoint(["/tmp/model.onnx"]) == "/tmp/model.onnx"
    assert find_best_checkpoint(["/tmp/readme.txt"]) is None

    assert resolve_backend_for_sign_in_method("personal", has_colab_cli=False) == "cli"
    assert resolve_backend_for_sign_in_method("oauth2", has_colab_cli=True) == "api"
    assert resolve_backend_for_sign_in_method("adc", has_colab_cli=True) == "cli"
    assert resolve_backend_for_sign_in_method("adc", has_colab_cli=False) == "api"
    assert (
        resolve_backend_for_sign_in_method("drive", has_colab_cli=False) == "notebook"
    )

    signed_in = format_account_banner_fields(
        {
            "signed_in": True,
            "email": "researcher@lab.org",
            "provider": "colab-cli",
            "compute_balance": "40 CU",
            "usage_rate": "1.2/hr",
            "expires_in": "45m",
            "active_assignments": 1,
        }
    )
    assert signed_in["signed_in"] == "1"
    assert "40 CU" in signed_in["usage"]
    assert "1 active" in signed_in["usage"]
    assert signed_in["expiry"] == "Expires in 45m"

    signed_out = format_account_banner_fields({"signed_in": False})
    assert signed_out["signed_in"] == ""
    assert signed_out["balance"] == "—"

    # Offscreen paint smoke for _ColabMetricsChartWidget.
    chart = _ColabMetricsChartWidget()
    try:
        chart.resize(640, 220)
        pixmap = QtGui.QPixmap(chart.size())
        chart.render(pixmap)
        chart.set_points(pts[:1])
        chart.render(pixmap)
        chart.set_points(pts)
        chart.render(pixmap)
        chart.clear()
        chart.render(pixmap)
    finally:
        chart.close()

    # Offscreen smoke for ColabSignInDialog options & selection.
    dlg = ColabSignInDialog(
        reason="Please sign in",
        auth_status={
            "colab_cli": {"installed": True},
            "oauth_colab": {"has_credentials_file": True},
            "adc": {"gcloud_installed": False},
        },
        allow_notebook_fallback=False,
    )
    try:
        assert dlg.selected_action() == "personal"
        keys = [k for k, _rb in dlg._radios]
        assert "notebook" not in keys
        for k, rb in dlg._radios:
            if k == "oauth2":
                rb.setChecked(True)
        assert dlg.selected_action() == "oauth2"
    finally:
        dlg.close()


def test_colab_task_worker_signals_ok_auth_error_and_auth_code_roundtrip() -> None:
    _qapp()
    from annolid.colab import ColabAuthRequiredError
    from annolid.gui.widgets.colab_dialog_widgets import _ColabTaskWorker

    logs: list[str] = []
    progress: list[tuple[int, str]] = []
    ok_results: list[tuple[str, object]] = []
    auth_errors: list[tuple[str, str]] = []
    errors: list[tuple[str, str]] = []

    def _ok_task(
        *, log_callback, progress_callback, auth_code_callback, cancel_event
    ) -> dict[str, Any]:
        assert isinstance(cancel_event, threading.Event)
        log_callback("starting")
        progress_callback(50, "halfway")
        code = auth_code_callback("https://accounts.google.com/o/oauth2/auth")
        return {"code": code}

    worker_ok = _ColabTaskWorker("login", _ok_task)
    worker_ok.log_emitted.connect(logs.append)
    worker_ok.progress_emitted.connect(lambda p, m: progress.append((p, m)))
    worker_ok.finished_ok.connect(lambda n, r: ok_results.append((n, r)))

    def _supply_code(url: str, holder: object, done: object) -> None:
        assert "accounts.google.com" in url
        assert isinstance(holder, dict)
        assert isinstance(done, threading.Event)
        holder["code"] = "4/test-auth-code"
        done.set()

    worker_ok.auth_code_requested.connect(_supply_code)
    worker_ok.run()

    assert logs == ["starting"]
    assert progress == [(50, "halfway")]
    assert ok_results == [("login", {"code": "4/test-auth-code"})]

    worker_auth = _ColabTaskWorker(
        "train",
        lambda **_kw: (_ for _ in ()).throw(
            ColabAuthRequiredError("Token expired", backend="cli")
        ),
    )
    worker_auth.finished_auth_required.connect(lambda n, m: auth_errors.append((n, m)))
    worker_auth.run()
    assert auth_errors == [("train", "Token expired")]

    worker_err = _ColabTaskWorker(
        "predict",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("GPU OOM")),
    )
    worker_err.finished_error.connect(lambda n, m: errors.append((n, m)))
    worker_err.run()
    assert errors == [("predict", "GPU OOM")]


def test_colab_studio_dialog_helpers_isolated_home_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _qapp()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "no_adc.json"))

    from annolid.colab.auth import ColabAuthManager
    from annolid.colab.models import ColabRuntimeInfo
    from annolid.colab.service import ColabWorkflowService
    from annolid.gui.widgets.colab_dialog import ColabStudioDialog

    auth = ColabAuthManager(
        credentials_file=str(tmp_path / "creds.json"),
        token_file=str(tmp_path / "token.json"),
    )
    monkeypatch.setattr(auth, "find_colab_cli", lambda: None)
    monkeypatch.setattr(auth, "find_gcloud_cli", lambda: None)
    svc = ColabWorkflowService(auth_manager=auth, home_dir=tmp_path / "colab_home")

    dlg = ColabStudioDialog(service=svc, auto_refresh_account=False)
    try:
        assert dlg.advanced_auth_group.isHidden() is True
        dlg._on_toggle_advanced_auth(True)
        assert dlg.advanced_auth_group.isHidden() is False
        assert dlg.advanced_auth_toggle.arrowType() == QtCore.Qt.DownArrow

        dlg.select_tab("jobs")
        assert dlg.tabs.currentIndex() == 4
        dlg.select_tab("monitor")
        assert dlg.tabs.currentIndex() == 3

        dlg.prefill_training_config(
            {
                "backend": "maskrcnn",
                "dataset_path": str(tmp_path / "coco"),
                "max_iterations": 500,
            }
        )
        assert dlg.train_model_combo.currentData() == "maskrcnn_detectron2"
        assert dlg.train_epochs_spin.value() == 500

        dlg.prefill_inference_config(
            {
                "model_type": "detectron2",
                "source_path": str(tmp_path / "clip.mp4"),
                "enable_tracking": False,
            }
        )
        assert dlg.predict_model_combo.currentData() == "maskrcnn_detectron2"
        assert dlg.predict_no_tracking_check.isChecked() is True

        dlg._populate_sessions_table(
            [
                ColabRuntimeInfo(
                    name="rt-1",
                    backend="cli",
                    accelerator="T4",
                    state="RUNNING",
                    session_name="warm-1",
                    browser_url="https://colab.research.google.com/notebooks/empty.ipynb",
                )
            ]
        )
        assert dlg.sessions_table.rowCount() == 1
        assert dlg.sessions_table.item(0, 2).text() == "T4"

        dlg._apply_account_info(
            {
                "signed_in": True,
                "email": "lab@example.org",
                "provider": "colab-cli",
                "compute_balance": "25 CU",
            }
        )
        assert "lab@example.org" in dlg.header_account_label.text()
        assert dlg.account_balance_label.text() == "25 CU"

        dlg._reset_monitor(kind="train", model="yolo", session_name="s1", total_steps=5)
        dlg._append_log("Epoch 1/5 ok")
        dlg._append_log("WARN something")
        dlg._apply_log_filter("WARN")
        assert dlg.log_view.toPlainText().strip() == "WARN something"
        dlg._clear_monitor_log()
        assert dlg.log_view.toPlainText() == ""
        assert (
            dlg._find_best_checkpoint(["a.txt", "weights/best.pt"]) == "weights/best.pt"
        )
    finally:
        dlg.close()
