from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from qtpy import QtCore, QtWidgets

from annolid.gui.widgets.llm_agent_runtime_tab import (
    collect_agent_runtime_settings,
    persist_agent_config_from_dialog,
)
from annolid.gui.widgets.llm_settings_provider_tabs import (
    LLMSettingsProviderTabsMixin,
)
from annolid.gui.widgets.llm_provider_dialogs import (
    ProviderProbeDispatcher,
)
from annolid.gui.widgets.llm_tts_tab import (
    apply_tts_settings_to_form,
    collect_tts_form,
)
from annolid.gui.widgets.settings_ui_shared import (
    apply_status_label_tone,
    fit_dialog_geometry,
    make_hint_label,
)
from annolid.infrastructure.agent_config import (
    load_agent_config as load_config,
    save_agent_config as save_config,
)
from annolid.utils.llm_provider_catalog import (
    extract_ollama_model_names,
    inspect_provider_credential_status,
    validate_http_endpoint_url,
)
from annolid.utils.llm_settings import (
    clear_session_env_vars,
    default_settings,
    detect_openai_codex_auth_state,
    global_env_path,
    load_global_env_vars,
    mark_session_env_var_active,
    normalize_reasoning_effort,
    persist_global_env_vars,
    remove_global_env_vars,
)
from annolid.utils.tts_settings import (
    default_tts_settings,
    load_tts_settings,
    save_tts_settings,
)

logger = logging.getLogger(__name__)

# Backward-compatible module symbol imported by existing tests.
_extract_ollama_model_names = extract_ollama_model_names

_BUILTIN_PROVIDERS = frozenset(
    {
        "ollama",
        "openai",
        "anthropic",
        "openrouter",
        "gemini",
        "openai_codex",
        "codex_cli",
        "antigravity_cli",
    }
)
_VALID_PROVIDER_KINDS = frozenset(
    {
        "ollama",
        "openai_compat",
        "anthropic",
        "gemini",
        "openai_codex",
        "codex_cli",
        "antigravity_cli",
    }
)


class LLMSettingsDialog(LLMSettingsProviderTabsMixin, QtWidgets.QDialog):
    """Dialog for configuring AI model providers, Agent Runtime, and TTS settings."""

    boxAuthCompleted = QtCore.Signal(object)

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        settings: Optional[Dict] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("AI Model Settings")

        defaults = default_settings()
        self._default_agent_cfg: Dict[str, Any] = dict(defaults.get("agent", {}) or {})
        self._settings = defaults if settings is None else {**defaults, **settings}
        try:
            self._agent_config = load_config()
        except Exception:
            self._agent_config = None
        self._tts_settings = load_tts_settings()
        self._tts_defaults = default_tts_settings()
        self._dotenv_values: Dict[str, str] = load_global_env_vars()
        default_defs = dict(defaults.get("provider_definitions", {}) or {})
        passed_defs = dict(self._settings.get("provider_definitions", {}) or {})
        self._provider_specs: Dict[str, Dict[str, Any]] = {
            **default_defs,
            **passed_defs,
        }
        self._provider_env_keys: Dict[str, List[str]] = {
            provider: self._spec_api_key_envs(spec)
            for provider, spec in self._provider_specs.items()
        }
        self._provider_widgets: Dict[str, Dict[str, Any]] = {}
        self._api_key_inputs: Dict[str, QtWidgets.QLineEdit] = {}
        self._api_key_status_labels: Dict[str, QtWidgets.QLabel] = {}
        self._forget_key_buttons: Dict[str, QtWidgets.QToolButton] = {}
        self._provider_status_labels: Dict[str, QtWidgets.QLabel] = {}
        self._provider_probe_buttons: Dict[str, List[QtWidgets.QPushButton]] = {}
        self._initial_api_keys: Dict[str, str] = {}
        self._cleared_api_key_providers: set[str] = set()
        self._agent_runtime_tab_widget: Optional[QtWidgets.QWidget] = None
        self._tts_tab_widget: Optional[QtWidgets.QWidget] = None
        self._closing = False
        self._box_redirect_default = "http://localhost:8765/oauth/callback"
        self._box_auth_thread: Optional[threading.Thread] = None
        self.boxAuthCompleted.connect(self._on_box_auth_completed)
        self._probe_dispatcher = ProviderProbeDispatcher(self)
        self._probe_dispatcher.probeFinished.connect(self._on_provider_probe_finished)

        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(14, 14, 14, 14)
        main_layout.setSpacing(10)

        info_label = make_hint_label(
            "API keys entered here stay in memory for this session unless you opt in "
            "to saving them in ~/.annolid/.env (mode 0600). "
            "OpenAI Codex uses local OAuth and Codex CLI uses your local executable.",
            self,
            font_size_px=12,
        )
        main_layout.addWidget(info_label)

        top_bar = QtWidgets.QHBoxLayout()
        top_bar.setContentsMargins(0, 0, 0, 0)
        top_bar.setSpacing(8)
        top_bar.addWidget(QtWidgets.QLabel("Active provider:", self))
        self.active_provider_combo = QtWidgets.QComboBox(self)
        self.active_provider_combo.setMinimumWidth(200)
        self.active_provider_combo.currentIndexChanged.connect(
            self._on_active_provider_combo_changed
        )
        top_bar.addWidget(self.active_provider_combo, 1)
        add_provider_button = QtWidgets.QPushButton("Add Provider…", self)
        add_provider_button.clicked.connect(self._add_provider_dialog)
        top_bar.addWidget(add_provider_button, 0)
        main_layout.addLayout(top_bar)

        self.persist_env_checkbox = QtWidgets.QCheckBox(
            f"Persist entered credentials to {global_env_path()} (optional)"
        )
        self.persist_env_checkbox.setChecked(False)
        main_layout.addWidget(self.persist_env_checkbox, 0, QtCore.Qt.AlignLeft)

        self._tabs = QtWidgets.QTabWidget(self)
        self._tabs.setUsesScrollButtons(True)
        main_layout.addWidget(self._tabs, 1)

        self._build_ollama_tab()
        for provider in self._provider_specs:
            if provider == "ollama":
                continue
            self._build_provider_tab(provider)
        self._build_agent_runtime_tab()
        self._build_tts_tab()

        initial_provider = (
            str(self._settings.get("provider") or "ollama").strip().lower()
        )
        self._rebuild_active_provider_combo(selected_provider=initial_provider)
        self._focus_provider_tab(
            str(self.active_provider_combo.currentData() or initial_provider)
        )

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel,
            parent=self,
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        main_layout.addWidget(button_box)

        fit_dialog_geometry(
            self,
            default_size=(780, 620),
            min_size=(640, 520),
            max_size=(940, 760),
            width_ratio=0.56,
            height_ratio=0.78,
        )

    @staticmethod
    def _spec_api_key_envs(spec: Dict[str, Any]) -> List[str]:
        raw = spec.get("api_key_env")
        if isinstance(raw, str):
            raw = [raw]
        names = [str(v).strip() for v in (raw or []) if str(v).strip()]
        if names:
            return names
        fallback = spec.get("env_keys")
        if isinstance(fallback, str):
            fallback = [fallback]
        return [str(v).strip() for v in (fallback or []) if str(v).strip()]

    def _rebuild_active_provider_combo(
        self, *, selected_provider: Optional[str] = None
    ) -> None:
        target = (
            str(
                selected_provider
                if selected_provider is not None
                else self.active_provider_combo.currentData()
                or self._settings.get("provider")
                or "ollama"
            )
            .strip()
            .lower()
        )
        self.active_provider_combo.blockSignals(True)
        try:
            self.active_provider_combo.clear()
            for provider, spec in self._provider_specs.items():
                label = str(spec.get("label") or provider.title())
                self.active_provider_combo.addItem(label, userData=provider)
            idx = self.active_provider_combo.findData(target)
            if idx < 0 and self.active_provider_combo.count() > 0:
                idx = 0
            if idx >= 0:
                self.active_provider_combo.setCurrentIndex(idx)
        finally:
            self.active_provider_combo.blockSignals(False)

    def _on_active_provider_combo_changed(self, _index: int) -> None:
        provider = str(self.active_provider_combo.currentData() or "").strip().lower()
        if provider:
            self._focus_provider_tab(provider)

    def _focus_provider_tab(self, provider: str) -> None:
        target_key = str(provider or "").strip().lower()
        target_widget: Optional[QtWidgets.QWidget] = None
        if target_key == "ollama":
            target_widget = getattr(self, "_ollama_tab_widget", None)
        else:
            target_widget = self._provider_widgets.get(target_key, {}).get("tab_widget")
        if target_widget is None:
            return
        idx = self._tabs.indexOf(target_widget)
        if idx >= 0:
            self._tabs.setCurrentIndex(idx)

    def focus_tab(self, tab_name: str) -> None:
        """Select a provider or utility tab ('agent_runtime', 'tts', or provider id)."""
        key = str(tab_name or "").strip().lower()
        if key in {"agent", "agent_runtime", "runtime"}:
            widget = self._agent_runtime_tab_widget
        elif key in {"tts", "voice", "speech"}:
            widget = self._tts_tab_widget
        else:
            self._focus_provider_tab(key)
            return
        if widget is not None:
            idx = self._tabs.indexOf(widget)
            if idx >= 0:
                self._tabs.setCurrentIndex(idx)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._closing = True
        self._retire_tts_preview_thread()
        super().closeEvent(event)

    def reject(self) -> None:  # type: ignore[override]
        self._closing = True
        self._retire_tts_preview_thread()
        super().reject()

    def _retire_tts_preview_thread(self) -> None:
        from annolid.gui.qt_threads import retire_thread

        thread = getattr(self, "_tts_preview_thread", None)
        worker = getattr(self, "_tts_preview_worker", None)
        bridge = getattr(self, "_tts_preview_bridge", None)
        self._tts_preview_thread = None
        self._tts_preview_worker = None
        self._tts_preview_bridge = None
        if thread is not None:
            retire_thread(thread, worker, bridge=bridge, wait_ms=1000)

        dl_thread = getattr(self, "_neutts_download_thread", None)
        dl_worker = getattr(self, "_neutts_download_worker", None)
        dl_bridge = getattr(self, "_neutts_download_bridge", None)
        self._neutts_download_thread = None
        self._neutts_download_worker = None
        self._neutts_download_bridge = None
        if dl_thread is not None:
            retire_thread(dl_thread, dl_worker, bridge=dl_bridge, wait_ms=1000)

        tr_thread = getattr(self, "_neutts_transcribe_thread", None)
        tr_worker = getattr(self, "_neutts_transcribe_worker", None)
        tr_bridge = getattr(self, "_neutts_transcribe_bridge", None)
        self._neutts_transcribe_thread = None
        self._neutts_transcribe_worker = None
        self._neutts_transcribe_bridge = None
        if tr_thread is not None:
            retire_thread(tr_thread, tr_worker, bridge=tr_bridge, wait_ms=1000)

    def _open_update_dialog(
        self,
        *,
        auto_prompt_update: bool = False,
        open_rollback_on_ready: bool = False,
    ) -> None:
        from annolid.gui.widgets.update_dialog import AnnolidUpdateDialog

        channel = str(self.auto_update_channel_combo.currentData() or "stable")
        timeout_s = float(self.auto_update_timeout_spin.value())
        require_signature = bool(self.auto_update_require_sig_checkbox.isChecked())
        dialog = AnnolidUpdateDialog(
            self,
            project="annolid",
            channel=channel,
            timeout_s=timeout_s,
            require_signature=require_signature,
            auto_check=True,
            auto_prompt_update=bool(auto_prompt_update),
            open_rollback_on_ready=bool(open_rollback_on_ready),
        )
        dialog.exec_()

    def _check_now_update(self) -> None:
        self._open_update_dialog(auto_prompt_update=False)

    def _rollback_update(self) -> None:
        self._open_update_dialog(open_rollback_on_ready=True)

    def _run_update_now(self) -> None:
        self._open_update_dialog(auto_prompt_update=True)

    @QtCore.Slot()
    def _browse_neutts_ref_audio(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select NeuTTS Reference Voice",
            os.path.expanduser("~"),
            "Voice Prompt Files (*.wav *.flac *.mp3 *.ogg *.m4a *.mtv *.pt);;All Files (*)",
        )
        if path:
            self.tts_neutts_ref_audio_edit.setText(path)
            if not self.tts_neutts_ref_text_edit.text().strip():
                from annolid.agents.neutts_tts import (
                    lookup_cached_reference_transcript,
                )

                cached = lookup_cached_reference_transcript(path)
                if cached:
                    self.tts_neutts_ref_text_edit.setText(cached)

    @QtCore.Slot()
    def _transcribe_neutts_ref_audio(self) -> None:
        from annolid.gui.widgets.tts_controls import _NeuTTSTranscribeWorker

        if getattr(self, "_neutts_transcribe_thread", None) is not None:
            return
        ref_audio = self.tts_neutts_ref_audio_edit.text().strip()
        if not ref_audio or not Path(ref_audio).expanduser().is_file():
            apply_status_label_tone(self.tts_status_label, "warning", font_size_px=11)
            self.tts_status_label.setText(
                "Select an existing NeuTTS reference audio file first."
            )
            return
        self.tts_neutts_transcribe_btn.setEnabled(False)
        apply_status_label_tone(self.tts_status_label, "muted", font_size_px=11)
        self.tts_status_label.setText(f"Transcribing {Path(ref_audio).name}…")

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _NeuTTSTranscribeWorker(ref_audio_path=ref_audio)
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        thread.started.connect(worker.run)

        def _done(transcript: str, error: str) -> None:
            self._neutts_transcribe_thread = None
            self._neutts_transcribe_worker = None
            self._neutts_transcribe_bridge = None
            if getattr(self, "_closing", False):
                return
            try:
                self.tts_neutts_transcribe_btn.setEnabled(True)
                if error:
                    apply_status_label_tone(
                        self.tts_status_label, "warning", font_size_px=11
                    )
                    self.tts_status_label.setText(f"Auto-transcribe failed: {error}")
                    return
                if transcript:
                    self.tts_neutts_ref_text_edit.setText(transcript)
                    apply_status_label_tone(
                        self.tts_status_label, "success", font_size_px=11
                    )
                    self.tts_status_label.setText(
                        "Reference audio transcribed into Ref text."
                    )
            except RuntimeError:
                return

        bridge.connect(worker.finished, _done, arity=2)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        self._neutts_transcribe_thread = thread
        self._neutts_transcribe_worker = worker
        self._neutts_transcribe_bridge = bridge
        thread.start()

    def _add_allowed_bot_folder(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Allowed Folder for Annolid Bot",
            os.path.expanduser("~"),
        )
        if not folder:
            return
        normalized = str(QtCore.QDir(folder).absolutePath())
        if not normalized:
            return
        existing = set(self._collect_allowed_bot_folders()) | {
            str(p) for p in getattr(self, "_default_allowed_bot_roots", [])
        }
        if normalized in existing:
            return
        self.allowed_bot_folders_list.addItem(normalized)

    def _remove_selected_allowed_bot_folders(self) -> None:
        for item in list(self.allowed_bot_folders_list.selectedItems()):
            row = self.allowed_bot_folders_list.row(item)
            if row >= 0:
                self.allowed_bot_folders_list.takeItem(row)

    def _collect_allowed_bot_folders(self) -> list[str]:
        values: list[str] = []
        seen: set[str] = set()
        for idx in range(self.allowed_bot_folders_list.count()):
            item = self.allowed_bot_folders_list.item(idx)
            text = str(item.text() if item is not None else "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            values.append(text)
        return values

    def _browse_pocket_prompt(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Pocket TTS Voice Prompt",
            os.path.expanduser("~"),
            "Audio Files (*.wav *.flac *.mp3);;All Files (*)",
        )
        if path:
            self.tts_pocket_prompt_edit.setText(path)

    def _clear_pocket_prompt(self) -> None:
        self.tts_pocket_prompt_edit.setText("")

    def _record_pocket_prompt(self) -> None:
        from annolid.gui.widgets.tts_controls import VoicePromptRecorderDialog

        dialog = VoicePromptRecorderDialog(self)
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        path = dialog.recorded_path()
        if path:
            self.tts_pocket_prompt_edit.setText(path)

    def _collect_current_tts_form(self) -> Dict[str, Any]:
        return collect_tts_form(self)

    def _install_or_download_neutts_voice(self) -> None:
        from annolid.gui.widgets.llm_tts_tab import refresh_neutts_voice_choices
        from annolid.gui.widgets.tts_controls import (
            _NeuTTSDownloadWorker,
            ensure_neutts_gui_ready,
        )

        if getattr(self, "_neutts_download_thread", None) is not None:
            return
        form_settings = self._collect_current_tts_form()
        if not ensure_neutts_gui_ready(self, form_settings, force_neutts=True):
            apply_status_label_tone(self.tts_status_label, "warning", font_size_px=11)
            self.tts_status_label.setText("NeuTTS installation cancelled.")
            return
        refresh_neutts_voice_choices(self)

        self.tts_neutts_download_btn.setEnabled(False)
        apply_status_label_tone(self.tts_status_label, "muted", font_size_px=11)
        self.tts_status_label.setText("Downloading / preparing NeuTTS voice…")

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _NeuTTSDownloadWorker(
            voice_id=str(form_settings.get("neutts_speaker", "") or ""),
            model=str(
                form_settings.get("neutts_model", "neutts-mini") or "neutts-mini"
            ),
            language=(
                ""
                if bool(form_settings.get("neutts_auto_detect_language", True))
                else str(form_settings.get("lang", "") or "")
            ),
            codec_repo=str(
                form_settings.get("neutts_codec_repo", "neuphonic/neucodec")
                or "neuphonic/neucodec"
            ),
            device=str(form_settings.get("neutts_device", "auto") or "auto"),
        )
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        thread.started.connect(worker.run)

        def _on_progress(msg: str) -> None:
            if getattr(self, "_closing", False):
                return
            try:
                self.tts_status_label.setText(str(msg))
            except RuntimeError:
                return

        def _on_done(result: object, error: str) -> None:
            self._neutts_download_thread = None
            self._neutts_download_worker = None
            self._neutts_download_bridge = None
            if getattr(self, "_closing", False):
                return
            try:
                self.tts_neutts_download_btn.setEnabled(True)
                if error:
                    apply_status_label_tone(
                        self.tts_status_label, "warning", font_size_px=11
                    )
                    self.tts_status_label.setText(f"NeuTTS download failed: {error}")
                    return
                payload = result if isinstance(result, dict) else {}
                refresh_neutts_voice_choices(
                    self, select_speaker=str(payload.get("voice", "") or "") or None
                )
                if payload.get("ref_audio_path"):
                    self.tts_neutts_ref_audio_edit.setText(
                        str(payload["ref_audio_path"])
                    )
                if (
                    payload.get("ref_text")
                    and not self.tts_neutts_ref_text_edit.text().strip()
                ):
                    self.tts_neutts_ref_text_edit.setText(str(payload["ref_text"]))
                apply_status_label_tone(
                    self.tts_status_label, "success", font_size_px=11
                )
                self.tts_status_label.setText(
                    str(payload.get("message") or "NeuTTS voice ready.")
                )
            except RuntimeError:
                return

        bridge.connect(worker.progress, _on_progress, arity=1)
        bridge.connect(worker.finished, _on_done, arity=2)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        self._neutts_download_thread = thread
        self._neutts_download_worker = worker
        self._neutts_download_bridge = bridge
        thread.start()

    def _test_tts_voice(self) -> None:
        from annolid.gui.widgets.llm_tts_tab import refresh_neutts_voice_choices
        from annolid.gui.widgets.tts_controls import (
            _VoicePreviewWorker,
            ensure_neutts_gui_ready,
        )
        from annolid.services.voice_service import DEFAULT_TEST_SAMPLE_TEXT

        if getattr(self, "_tts_preview_thread", None) is not None:
            return
        form_settings = self._collect_current_tts_form()
        if form_settings.get("engine") == "neutts":
            if not ensure_neutts_gui_ready(self, form_settings):
                apply_status_label_tone(
                    self.tts_status_label, "warning", font_size_px=11
                )
                self.tts_status_label.setText("NeuTTS installation cancelled.")
                return
            refresh_neutts_voice_choices(self)

        self.tts_test_voice_button.setEnabled(False)
        apply_status_label_tone(self.tts_status_label, "muted", font_size_px=11)
        self.tts_status_label.setText("Synthesizing voice preview…")
        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _VoicePreviewWorker(
            text=DEFAULT_TEST_SAMPLE_TEXT,
            settings=form_settings,
        )
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        thread.started.connect(worker.run)

        def _done(status: str, error: str) -> None:
            self._tts_preview_thread = None
            self._tts_preview_worker = None
            self._tts_preview_bridge = None
            if getattr(self, "_closing", False):
                return
            try:
                self.tts_test_voice_button.setEnabled(True)
                apply_status_label_tone(
                    self.tts_status_label,
                    "error" if error else "success",
                    font_size_px=11,
                )
                self.tts_status_label.setText(
                    f"Preview failed: {error}" if error else status
                )
            except RuntimeError:
                return

        bridge.connect(worker.finished, _done, arity=2)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        self._tts_preview_thread = thread
        self._tts_preview_worker = worker
        self._tts_preview_bridge = bridge
        thread.start()

    def _open_voice_studio_from_dialog(self) -> None:
        from annolid.gui.widgets.voice_studio_dialog import VoiceStudioDialog

        before = load_tts_settings()
        dlg = VoiceStudioDialog(initial_tab="voice", parent=self)
        dlg.exec_()
        refreshed = load_tts_settings()
        if refreshed != before:
            self._tts_settings = refreshed
            apply_tts_settings_to_form(self, refreshed)

    def _copy_box_redirect_uri(self) -> None:
        text = str(self.box_redirect_uri_edit.text() or "").strip()
        if not text:
            text = self._box_redirect_default
            self.box_redirect_uri_edit.setText(text)
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        QtWidgets.QMessageBox.information(
            self,
            "Box OAuth",
            "Box redirect URI copied to the clipboard.",
        )

    def _open_box_auth_url(self) -> None:
        from annolid.services.agent_box import complete_box_oauth_browser_flow

        client_id = str(self.box_client_id_edit.text() or "").strip()
        client_secret = str(self.box_client_secret_edit.text() or "").strip()
        authorize_base_url = str(self.box_authorize_base_url_edit.text() or "").strip()
        redirect_uri = str(self.box_redirect_uri_edit.text() or "").strip()

        if authorize_base_url:
            _clean, err = validate_http_endpoint_url(authorize_base_url)
            if err:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Box OAuth",
                    f"Box auth host is invalid: {err}",
                )
                return

        if not client_id:
            QtWidgets.QMessageBox.information(
                self,
                "Box OAuth",
                "Box auth cancelled: client ID is empty. Fill in the Box fields first.",
            )
            return

        if not redirect_uri:
            QtWidgets.QMessageBox.information(
                self,
                "Box OAuth",
                "Box auth cancelled: redirect URI is empty. Fill in the Box fields first.",
            )
            return

        parsed = urlparse(redirect_uri)
        host = str(parsed.hostname or "").strip().lower()
        if parsed.scheme not in {"http", "https"} or host not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            QtWidgets.QMessageBox.warning(
                self,
                "Box OAuth",
                "Annolid can only capture Box auth automatically for a loopback "
                "redirect URI such as http://localhost:8765/oauth/callback.",
            )
            return

        if not client_secret:
            QtWidgets.QMessageBox.information(
                self,
                "Box OAuth",
                "Box auth cancelled: client secret is empty. Fill in the Box fields first.",
            )
            return

        self.box_auth_button.setEnabled(False)
        self.box_auth_button.setText("Connecting Box…")

        def _run_flow() -> None:
            try:
                payload, _exit_code = complete_box_oauth_browser_flow(
                    client_id=client_id,
                    client_secret=client_secret,
                    redirect_uri=redirect_uri,
                    authorize_base_url=authorize_base_url or None,
                    persist=True,
                    open_browser=True,
                )
            except Exception as exc:
                payload = {"ok": False, "error": f"Failed Box OAuth flow: {exc}"}
            if not isinstance(payload, dict):
                payload = {"ok": False, "error": "Unexpected Box OAuth response."}
            try:
                self.boxAuthCompleted.emit(payload)
            except RuntimeError:
                return

        self._box_auth_thread = threading.Thread(
            target=_run_flow,
            name="BoxOAuthFlow",
            daemon=True,
        )
        self._box_auth_thread.start()

    def _on_box_auth_completed(self, payload: object) -> None:
        if getattr(self, "_closing", False):
            return
        data = payload if isinstance(payload, dict) else {}
        self.box_auth_button.setEnabled(True)
        self.box_auth_button.setText("Grant Box Access")
        ok = bool(data.get("ok", False))
        if ok:
            try:
                self._agent_config = load_config()
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                logger.debug(
                    "Could not reload agent config after Box OAuth completion",
                    exc_info=True,
                )
            QtWidgets.QMessageBox.information(
                self,
                "Box OAuth",
                "Box access granted and tokens saved.",
            )
            return

        error = str(data.get("error") or "Box OAuth failed.")
        details = str(data.get("error_description") or "").strip()
        if details:
            error = f"{error}\n\n{details}"
        QtWidgets.QMessageBox.warning(self, "Box OAuth", error)

    def _refresh_openai_codex_auth_status(self, provider: str) -> None:
        state = detect_openai_codex_auth_state()
        provider_payload = self._settings.setdefault(provider, {})
        provider_payload["auth"] = dict(state)
        self._set_openai_codex_auth_status(provider, state)

    def _set_openai_codex_auth_status(
        self, provider: str, state: Optional[Dict[str, Any]]
    ) -> None:
        label = self._provider_widgets.get(provider, {}).get("auth_status_label")
        if not isinstance(label, QtWidgets.QLabel):
            return
        state = dict(state or {})
        if bool(state.get("authenticated")):
            suffix = str(state.get("account_id_suffix") or "").strip()
            detail = f" account …{suffix}" if suffix else ""
            apply_status_label_tone(label, "success")
            label.setText(f"Local Codex OAuth detected.{detail}")
            return
        apply_status_label_tone(label, "muted")
        error = str(state.get("error") or "").strip()
        if error == "oauth_cli_kit_not_installed":
            label.setText(
                "Codex OAuth helper is not installed. Install `oauth_cli_kit` to enable auto-detection."
            )
            return
        if error:
            label.setText(f"Codex OAuth not detected yet: {error}")
            return
        label.setText(
            "Codex OAuth status will be detected automatically on Save, or check it now with Refresh."
        )

    def _fill_key_from_env(self, provider: str, edit: QtWidgets.QLineEdit) -> None:
        for env_name in self._provider_env_keys.get(provider, []):
            value = str(os.getenv(env_name) or "").strip()
            if value:
                self._cleared_api_key_providers.discard(provider)
                edit.setText(value)
                return

    def _on_api_key_text_changed(self, provider: str, text: str) -> None:
        if str(text or "").strip():
            self._cleared_api_key_providers.discard(provider)
        self._update_api_key_status(provider)

    def _clear_provider_api_key(self, provider: str) -> None:
        edit = self._api_key_inputs.get(provider)
        self._cleared_api_key_providers.add(provider)
        if edit is not None:
            edit.clear()
        self._update_api_key_status(provider)

    def _forget_saved_provider_api_key(self, provider: str) -> None:
        env_names = list(self._provider_env_keys.get(provider, []))
        if not env_names:
            return
        try:
            remove_global_env_vars(env_names)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Could not remove saved credentials",
                f"Failed to update {global_env_path()}.\n\n{exc}",
            )
            return
        clear_session_env_vars(env_names)
        self._dotenv_values = load_global_env_vars()
        self._cleared_api_key_providers.add(provider)
        edit = self._api_key_inputs.get(provider)
        if edit is not None:
            edit.clear()
        self._update_api_key_status(provider)

    def _resolve_initial_api_key(
        self, provider: str, provider_cfg: Dict[str, Any]
    ) -> str:
        return str(provider_cfg.get("api_key") or "").strip()

    def _build_provider_preview_settings(self, provider: str) -> Dict[str, Any]:
        preview = dict(self._settings)
        preview["provider_definitions"] = dict(self._provider_specs)
        block = dict(preview.get(provider) or {})
        state = self._provider_widgets.get(provider, {})
        base_url_edit = state.get("base_url_edit")
        if isinstance(base_url_edit, QtWidgets.QLineEdit):
            block["base_url"] = base_url_edit.text().strip()
        host_edit = (
            self.ollama_host_edit if provider == "ollama" else state.get("host_edit")
        )
        if isinstance(host_edit, QtWidgets.QLineEdit):
            block["host"] = host_edit.text().strip()
        cli_edit = state.get("cli_path_edit")
        if isinstance(cli_edit, QtWidgets.QLineEdit):
            block["cli_path"] = cli_edit.text().strip() or "codex"
        preview[provider] = block
        return preview

    def _update_api_key_status(self, provider: str) -> None:
        edit = self._api_key_inputs.get(provider)
        label = self._api_key_status_labels.get(provider)
        if edit is None or label is None:
            return
        entered = edit.text().strip()
        preview = self._build_provider_preview_settings(provider)
        status = inspect_provider_credential_status(
            preview,
            provider,
            dotenv_values=self._dotenv_values,
            session_key_override=entered,
        )
        forget_button = self._forget_key_buttons.get(provider)
        if forget_button is not None:
            forget_button.setVisible(bool(status.persisted_in_dotenv))
            forget_button.setEnabled(bool(status.persisted_in_dotenv))

        if not entered and provider in self._cleared_api_key_providers:
            apply_status_label_tone(label, "warning")
            if status.persisted_in_dotenv:
                label.setText(
                    "Cleared for this session (saved copy remains in ~/.annolid/.env; "
                    "use Forget Saved to delete permanently)."
                )
            else:
                label.setText("API key cleared for this session (click Save to apply).")
            return

        apply_status_label_tone(label, "success" if status.configured else "muted")
        label.setText(status.summary)

    @staticmethod
    def _set_env_if_present(name: str, value: str) -> None:
        text = str(value or "").strip()
        if text:
            os.environ[name] = text

    def _normalize_models(self, raw_models) -> List[str]:
        if isinstance(raw_models, str):
            raw_models = [raw_models]
        if not isinstance(raw_models, list):
            return []
        models: List[str] = []
        seen = set()
        for value in raw_models:
            model = str(value or "").strip()
            if not model or model in seen:
                continue
            seen.add(model)
            models.append(model)
        return models

    @QtCore.Slot()
    def _refresh_ollama_models(self) -> None:
        """Query the Ollama server asynchronously for available models."""
        self._start_provider_probe("ollama", action="models")

    def _start_provider_probe(self, provider: str, *, action: str) -> None:
        provider_key = str(provider or "").strip().lower()
        action_key = str(action or "test").strip().lower()
        preview = self._build_provider_preview_settings(provider_key)
        state = self._provider_widgets.get(provider_key, {})

        key_edit = state.get("key_edit")
        api_key: Optional[str] = None
        if isinstance(key_edit, QtWidgets.QLineEdit):
            typed = key_edit.text().strip()
            if typed:
                api_key = typed
            elif provider_key in self._cleared_api_key_providers:
                api_key = ""

        base_url: Optional[str] = None
        base_url_edit = state.get("base_url_edit")
        if isinstance(base_url_edit, QtWidgets.QLineEdit):
            base_url = base_url_edit.text().strip() or None

        host: Optional[str] = None
        if provider_key == "ollama":
            host = self.ollama_host_edit.text().strip() or "http://localhost:11434"
        else:
            host_edit = state.get("host_edit")
            if isinstance(host_edit, QtWidgets.QLineEdit):
                host = host_edit.text().strip() or None

        for btn in self._provider_probe_buttons.get(provider_key, []):
            btn.setEnabled(False)
        status_label = self._provider_status_labels.get(provider_key)
        if isinstance(status_label, QtWidgets.QLabel):
            apply_status_label_tone(status_label, "muted")
            status_label.setText(
                "Fetching models…" if action_key == "models" else "Testing connection…"
            )

        self._probe_dispatcher.start_probe(
            provider=provider_key,
            action=action_key,
            settings=preview,
            api_key=api_key,
            base_url=base_url,
            host=host,
        )

    def _on_provider_probe_finished(
        self,
        request_id: int,
        provider: str,
        action: str,
        payload: object,
    ) -> None:
        if self._closing:
            return
        if not self._probe_dispatcher.is_latest(request_id, provider, action):
            return
        for btn in self._provider_probe_buttons.get(provider, []):
            btn.setEnabled(True)

        data = payload if isinstance(payload, dict) else {}
        ok = bool(data.get("ok", False))
        message = str(
            data.get("message") or ("Connected." if ok else "Failed.")
        ).strip()
        models = [
            str(m).strip() for m in list(data.get("models") or []) if str(m).strip()
        ]

        if provider == "openai_codex" and isinstance(data.get("auth"), dict):
            self._settings.setdefault("openai_codex", {})["auth"] = dict(data["auth"])
            self._set_openai_codex_auth_status("openai_codex", data["auth"])
        elif provider == "codex_cli":
            self._refresh_codex_cli_status("codex_cli")
        elif provider == "antigravity_cli":
            self._refresh_antigravity_cli_status("antigravity_cli")

        if ok and models and action == "models":
            models_list = self._models_list_widget_for(provider)
            if models_list is not None:
                if provider == "ollama":
                    merged = models
                else:
                    existing = self._get_models_from_list(models_list)
                    merged = list(existing)
                    for item in models:
                        if item not in merged:
                            merged.append(item)
                self._set_models_list(models_list, merged)
                self._settings.setdefault(provider, {})["preferred_models"] = list(
                    merged
                )
                added_count = (
                    len(models) if provider == "ollama" else len(merged) - len(existing)
                )
                if provider == "ollama":
                    message = f"Loaded {len(models)} model(s) from Ollama."
                elif added_count > 0:
                    message = f"Fetched {len(models)} model(s) ({added_count} added)."
                else:
                    message = f"Fetched {len(models)} model(s) (all already listed)."

        status_label = self._provider_status_labels.get(provider)
        if isinstance(status_label, QtWidgets.QLabel):
            apply_status_label_tone(status_label, "success" if ok else "error")
            status_label.setText(message)

    def _models_list_widget_for(self, provider: str) -> Optional[QtWidgets.QListWidget]:
        if provider == "ollama":
            editor = getattr(self, "ollama_models_list", None)
        else:
            editor = self._provider_widgets.get(provider, {}).get("models_list")
        if isinstance(editor, dict):
            widget = editor.get("list")
            if isinstance(widget, QtWidgets.QListWidget):
                return widget
        return None

    def get_settings(self) -> Dict:
        return self._settings

    def _validate_endpoint_fields(self) -> bool:
        """Validate user-edited HTTP(S) host/base URL fields before persisting."""
        raw_ollama_host = self.ollama_host_edit.text().strip()
        if raw_ollama_host:
            _clean, err = validate_http_endpoint_url(raw_ollama_host)
            if err:
                self._focus_provider_tab("ollama")
                self.ollama_host_edit.setFocus()
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid Ollama Server URL",
                    f"Ollama Server URL is invalid: {err}",
                )
                return False

        for provider, spec in self._provider_specs.items():
            if provider == "ollama":
                continue
            state = self._provider_widgets.get(provider, {})
            label = str(spec.get("label") or provider.title())
            host_edit = state.get("host_edit")
            if isinstance(host_edit, QtWidgets.QLineEdit):
                raw_host = host_edit.text().strip()
                if raw_host:
                    _clean, err = validate_http_endpoint_url(raw_host)
                    if err:
                        self._focus_provider_tab(provider)
                        host_edit.setFocus()
                        QtWidgets.QMessageBox.warning(
                            self,
                            f"Invalid {label} Server URL",
                            f"{label} Server URL is invalid: {err}",
                        )
                        return False
            base_url_edit = state.get("base_url_edit")
            if isinstance(base_url_edit, QtWidgets.QLineEdit):
                raw_url = base_url_edit.text().strip()
                if raw_url:
                    _clean, err = validate_http_endpoint_url(raw_url)
                    if err:
                        self._focus_provider_tab(provider)
                        base_url_edit.setFocus()
                        QtWidgets.QMessageBox.warning(
                            self,
                            f"Invalid {label} Base URL",
                            f"{label} Base URL is invalid: {err}",
                        )
                        return False

        box_edit = getattr(self, "box_authorize_base_url_edit", None)
        if isinstance(box_edit, QtWidgets.QLineEdit):
            raw_box_url = box_edit.text().strip()
            if raw_box_url:
                _clean, err = validate_http_endpoint_url(raw_box_url)
                if err:
                    self.focus_tab("agent_runtime")
                    box_edit.setFocus()
                    QtWidgets.QMessageBox.warning(
                        self,
                        "Invalid Box Auth Host",
                        f"Box auth host is invalid: {err}",
                    )
                    return False
        return True

    def accept(self) -> None:  # type: ignore[override]
        if not self._validate_endpoint_fields():
            return
        self._closing = True
        updated = dict(self._settings)

        ollama_default_host = str(
            (self._provider_specs.get("ollama", {}) or {}).get("host_default")
            or "http://localhost:11434"
        )
        updated["ollama"] = {
            "host": self.ollama_host_edit.text().strip() or ollama_default_host,
            "preferred_models": self._get_models_with_selected_first(
                self.ollama_models_list["list"]
            ),
        }
        persistent_env_values: Dict[str, str] = {}
        env_keys_to_remove: List[str] = []
        provider_defs_out: Dict[str, Dict[str, Any]] = {}
        for provider, spec in self._provider_specs.items():
            kind = str(spec.get("kind") or "openai_compat").strip().lower()
            if kind not in _VALID_PROVIDER_KINDS:
                kind = "openai_compat"
            if provider == "ollama":
                provider_defs_out[provider] = {
                    "label": str(spec.get("label") or "Ollama"),
                    "kind": "ollama",
                    "env_keys": [
                        str(v).strip() for v in list(spec.get("env_keys", []) or [])
                    ],
                    "api_key_env": [
                        str(v).strip() for v in list(spec.get("api_key_env", []) or [])
                    ],
                    "base_url_default": str(spec.get("base_url_default") or "").strip(),
                    "base_url_env": str(spec.get("base_url_env") or "").strip(),
                    "host_default": str(spec.get("host_default") or "").strip(),
                    "model_placeholder": str(
                        spec.get("model_placeholder") or "Type model name and press Add"
                    ),
                }
                continue
            provider_state = self._provider_widgets.get(provider, {})
            provider_payload: Dict[str, Any] = {}
            model_editor = provider_state.get("models_list")
            if isinstance(model_editor, dict):
                model_list = model_editor.get("list")
                if isinstance(model_list, QtWidgets.QListWidget):
                    provider_payload["preferred_models"] = (
                        self._get_models_with_selected_first(model_list)
                    )

            host_edit = provider_state.get("host_edit")
            if kind == "ollama" and isinstance(host_edit, QtWidgets.QLineEdit):
                default_host = str(spec.get("host_default") or "http://localhost:11434")
                provider_payload["host"] = host_edit.text().strip() or default_host

            base_url_edit = provider_state.get("base_url_edit")
            if kind in {
                "openai_compat",
                "openai_codex",
                "anthropic",
                "gemini",
            } and isinstance(base_url_edit, QtWidgets.QLineEdit):
                default_base_url = str(spec.get("base_url_default") or "").strip()
                provider_payload["base_url"] = (
                    base_url_edit.text().strip() or default_base_url
                )
            reasoning_combo = provider_state.get("reasoning_effort_combo")
            if isinstance(reasoning_combo, QtWidgets.QComboBox):
                effort_value = normalize_reasoning_effort(reasoning_combo.currentData())
                if effort_value:
                    provider_payload["reasoning_effort"] = effort_value
            if kind == "openai_codex":
                transport_combo = provider_state.get("transport_combo")
                if isinstance(transport_combo, QtWidgets.QComboBox):
                    transport = (
                        str(transport_combo.currentData() or "auto").strip().lower()
                    )
                    if transport in {"auto", "sse", "websocket"}:
                        provider_payload["transport"] = transport
                auth_state = detect_openai_codex_auth_state()
                provider_payload["auth"] = auth_state
                self._set_openai_codex_auth_status(provider, auth_state)
            if kind == "codex_cli":
                cli_path_edit = provider_state.get("cli_path_edit")
                if isinstance(cli_path_edit, QtWidgets.QLineEdit):
                    cli_path = cli_path_edit.text().strip()
                    if cli_path and cli_path != "codex":
                        provider_payload["cli_path"] = cli_path
            if kind == "antigravity_cli":
                cli_path_edit = provider_state.get("cli_path_edit")
                if isinstance(cli_path_edit, QtWidgets.QLineEdit):
                    cli_path = cli_path_edit.text().strip()
                    if cli_path and cli_path != "agy":
                        provider_payload["cli_path"] = cli_path

            updated[provider] = provider_payload

            key_edit = provider_state.get("key_edit")
            key_value = (
                key_edit.text().strip()
                if isinstance(key_edit, QtWidgets.QLineEdit)
                else ""
            )
            if kind not in {"openai_codex", "codex_cli", "antigravity_cli", "ollama"}:
                key_envs = self._spec_api_key_envs(spec)
                was_cleared = (
                    provider in self._cleared_api_key_providers
                    or bool(self._initial_api_keys.get(provider))
                ) and not key_value
                for env_name in key_envs:
                    env_key = str(env_name).strip()
                    if not env_key:
                        continue
                    if key_value:
                        mark_session_env_var_active(env_key)
                        self._set_env_if_present(env_key, key_value)
                        if self.persist_env_checkbox.isChecked():
                            persistent_env_values[env_key] = key_value
                    elif was_cleared:
                        clear_session_env_vars([env_key])
                        if self.persist_env_checkbox.isChecked():
                            env_keys_to_remove.append(env_key)
            base_url_env = str(spec.get("base_url_env") or "").strip()
            if (
                kind in {"openai_compat", "openai_codex", "anthropic", "gemini"}
                and isinstance(base_url_edit, QtWidgets.QLineEdit)
                and base_url_env
            ):
                default_url = str(spec.get("base_url_default") or "").strip()
                base_url_value = base_url_edit.text().strip() or default_url
                is_custom_base = bool(
                    base_url_value
                    and base_url_value.rstrip("/") != default_url.rstrip("/")
                )
                already_configured = bool(
                    os.getenv(base_url_env) or self._dotenv_values.get(base_url_env)
                )
                if is_custom_base or already_configured:
                    mark_session_env_var_active(base_url_env)
                    self._set_env_if_present(base_url_env, base_url_value)
                    if (
                        base_url_value
                        and is_custom_base
                        and self.persist_env_checkbox.isChecked()
                    ):
                        persistent_env_values[base_url_env] = base_url_value
            provider_defs_out[provider] = {
                "label": str(spec.get("label") or provider.title()),
                "kind": kind,
                "env_keys": [
                    str(v).strip() for v in list(spec.get("env_keys", []) or [])
                ],
                "api_key_env": [
                    str(v).strip() for v in list(spec.get("api_key_env", []) or [])
                ],
                "base_url_default": str(spec.get("base_url_default") or "").strip(),
                "base_url_env": base_url_env,
                "host_default": str(spec.get("host_default") or "").strip(),
                "model_placeholder": str(
                    spec.get("model_placeholder") or "Type model name and press Add"
                ),
            }
            if kind == "openai_codex" and spec.get("transport_default"):
                provider_defs_out[provider]["transport_default"] = str(
                    spec.get("transport_default")
                ).strip()
        updated["provider_definitions"] = provider_defs_out

        active_provider = (
            str(
                self.active_provider_combo.currentData()
                or updated.get("provider")
                or ""
            )
            .strip()
            .lower()
        )
        if active_provider and active_provider in provider_defs_out:
            updated["provider"] = active_provider
            models_for_provider = list(
                (updated.get(active_provider) or {}).get("preferred_models", []) or []
            )
            models_widget = self._models_list_widget_for(active_provider)
            user_selected_model = bool(
                models_widget is not None and models_widget.selectedItems()
            )
            prev_last = str(
                (updated.get("last_models") or {}).get(active_provider) or ""
            ).strip()
            if models_for_provider and (
                user_selected_model
                or not prev_last
                or prev_last not in models_for_provider
            ):
                updated.setdefault("last_models", {})
                updated["last_models"][active_provider] = str(
                    models_for_provider[0]
                ).strip()

        updated["agent"] = collect_agent_runtime_settings(
            self, updated.get("agent") or {}
        )
        persist_agent_config_from_dialog(self, save_fn=save_config)

        self._tts_settings = self._collect_current_tts_form()
        save_tts_settings(self._tts_settings)
        if self.persist_env_checkbox.isChecked():
            try:
                if env_keys_to_remove:
                    remove_global_env_vars(env_keys_to_remove)
                if persistent_env_values:
                    persist_global_env_vars(persistent_env_values)
            except OSError as exc:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Could not persist credentials",
                    f"Failed to update {global_env_path()}.\n\n{exc}",
                )
        self._settings = updated
        super().accept()
