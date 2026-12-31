"""Provider tab layout, CLI/API-key control builders, and model-list editor mixin for ``LLMSettingsDialog``."""

from __future__ import annotations

import shutil
from typing import Any, Dict, List, Optional

from qtpy import QtWidgets

from annolid.gui.widgets.llm_agent_runtime_tab import build_agent_runtime_tab
from annolid.gui.widgets.llm_provider_dialogs import AddProviderDialog
from annolid.gui.widgets.llm_tts_tab import build_tts_tab
from annolid.gui.widgets.settings_ui_shared import (
    apply_status_label_tone,
    create_scrollable_form_tab,
    make_hint_label,
)
from annolid.utils.llm_provider_catalog import (
    resolve_antigravity_cli_executable,
)
from annolid.utils.llm_settings import (
    global_env_path,
    normalize_reasoning_effort,
)

__all__ = ["LLMSettingsProviderTabsMixin"]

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


class LLMSettingsProviderTabsMixin:
    """Construct provider/runtime/TTS tabs, API key & CLI controls, and model list editors."""

    def _create_scrollable_form_tab(
        self,
    ) -> tuple[QtWidgets.QScrollArea, QtWidgets.QWidget, QtWidgets.QFormLayout]:
        return create_scrollable_form_tab(parent=self)

    def _build_ollama_tab(self) -> None:
        tab_widget, _content_widget, layout = self._create_scrollable_form_tab()
        self._ollama_tab_widget = tab_widget
        spec = self._provider_specs.get("ollama", {})
        ollama_cfg = dict(self._settings.get("ollama", {}) or {})
        default_host = str(spec.get("host_default") or "http://localhost:11434")

        self.ollama_host_edit = QtWidgets.QLineEdit(
            str(ollama_cfg.get("host") or default_host)
        )
        layout.addRow("Server URL:", self.ollama_host_edit)

        self.ollama_models_list = self._create_model_list_editor(
            ollama_cfg.get("preferred_models", []),
            placeholder=str(
                spec.get("model_placeholder")
                or "Type model name (e.g. qwen3-vl) and press Add"
            ),
        )
        layout.addRow("Preferred models:", self.ollama_models_list["container"])

        actions_row = QtWidgets.QWidget(self)
        actions_layout = QtWidgets.QHBoxLayout(actions_row)
        actions_layout.setContentsMargins(0, 0, 0, 0)
        actions_layout.setSpacing(6)
        test_button = QtWidgets.QPushButton("Test Connection", actions_row)
        test_button.clicked.connect(
            lambda _checked=False: self._start_provider_probe("ollama", action="test")
        )
        refresh_button = QtWidgets.QPushButton("Refresh from Ollama", actions_row)
        refresh_button.clicked.connect(self._refresh_ollama_models)
        actions_layout.addWidget(test_button)
        actions_layout.addWidget(refresh_button)
        actions_layout.addStretch(1)
        layout.addRow("Connection:", actions_row)

        probe_status = make_hint_label("", self, font_size_px=None)
        layout.addRow("", probe_status)
        self._provider_status_labels["ollama"] = probe_status
        self._provider_probe_buttons["ollama"] = [test_button, refresh_button]

        self._tabs.addTab(tab_widget, str(spec.get("label") or "Ollama"))

    def _build_openai_tab(self) -> None:
        self._build_provider_tab("openai")

    def _build_openrouter_tab(self) -> None:
        self._build_provider_tab("openrouter")

    def _build_gemini_tab(self) -> None:
        self._build_provider_tab("gemini")

    def _build_provider_tab(
        self, provider: str, *, insert_before_utility: bool = False
    ) -> None:
        spec = self._provider_specs.get(provider)
        if not spec:
            return
        tab_widget, _content_widget, layout = self._create_scrollable_form_tab()
        provider_cfg = dict(self._settings.get(provider, {}) or {})
        kind = str(spec.get("kind") or "openai_compat").strip().lower()
        if kind not in _VALID_PROVIDER_KINDS:
            kind = "openai_compat"
        self._provider_widgets.setdefault(provider, {})["tab_widget"] = tab_widget
        key_edit: Optional[QtWidgets.QLineEdit] = None
        host_edit: Optional[QtWidgets.QLineEdit] = None
        cli_path_edit: Optional[QtWidgets.QLineEdit] = None
        transport_combo: Optional[QtWidgets.QComboBox] = None

        if kind == "openai_codex":
            self._add_openai_codex_auth_controls(
                layout,
                provider=provider,
                provider_cfg=provider_cfg,
            )
        elif kind == "codex_cli":
            cli_path_edit = self._add_codex_cli_controls(
                layout,
                provider=provider,
                provider_cfg=provider_cfg,
            )
        elif kind == "antigravity_cli":
            cli_path_edit = self._add_antigravity_cli_controls(
                layout,
                provider=provider,
                provider_cfg=provider_cfg,
            )
        elif kind == "ollama":
            default_host = str(spec.get("host_default") or "http://localhost:11434")
            host_edit = QtWidgets.QLineEdit(
                str(provider_cfg.get("host") or default_host)
            )
            layout.addRow("Server URL:", host_edit)
        else:
            key_edit = self._add_api_key_controls(
                layout,
                provider=provider,
                initial_value=self._resolve_initial_api_key(provider, provider_cfg),
            )
        self._provider_widgets.setdefault(provider, {})["key_edit"] = key_edit
        self._provider_widgets.setdefault(provider, {})["host_edit"] = host_edit
        self._provider_widgets.setdefault(provider, {})["cli_path_edit"] = cli_path_edit

        base_url_edit: Optional[QtWidgets.QLineEdit] = None
        if kind in {"openai_compat", "openai_codex", "anthropic", "gemini"}:
            default_base_url = str(spec.get("base_url_default") or "").strip()
            base_url_edit = QtWidgets.QLineEdit(
                str(provider_cfg.get("base_url") or default_base_url)
            )
            layout.addRow("Base URL:", base_url_edit)
            if key_edit is not None:
                base_url_edit.textChanged.connect(
                    lambda _text, p=provider: self._update_api_key_status(p)
                )
        self._provider_widgets.setdefault(provider, {})["base_url_edit"] = base_url_edit
        if key_edit is not None:
            self._update_api_key_status(provider)

        reasoning_combo: Optional[QtWidgets.QComboBox] = None
        if kind in {"openai_compat", "gemini", "openai_codex", "antigravity_cli"}:
            reasoning_combo = QtWidgets.QComboBox(self)
            for label_text, effort_val in (
                ("Default (model default)", ""),
                ("None", "none"),
                ("Minimal", "minimal"),
                ("Low", "low"),
                ("Medium", "medium"),
                ("High", "high"),
                ("Extra High (xhigh)", "xhigh"),
            ):
                reasoning_combo.addItem(label_text, effort_val)
            current_effort = normalize_reasoning_effort(
                provider_cfg.get("reasoning_effort")
            )
            r_idx = reasoning_combo.findData(current_effort)
            reasoning_combo.setCurrentIndex(r_idx if r_idx >= 0 else 0)
            layout.addRow("Reasoning effort:", reasoning_combo)
        self._provider_widgets.setdefault(provider, {})["reasoning_effort_combo"] = (
            reasoning_combo
        )

        if kind == "openai_codex":
            transport_combo = QtWidgets.QComboBox(self)
            transport_combo.addItem("Auto (default)", "auto")
            transport_combo.addItem("SSE (HTTP streaming)", "sse")
            transport_combo.addItem("WebSocket", "websocket")
            current_transport = (
                str(
                    provider_cfg.get("transport")
                    or spec.get("transport_default")
                    or "auto"
                )
                .strip()
                .lower()
            )
            t_idx = transport_combo.findData(current_transport)
            transport_combo.setCurrentIndex(t_idx if t_idx >= 0 else 0)
            layout.addRow("Transport:", transport_combo)
        self._provider_widgets.setdefault(provider, {})["transport_combo"] = (
            transport_combo
        )

        models_list = self._create_model_list_editor(
            provider_cfg.get("preferred_models", []),
            placeholder=str(
                spec.get("model_placeholder", "Type model name and press Add")
            ),
        )
        layout.addRow("Preferred models:", models_list["container"])
        self._provider_widgets.setdefault(provider, {})["models_list"] = models_list

        probe_row = QtWidgets.QWidget(self)
        probe_layout = QtWidgets.QHBoxLayout(probe_row)
        probe_layout.setContentsMargins(0, 0, 0, 0)
        probe_layout.setSpacing(6)
        probe_buttons: List[QtWidgets.QPushButton] = []

        test_button = QtWidgets.QPushButton("Test Connection", probe_row)
        test_button.clicked.connect(
            lambda _checked=False, p=provider: self._start_provider_probe(
                p, action="test"
            )
        )
        probe_layout.addWidget(test_button)
        probe_buttons.append(test_button)

        if kind in {"openai_compat", "anthropic", "gemini", "ollama"}:
            fetch_button = QtWidgets.QPushButton("Fetch Models", probe_row)
            fetch_button.clicked.connect(
                lambda _checked=False, p=provider: self._start_provider_probe(
                    p, action="models"
                )
            )
            probe_layout.addWidget(fetch_button)
            probe_buttons.append(fetch_button)

        probe_layout.addStretch(1)
        layout.addRow("Connection:", probe_row)

        probe_status = make_hint_label("", self, font_size_px=None)
        layout.addRow("", probe_status)
        self._provider_status_labels[provider] = probe_status
        self._provider_probe_buttons[provider] = probe_buttons

        # Backward-compatible widget aliases used in tests/callers.
        setattr(self, f"{provider}_key_edit", key_edit)
        setattr(self, f"{provider}_models_list", models_list)
        if base_url_edit is not None:
            setattr(self, f"{provider}_base_url_edit", base_url_edit)
        if reasoning_combo is not None:
            setattr(self, f"{provider}_reasoning_effort_combo", reasoning_combo)
        if transport_combo is not None:
            setattr(self, f"{provider}_transport_combo", transport_combo)

        if provider not in _BUILTIN_PROVIDERS:
            remove_button = QtWidgets.QPushButton("Remove Provider")
            remove_button.clicked.connect(
                lambda _checked=False, p=provider: self._remove_provider_tab(p)
            )
            layout.addRow(remove_button)

        label = str(spec.get("label") or provider.title())
        insert_idx = -1
        if insert_before_utility and self._agent_runtime_tab_widget is not None:
            insert_idx = self._tabs.indexOf(self._agent_runtime_tab_widget)
        if insert_idx >= 0:
            self._tabs.insertTab(insert_idx, tab_widget, label)
        else:
            self._tabs.addTab(tab_widget, label)

    def _build_tts_tab(self) -> None:
        build_tts_tab(self)

    def _build_agent_runtime_tab(self) -> None:
        build_agent_runtime_tab(self)

    def _add_provider_dialog(self) -> None:
        dialog = AddProviderDialog(
            self,
            existing_providers=self._provider_specs.keys(),
        )
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        result = dialog.get_result()
        if result is None:
            return
        provider, spec, starter_models = result
        self._provider_specs[provider] = dict(spec)
        self._provider_env_keys[provider] = self._spec_api_key_envs(spec)
        provider_entry: Dict[str, Any] = {}
        if spec.get("kind") == "ollama":
            if spec.get("host_default"):
                provider_entry["host"] = str(spec["host_default"])
        elif spec.get("base_url_default"):
            provider_entry["base_url"] = str(spec["base_url_default"])
        if starter_models:
            provider_entry["preferred_models"] = list(starter_models)
        self._settings[provider] = provider_entry
        self._build_provider_tab(provider, insert_before_utility=True)
        self._rebuild_active_provider_combo()
        self._focus_provider_tab(provider)

    def _remove_provider_tab(self, provider: str) -> None:
        if provider in _BUILTIN_PROVIDERS:
            return
        index_to_remove = -1
        for idx in range(self._tabs.count()):
            if self._tabs.widget(idx) is self._provider_widgets.get(provider, {}).get(
                "tab_widget"
            ):
                index_to_remove = idx
                break
        if index_to_remove >= 0:
            page = self._tabs.widget(index_to_remove)
            self._tabs.removeTab(index_to_remove)
            if page is not None:
                page.deleteLater()
        self._provider_widgets.pop(provider, None)
        self._provider_specs.pop(provider, None)
        self._provider_env_keys.pop(provider, None)
        self._api_key_inputs.pop(provider, None)
        self._api_key_status_labels.pop(provider, None)
        self._forget_key_buttons.pop(provider, None)
        self._provider_status_labels.pop(provider, None)
        self._provider_probe_buttons.pop(provider, None)
        self._initial_api_keys.pop(provider, None)
        self._cleared_api_key_providers.discard(provider)
        self._settings.pop(provider, None)
        current_active = (
            str(self.active_provider_combo.currentData() or "").strip().lower()
        )
        next_active = "ollama" if current_active == provider else current_active
        self._rebuild_active_provider_combo(selected_provider=next_active)

    def _add_api_key_controls(
        self,
        layout: QtWidgets.QFormLayout,
        *,
        provider: str,
        initial_value: str = "",
    ) -> QtWidgets.QLineEdit:
        row_widget = QtWidgets.QWidget(self)
        row_layout = QtWidgets.QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)

        initial_text = str(initial_value or "").strip()
        self._initial_api_keys[provider] = initial_text
        key_edit = QtWidgets.QLineEdit(initial_text)
        key_edit.setEchoMode(QtWidgets.QLineEdit.Password)
        key_edit.setPlaceholderText("Paste API key (or leave blank to use env var)")
        key_edit.setClearButtonEnabled(True)
        row_layout.addWidget(key_edit, 1)

        show_button = QtWidgets.QToolButton(row_widget)
        show_button.setText("Show")
        show_button.setCheckable(True)
        show_button.toggled.connect(
            lambda checked, edit=key_edit: edit.setEchoMode(
                QtWidgets.QLineEdit.Normal if checked else QtWidgets.QLineEdit.Password
            )
        )
        row_layout.addWidget(show_button, 0)

        env_button = QtWidgets.QToolButton(row_widget)
        env_button.setText("Use Env")
        env_button.setToolTip("Load the current environment variable into this field")
        env_button.clicked.connect(
            lambda _checked=False, p=provider, edit=key_edit: self._fill_key_from_env(
                p, edit
            )
        )
        row_layout.addWidget(env_button, 0)

        clear_button = QtWidgets.QToolButton(row_widget)
        clear_button.setText("Clear")
        clear_button.setToolTip("Clear this API key for the current session")
        clear_button.clicked.connect(
            lambda _checked=False, p=provider: self._clear_provider_api_key(p)
        )
        row_layout.addWidget(clear_button, 0)

        forget_button = QtWidgets.QToolButton(row_widget)
        forget_button.setText("Forget Saved")
        forget_button.setToolTip(
            f"Remove saved credentials for this provider from {global_env_path()}"
        )
        forget_button.clicked.connect(
            lambda _checked=False, p=provider: self._forget_saved_provider_api_key(p)
        )
        row_layout.addWidget(forget_button, 0)

        layout.addRow("API key:", row_widget)
        status_label = make_hint_label("", self, font_size_px=None)
        layout.addRow("", status_label)

        self._api_key_inputs[provider] = key_edit
        self._api_key_status_labels[provider] = status_label
        self._forget_key_buttons[provider] = forget_button
        key_edit.textChanged.connect(
            lambda text, p=provider: self._on_api_key_text_changed(p, text)
        )
        self._update_api_key_status(provider)
        return key_edit

    def _add_codex_cli_controls(
        self,
        layout: QtWidgets.QFormLayout,
        *,
        provider: str,
        provider_cfg: Dict[str, Any],
    ) -> QtWidgets.QLineEdit:
        cli_path = str(provider_cfg.get("cli_path") or "codex").strip() or "codex"
        cli_path_edit = QtWidgets.QLineEdit(cli_path, self)
        cli_path_edit.setPlaceholderText("codex")
        layout.addRow("CLI executable:", cli_path_edit)

        row_widget = QtWidgets.QWidget(self)
        row_layout = QtWidgets.QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)

        status_label = make_hint_label("", row_widget, font_size_px=None)
        row_layout.addWidget(status_label, 1)

        refresh_button = QtWidgets.QToolButton(row_widget)
        refresh_button.setText("Refresh")
        refresh_button.clicked.connect(
            lambda _checked=False, p=provider: self._refresh_codex_cli_status(p)
        )
        row_layout.addWidget(refresh_button, 0)

        layout.addRow("CLI status:", row_widget)
        self._provider_widgets.setdefault(provider, {})["cli_status_label"] = (
            status_label
        )
        self._provider_widgets.setdefault(provider, {})["cli_path_edit"] = cli_path_edit
        cli_path_edit.textChanged.connect(
            lambda _text, p=provider: self._refresh_codex_cli_status(p)
        )
        self._refresh_codex_cli_status(provider)
        return cli_path_edit

    def _refresh_codex_cli_status(self, provider: str) -> None:
        state = self._provider_widgets.get(provider, {})
        label = state.get("cli_status_label")
        edit = state.get("cli_path_edit")
        if not isinstance(label, QtWidgets.QLabel):
            return
        cli_cmd = (
            edit.text().strip() if isinstance(edit, QtWidgets.QLineEdit) else ""
        ) or "codex"
        resolved = shutil.which(cli_cmd)
        if resolved:
            apply_status_label_tone(label, "success")
            label.setText(f"Codex CLI found at {resolved}")
        else:
            apply_status_label_tone(label, "warning")
            label.setText(
                f"Executable '{cli_cmd}' not found on PATH. Install Codex CLI or set full path."
            )

    def _add_antigravity_cli_controls(
        self,
        layout: QtWidgets.QFormLayout,
        *,
        provider: str,
        provider_cfg: Dict[str, Any],
    ) -> QtWidgets.QLineEdit:
        cli_path = str(provider_cfg.get("cli_path") or "agy").strip() or "agy"
        cli_path_edit = QtWidgets.QLineEdit(cli_path, self)
        cli_path_edit.setPlaceholderText("agy")
        layout.addRow("CLI executable:", cli_path_edit)

        row_widget = QtWidgets.QWidget(self)
        row_layout = QtWidgets.QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)

        status_label = make_hint_label("", row_widget, font_size_px=None)
        row_layout.addWidget(status_label, 1)

        refresh_button = QtWidgets.QToolButton(row_widget)
        refresh_button.setText("Refresh")
        refresh_button.clicked.connect(
            lambda _checked=False, p=provider: self._refresh_antigravity_cli_status(p)
        )
        row_layout.addWidget(refresh_button, 0)

        layout.addRow("CLI / account:", row_widget)
        self._provider_widgets.setdefault(provider, {})["cli_status_label"] = (
            status_label
        )
        self._provider_widgets.setdefault(provider, {})["cli_path_edit"] = cli_path_edit
        cli_path_edit.textChanged.connect(
            lambda _text, p=provider: self._refresh_antigravity_cli_status(p)
        )
        self._refresh_antigravity_cli_status(provider)
        return cli_path_edit

    def _refresh_antigravity_cli_status(self, provider: str) -> None:
        state = self._provider_widgets.get(provider, {})
        label = state.get("cli_status_label")
        edit = state.get("cli_path_edit")
        if not isinstance(label, QtWidgets.QLabel):
            return
        cli_cmd = (
            edit.text().strip() if isinstance(edit, QtWidgets.QLineEdit) else ""
        ) or "agy"
        resolved = resolve_antigravity_cli_executable(cli_cmd)
        if resolved:
            apply_status_label_tone(label, "success")
            label.setText(
                f"Antigravity CLI ready at {resolved} (uses your Antigravity account; no API key required)"
            )
        else:
            apply_status_label_tone(label, "warning")
            label.setText(
                f"Executable '{cli_cmd}' not found. Install Antigravity CLI (`agy`) or set full path."
            )

    def _add_openai_codex_auth_controls(
        self,
        layout: QtWidgets.QFormLayout,
        *,
        provider: str,
        provider_cfg: Dict[str, Any],
    ) -> None:
        row_widget = QtWidgets.QWidget(self)
        row_layout = QtWidgets.QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)

        status_label = make_hint_label("", row_widget, font_size_px=None)
        row_layout.addWidget(status_label, 1)

        refresh_button = QtWidgets.QToolButton(row_widget)
        refresh_button.setText("Refresh")
        refresh_button.clicked.connect(
            lambda _checked=False, p=provider: self._refresh_openai_codex_auth_status(p)
        )
        row_layout.addWidget(refresh_button, 0)

        layout.addRow("Authentication:", row_widget)
        layout.addRow(
            "",
            make_hint_label(
                "Annolid auto-detects local Codex OAuth credentials and stores only "
                "non-secret status metadata.",
                self,
                font_size_px=None,
            ),
        )

        self._provider_widgets.setdefault(provider, {})["auth_status_label"] = (
            status_label
        )
        cached_state = dict(provider_cfg.get("auth") or {})
        self._set_openai_codex_auth_status(provider, cached_state)

    def _create_model_list_editor(
        self, initial_models, *, placeholder: str
    ) -> Dict[str, QtWidgets.QWidget]:
        container = QtWidgets.QWidget(self)
        container.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum
        )
        root = QtWidgets.QVBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        model_input = QtWidgets.QLineEdit(container)
        model_input.setPlaceholderText(placeholder)
        add_button = QtWidgets.QPushButton("Add", container)
        row.addWidget(model_input, 1)
        row.addWidget(add_button)
        root.addLayout(row)

        models_list = QtWidgets.QListWidget(container)
        models_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        models_list.setAlternatingRowColors(True)
        models_list.setUniformItemSizes(True)
        models_list.setMinimumHeight(84)
        models_list.setMaximumHeight(132)
        models_list.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred
        )
        root.addWidget(models_list)

        controls_row = QtWidgets.QHBoxLayout()
        controls_row.setContentsMargins(0, 0, 0, 0)
        remove_button = QtWidgets.QPushButton("Remove", container)
        up_button = QtWidgets.QPushButton("Up", container)
        down_button = QtWidgets.QPushButton("Down", container)
        clear_button = QtWidgets.QPushButton("Clear", container)
        controls_row.addWidget(remove_button)
        controls_row.addWidget(up_button)
        controls_row.addWidget(down_button)
        controls_row.addWidget(clear_button)
        controls_row.addStretch(1)
        root.addLayout(controls_row)

        self._set_models_list(models_list, self._normalize_models(initial_models))

        add_button.clicked.connect(
            lambda: self._add_model_from_input(models_list, model_input)
        )
        model_input.returnPressed.connect(
            lambda: self._add_model_from_input(models_list, model_input)
        )
        remove_button.clicked.connect(lambda: self._remove_selected_models(models_list))
        up_button.clicked.connect(lambda: self._move_selected_models(models_list, -1))
        down_button.clicked.connect(lambda: self._move_selected_models(models_list, 1))
        clear_button.clicked.connect(models_list.clear)

        return {
            "container": container,
            "list": models_list,
            "input": model_input,
        }

    def _set_models_list(
        self, models_list: QtWidgets.QListWidget, models: List[str]
    ) -> None:
        models_list.clear()
        for model in models:
            models_list.addItem(model)

    def _get_models_from_list(self, models_list: QtWidgets.QListWidget) -> List[str]:
        out: List[str] = []
        for idx in range(models_list.count()):
            text = models_list.item(idx).text().strip()
            if text and text not in out:
                out.append(text)
        return out

    def _get_models_with_selected_first(
        self, models_list: QtWidgets.QListWidget
    ) -> List[str]:
        models = self._get_models_from_list(models_list)
        if not models:
            return models
        selected = models_list.selectedItems()
        if not selected:
            current = models_list.currentItem()
            selected = [current] if current is not None else []
        if not selected:
            return models
        selected_text = str(selected[0].text() or "").strip()
        if not selected_text or selected_text not in models:
            return models
        return [selected_text] + [m for m in models if m != selected_text]

    def _provider_for_current_tab(self) -> Optional[str]:
        current_tab = self._tabs.currentWidget()
        if current_tab is None:
            return None
        if current_tab is getattr(self, "_ollama_tab_widget", None):
            return "ollama"
        for provider, payload in self._provider_widgets.items():
            if payload.get("tab_widget") is current_tab:
                return str(provider or "").strip().lower() or None
        return None

    def _add_model_from_input(
        self, models_list: QtWidgets.QListWidget, model_input: QtWidgets.QLineEdit
    ) -> None:
        model = model_input.text().strip()
        if not model:
            return
        for idx in range(models_list.count()):
            if models_list.item(idx).text().strip() == model:
                models_list.setCurrentRow(idx)
                model_input.clear()
                return
        models_list.addItem(model)
        models_list.setCurrentRow(models_list.count() - 1)
        model_input.clear()

    def _remove_selected_models(self, models_list: QtWidgets.QListWidget) -> None:
        rows = sorted(
            {idx.row() for idx in models_list.selectedIndexes()}, reverse=True
        )
        for row in rows:
            models_list.takeItem(row)

    def _move_selected_models(
        self, models_list: QtWidgets.QListWidget, offset: int
    ) -> None:
        if offset == 0:
            return
        count = models_list.count()
        if count <= 1:
            return
        selected_rows = sorted({idx.row() for idx in models_list.selectedIndexes()})
        if not selected_rows:
            return
        if offset < 0:
            if selected_rows[0] == 0:
                return
            iterator = selected_rows
        else:
            if selected_rows[-1] >= count - 1:
                return
            iterator = list(reversed(selected_rows))
        for row in iterator:
            item = models_list.takeItem(row)
            if item is None:
                continue
            new_row = row + offset
            models_list.insertItem(new_row, item)
            item.setSelected(True)
