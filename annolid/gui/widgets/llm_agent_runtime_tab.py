"""Agent Runtime, Skills, Integrations, and Auto-Update tab for LLMSettingsDialog."""

from __future__ import annotations

import os
from typing import Any, Callable, Dict

from qtpy import QtCore, QtWidgets

from annolid.gui.widgets.settings_ui_shared import (
    create_scrollable_vbox_tab,
    make_hint_label,
    make_section_group,
)
from annolid.infrastructure.agent_config import save_agent_secret_ref_on_config
from annolid.services.agent_update import (
    get_update_history,
    resolve_update_runtime_options,
)
from annolid.services.chat_runtime import get_chat_default_allowed_read_roots


def build_agent_runtime_tab(dialog: Any) -> QtWidgets.QScrollArea:
    """Build the grouped Agent Runtime tab and attach controls onto ``dialog``."""
    tab_widget, content_widget, root_layout = create_scrollable_vbox_tab(parent=dialog)
    dialog._agent_runtime_tab_widget = tab_widget

    agent_cfg = dict(dialog._settings.get("agent") or {})
    default_agent = dict(dialog._default_agent_cfg or {})

    def _make_spin(
        value: float,
        *,
        minimum: float = 2.0,
        maximum: float = 300.0,
        step: float = 1.0,
        decimals: int = 0,
        parent: QtWidgets.QWidget,
    ) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox(parent)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setSuffix(" s")
        spin.setValue(float(value))
        return spin

    # ------------------------------------------------------------------ #
    # 1. Execution & Timeouts
    # ------------------------------------------------------------------ #
    exec_group, exec_form = make_section_group("Execution && Timeouts", content_widget)
    exec_form.addRow(
        make_hint_label(
            "Agent runtime timeout controls (seconds). Lower values fail faster.",
            exec_group,
        )
    )

    dialog.enable_progress_stream_checkbox = QtWidgets.QCheckBox(
        "Enable intermediate progress stream", exec_group
    )
    dialog.enable_progress_stream_checkbox.setChecked(
        bool(agent_cfg.get("enable_progress_stream", True))
    )
    exec_form.addRow(dialog.enable_progress_stream_checkbox)

    dialog.browser_first_for_web_checkbox = QtWidgets.QCheckBox(
        "Prefer MCP browser for web tasks", exec_group
    )
    dialog.browser_first_for_web_checkbox.setChecked(
        bool(agent_cfg.get("browser_first_for_web", True))
    )
    exec_form.addRow(dialog.browser_first_for_web_checkbox)

    dialog.fast_mode_timeout_spin = _make_spin(
        agent_cfg.get(
            "fast_mode_timeout_seconds",
            default_agent.get("fast_mode_timeout_seconds", 60),
        ),
        minimum=10.0,
        maximum=600.0,
        parent=exec_group,
    )
    exec_form.addRow("Fast mode timeout:", dialog.fast_mode_timeout_spin)

    dialog.fallback_retry_timeout_spin = _make_spin(
        agent_cfg.get(
            "fallback_retry_timeout_seconds",
            default_agent.get("fallback_retry_timeout_seconds", 20),
        ),
        minimum=5.0,
        maximum=180.0,
        parent=exec_group,
    )
    exec_form.addRow("Fallback retry timeout:", dialog.fallback_retry_timeout_spin)

    dialog.loop_llm_timeout_spin = _make_spin(
        agent_cfg.get(
            "loop_llm_timeout_seconds",
            default_agent.get("loop_llm_timeout_seconds", 600),
        ),
        minimum=5.0,
        maximum=1800.0,
        parent=exec_group,
    )
    exec_form.addRow("Agent loop LLM timeout:", dialog.loop_llm_timeout_spin)

    dialog.loop_llm_timeout_no_tools_spin = _make_spin(
        agent_cfg.get(
            "loop_llm_timeout_seconds_no_tools",
            default_agent.get("loop_llm_timeout_seconds_no_tools", 180),
        ),
        minimum=5.0,
        maximum=900.0,
        parent=exec_group,
    )
    exec_form.addRow(
        "Agent loop timeout (no tools):",
        dialog.loop_llm_timeout_no_tools_spin,
    )

    dialog.loop_tool_timeout_spin = _make_spin(
        agent_cfg.get(
            "loop_tool_timeout_seconds",
            default_agent.get("loop_tool_timeout_seconds", 900),
        ),
        minimum=3.0,
        maximum=3600.0,
        parent=exec_group,
    )
    exec_form.addRow("Agent tool timeout:", dialog.loop_tool_timeout_spin)

    dialog.ollama_tool_timeout_spin = _make_spin(
        agent_cfg.get(
            "ollama_tool_timeout_seconds",
            default_agent.get("ollama_tool_timeout_seconds", 360),
        ),
        minimum=5.0,
        maximum=1800.0,
        parent=exec_group,
    )
    exec_form.addRow("Ollama tool request timeout:", dialog.ollama_tool_timeout_spin)

    dialog.ollama_plain_timeout_spin = _make_spin(
        agent_cfg.get(
            "ollama_plain_timeout_seconds",
            default_agent.get("ollama_plain_timeout_seconds", 90),
        ),
        minimum=5.0,
        maximum=900.0,
        parent=exec_group,
    )
    exec_form.addRow("Ollama plain request timeout:", dialog.ollama_plain_timeout_spin)

    dialog.ollama_plain_recovery_timeout_spin = _make_spin(
        agent_cfg.get(
            "ollama_plain_recovery_timeout_seconds",
            default_agent.get("ollama_plain_recovery_timeout_seconds", 45),
        ),
        minimum=3.0,
        maximum=300.0,
        parent=exec_group,
    )
    exec_form.addRow(
        "Ollama recovery timeout:",
        dialog.ollama_plain_recovery_timeout_spin,
    )

    dialog.ollama_plain_recovery_nudge_timeout_spin = _make_spin(
        agent_cfg.get(
            "ollama_plain_recovery_nudge_timeout_seconds",
            default_agent.get("ollama_plain_recovery_nudge_timeout_seconds", 20),
        ),
        minimum=2.0,
        maximum=300.0,
        parent=exec_group,
    )
    exec_form.addRow(
        "Ollama recovery nudge timeout:",
        dialog.ollama_plain_recovery_nudge_timeout_spin,
    )
    root_layout.addWidget(exec_group)

    # ------------------------------------------------------------------ #
    # 2. Skills, Memory & Sandbox Access
    # ------------------------------------------------------------------ #
    skills_watch_default = False
    memory_mode_default = "semantic_keyword"
    skills_extra_dirs_default: list[str] = []
    allowed_read_roots_default: list[str] = []
    if dialog._agent_config is not None:
        skills_cfg = getattr(dialog._agent_config, "skills", None)
        skills_load_cfg = getattr(skills_cfg, "load", None)
        skills_watch_default = bool(getattr(skills_load_cfg, "watch", False))
        memory_mode_default = str(
            getattr(
                getattr(dialog._agent_config, "memory", None),
                "mode",
                "semantic_keyword",
            )
            or "semantic_keyword"
        ).strip()
        skills_extra_dirs_default = list(
            getattr(skills_load_cfg, "extra_dirs", []) or []
        )
        allowed_read_roots_default = list(
            getattr(
                getattr(dialog._agent_config, "tools", None),
                "allowed_read_roots",
                [],
            )
            or []
        )

    bot_group, bot_form = make_section_group(
        "Skills, Memory && Workspace Access", content_widget
    )
    bot_form.addRow(
        make_hint_label(
            "Control skill hot reload, workspace memory retrieval, and folders readable by Annolid Bot.",
            bot_group,
        )
    )

    dialog.skills_hot_reload_checkbox = QtWidgets.QCheckBox(
        "Enable skill hot reload (skills.load.watch)", bot_group
    )
    dialog.skills_hot_reload_checkbox.setChecked(bool(skills_watch_default))
    bot_form.addRow(dialog.skills_hot_reload_checkbox)

    dialog.memory_mode_combo = QtWidgets.QComboBox(bot_group)
    dialog.memory_mode_combo.addItem("Semantic + keyword fallback", "semantic_keyword")
    dialog.memory_mode_combo.addItem("Keyword only (lexical)", "lexical")
    mode_index = dialog.memory_mode_combo.findData(memory_mode_default)
    dialog.memory_mode_combo.setCurrentIndex(mode_index if mode_index >= 0 else 0)
    bot_form.addRow("Memory mode:", dialog.memory_mode_combo)

    dialog.skill_source_locations_edit = QtWidgets.QLineEdit(bot_group)
    dialog.skill_source_locations_edit.setPlaceholderText(
        f"Extra skill dirs ({os.pathsep}-separated)"
    )
    dialog.skill_source_locations_edit.setText(
        os.pathsep.join(skills_extra_dirs_default)
    )
    bot_form.addRow("Skill source locations:", dialog.skill_source_locations_edit)

    dialog._default_allowed_bot_roots = list(get_chat_default_allowed_read_roots())
    defaults_text = (
        "\n".join(dialog._default_allowed_bot_roots)
        if dialog._default_allowed_bot_roots
        else "(none detected)"
    )
    bot_form.addRow(
        make_hint_label("Default allowed bot folder(s):\n" + defaults_text, bot_group)
    )

    allowed_widget = QtWidgets.QWidget(bot_group)
    allowed_layout = QtWidgets.QVBoxLayout(allowed_widget)
    allowed_layout.setContentsMargins(0, 0, 0, 0)
    allowed_layout.setSpacing(6)

    dialog.allowed_bot_folders_list = QtWidgets.QListWidget(allowed_widget)
    dialog.allowed_bot_folders_list.setSelectionMode(
        QtWidgets.QAbstractItemView.ExtendedSelection
    )
    dialog.allowed_bot_folders_list.setMaximumHeight(110)
    default_roots_set = {str(p) for p in dialog._default_allowed_bot_roots}
    seen_custom: set[str] = set()
    for raw in allowed_read_roots_default:
        text = str(raw or "").strip()
        if not text:
            continue
        normalized = str(QtCore.QDir(text).absolutePath())
        if normalized in default_roots_set or normalized in seen_custom:
            continue
        seen_custom.add(normalized)
        dialog.allowed_bot_folders_list.addItem(normalized)
    allowed_layout.addWidget(dialog.allowed_bot_folders_list)

    allowed_actions = QtWidgets.QHBoxLayout()
    dialog.allowed_bot_add_button = QtWidgets.QPushButton("Add Folder", allowed_widget)
    dialog.allowed_bot_add_button.clicked.connect(dialog._add_allowed_bot_folder)
    dialog.allowed_bot_remove_button = QtWidgets.QPushButton(
        "Remove Selected", allowed_widget
    )
    dialog.allowed_bot_remove_button.clicked.connect(
        dialog._remove_selected_allowed_bot_folders
    )
    allowed_actions.addWidget(dialog.allowed_bot_add_button)
    allowed_actions.addWidget(dialog.allowed_bot_remove_button)
    allowed_actions.addStretch(1)
    allowed_layout.addLayout(allowed_actions)
    bot_form.addRow("Extra allowed bot folders:", allowed_widget)
    root_layout.addWidget(bot_group)

    # ------------------------------------------------------------------ #
    # 3. Email & Box OAuth Integrations
    # ------------------------------------------------------------------ #
    integ_group, integ_form = make_section_group(
        "Email && Box OAuth Integrations", content_widget
    )

    current_poll = 300
    try:
        if dialog._agent_config is not None:
            current_poll = int(dialog._agent_config.tools.email.polling_interval)
    except Exception:
        current_poll = 300
    dialog.email_poll_interval_spin = QtWidgets.QSpinBox(integ_group)
    dialog.email_poll_interval_spin.setRange(10, 3600)
    dialog.email_poll_interval_spin.setSingleStep(10)
    dialog.email_poll_interval_spin.setValue(max(10, current_poll))
    dialog.email_poll_interval_spin.setSuffix(" s")
    integ_form.addRow("Email IMAP poll interval:", dialog.email_poll_interval_spin)
    integ_form.addRow(
        make_hint_label(
            "Controls background IMAP checks (also exported to ANNOLID_EMAIL_POLL_INTERVAL_SECONDS).",
            integ_group,
        )
    )

    box_host = "https://account.box.com"
    box_redirect_uri = dialog._box_redirect_default
    box_client_id = ""
    box_client_secret = ""
    if dialog._agent_config is not None:
        box_cfg = getattr(getattr(dialog._agent_config, "tools", None), "box", None)
        if box_cfg is not None:
            box_host = str(getattr(box_cfg, "authorize_base_url", box_host) or box_host)
            box_redirect_uri = str(
                getattr(box_cfg, "redirect_uri", "") or dialog._box_redirect_default
            )
            box_client_id = str(getattr(box_cfg, "client_id", "") or "").strip()
            box_client_secret = str(getattr(box_cfg, "client_secret", "") or "").strip()

    integ_form.addRow(
        make_hint_label(
            "Box OAuth can use your tenant host when Box routes users through org login or 2FA pages.",
            integ_group,
        )
    )

    dialog.box_authorize_base_url_edit = QtWidgets.QLineEdit(integ_group)
    dialog.box_authorize_base_url_edit.setPlaceholderText(
        "https://my_org_xxx.account.box.com"
    )
    dialog.box_authorize_base_url_edit.setText(box_host)
    integ_form.addRow("Box auth host:", dialog.box_authorize_base_url_edit)

    dialog.box_client_id_edit = QtWidgets.QLineEdit(integ_group)
    dialog.box_client_id_edit.setPlaceholderText("Box OAuth client id")
    dialog.box_client_id_edit.setText(box_client_id)
    integ_form.addRow("Box client ID:", dialog.box_client_id_edit)

    dialog.box_client_secret_edit = QtWidgets.QLineEdit(integ_group)
    dialog.box_client_secret_edit.setPlaceholderText("Box OAuth client secret")
    dialog.box_client_secret_edit.setEchoMode(QtWidgets.QLineEdit.Password)
    dialog.box_client_secret_edit.setText(box_client_secret)
    integ_form.addRow("Box client secret:", dialog.box_client_secret_edit)

    dialog.box_redirect_uri_edit = QtWidgets.QLineEdit(integ_group)
    dialog.box_redirect_uri_edit.setPlaceholderText(dialog._box_redirect_default)
    dialog.box_redirect_uri_edit.setText(box_redirect_uri)
    box_redirect_row = QtWidgets.QWidget(integ_group)
    box_redirect_row_layout = QtWidgets.QHBoxLayout(box_redirect_row)
    box_redirect_row_layout.setContentsMargins(0, 0, 0, 0)
    box_redirect_row_layout.setSpacing(6)
    box_redirect_row_layout.addWidget(dialog.box_redirect_uri_edit, 1)
    dialog.box_copy_redirect_button = QtWidgets.QPushButton("Copy", box_redirect_row)
    dialog.box_copy_redirect_button.clicked.connect(dialog._copy_box_redirect_uri)
    box_redirect_row_layout.addWidget(dialog.box_copy_redirect_button)
    integ_form.addRow("Box redirect URI:", box_redirect_row)

    box_actions = QtWidgets.QWidget(integ_group)
    box_actions_layout = QtWidgets.QHBoxLayout(box_actions)
    box_actions_layout.setContentsMargins(0, 0, 0, 0)
    box_actions_layout.setSpacing(6)
    dialog.box_auth_button = QtWidgets.QPushButton("Grant Box Access", box_actions)
    dialog.box_auth_button.clicked.connect(dialog._open_box_auth_url)
    box_actions_layout.addWidget(dialog.box_auth_button)
    box_actions_layout.addStretch(1)
    integ_form.addRow("Box auth action:", box_actions)
    root_layout.addWidget(integ_group)

    # ------------------------------------------------------------------ #
    # 4. Software Updates
    # ------------------------------------------------------------------ #
    update_group, update_form = make_section_group("Software Updates", content_widget)
    update_channel_default, update_timeout_default, update_require_sig_default = (
        resolve_update_runtime_options(agent_config=dialog._agent_config)
    )
    update_auto_default = False
    update_interval_default = 24 * 3600
    update_jitter_default = 15 * 60
    if dialog._agent_config is not None:
        auto_cfg = getattr(getattr(dialog._agent_config, "update", None), "auto", None)
        if auto_cfg is not None:
            update_auto_default = bool(getattr(auto_cfg, "enabled", False))
            update_interval_default = int(
                getattr(auto_cfg, "interval_seconds", 24 * 3600) or 24 * 3600
            )
            update_jitter_default = int(
                getattr(auto_cfg, "jitter_seconds", 15 * 60) or 15 * 60
            )

    last_good = ""
    try:
        last_good = str(
            (get_update_history(project="annolid", limit=1) or {}).get(
                "last_known_good_version"
            )
            or ""
        ).strip()
    except Exception:
        last_good = ""

    update_note_text = (
        "Update settings control automatic checks and release channel policy."
    )
    if last_good:
        update_note_text += f" Last known-good version for rollback: v{last_good}."
    update_form.addRow(make_hint_label(update_note_text, update_group))

    dialog.auto_update_enabled_checkbox = QtWidgets.QCheckBox(
        "Enable auto-update", update_group
    )
    dialog.auto_update_enabled_checkbox.setChecked(bool(update_auto_default))
    update_form.addRow(dialog.auto_update_enabled_checkbox)

    dialog.auto_update_channel_combo = QtWidgets.QComboBox(update_group)
    dialog.auto_update_channel_combo.addItem("Stable", "stable")
    dialog.auto_update_channel_combo.addItem("Beta", "beta")
    dialog.auto_update_channel_combo.addItem("Dev", "dev")
    channel_index = dialog.auto_update_channel_combo.findData(update_channel_default)
    dialog.auto_update_channel_combo.setCurrentIndex(
        channel_index if channel_index >= 0 else 0
    )
    update_form.addRow("Update channel:", dialog.auto_update_channel_combo)

    dialog.auto_update_interval_spin = QtWidgets.QSpinBox(update_group)
    dialog.auto_update_interval_spin.setRange(300, 7 * 24 * 3600)
    dialog.auto_update_interval_spin.setSingleStep(300)
    dialog.auto_update_interval_spin.setValue(max(300, int(update_interval_default)))
    dialog.auto_update_interval_spin.setSuffix(" s")
    update_form.addRow("Auto-update interval:", dialog.auto_update_interval_spin)

    dialog.auto_update_jitter_spin = QtWidgets.QSpinBox(update_group)
    dialog.auto_update_jitter_spin.setRange(0, 3600)
    dialog.auto_update_jitter_spin.setSingleStep(60)
    dialog.auto_update_jitter_spin.setValue(max(0, int(update_jitter_default)))
    dialog.auto_update_jitter_spin.setSuffix(" s")
    update_form.addRow("Auto-update jitter:", dialog.auto_update_jitter_spin)

    dialog.auto_update_timeout_spin = QtWidgets.QDoubleSpinBox(update_group)
    dialog.auto_update_timeout_spin.setRange(1.0, 120.0)
    dialog.auto_update_timeout_spin.setSingleStep(0.5)
    dialog.auto_update_timeout_spin.setDecimals(1)
    dialog.auto_update_timeout_spin.setValue(max(1.0, float(update_timeout_default)))
    dialog.auto_update_timeout_spin.setSuffix(" s")
    update_form.addRow("Update timeout:", dialog.auto_update_timeout_spin)

    dialog.auto_update_require_sig_checkbox = QtWidgets.QCheckBox(
        "Require signed manifest", update_group
    )
    dialog.auto_update_require_sig_checkbox.setChecked(bool(update_require_sig_default))
    update_form.addRow(dialog.auto_update_require_sig_checkbox)

    update_actions = QtWidgets.QWidget(update_group)
    update_actions_layout = QtWidgets.QHBoxLayout(update_actions)
    update_actions_layout.setContentsMargins(0, 0, 0, 0)
    update_actions_layout.setSpacing(6)
    dialog.update_check_now_button = QtWidgets.QPushButton("Check now", update_actions)
    dialog.update_check_now_button.clicked.connect(dialog._check_now_update)
    dialog.update_run_now_button = QtWidgets.QPushButton("Update now", update_actions)
    dialog.update_run_now_button.clicked.connect(dialog._run_update_now)
    dialog.update_rollback_button = QtWidgets.QPushButton("Rollback", update_actions)
    dialog.update_rollback_button.clicked.connect(dialog._rollback_update)
    update_actions_layout.addWidget(dialog.update_check_now_button)
    update_actions_layout.addWidget(dialog.update_run_now_button)
    update_actions_layout.addWidget(dialog.update_rollback_button)
    update_actions_layout.addStretch(1)
    update_form.addRow("Update actions:", update_actions)
    root_layout.addWidget(update_group)

    root_layout.addStretch(1)
    dialog._tabs.addTab(tab_widget, "Agent Runtime")
    return tab_widget


def collect_agent_runtime_settings(
    dialog: Any, base_agent_block: Dict[str, Any]
) -> Dict[str, Any]:
    """Collect agent timeout and progress-stream settings from ``dialog``."""
    agent_block = dict(base_agent_block or {})
    agent_block["fast_mode_timeout_seconds"] = float(
        dialog.fast_mode_timeout_spin.value()
    )
    agent_block["fallback_retry_timeout_seconds"] = float(
        dialog.fallback_retry_timeout_spin.value()
    )
    agent_block["loop_llm_timeout_seconds"] = float(
        dialog.loop_llm_timeout_spin.value()
    )
    agent_block["loop_llm_timeout_seconds_no_tools"] = float(
        dialog.loop_llm_timeout_no_tools_spin.value()
    )
    agent_block["loop_tool_timeout_seconds"] = float(
        dialog.loop_tool_timeout_spin.value()
    )
    agent_block["ollama_tool_timeout_seconds"] = float(
        dialog.ollama_tool_timeout_spin.value()
    )
    agent_block["ollama_plain_timeout_seconds"] = float(
        dialog.ollama_plain_timeout_spin.value()
    )
    agent_block["ollama_plain_recovery_timeout_seconds"] = float(
        dialog.ollama_plain_recovery_timeout_spin.value()
    )
    agent_block["ollama_plain_recovery_nudge_timeout_seconds"] = float(
        dialog.ollama_plain_recovery_nudge_timeout_spin.value()
    )
    agent_block["enable_progress_stream"] = bool(
        dialog.enable_progress_stream_checkbox.isChecked()
    )
    agent_block["browser_first_for_web"] = bool(
        dialog.browser_first_for_web_checkbox.isChecked()
    )
    return agent_block


def persist_agent_config_from_dialog(
    dialog: Any, *, save_fn: Callable[[Any], Any]
) -> None:
    """Apply dialog values to ``dialog._agent_config``, persist, and export runtime env vars."""
    if dialog._agent_config is None:
        return
    try:
        poll_seconds = int(dialog.email_poll_interval_spin.value())
        dialog._agent_config.tools.email.polling_interval = max(10, poll_seconds)
        dialog._agent_config.tools.box.authorize_base_url = (
            dialog.box_authorize_base_url_edit.text().strip()
            or "https://account.box.com"
        )
        dialog._agent_config.tools.box.client_id = (
            dialog.box_client_id_edit.text().strip()
        )
        box_client_secret = dialog.box_client_secret_edit.text().strip()
        dialog._agent_config.tools.box.client_secret = box_client_secret
        save_agent_secret_ref_on_config(
            dialog._agent_config,
            path="tools.box.client_secret",
            value=box_client_secret,
        )
        dialog._agent_config.tools.box.redirect_uri = (
            dialog.box_redirect_uri_edit.text().strip()
        )
        dialog._agent_config.skills.load.watch = bool(
            dialog.skills_hot_reload_checkbox.isChecked()
        )
        raw_extra = str(dialog.skill_source_locations_edit.text() or "").strip()
        extra_dirs = [
            part.strip() for part in raw_extra.split(os.pathsep) if part.strip()
        ]
        dialog._agent_config.skills.load.extra_dirs = extra_dirs
        dialog._agent_config.tools.allowed_read_roots = (
            dialog._collect_allowed_bot_folders()
        )
        memory_mode = str(
            dialog.memory_mode_combo.currentData() or "semantic_keyword"
        ).strip()
        dialog._agent_config.memory.mode = (
            memory_mode
            if memory_mode in {"semantic_keyword", "lexical"}
            else "semantic_keyword"
        )
        channel = str(
            dialog.auto_update_channel_combo.currentData() or "stable"
        ).strip()
        if channel not in {"stable", "beta", "dev"}:
            channel = "stable"
        dialog._agent_config.update.auto.enabled = bool(
            dialog.auto_update_enabled_checkbox.isChecked()
        )
        dialog._agent_config.update.auto.channel = channel
        dialog._agent_config.update.auto.interval_seconds = max(
            300, int(dialog.auto_update_interval_spin.value())
        )
        dialog._agent_config.update.auto.jitter_seconds = max(
            0, int(dialog.auto_update_jitter_spin.value())
        )
        dialog._agent_config.update.auto.timeout_s = max(
            1.0, float(dialog.auto_update_timeout_spin.value())
        )
        dialog._agent_config.update.auto.require_signature = bool(
            dialog.auto_update_require_sig_checkbox.isChecked()
        )
        save_fn(dialog._agent_config)
        os.environ["ANNOLID_EMAIL_POLL_INTERVAL_SECONDS"] = str(
            dialog._agent_config.tools.email.polling_interval
        )
        os.environ["ANNOLID_SKILLS_LOAD_WATCH"] = (
            "1" if bool(dialog._agent_config.skills.load.watch) else "0"
        )
        os.environ["ANNOLID_SKILLS_EXTRA_DIRS"] = os.pathsep.join(
            dialog._agent_config.skills.load.extra_dirs
        )
        os.environ["ANNOLID_MEMORY_RETRIEVAL_PLUGIN"] = (
            "lexical"
            if str(dialog._agent_config.memory.mode).strip() == "lexical"
            else "workspace_semantic_keyword_v1"
        )
        os.environ["ANNOLID_AUTO_UPDATE_ENABLED"] = (
            "1" if bool(dialog._agent_config.update.auto.enabled) else "0"
        )
        os.environ["ANNOLID_AUTO_UPDATE_CHANNEL"] = (
            dialog._agent_config.update.auto.channel
        )
        os.environ["ANNOLID_AUTO_UPDATE_INTERVAL_SECONDS"] = str(
            int(dialog._agent_config.update.auto.interval_seconds)
        )
        os.environ["ANNOLID_AUTO_UPDATE_JITTER_SECONDS"] = str(
            int(dialog._agent_config.update.auto.jitter_seconds)
        )
        os.environ["ANNOLID_AUTO_UPDATE_TIMEOUT_S"] = str(
            float(dialog._agent_config.update.auto.timeout_s)
        )
        os.environ["ANNOLID_AUTO_UPDATE_REQUIRE_SIGNATURE"] = (
            "1" if bool(dialog._agent_config.update.auto.require_signature) else "0"
        )
    except Exception as exc:
        QtWidgets.QMessageBox.warning(
            dialog,
            "Could not persist agent runtime settings",
            f"Failed to update agent config runtime settings.\n\n{exc}",
        )
