"""Text-to-Speech settings tab builder and form helpers for LLMSettingsDialog."""

from __future__ import annotations

from typing import Any, Dict, Mapping

from qtpy import QtWidgets

from annolid.agents.kokoro_tts import (
    get_available_voices as get_kokoro_voices,
    get_suggested_languages,
)
from annolid.agents.pocket_tts import (
    get_available_voices as get_pocket_voices,
)
from annolid.gui.widgets.settings_ui_shared import (
    create_scrollable_vbox_tab,
    make_hint_label,
    make_path_picker_row,
    make_section_group,
)


def build_tts_tab(dialog: Any) -> QtWidgets.QScrollArea:
    """Build the grouped Text-to-Speech tab and attach controls onto ``dialog``."""
    tab_widget, content_widget, root_layout = create_scrollable_vbox_tab(parent=dialog)

    root_layout.addWidget(
        make_hint_label(
            "Text-to-speech settings are stored in ~/.annolid/tts_settings.json.",
            content_widget,
        )
    )

    # ------------------------------------------------------------------ #
    # 1. Engine & General
    # ------------------------------------------------------------------ #
    general_group, general_form = make_section_group(
        "Engine && General", content_widget
    )
    dialog.tts_engine_combo = QtWidgets.QComboBox(general_group)
    dialog.tts_engine_combo.addItem(
        "Auto (Kokoro → Pocket → Chatterbox → gTTS)", "auto"
    )
    dialog.tts_engine_combo.addItem("Kokoro (local voices)", "kokoro")
    dialog.tts_engine_combo.addItem("Pocket (Kyutai)", "pocket")
    dialog.tts_engine_combo.addItem("Chatterbox Turbo (voice cloning)", "chatterbox")
    dialog.tts_engine_combo.addItem("gTTS (online)", "gtts")
    general_form.addRow("Engine:", dialog.tts_engine_combo)

    dialog.tts_lang_combo = QtWidgets.QComboBox(general_group)
    dialog.tts_lang_combo.setEditable(True)
    dialog.tts_lang_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
    languages = get_suggested_languages()
    if languages:
        dialog.tts_lang_combo.addItems(languages)
    general_form.addRow("Language:", dialog.tts_lang_combo)

    dialog.tts_speed_spin = QtWidgets.QDoubleSpinBox(general_group)
    dialog.tts_speed_spin.setRange(0.5, 2.0)
    dialog.tts_speed_spin.setSingleStep(0.05)
    dialog.tts_speed_spin.setDecimals(2)
    dialog.tts_speed_spin.setSuffix("×")
    general_form.addRow("Speed:", dialog.tts_speed_spin)
    root_layout.addWidget(general_group)

    # ------------------------------------------------------------------ #
    # 2. Kokoro (Local)
    # ------------------------------------------------------------------ #
    dialog._tts_kokoro_group, kokoro_form = make_section_group(
        "Kokoro (Local)", content_widget
    )
    dialog.tts_voice_combo = QtWidgets.QComboBox(dialog._tts_kokoro_group)
    dialog.tts_voice_combo.setEditable(True)
    dialog.tts_voice_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
    voices = get_kokoro_voices()
    if voices:
        dialog.tts_voice_combo.addItems(voices)
    kokoro_form.addRow("Kokoro voice:", dialog.tts_voice_combo)
    root_layout.addWidget(dialog._tts_kokoro_group)

    # ------------------------------------------------------------------ #
    # 3. Pocket (Kyutai)
    # ------------------------------------------------------------------ #
    dialog._tts_pocket_group, pocket_form = make_section_group(
        "Pocket (Kyutai)", content_widget
    )
    dialog.tts_pocket_voice_combo = QtWidgets.QComboBox(dialog._tts_pocket_group)
    dialog.tts_pocket_voice_combo.setEditable(True)
    dialog.tts_pocket_voice_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
    pocket_voices = get_pocket_voices()
    if pocket_voices:
        dialog.tts_pocket_voice_combo.addItems(pocket_voices)
    pocket_form.addRow("Pocket voice:", dialog.tts_pocket_voice_combo)

    dialog.tts_pocket_speed_spin = QtWidgets.QDoubleSpinBox(dialog._tts_pocket_group)
    dialog.tts_pocket_speed_spin.setRange(0.5, 2.0)
    dialog.tts_pocket_speed_spin.setSingleStep(0.05)
    dialog.tts_pocket_speed_spin.setDecimals(2)
    dialog.tts_pocket_speed_spin.setSuffix("×")
    pocket_form.addRow("Pocket speed:", dialog.tts_pocket_speed_spin)

    dialog.tts_pocket_prompt_edit = QtWidgets.QLineEdit(dialog._tts_pocket_group)
    dialog.tts_pocket_prompt_edit.setPlaceholderText("Optional voice prompt WAV")
    prompt_row = make_path_picker_row(
        dialog.tts_pocket_prompt_edit,
        dialog._browse_pocket_prompt,
        extra_buttons=(
            ("Record…", dialog._record_pocket_prompt),
            ("Clear", dialog._clear_pocket_prompt),
        ),
        parent=dialog._tts_pocket_group,
    )
    pocket_form.addRow("Pocket prompt:", prompt_row)
    root_layout.addWidget(dialog._tts_pocket_group)

    # ------------------------------------------------------------------ #
    # 4. Chatterbox Turbo
    # ------------------------------------------------------------------ #
    dialog._tts_chatterbox_group, cb_form = make_section_group(
        "Chatterbox Turbo (Voice Cloning)", content_widget
    )
    dialog.tts_chatterbox_voice_edit = QtWidgets.QLineEdit(dialog._tts_chatterbox_group)
    dialog.tts_chatterbox_voice_edit.setPlaceholderText(
        "Path to a short voice prompt WAV"
    )
    voice_prompt_row = make_path_picker_row(
        dialog.tts_chatterbox_voice_edit,
        dialog._browse_chatterbox_voice_prompt,
        parent=dialog._tts_chatterbox_group,
    )
    cb_form.addRow("Chatterbox voice:", voice_prompt_row)

    dialog.tts_chatterbox_dtype_combo = QtWidgets.QComboBox(
        dialog._tts_chatterbox_group
    )
    dialog.tts_chatterbox_dtype_combo.addItems(["fp32", "fp16", "q8", "q4", "q4f16"])
    cb_form.addRow("Chatterbox dtype:", dialog.tts_chatterbox_dtype_combo)

    dialog.tts_chatterbox_max_tokens_spin = QtWidgets.QSpinBox(
        dialog._tts_chatterbox_group
    )
    dialog.tts_chatterbox_max_tokens_spin.setRange(128, 4096)
    dialog.tts_chatterbox_max_tokens_spin.setSingleStep(128)
    cb_form.addRow("Chatterbox max tokens:", dialog.tts_chatterbox_max_tokens_spin)

    dialog.tts_chatterbox_rep_penalty_spin = QtWidgets.QDoubleSpinBox(
        dialog._tts_chatterbox_group
    )
    dialog.tts_chatterbox_rep_penalty_spin.setRange(1.0, 3.0)
    dialog.tts_chatterbox_rep_penalty_spin.setSingleStep(0.05)
    dialog.tts_chatterbox_rep_penalty_spin.setDecimals(2)
    cb_form.addRow("Chatterbox repetition:", dialog.tts_chatterbox_rep_penalty_spin)

    dialog.tts_chatterbox_watermark_check = QtWidgets.QCheckBox(
        "Apply audio watermark", dialog._tts_chatterbox_group
    )
    cb_form.addRow("Chatterbox watermark:", dialog.tts_chatterbox_watermark_check)
    root_layout.addWidget(dialog._tts_chatterbox_group)

    # ------------------------------------------------------------------ #
    # Quick Actions
    # ------------------------------------------------------------------ #
    tts_actions_row = QtWidgets.QWidget(content_widget)
    tts_actions_layout = QtWidgets.QHBoxLayout(tts_actions_row)
    tts_actions_layout.setContentsMargins(0, 0, 0, 0)
    tts_actions_layout.setSpacing(6)
    dialog.tts_test_voice_button = QtWidgets.QPushButton("Test Voice", tts_actions_row)
    dialog.tts_test_voice_button.clicked.connect(dialog._test_tts_voice)
    dialog.tts_open_studio_button = QtWidgets.QPushButton(
        "Voice Studio & Profiles…", tts_actions_row
    )
    dialog.tts_open_studio_button.clicked.connect(dialog._open_voice_studio_from_dialog)
    tts_actions_layout.addWidget(dialog.tts_test_voice_button)
    tts_actions_layout.addWidget(dialog.tts_open_studio_button)
    tts_actions_layout.addStretch(1)
    root_layout.addWidget(tts_actions_row)

    dialog.tts_status_label = make_hint_label("", content_widget)
    root_layout.addWidget(dialog.tts_status_label)
    root_layout.addStretch(1)

    apply_tts_settings_to_form(dialog, dialog._tts_settings)
    dialog.tts_engine_combo.currentIndexChanged.connect(
        lambda _idx: update_tts_engine_group_states(dialog)
    )
    update_tts_engine_group_states(dialog)

    dialog._tts_tab_widget = tab_widget
    dialog._tabs.addTab(tab_widget, "Text-to-Speech")
    return tab_widget


def update_tts_engine_group_states(dialog: Any) -> None:
    """Highlight/enable engine-specific TTS groups matching the selected engine."""
    engine = str(dialog.tts_engine_combo.currentData() or "auto").strip().lower()
    is_auto = engine == "auto"
    kokoro_group = getattr(dialog, "_tts_kokoro_group", None)
    pocket_group = getattr(dialog, "_tts_pocket_group", None)
    cb_group = getattr(dialog, "_tts_chatterbox_group", None)
    if kokoro_group is not None:
        kokoro_group.setEnabled(is_auto or engine == "kokoro")
    if pocket_group is not None:
        pocket_group.setEnabled(is_auto or engine == "pocket")
    if cb_group is not None:
        cb_group.setEnabled(is_auto or engine == "chatterbox")


def apply_tts_settings_to_form(dialog: Any, settings: Mapping[str, Any]) -> None:
    """Populate all TTS controls (including Chatterbox fields) from a settings mapping."""
    defaults = dialog._tts_defaults
    current_engine = (
        str(settings.get("engine", defaults.get("engine", "auto")) or "auto")
        .strip()
        .lower()
    )
    idx = dialog.tts_engine_combo.findData(current_engine)
    if idx >= 0:
        dialog.tts_engine_combo.setCurrentIndex(idx)

    dialog.tts_voice_combo.setCurrentText(
        str(settings.get("voice", defaults["voice"]) or defaults["voice"])
    )
    dialog.tts_pocket_voice_combo.setCurrentText(
        str(
            settings.get("pocket_voice", defaults["pocket_voice"])
            or defaults["pocket_voice"]
        )
    )
    dialog.tts_pocket_speed_spin.setValue(
        float(settings.get("pocket_speed", defaults["pocket_speed"]))
    )
    dialog.tts_pocket_prompt_edit.setText(str(settings.get("pocket_prompt_path", "")))
    dialog.tts_chatterbox_voice_edit.setText(
        str(settings.get("chatterbox_voice_path", ""))
    )
    dialog.tts_chatterbox_dtype_combo.setCurrentText(
        str(settings.get("chatterbox_dtype", defaults.get("chatterbox_dtype", "fp32")))
    )
    dialog.tts_chatterbox_max_tokens_spin.setValue(
        int(
            settings.get(
                "chatterbox_max_new_tokens",
                defaults.get("chatterbox_max_new_tokens", 1024),
            )
        )
    )
    dialog.tts_chatterbox_rep_penalty_spin.setValue(
        float(
            settings.get(
                "chatterbox_repetition_penalty",
                defaults.get("chatterbox_repetition_penalty", 1.2),
            )
        )
    )
    dialog.tts_chatterbox_watermark_check.setChecked(
        bool(
            settings.get(
                "chatterbox_apply_watermark",
                defaults.get("chatterbox_apply_watermark", False),
            )
        )
    )
    dialog.tts_lang_combo.setCurrentText(
        str(settings.get("lang", defaults["lang"]) or defaults["lang"])
    )
    dialog.tts_speed_spin.setValue(float(settings.get("speed", defaults["speed"])))
    update_tts_engine_group_states(dialog)


def collect_tts_form(dialog: Any) -> Dict[str, Any]:
    """Collect all canonical TTS fields from ``dialog`` controls."""
    defaults = dialog._tts_defaults
    return {
        "engine": dialog.tts_engine_combo.currentData() or "auto",
        "voice": dialog.tts_voice_combo.currentText().strip() or defaults["voice"],
        "pocket_voice": dialog.tts_pocket_voice_combo.currentText().strip()
        or defaults["pocket_voice"],
        "pocket_speed": float(dialog.tts_pocket_speed_spin.value()),
        "pocket_prompt_path": dialog.tts_pocket_prompt_edit.text().strip(),
        "lang": dialog.tts_lang_combo.currentText().strip() or defaults["lang"],
        "speed": float(dialog.tts_speed_spin.value()),
        "chatterbox_voice_path": dialog.tts_chatterbox_voice_edit.text().strip(),
        "chatterbox_dtype": dialog.tts_chatterbox_dtype_combo.currentText().strip()
        or "fp32",
        "chatterbox_max_new_tokens": int(dialog.tts_chatterbox_max_tokens_spin.value()),
        "chatterbox_repetition_penalty": float(
            dialog.tts_chatterbox_rep_penalty_spin.value()
        ),
        "chatterbox_apply_watermark": bool(
            dialog.tts_chatterbox_watermark_check.isChecked()
        ),
    }
