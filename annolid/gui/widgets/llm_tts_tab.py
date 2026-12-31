"""Text-to-Speech settings tab builder and form helpers for LLMSettingsDialog."""

from __future__ import annotations

from typing import Any, Dict, Mapping

from qtpy import QtWidgets

from annolid.agents.kokoro_tts import (
    get_available_voices as get_kokoro_voices,
    get_suggested_languages,
)
from annolid.agents.neutts_tts import (
    DEFAULT_CODEC_REPO as NEUTTS_DEFAULT_CODEC_REPO,
    DEFAULT_DEVICE as NEUTTS_DEFAULT_DEVICE,
    DEFAULT_EMOTION as NEUTTS_DEFAULT_EMOTION,
    DEFAULT_MODEL as NEUTTS_DEFAULT_MODEL,
    classify_model_family as classify_neutts_model_family,
    get_available_codecs as get_neutts_codecs,
    get_available_devices as get_neutts_devices,
    get_available_emotions as get_neutts_emotions,
    get_available_models as get_neutts_models,
    get_voice_catalog as get_neutts_voice_catalog,
    is_neutts_installed,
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
    dialog.tts_engine_combo.addItem("Auto (Kokoro → Pocket → NeuTTS → gTTS)", "auto")
    dialog.tts_engine_combo.addItem("Kokoro (local voices)", "kokoro")
    dialog.tts_engine_combo.addItem("Pocket (Kyutai)", "pocket")
    dialog.tts_engine_combo.addItem("NeuTTS (on-device & voice cloning)", "neutts")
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
    # 4. NeuTTS (Neuphonic)
    # ------------------------------------------------------------------ #
    dialog._tts_neutts_group, nt_form = make_section_group(
        "NeuTTS (On-Device && Voice Cloning)", content_widget
    )
    dialog.tts_neutts_model_combo = QtWidgets.QComboBox(dialog._tts_neutts_group)
    dialog.tts_neutts_model_combo.setEditable(True)
    dialog.tts_neutts_model_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
    dialog.tts_neutts_model_combo.addItems(get_neutts_models())
    nt_form.addRow("NeuTTS model:", dialog.tts_neutts_model_combo)

    dialog.tts_neutts_speaker_combo = QtWidgets.QComboBox(dialog._tts_neutts_group)
    dialog.tts_neutts_speaker_combo.setEditable(True)
    dialog.tts_neutts_speaker_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
    if dialog.tts_neutts_speaker_combo.lineEdit() is not None:
        dialog.tts_neutts_speaker_combo.lineEdit().setPlaceholderText(
            "Auto (match detected language) or speaker ID"
        )
    nt_form.addRow("NeuTTS voice:", dialog.tts_neutts_speaker_combo)

    dialog.tts_neutts_auto_detect_lang_check = QtWidgets.QCheckBox(
        "Auto-detect language from text (9 languages)", dialog._tts_neutts_group
    )
    dialog.tts_neutts_auto_detect_lang_check.setChecked(True)
    nt_form.addRow("NeuTTS language:", dialog.tts_neutts_auto_detect_lang_check)

    dialog.tts_neutts_emotion_combo = QtWidgets.QComboBox(dialog._tts_neutts_group)
    dialog.tts_neutts_emotion_combo.addItems(get_neutts_emotions())
    nt_form.addRow("NeuTTS emotion:", dialog.tts_neutts_emotion_combo)

    dialog.tts_neutts_speed_spin = QtWidgets.QDoubleSpinBox(dialog._tts_neutts_group)
    dialog.tts_neutts_speed_spin.setRange(0.5, 2.0)
    dialog.tts_neutts_speed_spin.setSingleStep(0.05)
    dialog.tts_neutts_speed_spin.setDecimals(2)
    dialog.tts_neutts_speed_spin.setSuffix("×")
    nt_form.addRow("NeuTTS speed:", dialog.tts_neutts_speed_spin)

    dialog.tts_neutts_ref_audio_edit = QtWidgets.QLineEdit(dialog._tts_neutts_group)
    dialog.tts_neutts_ref_audio_edit.setPlaceholderText(
        "Optional voice clone audio (.wav/.mtv/.pt)"
    )
    voice_prompt_row = make_path_picker_row(
        dialog.tts_neutts_ref_audio_edit,
        dialog._browse_neutts_ref_audio,
        parent=dialog._tts_neutts_group,
    )
    nt_form.addRow("NeuTTS ref audio:", voice_prompt_row)

    ref_text_row = QtWidgets.QWidget(dialog._tts_neutts_group)
    ref_text_lay = QtWidgets.QHBoxLayout(ref_text_row)
    ref_text_lay.setContentsMargins(0, 0, 0, 0)
    ref_text_lay.setSpacing(6)
    dialog.tts_neutts_ref_text_edit = QtWidgets.QLineEdit(ref_text_row)
    dialog.tts_neutts_ref_text_edit.setPlaceholderText(
        "Transcript matching reference audio (blank = auto-transcribe)"
    )
    ref_text_lay.addWidget(dialog.tts_neutts_ref_text_edit, 1)
    dialog.tts_neutts_transcribe_btn = QtWidgets.QPushButton(
        "Auto-Transcribe", ref_text_row
    )
    transcribe_slot = getattr(dialog, "_transcribe_neutts_ref_audio", None)
    if callable(transcribe_slot):
        dialog.tts_neutts_transcribe_btn.clicked.connect(transcribe_slot)
    ref_text_lay.addWidget(dialog.tts_neutts_transcribe_btn)
    nt_form.addRow("NeuTTS ref text:", ref_text_row)

    dialog.tts_neutts_codec_combo = QtWidgets.QComboBox(dialog._tts_neutts_group)
    dialog.tts_neutts_codec_combo.setEditable(True)
    dialog.tts_neutts_codec_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
    dialog.tts_neutts_codec_combo.addItems(get_neutts_codecs())
    nt_form.addRow("NeuTTS codec:", dialog.tts_neutts_codec_combo)

    dialog.tts_neutts_device_combo = QtWidgets.QComboBox(dialog._tts_neutts_group)
    dialog.tts_neutts_device_combo.addItems(get_neutts_devices())
    nt_form.addRow("NeuTTS device:", dialog.tts_neutts_device_combo)

    dialog.tts_neutts_download_btn = QtWidgets.QPushButton(
        "Install / Download NeuTTS Voice…", dialog._tts_neutts_group
    )
    download_slot = getattr(dialog, "_install_or_download_neutts_voice", None)
    if callable(download_slot):
        dialog.tts_neutts_download_btn.clicked.connect(download_slot)
    nt_form.addRow("", dialog.tts_neutts_download_btn)
    root_layout.addWidget(dialog._tts_neutts_group)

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
    dialog.tts_neutts_model_combo.currentTextChanged.connect(
        lambda _txt: refresh_neutts_voice_choices(dialog)
    )
    update_tts_engine_group_states(dialog)

    dialog._tts_tab_widget = tab_widget
    dialog._tabs.addTab(tab_widget, "Text-to-Speech")
    return tab_widget


def _selected_neutts_speaker_from_dialog(dialog: Any) -> str:
    combo = dialog.tts_neutts_speaker_combo
    text = combo.currentText().strip()
    idx = combo.currentIndex()
    if idx >= 0 and text == combo.itemText(idx).strip():
        data = combo.itemData(idx)
        if data is not None:
            return str(data).strip()
    if text.lower().startswith("auto ("):
        return ""
    return text


def refresh_neutts_voice_choices(
    dialog: Any, *, select_speaker: str | None = None
) -> None:
    """Populate the NeuTTS voice dropdown and dependent controls for the active model."""
    model = dialog.tts_neutts_model_combo.currentText().strip() or NEUTTS_DEFAULT_MODEL
    current = (
        _selected_neutts_speaker_from_dialog(dialog)
        if select_speaker is None
        else str(select_speaker or "").strip()
    )
    voices = get_neutts_voice_catalog(model=model)
    combo = dialog.tts_neutts_speaker_combo
    combo.blockSignals(True)
    try:
        combo.clear()
        combo.addItem("Auto (match detected language)", "")
        for voice in voices:
            combo.addItem(voice.display_label(), voice.id)
        if current:
            idx = combo.findData(current.lower())
            if idx < 0:
                idx = combo.findData(current)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            else:
                combo.setCurrentText(current)
        else:
            combo.setCurrentIndex(0)
    finally:
        combo.blockSignals(False)

    family = classify_neutts_model_family(model)
    dialog.tts_neutts_emotion_combo.setEnabled(family == "2e")
    dialog.tts_neutts_codec_combo.setEnabled(family == "backbone")
    dialog.tts_neutts_auto_detect_lang_check.setEnabled(family != "2e")
    if hasattr(dialog, "tts_neutts_download_btn"):
        dialog.tts_neutts_download_btn.setText(
            "Download / Prepare NeuTTS Voice"
            if is_neutts_installed(model)
            else "Install NeuTTS & Download Voice…"
        )


def update_tts_engine_group_states(dialog: Any) -> None:
    """Highlight/enable engine-specific TTS groups matching the selected engine."""
    engine = str(dialog.tts_engine_combo.currentData() or "auto").strip().lower()
    is_auto = engine == "auto"
    kokoro_group = getattr(dialog, "_tts_kokoro_group", None)
    pocket_group = getattr(dialog, "_tts_pocket_group", None)
    nt_group = getattr(dialog, "_tts_neutts_group", None)
    if kokoro_group is not None:
        kokoro_group.setEnabled(is_auto or engine == "kokoro")
    if pocket_group is not None:
        pocket_group.setEnabled(is_auto or engine == "pocket")
    if nt_group is not None:
        nt_group.setEnabled(is_auto or engine == "neutts")


def apply_tts_settings_to_form(dialog: Any, settings: Mapping[str, Any]) -> None:
    """Populate all TTS controls (including NeuTTS fields) from a settings mapping."""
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
    dialog.tts_neutts_model_combo.setCurrentText(
        str(
            settings.get(
                "neutts_model", defaults.get("neutts_model", NEUTTS_DEFAULT_MODEL)
            )
            or NEUTTS_DEFAULT_MODEL
        )
    )
    refresh_neutts_voice_choices(
        dialog,
        select_speaker=str(
            settings.get("neutts_speaker", defaults.get("neutts_speaker", "")) or ""
        ),
    )
    dialog.tts_neutts_auto_detect_lang_check.setChecked(
        bool(
            settings.get(
                "neutts_auto_detect_language",
                defaults.get("neutts_auto_detect_language", True),
            )
        )
    )
    dialog.tts_neutts_emotion_combo.setCurrentText(
        str(
            settings.get(
                "neutts_emotion",
                defaults.get("neutts_emotion", NEUTTS_DEFAULT_EMOTION),
            )
            or NEUTTS_DEFAULT_EMOTION
        )
    )
    dialog.tts_neutts_speed_spin.setValue(
        float(settings.get("neutts_speed", defaults.get("neutts_speed", 1.0)))
    )
    dialog.tts_neutts_ref_audio_edit.setText(
        str(settings.get("neutts_ref_audio_path", "") or "")
    )
    dialog.tts_neutts_ref_text_edit.setText(
        str(settings.get("neutts_ref_text", "") or "")
    )
    dialog.tts_neutts_codec_combo.setCurrentText(
        str(
            settings.get(
                "neutts_codec_repo",
                defaults.get("neutts_codec_repo", NEUTTS_DEFAULT_CODEC_REPO),
            )
            or NEUTTS_DEFAULT_CODEC_REPO
        )
    )
    dialog.tts_neutts_device_combo.setCurrentText(
        str(
            settings.get(
                "neutts_device",
                defaults.get("neutts_device", NEUTTS_DEFAULT_DEVICE),
            )
            or NEUTTS_DEFAULT_DEVICE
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
        "neutts_model": dialog.tts_neutts_model_combo.currentText().strip()
        or NEUTTS_DEFAULT_MODEL,
        "neutts_speaker": _selected_neutts_speaker_from_dialog(dialog),
        "neutts_emotion": dialog.tts_neutts_emotion_combo.currentText().strip()
        or NEUTTS_DEFAULT_EMOTION,
        "neutts_speed": float(dialog.tts_neutts_speed_spin.value()),
        "neutts_ref_audio_path": dialog.tts_neutts_ref_audio_edit.text().strip(),
        "neutts_ref_text": dialog.tts_neutts_ref_text_edit.text().strip(),
        "neutts_codec_repo": dialog.tts_neutts_codec_combo.currentText().strip()
        or NEUTTS_DEFAULT_CODEC_REPO,
        "neutts_device": dialog.tts_neutts_device_combo.currentText().strip()
        or NEUTTS_DEFAULT_DEVICE,
        "neutts_auto_detect_language": bool(
            dialog.tts_neutts_auto_detect_lang_check.isChecked()
        ),
    }
