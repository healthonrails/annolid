"""Non-modal Voice & Narration Studio dialog for Annolid.

Provides a single, easy-to-use workspace for:
  1. Configuring TTS engines (Pocket/Kyutai, Kokoro, NeuTTS, gTTS) and
     saving / exporting / importing portable shareable voice profile bundles.
  2. Speaking or exporting arbitrary text to `.wav` / `.mp3` / `.m4a`.
  3. Batch-synthesizing multi-scene voiceovers with synchronized `captions.srt`,
     stereo `master_audio.wav`, and `voiceover_manifest.json`.
"""

from __future__ import annotations

from pathlib import Path
import contextlib
import threading
from typing import Any, Callable, List, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.gui.widgets.tts_controls import TtsControlsWidget
from annolid.services.voice_service import (
    DEFAULT_TEST_SAMPLE_TEXT,
    build_voice_cli_command,
    export_speech_audio,
    list_available_engines,
    load_narration_script,
    narrate_scenes,
    parse_narration_script_text,
    speak_text,
)
from annolid.utils.tts_settings import (
    describe_tts_settings,
    list_voice_profiles,
)

_SAMPLE_SCRIPT_MD = """## Intro
Welcome to Annolid. Here is a quick walkthrough of our automated tracking and analysis workflow.

## Step 1 — Load Data
Open your recording or generate a demo dataset, then configure your preferred model preset.

## Step 2 — Review & Export
Inspect the results, export shareable HTML reports, and save your narration pack in one click.
"""


class _VoiceJobWorker(QtCore.QObject):
    progress = QtCore.Signal(int, int, str)
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(
        self, fn: Callable[[Callable[[int, int, str], None], Callable[[], bool]], Any]
    ) -> None:
        super().__init__()
        self._fn = fn
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = self._fn(
                lambda i, n, msg: self.progress.emit(int(i), int(n), str(msg)),
                self.is_cancelled,
            )
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


_RETIRING_VOICE_THREADS: List[QtCore.QThread] = []


class VoiceStudioWidget(QtWidgets.QWidget):
    """Unified Voice Settings, Audio Export, and Multi-Scene Narration Studio."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._job_thread: Optional[QtCore.QThread] = None
        self._job_worker: Optional[_VoiceJobWorker] = None
        self._active_job_kind: str = ""
        self._last_export_dir: Optional[Path] = None

        self._build_ui()
        self._refresh_header_and_cli()
        self._refresh_profile_override_combos()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # --- Top Header Banner
        header = QtWidgets.QFrame(self)
        header.setStyleSheet(
            "QFrame { background: #F0FDFA; border: 1px solid #99F6E4; border-radius: 8px; }"
        )
        h_layout = QtWidgets.QVBoxLayout(header)
        h_layout.setContentsMargins(12, 8, 12, 8)
        h_layout.setSpacing(4)

        self.header_summary_label = QtWidgets.QLabel("", header)
        self.header_summary_label.setStyleSheet(
            "font-weight: 600; font-size: 13px; color: #0F766E; border: none;"
        )
        self.header_summary_label.setWordWrap(True)
        h_layout.addWidget(self.header_summary_label)

        self.backend_status_label = QtWidgets.QLabel("", header)
        self.backend_status_label.setStyleSheet(
            "font-size: 11px; color: #475569; border: none;"
        )
        self.backend_status_label.setWordWrap(True)
        h_layout.addWidget(self.backend_status_label)
        root.addWidget(header)

        # --- Tabs
        self.tabs = QtWidgets.QTabWidget(self)
        root.addWidget(self.tabs, 1)

        self._build_voice_profiles_tab()
        self._build_speak_export_tab()
        self._build_batch_narration_tab()

        # --- Footer Progress & Cancel Bar
        footer = QtWidgets.QHBoxLayout()
        self.progress_bar = QtWidgets.QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        footer.addWidget(self.progress_bar, 1)

        self.status_label = QtWidgets.QLabel("Ready.", self)
        self.status_label.setStyleSheet("color: #334155;")
        footer.addWidget(self.status_label, 2)

        self.btn_cancel_job = QtWidgets.QPushButton("Cancel", self)
        self.btn_cancel_job.setEnabled(False)
        self.btn_cancel_job.clicked.connect(self._cancel_active_job)
        footer.addWidget(self.btn_cancel_job)
        root.addLayout(footer)

    def _build_voice_profiles_tab(self) -> None:
        tab = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(10)

        self.tts_controls = TtsControlsWidget(
            tab, show_profiles=True, show_studio_button=False
        )
        self.tts_controls.settingsChanged.connect(self._on_voice_settings_changed)
        self.tts_controls.profilesChanged.connect(self._on_profiles_changed)
        layout.addWidget(self.tts_controls)

        cli_box = QtWidgets.QGroupBox(
            "Share & Automate via CLI (annolid-run voice)", tab
        )
        cli_layout = QtWidgets.QVBoxLayout(cli_box)
        self.cli_preview_edit = QtWidgets.QLineEdit(cli_box)
        self.cli_preview_edit.setReadOnly(True)
        cli_layout.addWidget(self.cli_preview_edit)

        cli_btns = QtWidgets.QHBoxLayout()
        self.btn_copy_cli = QtWidgets.QPushButton("Copy CLI Command", cli_box)
        self.btn_copy_cli.clicked.connect(self._copy_cli_command)
        cli_btns.addWidget(self.btn_copy_cli)
        cli_btns.addStretch(1)
        cli_layout.addLayout(cli_btns)
        layout.addWidget(cli_box)

        layout.addStretch(1)
        self.tabs.addTab(tab, "1. Voice & Profiles")

    def _build_speak_export_tab(self) -> None:
        tab = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(8)

        top_row = QtWidgets.QHBoxLayout()
        top_row.addWidget(QtWidgets.QLabel("Voice Profile:", tab))
        self.speak_profile_combo = QtWidgets.QComboBox(tab)
        top_row.addWidget(self.speak_profile_combo, 1)
        btn_load_txt = QtWidgets.QPushButton("Load Text File…", tab)
        btn_load_txt.clicked.connect(self._load_speak_text_file)
        top_row.addWidget(btn_load_txt)
        layout.addLayout(top_row)

        self.speak_text_edit = QtWidgets.QPlainTextEdit(tab)
        self.speak_text_edit.setPlaceholderText(
            "Enter or paste text to preview aloud or export as WAV / MP3 / M4A…"
        )
        self.speak_text_edit.setPlainText(DEFAULT_TEST_SAMPLE_TEXT)
        layout.addWidget(self.speak_text_edit, 1)

        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(QtWidgets.QLabel("Export Path:", tab))
        self.speak_out_edit = QtWidgets.QLineEdit(tab)
        self.speak_out_edit.setPlaceholderText("output/voice_clip.wav")
        self.speak_out_edit.setText(str(Path("output") / "voice_clip.wav"))
        out_row.addWidget(self.speak_out_edit, 1)
        btn_browse_out = QtWidgets.QPushButton("Browse…", tab)
        btn_browse_out.clicked.connect(self._browse_speak_out)
        out_row.addWidget(btn_browse_out)
        layout.addLayout(out_row)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_speak_preview = QtWidgets.QPushButton("Preview Aloud", tab)
        self.btn_speak_preview.clicked.connect(self._run_speak_preview)
        btn_row.addWidget(self.btn_speak_preview)

        self.btn_speak_stop = QtWidgets.QPushButton("Stop Audio", tab)
        self.btn_speak_stop.clicked.connect(self._stop_audio)
        btn_row.addWidget(self.btn_speak_stop)

        self.btn_speak_export = QtWidgets.QPushButton("Export Audio File", tab)
        self.btn_speak_export.clicked.connect(self._run_speak_export)
        btn_row.addWidget(self.btn_speak_export)

        self.btn_speak_open_dir = QtWidgets.QPushButton("Open Output Folder", tab)
        self.btn_speak_open_dir.clicked.connect(self._open_last_export_dir)
        btn_row.addWidget(self.btn_speak_open_dir)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.tabs.addTab(tab, "2. Speak & Export Audio")

    def _build_batch_narration_tab(self) -> None:
        tab = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(8)

        top_row = QtWidgets.QHBoxLayout()
        top_row.addWidget(QtWidgets.QLabel("Voice Profile:", tab))
        self.narrate_profile_combo = QtWidgets.QComboBox(tab)
        top_row.addWidget(self.narrate_profile_combo, 1)

        btn_load_script = QtWidgets.QPushButton("Load Script (.json/.md/.txt)…", tab)
        btn_load_script.clicked.connect(self._load_narration_script_file)
        top_row.addWidget(btn_load_script)

        btn_sample = QtWidgets.QPushButton("Insert Sample", tab)
        btn_sample.clicked.connect(
            lambda: self.narrate_script_edit.setPlainText(_SAMPLE_SCRIPT_MD)
        )
        top_row.addWidget(btn_sample)
        layout.addLayout(top_row)

        self.narrate_script_edit = QtWidgets.QPlainTextEdit(tab)
        self.narrate_script_edit.setPlaceholderText(
            "Write scenes using '## Scene Title' Markdown headings or blank-line paragraphs…"
        )
        self.narrate_script_edit.setPlainText(_SAMPLE_SCRIPT_MD)
        layout.addWidget(self.narrate_script_edit, 1)

        opts = QtWidgets.QFormLayout()
        out_row = QtWidgets.QHBoxLayout()
        self.narrate_out_dir_edit = QtWidgets.QLineEdit(tab)
        self.narrate_out_dir_edit.setText(
            str(Path("output") / "videos" / "narration_pack")
        )
        out_row.addWidget(self.narrate_out_dir_edit, 1)
        btn_out_dir = QtWidgets.QPushButton("Folder…", tab)
        btn_out_dir.clicked.connect(self._browse_narrate_out_dir)
        out_row.addWidget(btn_out_dir)
        opts.addRow("Output Folder:", out_row)

        checks_row = QtWidgets.QHBoxLayout()
        self.chk_master_wav = QtWidgets.QCheckBox("Master Stereo WAV", tab)
        self.chk_master_wav.setChecked(True)
        checks_row.addWidget(self.chk_master_wav)

        self.chk_write_srt = QtWidgets.QCheckBox("Generate SRT Captions", tab)
        self.chk_write_srt.setChecked(True)
        checks_row.addWidget(self.chk_write_srt)

        self.chk_add_chimes = QtWidgets.QCheckBox("Scene Transition Chimes", tab)
        self.chk_add_chimes.setChecked(False)
        checks_row.addWidget(self.chk_add_chimes)

        checks_row.addWidget(QtWidgets.QLabel("Sentence Pause (s):", tab))
        self.narrate_pause_spin = QtWidgets.QDoubleSpinBox(tab)
        self.narrate_pause_spin.setRange(0.0, 2.0)
        self.narrate_pause_spin.setSingleStep(0.05)
        self.narrate_pause_spin.setDecimals(2)
        self.narrate_pause_spin.setValue(0.22)
        checks_row.addWidget(self.narrate_pause_spin)
        checks_row.addStretch(1)
        opts.addRow("Outputs:", checks_row)
        layout.addLayout(opts)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_run_narration = QtWidgets.QPushButton("Generate Narration Pack", tab)
        self.btn_run_narration.clicked.connect(self._run_batch_narration)
        btn_row.addWidget(self.btn_run_narration)

        self.btn_open_narration_dir = QtWidgets.QPushButton("Open Output Folder", tab)
        self.btn_open_narration_dir.clicked.connect(self._open_narration_dir)
        btn_row.addWidget(self.btn_open_narration_dir)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.narrate_log_edit = QtWidgets.QPlainTextEdit(tab)
        self.narrate_log_edit.setReadOnly(True)
        self.narrate_log_edit.setMaximumHeight(110)
        layout.addWidget(self.narrate_log_edit)

        self.tabs.addTab(tab, "3. Batch Narration & Captions")

    # -------------------- Public helpers

    def select_tab(self, tab_name: str) -> None:
        key = str(tab_name or "").strip().lower()
        mapping = {
            "voice": 0,
            "profiles": 0,
            "speak": 1,
            "export": 1,
            "narrate": 2,
            "batch": 2,
        }
        idx = mapping.get(key, 0)
        self.tabs.setCurrentIndex(idx)

    def refresh(self) -> None:
        self.tts_controls.reload_from_disk()
        self._refresh_header_and_cli()
        self._refresh_profile_override_combos()

    # -------------------- Slots & Actions

    def _on_voice_settings_changed(self, _settings: dict) -> None:
        self._refresh_header_and_cli()

    def _on_profiles_changed(self) -> None:
        self._refresh_header_and_cli()
        self._refresh_profile_override_combos()

    def _refresh_header_and_cli(self) -> None:
        cur = self.tts_controls.current_settings()
        self.header_summary_label.setText(
            f"Active Annolid Voice: {describe_tts_settings(cur)}"
        )
        engines = list_available_engines()
        chips = [
            f"{info['label'].split(' ')[0]}: {'ready' if info['available'] else 'not installed'}"
            for key, info in engines.items()
            if key in {"pocket", "kokoro", "neutts", "gtts", "ffmpeg"}
        ]
        self.backend_status_label.setText("  |  ".join(chips))

        selected_prof = (
            str(self.tts_controls.profile_combo.currentData() or "").strip() or None
        )
        self.cli_preview_edit.setText(
            build_voice_cli_command(cur, profile=selected_prof, out_path="speech.wav")
        )

    def _refresh_profile_override_combos(self) -> None:
        profiles = list_voice_profiles()
        for combo in (self.speak_profile_combo, self.narrate_profile_combo):
            prev = str(combo.currentData() or "")
            combo.blockSignals(True)
            try:
                combo.clear()
                combo.addItem("(Active Voice Settings)", "")
                for name, entry in profiles.items():
                    combo.addItem(
                        f"{name} — {describe_tts_settings(entry['settings'])}",
                        name,
                    )
                if prev:
                    idx = combo.findData(prev)
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
            finally:
                combo.blockSignals(False)

    def _copy_cli_command(self) -> None:
        cmd = self.cli_preview_edit.text().strip()
        if not cmd:
            return
        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            cb.setText(cmd)
        self.status_label.setText("Copied CLI command to clipboard.")

    def _load_speak_text_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Text or Markdown File",
            str(Path.home()),
            "Text / Markdown (*.txt *.md);;All Files (*)",
        )
        if path:
            try:
                self.speak_text_edit.setPlainText(
                    Path(path).read_text(encoding="utf-8")
                )
            except OSError as exc:
                QtWidgets.QMessageBox.warning(self, "Could Not Read File", str(exc))

    def _browse_speak_out(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Speech Audio",
            self.speak_out_edit.text().strip() or str(Path.home() / "speech.wav"),
            "WAV Audio (*.wav);;MP3 Audio (*.mp3);;M4A Audio (*.m4a);;FLAC Audio (*.flac)",
        )
        if path:
            self.speak_out_edit.setText(path)

    def _load_narration_script_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load Narration Script",
            str(Path.home()),
            "Narration Scripts (*.json *.md *.txt);;All Files (*)",
        )
        if not path:
            return
        try:
            src = Path(path)
            if src.suffix.lower() == ".json":
                scenes = load_narration_script(src)
                md = "\n\n".join(f"## {s.id}\n{s.text}" for s in scenes)
                self.narrate_script_edit.setPlainText(md)
            else:
                self.narrate_script_edit.setPlainText(src.read_text(encoding="utf-8"))
            self.status_label.setText(f"Loaded script: {src.name}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Could Not Load Script", str(exc))

    def _browse_narrate_out_dir(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Narration Output Folder",
            self.narrate_out_dir_edit.text().strip() or str(Path.home()),
        )
        if folder:
            self.narrate_out_dir_edit.setText(folder)

    def _stop_audio(self) -> None:
        from annolid.utils.audio_playback import stop_audio_playback

        stop_audio_playback()
        self.status_label.setText("Audio playback stopped.")

    def _set_busy(self, busy: bool) -> None:
        for btn in (
            self.btn_speak_preview,
            self.btn_speak_export,
            self.btn_run_narration,
        ):
            btn.setEnabled(not busy)
        self.btn_cancel_job.setEnabled(busy)
        self.progress_bar.setVisible(busy)
        if not busy:
            self.progress_bar.setValue(0)

    def _start_job(
        self,
        kind: str,
        fn: Callable[[Callable[[int, int, str], None], Callable[[], bool]], Any],
    ) -> None:
        if self._job_thread is not None:
            self.status_label.setText("A voice job is already running.")
            return
        self._active_job_kind = kind
        self._set_busy(True)
        self.progress_bar.setRange(0, 0)
        self.status_label.setText("Running voice synthesis…")

        from annolid.gui.qt_threads import anchor_thread

        thread = configure_worker_thread_stack(QtCore.QThread())
        worker = _VoiceJobWorker(fn)
        worker.moveToThread(thread)
        anchor_thread(thread, worker)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_job_progress)
        worker.succeeded.connect(self._on_job_succeeded)
        worker.failed.connect(self._on_job_failed)
        worker.finished.connect(self._on_job_finished)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)

        self._job_thread = thread
        self._job_worker = worker
        thread.start()

    def shutdown_workers(self, timeout_ms: int = 2000) -> None:
        """Stop audio playback and cleanly wait for or detach active background threads."""
        from annolid.gui.qt_threads import retire_thread

        with contextlib.suppress(Exception):
            self.tts_controls.shutdown_workers(timeout_ms=timeout_ms)
        if self._job_worker is not None:
            self._job_worker.cancel()
        with contextlib.suppress(Exception):
            from annolid.utils.audio_playback import stop_audio_playback

            stop_audio_playback()
        thread = self._job_thread
        worker = self._job_worker
        self._job_thread = None
        self._job_worker = None
        if worker is not None:
            for sig, slot in (
                (worker.progress, self._on_job_progress),
                (worker.succeeded, self._on_job_succeeded),
                (worker.failed, self._on_job_failed),
                (worker.finished, self._on_job_finished),
            ):
                with contextlib.suppress(Exception):
                    sig.disconnect(slot)
        if thread is not None:
            retire_thread(
                thread, worker, wait_ms=max(0, int(timeout_ms)), delete_later=True
            )

    def _cancel_active_job(self) -> None:
        if self._job_worker is not None:
            self._job_worker.cancel()
            self.status_label.setText("Cancelling…")

    @QtCore.Slot(int, int, str)
    def _on_job_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(current)
        self.status_label.setText(message)

    @QtCore.Slot(object)
    def _on_job_succeeded(self, result: Any) -> None:
        if self._active_job_kind == "speak_preview":
            self.status_label.setText(
                f"Played {result.duration_s:.2f}s ({describe_tts_settings(result.settings_used)})."
            )
        elif self._active_job_kind == "speak_export":
            if result.output_path is not None:
                self._last_export_dir = Path(result.output_path).parent
            self.status_label.setText(
                f"Exported {result.duration_s:.2f}s -> {result.output_path}"
            )
        elif self._active_job_kind == "batch_narration":
            self._last_export_dir = Path(result.output_dir)
            lines = [
                f"Generated {len(result.clips)} clips ({result.total_duration_s:.2f}s) in {result.output_dir}",
                f"Voice: {describe_tts_settings(result.settings_used)}",
                f"Manifest: {result.manifest_path.name}",
            ]
            if result.master_audio_path:
                lines.append(f"Master WAV: {result.master_audio_path.name}")
            if result.srt_path:
                lines.append(f"Captions SRT: {result.srt_path.name}")
            self.narrate_log_edit.setPlainText("\n".join(lines))
            self.status_label.setText(
                f"Narration pack ready ({len(result.clips)} clips, {result.total_duration_s:.1f}s)."
            )

    @QtCore.Slot(str)
    def _on_job_failed(self, error: str) -> None:
        self.status_label.setText(f"Voice job failed: {error}")

    @QtCore.Slot()
    def _on_job_finished(self) -> None:
        self._set_busy(False)
        self._job_thread = None
        self._job_worker = None
        self._active_job_kind = ""

    def _run_speak_preview(self) -> None:
        text = self.speak_text_edit.toPlainText().strip()
        if not text:
            self.status_label.setText("Enter text before previewing.")
            return
        prof = str(self.speak_profile_combo.currentData() or "").strip() or None
        settings = None if prof else self.tts_controls.current_settings()
        from annolid.gui.widgets.tts_controls import ensure_neutts_gui_ready

        if not ensure_neutts_gui_ready(self, settings, profile=prof):
            self.status_label.setText("NeuTTS installation cancelled.")
            return
        self._refresh_header_and_cli()

        self._start_job(
            "speak_preview",
            lambda progress, cancel: speak_text(
                text,
                blocking=True,
                profile=prof,
                settings=settings,
                progress_callback=progress,
                cancel_check=cancel,
            ),
        )

    def _run_speak_export(self) -> None:
        text = self.speak_text_edit.toPlainText().strip()
        out_path = self.speak_out_edit.text().strip()
        if not text:
            self.status_label.setText("Enter text before exporting.")
            return
        if not out_path:
            self.status_label.setText("Choose an output file path.")
            return
        prof = str(self.speak_profile_combo.currentData() or "").strip() or None
        settings = None if prof else self.tts_controls.current_settings()
        from annolid.gui.widgets.tts_controls import ensure_neutts_gui_ready

        if not ensure_neutts_gui_ready(self, settings, profile=prof):
            self.status_label.setText("NeuTTS installation cancelled.")
            return
        self._refresh_header_and_cli()

        self._start_job(
            "speak_export",
            lambda progress, cancel: export_speech_audio(
                text,
                out_path,
                profile=prof,
                settings=settings,
                progress_callback=progress,
                cancel_check=cancel,
            ),
        )

    def _run_batch_narration(self) -> None:
        scenes = parse_narration_script_text(self.narrate_script_edit.toPlainText())
        if not scenes:
            self.status_label.setText("Enter at least one scene paragraph or heading.")
            return
        out_dir = self.narrate_out_dir_edit.text().strip()
        if not out_dir:
            self.status_label.setText("Choose an output folder.")
            return

        prof = str(self.narrate_profile_combo.currentData() or "").strip() or None
        settings = None if prof else self.tts_controls.current_settings()
        from annolid.gui.widgets.tts_controls import ensure_neutts_gui_ready

        if not ensure_neutts_gui_ready(self, settings, profile=prof):
            self.status_label.setText("NeuTTS installation cancelled.")
            return
        self._refresh_header_and_cli()
        write_master = bool(self.chk_master_wav.isChecked())
        write_srt = bool(self.chk_write_srt.isChecked())
        add_chimes = bool(self.chk_add_chimes.isChecked())
        pause_s = float(self.narrate_pause_spin.value())

        self._start_job(
            "batch_narration",
            lambda progress, cancel: narrate_scenes(
                scenes,
                out_dir,
                profile=prof,
                settings=settings,
                sentence_pause_s=pause_s,
                write_master_wav=write_master,
                write_srt=write_srt,
                add_chimes=add_chimes,
                progress_callback=progress,
                cancel_check=cancel,
            ),
        )

    def _open_last_export_dir(self) -> None:
        folder = (
            self._last_export_dir
            or Path(self.speak_out_edit.text().strip() or "output").parent
        )
        if folder.exists():
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(folder.resolve()))
            )

    def _open_narration_dir(self) -> None:
        folder = Path(self.narrate_out_dir_edit.text().strip() or "output")
        if folder.exists():
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(folder.resolve()))
            )


class VoiceStudioDialog(QtWidgets.QDialog):
    """Non-modal desktop dialog hosting ``VoiceStudioWidget``."""

    def __init__(
        self,
        *,
        initial_tab: str = "voice",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Annolid Voice & Narration Studio")
        self.resize(780, 680)
        self.setModal(False)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.studio = VoiceStudioWidget(self)
        self.studio.select_tab(initial_tab)
        layout.addWidget(self.studio)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self.studio.shutdown_workers()
        super().closeEvent(event)
