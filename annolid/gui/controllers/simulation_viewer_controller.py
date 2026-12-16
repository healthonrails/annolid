"""Controller for FlyBody, Rat NCAP, and 3D simulation viewer dialogs and subprocess rollouts."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from qtpy import QtCore, QtWidgets

from annolid.gui.flybody_support import (
    FLYBODY_GITHUB_URL,
    build_clone_flybody_command,
    build_live_flybody_command,
    build_setup_flybody_command,
    default_flybody_install_dir,
    pick_ready_flybody_runtime,
    summarize_flybody_status,
)
from annolid.gui.threejs_examples import generate_threejs_example
from annolid.gui.workers import FlexibleWorker
from annolid.simulation import (
    SimulationRunRequest,
    build_default_output_path,
    run_simulation_workflow,
)
from annolid.utils.logger import logger

__all__ = ["SimulationViewerController"]

_LIVE_FLYBODY_EXAMPLE_STEPS = 96
_LIVE_FLYBODY_EXAMPLE_SEED = 7
_LIVE_FLYBODY_SUBPROCESS_TIMEOUT_SECONDS = 45.0


class SimulationViewerController:
    """Coordinate FlyBody/Rat NCAP status dialogs, live rollouts, install, and 3D simulation runs."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def _parent_qobject(self) -> QtCore.QObject | None:
        return self._window if isinstance(self._window, QtCore.QObject) else None

    def _win_method(self, name: str, fallback: Any) -> Any:
        fn = getattr(self._window, name, None)
        return fn if callable(fn) else fallback

    def _show_status_message(self, message: str, timeout_ms: int = 4000) -> None:
        status_bar_fn = getattr(self._window, "statusBar", None)
        if not callable(status_bar_fn):
            return
        try:
            bar = status_bar_fn()
            if bar is not None:
                bar.showMessage(message, timeout_ms)
        except (AttributeError, RuntimeError, TypeError):
            logger.debug(
                "Failed showing simulation viewer status message", exc_info=True
            )

    def start_live_flybody_example(self) -> None:
        self._win_method(
            "_start_live_flybody_behavior_example",
            self.start_live_flybody_behavior_example,
        )(
            behavior="walk_imitation",
            label=self._tr("FlyBody Live Walk"),
        )

    def start_live_flybody_behavior_example(self, *, behavior: str, label: str) -> None:
        win = self._window
        resolve_mgr = getattr(win, "_resolve_threejs_manager", None)
        manager = (
            resolve_mgr()
            if callable(resolve_mgr)
            else getattr(win, "threejs_manager", None)
        )
        if manager is None:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                label,
                self._tr("Three.js canvas is not available in this session."),
            )
            return
        show_static = getattr(win, "_show_flybody_static_example", None)
        if callable(show_static):
            show_static(manager)
        if self._win_method(
            "_start_live_flybody_example",
            self.start_live_flybody_process,
        )(manager, behavior=behavior, label=label):
            return
        QtWidgets.QMessageBox.information(
            self._parent_widget(),
            label,
            self._tr(
                "A ready FlyBody runtime was not found.\n\n"
                "Open 'FlyBody Status…' to inspect setup, or use 'Run Simulation to 3D Viewer…' with another backend."
            ),
        )

    def handle_flybody_viewer_command(self, action: str, behavior: str) -> None:
        if action == "stop":
            self._win_method(
                "_stop_live_flybody_example",
                self.stop_live_flybody_example,
            )()
            return
        self._win_method(
            "_start_live_flybody_behavior_example",
            self.start_live_flybody_behavior_example,
        )(
            behavior=behavior or "walk_imitation",
            label=self._tr("FlyBody Live Simulation"),
        )

    def flybody_runtime_summary_lines(
        self,
        *,
        summarize_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> tuple[list[str], bool]:
        summary = (summarize_fn or summarize_flybody_status)()
        lines = [
            f"Repo: {summary['repo_root']}"
            if summary.get("repo_root")
            else "Repo: missing",
        ]
        for candidate in summary.get("candidates", []):
            python = str(candidate.get("python") or "").strip()
            exists = bool(candidate.get("exists"))
            if not python:
                continue
            if not exists:
                lines.append(f"Python: {python} [missing]")
                continue
            status = "ready" if candidate.get("ready") else "not ready"
            reason = str(
                candidate.get("error") or candidate.get("stderr") or ""
            ).strip()
            line = f"Python: {python} [{status}]"
            if reason:
                line += f" - {reason}"
            lines.append(line)
        if len(lines) == 1:
            lines.append("Python: no FlyBody runtime candidates found")
        return lines, bool(summary.get("ready"))

    def show_flybody_status_dialog(self) -> None:
        win = self._window
        lines, ready = self._win_method(
            "_flybody_runtime_summary_lines",
            self.flybody_runtime_summary_lines,
        )()
        dialog = QtWidgets.QDialog(self._parent_widget())
        dialog.setWindowTitle(self._tr("FlyBody Setup"))
        layout = QtWidgets.QVBoxLayout(dialog)

        summary_label = QtWidgets.QLabel(
            self._tr("Optional FlyBody support for live 3D examples and simulation."),
            dialog,
        )
        summary_label.setWordWrap(True)
        layout.addWidget(summary_label)

        status_label = QtWidgets.QLabel(
            self._tr("Status: Ready") if ready else self._tr("Status: Setup Needed"),
            dialog,
        )
        layout.addWidget(status_label)

        details = QtWidgets.QPlainTextEdit(dialog)
        details.setReadOnly(True)
        details.setPlainText("\n".join(lines))
        details.setMinimumHeight(180)
        layout.addWidget(details, 1)

        buttons = QtWidgets.QDialogButtonBox(dialog)
        refresh_button = buttons.addButton(
            self._tr("Refresh"),
            QtWidgets.QDialogButtonBox.ActionRole,
        )
        open_button = buttons.addButton(
            self._tr("Open Example"),
            QtWidgets.QDialogButtonBox.ActionRole,
        )
        install_button = buttons.addButton(
            self._tr("Install / Update"),
            QtWidgets.QDialogButtonBox.ActionRole,
        )
        close_button = buttons.addButton(QtWidgets.QDialogButtonBox.Close)
        layout.addWidget(buttons)

        refresh_button.clicked.connect(dialog.accept)
        open_button.clicked.connect(lambda: dialog.done(2))
        install_button.clicked.connect(lambda: dialog.done(3))
        close_button.clicked.connect(dialog.reject)

        result = dialog.exec_()
        if result == QtWidgets.QDialog.Accepted:
            self._win_method(
                "show_flybody_status_dialog",
                self.show_flybody_status_dialog,
            )()
            return
        if result == 2:
            open_example = getattr(win, "open_threejs_example", None)
            if callable(open_example):
                open_example("flybody_simulation_json")
            return
        if result == 3:
            self._win_method(
                "install_flybody_optional",
                self.install_flybody_optional,
            )()

    def show_rat_ncap_status_dialog(self) -> None:
        from annolid.gui.rat_ncap_support import summarize_rat_ncap_status

        win = self._window
        summary = summarize_rat_ncap_status()
        lines = [
            f"External rat-ncap repo: {summary.get('repo_root') or 'not configured (using built-in Rat NCAP)'}",
            f"MuJoCo rat.xml: {summary.get('rat_xml_path') or 'not found (built-in 3D & NumPy physics active)'}",
            f"MuJoCo Rat v2 physics ready: {bool(summary.get('mujoco_rat_ready'))}",
        ]
        for cand in summary.get("candidates") or []:
            py = cand.get("python", "")
            status = "ready" if cand.get("ready") else "not ready"
            mj = "mujoco=yes" if cand.get("mujoco_available") else "mujoco=no"
            lines.append(f"Python: {py} [{status}; {mj}]")

        dialog = QtWidgets.QDialog(self._parent_widget())
        dialog.setWindowTitle(self._tr("Rat NCAP Setup & Status"))
        layout = QtWidgets.QVBoxLayout(dialog)

        summary_label = QtWidgets.QLabel(
            self._tr(
                "Rat v2 / Rat NCAP biomechanical simulation (38 DOFs, spinal RG circuit, "
                "flexor-extensor spring muscles, and in-silico ablations)."
            ),
            dialog,
        )
        summary_label.setWordWrap(True)
        layout.addWidget(summary_label)

        ready = bool(summary.get("ready"))
        status_label = QtWidgets.QLabel(
            self._tr("Status: Ready (Built-in Rat NCAP)")
            if ready
            else self._tr("Status: Check Python Environment"),
            dialog,
        )
        layout.addWidget(status_label)

        details = QtWidgets.QPlainTextEdit(dialog)
        details.setReadOnly(True)
        details.setPlainText("\n".join(lines))
        details.setMinimumHeight(160)
        layout.addWidget(details, 1)

        buttons = QtWidgets.QDialogButtonBox(dialog)
        open_3d_btn = buttons.addButton(
            self._tr("Open Rat 3D Simulation"),
            QtWidgets.QDialogButtonBox.ActionRole,
        )
        open_payload_btn = buttons.addButton(
            self._tr("Open Gait Rollout"),
            QtWidgets.QDialogButtonBox.ActionRole,
        )
        buttons.addButton(QtWidgets.QDialogButtonBox.Close)
        layout.addWidget(buttons)

        open_3d_btn.clicked.connect(lambda: dialog.done(2))
        open_payload_btn.clicked.connect(lambda: dialog.done(3))
        buttons.rejected.connect(dialog.reject)

        result = dialog.exec_()
        open_example = getattr(win, "open_threejs_example", None)
        if result == 2 and callable(open_example):
            open_example("rat_ncap_html")
        elif result == 3 and callable(open_example):
            open_example("rat_ncap_simulation_json")

    def start_live_flybody_process(
        self,
        manager: Any,
        *,
        behavior: str,
        label: str,
        is_recent_payload_fn: Callable[..., bool] | None = None,
        pick_runtime_fn: Callable[[], tuple[Any, Any]] | None = None,
        generate_example_fn: Callable[..., Any] | None = None,
        prepare_payload_fn: Callable[..., str] | None = None,
        read_log_tail_fn: Callable[..., str] | None = None,
    ) -> bool:
        from annolid.gui.mixins import viewer_tools_mixin as vtm

        win = self._window
        check_recent = is_recent_payload_fn or vtm._is_recent_live_flybody_payload
        pick_runtime = pick_runtime_fn or pick_ready_flybody_runtime
        gen_example = generate_example_fn or generate_threejs_example
        prepare_payload = prepare_payload_fn or vtm._prepare_live_flybody_view_payload
        read_tail = read_log_tail_fn or vtm._read_log_tail

        base_dir = Path(tempfile.gettempdir()) / "annolid_threejs_examples"
        base_dir.mkdir(parents=True, exist_ok=True)
        payload_path = base_dir / f"flybody_live_{behavior}.json"
        if check_recent(payload_path, behavior=behavior, controller="connectome"):
            logger.info("Reusing cached live FlyBody example payload: %s", payload_path)
            manager.update_simulation_in_viewer(
                str(payload_path), title=f"flybody_live_{behavior}"
            )
            self._show_status_message(
                self._tr("Reused recent FlyBody live example in 3D viewer."),
                4000,
            )
            return True

        runtime_python, _probe = pick_runtime()
        if runtime_python is None:
            self._show_status_message(
                self._tr(
                    "FlyBody 3D example loaded. No ready FlyBody runtime found for live simulation."
                ),
                5000,
            )
            return False

        self._teardown_live_flybody_process(announce=False)

        progress = QtWidgets.QProgressDialog(
            self._tr("Preparing live FlyBody simulation…"),
            "",
            0,
            0,
            self._parent_widget(),
        )
        progress.setWindowTitle(label)
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setLabelText(
            self._tr(
                "FlyBody 3D example is open. Live motion will replace it when ready."
            )
        )

        progress.setCancelButtonText(self._tr("Cancel"))
        progress.setWindowModality(QtCore.Qt.NonModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)

        process = QtCore.QProcess(self._parent_qobject())
        log_path = base_dir / "flybody_live_rollout.log"
        process.setWorkingDirectory(str(Path.cwd()))
        process.setProgram(str(runtime_python))
        process.setArguments(
            build_live_flybody_command(
                runtime_python,
                out_path=payload_path,
                steps=_LIVE_FLYBODY_EXAMPLE_STEPS,
                seed=_LIVE_FLYBODY_EXAMPLE_SEED,
                behavior=behavior,
            )[1:]
        )
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        process.setStandardOutputFile(str(log_path))

        started = time.perf_counter()
        timeout_timer = QtCore.QTimer(self._parent_qobject())
        timeout_timer.setSingleShot(True)

        win._flybody_live_process = process
        win._flybody_live_progress = progress
        win._flybody_live_timeout_timer = timeout_timer
        settled = False

        def _cleanup_process() -> None:
            timeout_timer.stop()
            try:
                progress.close()
                progress.deleteLater()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed closing FlyBody live rollout progress dialog", exc_info=True
                )
            if getattr(win, "_flybody_live_process", None) is process:
                win._flybody_live_process = None
            if getattr(win, "_flybody_live_progress", None) is progress:
                win._flybody_live_progress = None
            if getattr(win, "_flybody_live_timeout_timer", None) is timeout_timer:
                win._flybody_live_timeout_timer = None
            try:
                process.deleteLater()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed scheduling FlyBody QProcess deletion", exc_info=True
                )
            try:
                timeout_timer.deleteLater()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed scheduling FlyBody timeout timer deletion", exc_info=True
                )

        def _handle_failure(detail: str) -> None:
            _cleanup_process()
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                label,
                self._tr(
                    "Live FlyBody rollout failed. Falling back to the bundled example.\n%1"
                ).replace("%1", detail),
            )
            try:
                fallback_path = gen_example("flybody_simulation_json", base_dir)
                manager.show_simulation_in_viewer(fallback_path)
            except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed loading bundled FlyBody fallback simulation", exc_info=True
                )

        def _on_timeout() -> None:
            nonlocal settled
            if settled or getattr(win, "_flybody_live_process", None) is not process:
                return
            settled = True
            if process.state() != QtCore.QProcess.NotRunning:
                process.kill()
            detail = read_tail(log_path) or (
                f"Timed out after {_LIVE_FLYBODY_SUBPROCESS_TIMEOUT_SECONDS:.0f}s."
            )
            _handle_failure(detail)

        def _on_canceled() -> None:
            nonlocal settled
            if settled or getattr(win, "_flybody_live_process", None) is not process:
                return
            settled = True
            _cleanup_process()
            if process.state() != QtCore.QProcess.NotRunning:
                process.kill()
            self._show_status_message(
                self._tr("Canceled live FlyBody simulation startup."),
                4000,
            )

        def _on_finished(exit_code: int, exit_status: Any) -> None:
            nonlocal settled
            if settled or getattr(win, "_flybody_live_process", None) is not process:
                return
            settled = True
            if exit_status != QtCore.QProcess.NormalExit or exit_code != 0:
                detail = read_tail(log_path) or (
                    f"Command exited with status {exit_code}."
                )
                _handle_failure(detail)
                return
            try:
                prepared_path = prepare_payload(payload_path, base_dir=base_dir)
            except Exception as exc:
                _handle_failure(str(exc))
                return
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "Prepared live FlyBody example in %.1fms using %s",
                elapsed_ms,
                prepared_path,
            )
            _cleanup_process()
            manager.update_simulation_in_viewer(
                prepared_path,
                title=f"flybody_live_{behavior}",
            )
            self._show_status_message(
                self._tr("FlyBody live rollout opened in 3D viewer."),
                4000,
            )

        timeout_timer.timeout.connect(_on_timeout)
        progress.canceled.connect(_on_canceled)
        process.finished.connect(_on_finished)
        progress.show()
        timeout_timer.start(int(_LIVE_FLYBODY_SUBPROCESS_TIMEOUT_SECONDS * 1000.0))
        process.start()
        return True

    def _teardown_live_flybody_process(self, *, announce: bool) -> None:
        win = self._window
        process = getattr(win, "_flybody_live_process", None)
        progress = getattr(win, "_flybody_live_progress", None)
        timeout_timer = getattr(win, "_flybody_live_timeout_timer", None)
        # Clear active references before killing the process so any queued
        # QProcess.finished signal observes teardown and does not show a failure dialog.
        win._flybody_live_process = None
        win._flybody_live_progress = None
        win._flybody_live_timeout_timer = None
        if timeout_timer is not None:
            try:
                timeout_timer.stop()
                timeout_timer.deleteLater()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed stopping FlyBody timeout timer on teardown", exc_info=True
                )
        if progress is not None:
            try:
                progress.close()
                progress.deleteLater()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed closing FlyBody progress dialog on stop", exc_info=True
                )
        if process is not None:
            try:
                if process.state() != QtCore.QProcess.NotRunning:
                    process.kill()
                process.deleteLater()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed stopping FlyBody live process on teardown", exc_info=True
                )
        if announce:
            self._show_status_message(
                self._tr("Stopped live FlyBody simulation."),
                4000,
            )

    def stop_live_flybody_example(self) -> None:
        self._teardown_live_flybody_process(announce=True)

    def install_flybody_optional(
        self,
        *,
        run_logged_subprocess_fn: Callable[..., None] | None = None,
    ) -> None:
        from annolid.gui.mixins import viewer_tools_mixin as vtm

        run_logged = run_logged_subprocess_fn or vtm._run_logged_subprocess
        dialog = QtWidgets.QDialog(self._parent_widget())
        dialog.setWindowTitle(self._tr("Install FlyBody (Optional)"))
        layout = QtWidgets.QFormLayout(dialog)

        repo_edit = QtWidgets.QLineEdit(FLYBODY_GITHUB_URL, dialog)
        dest_edit = QtWidgets.QLineEdit(str(default_flybody_install_dir()), dialog)
        venv_edit = QtWidgets.QLineEdit(str(Path.cwd() / ".venv311"), dialog)
        python_edit = QtWidgets.QLineEdit("3.12", dialog)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        layout.addRow(self._tr("GitHub URL"), repo_edit)
        layout.addRow(self._tr("Clone Destination"), dest_edit)
        layout.addRow(self._tr("Virtual Env"), venv_edit)
        layout.addRow(self._tr("Python Version"), python_edit)
        layout.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)

        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return

        repo_url = repo_edit.text().strip() or FLYBODY_GITHUB_URL
        dest = Path(
            dest_edit.text().strip() or default_flybody_install_dir()
        ).expanduser()
        venv_dir = Path(
            venv_edit.text().strip() or (Path.cwd() / ".venv311")
        ).expanduser()
        python_version = python_edit.text().strip() or "3.12"

        self._teardown_live_flybody_process(announce=False)

        progress = QtWidgets.QProgressDialog(
            self._tr("Installing optional FlyBody support…"),
            "",
            0,
            0,
            self._parent_widget(),
        )
        progress.setWindowTitle(self._tr("Install FlyBody"))
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)
        progress.setWindowModality(QtCore.Qt.WindowModal)

        def _task() -> str:
            install_timeout_s = max(
                600.0, float(_LIVE_FLYBODY_SUBPROCESS_TIMEOUT_SECONDS)
            )
            if not dest.exists():
                clone_cmd = build_clone_flybody_command(repo_url, dest)
                run_logged(
                    clone_cmd,
                    cwd=str(Path.cwd()),
                    timeout_seconds=install_timeout_s,
                )
            setup_cmd = build_setup_flybody_command(
                repo_root=Path.cwd(),
                flybody_path=dest,
                venv_dir=venv_dir,
                python_version=python_version,
            )
            run_logged(
                setup_cmd,
                cwd=str(Path.cwd()),
                timeout_seconds=install_timeout_s,
            )
            return str(dest)

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = FlexibleWorker(_task)
        thread, bridge = attach_worker_to_thread(worker, owner=self._parent_qobject())

        def _finish(result: Any) -> None:
            try:
                progress.close()
                progress.deleteLater()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed closing FlyBody install progress dialog", exc_info=True
                )
            if isinstance(result, Exception):
                QtWidgets.QMessageBox.warning(
                    self._parent_widget(),
                    self._tr("Install FlyBody"),
                    self._tr("FlyBody install failed:\n%1").replace("%1", str(result)),
                )
                return
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("Install FlyBody"),
                self._tr(
                    "FlyBody was prepared at:\n%1\n\n"
                    "You can now reopen the FlyBody Simulation Example or run the FlyBody 3D workflow."
                ).replace("%1", str(result)),
            )

        bridge.connect(worker.finished_signal, _finish, arity=1)
        worker.finished_signal.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run)
        progress.show()
        thread.start()

    def open_simulation_3d_viewer(self) -> None:
        win = self._window
        resolve_mgr = getattr(win, "_resolve_threejs_manager", None)
        manager = (
            resolve_mgr()
            if callable(resolve_mgr)
            else getattr(win, "threejs_manager", None)
        )
        if manager is None:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Simulation Viewer"),
                self._tr("Three.js canvas is not available in this session."),
            )
            return
        start_dir = getattr(win, "lastOpenDir", str(Path.home()))
        filters = self._tr(
            "Simulation Output (*.ndjson);;JSON Files (*.json);;All Files (*)"
        )
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self._parent_widget(),
            self._tr("Open FlyBody / Simulation Output"),
            start_dir,
            filters,
        )
        if not filename:
            return
        win.lastOpenDir = str(Path(filename).parent)
        manager.show_simulation_in_viewer(filename)

    def run_simulation_3d_viewer(
        self,
        *,
        run_simulation_workflow_fn: Callable[..., Any] | None = None,
    ) -> None:
        win = self._window
        resolve_mgr = getattr(win, "_resolve_threejs_manager", None)
        manager = (
            resolve_mgr()
            if callable(resolve_mgr)
            else getattr(win, "threejs_manager", None)
        )
        if manager is None:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Simulation Viewer"),
                self._tr("Three.js canvas is not available in this session."),
            )
            return

        dialog = QtWidgets.QDialog(self._parent_widget())
        dialog.setWindowTitle(self._tr("Run Simulation to 3D Viewer"))
        layout = QtWidgets.QFormLayout(dialog)

        backend_combo = QtWidgets.QComboBox(dialog)
        backend_combo.addItem("FlyBody", "flybody")
        backend_combo.addItem("Rat NCAP (Rat v2)", "rat_ncap")
        backend_combo.addItem("Mouse MuJoCo (Mus musculus)", "mouse_mujoco")
        backend_combo.addItem("Identity", "identity")

        input_edit = QtWidgets.QLineEdit(dialog)
        mapping_edit = QtWidgets.QLineEdit(dialog)
        depth_edit = QtWidgets.QLineEdit(dialog)
        schema_edit = QtWidgets.QLineEdit(dialog)
        video_name_edit = QtWidgets.QLineEdit(dialog)
        default_z_spin = QtWidgets.QDoubleSpinBox(dialog)
        default_z_spin.setRange(-10000.0, 10000.0)
        default_z_spin.setDecimals(4)
        default_z_spin.setValue(0.0)
        dry_run_box = QtWidgets.QCheckBox(self._tr("Dry run"), dialog)
        dry_run_box.setChecked(True)
        smooth_combo = QtWidgets.QComboBox(dialog)
        for mode in ("none", "ema", "one_euro", "kalman"):
            smooth_combo.addItem(mode, mode)
        max_gap_spin = QtWidgets.QSpinBox(dialog)
        max_gap_spin.setRange(0, 1000)
        fps_spin = QtWidgets.QDoubleSpinBox(dialog)
        fps_spin.setRange(1.0, 1000.0)
        fps_spin.setValue(30.0)
        output_edit = QtWidgets.QLineEdit(dialog)

        def _pick_file(target: QtWidgets.QLineEdit, title: str, filters: str) -> None:
            start_dir = getattr(win, "lastOpenDir", str(Path.home()))
            filename, _ = QtWidgets.QFileDialog.getOpenFileName(
                dialog,
                title,
                start_dir,
                filters,
            )
            if filename:
                target.setText(filename)
                win.lastOpenDir = str(Path(filename).parent)

        def _pick_output(target: QtWidgets.QLineEdit) -> None:
            start_dir = getattr(win, "lastOpenDir", str(Path.home()))
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                dialog,
                self._tr("Save Simulation Output"),
                start_dir,
                self._tr("Simulation Output (*.ndjson)"),
            )
            if filename:
                target.setText(filename)
                win.lastOpenDir = str(Path(filename).parent)

        input_browse = QtWidgets.QPushButton(self._tr("Browse…"), dialog)
        input_browse.clicked.connect(
            lambda: _pick_file(
                input_edit,
                self._tr("Open Pose Input"),
                self._tr("Pose Input (*.json *.ndjson);;All Files (*)"),
            )
        )
        mapping_browse = QtWidgets.QPushButton(self._tr("Browse…"), dialog)
        mapping_browse.clicked.connect(
            lambda: _pick_file(
                mapping_edit,
                self._tr("Open Simulation Mapping"),
                self._tr("Mapping Files (*.json *.yaml *.yml);;All Files (*)"),
            )
        )
        depth_browse = QtWidgets.QPushButton(self._tr("Browse…"), dialog)
        depth_browse.clicked.connect(
            lambda: _pick_file(
                depth_edit,
                self._tr("Open Depth NDJSON"),
                self._tr("Depth Output (*.ndjson);;All Files (*)"),
            )
        )
        schema_browse = QtWidgets.QPushButton(self._tr("Browse…"), dialog)
        schema_browse.clicked.connect(
            lambda: _pick_file(
                schema_edit,
                self._tr("Open Pose Schema"),
                self._tr("Schema Files (*.json *.yaml *.yml);;All Files (*)"),
            )
        )
        output_browse = QtWidgets.QPushButton(self._tr("Browse…"), dialog)
        output_browse.clicked.connect(lambda: _pick_output(output_edit))

        def _row_with_browse(widget: QtWidgets.QWidget, browse: QtWidgets.QWidget):
            row = QtWidgets.QWidget(dialog)
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(widget, 1)
            row_layout.addWidget(browse)
            return row

        layout.addRow(self._tr("Backend"), backend_combo)
        layout.addRow(
            self._tr("Pose Input"),
            _row_with_browse(input_edit, input_browse),
        )
        layout.addRow(
            self._tr("Mapping"),
            _row_with_browse(mapping_edit, mapping_browse),
        )
        layout.addRow(
            self._tr("Depth NDJSON"),
            _row_with_browse(depth_edit, depth_browse),
        )
        layout.addRow(
            self._tr("Pose Schema"),
            _row_with_browse(schema_edit, schema_browse),
        )
        layout.addRow(self._tr("Video Name"), video_name_edit)
        layout.addRow(self._tr("Default Z"), default_z_spin)
        layout.addRow(self._tr("Smoothing"), smooth_combo)
        layout.addRow(self._tr("FPS"), fps_spin)
        layout.addRow(self._tr("Max Gap Frames"), max_gap_spin)
        layout.addRow("", dry_run_box)
        layout.addRow(
            self._tr("Output NDJSON"),
            _row_with_browse(output_edit, output_browse),
        )

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        layout.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)

        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return

        input_path = input_edit.text().strip()
        mapping_path = mapping_edit.text().strip()
        if not input_path or not mapping_path:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Simulation Viewer"),
                self._tr("Pose input and mapping are required."),
            )
            return

        backend = str(backend_combo.currentData() or "flybody")
        out_path = output_edit.text().strip() or str(
            build_default_output_path(input_path, backend=backend)
        )
        request = SimulationRunRequest(
            backend=backend,
            input_path=input_path,
            mapping_path=mapping_path,
            out_ndjson=out_path,
            pose_schema=schema_edit.text().strip() or None,
            depth_ndjson=depth_edit.text().strip() or None,
            video_name=video_name_edit.text().strip() or None,
            default_z=float(default_z_spin.value()),
            dry_run=bool(dry_run_box.isChecked()),
            smooth_mode=str(smooth_combo.currentData() or "none"),
            fps=float(fps_spin.value()),
            max_gap_frames=int(max_gap_spin.value()),
        )

        self._teardown_live_flybody_process(announce=False)

        progress = QtWidgets.QProgressDialog(
            self._tr("Running simulation…"),
            "",
            0,
            0,
            self._parent_widget(),
        )
        progress.setWindowTitle(self._tr("Simulation Viewer"))
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)
        progress.setWindowModality(QtCore.Qt.WindowModal)

        run_workflow = run_simulation_workflow_fn or run_simulation_workflow

        def _task() -> str:
            return str(run_workflow(request))

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = FlexibleWorker(_task)
        thread, bridge = attach_worker_to_thread(worker, owner=self._parent_qobject())

        def _finish(result: Any) -> None:
            try:
                progress.close()
                progress.deleteLater()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed closing simulation workflow progress dialog", exc_info=True
                )
            if isinstance(result, Exception):
                QtWidgets.QMessageBox.warning(
                    self._parent_widget(),
                    self._tr("Simulation Viewer"),
                    self._tr("Simulation run failed:\n%1").replace("%1", str(result)),
                )
            else:
                manager.show_simulation_in_viewer(str(result))
                self._show_status_message(
                    self._tr("Simulation ready in 3D viewer."),
                    3000,
                )

        bridge.connect(worker.finished_signal, _finish, arity=1)
        worker.finished_signal.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run)
        progress.show()
        thread.start()

    def open_simulation_studio(
        self,
        *,
        initial_tab: str = "mouse_mujoco",
        auto_probe_external: bool = True,
    ) -> Any:
        """Open the unified non-modal Annolid Simulation Studio dialog."""
        from annolid.gui.widgets.simulation_studio_dialog import SimulationStudioDialog

        win = self._window
        dialog = getattr(win, "_simulation_studio_dialog", None)
        if dialog is None:
            pose_hint = (
                str(getattr(win, "filename", "") or "").strip()
                or str(getattr(win, "video_file", "") or "").strip()
                or None
            )
            if pose_hint and Path(pose_hint).suffix.lower() not in {".json", ".ndjson"}:
                pose_hint = None

            dialog = SimulationStudioDialog(
                initial_tab=initial_tab,
                initial_pose_input=pose_hint,
                flybody_status_fn=summarize_flybody_status,
                auto_probe_external=auto_probe_external,
                parent=self._parent_widget(),
            )

            def _open_sim_in_3d(sim_path: str) -> None:
                resolve_mgr = getattr(win, "_resolve_threejs_manager", None)
                manager = (
                    resolve_mgr()
                    if callable(resolve_mgr)
                    else getattr(win, "threejs_manager", None)
                )
                if manager is None:
                    QtWidgets.QMessageBox.warning(
                        self._parent_widget(),
                        self._tr("Simulation Viewer"),
                        self._tr("Three.js canvas is not available in this session."),
                    )
                    return
                manager.show_simulation_in_viewer(sim_path)
                self._show_status_message(
                    self._tr("Simulation opened in 3D viewer."), 4000
                )

            def _open_video(video_path: str) -> None:
                for method_name in ("open_video_file", "openVideo", "loadFile"):
                    fn = getattr(win, method_name, None)
                    if callable(fn):
                        try:
                            fn(video_path)
                            return
                        except Exception:
                            logger.debug(
                                "Simulation Studio could not open video via %s",
                                method_name,
                                exc_info=True,
                            )
                from qtpy import QtGui

                QtGui.QDesktopServices.openUrl(
                    QtCore.QUrl.fromLocalFile(str(Path(video_path).resolve()))
                )

            def _open_example(example_id: str) -> None:
                fn = getattr(win, "open_threejs_example", None)
                if callable(fn):
                    fn(example_id)

            dialog.openSimulationInViewerRequested.connect(_open_sim_in_3d)
            dialog.openVideoInAppRequested.connect(_open_video)
            dialog.openThreejsExampleRequested.connect(_open_example)
            dialog.runLiveFlybodyRequested.connect(
                lambda beh: self.handle_flybody_viewer_command("start", beh)
            )
            dialog.openFlybodyStatusRequested.connect(
                self._win_method(
                    "show_flybody_status_dialog", self.show_flybody_status_dialog
                )
            )
            dialog.installFlybodyRequested.connect(
                self._win_method(
                    "install_flybody_optional", self.install_flybody_optional
                )
            )
            dialog.openRatNcapStatusRequested.connect(
                self._win_method(
                    "show_rat_ncap_status_dialog", self.show_rat_ncap_status_dialog
                )
            )
            s2r_fn = getattr(win, "open_sim2real_studio", None)
            if callable(s2r_fn):
                dialog.openSim2RealRequested.connect(s2r_fn)

            dialog.finished.connect(
                lambda *_: setattr(win, "_simulation_studio_dialog", None)
            )
            dialog.destroyed.connect(
                lambda *_: setattr(win, "_simulation_studio_dialog", None)
            )
            win._simulation_studio_dialog = dialog
        else:
            dialog.select_tab(initial_tab)

        dialog.show()
        dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
        dialog.raise_()
        dialog.activateWindow()
        return dialog
