"""Google Colab Studio dialog: personal account sign-in, runtime management, GPU training/inference, and live training monitor."""

from __future__ import annotations

import dataclasses
import os
import shlex
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Callable, Optional

from qtpy import QtCore, QtWidgets
from annolid.gui.qt_threads import safe_single_shot

from annolid.colab import (
    ColabJobRecord,
    ColabLogMonitorParser,
    ColabPredictRequest,
    ColabRuntimeInfo,
    ColabTrainRequest,
    ColabWorkflowService,
    get_notebook_template,
)
from annolid.gui.widgets.colab_dialog_tabs import ColabStudioTabsMixin
from annolid.gui.widgets.colab_dialog_widgets import (
    ColabAuthCodeDialog,
    ColabSignInDialog,
    _ColabMetricsChartWidget,
    _ColabTaskWorker,
    _format_duration,
    find_best_checkpoint,
    format_account_banner_fields,
    format_friendly_colab_error,
    resolve_backend_for_sign_in_method,
    resolve_colab_open_target,
)


class ColabStudioDialog(ColabStudioTabsMixin, QtWidgets.QDialog):
    """Unified Google Colab Studio for personal sign-in, GPU training/inference, and live monitoring."""

    openPredictionsRequested = QtCore.Signal(str)
    openTrainingDashboardRequested = QtCore.Signal(str)

    _TAB_KEYS = ("auth", "train", "predict", "monitor", "jobs")

    def __init__(
        self,
        *,
        service: Optional[ColabWorkflowService] = None,
        initial_dataset_path: Optional[str] = None,
        initial_video_path: Optional[str] = None,
        initial_weights_path: Optional[str] = None,
        initial_tab: str = "auth",
        auto_refresh_account: bool = False,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Google Colab Studio"))
        self.setMinimumSize(1000, 740)

        self._service = service or ColabWorkflowService()
        self._worker_thread: Optional[QtCore.QThread] = None
        self._worker: Optional[_ColabTaskWorker] = None
        self._worker_bridge: Any = None
        self._account_thread: Optional[QtCore.QThread] = None
        self._account_worker: Optional[_ColabTaskWorker] = None
        self._account_bridge: Any = None
        self._cancel_event: Optional[threading.Event] = None
        self._closed: bool = False
        self._close_confirmed: bool = False
        self._sessions_cache: list[ColabRuntimeInfo] = []
        self._jobs_cache: list[ColabJobRecord] = []
        self._action_buttons: list[QtWidgets.QPushButton] = []
        self._cli_installed: bool = False
        self._account_info: dict[str, Any] = {}
        self._active_retry_factory: Optional[Callable[[Optional[str]], None]] = None
        self._pending_after_cleanup: Optional[Callable[[], None]] = None
        self._run_pending_after_cleanup: bool = False

        # Live monitor state (coalesced log/chart flushing keeps UI responsive during training)
        self._monitor_parser = ColabLogMonitorParser()
        self._monitor_started_at: Optional[float] = None
        self._monitor_raw_lines: list[str] = []
        self._pending_log_lines: list[str] = []
        self._monitor_dirty: bool = False
        self._monitor_output_dir: Optional[Path] = None
        self._monitor_plot_paths: list[Path] = []
        self._elapsed_timer = QtCore.QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._tick_elapsed_timer)
        self._log_flush_timer = QtCore.QTimer(self)
        self._log_flush_timer.setInterval(100)
        self._log_flush_timer.setSingleShot(True)
        self._log_flush_timer.timeout.connect(self._flush_pending_logs)

        self._build_ui()
        self._apply_initial_paths(
            dataset_path=initial_dataset_path,
            video_path=initial_video_path,
            weights_path=initial_weights_path,
        )
        self.refresh_auth_status()
        self.refresh_jobs()
        self.select_tab(initial_tab)

        if auto_refresh_account:
            safe_single_shot(self, 150, self._start_passive_account_refresh)

    # ------------------------------------------------------------------ #
    # Service sync & Background Task Runner
    # ------------------------------------------------------------------ #

    def _current_service(self) -> ColabWorkflowService:
        creds = self.credentials_edit.text().strip()
        tok = self.token_edit.text().strip()
        if creds and creds != self._service.auth.credentials_file:
            self._service.auth.credentials_file = creds
        if tok and tok != self._service.auth.token_file:
            self._service.auth.token_file = tok
        return self._service

    def _set_busy(self, busy: bool, label: str = "") -> None:
        for btn in self._action_buttons:
            btn.setEnabled(not busy)
        if hasattr(self, "install_cli_btn"):
            self.install_cli_btn.setEnabled((not busy) and (not self._cli_installed))
        self.cancel_btn.setEnabled(busy)
        if hasattr(self, "monitor_cancel_btn"):
            self.monitor_cancel_btn.setEnabled(busy)
        if label:
            self.status_label.setText(label)
        elif not busy:
            self.status_label.setText(self.tr("Ready"))

    def _append_log(self, text: str) -> None:
        if self._closed or not text:
            return
        line = str(text)
        self._monitor_raw_lines.append(line)
        if len(self._monitor_raw_lines) > 10000:
            del self._monitor_raw_lines[:2000]
        if self._monitor_parser.feed_line(line):
            self._monitor_dirty = True
        needle = self.log_filter_edit.text().strip().lower()
        if not needle or needle in line.lower():
            self._pending_log_lines.append(line)
        worker_active = (
            self._worker_thread is not None and self._worker_thread.isRunning()
        )
        if worker_active:
            if not self._log_flush_timer.isActive():
                self._log_flush_timer.start()
        else:
            self._flush_pending_logs()

    def _flush_pending_logs(self) -> None:
        if self._log_flush_timer.isActive():
            self._log_flush_timer.stop()
        if self._pending_log_lines:
            batch = "\n".join(self._pending_log_lines)
            self._pending_log_lines.clear()
            self.log_view.appendPlainText(batch)
            if self.log_autoscroll_check.isChecked():
                sb = self.log_view.verticalScrollBar()
                if sb is not None:
                    sb.setValue(sb.maximum())
        if self._monitor_dirty:
            self._monitor_dirty = False
            self._render_monitor_state()

    def _schedule_after_cleanup(self, fn: Callable[[], None]) -> None:
        if self._worker_thread is None or not self._worker_thread.isRunning():
            safe_single_shot(self, 0, fn)
        else:
            self._pending_after_cleanup = fn
            self._run_pending_after_cleanup = True

    def _run_background(
        self,
        task_name: str,
        fn: Callable[..., Any],
        *,
        status_text: str,
        retry_factory: Optional[Callable[[Optional[str]], None]] = None,
    ) -> None:
        if self._closed:
            return
        if self._worker_thread is not None and self._worker_thread.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Task Running"),
                self.tr(
                    "Another Colab task is currently running. Please wait or cancel it."
                ),
            )
            return

        self._active_retry_factory = retry_factory
        self._cancel_event = threading.Event()
        self.progress_bar.setValue(0)
        self._set_busy(True, status_text)
        self._append_log(f"--- {status_text} ---")

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _ColabTaskWorker(task_name, fn, cancel_event=self._cancel_event)
        thread, bridge = attach_worker_to_thread(worker, owner=self)

        thread.started.connect(worker.run)
        bridge.connect(worker.log_emitted, self._append_log, arity=1)
        bridge.connect(worker.progress_emitted, self._on_worker_progress, arity=2)
        bridge.connect(
            worker.auth_code_requested, self._on_worker_auth_code_requested, arity=3
        )
        bridge.connect(worker.finished_ok, self._on_worker_ok, arity=2)
        bridge.connect(
            worker.finished_auth_required, self._on_worker_auth_required, arity=2
        )
        bridge.connect(worker.finished_error, self._on_worker_error, arity=2)
        worker.finished_ok.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.finished_auth_required.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.finished_error.connect(thread.quit, QtCore.Qt.DirectConnection)
        bridge.set_finished_callback(lambda t=thread: self._on_thread_cleaned(t))

        self._worker = worker
        self._worker_thread = thread
        self._worker_bridge = bridge
        thread.start()

    @QtCore.Slot(int, str)
    def _on_worker_progress(self, pct: int, label: str) -> None:
        if self._closed:
            return
        self.progress_bar.setValue(max(0, min(100, int(pct))))
        if label:
            self.status_label.setText(label)

    @QtCore.Slot(str, object, object)
    def _on_worker_auth_code_requested(
        self, auth_url: str, holder: object, done_event: object
    ) -> None:
        code_val: Optional[str] = None
        try:
            if not self._closed:
                dlg = ColabAuthCodeDialog(auth_url=auth_url, parent=self)
                if dlg.exec_() == QtWidgets.QDialog.Accepted:
                    cleaned = dlg.authorization_code()
                    if cleaned:
                        code_val = cleaned
        finally:
            if isinstance(holder, dict):
                holder["code"] = code_val
            if isinstance(done_event, threading.Event):
                done_event.set()

    @QtCore.Slot(str, object)
    def _on_worker_ok(self, task_name: str, result: object) -> None:
        if self._closed:
            return
        self._flush_pending_logs()
        self._active_retry_factory = None
        self._set_busy(False, self.tr("Done"))
        self.progress_bar.setValue(100)
        if task_name in {"login", "logout", "install_cli"}:
            self.refresh_auth_status()
            self._append_log(f"Authentication update complete ({task_name}).")
            if task_name == "login" and self._pending_after_cleanup is not None:
                pending = self._pending_after_cleanup
                self._pending_after_cleanup = None
                self._schedule_after_cleanup(pending)
            elif task_name == "login":
                self._schedule_after_cleanup(self._on_refresh_account_clicked)
            elif task_name == "logout":
                self._apply_account_info(
                    {
                        "signed_in": False,
                        "email": "",
                        "provider": "",
                        "detail": "Signed out. Click Sign In with Google to connect a personal account.",
                    }
                )
                if self._pending_after_cleanup is not None:
                    pending = self._pending_after_cleanup
                    self._pending_after_cleanup = None
                    self._schedule_after_cleanup(pending)
        elif task_name == "account_info" and isinstance(result, dict):
            self._apply_account_info(result)
        elif task_name == "sessions":
            self._populate_sessions_table(list(result or []))
        elif task_name == "specs":
            specs = list(result or [])
            if not specs:
                self._append_log("No Colab runtime specs returned.")
            for spec in specs:
                flag = "eligible" if getattr(spec, "eligible", False) else "ineligible"
                self._append_log(
                    f"  {spec.variant} | {spec.accelerator} | {spec.shape} [{flag}]"
                )
        elif task_name == "stop_session":
            self._append_log("Runtime stopped.")
            self._schedule_after_cleanup(self._on_refresh_sessions)
        elif task_name == "mount_drive":
            self._append_log("Personal Google Drive mounted on Colab runtime.")
        elif task_name == "doctor" and isinstance(result, dict):
            self._append_log(
                f"Diagnostics ({'live' if result.get('live') else 'offline'}): "
                f"recommended={result.get('recommended_backend')} | ok={result.get('ok')}"
            )
            for check in list(result.get("checks") or []):
                badge = (
                    "OK"
                    if check.get("ok")
                    else str(check.get("severity") or "WARN").upper()
                )
                self._append_log(
                    f"  [{badge}] {check.get('name')}: {check.get('detail')}"
                )
            drive_probe = (result.get("live_probes") or {}).get("google_drive") or {}
            if drive_probe.get("ok") is True and drive_probe.get("storage_limit_bytes"):
                used_gb = drive_probe.get("storage_usage_bytes", 0) / (1024**3)
                limit_gb = drive_probe.get("storage_limit_bytes", 0) / (1024**3)
                self._append_log(
                    f"  [INFO] Google Drive storage: {used_gb:.2f} GB / {limit_gb:.2f} GB"
                )
        elif task_name in {"train", "predict", "pull"} and isinstance(
            result, ColabJobRecord
        ):
            self._elapsed_timer.stop()
            self.refresh_jobs()
            st = self._monitor_parser.state
            st.job_id = result.job_id
            st.stage = result.status or "completed"
            if result.session_name:
                st.session_name = result.session_name
            if result.colab_url:
                st.colab_url = result.colab_url
            if result.downloaded_files:
                st.artifact_count = len(result.downloaded_files)
            self._render_monitor_state()
            self._populate_monitor_outputs(result.local_output_dir)

            self._append_log(
                f"Job {result.job_id} finished with status '{result.status}'."
            )
            if result.colab_url:
                self._append_log(f"Colab URL: {result.colab_url}")
            if result.local_output_dir and result.downloaded_files:
                self._append_log(
                    f"Downloaded {len(result.downloaded_files)} file(s) -> {result.local_output_dir}"
                )
            elif result.status == "notebook_ready":
                if result.drive_notebook_id:
                    self.status_label.setText(
                        self.tr(
                            "Notebook uploaded to Google Drive — run it in Colab, then click Pull Results"
                        )
                    )
                elif result.notebook_path:
                    self.status_label.setText(
                        self.tr("Notebook saved: %s") % Path(result.notebook_path).name
                    )
            if task_name == "train" and result.status == "completed":
                ckpt = self._find_best_checkpoint(result.downloaded_files)
                if ckpt:
                    self.predict_weights_combo.setCurrentText(ckpt)
                    self._append_log(f"Auto-filled Inference tab weights -> {ckpt}")
                if self.train_keep_rt_check.isChecked() and result.session_name:
                    self.predict_session_edit.setText(result.session_name)

    @QtCore.Slot(str, str)
    def _on_worker_auth_required(self, task_name: str, message: str) -> None:
        if self._closed:
            return
        self._flush_pending_logs()
        self._elapsed_timer.stop()
        retry_factory = self._active_retry_factory
        self._active_retry_factory = None
        self._set_busy(False, self.tr("Sign-in required"))
        self._append_log(f"[AUTH REQUIRED] ({task_name}) {message}")
        self.refresh_auth_status()
        choice = self._prompt_sign_in(
            reason=message,
            allow_notebook_fallback=(task_name in {"train", "predict"}),
        )
        if choice is None:
            return
        if choice == "notebook":
            if retry_factory is not None:
                self._schedule_after_cleanup(lambda: retry_factory("notebook"))
            return
        backend_for_method = resolve_backend_for_sign_in_method(
            choice,
            has_colab_cli=bool(self._current_service().auth.find_colab_cli()),
        )
        resume_cb = (
            (lambda b=backend_for_method: retry_factory(b))
            if retry_factory is not None
            else None
        )
        self._schedule_after_cleanup(
            lambda m=choice, cb=resume_cb: self._start_sign_in_and_resume(
                method=m, resume_fn=cb
            )
        )

    @QtCore.Slot(str, str)
    def _on_worker_error(self, task_name: str, message: str) -> None:
        if self._closed:
            return
        self._flush_pending_logs()
        self._elapsed_timer.stop()
        self._active_retry_factory = None
        self._pending_after_cleanup = None
        self._run_pending_after_cleanup = False
        if task_name in {"train", "predict"}:
            self._monitor_parser.state.stage = (
                "cancelled" if "cancelled" in message.lower() else "failed"
            )
            self._render_monitor_state()
        self._set_busy(False, self.tr("Error"))
        self._append_log(f"[ERROR] ({task_name}) {message}")
        self.refresh_jobs()
        QtWidgets.QMessageBox.warning(
            self,
            self.tr("Google Colab Error"),
            format_friendly_colab_error(message),
        )

    @QtCore.Slot()
    def _on_thread_cleaned(
        self, finished_thread: Optional[QtCore.QThread] = None
    ) -> None:
        source_thread = (
            finished_thread if finished_thread is not None else self.sender()
        )
        if source_thread is not None and source_thread is not self._worker_thread:
            return
        self._worker = None
        self._worker_thread = None
        self._worker_bridge = None
        if (
            not self._closed
            and self._run_pending_after_cleanup
            and self._pending_after_cleanup is not None
        ):
            pending = self._pending_after_cleanup
            self._pending_after_cleanup = None
            self._run_pending_after_cleanup = False
            safe_single_shot(self, 0, pending)

    def _cancel_active_task(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self._append_log("Cancellation requested…")
            self.status_label.setText(self.tr("Cancelling…"))

    # ------------------------------------------------------------------ #
    # Personal Account & Runtimes Actions
    # ------------------------------------------------------------------ #

    def _apply_account_info(self, info: dict[str, Any]) -> None:
        self._account_info = dict(info or {})
        fields = format_account_banner_fields(self._account_info)
        if fields["signed_in"]:
            self.header_account_dot.setStyleSheet(fields["dot_style"])
            who = str(self._account_info.get("email") or "").strip() or self.tr(
                "Connected Google Account"
            )
            self.header_account_label.setText(self.tr("Signed in: %s") % who)
            self.header_usage_label.setText(fields["usage"])
            self.header_sign_in_btn.setText(self.tr("Reconnect"))
            self.header_sign_in_btn.setStyleSheet("")
            self.account_email_label.setText(who)
            self.account_provider_label.setText(fields["provider"])
            self.account_balance_label.setText(fields["balance"])
            self.account_expiry_label.setText(fields["expiry"])
        else:
            self.header_account_dot.setStyleSheet(fields["dot_style"])
            self.header_account_label.setText(self.tr("Not signed in to Google Colab"))
            self.header_usage_label.setText(
                self.tr(
                    "Click Sign In with Gmail to connect your personal Colab & Drive"
                )
            )
            self.header_sign_in_btn.setText(self.tr("Sign In with Gmail"))
            self.header_sign_in_btn.setStyleSheet(
                "QPushButton { background-color: #2563eb; color: white; font-weight: bold; padding: 4px 10px; border-radius: 4px; }"
                "QPushButton:disabled { background-color: #93c5fd; }"
            )
            self.account_email_label.setText(self.tr("Not signed in"))
            self.account_provider_label.setText(fields["provider"])
            self.account_balance_label.setText(fields["balance"])
            self.account_expiry_label.setText(fields["expiry"])

    def _quick_auth_status(self) -> dict[str, Any]:
        """Read auth status without spawning a blocking `colab version` subprocess on the UI thread."""
        svc = self._current_service()
        try:
            return svc.auth_status(include_cli_version=False)
        except TypeError:
            return svc.auth_status()

    def refresh_auth_status(self) -> dict[str, Any]:
        status = self._quick_auth_status()
        self.auth_summary_label.setText(
            f"Recommended backend: {status['recommended_backend']} — {status['summary']}"
        )
        cli = status["colab_cli"]
        self._cli_installed = bool(cli.get("installed"))
        self.cli_status_label.setText(
            f"Installed ({cli.get('version') or cli.get('binary')})"
            if self._cli_installed
            else "Not installed (click Install Colab CLI or run `uv tool install google-colab-cli`)"
        )
        if hasattr(self, "install_cli_btn"):
            self.install_cli_btn.setText(
                self.tr("CLI Installed")
                if self._cli_installed
                else self.tr("Install Colab CLI")
            )
            self.install_cli_btn.setEnabled(not self._cli_installed)
        oc = status["oauth_colab"]
        self.oauth_colab_status_label.setText(
            "Ready"
            if oc.get("ready")
            else f"Not ready ({oc.get('reason') or 'sign in required'})"
        )
        od = status["oauth_drive"]
        self.oauth_drive_status_label.setText(
            "Ready"
            if od.get("ready")
            else f"Not ready ({od.get('reason') or 'sign in required'})"
        )
        adc = status["adc"]
        self.adc_status_label.setText(
            f"Ready ({adc.get('credential_type') or 'ADC'})"
            if adc.get("ready")
            else f"Not ready (gcloud={'installed' if adc.get('gcloud_installed') else 'missing'})"
        )

        # Update header banner from local state if we haven't queried whoami yet
        if not self._account_info:
            if status["cli_ready"] or status["api_ready"]:
                self.header_account_dot.setStyleSheet("color: #2563eb;")
                self.header_account_label.setText(
                    self.tr("Colab ready (%s)") % status["recommended_backend"]
                )
                self.header_usage_label.setText(
                    self.tr("Click Check Account to view email & balance")
                )
                self.account_email_label.setText(
                    self.tr("Credentials detected — click Check Account")
                )
            else:
                self._apply_account_info({"signed_in": False})
        return status

    def _start_passive_account_refresh(self) -> None:
        """Query signed-in Google account in the background without locking UI buttons."""
        if self._closed:
            return
        if self._account_thread is not None and self._account_thread.isRunning():
            return
        svc = self._current_service()

        def _task(**_kwargs: Any) -> dict[str, Any]:
            return svc.get_account_info()

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _ColabTaskWorker("account_info_passive", _task)
        thread, bridge = attach_worker_to_thread(worker, owner=self)

        def _on_ok(_name: str, res: object) -> None:
            if self._closed:
                return
            if isinstance(res, dict):
                self._apply_account_info(res)

        def _on_done() -> None:
            if self._account_thread is thread:
                self._account_worker = None
                self._account_thread = None
                self._account_bridge = None

        thread.started.connect(worker.run)
        bridge.connect(worker.finished_ok, _on_ok, arity=2)
        worker.finished_ok.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.finished_error.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.finished_auth_required.connect(thread.quit, QtCore.Qt.DirectConnection)
        bridge.set_finished_callback(_on_done)
        self._account_worker = worker
        self._account_thread = thread
        self._account_bridge = bridge
        thread.start()

    def _on_refresh_account_clicked(self) -> None:
        svc = self._current_service()

        def _task(**_kwargs: Any) -> dict[str, Any]:
            return svc.get_account_info()

        self._run_background(
            "account_info",
            _task,
            status_text=self.tr("Checking personal Google Colab account…"),
        )

    def _on_personal_sign_in_clicked(self) -> None:
        self._start_sign_in_and_resume(method="personal", resume_fn=None)

    def _on_switch_account_clicked(self) -> None:
        svc = self._current_service()

        def _task(log_callback=None, **_kwargs: Any) -> dict[str, Any]:
            res = svc.logout(include_colab_cli=True, clear_adc=True)
            if log_callback:
                log_callback(
                    "Cleared saved Google Colab credentials. Opening browser for new account sign-in…"
                )
            return res

        self._pending_after_cleanup = lambda: self._start_sign_in_and_resume(
            method="personal", resume_fn=None
        )
        self._run_pending_after_cleanup = False
        self._run_background(
            "logout",
            _task,
            status_text=self.tr("Signing out previous account…"),
        )

    def _prompt_sign_in(
        self,
        *,
        reason: str,
        allow_notebook_fallback: bool = True,
    ) -> Optional[str]:
        status = self._quick_auth_status()
        dlg = ColabSignInDialog(
            reason=reason,
            auth_status=status,
            allow_notebook_fallback=allow_notebook_fallback,
            parent=self,
        )
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return None
        return dlg.selected_action()

    def _start_sign_in_and_resume(
        self,
        *,
        method: str,
        resume_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        svc = self._current_service()
        self._pending_after_cleanup = resume_fn
        self._run_pending_after_cleanup = False

        def _task(
            log_callback=None, auth_code_callback=None, **_kwargs: Any
        ) -> dict[str, Any]:
            if log_callback:
                log_callback(f"Starting Google Colab sign-in (method={method})...")
            return svc.login(
                method=method,
                include_drive=True,
                open_browser=True,
                install_cli_if_missing=(method in {"personal", "colab-cli"}),
                log_callback=log_callback,
                auth_code_callback=auth_code_callback,
            )

        self._run_background("login", _task, status_text=self.tr("Signing in…"))

    def _on_install_cli_clicked(self) -> None:
        svc = self._current_service()

        def _task(log_callback=None, **_kwargs: Any) -> str:
            return svc.install_colab_cli(log_callback=log_callback)

        self._run_background(
            "install_cli",
            _task,
            status_text=self.tr("Installing google-colab-cli…"),
        )

    def _on_login_clicked(self) -> None:
        method = str(self.auth_method_combo.currentData() or "personal")
        self._start_sign_in_and_resume(method=method, resume_fn=None)

    def _on_logout_clicked(self) -> None:
        svc = self._current_service()

        def _task(log_callback=None, **_kwargs: Any) -> dict[str, Any]:
            res = svc.logout(include_colab_cli=True, clear_adc=False)
            if log_callback:
                log_callback(
                    f"Removed token: {res['token_file']}"
                    if res["removed_token"]
                    else "Cleared Colab CLI / OAuth session state."
                )
            return res

        self._run_background("logout", _task, status_text=self.tr("Signing out…"))

    def _on_refresh_sessions(self, backend_override: Optional[str] = None) -> None:
        svc = self._current_service()
        backend = str(backend_override or self.backend_combo.currentData() or "auto")

        def _task(**_kwargs: Any) -> list[ColabRuntimeInfo]:
            return svc.list_sessions(backend=backend)

        self._run_background(
            "sessions",
            _task,
            status_text=self.tr("Listing runtimes…"),
            retry_factory=lambda b: self._on_refresh_sessions(backend_override=b),
        )

    def _on_open_selected_session_url(self) -> None:
        row = self.sessions_table.currentRow()
        if row < 0 or row >= len(self._sessions_cache):
            QtWidgets.QMessageBox.information(
                self, self.tr("Open Runtime"), self.tr("Select a runtime row first.")
            )
            return
        rt = self._sessions_cache[row]
        if rt.browser_url:
            webbrowser.open(rt.browser_url)
            return
        QtWidgets.QMessageBox.information(
            self,
            self.tr("Open Runtime"),
            self.tr("Selected runtime does not expose a browser URL."),
        )

    def _on_check_specs(self) -> None:
        svc = self._current_service()

        def _task(**_kwargs: Any) -> Any:
            return svc.list_runtime_specs()

        self._run_background(
            "specs",
            _task,
            status_text=self.tr("Checking eligible GPUs…"),
            retry_factory=lambda _b: self._on_check_specs(),
        )

    def _on_run_diagnostics(self, *, live: bool = False) -> None:
        svc = self._current_service()

        def _task(**_kwargs: Any) -> dict[str, Any]:
            return svc.run_diagnostics(live=live)

        self._run_background(
            "doctor",
            _task,
            status_text=self.tr("Testing live Colab/Drive connections…")
            if live
            else self.tr("Running Colab diagnostics…"),
        )

    def _populate_sessions_table(self, sessions: list[ColabRuntimeInfo]) -> None:
        self._sessions_cache = list(sessions)
        self.sessions_table.setRowCount(len(sessions))
        for row_idx, rt in enumerate(sessions):
            vals = [
                rt.name or rt.session_name,
                rt.backend,
                rt.accelerator or "-",
                rt.state,
                rt.browser_url or rt.proxy_url or "",
            ]
            for col_idx, val in enumerate(vals):
                self.sessions_table.setItem(
                    row_idx, col_idx, QtWidgets.QTableWidgetItem(str(val))
                )

    def _on_mount_drive_selected_session(self) -> None:
        row = self.sessions_table.currentRow()
        if row < 0 or row >= len(self._sessions_cache):
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Mount Personal Drive"),
                self.tr("Select an active Colab CLI runtime row first."),
            )
            return
        rt = self._sessions_cache[row]
        target = rt.session_name or rt.name
        svc = self._current_service()

        def _task(log_callback=None, **_kwargs: Any) -> str:
            return svc.mount_drive(target, log_callback=log_callback)

        self._run_background(
            "mount_drive",
            _task,
            status_text=self.tr("Mounting personal Google Drive on %s…") % target,
        )

    def _on_stop_selected_session(self) -> None:
        row = self.sessions_table.currentRow()
        if row < 0 or row >= len(self._sessions_cache):
            QtWidgets.QMessageBox.information(
                self, self.tr("Stop Runtime"), self.tr("Select a runtime row first.")
            )
            return
        rt = self._sessions_cache[row]
        target = rt.name or rt.session_name
        svc = self._current_service()

        def _task(**_kwargs: Any) -> None:
            svc.stop_session(target, backend=rt.backend or "auto")

        self._run_background(
            "stop_session", _task, status_text=self.tr("Stopping runtime…")
        )

    # ------------------------------------------------------------------ #
    # Train & Predict Actions
    # ------------------------------------------------------------------ #

    def _ensure_direct_auth_or_prompt(
        self,
        *,
        backend: str,
        resume_with_backend: Callable[[str], None],
    ) -> Optional[str]:
        b = str(backend or "auto").strip().lower()
        if b == "notebook":
            return "notebook"
        status = self._quick_auth_status()
        needs_auth = (
            (b == "auto" and not (status["cli_ready"] or status["api_ready"]))
            or (b == "cli" and not status["cli_ready"])
            or (b == "api" and not status["api_ready"])
        )
        if not needs_auth:
            return b
        choice = self._prompt_sign_in(
            reason=status["summary"],
            allow_notebook_fallback=True,
        )
        if choice is None:
            return None
        if choice == "notebook":
            return "notebook"
        backend_for_method = resolve_backend_for_sign_in_method(
            choice,
            has_colab_cli=bool(self._current_service().auth.find_colab_cli()),
        )
        self._start_sign_in_and_resume(
            method=choice,
            resume_fn=lambda target_b=backend_for_method: resume_with_backend(target_b),
        )
        return None

    def _launch_train_request(
        self,
        req: ColabTrainRequest,
        *,
        skip_preflight_prompt: bool = False,
    ) -> None:
        if not skip_preflight_prompt:
            resolved_backend = self._ensure_direct_auth_or_prompt(
                backend=req.backend,
                resume_with_backend=lambda b: self._launch_train_request(
                    dataclasses.replace(req, backend=b),
                    skip_preflight_prompt=True,
                ),
            )
            if resolved_backend is None:
                return
            if resolved_backend != req.backend:
                req = dataclasses.replace(req, backend=resolved_backend)

        self._reset_monitor(
            kind="train",
            model=req.model,
            session_name=req.session_name or "",
            total_steps=req.epochs or req.max_iterations,
        )
        if req.backend != "notebook":
            self.select_tab("monitor")

        svc = self._current_service()

        def _task(
            log_callback=None, progress_callback=None, cancel_event=None, **_kwargs: Any
        ):
            return svc.run_train(
                req,
                log_callback=log_callback,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )

        self._run_background(
            "train",
            _task,
            status_text=self.tr("Generating Colab training notebook…")
            if req.backend == "notebook"
            else self.tr("Running Colab training…"),
            retry_factory=lambda b: self._launch_train_request(
                dataclasses.replace(req, backend=b or req.backend),
                skip_preflight_prompt=True,
            ),
        )

    _YOLO_TRAIN_PRESETS: tuple[str, ...] = (
        "balanced",
        "small_dataset",
        "fast",
        "high_accuracy",
    )
    _FASTPOSE_TRAIN_PRESETS: tuple[str, ...] = (
        "single_v4_accuracy",
        "multi_peak_accuracy",
        "multi_v4_hrnet",
        "multi_balanced",
        "single_cpu_fast",
        "multi_large_arena",
    )
    _YOLO_WEIGHT_PRESETS: frozenset[str] = frozenset(
        {
            "yolo11n-seg.pt",
            "yolo11s-seg.pt",
            "yolo11n-pose.pt",
            "yolo11s-pose.pt",
            "yolo11n.pt",
            "yolo26s-seg.pt",
            "yolo26s-pose.pt",
        }
    )

    @classmethod
    def _is_yolo_weight_token(cls, value: str) -> bool:
        cleaned = str(value or "").strip()
        if not cleaned:
            return False
        if cleaned in cls._YOLO_WEIGHT_PRESETS:
            return True
        from annolid.gui.widgets.yolo_training_ui_shared import parse_yolo_weight_spec

        if parse_yolo_weight_spec(cleaned) is not None:
            return True
        low = Path(cleaned).name.lower()
        return low.startswith("yolo") and low.endswith(
            (".pt", ".onnx", ".engine", ".mlpackage")
        )

    def _on_train_model_changed(self, _index: int = 0) -> None:
        if not hasattr(self, "train_preset_combo"):
            return
        model_name = str(self.train_model_combo.currentData() or "yolo")
        prev_preset = str(self.train_preset_combo.currentData() or "")
        self.train_preset_combo.blockSignals(True)
        self.train_preset_combo.clear()
        self.train_preset_combo.addItem("(none)", "")
        choices = (
            self._FASTPOSE_TRAIN_PRESETS
            if model_name == "fast_pose"
            else self._YOLO_TRAIN_PRESETS
        )
        for p in choices:
            self.train_preset_combo.addItem(p, p)
        restore_idx = self.train_preset_combo.findData(prev_preset)
        self.train_preset_combo.setCurrentIndex(restore_idx if restore_idx >= 0 else 0)
        self.train_preset_combo.blockSignals(False)
        self.train_preset_combo.setEnabled(model_name in {"yolo", "fast_pose"})

        if hasattr(self, "train_weights_combo"):
            cur_w = self.train_weights_combo.currentText().strip()
            if model_name != "yolo" and self._is_yolo_weight_token(cur_w):
                self.train_weights_combo.setCurrentText("")
            elif model_name == "yolo" and not cur_w:
                self.train_weights_combo.setCurrentText("yolo11n-seg.pt")

        if hasattr(self, "train_extra_args_edit"):
            prefilled = getattr(self, "_prefilled_train_extra_args", None)
            if prefilled and self.train_extra_args_edit.text() == prefilled:
                self.train_extra_args_edit.setText("")
                self._prefilled_train_extra_args = None

    def _start_train_job(self, *, force_notebook: bool) -> None:
        dataset_path = self.train_dataset_edit.text().strip()
        if not dataset_path:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Dataset Required"),
                self.tr(
                    "Please select a YOLO data.yaml, spec.yaml, COCO folder, or .zip dataset."
                ),
            )
            return
        raw_extra = self.train_extra_args_edit.text().strip()
        try:
            extra_tokens = tuple(shlex.split(raw_extra)) if raw_extra else ()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Invalid Extra CLI Args"),
                self.tr("Could not parse Extra CLI Args:\n%s") % exc,
            )
            return
        model_name = str(self.train_model_combo.currentData() or "yolo")
        epochs_val = int(self.train_epochs_spin.value())
        has_extra_input_size = any(
            tok == "--input-size" or tok.startswith("--input-size=")
            for tok in extra_tokens
        )
        no_weights_models = {
            "tcn_behavior",
            "behavior_classifier",
            "polygon_classifier",
        }
        raw_weights = self.train_weights_combo.currentText().strip()
        if model_name in no_weights_models:
            effective_weights = None
        elif model_name != "yolo":
            effective_weights = (
                raw_weights
                if raw_weights and not self._is_yolo_weight_token(raw_weights)
                else None
            )
        else:
            effective_weights = raw_weights or None
        req = ColabTrainRequest(
            model=model_name,
            dataset_path=dataset_path,
            weights=effective_weights,
            epochs=epochs_val
            if model_name not in {"maskrcnn_detectron2", "keypoint_rcnn"}
            else None,
            max_iterations=epochs_val
            if model_name in {"maskrcnn_detectron2", "keypoint_rcnn"}
            else None,
            batch=(
                None
                if model_name == "tcn_behavior"
                else int(self.train_batch_spin.value())
            ),
            imgsz=(
                int(self.train_imgsz_spin.value())
                if (
                    model_name == "yolo"
                    or (model_name == "fast_pose" and not has_extra_input_size)
                )
                else None
            ),
            preset=(
                (str(self.train_preset_combo.currentData() or "") or None)
                if model_name in {"yolo", "fast_pose"}
                else None
            ),
            plots=bool(self.train_plots_check.isChecked())
            if model_name == "yolo"
            else False,
            extra_args=extra_tokens,
            accelerator=str(self.train_gpu_combo.currentData() or "T4"),
            high_mem=bool(self.train_high_mem_check.isChecked()),
            backend="notebook"
            if force_notebook
            else str(self.backend_combo.currentData() or "auto"),
            session_name=self.train_session_edit.text().strip() or None,
            keep_runtime=bool(self.train_keep_rt_check.isChecked()),
            output_dir=self.train_output_edit.text().strip() or None,
            drive_folder=self.train_drive_folder_edit.text().strip() or "Annolid/colab",
            upload_to_drive=bool(self.train_upload_drive_check.isChecked()),
            mount_drive=bool(self.train_mount_drive_check.isChecked()),
            open_browser=bool(self.train_open_browser_check.isChecked()),
            annolid_install_spec=self.train_install_spec_combo.currentText().strip()
            or "annolid",
        )
        self._launch_train_request(req, skip_preflight_prompt=force_notebook)

    def _launch_predict_request(
        self,
        req: ColabPredictRequest,
        *,
        skip_preflight_prompt: bool = False,
    ) -> None:
        if not skip_preflight_prompt:
            resolved_backend = self._ensure_direct_auth_or_prompt(
                backend=req.backend,
                resume_with_backend=lambda b: self._launch_predict_request(
                    dataclasses.replace(req, backend=b),
                    skip_preflight_prompt=True,
                ),
            )
            if resolved_backend is None:
                return
            if resolved_backend != req.backend:
                req = dataclasses.replace(req, backend=resolved_backend)

        self._reset_monitor(
            kind="predict",
            model=req.model,
            session_name=req.session_name or "",
        )
        if req.backend != "notebook":
            self.select_tab("monitor")

        svc = self._current_service()

        def _task(
            log_callback=None, progress_callback=None, cancel_event=None, **_kwargs: Any
        ):
            return svc.run_predict(
                req,
                log_callback=log_callback,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )

        self._run_background(
            "predict",
            _task,
            status_text=self.tr("Generating Colab inference notebook…")
            if req.backend == "notebook"
            else self.tr("Running Colab inference…"),
            retry_factory=lambda b: self._launch_predict_request(
                dataclasses.replace(req, backend=b or req.backend),
                skip_preflight_prompt=True,
            ),
        )

    def _on_predict_model_changed(self, _index: int = 0) -> None:
        if not hasattr(self, "predict_weights_combo"):
            return
        model_name = str(self.predict_model_combo.currentData() or "yolo_labelme")
        cur_w = self.predict_weights_combo.currentText().strip()
        if model_name not in {"yolo", "yolo_labelme"} and self._is_yolo_weight_token(
            cur_w
        ):
            self.predict_weights_combo.setCurrentText("")
        elif model_name in {"yolo", "yolo_labelme"} and not cur_w:
            self.predict_weights_combo.setCurrentText("yolo11n-seg.pt")

    def _start_predict_job(self, *, force_notebook: bool) -> None:
        source_path = self.predict_source_edit.text().strip()
        if not source_path:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Input Required"),
                self.tr("Please select a video file, image file, or image folder."),
            )
            return
        raw_extra = self.predict_extra_args_edit.text().strip()
        try:
            extra_tokens = tuple(shlex.split(raw_extra)) if raw_extra else ()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Invalid Extra CLI Args"),
                self.tr("Could not parse Extra CLI Args:\n%s") % exc,
            )
            return
        model_name = str(self.predict_model_combo.currentData() or "yolo_labelme")
        raw_weights = self.predict_weights_combo.currentText().strip()
        if model_name not in {"yolo", "yolo_labelme"} and self._is_yolo_weight_token(
            raw_weights
        ):
            effective_weights = None
        else:
            effective_weights = raw_weights or None
        imgsz_val = int(self.predict_imgsz_spin.value())
        req = ColabPredictRequest(
            model=model_name,
            source_path=source_path,
            weights=effective_weights,
            conf=float(self.predict_conf_spin.value()),
            iou=float(self.predict_iou_spin.value()),
            imgsz=imgsz_val if imgsz_val > 0 else None,
            save_csv=bool(self.predict_save_csv_check.isChecked()),
            save_video=bool(self.predict_save_video_check.isChecked()),
            no_tracking=bool(self.predict_no_tracking_check.isChecked()),
            classes=self.predict_classes_edit.text().strip() or None,
            extra_args=extra_tokens,
            accelerator=str(self.predict_gpu_combo.currentData() or "T4"),
            high_mem=bool(self.predict_high_mem_check.isChecked()),
            backend="notebook"
            if force_notebook
            else str(self.backend_combo.currentData() or "auto"),
            session_name=self.predict_session_edit.text().strip() or None,
            keep_runtime=bool(self.predict_keep_rt_check.isChecked()),
            output_dir=self.predict_output_edit.text().strip() or None,
            drive_folder=self.predict_drive_folder_edit.text().strip()
            or "Annolid/colab",
            upload_to_drive=bool(self.predict_upload_drive_check.isChecked()),
            mount_drive=bool(self.predict_mount_drive_check.isChecked()),
            open_browser=bool(self.predict_open_browser_check.isChecked()),
            annolid_install_spec=self.predict_install_spec_combo.currentText().strip()
            or "annolid",
        )
        self._launch_predict_request(req, skip_preflight_prompt=force_notebook)

    # ------------------------------------------------------------------ #
    # Jobs & Templates Actions
    # ------------------------------------------------------------------ #

    def refresh_jobs(self) -> list[ColabJobRecord]:
        jobs = self._current_service().list_jobs(limit=50)
        self._jobs_cache = list(jobs)
        self.jobs_table.setRowCount(len(jobs))
        for row_idx, rec in enumerate(jobs):
            vals = [
                rec.job_id,
                rec.kind,
                rec.model,
                rec.backend,
                rec.status,
                rec.local_output_dir or rec.notebook_path,
            ]
            for col_idx, val in enumerate(vals):
                self.jobs_table.setItem(
                    row_idx, col_idx, QtWidgets.QTableWidgetItem(str(val))
                )
        if jobs:
            self.jobs_table.resizeColumnsToContents()
        return jobs

    def _selected_job(self) -> Optional[ColabJobRecord]:
        row = self.jobs_table.currentRow()
        if row < 0 or row >= len(self._jobs_cache):
            return None
        return self._jobs_cache[row]

    def _on_inspect_selected_job(self) -> None:
        rec = self._selected_job()
        if rec is None:
            QtWidgets.QMessageBox.information(
                self, self.tr("Inspect Job"), self.tr("Select a Colab job row first.")
            )
            return
        self.inspect_job_in_monitor(rec)

    def _on_pull_selected_job(self) -> None:
        rec = self._selected_job()
        if rec is None:
            QtWidgets.QMessageBox.information(
                self, self.tr("Pull Results"), self.tr("Select a Colab job row first.")
            )
            return
        svc = self._current_service()

        def _task(log_callback=None, **_kwargs: Any) -> ColabJobRecord:
            return svc.pull_results(rec.job_id, log_callback=log_callback)

        self._run_background(
            "pull",
            _task,
            status_text=self.tr("Pulling results for %s…") % rec.job_id,
        )

    def _on_pull_drive_folder_clicked(self) -> None:
        default_root = (
            self.train_drive_folder_edit.text().strip()
            if hasattr(self, "train_drive_folder_edit")
            else "Annolid/colab"
        ) or "Annolid/colab"
        folder_path, ok = QtWidgets.QInputDialog.getText(
            self,
            self.tr("Pull Results from Google Drive Folder"),
            self.tr(
                "Enter the Google Drive job folder path (e.g. Annolid/colab/train_yolo_...):"
            ),
            text=default_root,
        )
        target = str(folder_path or "").strip()
        if not ok or not target:
            return
        svc = self._current_service()

        def _task(log_callback=None, **_kwargs: Any) -> ColabJobRecord:
            return svc.pull_results(target, log_callback=log_callback)

        self._run_background(
            "pull",
            _task,
            status_text=self.tr("Pulling Drive folder %s…") % target,
        )

    def _on_open_selected_job_url(self) -> None:
        rec = self._selected_job()
        if rec is None or not rec.colab_url:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Open in Colab"),
                self.tr("Selected job does not have a Colab URL."),
            )
            return
        webbrowser.open(rec.colab_url)

    def _on_open_selected_job_folder(self) -> None:
        rec = self._selected_job()
        if rec is None:
            return
        target_str = rec.local_output_dir or rec.local_staging_dir
        if not target_str or not Path(target_str).exists():
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Open Output Folder"),
                self.tr("Local output directory does not exist yet."),
            )
            return
        self._open_local_folder(Path(target_str))

    def _on_load_selected_predictions(self) -> None:
        rec = self._selected_job()
        if rec is None or not rec.local_output_dir:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Load Predictions"),
                self.tr("Select a completed job with downloaded local outputs first."),
            )
            return
        out_root = Path(rec.local_output_dir)
        target = resolve_colab_open_target(out_root)
        if target is None or not target.exists():
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Outputs Not Found"),
                self.tr("Output path not found: %s") % str(out_root),
            )
            return
        self.openPredictionsRequested.emit(str(target))

    def _on_open_selected_template(self) -> None:
        item = self.templates_list.currentItem()
        if item is None:
            return
        key = str(item.data(QtCore.Qt.UserRole) or "")
        tpl = get_notebook_template(key)
        if tpl is not None:
            webbrowser.open(tpl.colab_url())

    # ------------------------------------------------------------------ #
    # Browse & OS helpers
    # ------------------------------------------------------------------ #

    def _copy_text(self, text: str) -> None:
        QtWidgets.QApplication.clipboard().setText(text)
        self._append_log(f"Copied to clipboard: {text}")

    def _copy_adc_command(self) -> None:
        status = self._quick_auth_status()
        self._copy_text(str(status["adc"]["setup_command"]))

    def _browse_credentials_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Google OAuth Client JSON"),
            "",
            "JSON Files (*.json);;All Files (*)",
        )
        if path:
            self.credentials_edit.setText(path)
            self.refresh_auth_status()

    def _browse_token_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            self.tr("Select Google OAuth Token File"),
            self.token_edit.text(),
            "JSON Files (*.json);;All Files (*)",
        )
        if path:
            self.token_edit.setText(path)
            self.refresh_auth_status()

    def _browse_train_dataset_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Dataset Config, Pose File, or Archive"),
            "",
            "Datasets (*.yaml *.yml *.json *.slp *.h5 *.csv *.zip *.mp4 *.avi *.mov);;All Files (*)",
        )
        if path:
            self.train_dataset_edit.setText(path)

    def _browse_train_dataset_dir(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select Dataset Folder")
        )
        if path:
            self.train_dataset_edit.setText(path)

    def _browse_train_weights(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Initial Weights"),
            "",
            "Checkpoints (*.pt *.pth *.ckpt);;All Files (*)",
        )
        if path:
            self.train_weights_combo.setCurrentText(path)

    def _browse_predict_source_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Video or Image"),
            "",
            "Media (*.mp4 *.avi *.mov *.mkv *.png *.jpg *.jpeg);;All Files (*)",
        )
        if path:
            self.predict_source_edit.setText(path)

    def _browse_predict_weights(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Trained Weights"),
            "",
            "Checkpoints (*.pt *.pth *.ckpt *.onnx);;All Files (*)",
        )
        if path:
            self.predict_weights_combo.setCurrentText(path)

    def _browse_dir_into(self, target_edit: QtWidgets.QLineEdit) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select Folder")
        )
        if path:
            target_edit.setText(path)

    @staticmethod
    def _find_best_checkpoint(downloaded_files: list[str]) -> Optional[str]:
        return find_best_checkpoint(downloaded_files)

    @staticmethod
    def _open_local_folder(path: Path) -> None:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def _on_open_sim2real_studio_clicked(self) -> None:
        from annolid.gui.widgets.sim2real_dialog import Sim2RealStudioDialog

        initial_videos: list[str] = []
        src_edit = getattr(self, "predict_source_edit", None)
        if src_edit is not None:
            raw = src_edit.text().strip()
            if raw and Path(raw).exists():
                initial_videos.append(raw)
        dlg = getattr(self, "_sim2real_dialog", None)
        if dlg is None:
            dlg = Sim2RealStudioDialog(
                initial_video_paths=initial_videos or None,
                colab_service=self._service,
                parent=self,
            )
            dlg.finished.connect(lambda *_: setattr(self, "_sim2real_dialog", None))
            dlg.destroyed.connect(lambda *_: setattr(self, "_sim2real_dialog", None))
            self._sim2real_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _retire_background_threads(self) -> None:
        from annolid.gui.qt_threads import retire_thread

        self._elapsed_timer.stop()
        if hasattr(self, "_log_flush_timer"):
            self._log_flush_timer.stop()
        self._pending_after_cleanup = None
        self._run_pending_after_cleanup = False

        if self._worker_thread is not None:
            wt = self._worker_thread
            ww = self._worker
            wb = self._worker_bridge
            self._worker_thread = None
            self._worker = None
            self._worker_bridge = None
            if wt.isRunning():
                self._cancel_active_task()
            retire_thread(wt, ww, bridge=wb, wait_ms=2000)

        if self._account_thread is not None:
            at = self._account_thread
            aw = self._account_worker
            ab = self._account_bridge
            self._account_thread = None
            self._account_worker = None
            self._account_bridge = None
            retire_thread(at, aw, bridge=ab, wait_ms=500)

    def _confirm_and_stop_before_close(self) -> bool:
        if self._closed:
            return True
        if (
            not self._close_confirmed
            and self._worker_thread is not None
            and self._worker_thread.isRunning()
        ):
            reply = QtWidgets.QMessageBox.question(
                self,
                self.tr("Colab Task Running"),
                self.tr("A Colab task is still running. Cancel it and close?"),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            )
            if reply != QtWidgets.QMessageBox.Yes:
                return False
            self._close_confirmed = True
        self._closed = True
        self._retire_background_threads()
        return True

    def reject(self) -> None:
        if not self._confirm_and_stop_before_close():
            return
        super().reject()

    def done(self, result: int) -> None:
        if not self._closed:
            self._closed = True
            self._retire_background_threads()
        super().done(result)

    def closeEvent(self, event: Any) -> None:
        if not self._confirm_and_stop_before_close():
            event.ignore()
            return
        super().closeEvent(event)


__all__ = [
    "ColabAuthCodeDialog",
    "ColabSignInDialog",
    "ColabStudioDialog",
    "ColabStudioTabsMixin",
    "_ColabMetricsChartWidget",
    "_ColabTaskWorker",
    "_format_duration",
]
