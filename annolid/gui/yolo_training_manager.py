import shlex
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.qt_threads import (
    attach_worker_to_thread,
    retire_thread,
)
from annolid.gui.training_manager_base import BaseTrainingManager
from annolid.gui.workers import FlexibleWorker
from annolid.utils.logger import logger
from annolid.utils.runs import allocate_run_dir, shared_runs_root
from annolid.yolo import infer_yolo_task
from annolid.yolo.dataset_prep import (
    PreparedYOLODataset,
    YOLODatasetError,
    check_training_preflight,
    count_dataset_images,
    infer_flip_idx,
    prepare_yolo_dataset,
    write_durable_yolo_yaml,
)

_RESERVED_OVERRIDE_KEYS = frozenset(
    {
        "model",
        "data",
        "device",
        "plots",
        "project",
        "name",
        "resume",
        "epochs",
        "imgsz",
        "batch",
        "exist_ok",
    }
)


class _TrainingCancelled(RuntimeError):
    """Sentinel raised when YOLO training is cancelled by the user."""


@dataclass(frozen=True)
class _CLITrainingOutcome:
    save_dir: str
    best_weights: Optional[str] = None


def _locate_run_checkpoint(run_dir: Path) -> Optional[Path]:
    for filename in ("best.pt", "last.pt"):
        candidate = run_dir / "weights" / filename
        if candidate.is_file():
            return candidate
    return None


class YOLOTrainingManager(BaseTrainingManager):
    """Encapsulates YOLO training orchestration for the Annolid GUI."""

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self._temp_dataset_dirs: List[Path] = []
        self._prepared_bundles: Dict[Path, PreparedYOLODataset] = {}
        self._prepared_meta: Dict[Path, Tuple[str, Optional[str]]] = {}
        self._active_jobs: List[Tuple[QtCore.QThread, FlexibleWorker, str]] = []
        self._process_lock = threading.Lock()
        self._active_process: Any = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def prepare_data_config(
        self,
        config_file: str,
        *,
        expected_task: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve training data config and persist a YOLO-compatible temp YAML."""
        try:
            prepared = prepare_yolo_dataset(
                config_file,
                expected_task=expected_task,
            )
        except YOLODatasetError as exc:
            if exc.critical:
                QtWidgets.QMessageBox.critical(self._window, exc.title, exc.message)
            else:
                QtWidgets.QMessageBox.warning(self._window, exc.title, exc.message)
            return None
        except Exception as exc:
            logger.exception("Failed to prepare YOLO dataset config: %s", config_file)
            QtWidgets.QMessageBox.critical(
                self._window,
                "Dataset Error",
                f"Could not prepare dataset configuration:\n{config_file}\n\n{exc}",
            )
            return None

        normalized_temp_configs: List[Path] = []
        for cfg_p in prepared.temp_configs:
            try:
                norm_cfg = Path(cfg_p).expanduser().resolve()
            except OSError:
                norm_cfg = Path(cfg_p)
            normalized_temp_configs.append(norm_cfg)
        prepared.temp_configs = normalized_temp_configs

        # Release any superseded staging bundle created for the same input config.
        raw_source_key = str(Path(config_file).expanduser().resolve())
        for prev_key, (prev_src, _prev_task) in list(self._prepared_meta.items()):
            if prev_src == raw_source_key:
                self._release_prepared_bundle(str(prev_key))

        self._temp_configs.extend(prepared.temp_configs)
        self._temp_dataset_dirs.extend(prepared.temp_dataset_dirs)
        try:
            key = prepared.data_yaml.expanduser().resolve()
        except OSError:
            key = prepared.data_yaml
        self._prepared_bundles[key] = prepared
        self._prepared_meta[key] = (raw_source_key, expected_task)
        return str(key)

    def _resolve_config_for_task(
        self,
        data_config_path: str,
        *,
        expected_task: Optional[str],
    ) -> Optional[str]:
        config_path = Path(data_config_path).expanduser().resolve()
        prepared_meta = self._prepared_meta.get(config_path)
        bundle = self._prepared_bundles.get(config_path)
        requires_strict_task = bool(bundle is not None and bundle.temp_dataset_dirs)
        if prepared_meta is None:
            task_matches = True
        elif expected_task is None:
            task_matches = True
        elif requires_strict_task:
            task_matches = prepared_meta[1] == expected_task
        else:
            task_matches = prepared_meta[1] in (None, expected_task)
        if config_path in self._temp_configs and task_matches:
            return str(config_path)
        reprepare_src = (
            prepared_meta[0]
            if prepared_meta is not None and not task_matches
            else str(config_path)
        )
        if prepared_meta is not None and not task_matches:
            self._release_prepared_bundle(str(config_path))
        return self.prepare_data_config(
            reprepare_src,
            expected_task=expected_task,
        )

    def start_training(
        self,
        *,
        yolo_model_file: str,
        model_path: Optional[str],
        data_config_path: str,
        epochs: int,
        image_size: int,
        batch_size: int,
        device: Optional[str],
        plots: bool,
        train_overrides: Optional[Dict[str, Any]],
        out_dir: Optional[str],
        resume: bool = False,
        open_dashboard: bool = True,
    ) -> bool:
        """Launch YOLO training on a background thread."""
        if not str(data_config_path or "").strip():
            QtWidgets.QMessageBox.warning(
                self._window,
                "Invalid Dataset",
                "Please select a YOLO data.yaml or COCO dataset folder before starting training.",
            )
            return False

        if self._training_running:
            QtWidgets.QMessageBox.warning(
                self._window,
                "Training In Progress",
                "A YOLO training job is already running in the background.",
            )
            self._release_prepared_bundle(data_config_path)
            return False

        # Validate explicit local checkpoint paths before preparing datasets or allocating a run_dir.
        if model_path:
            model_candidate = Path(model_path).expanduser()
            if not model_candidate.exists():
                QtWidgets.QMessageBox.warning(
                    self._window,
                    "Checkpoint Not Found",
                    f"Selected model checkpoint does not exist:\n{model_candidate}",
                )
                self._release_prepared_bundle(data_config_path)
                return False
        elif yolo_model_file:
            raw_yolo = str(yolo_model_file).strip()
            looks_like_path = (
                "/" in raw_yolo
                or "\\" in raw_yolo
                or raw_yolo.startswith((".", "~"))
                or Path(raw_yolo).is_absolute()
            )
            if looks_like_path and not Path(raw_yolo).expanduser().exists():
                QtWidgets.QMessageBox.warning(
                    self._window,
                    "Weights Not Found",
                    f"Selected YOLO weights path does not exist:\n{Path(raw_yolo).expanduser()}",
                )
                self._release_prepared_bundle(data_config_path)
                return False

        expected_task = self._infer_expected_task(
            yolo_model_file,
            model_path=model_path,
        )
        resolved_cfg = self._resolve_config_for_task(
            data_config_path,
            expected_task=expected_task,
        )
        if not resolved_cfg:
            return False
        data_config_path = resolved_cfg

        from annolid.yolo import resolve_weight_path, resolve_yolo_device
        from annolid.yolo.ultralytics_cli import (
            build_yolo_train_command,
            ensure_parent_dir,
            format_yolo_cli_error,
            run_yolo_cli,
        )

        resolved_device = resolve_yolo_device(device)

        if not self._confirm_preflight(
            data_config_path=data_config_path,
            batch_size=batch_size,
            device=resolved_device,
            plots=plots,
            expected_task=expected_task,
        ):
            self._release_prepared_bundle(data_config_path)
            return False

        if expected_task == "pose":
            try:
                payload = (
                    yaml.safe_load(Path(data_config_path).read_text(encoding="utf-8"))
                    or {}
                )
            except (OSError, yaml.YAMLError, ValueError, TypeError):
                logger.debug(
                    "Could not re-parse YOLO pose data config %s",
                    data_config_path,
                    exc_info=True,
                )
                payload = {}
            if not payload.get("kpt_shape"):
                QtWidgets.QMessageBox.warning(
                    self._window,
                    "Pose Dataset Required",
                    "The selected YOLO pose model requires a dataset with 'kpt_shape'.\n\n"
                    "Choose a YOLO pose dataset or a COCO keypoints dataset.",
                )
                self._release_prepared_bundle(data_config_path)
                return False

        model_label = Path(model_path or yolo_model_file).stem or "yolo"
        runs_root = (
            Path(out_dir).expanduser().resolve() if out_dir else shared_runs_root()
        )
        run_dir: Optional[Path] = None
        if resume:
            resume_raw = model_path or yolo_model_file
            if resume_raw:
                try:
                    resume_ckpt = Path(resume_raw).expanduser().resolve()
                except OSError:
                    resume_ckpt = None
                if (
                    resume_ckpt is not None
                    and resume_ckpt.is_file()
                    and resume_ckpt.parent.name == "weights"
                ):
                    run_dir = resume_ckpt.parent.parent
                    runs_root = run_dir.parent
                    run_rel = Path(run_dir.name)
        if run_dir is None:
            run_dir = allocate_run_dir(
                task="yolo",
                model=model_label,
                runs_root=runs_root,
            )
            run_rel = run_dir.relative_to(runs_root)

        self._training_running = True
        self._active_run_dir = run_dir
        started_emitted = False
        thread: Optional[QtCore.QThread] = None
        try:
            self._window.statusBar().showMessage(
                self._window.tr("YOLO training started in the background...")
            )
            self._show_start_notification(run_dir=run_dir)
            self.training_started.emit(
                {
                    "task": "yolo",
                    "model": model_label,
                    "run_dir": str(run_dir),
                    "total_steps": int(epochs),
                    "step_unit": "epoch",
                    "open_dashboard": bool(open_dashboard),
                }
            )
            started_emitted = True

            def _set_active_process(proc: Any) -> None:
                with self._process_lock:
                    self._active_process = proc

            def train_task(*, stop_event=None):
                if stop_event is not None and stop_event.is_set():
                    raise _TrainingCancelled("YOLO training cancelled by user.")

                chosen_model = model_path or yolo_model_file
                if model_path:
                    model_candidate = Path(model_path).expanduser()
                    if not model_candidate.exists():
                        raise RuntimeError(
                            f"Selected model checkpoint does not exist:\n{model_candidate}"
                        )
                    model_arg = str(model_candidate.resolve())
                else:
                    weight_path = resolve_weight_path(yolo_model_file)
                    model_arg = ensure_parent_dir(str(weight_path))

                run_dir.mkdir(parents=True, exist_ok=True)
                log_path = run_dir / "train.log"

                # Persist a durable copy of the resolved data.yaml inside run_dir when not
                # pointing at an ephemeral COCO staging dir so `--resume` and post-training
                # keypoint-name inference keep working after temp YAML cleanup.
                data_arg_path = Path(data_config_path).expanduser().resolve()
                bundle = self._prepared_bundles.get(data_arg_path)
                if bundle is not None and not bundle.temp_dataset_dirs:
                    try:
                        data_arg_path = write_durable_yolo_yaml(
                            bundle.data_cfg, run_dir / "resolved_data.yaml"
                        )
                    except OSError:
                        logger.debug(
                            "Failed writing durable resolved_data.yaml in %s",
                            run_dir,
                            exc_info=True,
                        )

                overrides: Dict[str, Any] = {}
                workers_arg = 0
                if train_overrides:
                    for key, value in dict(train_overrides).items():
                        if value is None:
                            continue
                        key_str = str(key).strip()
                        if not key_str:
                            continue
                        key_low = key_str.lower()
                        if key_low == "workers":
                            try:
                                workers_arg = max(0, int(value))
                            except (TypeError, ValueError):
                                workers_arg = 0
                            continue
                        if key_low in _RESERVED_OVERRIDE_KEYS:
                            continue
                        overrides[key_str] = value

                cmd = build_yolo_train_command(
                    model=str(model_arg),
                    data=str(data_arg_path),
                    epochs=int(epochs),
                    imgsz=int(image_size),
                    batch=int(batch_size),
                    device=resolved_device,
                    project=str(runs_root),
                    name=str(run_rel),
                    exist_ok=True,
                    plots=bool(plots),
                    workers=workers_arg,
                    resume=bool(resume),
                    overrides=overrides,
                )

                cmd_line = shlex.join(str(tok) for tok in cmd)
                try:
                    (run_dir / "command.txt").write_text(
                        cmd_line + "\n", encoding="utf-8"
                    )
                except OSError:
                    logger.debug(
                        "Failed writing YOLO training command.txt in %s",
                        run_dir,
                        exc_info=True,
                    )

                from annolid.yolo.tensorboard_logging import YOLORunTensorBoardLogger

                tb_logger = YOLORunTensorBoardLogger(run_dir=run_dir)
                tb_logger.write_static_metadata(
                    command=cmd_line,
                    hparams={
                        "model": str(model_arg),
                        "data": str(data_arg_path),
                        "epochs": int(epochs),
                        "imgsz": int(image_size),
                        "batch": int(batch_size),
                        "workers": int(workers_arg),
                        "device": str(resolved_device or ""),
                        "plots": bool(plots),
                        "resume": bool(resume),
                        "run_dir": str(run_dir),
                        "started_at": time.strftime(
                            "%Y-%m-%d %H:%M:%S", time.localtime()
                        ),
                    },
                )

                poll_stop = threading.Event()

                def poll_loop() -> None:
                    while not poll_stop.is_set():
                        try:
                            tb_logger.poll_and_log_metrics()
                            tb_logger.poll_and_log_images()
                        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
                            logger.debug(
                                "Failed polling YOLO TensorBoard metrics/images",
                                exc_info=True,
                            )
                        poll_stop.wait(2.0)

                poll_thread = threading.Thread(
                    target=poll_loop, name="annolid-yolo-tb-poll", daemon=True
                )
                poll_thread.start()

                log_fh = None
                try:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_fh = log_path.open("a", encoding="utf-8")
                except OSError:
                    logger.debug(
                        "Could not open YOLO training log file %s",
                        log_path,
                        exc_info=True,
                    )
                    log_fh = None

                def sink(line: str) -> None:
                    line = line.rstrip("\n")
                    if line:
                        logger.info("[yolo] %s", line)
                    tb_logger.record_output_line(line)
                    if log_fh is not None:
                        try:
                            log_fh.write(line + "\n")
                            log_fh.flush()
                        except (OSError, ValueError):
                            logger.debug(
                                "Failed writing YOLO training log line", exc_info=True
                            )

                def _stop_poller() -> None:
                    poll_stop.set()
                    if poll_thread.is_alive():
                        try:
                            poll_thread.join(timeout=2.0)
                        except RuntimeError:
                            logger.debug(
                                "Failed joining YOLO TensorBoard polling thread",
                                exc_info=True,
                            )

                try:
                    try:
                        completed = run_yolo_cli(
                            cmd,
                            stop_event=stop_event,
                            output_sink=sink,
                            process_callback=_set_active_process,
                        )
                    except RuntimeError as exc:
                        if (
                            stop_event is not None and stop_event.is_set()
                        ) or "cancelled" in str(exc).lower():
                            raise _TrainingCancelled(
                                "YOLO training cancelled by user."
                            ) from exc
                        raise
                    finally:
                        _stop_poller()

                    if stop_event is not None and stop_event.is_set():
                        raise _TrainingCancelled("YOLO training cancelled by user.")

                    if completed.returncode != 0:
                        raise RuntimeError(
                            format_yolo_cli_error(
                                completed,
                                model=str(chosen_model),
                                device=resolved_device,
                            )
                        )
                    tb_logger.poll_and_log_metrics()
                    tb_logger.finalize(ok=True)
                    ckpt = _locate_run_checkpoint(run_dir)
                    return _CLITrainingOutcome(
                        save_dir=str(run_dir),
                        best_weights=(str(ckpt) if ckpt is not None else None),
                    )
                except _TrainingCancelled as exc:
                    _stop_poller()
                    tb_logger.poll_and_log_metrics()
                    tb_logger.finalize(ok=False, error=str(exc))
                    raise
                except Exception as exc:
                    _stop_poller()
                    tb_logger.poll_and_log_metrics()
                    tb_logger.finalize(ok=False, error=str(exc))
                    raise
                finally:
                    _stop_poller()
                    _set_active_process(None)
                    try:
                        if log_fh is not None:
                            log_fh.close()
                    except OSError:
                        logger.debug(
                            "Failed closing YOLO training log file handle",
                            exc_info=True,
                        )
                    tb_logger.close()

            worker = FlexibleWorker(train_task)
            thread, bridge = attach_worker_to_thread(worker, owner=self)
            self._active_jobs.append((thread, worker, data_config_path))
            self._job_bridges[id(thread)] = bridge

            def on_finished(outcome):
                cancelled = (
                    isinstance(outcome, _TrainingCancelled) or outcome == "Stopped"
                )
                failed = isinstance(outcome, Exception) and not cancelled
                ok = not cancelled and not failed
                save_dir = getattr(outcome, "save_dir", None)
                best_weights = getattr(outcome, "best_weights", None)

                # Reset state & notify listeners BEFORE showing any blocking modal dialog.
                self._finalize_job_state(thread, data_config_path)
                self.training_finished.emit(
                    {
                        "task": "yolo",
                        "model": model_label,
                        "run_dir": str(save_dir or run_dir),
                        "best_weights": best_weights,
                        "ok": ok,
                        "cancelled": cancelled,
                    }
                )
                self._handle_finished_ui(outcome, cancelled=cancelled)

            bridge.connect(worker.finished_signal, on_finished, arity=1)
            worker.finished_signal.connect(thread.quit, QtCore.Qt.DirectConnection)
            thread.started.connect(worker.run, QtCore.Qt.QueuedConnection)
            from annolid.gui.qt_threads import safe_single_shot

            def _start_if_active() -> None:
                if not any(job[0] is thread for job in self._active_jobs):
                    return
                if worker.is_stopped():
                    retire_thread(thread, worker, bridge=bridge)
                    on_finished(_TrainingCancelled("YOLO training cancelled by user."))
                    return
                thread.start()

            safe_single_shot(thread, 0, _start_if_active)
            return True
        except Exception:
            if thread is not None:
                self._active_jobs = [
                    job for job in self._active_jobs if job[0] is not thread
                ]
                self._job_bridges.pop(id(thread), None)
            self._training_running = False
            self._active_run_dir = None
            self._close_start_notification()
            self._release_prepared_bundle(data_config_path)
            if started_emitted:
                self.training_finished.emit(
                    {
                        "task": "yolo",
                        "model": model_label,
                        "run_dir": str(run_dir),
                        "best_weights": None,
                        "ok": False,
                        "cancelled": False,
                    }
                )
            raise

    def stop_training(self) -> bool:
        """Request graceful cancellation of the active YOLO training job."""
        if not self._active_jobs:
            return False
        stopped_any = False
        for _thread, worker, _temp_cfg in list(self._active_jobs):
            try:
                worker.request_stop()
                stopped_any = True
            except Exception:
                logger.debug("Could not signal YOLO worker stop.", exc_info=True)
        with self._process_lock:
            proc = self._active_process
            proc_alive = proc is not None and proc.poll() is None
        if proc_alive and proc is not None:
            try:
                from annolid.yolo.ultralytics_cli import _terminate_process_tree

                _terminate_process_tree(proc)
                stopped_any = True
            except Exception:
                logger.debug(
                    "Could not terminate active YOLO subprocess", exc_info=True
                )
        if stopped_any and self._window is not None:
            try:
                self._window.statusBar().showMessage(
                    self._window.tr("Stopping YOLO training...")
                )
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed updating status bar while stopping YOLO training",
                    exc_info=True,
                )
        return stopped_any

    def _infer_expected_task(
        self,
        yolo_model_file: str,
        *,
        model_path: Optional[str],
    ) -> Optional[str]:
        inferred = infer_yolo_task(model_path, fallback_weight=yolo_model_file)
        if inferred in {"detect", "pose", "seg", "obb", "cls"}:
            return inferred
        return None

    def _infer_flip_idx(self, data_cfg: Dict[str, Any]) -> Optional[List[int]]:
        return infer_flip_idx(data_cfg)

    def _confirm_preflight(
        self,
        *,
        data_config_path: str,
        batch_size: int,
        device: Optional[str],
        plots: bool,
        expected_task: Optional[str] = None,
    ) -> bool:
        warnings = check_training_preflight(
            data_config_path,
            batch_size=batch_size,
            device=device,
            plots=plots,
            expected_task=expected_task,
        )
        if not warnings:
            return True

        message = (
            "Potential training issues detected:\n\n- "
            + "\n- ".join(warnings)
            + "\n\nDo you want to start training anyway?"
        )
        reply = QtWidgets.QMessageBox.warning(
            self._window,
            "YOLO Training Preflight",
            message,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        return reply == QtWidgets.QMessageBox.Yes

    def _count_images(self, entry: Union[str, List[str], Tuple[str, ...], None]) -> int:
        return count_dataset_images(entry)

    def cleanup(self) -> None:
        """Stop running jobs, terminate active subprocesses, and remove temp files."""
        with self._process_lock:
            proc = self._active_process
            proc_alive = proc is not None and proc.poll() is None
        if proc_alive and proc is not None:
            try:
                from annolid.yolo.ultralytics_cli import (
                    _force_kill_process_tree,
                    _terminate_process_tree,
                )

                _terminate_process_tree(proc)
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        _force_kill_process_tree(proc)
            except Exception:
                logger.debug(
                    "Failed stopping YOLO subprocess during cleanup", exc_info=True
                )

        all_retired = True
        while self._active_jobs:
            thread, worker, temp_config = self._active_jobs.pop()
            bridge = self._job_bridges.pop(id(thread), None)
            try:
                worker.request_stop()
            except (RuntimeError, AttributeError):
                logger.debug(
                    "Failed signaling YOLO worker stop during cleanup", exc_info=True
                )
            retired = retire_thread(thread, worker, bridge=bridge, wait_ms=2500)
            if retired is False:
                all_retired = False
            elif temp_config:
                self._release_prepared_bundle(temp_config)

        self._training_running = False
        self._active_run_dir = None
        if all_retired:
            super().cleanup()
            self._cleanup_temp_dataset_dirs()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _release_prepared_bundle(self, data_config_path: Optional[str]) -> None:
        if not data_config_path:
            return
        try:
            key = Path(data_config_path).expanduser().resolve()
        except OSError:
            key = Path(data_config_path)

        self._prepared_meta.pop(key, None)
        bundle = self._prepared_bundles.pop(key, None)
        if bundle is not None:
            for cfg in list(bundle.temp_configs):
                self._release_temp_config(str(cfg))
            for ddir in list(bundle.temp_dataset_dirs):
                if ddir in self._temp_dataset_dirs:
                    self._temp_dataset_dirs.remove(ddir)
                try:
                    if ddir.exists():
                        shutil.rmtree(ddir)
                except OSError:
                    logger.debug(
                        "Could not remove temporary YOLO dataset dir: %s",
                        ddir,
                        exc_info=True,
                    )
            bundle.temp_configs.clear()
            bundle.temp_dataset_dirs.clear()
        else:
            self._release_temp_config(data_config_path)

    def _finalize_job_state(self, thread: QtCore.QThread, temp_config: str) -> None:
        self._training_running = False
        self._active_run_dir = None
        self._active_jobs = [job for job in self._active_jobs if job[0] is not thread]
        self._job_bridges.pop(id(thread), None)
        self._release_prepared_bundle(temp_config)
        self._close_start_notification()

    def _refresh_window_models(self) -> None:
        ai_mgr = getattr(self._window, "ai_model_manager", None)
        if ai_mgr is not None and hasattr(ai_mgr, "refresh"):
            try:
                ai_mgr.refresh()
            except Exception:
                logger.debug("Could not refresh AI model dropdown.", exc_info=True)

    def _activate_trained_model(self, weights_path: Path) -> None:
        ai_mgr = getattr(self._window, "ai_model_manager", None)
        if ai_mgr is None:
            return
        if hasattr(ai_mgr, "select_or_add_custom_model"):
            try:
                ai_mgr.select_or_add_custom_model(weights_path)
                return
            except Exception:
                logger.debug("Could not activate trained model.", exc_info=True)
        self._refresh_window_models()

    def _launch_inference_for_weights(self, weights_path: Path) -> None:
        if hasattr(self._window, "open_inference_wizard"):
            try:
                self._window.open_inference_wizard(model_path=str(weights_path))
                return
            except TypeError:
                try:
                    self._window.open_inference_wizard()
                    return
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    logger.debug(
                        "Could not launch InferenceWizard without model_path.",
                        exc_info=True,
                    )
            except Exception:
                logger.debug("Could not launch InferenceWizard.", exc_info=True)

    def _handle_finished(
        self,
        outcome: Any,
        thread: QtCore.QThread,
        worker: FlexibleWorker,
        temp_config: str,
    ) -> None:
        """Backward-compatible wrapper finalizing job state and displaying outcome UI."""
        del worker
        cancelled = isinstance(outcome, _TrainingCancelled) or outcome == "Stopped"
        self._finalize_job_state(thread, temp_config)
        self._handle_finished_ui(outcome, cancelled=cancelled)

    def _handle_finished_ui(self, outcome: Any, *, cancelled: bool = False) -> None:
        if cancelled:
            logger.info("YOLO training cancelled by user.")
            if self._window is not None:
                try:
                    self._window.statusBar().showMessage(
                        self._window.tr("YOLO training cancelled.")
                    )
                except (RuntimeError, TypeError, AttributeError):
                    pass
            return

        if isinstance(outcome, Exception):
            logger.error("YOLO training failed: %s", outcome)
            QtWidgets.QMessageBox.critical(
                self._window,
                "Training Error",
                f"An error occurred during YOLO training:\n{outcome}",
            )
            self._window.statusBar().showMessage(
                self._window.tr("YOLO training failed. Check logs for details.")
            )
            return

        save_dir = getattr(outcome, "save_dir", None)
        best_weights_str = getattr(outcome, "best_weights", None)
        best_weights = (
            Path(best_weights_str)
            if best_weights_str and Path(best_weights_str).is_file()
            else (_locate_run_checkpoint(Path(save_dir)) if save_dir else None)
        )

        # Immediately expose the newly trained checkpoint in the GUI model selector.
        self._refresh_window_models()

        self._window.statusBar().showMessage(
            self._window.tr("YOLO training completed.")
        )

        if best_weights is None:
            details = f"\nResults are saved to:\n{save_dir}" if save_dir else ""
            QtWidgets.QMessageBox.information(
                self._window,
                "Training Completed",
                "YOLO model training completed successfully!" + details,
            )
            return

        box = QtWidgets.QMessageBox(self._window)
        box.setIcon(QtWidgets.QMessageBox.Information)
        box.setWindowTitle("Training Completed")
        box.setText("YOLO model training completed successfully!")
        info_lines = []
        if best_weights is not None:
            info_lines.append(f"Best weights:\n{best_weights}")
        if save_dir:
            info_lines.append(f"Run folder:\n{save_dir}")
        box.setInformativeText("\n\n".join(info_lines))

        use_btn = box.addButton("Use Model Now", QtWidgets.QMessageBox.AcceptRole)
        infer_btn = box.addButton("Run Inference...", QtWidgets.QMessageBox.ActionRole)
        folder_btn = (
            box.addButton("Open Run Folder", QtWidgets.QMessageBox.ActionRole)
            if save_dir
            else None
        )
        box.addButton(QtWidgets.QMessageBox.Ok)
        box.exec_()

        clicked = box.clickedButton()
        if clicked == use_btn:
            self._activate_trained_model(best_weights)
        elif clicked == infer_btn:
            self._activate_trained_model(best_weights)
            self._launch_inference_for_weights(best_weights)
        elif folder_btn is not None and clicked == folder_btn and save_dir:
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(Path(save_dir).resolve()))
            )

    def _show_start_notification(self, *, run_dir: Optional[Path] = None) -> None:
        super()._show_start_notification(backend_label="YOLO", run_dir=run_dir)

    def _cleanup_temp_dataset_dirs(self) -> None:
        while self._temp_dataset_dirs:
            dataset_dir = self._temp_dataset_dirs.pop()
            try:
                if dataset_dir.exists():
                    shutil.rmtree(dataset_dir)
            except FileNotFoundError:
                continue
            except Exception:
                logger.debug(
                    "Could not remove temporary YOLO dataset dir: %s", dataset_dir
                )
