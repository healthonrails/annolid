from __future__ import annotations

import json
import os
import platform
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml
from qtpy import QtCore, QtGui, QtWidgets

from annolid.datasets.coco import build_coco_spec_from_dataset_path
from annolid.datasets.labelme_collection import DEFAULT_LABEL_INDEX_DIRNAME
from annolid.gui.qt_threads import (
    attach_worker_to_thread,
    retire_thread,
)
from annolid.gui.training_manager_base import BaseTrainingManager
from annolid.gui.workers import FlexibleWorker
from annolid.segmentation.dino_kpseg import defaults as dino_defaults
from annolid.segmentation.dino_kpseg.format_utils import (
    normalize_dino_kpseg_data_format,
)
from annolid.utils.logger import logger
from annolid.utils.runs import allocate_run_dir, new_run_dir, shared_runs_root


class _TrainingCancelled(RuntimeError):
    pass


class DinoKPSEGTrainingManager(BaseTrainingManager):
    """Encapsulates DinoKPSEG training orchestration for the Annolid GUI."""

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self._active_jobs: List[Tuple[QtCore.QThread, FlexibleWorker]] = []
        self._process_lock = threading.Lock()
        self._active_process: Optional[subprocess.Popen] = None

    def stop_training(self) -> bool:
        """Request graceful cancellation of the active DinoKPSEG training job."""
        stopped_any = False
        for _thread, worker in list(self._active_jobs):
            try:
                worker.request_stop()
                stopped_any = True
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Could not signal DinoKPSEG worker stop: %s", exc)

        with self._process_lock:
            proc = self._active_process
        if proc is not None and proc.poll() is None:
            stopped_any = True
            if self._active_jobs:
                # Let the worker thread handle wait + SIGKILL escalation cleanly
                # without blocking the Qt UI thread.
                try:
                    if platform.system().lower() != "windows":
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                except OSError as exc:
                    logger.debug("Non-blocking stop signal fallback: %s", exc)
            else:
                self._terminate_active_process()

        if stopped_any and self._window is not None:
            try:
                self._window.statusBar().showMessage(
                    self._window.tr("Stopping DinoKPSEG training...")
                )
            except (RuntimeError, TypeError, AttributeError) as exc:
                logger.debug(
                    "Failed updating status bar while stopping DinoKPSEG training: %s",
                    exc,
                )
        return stopped_any

    def cleanup(self) -> None:
        self._terminate_active_process()
        while self._active_jobs:
            thread, worker = self._active_jobs.pop()
            bridge = self._job_bridges.pop(id(thread), None)
            try:
                worker.request_stop()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed requesting stop on DINO kpseg worker during cleanup: %s",
                    exc,
                )
            retire_thread(thread, worker, bridge=bridge, wait_ms=2000)
        self._active_run_dir = None
        super().cleanup()

    def prepare_data_config(
        self,
        config_file: str,
        *,
        data_format: str = "auto",
    ) -> Optional[str]:
        """Resolve relative paths in a pose dataset YAML or folder and persist to a temp file."""
        config_path = Path(config_file).expanduser().resolve()
        if not config_path.exists():
            QtWidgets.QMessageBox.warning(
                self._window,
                "Invalid Dataset",
                f"Dataset configuration path not found:\n{config_path}",
            )
            return None

        anchor_path = config_path
        data_cfg: Dict[str, Any]
        if config_path.is_dir():
            yaml_candidate = next(
                (
                    config_path / name
                    for name in ("labelme_spec.yaml", "coco_spec.yaml", "data.yaml")
                    if (config_path / name).is_file()
                ),
                None,
            )
            if yaml_candidate is not None:
                config_path = yaml_candidate.resolve()
                anchor_path = config_path
                try:
                    with config_path.open("r", encoding="utf-8") as stream:
                        data_cfg = yaml.safe_load(stream) or {}
                except Exception as exc:
                    logger.exception("Failed to load dataset config: %s", config_path)
                    QtWidgets.QMessageBox.critical(
                        self._window,
                        "Dataset Error",
                        f"Could not read dataset configuration:\n{config_path}\n\n{exc}",
                    )
                    return None
            else:
                inferred_coco = build_coco_spec_from_dataset_path(config_path)
                if inferred_coco is None:
                    QtWidgets.QMessageBox.warning(
                        self._window,
                        "Invalid Dataset",
                        f"Folder does not contain a pose YAML spec or recognizable COCO annotations:\n{config_path}",
                    )
                    return None
                data_cfg = dict(inferred_coco)
                anchor_path = config_path / "coco_spec.yaml"
        else:
            try:
                with config_path.open("r", encoding="utf-8") as stream:
                    data_cfg = yaml.safe_load(stream) or {}
            except Exception as exc:
                logger.exception("Failed to load dataset config: %s", config_path)
                QtWidgets.QMessageBox.critical(
                    self._window,
                    "Dataset Error",
                    f"Could not read dataset configuration:\n{config_path}\n\n{exc}",
                )
                return None

        base_dir = config_path if config_path.is_dir() else config_path.parent

        def is_remote(path_str: str) -> bool:
            return path_str.startswith(("http://", "https://", "rtsp://", "rtmp://"))

        def has_glob(s: str) -> bool:
            return any(ch in s for ch in ("*", "?", "["))

        root_dir = base_dir
        if data_cfg.get("path"):
            root_candidate = Path(str(data_cfg["path"])).expanduser()
            if not root_candidate.is_absolute():
                root_candidate = (base_dir / root_candidate).resolve()
            root_dir = root_candidate
            data_cfg["path"] = str(root_dir)
        else:
            data_cfg["path"] = str(base_dir)

        data_format_norm = self._normalize_data_format(
            data_cfg, data_format=data_format
        )
        allow_annolid_logs = data_format_norm == "labelme"

        def resolve_entry(entry: Any) -> Any:
            if isinstance(entry, str):
                if not entry.strip():
                    return entry
                if is_remote(entry):
                    return entry
                entry_path = Path(entry).expanduser()
                if entry_path.is_absolute():
                    resolved = entry_path
                else:
                    resolved = (root_dir / entry_path).resolve()
                    if allow_annolid_logs and not resolved.exists():
                        candidates = [
                            root_dir / DEFAULT_LABEL_INDEX_DIRNAME / entry_path.name,
                            root_dir / "annolid_logs" / entry_path.name,
                        ]
                        for candidate in candidates:
                            if candidate.exists():
                                resolved = candidate.resolve()
                                break
                return str(resolved)
            if isinstance(entry, (list, tuple)):
                return [resolve_entry(item) for item in entry]
            return entry

        for split in ("train", "val", "test"):
            if data_cfg.get(split):
                data_cfg[split] = resolve_entry(data_cfg[split])

        if data_format_norm in {"yolo", "labelme"} and not data_cfg.get("kpt_shape"):
            QtWidgets.QMessageBox.warning(
                self._window,
                "Pose Dataset Required",
                "DinoKPSEG training requires a pose dataset YAML with 'kpt_shape'.",
            )
            return None

        if data_format_norm == "labelme":
            if not data_cfg.get("keypoint_names") and not data_cfg.get("kpt_names"):
                QtWidgets.QMessageBox.warning(
                    self._window,
                    "Keypoint Names Required",
                    "LabelMe DinoKPSEG training requires 'keypoint_names' (or 'kpt_names') in the YAML spec.",
                )
                return None
            if not data_cfg.get("format") and not data_cfg.get("type"):
                data_cfg["format"] = "labelme"
        elif data_format_norm == "coco":
            if not data_cfg.get("format") and not data_cfg.get("type"):
                data_cfg["format"] = "coco"

        missing_paths: List[str] = []
        for split in ("train", "val", "test"):
            value = data_cfg.get(split)
            if not value:
                continue
            entries = value if isinstance(value, list) else [value]
            for entry in entries:
                if not isinstance(entry, str) or is_remote(entry):
                    continue
                if has_glob(entry):
                    continue
                candidate = Path(entry).expanduser()
                if not candidate.exists():
                    missing_paths.append(f"{split}: {entry}")

        if missing_paths:
            QtWidgets.QMessageBox.warning(
                self._window,
                "Dataset Missing Files",
                "The following dataset paths could not be found:\n"
                + "\n".join(missing_paths),
            )
            return None

        if data_cfg.get("kpt_shape") and not data_cfg.get("flip_idx"):
            flip_idx = self._infer_flip_idx(data_cfg)
            if flip_idx:
                data_cfg["flip_idx"] = flip_idx

        return self._write_temp_config(data_cfg, anchor_path)

    def _infer_flip_idx(self, data_cfg: Dict[str, Any]) -> Optional[List[int]]:
        kpt_shape = data_cfg.get("kpt_shape")
        if not isinstance(kpt_shape, (list, tuple)) or len(kpt_shape) < 1:
            return None
        try:
            nkpt = int(kpt_shape[0])
        except Exception:
            return None
        if nkpt <= 0:
            return None

        kpt_labels = data_cfg.get("kpt_labels")
        if not isinstance(kpt_labels, dict) or not kpt_labels:
            return None

        labels_by_idx: Dict[int, str] = {}
        for key, value in kpt_labels.items():
            try:
                idx = int(key)
            except Exception:
                continue
            if idx < 0 or idx >= nkpt:
                continue
            label = str(value or "").strip()
            if not label:
                continue
            labels_by_idx[idx] = label

        if len(labels_by_idx) != nkpt:
            return None

        idx_by_label = {lbl.lower(): i for i, lbl in labels_by_idx.items()}

        def counterpart(label: str) -> Optional[str]:
            s = label.lower()
            swaps = [
                ("left", "right"),
                ("right", "left"),
                ("l_", "r_"),
                ("r_", "l_"),
                ("l-", "r-"),
                ("r-", "l-"),
            ]
            for a, b in swaps:
                if a in s:
                    return s.replace(a, b)
            return None

        flip_idx: List[int] = []
        for i in range(nkpt):
            label = labels_by_idx[i]
            other = counterpart(label)
            if other and other in idx_by_label:
                flip_idx.append(idx_by_label[other])
            else:
                flip_idx.append(i)

        if len(flip_idx) != nkpt:
            return None
        return flip_idx

    @staticmethod
    def _tail_log_text(path: Path, *, max_lines: int = 80) -> str:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return ""
        lines = text.splitlines()
        tail = lines[-max(1, int(max_lines)) :]
        return "\n".join(tail)

    def _validate_and_prepare_start_training(
        self,
        *,
        data_config_path: str,
        data_format: str,
        model_name: str,
        augment: bool,
        device: Optional[str],
        epochs: int,
    ) -> Optional[str]:
        if not data_config_path:
            QtWidgets.QMessageBox.warning(
                self._window,
                "Invalid Dataset",
                "Please select a pose dataset YAML or COCO folder before starting training.",
            )
            return None

        raw_cfg_path = Path(data_config_path).expanduser().resolve()
        if raw_cfg_path not in self._temp_configs:
            prepared_cfg = self.prepare_data_config(
                str(raw_cfg_path),
                data_format=str(data_format or "auto"),
            )
            if not prepared_cfg:
                return None
            resolved_cfg_path = prepared_cfg
        else:
            resolved_cfg_path = str(raw_cfg_path)

        if self._training_running:
            QtWidgets.QMessageBox.warning(
                self._window,
                "Training In Progress",
                "A DinoKPSEG training job is already running in the background.",
            )
            self._release_temp_config(resolved_cfg_path)
            return None

        if not self._preflight_ok(
            data_config_path=resolved_cfg_path,
            data_format=data_format,
            augment=augment,
            device=device,
            epochs=epochs,
        ):
            self._release_temp_config(resolved_cfg_path)
            return None

        try:
            import transformers  # noqa: F401
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self._window,
                "Missing Dependency",
                "DinoKPSEG training requires the optional dependency 'transformers'.\n\n"
                f"Import error: {exc}\n\n"
                "Install it with:\n  pip install 'transformers>=4.39'",
            )
            self._release_temp_config(resolved_cfg_path)
            return None

        if not str(model_name or "").strip():
            QtWidgets.QMessageBox.warning(
                self._window,
                "Missing Model Name",
                "Please select a DINO backbone model name before starting training.",
            )
            self._release_temp_config(resolved_cfg_path)
            return None

        return resolved_cfg_path

    def _build_training_cli_cmd(
        self,
        *,
        data_path: Path,
        data_format: str,
        output_dir: Path,
        model_name: str,
        short_side: int,
        layers: str,
        radius_px: float,
        mask_type: str,
        heatmap_sigma: Optional[float],
        instance_mode: str,
        bbox_scale: float,
        hidden_dim: int,
        lr: float,
        epochs: int,
        batch_size: int,
        workers: int,
        max_cpu_threads: int,
        max_interop_threads: int,
        threshold: float,
        bce_type: str,
        focal_alpha: float,
        focal_gamma: float,
        coord_warmup_epochs: int,
        radius_schedule: str,
        radius_start_px: float,
        radius_end_px: float,
        overfit_n: int,
        device: Optional[str],
        cache_features: bool,
        head_type: str,
        attn_heads: int,
        attn_layers: int,
        lr_pair_loss_weight: float,
        lr_pair_margin_px: float,
        lr_side_loss_weight: float,
        lr_side_loss_margin: float,
        obj_loss_weight: float,
        box_loss_weight: float,
        inst_loss_weight: float,
        multitask_aux_warmup_epochs: int,
        early_stop_patience: int,
        early_stop_min_delta: float,
        early_stop_min_epochs: int,
        best_metric: str,
        early_stop_metric: str,
        pck_weighted_weights: str,
        augment: bool,
        hflip: float,
        degrees: float,
        translate: float,
        scale: float,
        brightness: float,
        contrast: float,
        saturation: float,
        seed: Optional[int],
        tb_add_graph: bool,
        tb_projector: bool,
        tb_projector_split: str,
        tb_projector_max_images: int,
        tb_projector_max_patches: int,
        tb_projector_per_image_per_keypoint: int,
        tb_projector_pos_threshold: float,
        tb_projector_crop_px: int,
        tb_projector_sprite_border_px: int,
        tb_projector_add_negatives: bool,
        tb_projector_neg_threshold: float,
        tb_projector_negatives_per_image: int,
        auto_safe_mode: bool,
        freeze_bn: Optional[bool],
    ) -> list[str]:
        layer_tuple = self._parse_layers(layers)
        layers_arg = ",".join(str(int(x)) for x in layer_tuple)
        cmd: list[str] = [
            sys.executable,
            "-m",
            "annolid.segmentation.dino_kpseg.train",
            "--data",
            str(data_path),
            "--data-format",
            str(data_format or "auto"),
            "--output",
            str(output_dir),
            "--model-name",
            str(model_name),
            "--short-side",
            str(int(short_side)),
            f"--layers={layers_arg}",
            "--radius-px",
            str(float(radius_px)),
            "--mask-type",
            str(mask_type or dino_defaults.MASK_TYPE),
            "--instance-mode",
            str(instance_mode or dino_defaults.INSTANCE_MODE),
            "--bbox-scale",
            str(float(bbox_scale)),
            "--hidden-dim",
            str(int(hidden_dim)),
            "--lr",
            str(float(lr)),
            "--epochs",
            str(int(epochs)),
            "--batch",
            str(int(batch_size)),
            "--workers",
            str(int(workers)),
            "--max-cpu-threads",
            str(int(max_cpu_threads)),
            "--max-interop-threads",
            str(int(max_interop_threads)),
            "--threshold",
            str(float(threshold)),
            "--bce-type",
            str(bce_type or dino_defaults.BCE_TYPE),
            "--focal-alpha",
            str(float(focal_alpha)),
            "--focal-gamma",
            str(float(focal_gamma)),
            "--coord-warmup-epochs",
            str(int(coord_warmup_epochs)),
            "--radius-schedule",
            str(radius_schedule or dino_defaults.RADIUS_SCHEDULE),
            "--radius-start-px",
            str(float(radius_start_px)),
            "--radius-end-px",
            str(float(radius_end_px)),
            "--overfit-n",
            str(int(overfit_n)),
            "--head-type",
            str(head_type or dino_defaults.HEAD_TYPE),
            "--relational-heads",
            str(int(attn_heads)),
            "--relational-layers",
            str(int(attn_layers)),
            "--lr-pair-loss-weight",
            str(float(lr_pair_loss_weight)),
            "--lr-pair-margin-px",
            str(float(lr_pair_margin_px)),
            "--lr-side-loss-weight",
            str(float(lr_side_loss_weight)),
            "--lr-side-loss-margin",
            str(float(lr_side_loss_margin)),
            "--obj-loss-weight",
            str(float(obj_loss_weight)),
            "--box-loss-weight",
            str(float(box_loss_weight)),
            "--inst-loss-weight",
            str(float(inst_loss_weight)),
            "--multitask-aux-warmup-epochs",
            str(int(multitask_aux_warmup_epochs)),
            "--early-stop-patience",
            str(int(early_stop_patience)),
            "--early-stop-min-delta",
            str(float(early_stop_min_delta)),
            "--early-stop-min-epochs",
            str(int(early_stop_min_epochs)),
            "--best-metric",
            str(best_metric or dino_defaults.BEST_METRIC),
            "--early-stop-metric",
            str(early_stop_metric or dino_defaults.EARLY_STOP_METRIC),
            "--pck-weighted-weights",
            str(pck_weighted_weights or dino_defaults.PCK_WEIGHTED_WEIGHTS),
        ]
        if bool(tb_add_graph):
            cmd.append("--tb-add-graph")
        if bool(tb_projector):
            cmd.append("--tb-projector")
            cmd += [
                "--tb-projector-split",
                str(tb_projector_split or dino_defaults.TB_PROJECTOR_SPLIT),
            ]
            cmd += ["--tb-projector-max-images", str(int(tb_projector_max_images))]
            cmd += ["--tb-projector-max-patches", str(int(tb_projector_max_patches))]
            cmd += [
                "--tb-projector-per-image-per-keypoint",
                str(int(tb_projector_per_image_per_keypoint)),
            ]
            cmd += [
                "--tb-projector-pos-threshold",
                str(float(tb_projector_pos_threshold)),
            ]
            cmd += ["--tb-projector-crop-px", str(int(tb_projector_crop_px))]
            cmd += [
                "--tb-projector-sprite-border-px",
                str(int(tb_projector_sprite_border_px)),
            ]
            if bool(tb_projector_add_negatives):
                cmd.append("--tb-projector-add-negatives")
            cmd += [
                "--tb-projector-neg-threshold",
                str(float(tb_projector_neg_threshold)),
            ]
            cmd += [
                "--tb-projector-negatives-per-image",
                str(int(tb_projector_negatives_per_image)),
            ]
        if device:
            cmd += ["--device", str(device).strip()]
        if not bool(cache_features):
            cmd.append("--no-cache")
        if heatmap_sigma is not None:
            cmd += ["--heatmap-sigma", str(float(heatmap_sigma))]
        if bool(augment):
            cmd.append("--augment")
            cmd += ["--hflip", str(float(hflip))]
            cmd += ["--degrees", str(float(degrees))]
            cmd += ["--translate", str(float(translate))]
            cmd += ["--scale", str(float(scale))]
            cmd += ["--brightness", str(float(brightness))]
            cmd += ["--contrast", str(float(contrast))]
            cmd += ["--saturation", str(float(saturation))]
        if seed is not None:
            cmd += ["--seed", str(int(seed))]
        if bool(auto_safe_mode):
            cmd.append("--auto-safe-mode")
        if freeze_bn is True:
            cmd.append("--freeze-bn")
        elif freeze_bn is False:
            cmd.append("--no-freeze-bn")
        return cmd

    def _stream_training_subprocess(
        self,
        *,
        cmd: Sequence[str],
        output_dir: Path,
        log_path: Path,
        stop_event: Any,
    ) -> int:
        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        cmd_line = shlex.join(str(tok) for tok in cmd)
        try:
            (output_dir / "command.txt").write_text(cmd_line + "\n", encoding="utf-8")
        except OSError as exc:
            logger.debug(
                "Failed writing DINO kpseg command.txt in %s: %s",
                output_dir,
                exc,
            )

        with log_path.open("w", encoding="utf-8") as fh:
            fh.write("Command:\n")
            fh.write(cmd_line + "\n\n")
            fh.flush()

            creationflags = 0
            kwargs: Dict[str, Any] = {}
            if platform.system().lower() == "windows":
                creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                kwargs["start_new_session"] = True

            proc = subprocess.Popen(
                list(cmd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                creationflags=creationflags,
                **kwargs,
            )
            self._set_active_process(proc)
            output_q: "queue.Queue[Optional[str]]" = queue.Queue()

            def reader() -> None:
                try:
                    stream = proc.stdout
                    if stream is None:
                        output_q.put(None)
                        return
                    for line in stream:
                        output_q.put(line)
                except (OSError, ValueError) as exc:
                    logger.debug("DINO kpseg stdout reader stopped: %s", exc)
                finally:
                    output_q.put(None)

            reader_thread = threading.Thread(
                target=reader, name="annolid-dino-kpseg-log", daemon=True
            )
            reader_thread.start()
            try:
                while True:
                    if (
                        stop_event is not None
                        and getattr(stop_event, "is_set", None)
                        and stop_event.is_set()
                    ):
                        self._terminate_process(proc)
                        raise _TrainingCancelled("DinoKPSEG training was cancelled.")
                    drained = 0
                    while drained < 200:
                        try:
                            line = output_q.get_nowait()
                        except queue.Empty:
                            break
                        if line is None:
                            drained = 10_000
                            break
                        drained += 1
                        if line:
                            fh.write(line)
                            fh.flush()
                            logger.info("[dino_kpseg] %s", line.rstrip("\n"))

                    if proc.poll() is not None:
                        # Drain remaining lines (up to a cap) after process exit.
                        for _ in range(10_000):
                            try:
                                line = output_q.get_nowait()
                            except queue.Empty:
                                break
                            if line is None:
                                break
                            if line:
                                fh.write(line)
                                fh.flush()
                        break

                    if stop_event is not None:
                        stop_event.wait(0.2)
                    else:
                        time.sleep(0.2)
            finally:
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except (OSError, ValueError) as exc:
                    logger.debug("Failed closing DINO kpseg stdout stream: %s", exc)
                try:
                    reader_thread.join(timeout=1.0)
                except RuntimeError as exc:
                    logger.debug(
                        "Failed joining DINO kpseg stdout reader thread: %s", exc
                    )
                self._clear_active_process(proc)

        return int(proc.returncode or 0)

    def start_training(
        self,
        *,
        data_config_path: str,
        data_format: str = "auto",
        out_dir: Optional[str],
        model_name: str,
        short_side: int = dino_defaults.SHORT_SIDE,
        layers: str = dino_defaults.LAYERS,
        radius_px: float = dino_defaults.RADIUS_PX,
        mask_type: str = dino_defaults.MASK_TYPE,
        heatmap_sigma: Optional[float] = None,
        instance_mode: str = dino_defaults.INSTANCE_MODE,
        bbox_scale: float = dino_defaults.BBOX_SCALE,
        hidden_dim: int = dino_defaults.HIDDEN_DIM,
        lr: float = dino_defaults.LR,
        epochs: int = dino_defaults.EPOCHS,
        batch_size: int = dino_defaults.BATCH,
        threshold: float = dino_defaults.THRESHOLD,
        bce_type: str = dino_defaults.BCE_TYPE,
        focal_alpha: float = dino_defaults.FOCAL_ALPHA,
        focal_gamma: float = dino_defaults.FOCAL_GAMMA,
        coord_warmup_epochs: int = dino_defaults.COORD_WARMUP_EPOCHS,
        radius_schedule: str = dino_defaults.RADIUS_SCHEDULE,
        radius_start_px: float = dino_defaults.RADIUS_START_PX,
        radius_end_px: float = dino_defaults.RADIUS_END_PX,
        overfit_n: int = 0,
        device: Optional[str],
        cache_features: bool,
        head_type: str = dino_defaults.HEAD_TYPE,
        attn_heads: int = dino_defaults.ATTN_HEADS,
        attn_layers: int = dino_defaults.ATTN_LAYERS,
        lr_pair_loss_weight: float = dino_defaults.LR_PAIR_LOSS_WEIGHT,
        lr_pair_margin_px: float = dino_defaults.LR_PAIR_MARGIN_PX,
        lr_side_loss_weight: float = dino_defaults.LR_SIDE_LOSS_WEIGHT,
        lr_side_loss_margin: float = dino_defaults.LR_SIDE_LOSS_MARGIN,
        obj_loss_weight: float = dino_defaults.OBJ_LOSS_WEIGHT,
        box_loss_weight: float = dino_defaults.BOX_LOSS_WEIGHT,
        inst_loss_weight: float = dino_defaults.INST_LOSS_WEIGHT,
        multitask_aux_warmup_epochs: int = dino_defaults.MULTITASK_AUX_WARMUP_EPOCHS,
        early_stop_patience: int = dino_defaults.EARLY_STOP_PATIENCE,
        early_stop_min_delta: float = dino_defaults.EARLY_STOP_MIN_DELTA,
        early_stop_min_epochs: int = dino_defaults.EARLY_STOP_MIN_EPOCHS,
        best_metric: str = dino_defaults.BEST_METRIC,
        early_stop_metric: str = dino_defaults.EARLY_STOP_METRIC,
        pck_weighted_weights: str = dino_defaults.PCK_WEIGHTED_WEIGHTS,
        augment: bool = dino_defaults.AUGMENT_ENABLED,
        hflip: float = dino_defaults.HFLIP,
        degrees: float = dino_defaults.DEGREES,
        translate: float = dino_defaults.TRANSLATE,
        scale: float = dino_defaults.SCALE,
        brightness: float = dino_defaults.BRIGHTNESS,
        contrast: float = dino_defaults.CONTRAST,
        saturation: float = dino_defaults.SATURATION,
        seed: Optional[int] = None,
        tb_add_graph: bool = False,
        tb_projector: bool = dino_defaults.TB_PROJECTOR,
        tb_projector_split: str = dino_defaults.TB_PROJECTOR_SPLIT,
        tb_projector_max_images: int = dino_defaults.TB_PROJECTOR_MAX_IMAGES,
        tb_projector_max_patches: int = dino_defaults.TB_PROJECTOR_MAX_PATCHES,
        tb_projector_per_image_per_keypoint: int = dino_defaults.TB_PROJECTOR_PER_IMAGE_PER_KEYPOINT,
        tb_projector_pos_threshold: float = dino_defaults.TB_PROJECTOR_POS_THRESHOLD,
        tb_projector_crop_px: int = dino_defaults.TB_PROJECTOR_CROP_PX,
        tb_projector_sprite_border_px: int = dino_defaults.TB_PROJECTOR_SPRITE_BORDER_PX,
        tb_projector_add_negatives: bool = dino_defaults.TB_PROJECTOR_ADD_NEGATIVES,
        tb_projector_neg_threshold: float = dino_defaults.TB_PROJECTOR_NEG_THRESHOLD,
        tb_projector_negatives_per_image: int = dino_defaults.TB_PROJECTOR_NEGATIVES_PER_IMAGE,
        auto_safe_mode: bool = True,
        workers: int = 0,
        max_cpu_threads: int = 8,
        max_interop_threads: int = 1,
        auto_report_enabled: bool = True,
        auto_report_split: str = "test",
        auto_report_fallback_to_val: bool = True,
        auto_report_thresholds: str = "4,8,16",
        auto_report_per_keypoint: bool = False,
        auto_report_paper: bool = True,
        freeze_bn: Optional[bool] = None,
    ) -> bool:
        prepared_cfg = self._validate_and_prepare_start_training(
            data_config_path=data_config_path,
            data_format=data_format,
            model_name=model_name,
            augment=augment,
            device=device,
            epochs=epochs,
        )
        if not prepared_cfg:
            return False
        data_config_path = prepared_cfg

        output_dir = self._resolve_output_dir(
            out_dir=out_dir,
            model_name=model_name,
            data_config_path=data_config_path,
        )

        def train_task(*, stop_event=None):
            data_path = Path(data_config_path).expanduser().resolve()
            log_path = output_dir / "train.log"
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.debug(
                    "Failed creating DINO kpseg output dir %s: %s", output_dir, exc
                )
            cmd = self._build_training_cli_cmd(
                data_path=data_path,
                data_format=data_format,
                output_dir=output_dir,
                model_name=model_name,
                short_side=short_side,
                layers=layers,
                radius_px=radius_px,
                mask_type=mask_type,
                heatmap_sigma=heatmap_sigma,
                instance_mode=instance_mode,
                bbox_scale=bbox_scale,
                hidden_dim=hidden_dim,
                lr=lr,
                epochs=epochs,
                batch_size=batch_size,
                workers=workers,
                max_cpu_threads=max_cpu_threads,
                max_interop_threads=max_interop_threads,
                threshold=threshold,
                bce_type=bce_type,
                focal_alpha=focal_alpha,
                focal_gamma=focal_gamma,
                coord_warmup_epochs=coord_warmup_epochs,
                radius_schedule=radius_schedule,
                radius_start_px=radius_start_px,
                radius_end_px=radius_end_px,
                overfit_n=overfit_n,
                device=device,
                cache_features=cache_features,
                head_type=head_type,
                attn_heads=attn_heads,
                attn_layers=attn_layers,
                lr_pair_loss_weight=lr_pair_loss_weight,
                lr_pair_margin_px=lr_pair_margin_px,
                lr_side_loss_weight=lr_side_loss_weight,
                lr_side_loss_margin=lr_side_loss_margin,
                obj_loss_weight=obj_loss_weight,
                box_loss_weight=box_loss_weight,
                inst_loss_weight=inst_loss_weight,
                multitask_aux_warmup_epochs=multitask_aux_warmup_epochs,
                early_stop_patience=early_stop_patience,
                early_stop_min_delta=early_stop_min_delta,
                early_stop_min_epochs=early_stop_min_epochs,
                best_metric=best_metric,
                early_stop_metric=early_stop_metric,
                pck_weighted_weights=pck_weighted_weights,
                augment=augment,
                hflip=hflip,
                degrees=degrees,
                translate=translate,
                scale=scale,
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                seed=seed,
                tb_add_graph=tb_add_graph,
                tb_projector=tb_projector,
                tb_projector_split=tb_projector_split,
                tb_projector_max_images=tb_projector_max_images,
                tb_projector_max_patches=tb_projector_max_patches,
                tb_projector_per_image_per_keypoint=tb_projector_per_image_per_keypoint,
                tb_projector_pos_threshold=tb_projector_pos_threshold,
                tb_projector_crop_px=tb_projector_crop_px,
                tb_projector_sprite_border_px=tb_projector_sprite_border_px,
                tb_projector_add_negatives=tb_projector_add_negatives,
                tb_projector_neg_threshold=tb_projector_neg_threshold,
                tb_projector_negatives_per_image=tb_projector_negatives_per_image,
                auto_safe_mode=auto_safe_mode,
                freeze_bn=freeze_bn,
            )
            completed_rc = self._stream_training_subprocess(
                cmd=cmd,
                output_dir=output_dir,
                log_path=log_path,
                stop_event=stop_event,
            )
            if completed_rc != 0:
                if completed_rc < 0:
                    sig = -int(completed_rc)
                    raise RuntimeError(
                        f"DinoKPSEG training crashed (signal {sig}).\n\n"
                        f"Log: {log_path}\n\n{self._tail_log_text(log_path)}"
                    )
                raise RuntimeError(
                    f"DinoKPSEG training failed (exit code {completed_rc}).\n\n"
                    f"Log: {log_path}\n\n{self._tail_log_text(log_path)}"
                )

            best_path = output_dir / "weights" / "best.pt"
            if not best_path.exists():
                raise RuntimeError(
                    f"DinoKPSEG training completed but best checkpoint was not found:\n{best_path}\n\n"
                    f"Log: {log_path}\n\n{self._tail_log_text(log_path)}"
                )

            post_training_report = None
            if bool(auto_report_enabled):
                post_training_report = self._run_post_training_report(
                    data_path=data_path,
                    data_format=str(data_format or "auto"),
                    best_path=best_path,
                    output_dir=output_dir,
                    requested_split=str(auto_report_split or "test"),
                    fallback_to_val=bool(auto_report_fallback_to_val),
                    thresholds_text=str(auto_report_thresholds or "4,8,16"),
                    include_per_keypoint=bool(auto_report_per_keypoint),
                    paper_report=bool(auto_report_paper),
                )

            return {
                "best": str(best_path),
                "output_dir": str(output_dir),
                "log_path": str(log_path),
                "post_training_report": post_training_report,
            }

        self._training_running = True
        self._active_run_dir = output_dir
        self._window.statusBar().showMessage(
            self._window.tr("DinoKPSEG training started in the background...")
        )
        self._show_start_notification(run_dir=output_dir)
        self.training_started.emit(
            {
                "task": "dino_kpseg",
                "model": str(model_name),
                "run_dir": str(output_dir),
                "total_steps": int(epochs),
                "step_unit": "epoch",
            }
        )

        worker = FlexibleWorker(train_task)
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        self._active_jobs.append((thread, worker))
        self._job_bridges[id(thread)] = bridge

        def on_finished(outcome: Any) -> None:
            self._handle_finished(outcome, thread, worker, data_config_path)
            resolved_out_dir = None
            post_training_report = None
            if isinstance(outcome, dict):
                resolved_out_dir = outcome.get("output_dir")
                post_training_report = outcome.get("post_training_report")
            self.training_finished.emit(
                {
                    "task": "dino_kpseg",
                    "model": str(model_name),
                    "run_dir": str(resolved_out_dir or output_dir),
                    "ok": not isinstance(outcome, Exception),
                    "post_training_report": post_training_report,
                }
            )

        bridge.connect(worker.finished_signal, on_finished, arity=1)
        worker.finished_signal.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run, QtCore.Qt.QueuedConnection)
        from annolid.gui.qt_threads import safe_single_shot

        safe_single_shot(thread, 0, thread.start)
        return True

    def _resolve_output_dir(
        self,
        *,
        out_dir: Optional[str],
        model_name: str,
        data_config_path: str,
    ) -> Path:
        base = Path(out_dir).expanduser().resolve() if out_dir else shared_runs_root()
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        dataset_name = self._infer_run_name(data_config_path)
        run_name = f"{dataset_name}_{ts}" if dataset_name else ts
        try:
            return allocate_run_dir(
                task="dino_kpseg",
                model="train",
                runs_root=base,
                run_name=run_name,
            )
        except Exception:
            # Defer failures to the training task (which will surface a clearer message).
            return new_run_dir(
                task="dino_kpseg",
                model="train",
                runs_root=base,
                run_name=run_name,
            )

    @staticmethod
    def _infer_run_name(data_config_path: str) -> Optional[str]:
        try:
            stem = Path(str(data_config_path)).expanduser().stem
        except Exception:
            return None
        if not stem:
            return None
        marker = "_resolved_"
        if marker in stem:
            stem = stem.split(marker, 1)[0]
        return stem or None

    @staticmethod
    def _parse_layers(value: str) -> Tuple[int, ...]:
        raw = str(value or "").strip()
        if not raw:
            return (-1,)
        items = []
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            items.append(int(token))
        return tuple(items) if items else (-1,)

    def _preflight_ok(
        self,
        *,
        data_config_path: str,
        data_format: str = "auto",
        augment: bool,
        device: Optional[str],
        epochs: int,
    ) -> bool:
        cfg_path = Path(data_config_path).expanduser()
        try:
            data_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except Exception:
            data_cfg = {}

        if not isinstance(data_cfg, dict) or not data_cfg:
            QtWidgets.QMessageBox.warning(
                self._window,
                "Invalid Dataset",
                f"Could not read dataset YAML:\n{cfg_path}",
            )
            return False

        data_format_norm = self._normalize_data_format(
            data_cfg, data_format=data_format
        )

        if data_format_norm in {"yolo", "labelme"} and not data_cfg.get("kpt_shape"):
            QtWidgets.QMessageBox.warning(
                self._window,
                "Pose Dataset Required",
                "DinoKPSEG training requires a pose dataset YAML with 'kpt_shape'.",
            )
            return False

        if data_format_norm == "labelme":
            if not data_cfg.get("keypoint_names") and not data_cfg.get("kpt_names"):
                QtWidgets.QMessageBox.warning(
                    self._window,
                    "Keypoint Names Required",
                    "LabelMe DinoKPSEG training requires 'keypoint_names' (or 'kpt_names') in the YAML spec.",
                )
                return False

        warnings: List[str] = []
        train_count = self._count_items(
            data_cfg.get("train"), data_format=data_format_norm
        )
        val_count = self._count_items(data_cfg.get("val"), data_format=data_format_norm)

        if train_count and train_count < 50:
            warnings.append(
                f"Training set is very small ({train_count} images). Consider labeling more frames for better accuracy."
            )
        if val_count and val_count < 10:
            warnings.append(
                f"Validation set is very small ({val_count} images). Metrics may be unstable/noisy."
            )

        if (
            bool(augment)
            and data_format_norm in {"yolo", "labelme"}
            and data_cfg.get("kpt_shape")
            and not data_cfg.get("flip_idx")
        ):
            warnings.append(
                "Augmentations are enabled but the pose dataset has no 'flip_idx' in the YAML; horizontal flip may be incorrect."
            )

        if int(epochs) >= 200 and train_count and train_count < 200:
            warnings.append(
                f"Epochs ({int(epochs)}) is high relative to a small dataset ({train_count} images); you may overfit."
            )

        device_str = str(device or "").strip().lower()
        if not device_str:
            warnings.append(
                "Device is set to Auto. If training is slow, explicitly select 'mps' (Apple Silicon) or CUDA GPU."
            )
        elif device_str == "cpu":
            warnings.append(
                "Training on CPU is usually much slower. If available, prefer 'mps' (Apple Silicon) or CUDA GPU."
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
            "DinoKPSEG Training Preflight",
            message,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        return reply == QtWidgets.QMessageBox.Yes

    def _count_items(self, entry: Any, *, data_format: str) -> int:
        if not entry:
            return 0

        if isinstance(entry, (list, tuple)):
            return sum(
                self._count_items(item, data_format=data_format) for item in entry
            )

        path_str = str(entry).strip()
        if not path_str or path_str.startswith(("http://", "https://")):
            return 0
        if any(ch in path_str for ch in ("*", "?", "[")):
            return 0

        p = Path(path_str).expanduser()
        try:
            if p.is_dir():
                if str(data_format).lower() == "labelme":
                    return sum(1 for f in p.rglob("*") if f.suffix.lower() == ".json")
                exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
                return sum(1 for f in p.rglob("*") if f.suffix.lower() in exts)
            if p.is_file():
                if p.suffix.lower() in {".txt", ".list"}:
                    count = 0
                    for line in p.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        candidate = Path(line)
                        if not candidate.is_absolute():
                            candidate = p.parent / candidate
                        if candidate.exists():
                            count += 1
                    return count
                if (
                    p.suffix.lower() == ".jsonl"
                    and str(data_format).lower() == "labelme"
                ):
                    return sum(
                        1
                        for line in p.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    )
                if p.suffix.lower() == ".json" and str(data_format).lower() == "coco":
                    try:
                        payload = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                    except Exception:
                        return 0
                    if not isinstance(payload, dict):
                        return 0
                    images = payload.get("images")
                    if not isinstance(images, list):
                        return 0
                    return sum(1 for rec in images if isinstance(rec, dict))
        except OSError:
            return 0
        return 0

    @staticmethod
    def _normalize_data_format(data_cfg: Dict[str, Any], *, data_format: str) -> str:
        return normalize_dino_kpseg_data_format(
            data_cfg,
            data_format=data_format,
        )

    def _set_active_process(self, proc: subprocess.Popen) -> None:
        with self._process_lock:
            self._active_process = proc

    def _clear_active_process(self, proc: subprocess.Popen) -> None:
        with self._process_lock:
            if self._active_process is proc:
                self._active_process = None

    def _terminate_active_process(self) -> None:
        with self._process_lock:
            proc = self._active_process
        if proc is None:
            return
        try:
            self._terminate_process(proc)
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            logger.debug("Failed terminating active DINO kpseg process: %s", exc)

    def _terminate_process(self, proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return

        system = platform.system().lower()
        try:
            if system == "windows":
                try:
                    proc.send_signal(getattr(signal, "CTRL_BREAK_EVENT"))
                    proc.wait(timeout=2.0)
                    return
                except (AttributeError, OSError, subprocess.SubprocessError) as exc:
                    logger.debug(
                        "CTRL_BREAK_EVENT termination fallback for DINO kpseg process: %s",
                        exc,
                    )
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                    return
                except (OSError, subprocess.SubprocessError) as exc:
                    logger.debug(
                        "Graceful terminate fallback for DINO kpseg process: %s", exc
                    )
                proc.kill()
                proc.wait(timeout=2.0)
                return

            # POSIX: terminate process group if possible.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                try:
                    proc.terminate()
                except OSError as exc:
                    logger.debug(
                        "Failed terminating DINO kpseg process %s: %s",
                        getattr(proc, "pid", None),
                        exc,
                    )
            try:
                proc.wait(timeout=3.0)
                return
            except (OSError, subprocess.SubprocessError) as exc:
                logger.debug("DINO kpseg process did not exit after SIGTERM: %s", exc)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError as exc:
                    logger.debug(
                        "Failed killing DINO kpseg process %s: %s",
                        getattr(proc, "pid", None),
                        exc,
                    )
            try:
                proc.wait(timeout=2.0)
            except (OSError, subprocess.SubprocessError) as exc:
                logger.debug(
                    "Timed out waiting for DINO kpseg process after SIGKILL: %s", exc
                )
        finally:
            self._clear_active_process(proc)

    def _handle_finished(
        self,
        outcome: Any,
        thread: QtCore.QThread,
        worker: FlexibleWorker,
        temp_config: str,
    ) -> None:
        del worker
        self._training_running = False
        self._active_run_dir = None
        self._active_jobs = [job for job in self._active_jobs if job[0] is not thread]
        self._job_bridges.pop(id(thread), None)

        self._close_start_notification()
        self._release_temp_config(temp_config)

        if isinstance(outcome, Exception):
            if isinstance(outcome, _TrainingCancelled):
                logger.info("DinoKPSEG training cancelled: %s", outcome)
                QtWidgets.QMessageBox.information(
                    self._window,
                    "Training Cancelled",
                    str(outcome),
                )
                self._window.statusBar().showMessage(
                    self._window.tr("DinoKPSEG training cancelled.")
                )
                return
            logger.error("DinoKPSEG training failed: %s", outcome, exc_info=True)
            QtWidgets.QMessageBox.critical(
                self._window,
                "Training Error",
                f"An error occurred during DinoKPSEG training:\n{outcome}",
            )
            self._window.statusBar().showMessage(
                self._window.tr("DinoKPSEG training failed. Check logs for details.")
            )
            return

        details = ""
        if isinstance(outcome, dict):
            best = outcome.get("best")
            out_dir = outcome.get("output_dir")
            log_path = outcome.get("log_path")
            if best:
                try:
                    best_path = Path(str(best)).expanduser().resolve()
                    if best_path.exists():
                        self._window.settings.setValue(
                            "ai/dino_kpseg_last_best", str(best_path)
                        )
                        self._window.settings.sync()
                except (
                    AttributeError,
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as exc:
                    logger.debug(
                        "Failed saving ai/dino_kpseg_last_best setting: %s", exc
                    )
            if out_dir:
                details += f"\nResults are saved to:\n{out_dir}"
            if best:
                details += f"\n\nBest checkpoint:\n{best}"
            if log_path:
                details += f"\n\nTraining log:\n{log_path}"
            post_report = outcome.get("post_training_report")
            if isinstance(post_report, dict):
                if bool(post_report.get("ok")):
                    details += "\n\nAuto test report: completed."
                    if post_report.get("used_split"):
                        details += f"\nSplit used: {post_report.get('used_split')}"
                    if post_report.get("summary_json"):
                        details += f"\nSummary JSON:\n{post_report.get('summary_json')}"
                    artifacts = post_report.get("paper_artifacts")
                    if isinstance(artifacts, dict) and artifacts:
                        details += "\nPaper artifacts:"
                        for _, path_value in artifacts.items():
                            details += f"\n- {path_value}"
                else:
                    details += "\n\nAuto test report: failed."
                    if post_report.get("error"):
                        details += f"\nReason: {post_report.get('error')}"

        best_path_obj: Optional[Path] = None
        out_dir_str: Optional[str] = None
        if isinstance(outcome, dict):
            best = outcome.get("best")
            out_dir = outcome.get("output_dir")
            out_dir_str = str(out_dir) if out_dir else None
            if best:
                candidate = Path(str(best)).expanduser()
                if candidate.is_file():
                    best_path_obj = candidate.resolve()

        self._window.statusBar().showMessage(
            self._window.tr("DinoKPSEG training completed.")
        )

        if best_path_obj is None and not out_dir_str:
            QtWidgets.QMessageBox.information(
                self._window,
                "Training Completed",
                "DinoKPSEG training completed successfully!" + details,
            )
            return

        box = QtWidgets.QMessageBox(self._window)
        box.setIcon(QtWidgets.QMessageBox.Information)
        box.setWindowTitle("Training Completed")
        box.setText("DinoKPSEG training completed successfully!")
        box.setInformativeText(details.lstrip("\n"))

        infer_btn = (
            box.addButton("Run Inference...", QtWidgets.QMessageBox.ActionRole)
            if best_path_obj is not None
            and hasattr(self._window, "open_inference_wizard")
            else None
        )
        folder_btn = (
            box.addButton("Open Run Folder", QtWidgets.QMessageBox.ActionRole)
            if out_dir_str
            else None
        )
        box.addButton(QtWidgets.QMessageBox.Ok)
        box.exec_()

        clicked = box.clickedButton()
        if infer_btn is not None and clicked == infer_btn and best_path_obj is not None:
            try:
                self._window.open_inference_wizard(model_path=str(best_path_obj))
            except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                logger.debug(
                    "Could not launch InferenceWizard for DinoKPSEG checkpoint: %s",
                    exc,
                )
        elif folder_btn is not None and clicked == folder_btn and out_dir_str:
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(Path(out_dir_str).resolve()))
            )

    @staticmethod
    def _parse_pck_thresholds(text: str) -> Tuple[float, ...]:
        raw = str(text or "").strip()
        if not raw:
            return (4.0, 8.0, 16.0)
        out: List[float] = []
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                value = float(token)
            except Exception:
                continue
            if value > 0:
                out.append(float(value))
        if not out:
            return (4.0, 8.0, 16.0)
        return tuple(out)

    def _run_post_training_report(
        self,
        *,
        data_path: Path,
        data_format: str,
        best_path: Path,
        output_dir: Path,
        requested_split: str,
        fallback_to_val: bool,
        thresholds_text: str,
        include_per_keypoint: bool,
        paper_report: bool,
    ) -> Dict[str, Any]:
        from annolid.segmentation.dino_kpseg.eval import (
            build_paper_report,
            evaluate,
            write_paper_report_files,
        )

        split_raw = str(requested_split or "test").strip().lower()
        split = split_raw if split_raw in {"train", "val", "test"} else "test"
        splits_to_try: List[str] = [split]
        if split == "test" and bool(fallback_to_val):
            splits_to_try.append("val")

        thresholds = self._parse_pck_thresholds(thresholds_text)
        errors: List[str] = []
        summary: Optional[Dict[str, Any]] = None
        used_split: Optional[str] = None
        for candidate in splits_to_try:
            try:
                summary = evaluate(
                    data_yaml=data_path,
                    data_format=str(data_format or "auto"),
                    weights=best_path,
                    split=str(candidate),
                    thresholds_px=thresholds,
                    device=None,
                    max_images=None,
                    include_per_keypoint=bool(include_per_keypoint),
                )
                used_split = str(candidate)
                break
            except Exception as exc:
                errors.append(f"{candidate}: {type(exc).__name__}: {exc}")

        if summary is None or used_split is None:
            return {
                "ok": False,
                "requested_split": split,
                "attempted_splits": splits_to_try,
                "error": "; ".join(errors) if errors else "Unknown evaluation error.",
            }

        report_dir = output_dir / "reports" / "eval" / used_split
        report_dir.mkdir(parents=True, exist_ok=True)
        summary_path = report_dir / f"{used_split}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        out: Dict[str, Any] = {
            "ok": True,
            "requested_split": split,
            "used_split": used_split,
            "summary_json": str(summary_path),
        }
        if errors:
            out["warnings"] = list(errors)

        if not bool(paper_report):
            return out

        try:
            dataset_name = self._infer_run_name(str(data_path)) or data_path.stem
            model_name = best_path.stem
            report_payload = build_paper_report(
                summary=summary,
                dataset_name=str(dataset_name),
                model_name=str(model_name),
                split=str(used_split),
            )
            artifacts = write_paper_report_files(
                report=report_payload,
                report_dir=report_dir,
                base_name=f"{used_split}_paper_metrics",
            )
            out["paper_artifacts"] = artifacts
        except Exception as exc:
            out["warnings"] = list(out.get("warnings", []))
            out["warnings"].append(f"paper_report: {type(exc).__name__}: {exc}")
        return out

    def _show_start_notification(self, *, run_dir: Optional[Path] = None) -> None:
        super()._show_start_notification(backend_label="DinoKPSEG", run_dir=run_dir)
