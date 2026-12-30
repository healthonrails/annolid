"""Shared TensorBoard & CSV logging base for torchvision R-CNN trainers."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from annolid.utils.tb_utils import (
    _draw_loss_curve_image,
    _sanitize_tb_image_tensor,
    _try_create_summary_writer,
    sanitize_tensorboard_tag,
)

logger = logging.getLogger(__name__)

__all__ = ["BaseRCNNTBLogger"]


class BaseRCNNTBLogger:
    """Shared TensorBoard + CSV training logger for Mask R-CNN and Keypoint R-CNN."""

    _label_prefix: str = "rcnn"
    _title_prefix: str = "R-CNN"
    _csv_fieldnames: Sequence[str] = (
        "iteration",
        "train_loss",
        "loss_classifier",
        "loss_box_reg",
        "loss_objectness",
        "loss_rpn_box_reg",
        "lr",
    )

    def __init__(self, run_dir: str | Path, writer: Any = None) -> None:
        self.run_dir = Path(run_dir).expanduser().resolve()
        self._writer = writer
        self._csv_path = self.run_dir / "training_log.csv"
        self._csv_file: Any = None
        self._csv_writer: Optional[csv.DictWriter] = None
        self._last_step_logged: Optional[int] = None

    def __enter__(self) -> "BaseRCNNTBLogger":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    @property
    def writer(self) -> Any:
        if self._writer is None:
            tb_dir = self.run_dir / "tensorboard"
            tb_dir.mkdir(parents=True, exist_ok=True)
            self._writer = _try_create_summary_writer(tb_dir)
        return self._writer

    def _ensure_csv(self) -> None:
        if self._csv_writer is not None:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._csv_file = open(self._csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(
            self._csv_file,
            fieldnames=list(self._csv_fieldnames),
            extrasaction="ignore",
        )
        self._csv_writer.writeheader()

    def close(self) -> None:
        if self._csv_file is not None:
            try:
                self._csv_file.flush()
                self._csv_file.close()
            except (OSError, ValueError):
                logger.debug(
                    "Failed flushing/closing %s metrics CSV",
                    self._title_prefix,
                    exc_info=True,
                )
            finally:
                self._csv_file = None
                self._csv_writer = None
        w = self._writer
        if w is not None:
            try:
                w.flush()
                w.close()
            except (OSError, RuntimeError, ValueError, AttributeError):
                logger.debug(
                    "Failed flushing/closing %s TensorBoard writer",
                    self._title_prefix,
                    exc_info=True,
                )
            finally:
                self._writer = None

    def log_hparams(self, hparams: Dict[str, Any]) -> None:
        """Write hyperparameters as TensorBoard markdown text."""
        w = self.writer
        if w is None:
            return
        lines = [f"**{self._title_prefix} Hyperparameters**", ""]
        for k in sorted(hparams):
            lines.append(f"- `{k}`: {hparams[k]}")
        w.add_text(f"{self._label_prefix}/hparams", "\n".join(lines), 0)
        w.flush()

    def log_iter(self, iteration: int, loss_dict: Dict[str, Any], lr: float) -> None:
        """Write per-iteration loss scalars and append a row to ``training_log.csv``."""
        w = self.writer
        total = sum(
            float(v.item() if hasattr(v, "item") else v) for v in loss_dict.values()
        )
        if w is not None:
            for k, v in loss_dict.items():
                tag = sanitize_tensorboard_tag(f"loss/{k}")
                w.add_scalar(
                    tag, float(v.item() if hasattr(v, "item") else v), iteration
                )
            w.add_scalar("loss/total", float(total), iteration)
            w.add_scalar("train/lr", float(lr), iteration)
        try:
            self._ensure_csv()
            row: Dict[str, Any] = {
                "iteration": iteration,
                "train_loss": total,
                "lr": lr,
            }
            for k, v in loss_dict.items():
                row[k] = float(v.item() if hasattr(v, "item") else v)
            assert self._csv_writer is not None
            self._csv_writer.writerow(row)
            if self._csv_file is not None:
                self._csv_file.flush()
        except (
            OSError,
            csv.Error,
            ValueError,
            TypeError,
            RuntimeError,
            AttributeError,
        ):
            logger.debug(
                "Failed writing %s iteration %s metrics to CSV",
                self._title_prefix,
                iteration,
                exc_info=True,
            )
        self._last_step_logged = iteration

    def log_eval(self, eval_results: Dict[str, float], iteration: int) -> None:
        """Write COCO AP evaluation scalars."""
        w = self.writer
        if w is None:
            return
        for k, v in eval_results.items():
            tag = sanitize_tensorboard_tag(f"metrics/{k}")
            w.add_scalar(tag, float(v), iteration)
        w.flush()

    def log_loss_curve(self, iteration: int) -> None:
        """Render and emit the training loss curve as a TensorBoard image."""
        w = self.writer
        if w is None or not self._csv_path.exists():
            return
        try:
            img = _draw_loss_curve_image(
                self._csv_path,
                title=f"{self._title_prefix} loss curve",
                step_key="iteration",
                train_key="train_loss",
                val_key="val_loss",
            )
            if img is not None:
                safe = _sanitize_tb_image_tensor(img)
                w.add_image(f"{self._label_prefix}/loss_curve", safe, iteration)
                w.flush()
        except (OSError, RuntimeError, ValueError, TypeError, ImportError):
            logger.debug(
                "Failed rendering or logging %s loss curve at iter %s",
                self._title_prefix,
                iteration,
                exc_info=True,
            )

    def finalize(self, *, ok: bool, error: Optional[str] = None) -> None:
        """Write final run status, emit final loss curve, and flush."""
        w = self.writer
        if w is None:
            return
        step = self._last_step_logged or 0
        self.log_loss_curve(step)
        w.add_text("annolid/status", "ok" if ok else "failed", step)
        if error:
            w.add_text("annolid/error", f"```\n{error}\n```", step)
        try:
            w.flush()
        except (OSError, RuntimeError, ValueError, AttributeError):
            logger.debug(
                "Failed flushing %s TensorBoard writer on finalize",
                self._title_prefix,
                exc_info=True,
            )
