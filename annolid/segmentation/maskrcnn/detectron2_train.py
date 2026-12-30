"""
Torchvision-based Mask R-CNN training for Annolid.

Uses ``torchvision.models.detection.maskrcnn_resnet50_fpn_v2`` (or
``maskrcnn_resnet50_fpn``) instead of detectron2 — no external build-from-source
dependency required.
"""

from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from annolid.segmentation.maskrcnn.coco_dataset import (
    build_train_loader,
    build_val_loader,
    load_class_names,
    load_reverse_category_id_map,
)
from annolid.segmentation.maskrcnn.model import (
    atomic_torch_save,
    build_maskrcnn_model,
    normalize_maskrcnn_arch,
)
from annolid.segmentation.maskrcnn.tb_logger import BaseRCNNTBLogger
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text
from annolid.utils.devices import resolve_device_str
from annolid.utils.runs import allocate_run_dir, shared_runs_root
from annolid.utils.tb_utils import _sanitize_tb_image_tensor

logger = logging.getLogger(__name__)


def _get_device(device: Optional[str] = None) -> str:
    """Return the best available torch device for Mask R-CNN training.

    MPS (Apple Silicon GPU) is intentionally skipped by default because
    torchvision's Mask R-CNN triggers Metal command-buffer failures on MPS for
    certain batch configurations. CUDA is used when available; otherwise CPU.
    """
    if device is not None and str(device).strip():
        return resolve_device_str(device, allow_mps=False, torch_module=torch)
    return resolve_device_str(allow_mps=False, torch_module=torch)


def _pin_memory_for_device(device: str) -> bool:
    """Only enable pin_memory on CUDA; MPS and CPU don't benefit and may warn."""
    return str(device).startswith("cuda")


def _normalize_maskrcnn_arch(model_arch: Optional[str]) -> str:
    return normalize_maskrcnn_arch(model_arch)


def _build_model(
    num_classes: int,
    weights: Optional[str] = None,
    model_arch: Optional[str] = None,
    *,
    pretrained: bool = True,
) -> torch.nn.Module:
    """Construct a Mask R-CNN model with the requested number of output classes."""
    return build_maskrcnn_model(
        num_classes=num_classes,
        weights=weights,
        model_arch=model_arch,
        finetuning=True,
        pretrained=pretrained,
    )


# ---------------------------------------------------------------------------
# TensorBoard logger
# ---------------------------------------------------------------------------


class MaskRCNNTBLogger(BaseRCNNTBLogger):
    """TensorBoard logger for Mask R-CNN training."""

    _label_prefix = "maskrcnn"
    _title_prefix = "Mask R-CNN"
    _csv_fieldnames = (
        "iteration",
        "train_loss",
        "loss_classifier",
        "loss_box_reg",
        "loss_mask",
        "loss_objectness",
        "loss_rpn_box_reg",
        "lr",
    )

    def log_sample_images(
        self, images: list, targets: list, iteration: int, max_samples: int = 4
    ) -> None:
        """Log a grid of training images with ground-truth masks and bounding boxes."""
        w = self.writer
        if w is None or not images:
            return
        try:
            import torchvision.utils as tv_utils  # type: ignore

            imgs_with_targets = []
            for i in range(min(len(images), max_samples)):
                img = images[i].cpu().clamp(0, 1)  # CHW float [0, 1]
                target = targets[i]
                img_u8 = (img * 255).byte()

                if "masks" in target and len(target["masks"]) > 0:
                    masks = target["masks"].cpu().bool()
                    img_u8 = tv_utils.draw_segmentation_masks(img_u8, masks, alpha=0.5)

                if "boxes" in target and len(target["boxes"]) > 0:
                    boxes = target["boxes"].cpu()
                    img_u8 = tv_utils.draw_bounding_boxes(
                        img_u8, boxes, width=2, colors="red"
                    )

                imgs_with_targets.append(img_u8.float() / 255.0)

            grid = tv_utils.make_grid(
                imgs_with_targets, nrow=min(len(imgs_with_targets), 4), padding=2
            )
            safe = _sanitize_tb_image_tensor(grid)
            w.add_image("maskrcnn/train_samples", safe, iteration)
            w.flush()
        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
        ):
            logger.debug(
                "Failed logging Mask R-CNN training sample images at iter %s",
                iteration,
                exc_info=True,
            )

    def log_prediction_images(
        self,
        images: list,
        predictions: list,
        iteration: int,
        max_samples: int = 4,
        score_threshold: float = 0.3,
    ) -> None:
        """Log a grid of validation images with predicted masks and bounding boxes."""
        w = self.writer
        if w is None or not images:
            return
        try:
            import torchvision.utils as tv_utils  # type: ignore

            imgs_with_preds = []
            for i in range(min(len(images), max_samples)):
                img = images[i].cpu().clamp(0, 1)
                pred = predictions[i]
                img_u8 = (img * 255).byte()

                if "masks" in pred and len(pred["masks"]) > 0:
                    masks = pred["masks"].squeeze(1).cpu() > 0.5
                    if "scores" in pred:
                        keep = pred["scores"].cpu() > float(score_threshold)
                        masks = masks[keep]
                    if len(masks) > 0:
                        img_u8 = tv_utils.draw_segmentation_masks(
                            img_u8, masks, alpha=0.5
                        )

                if "boxes" in pred and len(pred["boxes"]) > 0:
                    boxes = pred["boxes"].cpu()
                    if "scores" in pred:
                        keep = pred["scores"].cpu() > float(score_threshold)
                        boxes = boxes[keep]
                    if len(boxes) > 0:
                        img_u8 = tv_utils.draw_bounding_boxes(
                            img_u8, boxes, width=2, colors="blue"
                        )

                imgs_with_preds.append(img_u8.float() / 255.0)

            grid = tv_utils.make_grid(
                imgs_with_preds, nrow=min(len(imgs_with_preds), 4), padding=2
            )
            safe = _sanitize_tb_image_tensor(grid)
            w.add_image("maskrcnn/val_predictions", safe, iteration)
            w.flush()
        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
        ):
            logger.debug(
                "Failed logging Mask R-CNN validation prediction images at iter %s",
                iteration,
                exc_info=True,
            )


class Segmentor:
    """Train and evaluate a torchvision Mask R-CNN model.

    Drop-in replacement for the previous detectron2-based ``Segmentor``.
    No detectron2 dependency required.
    """

    def __init__(
        self,
        dataset_dir=None,
        out_put_dir=None,
        score_threshold=0.15,
        overlap_threshold=0.7,
        max_iterations=3000,
        batch_size=8,
        model_pth_path=None,
        model_config=None,
        base_lr=0.0025,
        num_workers=2,
        checkpoint_period=1000,
        roi_batch_size_per_image=128,
        sampler_train="RepeatFactorTrainingSampler",
        repeat_threshold=0.3,
        model_arch="resnet50_fpn_v2",
        *,
        device: Optional[str] = None,
        pretrained: bool = True,
        max_grad_norm: float = 10.0,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.batch_size = max(1, int(batch_size))
        self.max_iterations = max(0, int(max_iterations))
        self.checkpoint_period = max(1, int(checkpoint_period))
        self.score_threshold = float(score_threshold)
        self.overlap_threshold = float(overlap_threshold)
        self.base_lr = float(base_lr)
        self.num_workers = max(0, int(num_workers))
        self.model_arch = _normalize_maskrcnn_arch(model_arch)
        self.max_grad_norm = float(max_grad_norm)

        self.logger = logging.getLogger(__name__)

        if out_put_dir is None:
            self.out_put_dir = str(
                allocate_run_dir(
                    task="maskrcnn",
                    model="train",
                    runs_root=shared_runs_root(),
                )
            )
        else:
            self.out_put_dir = str(out_put_dir)

        os.makedirs(self.out_put_dir, exist_ok=True)

        train_ann = Path(self.dataset_dir) / "train" / "annotations.json"
        self.class_names = load_class_names(str(train_ann))
        if not self.class_names:
            raise ValueError(
                f"No categories found in training annotations: {train_ann}"
            )
        # +1 for background class
        self.num_classes = len(self.class_names) + 1

        self.logger.info(f"Classes ({len(self.class_names)}): {self.class_names}")
        self.logger.info(f"Max iterations: {self.max_iterations}")
        self.logger.info(f"Batch size: {self.batch_size}")
        self.logger.info(f"Dataset dir: {dataset_dir}")
        self.logger.info(f"Output dir: {self.out_put_dir}")

        self.device = _get_device(device)
        self.model = _build_model(
            self.num_classes,
            weights=model_pth_path,
            model_arch=self.model_arch,
            pretrained=pretrained,
        )
        self.model.to(self.device)

        self.tb_logger = MaskRCNNTBLogger(run_dir=self.out_put_dir)

    def _log_val_preview_batch(self, iteration: int) -> None:
        """Log a single validation batch preview when ``valid/annotations.json`` exists."""
        if self.tb_logger is None:
            return
        val_ann_path = Path(self.dataset_dir) / "valid" / "annotations.json"
        if not val_ann_path.is_file():
            return
        was_training = self.model.training
        try:
            val_loader = build_val_loader(
                self.dataset_dir,
                batch_size=min(4, self.batch_size),
                num_workers=0,
            )
            self.model.eval()
            with torch.inference_mode():
                for val_images, _ in val_loader:
                    val_images = [img.to(self.device) for img in val_images]
                    preds = self.model(val_images)
                    self.tb_logger.log_prediction_images(
                        val_images,
                        preds,
                        iteration,
                        score_threshold=max(0.3, self.score_threshold),
                    )
                    break
        except Exception as exc:
            self.logger.debug("Validation preview logging skipped: %s", exc)
        finally:
            if was_training:
                self.model.train()

    def train(self):
        """Run the training loop with finite-loss checks, periodic eval, and clean teardown."""
        train_loader = build_train_loader(
            self.dataset_dir,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            device=self.device,
        )
        if len(train_loader) == 0:
            raise ValueError(
                f"Training DataLoader is empty for dataset: {self.dataset_dir}"
            )

        self.model.train()

        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(
            params, lr=self.base_lr, momentum=0.9, weight_decay=0.0005
        )
        lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, self.max_iterations // 3), gamma=0.1
        )

        self.tb_logger.log_hparams(
            {
                "dataset_dir": self.dataset_dir,
                "model_arch": self.model_arch,
                "num_classes": self.num_classes,
                "class_names": self.class_names,
                "max_iterations": self.max_iterations,
                "batch_size": self.batch_size,
                "base_lr": self.base_lr,
                "num_workers": self.num_workers,
                "checkpoint_period": self.checkpoint_period,
                "device": self.device,
            }
        )

        iteration = 0
        start_time = time.time()

        try:
            while iteration < self.max_iterations:
                for images, targets in train_loader:
                    if iteration >= self.max_iterations:
                        break

                    images = [img.to(self.device) for img in images]
                    targets = [
                        {
                            k: v.to(self.device) if hasattr(v, "to") else v
                            for k, v in t.items()
                        }
                        for t in targets
                    ]

                    if iteration == 0:
                        self.tb_logger.log_sample_images(images, targets, iteration)

                    loss_dict = self.model(images, targets)
                    losses = sum(loss_dict.values())
                    loss_val = float(losses.item())
                    if not math.isfinite(loss_val):
                        raise RuntimeError(
                            f"Non-finite Mask R-CNN loss ({loss_val}) at iteration {iteration + 1}: "
                            f"{ {k: float(v.item()) for k, v in loss_dict.items()} }"
                        )

                    optimizer.zero_grad()
                    losses.backward()
                    if self.max_grad_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                    optimizer.step()

                    current_lr = optimizer.param_groups[0]["lr"]
                    lr_scheduler.step()

                    iteration += 1

                    if iteration % 50 == 0 or iteration == self.max_iterations:
                        elapsed = time.time() - start_time
                        loss_str = ", ".join(
                            f"{k}: {v.item():.4f}" for k, v in loss_dict.items()
                        )
                        self.logger.info(
                            f"iter {iteration}/{self.max_iterations} "
                            f"({elapsed:.0f}s) — {loss_str} — "
                            f"total: {loss_val:.4f}"
                        )
                        self.tb_logger.log_iter(iteration, loss_dict, current_lr)

                    if iteration % self.checkpoint_period == 0:
                        self._save_checkpoint(iteration)
                        self.tb_logger.log_loss_curve(iteration)
                        self._log_val_preview_batch(iteration)
                        try:
                            eval_results = self.evaluate_model()
                            if eval_results:
                                self.tb_logger.log_eval(eval_results, iteration)
                        except Exception as exc:
                            self.logger.info(f"Mid-training evaluation skipped: {exc}")

            self._save_checkpoint(iteration, final=True)
            self.logger.info(f"Training complete after {iteration} iterations.")

            self._log_val_preview_batch(iteration)
            try:
                eval_results = self.evaluate_model()
                if eval_results:
                    self.tb_logger.log_eval(eval_results, iteration)
            except Exception as exc:
                self.logger.info(f"Evaluation skipped: {exc}")

            self.tb_logger.finalize(ok=True)
        except Exception as exc:
            self.tb_logger.finalize(ok=False, error=str(exc))
            raise
        finally:
            self.tb_logger.close()

    def _save_checkpoint(self, iteration: int, final: bool = False) -> str:
        suffix = "final" if final else f"{iteration:07d}"
        path = Path(self.out_put_dir) / f"model_{suffix}.pth"
        class_names = list(getattr(self, "class_names", []) or [])
        num_classes = int(getattr(self, "num_classes", len(class_names) + 1))
        saved = atomic_torch_save(
            {
                "model": self.model.state_dict(),
                "iteration": iteration,
                "model_arch": self.model_arch,
                "num_classes": num_classes,
                "class_names": class_names,
            },
            path,
        )
        self.logger.info(f"Checkpoint saved: {saved}")
        return str(saved)

    def evaluate_model(self) -> Optional[Dict[str, float]]:
        """Evaluate bbox and segmentation mask AP on ``valid/annotations.json``."""
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        import pycocotools.mask as mask_util

        val_ann_path = Path(self.dataset_dir) / "valid" / "annotations.json"
        if not val_ann_path.exists():
            self.logger.info("No valid/annotations.json — skipping evaluation.")
            return None

        val_loader = build_val_loader(
            self.dataset_dir, batch_size=1, num_workers=self.num_workers
        )
        rev_cat_map = load_reverse_category_id_map(
            val_ann_path, class_names=self.class_names
        )

        was_training = self.model.training
        self.model.eval()
        coco_gt = COCO(str(val_ann_path))
        bbox_results = []
        segm_results = []

        try:
            with torch.inference_mode():
                for images, targets in val_loader:
                    images = [img.to(self.device) for img in images]
                    outputs = self.model(images)

                    for target, output in zip(targets, outputs):
                        image_id = target["image_id"]
                        if isinstance(image_id, torch.Tensor):
                            image_id = int(image_id.item())

                        boxes = output["boxes"].detach().cpu()
                        scores = output["scores"].detach().cpu()
                        labels = output["labels"].detach().cpu()
                        masks = output.get("masks")
                        masks_cpu = masks.detach().cpu() if masks is not None else None

                        for i in range(len(boxes)):
                            raw_label = int(labels[i])
                            coco_cat_id = rev_cat_map.get(raw_label, raw_label)
                            x1, y1, x2, y2 = boxes[i].tolist()
                            score_val = float(scores[i])
                            bbox_results.append(
                                {
                                    "image_id": image_id,
                                    "category_id": coco_cat_id,
                                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                                    "score": score_val,
                                }
                            )
                            if masks_cpu is not None and i < len(masks_cpu):
                                bin_mask = (masks_cpu[i, 0].numpy() > 0.5).astype(
                                    np.uint8
                                )
                                rle = mask_util.encode(
                                    np.asfortranarray(bin_mask[:, :, None])
                                )[0]
                                rle["counts"] = rle["counts"].decode("utf-8")
                                segm_results.append(
                                    {
                                        "image_id": image_id,
                                        "category_id": coco_cat_id,
                                        "segmentation": rle,
                                        "score": score_val,
                                    }
                                )

            if not bbox_results:
                self.logger.info("No detections on validation set.")
                return None

            results_file = Path(self.out_put_dir) / "coco_results.json"
            atomic_write_json(results_file, bbox_results)

            coco_dt = coco_gt.loadRes(str(results_file))
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()

            eval_results: Dict[str, float] = {
                "AP": float(coco_eval.stats[0]),
                "AP50": float(coco_eval.stats[1]),
                "AP75": float(coco_eval.stats[2]),
            }

            if segm_results:
                segm_file = Path(self.out_put_dir) / "coco_segm_results.json"
                atomic_write_json(segm_file, segm_results)
                try:
                    coco_dt_segm = coco_gt.loadRes(str(segm_file))
                    coco_eval_segm = COCOeval(coco_gt, coco_dt_segm, "segm")
                    coco_eval_segm.evaluate()
                    coco_eval_segm.accumulate()
                    coco_eval_segm.summarize()
                    eval_results["AP_segm"] = float(coco_eval_segm.stats[0])
                    eval_results["AP50_segm"] = float(coco_eval_segm.stats[1])
                    eval_results["AP75_segm"] = float(coco_eval_segm.stats[2])
                except Exception as exc:
                    self.logger.info("Segmentation AP evaluation skipped: %s", exc)

            self.logger.info(f"Evaluation results: {eval_results}")
            out_eval_file = Path(self.out_put_dir) / "evaluation_results.txt"
            atomic_write_text(out_eval_file, str(eval_results), encoding="utf-8")
            return eval_results
        finally:
            if was_training:
                self.model.train()
