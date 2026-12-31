"""Legacy SamPredictor and exemplar-based similar-object detection mixin for Canvas."""

from __future__ import annotations

import os
import threading

import cv2
import numpy as np
from qtpy import QtWidgets

from annolid.detector.base import load_image_pil_rgb
from annolid.detector.text_prompt import collect_detector_candidates
from annolid.utils.cancellation import InferenceCancelledError
from annolid.utils.logger import logger
from annolid.utils.prompts import DetectionBoxCandidate
from annolid.utils.qt2cv import convert_qt_image_to_rgb_cv_image

__all__ = ["CanvasSamAndSimilarityMixin"]


class CanvasSamAndSimilarityMixin:
    """Interactive SAM predictor point/box prompts and CountGD/DINO exemplar matching."""

    def predictAiRectangle(
        self,
        prompt,
        rectangle_shapes=None,
        is_polygon_output=True,
        use_countgd=False,
        *,
        box_threshold=None,
        iou_threshold=0.50,
        output_mode=None,
        replace_existing=False,
        use_group_id=False,
    ) -> int:
        """
        Predict bounding boxes and then polygons, masks, or boxes from a text prompt.

        Returns the number of shapes finalized onto the canvas synchronously.
        """
        if self.pixmap is None or self.pixmap.isNull():
            logger.warning("Pixmap is not set yet")
            return 0

        if self._inflight_prompt_workers:
            self.cancel_async_text_prompt(wait_ms=2000, reason="sync_override")

        qt_image = self.pixmap.toImage()
        image_data = convert_qt_image_to_rgb_cv_image(qt_image)
        exemplar_boxes = (
            self._extract_exemplar_boxes(rectangle_shapes)
            if rectangle_shapes is not None
            else None
        )
        polygon_epsilon = self._prompt_polygon_epsilon()

        result = self.compute_text_prompt_shapes(
            image_data,
            prompt,
            exemplar_boxes=exemplar_boxes,
            is_polygon_output=is_polygon_output,
            use_countgd=use_countgd,
            box_threshold=box_threshold,
            iou_threshold=iou_threshold,
            output_mode=output_mode,
            use_group_id=use_group_id,
            polygon_epsilon=polygon_epsilon,
            resolve_conflicts=True,
        )
        return self._apply_text_prompt_result(
            result,
            replace_existing=replace_existing,
        )

    def loadSamPredictor(
        self,
    ):
        """
                The code requires Python version 3.8 or higher, along with PyTorch version 1.7 or higher,
                as well as TorchVision version 0.8 or higher. To install these dependencies,
                kindly refer to the instructions provided here. It's strongly recommended to install both PyTorch and TorchVision with CUDA support.
        To install Segment Anything, run the following command in your terminal:
        pip install git+https://github.com/facebookresearch/segment-anything.git

        """
        self._sam_last_load_error = None
        if self.pixmap.isNull():
            logger.warning("Pixmap is not set yet")
            self._sam_last_load_error = "no_pixmap"
            return
        if not self.sam_predictor:
            try:
                import torch
                from pathlib import Path
                from segment_anything import sam_model_registry, SamPredictor
                from annolid.utils.cancellation import cancellable_download_file
                from annolid.utils.devices import has_gpu, resolve_device_str
            except ImportError:
                self._sam_last_load_error = "missing_dependency"
                return
            sam_device = resolve_device_str(
                self.sam_config.get("device"),
                allow_mps=False,
                fallback_to_cpu=True,
                torch_module=torch,
            )
            if (
                not has_gpu()
                and resolve_device_str("auto", allow_mps=False, torch_module=torch)
                == "cpu"
            ):
                QtWidgets.QMessageBox.about(
                    self,
                    "GPU not available",
                    """For optimal performance, it is recommended to \
                                                use a GPU for running the Segment Anything model. \
                                                    Running the model on a CPU will result \
                                                        in significantly longer processing times.""",
                )
            here = (
                Path(os.path.abspath(__file__)).parent.parent.parent
                / "segmentation"
                / "SAM"
            )
            cachedir = str(here)
            os.makedirs(cachedir, exist_ok=True)
            weight_file = os.path.join(cachedir, self.sam_config["weights"] + ".pth")
            weight_urls = {
                "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
                "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
                "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
            }
            if not os.path.isfile(weight_file):
                weight_file = cancellable_download_file(
                    weight_urls[self.sam_config["weights"]],
                    weight_file,
                    cache_subdir="sam",
                )
            sam = sam_model_registry[self.sam_config["weights"]](checkpoint=weight_file)
            if sam_device.startswith("cuda"):
                sam.to(device=sam_device)
            self.sam_predictor = SamPredictor(sam)
            self._sam_predictor_missing_logged = False
        self.samEmbedding()

    def samEmbedding(
        self,
    ):
        image = convert_qt_image_to_rgb_cv_image(self.pixmap.toImage())
        h, w, _ = image.shape
        self.sam_image_scale = self.sam_config["maxside"] / max(h, w)
        self.sam_image_scale = min(1, self.sam_image_scale)
        image = cv2.resize(
            image,
            None,
            fx=self.sam_image_scale,
            fy=self.sam_image_scale,
            interpolation=cv2.INTER_LINEAR,
        )
        self.sam_predictor.set_image(image)
        self._sam_embedding_dirty = False
        self.update()

    def samPrompt(self, points, labels):
        if self.pixmap.isNull():
            logger.warning("Pixmap is not set yet")
            return
        if not self.sam_predictor:
            if not self._sam_predictor_missing_logged:
                logger.warning(
                    "SAM predictor is not initialized; run 'Segment Anything' to load the model."
                )
                self._sam_predictor_missing_logged = True
            return
        if not hasattr(self, "sam_image_scale") or bool(
            getattr(self, "_sam_embedding_dirty", False)
        ):
            try:
                self.samEmbedding()
            except Exception:
                logger.exception("Failed to set SAM image embedding.")
                return
        masks, scores, logits = self.sam_predictor.predict(
            point_coords=points * self.sam_image_scale,
            point_labels=labels,
            mask_input=self.sam_mask.logits[None, :, :]
            if self.sam_mask.logits is not None
            else None,
            multimask_output=False,
        )
        self.sam_mask.logits = logits[np.argmax(scores), :, :]
        mask = masks[np.argmax(scores), :, :]
        self.sam_mask.setScaleMask(self.sam_image_scale, mask)

    def _collect_countgd_candidates(
        self,
        *,
        exemplar_boxes: list[list[int]] | None = None,
        prompt: str | None = None,
        target_label: str = "object",
        confidence_threshold: float = 0.23,
        iou_threshold: float = 0.50,
        fallback_score: float = 0.45,
        source: str = "countgd",
        image_data: np.ndarray,
        stop_event: threading.Event | None = None,
    ) -> tuple[list[DetectionBoxCandidate], str | None]:
        """Thread-safe CountGD candidate collector preserving real sigmoid scores."""
        if (
            image_data is None
            or self._is_stop_requested(stop_event)
            or self._canvas_closing
        ):
            return [], None

        try:
            from annolid.detector.countgd.predict import ObjectCounter

            pil_img = load_image_pil_rgb(image_data)
            if self._countgd_counter is None:
                self._ensure_lazy_prompt_model(
                    "_countgd_counter",
                    ObjectCounter,
                    context="CountGD",
                    stop_event=stop_event,
                )
            with self._prompt_inference_lock:
                if (
                    self._is_stop_requested(stop_event)
                    or self._canvas_closing
                    or self._countgd_counter is None
                ):
                    return [], None
                boxes = list(exemplar_boxes or [])
                prompt_text = str(prompt or "").strip()
                if not prompt_text and not boxes:
                    prompt_text = "object"
                resolved_label = str(target_label or "").strip() or "object"
                candidates = collect_detector_candidates(
                    self._countgd_counter,
                    pil_img,
                    prompt_text,
                    default_label=resolved_label,
                    box_threshold=float(confidence_threshold),
                    iou_threshold=float(iou_threshold),
                    source=source,
                    exemplar_image=pil_img if boxes else None,
                    exemplar_boxes=boxes,
                    fallback_score=float(fallback_score),
                    override_label=resolved_label,
                    override_source=source,
                    stop_event=stop_event,
                )
                return candidates, None
        except InferenceCancelledError:
            return [], None
        except ImportError as exc:
            msg = (
                "CountGD requires optional ML packages (torch, torchvision, "
                f"transformers, timm). Missing dependency: {exc}"
            )
            logger.warning(msg)
            return [], msg
        except Exception as exc:
            msg = f"CountGD inference failed: {exc}"
            logger.error("Error in CountGD: %s", exc)
            return [], msg

    def _predict_similar_rectangles_from_boxes(
        self,
        exemplar_boxes: list[list[int]] | None = None,
        prompt=None,
        confidence_threshold: float = 0.23,
        *,
        image_data: np.ndarray,
        stop_event: threading.Event | None = None,
    ):
        """Thread-safe CountGD prediction accepting pre-extracted exemplar boxes and RGB array."""
        candidates, _err = self._collect_countgd_candidates(
            exemplar_boxes=exemplar_boxes,
            prompt=prompt,
            target_label=str(prompt or "object").strip() or "object",
            confidence_threshold=confidence_threshold,
            image_data=image_data,
            stop_event=stop_event,
        )
        return [[int(round(v)) for v in cand.bbox] for cand in candidates]

    def _predict_similar_rectangles(
        self,
        rectangle_shapes=None,
        prompt=None,
        confidence_threshold=0.23,
        *,
        image_data=None,
    ):
        """Predict more rectangle shapes without modifying self.shapes directly here."""
        if image_data is None:
            if not (self.pixmap and not self.pixmap.isNull()):
                return []
            qt_image = self.pixmap.toImage()
            image_data = convert_qt_image_to_rgb_cv_image(qt_image)
        exemplar_boxes = self._extract_exemplar_boxes(rectangle_shapes)
        return self._predict_similar_rectangles_from_boxes(
            exemplar_boxes=exemplar_boxes,
            prompt=prompt,
            confidence_threshold=confidence_threshold,
            image_data=image_data,
        )
