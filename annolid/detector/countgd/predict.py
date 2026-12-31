"""Annolid wrapper around CountGD for open-vocabulary object counting and detection."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import logging
import os
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch

from annolid.detector.base import BaseBoxDetector, load_image_pil_rgb
from annolid.detector.countgd_runtime import (
    COUNTGD_AUTO_TILE_DENSITY_THRESHOLD,
    COUNTGD_CHECKPOINT_FILENAME,
    COUNTGD_CHECKPOINT_MD5,
    COUNTGD_CHECKPOINT_URL,
    COUNTGD_RELEASE_BASE_URL,
    DEFAULT_CONF_THRESH,
    compute_countgd_resize_size,
    filter_and_score_countgd_outputs,
    load_countgd_config,
    normalize_exemplar_boxes,
    resolve_countgd_bert_source,
    resolve_countgd_checkpoint_path,
    select_countgd_token_indices,
)
from annolid.detector.text_prompt import (
    boxes_to_candidates,
    scored_boxes_to_candidates,
)
from annolid.detector.tiling import compute_tile_windows, run_tiled_detections
from annolid.utils.bbox import normalized_xywh_to_xyxy
from annolid.utils.cancellation import (
    InferenceCancelledError,
    is_stop_requested,
    torch_cancellable_forward,
)
from annolid.utils.devices import clear_device_cache, resolve_device_str
from annolid.utils.numerics import IMAGENET_MEAN, IMAGENET_STD
from annolid.utils.prompts import (
    DetectionBoxCandidate,
    format_grounding_dino_caption,
    parse_text_prompt,
    sanitize_and_nms_box_candidates,
)

__all__ = ["DEFAULT_CONF_THRESH", "ObjectCounter"]

logger = logging.getLogger(__name__)


_load_pil_rgb = load_image_pil_rgb


def _extract_input_ids_1d(token_obj: Any) -> list[int] | None:
    """Extract 1D integer token IDs from CountGD's BatchEncoding output if present."""
    if token_obj is None:
        return None
    raw_ids = None
    if isinstance(token_obj, dict) or hasattr(token_obj, "get"):
        try:
            raw_ids = token_obj.get("input_ids")
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raw_ids = None
    if raw_ids is None:
        try:
            raw_ids = token_obj["input_ids"]
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raw_ids = None
    if raw_ids is None:
        return None
    if hasattr(raw_ids, "detach"):
        raw_ids = raw_ids.detach().cpu().tolist()
    elif hasattr(raw_ids, "tolist"):
        raw_ids = raw_ids.tolist()
    if isinstance(raw_ids, (list, tuple)) and raw_ids:
        first = raw_ids[0]
        if isinstance(first, (list, tuple)):
            return [int(v) for v in first]
        return [int(v) for v in raw_ids]
    return None


def _extract_word_ids_1d(token_obj: Any) -> list[int | None]:
    """Extract original ``word_ids`` from CountGD's BatchEncoding output if present."""
    if token_obj is None:
        return []
    try:
        first = token_obj[0]
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        first = token_obj
    raw = getattr(first, "word_ids", None)
    if callable(raw):
        try:
            raw = raw()
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raw = None
    if raw is None:
        return []
    return list(raw)


class ObjectCounter(BaseBoxDetector):
    """Count and localize objects using CountGD text prompts and optional visual exemplars."""

    device = "cpu"

    def __init__(
        self,
        model_path: str | Path | None = COUNTGD_CHECKPOINT_FILENAME,
        config_path: str | Path = "cfg_app.py",
        *,
        device: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        if is_stop_requested(stop_event):
            raise InferenceCancelledError("CountGD initialization cancelled.")

        self.model: torch.nn.Module | None = None
        self.transform: Any = None
        self.device = resolve_device_str(device)
        self.here = os.path.dirname(os.path.abspath(__file__))

        cfg_candidate = Path(config_path).expanduser()
        resolved_config_path = (
            str(cfg_candidate)
            if cfg_candidate.is_absolute() or cfg_candidate.is_file()
            else os.path.join(self.here, str(config_path))
        )

        self.annolid_git_repo = COUNTGD_RELEASE_BASE_URL
        self._REMOTE_MODEL_URL = COUNTGD_CHECKPOINT_URL
        self._MD5 = COUNTGD_CHECKPOINT_MD5

        resolved_model_path = resolve_countgd_checkpoint_path(
            model_path,
            countgd_dir=self.here,
            download_url=self._REMOTE_MODEL_URL,
            md5=self._MD5,
            stop_event=stop_event,
        )
        resolved_bert_source = resolve_countgd_bert_source(self.here)
        self.checkpoint_path = resolved_model_path
        self.bert_source = resolved_bert_source

        self.model = self._load_model(
            resolved_model_path,
            resolved_config_path,
            self.device,
            bert_dir=resolved_bert_source,
            stop_event=stop_event,
        )
        if is_stop_requested(stop_event):
            self.close()
            raise InferenceCancelledError("CountGD initialization cancelled.")
        self.transform = self._build_transforms()

    def _build_transforms(self, size: int = 800, max_size: int = 1333) -> Any:
        """Build CountGD image resize and ImageNet normalization transforms.

        Implemented directly with ``torchvision.transforms.functional`` to match
        ``datasets/transforms.py`` bit-for-bit without importing ``datasets/__init__.py``
        (which pulls in training-only COCO/addict/yapf/pycocotools dependencies).
        """
        import torch
        import torchvision.transforms.functional as tv_f

        mean = list(IMAGENET_MEAN)
        std = list(IMAGENET_STD)

        def _transform(
            image: Image.Image, target: dict[str, Any] | None = None
        ) -> tuple[torch.Tensor, dict[str, Any] | None]:
            orig_w, orig_h = image.size
            out_h, out_w = compute_countgd_resize_size(
                orig_w, orig_h, size=size, max_size=max_size
            )
            rescaled = tv_f.resize(image, [out_h, out_w])
            tensor = tv_f.normalize(tv_f.to_tensor(rescaled), mean=mean, std=std)
            if target is None:
                return tensor, None
            out_target = dict(target)
            exemplars = out_target.get("exemplars")
            if exemplars is not None and getattr(exemplars, "ndim", 0) >= 1:
                if exemplars.shape[-1] == 4 and orig_w > 0 and orig_h > 0:
                    ratio_w = float(rescaled.size[0]) / float(orig_w)
                    ratio_h = float(rescaled.size[1]) / float(orig_h)
                    scale = torch.as_tensor(
                        [ratio_w, ratio_h, ratio_w, ratio_h],
                        dtype=exemplars.dtype,
                        device=exemplars.device,
                    )
                    out_target["exemplars"] = exemplars * scale
            out_target["size"] = torch.tensor([out_h, out_w])
            return tensor, out_target

        return _transform

    def _load_config_dict(
        self,
        config_path: str,
        *,
        bert_dir: str | None = None,
    ) -> dict[str, Any]:
        """Load CountGD configuration dict without requiring ``addict`` or ``yapf``."""
        text_encoder = bert_dir or resolve_countgd_bert_source(self.here)
        try:
            from .util.slconfig import SLConfig

            cfg = SLConfig.fromfile(config_path)
            cfg.merge_from_dict({"text_encoder_type": text_encoder})
            raw_dict = cfg._cfg_dict
            cfg_dict = (
                raw_dict.to_dict() if hasattr(raw_dict, "to_dict") else dict(raw_dict)
            )
            cfg_dict.setdefault("text_encoder_type", text_encoder)
            return cfg_dict
        except ImportError:
            cfg_dict = load_countgd_config(config_path)
            cfg_dict["text_encoder_type"] = text_encoder
            return cfg_dict

    def _load_model(
        self,
        model_path: str,
        config_path: str,
        device: str,
        *,
        bert_dir: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> torch.nn.Module:
        """Load the CountGD checkpoint safely under ``safe_torch_load``."""
        if is_stop_requested(stop_event):
            raise InferenceCancelledError("CountGD model loading cancelled.")

        cfg_dict = self._load_config_dict(config_path, bert_dir=bert_dir)
        args = argparse.Namespace(**cfg_dict)
        args.inference_only = True

        from .models.registry import MODULE_BUILD_FUNCS

        if args.modelname not in MODULE_BUILD_FUNCS._module_dict:
            raise ValueError(f"Model name '{args.modelname}' not found in registry.")
        if is_stop_requested(stop_event):
            raise InferenceCancelledError("CountGD model loading cancelled.")

        build_func = MODULE_BUILD_FUNCS.get(args.modelname)
        model, _, _ = build_func(args)

        if is_stop_requested(stop_event):
            del model
            clear_device_cache()
            raise InferenceCancelledError("CountGD model loading cancelled.")

        from annolid.utils.safe_torch_load import safe_torch_load

        checkpoint_payload = safe_torch_load(model_path, map_location="cpu")
        checkpoint = (
            checkpoint_payload["model"]
            if isinstance(checkpoint_payload, dict) and "model" in checkpoint_payload
            else checkpoint_payload
        )
        if is_stop_requested(stop_event):
            del checkpoint
            del model
            clear_device_cache()
            raise InferenceCancelledError("CountGD model loading cancelled.")

        model.load_state_dict(checkpoint, strict=False)
        del checkpoint
        if is_stop_requested(stop_event):
            del model
            clear_device_cache()
            raise InferenceCancelledError("CountGD model loading cancelled.")

        model.to(device).eval()
        return model

    def close(self) -> None:
        """Release the loaded CountGD model and device memory cache."""
        self.model = None
        self.transform = None
        clear_device_cache()

    def _get_box_inputs(self, prompts: list[Any]) -> list[list[float]]:
        """Extract exemplar bounding-box coordinates from legacy 6-tuple prompt entries."""
        return [
            [float(prompt[0]), float(prompt[1]), float(prompt[3]), float(prompt[4])]
            for prompt in prompts
            if len(prompt) >= 6 and prompt[2] == 2.0 and prompt[5] == 3.0
        ]

    def _get_ind_to_filter(
        self,
        text: str,
        word_ids: list[Any],
        keywords: str,
        *,
        input_ids: Sequence[int] | None = None,
        has_exemplars: bool = False,
    ) -> list[int]:
        """Determine active token indices matching optional comma-separated ``keywords``."""
        return select_countgd_token_indices(
            text_prompt=text,
            word_ids=word_ids,
            input_ids=input_ids,
            keywords=keywords,
            has_exemplars=has_exemplars,
        )

    def _convert_boxes_to_xyxy(
        self, image: Image.Image, boxes: np.ndarray
    ) -> list[list[int]]:
        """Convert normalized ``cxcywh`` boxes to clamped integer ``[x1, y1, x2, y2]``."""
        xyxy = normalized_xywh_to_xyxy(boxes, image.height, image.width, clip=True)
        return [[int(v) for v in row] for row in xyxy.tolist()]

    def _run_single_pass(
        self,
        image_pil: Image.Image,
        text_prompt: str,
        *,
        exemplar_pil: Image.Image | None = None,
        exemplar_boxes: list[list[float]] | None = None,
        confidence_threshold: float = DEFAULT_CONF_THRESH,
        keywords: str = "",
        stop_event: threading.Event | None = None,
    ) -> tuple[list[list[int]], list[float]]:
        """Execute a single CountGD forward pass returning score-sorted ``(boxes, scores)``."""
        if (
            is_stop_requested(stop_event)
            or self.model is None
            or self.transform is None
        ):
            return [], []

        cleaned_prompt = str(text_prompt or "").strip()
        cleaned_keywords = str(keywords or "").strip()
        same_as_input = exemplar_pil is None or exemplar_pil is image_pil
        active_exemplar_pil = image_pil if same_as_input else exemplar_pil
        norm_boxes = normalize_exemplar_boxes(
            exemplar_boxes,
            active_exemplar_pil.width,
            active_exemplar_pil.height,
        )
        has_exemplars = len(norm_boxes) > 0

        if not cleaned_prompt and not has_exemplars:
            return [], []

        import torch

        if has_exemplars and same_as_input:
            exemp_tensor_in = torch.tensor(norm_boxes, dtype=torch.float32)
            input_image, transformed_target = self.transform(
                image_pil, {"exemplars": exemp_tensor_in}
            )
            input_image = input_image.unsqueeze(0).to(self.device)
            exemplars_tensor = [
                transformed_target["exemplars"].to(self.device, dtype=torch.float32)
            ]
            input_image_exemplars = None
        else:
            input_image, _ = self.transform(
                image_pil, {"exemplars": torch.empty((0, 4), dtype=torch.float32)}
            )
            input_image = input_image.unsqueeze(0).to(self.device)
            if has_exemplars and active_exemplar_pil is not None:
                exemp_tensor_in = torch.tensor(norm_boxes, dtype=torch.float32)
                exemp_img_t, transformed_target = self.transform(
                    active_exemplar_pil, {"exemplars": exemp_tensor_in}
                )
                input_image_exemplars = exemp_img_t.unsqueeze(0).to(self.device)
                exemplars_tensor = [
                    transformed_target["exemplars"].to(self.device, dtype=torch.float32)
                ]
            else:
                input_image_exemplars = None
                exemplars_tensor = [
                    torch.empty((0, 4), dtype=torch.float32, device=self.device)
                ]

        if is_stop_requested(stop_event):
            return [], []

        if not cleaned_prompt:
            caption = ""
        elif cleaned_keywords:
            caption = f"{cleaned_prompt.rstrip(' .')} ."
        else:
            caption = (
                format_grounding_dino_caption(cleaned_prompt)
                or f"{cleaned_prompt.rstrip(' .')} ."
            )

        try:
            from .util.misc import nested_tensor_from_tensor_list

            nested_samples = nested_tensor_from_tensor_list(input_image)
            if has_exemplars:
                nested_exemplars = (
                    nested_samples
                    if input_image_exemplars is None
                    else nested_tensor_from_tensor_list(input_image_exemplars)
                )
            else:
                nested_exemplars = None

            with (
                torch.inference_mode(),
                torch_cancellable_forward(self.model, stop_event),
            ):
                model_output = self.model(
                    nested_samples,
                    nested_exemplars,
                    exemplars_tensor,
                    [torch.tensor([0], device=self.device)] * len(input_image),
                    captions=[caption] * len(input_image),
                )
        except InferenceCancelledError:
            return [], []

        if is_stop_requested(stop_event) or not model_output:
            return [], []

        token_obj = model_output.get("token")
        word_ids = _extract_word_ids_1d(token_obj)
        input_ids = _extract_input_ids_1d(token_obj)
        ind_to_filter = self._get_ind_to_filter(
            cleaned_prompt,
            word_ids,
            cleaned_keywords,
            input_ids=input_ids,
            has_exemplars=has_exemplars,
        )
        if not ind_to_filter:
            return [], []

        logits_sigmoid = model_output["pred_logits"].sigmoid()[0].detach().cpu().numpy()
        pred_boxes = model_output["pred_boxes"][0].detach().cpu().numpy()
        return filter_and_score_countgd_outputs(
            logits_sigmoid,
            pred_boxes,
            image_width=image_pil.width,
            image_height=image_pil.height,
            token_indices=ind_to_filter,
            confidence_threshold=confidence_threshold,
            require_all_tokens=bool(cleaned_keywords),
        )

    def count_objects_with_scores(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        text_prompt: str = "",
        exemplar_image: Union[str, Path, Image.Image, np.ndarray, None] = None,
        exemplar_boxes: list[Any] | None = None,
        confidence_threshold: float = DEFAULT_CONF_THRESH,
        keywords: str = "",
        *,
        tile_grid: tuple[int, int] | Sequence[int] | None = None,
        tile_overlap: float = 0.15,
        auto_tile: bool = False,
        nms_iou_threshold: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> list[tuple[list[int], float]]:
        """Count objects and return score-sorted ``([x1, y1, x2, y2], score)`` pairs.

        Supports text-only prompts, multi-modal text + visual exemplars, visual-only
        exemplar counting (empty ``text_prompt`` with ``exemplar_boxes``), optional
        keyword filtering, and optional overlapping tiled inference for dense scenes.
        """
        if (
            is_stop_requested(stop_event)
            or self.model is None
            or self.transform is None
        ):
            return []

        image_pil = _load_pil_rgb(image)
        if exemplar_image is None:
            exemplar_pil = image_pil if exemplar_boxes else None
        elif exemplar_image is image:
            exemplar_pil = image_pil
        else:
            exemplar_pil = _load_pil_rgb(exemplar_image)

        norm_boxes = (
            normalize_exemplar_boxes(
                exemplar_boxes,
                (exemplar_pil or image_pil).width,
                (exemplar_pil or image_pil).height,
            )
            if exemplar_boxes
            else []
        )

        effective_tile_grid = tile_grid
        windows = compute_tile_windows(
            image_pil.width,
            image_pil.height,
            effective_tile_grid,
            overlap=tile_overlap,
        )
        if len(windows) <= 1:
            boxes, scores = self._run_single_pass(
                image_pil,
                text_prompt,
                exemplar_pil=exemplar_pil,
                exemplar_boxes=norm_boxes,
                confidence_threshold=confidence_threshold,
                keywords=keywords,
                stop_event=stop_event,
            )
            if (
                auto_tile
                and effective_tile_grid is None
                and len(boxes) >= COUNTGD_AUTO_TILE_DENSITY_THRESHOLD
                and not is_stop_requested(stop_event)
            ):
                logger.info(
                    "CountGD single pass reached %d detections; escalating to 2x2 tiled inference.",
                    len(boxes),
                )
                effective_tile_grid = (2, 2)
            else:
                if nms_iou_threshold is not None and boxes:
                    raw_cands = scored_boxes_to_candidates(
                        zip(boxes, scores), label="object", source="countgd"
                    )
                    deduped = sanitize_and_nms_box_candidates(
                        raw_cands,
                        image_shape=(image_pil.height, image_pil.width),
                        same_label_iou_threshold=float(nms_iou_threshold),
                    )
                    return [
                        ([int(round(v)) for v in cand.bbox], float(cand.score))
                        for cand in deduped
                    ]
                return list(zip(boxes, scores))

        # Tiled dense-scene inference via shared tiling runner; full-frame visual
        # exemplars stay intact across every tile crop.
        exemp_source_for_tiles = exemplar_pil or (image_pil if norm_boxes else None)

        def _detect_tile(crop_pil: Image.Image) -> list[DetectionBoxCandidate]:
            tile_boxes, tile_scores = self._run_single_pass(
                crop_pil,
                text_prompt,
                exemplar_pil=exemp_source_for_tiles,
                exemplar_boxes=norm_boxes,
                confidence_threshold=confidence_threshold,
                keywords=keywords,
                stop_event=stop_event,
            )
            return scored_boxes_to_candidates(
                zip(tile_boxes, tile_scores), label="object", source="countgd"
            )

        deduped_tiles = run_tiled_detections(
            image_pil,
            _detect_tile,
            image_width=image_pil.width,
            image_height=image_pil.height,
            tile_grid=effective_tile_grid,
            tile_overlap=tile_overlap,
            nms_iou_threshold=(
                0.50 if nms_iou_threshold is None else float(nms_iou_threshold)
            ),
            stop_event=stop_event,
        )
        return [
            ([int(round(v)) for v in cand.bbox], float(cand.score))
            for cand in deduped_tiles
        ]

    def count_objects(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        text_prompt: str = "",
        exemplar_image: Union[str, Path, Image.Image, np.ndarray, None] = None,
        exemplar_boxes: list[Any] | None = None,
        confidence_threshold: float = DEFAULT_CONF_THRESH,
        keywords: str = "",
        *,
        tile_grid: tuple[int, int] | Sequence[int] | None = None,
        tile_overlap: float = 0.15,
        auto_tile: bool = False,
        nms_iou_threshold: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> list[list[int]]:
        """Count objects and return clamped pixel bounding boxes ``[x1, y1, x2, y2]``."""
        scored = self.count_objects_with_scores(
            image,
            text_prompt,
            exemplar_image=exemplar_image,
            exemplar_boxes=exemplar_boxes,
            confidence_threshold=confidence_threshold,
            keywords=keywords,
            tile_grid=tile_grid,
            tile_overlap=tile_overlap,
            auto_tile=auto_tile,
            nms_iou_threshold=nms_iou_threshold,
            stop_event=stop_event,
        )
        return [box for box, _score in scored]

    def predict_detections(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        text_prompt: str | None = None,
        *,
        box_threshold: float | None = None,
        nms_iou_threshold: float = 0.50,
        exemplar_image: Union[str, Path, Image.Image, np.ndarray, None] = None,
        exemplar_boxes: list[Any] | None = None,
        keywords: str = "",
        tile_grid: tuple[int, int] | Sequence[int] | None = None,
        tile_overlap: float = 0.15,
        auto_tile: bool = False,
        stop_event: threading.Event | None = None,
    ) -> list[DetectionBoxCandidate]:
        """Unified :class:`DetectionBoxCandidate` adapter with real sigmoid scores & aliases."""
        if is_stop_requested(stop_event):
            return []

        thresh = DEFAULT_CONF_THRESH if box_threshold is None else float(box_threshold)
        image_pil = _load_pil_rgb(image)
        if exemplar_image is None:
            exemplar_pil = image_pil if exemplar_boxes else None
        elif exemplar_image is image:
            exemplar_pil = image_pil
        else:
            exemplar_pil = _load_pil_rgb(exemplar_image)

        norm_boxes = (
            normalize_exemplar_boxes(
                exemplar_boxes,
                (exemplar_pil or image_pil).width,
                (exemplar_pil or image_pil).height,
            )
            if exemplar_boxes
            else []
        )
        has_exemplars = len(norm_boxes) > 0
        source = "countgd_exemplar" if has_exemplars else "countgd"

        parsed_prompt = parse_text_prompt(text_prompt)
        if parsed_prompt.is_empty:
            if has_exemplars:
                phrase_pairs = [("", "object")]
            else:
                fallback = str(text_prompt or "object").strip() or "object"
                phrase_pairs = [(fallback, fallback)]
        else:
            phrase_pairs = [(p.query, p.label) for p in parsed_prompt.phrases]

        # Preserve monkeypatch compatibility when tests override ``counter.count_objects``.
        use_legacy_override = "count_objects" in self.__dict__
        raw_candidates: list[DetectionBoxCandidate] = []
        for query_text, target_label in phrase_pairs:
            if is_stop_requested(stop_event):
                return []
            if use_legacy_override:
                raw_boxes = self.count_objects(
                    image_pil,
                    query_text,
                    exemplar_image=exemplar_pil,
                    exemplar_boxes=norm_boxes if has_exemplars else exemplar_boxes,
                    confidence_threshold=thresh,
                    keywords=keywords,
                    stop_event=stop_event,
                )
                raw_candidates.extend(
                    boxes_to_candidates(
                        raw_boxes,
                        label=target_label,
                        score=1.0,
                        source=source,
                    )
                )
            else:
                scored = self.count_objects_with_scores(
                    image_pil,
                    query_text,
                    exemplar_image=exemplar_pil,
                    exemplar_boxes=norm_boxes,
                    confidence_threshold=thresh,
                    keywords=keywords,
                    tile_grid=tile_grid,
                    tile_overlap=tile_overlap,
                    auto_tile=auto_tile,
                    nms_iou_threshold=nms_iou_threshold,
                    stop_event=stop_event,
                )
                raw_candidates.extend(
                    scored_boxes_to_candidates(
                        scored,
                        label=target_label,
                        source=source,
                    )
                )

        return sanitize_and_nms_box_candidates(
            raw_candidates,
            image_shape=(image_pil.height, image_pil.width),
            same_label_iou_threshold=nms_iou_threshold,
        )

    def predict_detections_tiled(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        text_prompt: str | None = None,
        *,
        tile_grid: tuple[int, int] | Sequence[int] = (2, 2),
        tile_overlap: float = 0.15,
        box_threshold: float | None = None,
        nms_iou_threshold: float = 0.50,
        stop_event: threading.Event | None = None,
        **kwargs: Any,
    ) -> list[DetectionBoxCandidate]:
        """Run tiled CountGD inference while preserving full-frame exemplar geometry."""
        return self.predict_detections(
            image,
            text_prompt,
            box_threshold=box_threshold,
            nms_iou_threshold=nms_iou_threshold,
            tile_grid=tile_grid,
            tile_overlap=tile_overlap,
            stop_event=stop_event,
            **kwargs,
        )

    def count_summary(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        text_prompt: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run CountGD detection and return a JSON-serializable count summary."""
        return self.summarize_detections(image, text_prompt=text_prompt, **kwargs)


if __name__ == "__main__":
    input_image_path = "strawberry.jpg"
    text_prompt = "blueberries"
    exemplar_image_path = "strawberry.jpg"
    # Exemplar boxes are pixel coordinates [x1, y1, x2, y2].
    exemplar_boxes = [[40, 40, 120, 120]]

    with ObjectCounter("checkpoint_best_regular.pth", config_path="cfg_app.py") as oc:
        summary = oc.count_summary(
            input_image_path,
            text_prompt,
            exemplar_image=exemplar_image_path,
            exemplar_boxes=exemplar_boxes,
            box_threshold=0.3,
            keywords="blueberries",
        )
        logger.info("CountGD summary: %s", summary)
