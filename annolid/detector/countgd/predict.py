"""Annolid wrapper around CountGD for open-vocabulary object counting and detection."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import shutil
import threading
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch

from annolid.detector.base import BaseBoxDetector
from annolid.detector.text_prompt import boxes_to_candidates
from annolid.utils.bbox import normalized_xywh_to_xyxy
from annolid.utils.cancellation import (
    InferenceCancelledError,
    cancellable_download_file,
    is_stop_requested,
    torch_cancellable_forward,
)
from annolid.utils.devices import clear_device_cache, resolve_device_str
from annolid.utils.numerics import IMAGENET_MEAN, IMAGENET_STD
from annolid.utils.prompts import (
    DetectionBoxCandidate,
    format_grounding_dino_caption,
    sanitize_and_nms_box_candidates,
)

__all__ = ["DEFAULT_CONF_THRESH", "ObjectCounter"]

logger = logging.getLogger(__name__)

DEFAULT_CONF_THRESH = 0.23


def _load_pil_rgb(image: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
    """Convert a file path, PIL image, or RGB NumPy array to a detached RGB PIL image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as fh:
            return fh.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    raise ValueError(
        "image must be a file path (str/Path), PIL.Image.Image, or numpy.ndarray."
    )


class ObjectCounter(BaseBoxDetector):
    """Count and localize objects using CountGD text prompts and optional visual exemplars."""

    device = "cpu"

    def __init__(
        self,
        model_path: str = "checkpoint_best_regular.pth",
        config_path: str = "cfg_app.py",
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
        resolved_config_path = os.path.join(self.here, config_path)
        preferred_model_path = os.path.join(self.here, model_path)
        self.annolid_git_repo = (
            "https://github.com/healthonrails/annolid/releases/download/v1.2.0"
        )
        self._REMOTE_MODEL_URL = f"{self.annolid_git_repo}/checkpoint_best_regular.pth"
        self._MD5 = "1492bfdd161ac1de471d0aafb32b174d"
        resolved_model_path = cancellable_download_file(
            self._REMOTE_MODEL_URL,
            preferred_model_path,
            md5=self._MD5,
            stop_event=stop_event,
            cache_subdir="countgd",
        )

        self._REMOTE_BERT_MODEL_URL = f"{self.annolid_git_repo}/model.safetensors"
        self._BERT_MD5 = "cd18ceb6b110c04a8033ce01de41b0b7"
        bundled_bert_dir = os.path.join(self.here, "checkpoints/bert-base-uncased")
        self._BERT_MODEL_PATH = cancellable_download_file(
            self._REMOTE_BERT_MODEL_URL,
            os.path.join(bundled_bert_dir, "model.safetensors"),
            md5=self._BERT_MD5,
            stop_event=stop_event,
            cache_subdir="countgd/bert-base-uncased",
        )
        resolved_bert_dir = os.path.dirname(self._BERT_MODEL_PATH)
        if os.path.abspath(resolved_bert_dir) != os.path.abspath(
            bundled_bert_dir
        ) and os.path.isdir(bundled_bert_dir):
            for fname in os.listdir(bundled_bert_dir):
                src_file = os.path.join(bundled_bert_dir, fname)
                dst_file = os.path.join(resolved_bert_dir, fname)
                if os.path.isfile(src_file) and not os.path.exists(dst_file):
                    shutil.copy2(src_file, dst_file)

        self._REMOTE_GROUNDINGDINO_MODEL_URL = (
            f"{self.annolid_git_repo}/groundingdino_swinb_cogcoor.pth"
        )
        self._GROUNDINGDINO_MD5 = "611367df01ee834e3baa408f54d31f02"
        self._GROUNDINGDINO_MODEL_PATH = cancellable_download_file(
            self._REMOTE_GROUNDINGDINO_MODEL_URL,
            os.path.join(self.here, "checkpoints/groundingdino_swinb_cogcoor.pth"),
            md5=self._GROUNDINGDINO_MD5,
            stop_event=stop_event,
            cache_subdir="countgd",
        )

        self.model = self._load_model(
            resolved_model_path,
            resolved_config_path,
            self.device,
            bert_dir=resolved_bert_dir,
            stop_event=stop_event,
        )
        if is_stop_requested(stop_event):
            self.close()
            raise InferenceCancelledError("CountGD initialization cancelled.")
        self.transform = self._build_transforms()

    def _build_transforms(self, size: int = 800, max_size: int = 1333) -> Any:
        """Build CountGD image resize and ImageNet normalization transforms."""
        from .datasets import transforms as T

        normalize = T.Compose(
            [T.ToTensor(), T.Normalize(list(IMAGENET_MEAN), list(IMAGENET_STD))]
        )
        return T.Compose([T.RandomResize([size], max_size=max_size), normalize])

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

        from .util.slconfig import SLConfig

        cfg = SLConfig.fromfile(config_path)
        cfg.merge_from_dict(
            {
                "text_encoder_type": bert_dir
                or os.path.join(self.here, "checkpoints/bert-base-uncased")
            }
        )

        parser = argparse.ArgumentParser("Model Config")
        args = parser.parse_args([])

        cfg_dict = cfg._cfg_dict.to_dict()
        args_vars = vars(args)
        for k, v in cfg_dict.items():
            if k not in args_vars:
                setattr(args, k, v)
            elif args_vars[k] != v:
                logger.warning(
                    "Overriding CountGD config parameter '%s' with command-line value.",
                    k,
                )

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
        """Extract exemplar bounding-box coordinates from prompt entries."""
        return [
            [prompt[0], prompt[1], prompt[3], prompt[4]]
            for prompt in prompts
            if prompt[2] == 2.0 and prompt[5] == 3.0
        ]

    def _get_ind_to_filter(
        self, text: str, word_ids: list[Any], keywords: str
    ) -> list[int]:
        """Determine token indices matching optional comma-separated ``keywords``."""
        if not keywords:
            return list(range(len(word_ids)))

        input_words = text.split()
        keywords_list = [keyword.strip() for keyword in keywords.split(",")]

        word_inds: list[int] = []
        for keyword in keywords_list:
            try:
                start_index = 0 if not word_inds else word_inds[-1] + 1
                ind = input_words.index(keyword, start_index)
                word_inds.append(ind)
            except ValueError as exc:
                raise ValueError(
                    f"Keyword '{keyword}' not found in input text: '{text}'"
                ) from exc

        return [ind for ind, word_id in enumerate(word_ids) if word_id in word_inds]

    def _convert_boxes_to_xyxy(
        self, image: Image.Image, boxes: np.ndarray
    ) -> list[list[int]]:
        """Convert normalized ``cxcywh`` boxes to clamped integer ``[x1, y1, x2, y2]``."""
        xyxy = normalized_xywh_to_xyxy(boxes, image.height, image.width, clip=True)
        return [[int(v) for v in row] for row in xyxy.tolist()]

    def count_objects(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        text_prompt: str,
        exemplar_image: Union[str, Path, Image.Image, np.ndarray, None] = None,
        exemplar_boxes: list[Any] | None = None,
        confidence_threshold: float = DEFAULT_CONF_THRESH,
        keywords: str = "",
        *,
        stop_event: threading.Event | None = None,
    ) -> list[list[int]]:
        """Count objects and return clamped pixel bounding boxes ``[x1, y1, x2, y2]``."""
        if (
            is_stop_requested(stop_event)
            or self.model is None
            or self.transform is None
        ):
            return []

        image_pil = _load_pil_rgb(image)
        exemplar_prompts: dict[str, Any] = {"image": None, "points": []}
        if exemplar_image is not None:
            exemplar_prompts["image"] = _load_pil_rgb(exemplar_image)
            if exemplar_boxes:
                exemplar_prompts["points"] = [
                    [box[0], box[1], 2.0, box[2], box[3], 3.0] for box in exemplar_boxes
                ]

        if is_stop_requested(stop_event):
            return []

        import torch

        input_image, _ = self.transform(image_pil, {"exemplars": torch.tensor([])})
        input_image = input_image.unsqueeze(0).to(self.device)
        exemplars_boxes_tensor = self._get_box_inputs(
            exemplar_prompts.get("points", [])
        )

        input_image_exemplars = None
        exemplars_tensor: list[torch.Tensor] = []
        if exemplar_prompts.get("image") is not None:
            exemplar_image_pil = exemplar_prompts["image"]
            input_image_exemplars, exemplars_transformed = self.transform(
                exemplar_image_pil, {"exemplars": torch.tensor(exemplars_boxes_tensor)}
            )
            input_image_exemplars = input_image_exemplars.unsqueeze(0).to(self.device)
            exemplars_tensor = [exemplars_transformed["exemplars"].to(self.device)]

        if is_stop_requested(stop_event):
            return []

        cleaned_prompt = str(text_prompt or "").strip()
        if not cleaned_prompt:
            return []
        if keywords.strip():
            caption = f"{cleaned_prompt.rstrip(' .')} ."
        else:
            caption = (
                format_grounding_dino_caption(cleaned_prompt)
                or f"{cleaned_prompt.rstrip(' .')} ."
            )

        try:
            from .util.misc import nested_tensor_from_tensor_list

            with (
                torch.inference_mode(),
                torch_cancellable_forward(self.model, stop_event),
            ):
                model_output = self.model(
                    nested_tensor_from_tensor_list(input_image),
                    nested_tensor_from_tensor_list(input_image_exemplars)
                    if input_image_exemplars is not None
                    else None,
                    exemplars_tensor,
                    [torch.tensor([0]).to(self.device)] * len(input_image),
                    captions=[caption] * len(input_image),
                )
        except InferenceCancelledError:
            return []

        if is_stop_requested(stop_event):
            return []

        ind_to_filter = self._get_ind_to_filter(
            text_prompt, model_output["token"][0].word_ids, keywords
        )
        logits = model_output["pred_logits"].sigmoid()[0][:, ind_to_filter]
        boxes = model_output["pred_boxes"][0]

        if keywords.strip():
            box_mask = (logits > confidence_threshold).sum(dim=-1) == len(ind_to_filter)
        else:
            box_mask = logits.max(dim=-1).values > confidence_threshold

        filtered_boxes = boxes[box_mask, :].cpu().numpy()
        return self._convert_boxes_to_xyxy(image_pil, filtered_boxes)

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
        stop_event: threading.Event | None = None,
    ) -> list[DetectionBoxCandidate]:
        """Unified :class:`DetectionBoxCandidate` adapter matching ``GroundingDINO``."""
        prompt = str(text_prompt or "object").strip() or "object"
        thresh = DEFAULT_CONF_THRESH if box_threshold is None else float(box_threshold)
        image_pil = _load_pil_rgb(image)
        raw_boxes = self.count_objects(
            image_pil,
            prompt,
            exemplar_image=exemplar_image,
            exemplar_boxes=exemplar_boxes,
            confidence_threshold=thresh,
            keywords=keywords,
            stop_event=stop_event,
        )
        candidates = boxes_to_candidates(
            raw_boxes,
            label=prompt,
            score=1.0,
            source="countgd",
        )
        return sanitize_and_nms_box_candidates(
            candidates,
            image_shape=(image_pil.height, image_pil.width),
            same_label_iou_threshold=nms_iou_threshold,
        )


if __name__ == "__main__":
    input_image_path = "strawberry.jpg"
    text_prompt = "blueberries"
    exemplar_image_path = "strawberry.jpg"
    exemplar_boxes = [[0.1, 0.1, 0.2, 0.2]]

    with ObjectCounter("checkpoint_best_regular.pth", config_path="cfg_app.py") as oc:
        detected = oc.count_objects(
            input_image_path,
            text_prompt,
            exemplar_image=exemplar_image_path,
            exemplar_boxes=exemplar_boxes,
            confidence_threshold=0.3,
            keywords="blueberries",
        )
        logger.info("Detected Boxes: %s", detected)
