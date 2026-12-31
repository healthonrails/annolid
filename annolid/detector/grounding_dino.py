"""Open-vocabulary GroundingDINO ONNX detector for Annolid.

Implements :class:`~annolid.detector.base.BaseBoxDetector` with lazy ONNX
Runtime, tokenizer, and GUI Shape imports so importing this module remains
safe in lean installs and respects Annolid's 4-layer architecture.
"""

from __future__ import annotations

from collections import OrderedDict
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from annolid.detector.base import (
    BaseBoxDetector,
    call_with_optional_stop,
    image_hw,
    load_image_rgb_array,
    stable_sigmoid,
)
from annolid.detector.checkpoints import (
    GROUNDING_DINO_SPECIAL_TOKEN_IDS,
    bundled_bert_tokenizer_path,
    resolve_detector_checkpoint,
)
from annolid.utils.bbox import normalized_xywh_to_xyxy
from annolid.utils.cancellation import (
    InferenceCancelledError,
    is_stop_requested,
)
from annolid.utils.numerics import normalize_imagenet_chw
from annolid.utils.prompts import (
    DetectionBoxCandidate,
    format_grounding_dino_caption,
    match_predicted_phrase_to_label,
    parse_text_prompt,
    sanitize_and_nms_box_candidates,
)

__all__ = ["GroundingDINO"]

logger = logging.getLogger(__name__)

_SPECIAL_TOKEN_IDS: tuple[int, ...] = tuple(sorted(GROUNDING_DINO_SPECIAL_TOKEN_IDS))

_BASE_MODEL_CONFIG: dict[str, Any] = {
    "batch_size": 1,
    "modelname": "groundingdino",
    "position_embedding": "sine",
    "pe_temperatureH": 20,
    "pe_temperatureW": 20,
    "return_interm_indices": [1, 2, 3],
    "backbone_freeze_keywords": None,
    "enc_layers": 6,
    "dec_layers": 6,
    "pre_norm": False,
    "dim_feedforward": 2048,
    "hidden_dim": 256,
    "dropout": 0.0,
    "nheads": 8,
    "num_queries": 900,
    "query_dim": 4,
    "num_patterns": 0,
    "num_feature_levels": 4,
    "enc_n_points": 4,
    "dec_n_points": 4,
    "two_stage_type": "standard",
    "two_stage_bbox_embed_share": False,
    "two_stage_class_embed_share": False,
    "transformer_activation": "relu",
    "dec_pred_bbox_embed_share": True,
    "dn_box_noise_scale": 1.0,
    "dn_label_noise_ratio": 0.5,
    "dn_label_coef": 1.0,
    "dn_bbox_coef": 1.0,
    "embed_init_tgt": True,
    "dn_labelbook_size": 2000,
    "max_text_len": 256,
    "text_encoder_type": "bert-base-uncased",
    "use_text_enhancer": True,
    "use_fusion_layer": True,
    "use_checkpoint": True,
    "use_transformer_ckpt": True,
    "use_text_cross_attention": True,
    "text_dropout": 0.0,
    "fusion_dropout": 0.0,
    "fusion_droppath": 0.1,
    "sub_sentence_present": True,
}

_MODEL_BACKBONES: dict[str, str] = {
    "groundingdino_swinb_cogcoor": "swin_B_384_22k",
    "groundingdino_swint_ogc": "swin_T_224_1k",
}


class GroundingDINO(BaseBoxDetector):
    """Open-set object detector backed by quantized GroundingDINO ONNX weights."""

    def __init__(
        self,
        model_abs_path: str | Path | None = None,
        model_type: str = "groundingdino_swinb_cogcoor",
        *,
        stop_event: Any = None,
    ) -> None:
        if is_stop_requested(stop_event):
            raise InferenceCancelledError("GroundingDINO initialization cancelled.")

        self.remote_onnx_url = (
            "https://github.com/healthonrails/annolid/releases/download/v1.1.3/"
        )
        self.onnx_md5 = "b301409dadcd46c23271af8cf1ff364e"
        self._text_cache_max_entries = 32
        self._text_inputs_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.net: Any = None

        current_directory = Path(__file__).resolve().parent
        onnx_model_name = f"{model_type}_quant.onnx"
        resolved_model_path = resolve_detector_checkpoint(
            model_abs_path,
            default_filename=onnx_model_name,
            download_url=self.remote_onnx_url + onnx_model_name,
            cache_subdir="grounding_dino",
            local_dirs=(current_directory,),
            model_zoo_id=(
                "groundingdino_swinb_onnx"
                if model_type == "groundingdino_swinb_cogcoor"
                else None
            ),
            md5=(
                self.onnx_md5 if model_type == "groundingdino_swinb_cogcoor" else None
            ),
            stop_event=stop_event,
            detector_name="GroundingDINO",
        )
        self.checkpoint_path = resolved_model_path

        if is_stop_requested(stop_event):
            raise InferenceCancelledError("GroundingDINO initialization cancelled.")

        from annolid.inference.onnx_model import ONNXBaseModel

        self.net = ONNXBaseModel(resolved_model_path, stop_event=stop_event)
        try:
            if is_stop_requested(stop_event):
                raise InferenceCancelledError("GroundingDINO initialization cancelled.")
            self.model_configs = self._get_configs(model_type)
            self.net.max_text_len = self.model_configs["max_text_len"]
            self.net.tokenizer = self._get_tokenizer(
                self.model_configs["text_encoder_type"]
            )
            if is_stop_requested(stop_event):
                raise InferenceCancelledError("GroundingDINO initialization cancelled.")
        except BaseException:
            self.close()
            raise

        self.box_threshold = 0.3
        self.text_threshold = 0.2
        self.target_size = (1200, 800)

    def close(self) -> None:
        """Release cached text features and underlying ONNX session reference."""
        self._text_inputs_cache.clear()
        net = getattr(self, "net", None)
        close_fn = getattr(net, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except (AttributeError, OSError, RuntimeError, TypeError):
                logger.debug(
                    "Failed to close GroundingDINO ONNX session cleanly",
                    exc_info=True,
                )
        self.net = None

    def _encode_caption_cached(self, captions: str) -> dict[str, Any]:
        cached = self._text_inputs_cache.get(captions)
        if cached is not None:
            self._text_inputs_cache.move_to_end(captions)
            return cached

        tokenized_raw = self.net.tokenizer.encode(captions)
        tokenized_batch = {
            "input_ids": np.array([tokenized_raw.ids], dtype=np.int64),
            "token_type_ids": np.array([tokenized_raw.type_ids], dtype=np.int64),
            "attention_mask": np.array([tokenized_raw.attention_mask]),
        }
        text_self_attention_masks, position_ids, _ = (
            self._generate_masks_with_special_tokens_and_transfer_map(
                tokenized_batch, _SPECIAL_TOKEN_IDS
            )
        )
        max_len = int(self.net.max_text_len)
        if text_self_attention_masks.shape[1] > max_len:
            text_self_attention_masks = text_self_attention_masks[:, :max_len, :max_len]
            position_ids = position_ids[:, :max_len]
            tokenized_batch["input_ids"] = tokenized_batch["input_ids"][:, :max_len]
            tokenized_batch["attention_mask"] = tokenized_batch["attention_mask"][
                :, :max_len
            ]
            tokenized_batch["token_type_ids"] = tokenized_batch["token_type_ids"][
                :, :max_len
            ]

        entry: dict[str, Any] = {
            "input_ids": np.array(tokenized_batch["input_ids"], dtype=np.int64),
            "attention_mask": np.array(tokenized_batch["attention_mask"], dtype=bool),
            "token_type_ids": np.array(
                tokenized_batch["token_type_ids"], dtype=np.int64
            ),
            "position_ids": np.array(position_ids, dtype=np.int64),
            "text_token_mask": np.array(text_self_attention_masks, dtype=bool),
            "tokenized_1d": {
                "input_ids": np.array(tokenized_raw.ids, dtype=np.int64),
                "token_type_ids": np.array(tokenized_raw.type_ids, dtype=np.int64),
                "attention_mask": np.array(tokenized_raw.attention_mask),
            },
        }
        if len(self._text_inputs_cache) >= self._text_cache_max_entries:
            self._text_inputs_cache.popitem(last=False)
        self._text_inputs_cache[captions] = entry
        return entry

    def preprocess(
        self,
        image: Any,
        text_prompt: str | None,
    ) -> tuple[np.ndarray, dict[str, Any], str]:
        """Resize/normalize image and tokenize/cache caption inputs for ONNX inference."""
        rgb = load_image_rgb_array(image, as_uint8=False)
        resized = cv2.resize(rgb, self.target_size, interpolation=cv2.INTER_LINEAR)
        blob = np.expand_dims(normalize_imagenet_chw(resized), 0).astype(np.float32)

        captions = self._get_caption(str(text_prompt or ""))
        encoded = self._encode_caption_cached(captions)
        inputs = {
            "img": blob,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "token_type_ids": encoded["token_type_ids"],
            "position_ids": encoded["position_ids"],
            "text_token_mask": encoded["text_token_mask"],
        }
        return blob, inputs, captions

    def postprocess(
        self,
        outputs: tuple[np.ndarray, np.ndarray],
        caption: str,
        with_logits: bool = True,
        token_spans: Any = None,
        *,
        box_threshold: float | None = None,
        text_threshold: float | None = None,
    ) -> tuple[np.ndarray, list[list[Any]]]:
        """Filter model logits/boxes and decode matched phrases."""
        if token_spans is not None:
            raise NotImplementedError("Using token_spans is not implemented yet")

        logits, boxes = outputs
        logits_filt = self.sigmoid(np.squeeze(logits, 0))
        boxes_filt = np.squeeze(boxes, 0)
        active_box_threshold = (
            float(self.box_threshold) if box_threshold is None else float(box_threshold)
        )
        active_text_threshold = (
            float(self.text_threshold)
            if text_threshold is None
            else float(text_threshold)
        )

        filt_mask = logits_filt.max(axis=1) > active_box_threshold
        logits_filt = logits_filt[filt_mask]
        boxes_filt = boxes_filt[filt_mask]
        if len(logits_filt) == 0:
            return boxes_filt, []

        tokenizer = self.net.tokenizer
        cached_entry = self._text_inputs_cache.get(caption)
        if cached_entry is not None and "tokenized_1d" in cached_entry:
            tokenized = cached_entry["tokenized_1d"]
        else:
            tokenized_raw = tokenizer.encode(caption)
            tokenized = {
                "input_ids": np.array(tokenized_raw.ids, dtype=np.int64),
                "token_type_ids": np.array(tokenized_raw.type_ids, dtype=np.int64),
                "attention_mask": np.array(tokenized_raw.attention_mask),
            }

        pred_phrases: list[list[Any]] = []
        for logit in logits_filt:
            posmap = logit > active_text_threshold
            pred_phrase = self._get_phrases_from_posmap(posmap, tokenized, tokenizer)
            score = float(logit.max()) if with_logits else 1.0
            pred_phrases.append([pred_phrase, score])

        return boxes_filt, pred_phrases

    def predict_detections(
        self,
        image: Any,
        text_prompt: str | None = None,
        *,
        box_threshold: float | None = None,
        text_threshold: float | None = None,
        nms_iou_threshold: float = 0.50,
        stop_event: Any = None,
    ) -> list[DetectionBoxCandidate]:
        """Predict NMS-filtered :class:`DetectionBoxCandidate` objects with mapped labels."""
        if image is None or is_stop_requested(stop_event):
            return []
        parsed_prompt = parse_text_prompt(text_prompt)
        if parsed_prompt.is_empty and not str(text_prompt or "").strip():
            return []

        rgb_input = (
            load_image_rgb_array(image, as_uint8=False)
            if isinstance(image, (str, Path))
            else image
        )
        blob, inputs, caption = self.preprocess(rgb_input, text_prompt)
        if not caption or is_stop_requested(stop_event):
            return []

        try:
            outputs = call_with_optional_stop(
                self.net.get_onnx_inference,
                blob,
                input_data=inputs,
                extract=False,
                stop_event=stop_event,
            )
        except InferenceCancelledError:
            return []

        if is_stop_requested(stop_event):
            return []

        boxes_filt, pred_phrases = self.postprocess(
            outputs,
            caption,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
        if len(boxes_filt) == 0:
            return []

        img_h, img_w = image_hw(rgb_input)
        boxes = self._rescale_boxes(boxes_filt, img_h, img_w)
        raw_candidates: list[DetectionBoxCandidate] = []
        for box, (raw_phrase, raw_score) in zip(boxes, pred_phrases):
            mapped_label = match_predicted_phrase_to_label(
                raw_phrase,
                parsed_prompt,
                fallback_label=str(raw_phrase or "object"),
            )
            raw_candidates.append(
                DetectionBoxCandidate(
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    label=mapped_label,
                    score=float(raw_score),
                    source="grounding_dino",
                )
            )
        return sanitize_and_nms_box_candidates(
            raw_candidates,
            image_shape=(img_h, img_w),
            same_label_iou_threshold=nms_iou_threshold,
        )

    @staticmethod
    def sigmoid(x: Any) -> np.ndarray:
        """Numerically stable elementwise sigmoid."""
        return stable_sigmoid(x)

    @staticmethod
    def _rescale_boxes(
        boxes: Any, img_h: int | float, img_w: int | float
    ) -> np.ndarray:
        """Rescale normalized ``cxcywh`` boxes to clamped pixel ``xyxy`` coordinates."""
        return normalized_xywh_to_xyxy(boxes, img_h, img_w, clip=True)

    @staticmethod
    def _get_configs(model_type: str) -> dict[str, Any]:
        """Return model configuration dict for a supported GroundingDINO variant."""
        backbone = _MODEL_BACKBONES.get(model_type)
        if backbone is None:
            supported = ", ".join(sorted(_MODEL_BACKBONES))
            raise ValueError(
                f"Unsupported GroundingDINO model_type={model_type!r}; "
                f"expected one of: {supported}."
            )
        configs = dict(_BASE_MODEL_CONFIG)
        configs["backbone"] = backbone
        return configs

    @staticmethod
    def _get_caption(text_prompt: str) -> str:
        """Format prompt text as GroundingDINO period-delimited sub-phrases."""
        return format_grounding_dino_caption(text_prompt)

    @staticmethod
    def _get_tokenizer(text_encoder_type: str) -> Any:
        """Load the bundled HuggingFace ``tokenizers.Tokenizer`` JSON."""
        from tokenizers import Tokenizer

        cfg_file = bundled_bert_tokenizer_path(text_encoder_type)
        return Tokenizer.from_file(str(cfg_file))

    @staticmethod
    def _get_phrases_from_posmap(
        posmap: np.ndarray,
        tokenized: dict[str, Any],
        tokenizer: Any,
        left_idx: int = 0,
        right_idx: int = 255,
    ) -> str:
        """Decode active token positions into a phrase without mutating ``posmap``."""
        if not isinstance(posmap, np.ndarray):
            raise TypeError("posmap must be a numpy.ndarray")
        if posmap.ndim != 1:
            raise NotImplementedError("posmap must be 1-dim")

        mask = posmap.copy()
        mask[0 : left_idx + 1] = False
        mask[right_idx:] = False
        input_ids = tokenized["input_ids"]
        non_zero_idx = np.where(mask)[0]
        token_ids = [int(input_ids[i]) for i in non_zero_idx if i < len(input_ids)]
        return str(tokenizer.decode(token_ids))

    @staticmethod
    def _generate_masks_with_special_tokens_and_transfer_map(
        tokenized: dict[str, np.ndarray],
        special_tokens_list: Any,
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Build sub-sentence self-attention masks, position IDs, and category maps."""
        input_ids = np.asarray(tokenized["input_ids"])
        bs, num_token = input_ids.shape
        special_tokens_mask = np.zeros((bs, num_token), dtype=bool)
        for special_token in special_tokens_list:
            special_tokens_mask |= input_ids == special_token

        idxs = np.argwhere(special_tokens_mask)

        attention_mask = np.tile(
            np.eye(num_token, dtype=bool).reshape(1, num_token, num_token),
            (bs, 1, 1),
        )
        position_ids = np.zeros((bs, num_token), dtype=int)
        cate_to_token_mask_list: list[list[np.ndarray]] = [[] for _ in range(bs)]

        previous_row = -1
        previous_col = 0
        for row, col in idxs:
            row_i, col_i = int(row), int(col)
            if row_i != previous_row:
                previous_row = row_i
                previous_col = 0
            if col_i == 0 or col_i == num_token - 1:
                attention_mask[row_i, col_i, col_i] = True
                position_ids[row_i, col_i] = 0
            else:
                attention_mask[
                    row_i,
                    previous_col + 1 : col_i + 1,
                    previous_col + 1 : col_i + 1,
                ] = True
                position_ids[row_i, previous_col + 1 : col_i + 1] = np.arange(
                    0, col_i - previous_col
                )
                c2t_mask = np.zeros((num_token,), dtype=bool)
                c2t_mask[previous_col + 1 : col_i] = True
                cate_to_token_mask_list[row_i].append(c2t_mask)
            previous_col = col_i

        stacked_maps = [
            np.stack(row_masks, axis=0)
            if row_masks
            else np.zeros((0, num_token), dtype=bool)
            for row_masks in cate_to_token_mask_list
        ]
        return attention_mask, position_ids, stacked_maps


if __name__ == "__main__":
    from annolid.annotation.keypoints import save_labels

    model_abs_path = "groundingdino_swinb_cogcoor_quant.onnx"
    with GroundingDINO(model_abs_path) as gd:
        image_path = "bird1_000000002.png"
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to load image: {image_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width = image_rgb.shape[:2]
        shapes = gd.predict_shapes(image_rgb, text_prompt="bird")
        save_labels(
            filename=image_path.replace(".png", ".json"),
            imagePath=image_path,
            label_list=shapes,
            height=height,
            width=width,
        )
