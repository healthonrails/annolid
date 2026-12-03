from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from annolid.features import Dinov3FeatureExtractor
from annolid.segmentation.dino_kpseg.data import build_extractor, merge_feature_layers
from annolid.segmentation.dino_kpseg.cli_utils import normalize_device
from annolid.segmentation.dino_kpseg.keypoints import (
    LRStabilizeConfig,
    infer_flip_idx_from_names,
    stabilize_symmetric_keypoints_xy,
    symmetric_pairs_from_flip_idx,
)
from annolid.segmentation.dino_kpseg.model import (
    DinoKPSEGCheckpointMeta,
    checkpoint_unpack,
)
from annolid.utils.safe_torch_load import safe_torch_load


@dataclass(frozen=True)
class DinoKPSEGPrediction:
    keypoints_xy: List[Tuple[float, float]]
    keypoint_scores: List[float]
    masks_patch: Optional[np.ndarray]
    resized_hw: Tuple[int, int]
    patch_size: int


@dataclass(frozen=True)
class TemporalFusionConfig:
    """Confidence-gated coordinate temporal fusion configuration for DinoKPSEG."""

    enable: bool = False
    alpha: float = 0.25
    low_conf_threshold: float = 0.35
    max_instances: int = 256

    @classmethod
    def coerce(cls, config: Optional[object]) -> "TemporalFusionConfig":
        if config is None:
            return cls()
        if isinstance(config, cls):
            enable = bool(config.enable)
            raw_alpha = float(config.alpha)
            raw_thr = float(config.low_conf_threshold)
            raw_max = int(config.max_instances)
        elif isinstance(config, bool):
            return cls(enable=bool(config))
        elif isinstance(config, Mapping):
            enable = bool(
                config.get(
                    "enable",
                    config.get("kpseg_temporal_fusion_enable", False),
                )
            )
            raw_alpha = float(
                config.get(
                    "alpha",
                    config.get("kpseg_temporal_fusion_alpha", 0.25),
                )
            )
            raw_thr = float(
                config.get(
                    "low_conf_threshold",
                    config.get("kpseg_temporal_fusion_low_conf_threshold", 0.35),
                )
            )
            raw_max = int(
                config.get(
                    "max_instances",
                    config.get("kpseg_temporal_fusion_max_instances", 256),
                )
            )
        else:
            enable = bool(
                getattr(
                    config,
                    "enable",
                    getattr(config, "kpseg_temporal_fusion_enable", False),
                )
            )
            raw_alpha = float(
                getattr(
                    config,
                    "alpha",
                    getattr(config, "kpseg_temporal_fusion_alpha", 0.25),
                )
            )
            raw_thr = float(
                getattr(
                    config,
                    "low_conf_threshold",
                    getattr(config, "kpseg_temporal_fusion_low_conf_threshold", 0.35),
                )
            )
            raw_max = int(
                getattr(
                    config,
                    "max_instances",
                    getattr(config, "kpseg_temporal_fusion_max_instances", 256),
                )
            )

        alpha = min(0.95, max(0.0, raw_alpha if math.isfinite(raw_alpha) else 0.25))
        low_conf = min(1.0, max(0.0, raw_thr if math.isfinite(raw_thr) else 0.35))
        max_inst = max(1, int(raw_max))
        return cls(
            enable=enable,
            alpha=float(alpha),
            low_conf_threshold=float(low_conf),
            max_instances=int(max_inst),
        )


@dataclass
class _KeypointTrackState:
    keypoints_xy: List[Tuple[float, float]]
    keypoint_scores: List[float]


class _KeypointTrackStateStore:
    def __init__(self) -> None:
        self._global: Optional[_KeypointTrackState] = None
        self._by_instance: dict[int, _KeypointTrackState] = {}

    def reset(self) -> None:
        self._global = None
        self._by_instance = {}

    def get(
        self,
        *,
        instance_id: Optional[int],
    ) -> Tuple[Optional[List[Tuple[float, float]]], Optional[List[float]]]:
        if instance_id is None:
            state = self._global
        else:
            state = self._by_instance.get(int(instance_id))
        if state is None:
            return None, None
        return list(state.keypoints_xy), list(state.keypoint_scores)

    def set(
        self,
        *,
        instance_id: Optional[int],
        keypoints_xy: Sequence[Sequence[float]],
        keypoint_scores: Sequence[float],
    ) -> None:
        state = _KeypointTrackState(
            keypoints_xy=[(float(x), float(y)) for x, y in keypoints_xy],
            keypoint_scores=[float(v) for v in keypoint_scores],
        )
        if instance_id is None:
            self._global = state
        else:
            self._by_instance[int(instance_id)] = state

    def prune_to_max_instances(self, *, max_instances: int) -> None:
        cap = max(1, int(max_instances))
        if len(self._by_instance) <= cap:
            return
        overflow = len(self._by_instance) - cap
        for key in list(self._by_instance.keys())[:overflow]:
            self._by_instance.pop(key, None)


class DinoKPSEGPredictor:
    """Run keypoint mask segmentation using frozen DINOv3 features."""

    def __init__(
        self,
        weight_path: str | Path,
        *,
        device: Optional[str] = None,
        temporal_fusion: Optional[object] = None,
    ) -> None:
        weight_path = self._resolve_checkpoint_path(weight_path)
        payload = safe_torch_load(weight_path, map_location="cpu")
        head, meta = checkpoint_unpack(payload)

        self.meta: DinoKPSEGCheckpointMeta = meta
        self.keypoint_names = meta.keypoint_names

        self.flip_idx: Optional[List[int]] = None
        if isinstance(getattr(meta, "flip_idx", None), list):
            try:
                candidate = [int(v) for v in list(meta.flip_idx or [])]
            except Exception:
                candidate = None
            if candidate and len(candidate) == int(meta.num_parts):
                self.flip_idx = candidate
        if self.flip_idx is None and meta.keypoint_names:
            self.flip_idx = infer_flip_idx_from_names(
                meta.keypoint_names, kpt_count=int(meta.num_parts)
            )
        self._symmetric_pairs = (
            symmetric_pairs_from_flip_idx(self.flip_idx) if self.flip_idx else []
        )

        self._track_state = _KeypointTrackStateStore()
        self._temporal_fusion = TemporalFusionConfig()
        self._max_track_instances = 256
        if temporal_fusion is not None:
            self.set_temporal_fusion_config(temporal_fusion)

        device_norm = normalize_device(device)
        self.device = torch.device(device_norm)
        self.extractor: Dinov3FeatureExtractor = build_extractor(
            model_name=meta.model_name,
            short_side=meta.short_side,
            layers=meta.layers,
            device=str(self.device),
        )

        # head can be conv or attention; both expose `.in_dim` and return [B,K,H,W] logits.
        self.head = head.to(self.device)
        self.head.eval()

    @staticmethod
    def _sanitize_threshold(threshold: float) -> float:
        thr = float(threshold)
        if not math.isfinite(thr):
            return 0.0
        return thr

    @staticmethod
    def _normalize_instance_id(value: object, *, fallback: int) -> int:
        if value is None:
            return int(fallback)
        if isinstance(value, bool):  # bool is also int
            return int(value)
        if isinstance(value, int):
            return int(value)
        if isinstance(value, float) and math.isfinite(float(value)):
            return int(value)
        if isinstance(value, str):
            raw = value.strip()
            if raw:
                sign = 1
                if raw[0] in ("+", "-"):
                    sign = -1 if raw[0] == "-" else 1
                    raw = raw[1:]
                if raw.isdigit():
                    return int(sign * int(raw))
        return int(fallback)

    @classmethod
    def _resolve_instance_ids(
        cls,
        *,
        count: int,
        instance_ids: Optional[Sequence[object]] = None,
    ) -> List[int]:
        n = max(0, int(count))
        if n == 0:
            return []

        raw_ids = list(instance_ids) if instance_ids is not None else []
        resolved: List[int] = []
        used: set[int] = set()
        for idx in range(n):
            raw = raw_ids[idx] if idx < len(raw_ids) else None
            candidate = cls._normalize_instance_id(raw, fallback=idx)
            unique = int(candidate)
            while unique in used:
                unique += 1
            used.add(unique)
            resolved.append(int(unique))
        return resolved

    @staticmethod
    def _clip_xy_to_frame(
        x: float,
        y: float,
        *,
        frame_h: int,
        frame_w: int,
    ) -> Tuple[float, float]:
        if frame_w <= 0 or frame_h <= 0:
            return (0.0, 0.0)
        x_clip = float(min(max(float(x), 0.0), float(frame_w - 1)))
        y_clip = float(min(max(float(y), 0.0), float(frame_h - 1)))
        return (x_clip, y_clip)

    @staticmethod
    def _resized_to_original_xy(
        x_resized: float,
        y_resized: float,
        *,
        resized_h: int,
        resized_w: int,
        frame_h: int,
        frame_w: int,
    ) -> Tuple[float, float]:
        if resized_h <= 0 or resized_w <= 0:
            return (0.0, 0.0)
        x_orig = float(x_resized) * (float(frame_w) / float(resized_w))
        y_orig = float(y_resized) * (float(frame_h) / float(resized_h))
        return DinoKPSEGPredictor._clip_xy_to_frame(
            x_orig, y_orig, frame_h=frame_h, frame_w=frame_w
        )

    @staticmethod
    def _mask_to_uint8(mask: np.ndarray, *, frame_shape: Tuple[int, int]) -> np.ndarray:
        mask_arr = np.asarray(mask)
        if mask_arr.shape[:2] != tuple(frame_shape):
            raise ValueError("mask must have the same HxW as the input frame/crop")
        if mask_arr.dtype == bool:
            return mask_arr.astype(np.uint8) * 255
        if np.issubdtype(mask_arr.dtype, np.floating):
            clipped = np.clip(mask_arr, 0.0, 1.0)
            return (clipped * 255.0).astype(np.uint8)
        if mask_arr.dtype != np.uint8:
            return np.clip(mask_arr, 0, 255).astype(np.uint8)
        return mask_arr

    @staticmethod
    def _apply_mask_gate(
        probs_raw: torch.Tensor, mask_patch: torch.Tensor
    ) -> torch.Tensor:
        gated = probs_raw * mask_patch.unsqueeze(0)
        gated_mass = gated.sum(dim=(1, 2))
        fallback = gated_mass <= 1e-6
        if bool(torch.any(fallback)):
            probs = probs_raw.clone()
            probs[~fallback] = gated[~fallback]
            return probs
        return gated

    @staticmethod
    def _flip_probs_horizontal(probs_khw: torch.Tensor) -> torch.Tensor:
        if probs_khw.ndim != 3:
            raise ValueError("Expected probs in KHW format")
        return torch.flip(probs_khw, dims=[2])

    def _restore_flip_semantics(self, probs_khw: torch.Tensor) -> torch.Tensor:
        """Map horizontally flipped predictions back to canonical keypoint channels."""
        if probs_khw.ndim != 3:
            raise ValueError("Expected probs in KHW format")
        flip_idx = self.flip_idx
        if not flip_idx:
            return probs_khw
        if len(flip_idx) != int(probs_khw.shape[0]):
            return probs_khw
        index = torch.as_tensor(flip_idx, device=probs_khw.device, dtype=torch.long)
        return probs_khw.index_select(0, index)

    @staticmethod
    def _merge_tta_probs(
        probs_a: torch.Tensor,
        probs_b: torch.Tensor,
        *,
        mode: str,
    ) -> torch.Tensor:
        tta_mode = str(mode or "mean").strip().lower()
        if tta_mode == "max":
            return torch.maximum(probs_a, probs_b)
        return 0.5 * (probs_a + probs_b)

    @staticmethod
    def _soft_argmax_coords(
        probs: torch.Tensor,
        *,
        patch_size: int,
    ) -> List[Tuple[float, float]]:
        if probs.ndim != 3:
            raise ValueError("Expected probs in KHW format")
        h_p, w_p = int(probs.shape[1]), int(probs.shape[2])
        norm = probs.sum(dim=(1, 2), keepdim=False).clamp(min=1e-6)
        xs = (torch.arange(w_p, device=probs.device, dtype=probs.dtype) + 0.5) * float(
            patch_size
        )
        ys = (torch.arange(h_p, device=probs.device, dtype=probs.dtype) + 0.5) * float(
            patch_size
        )
        x_exp = (probs.sum(dim=1) * xs[None, :]).sum(dim=1) / norm
        y_exp = (probs.sum(dim=2) * ys[None, :]).sum(dim=1) / norm
        x_values = x_exp.detach().to("cpu").tolist()
        y_values = y_exp.detach().to("cpu").tolist()
        return [(float(x), float(y)) for x, y in zip(x_values, y_values)]

    @staticmethod
    def _argmax_coords(
        probs: torch.Tensor,
        *,
        patch_size: int,
        subpixel_refine: bool = True,
    ) -> List[Tuple[float, float]]:
        if probs.ndim != 3:
            raise ValueError("Expected probs in KHW format")
        k, h_p, w_p = int(probs.shape[0]), int(probs.shape[1]), int(probs.shape[2])
        flat = probs.view(k, -1)
        best_idx = torch.argmax(flat, dim=1)
        y = (best_idx // max(1, w_p)).to(dtype=probs.dtype)
        x = (best_idx % max(1, w_p)).to(dtype=probs.dtype)
        dx = torch.zeros_like(x)
        dy = torch.zeros_like(y)
        if subpixel_refine and h_p >= 3 and w_p >= 3:
            for ki in range(k):
                xc = int(x[ki].item())
                yc = int(y[ki].item())
                p = probs[ki]
                if 0 < xc < w_p - 1:
                    left = float(p[yc, xc - 1].item())
                    center = float(p[yc, xc].item())
                    right = float(p[yc, xc + 1].item())
                    if left > 0.0 and right > 0.0 and max(left, right) >= 0.01 * center:
                        denom_x = 2.0 * (2.0 * center - left - right)
                        if abs(denom_x) > 1e-6:
                            dx[ki] = max(-0.5, min(0.5, (right - left) / denom_x))
                if 0 < yc < h_p - 1:
                    top = float(p[yc - 1, xc].item())
                    center = float(p[yc, xc].item())
                    bottom = float(p[yc + 1, xc].item())
                    if top > 0.0 and bottom > 0.0 and max(top, bottom) >= 0.01 * center:
                        denom_y = 2.0 * (2.0 * center - top - bottom)
                        if abs(denom_y) > 1e-6:
                            dy[ki] = max(-0.5, min(0.5, (bottom - top) / denom_y))
        scale = float(patch_size)
        x = (x + dx + 0.5) * scale
        y = (y + dy + 0.5) * scale
        x_values = x.detach().to("cpu").tolist()
        y_values = y.detach().to("cpu").tolist()
        return [(float(x_i), float(y_i)) for x_i, y_i in zip(x_values, y_values)]

    @staticmethod
    def _resolve_checkpoint_path(weight_path: str | Path) -> Path:
        p = Path(weight_path).expanduser()
        if p.is_dir():
            candidates = [
                p / "weights" / "best.pt",
                p / "weights" / "last.pt",
                p / "best.pt",
                p / "last.pt",
            ]
            for c in candidates:
                if c.is_file():
                    return c.resolve()
            raise FileNotFoundError(f"No DinoKPSEG checkpoint found under: {p}")
        resolved = p.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"DinoKPSEG checkpoint not found: {resolved}")
        return resolved

    def reset_state(self) -> None:
        """Reset any left/right stabilization state."""
        self._track_state.reset()

    def set_temporal_fusion_config(self, config: Optional[object]) -> None:
        """Configure confidence-gated coordinate temporal fusion and instance cap."""
        coerced = TemporalFusionConfig.coerce(config)
        self._temporal_fusion = coerced
        self._max_track_instances = int(coerced.max_instances)
        self._track_state.prune_to_max_instances(
            max_instances=int(self._max_track_instances)
        )

    def _apply_temporal_coordinate_fusion(
        self,
        keypoints_xy: List[Tuple[float, float]],
        curr_scores: Sequence[float],
        prev_xy: Optional[Sequence[Tuple[float, float]]],
        prev_scores: Optional[Sequence[float]],
        *,
        frame_shape: Tuple[int, int],
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[float, float]], List[float]]:
        fusion_cfg = getattr(self, "_temporal_fusion", None)
        state_scores = [float(s) for s in curr_scores]
        if (
            fusion_cfg is None
            or not bool(fusion_cfg.enable)
            or prev_xy is None
            or len(prev_xy) != len(keypoints_xy)
            or float(fusion_cfg.alpha) <= 0.0
            or float(fusion_cfg.low_conf_threshold) <= 0.0
        ):
            return keypoints_xy, state_scores

        h0, w0 = int(frame_shape[0]), int(frame_shape[1])
        mask_u8: Optional[np.ndarray] = None
        if mask is not None:
            try:
                mask_u8 = self._mask_to_uint8(mask, frame_shape=frame_shape)
            except Exception:
                mask_u8 = None

        def _in_mask(x: float, y: float) -> bool:
            if mask_u8 is None:
                return True
            xi = int(math.floor(float(x)))
            yi = int(math.floor(float(y)))
            return (
                0 <= yi < int(mask_u8.shape[0])
                and 0 <= xi < int(mask_u8.shape[1])
                and int(mask_u8[yi, xi]) > 0
            )

        alpha = float(fusion_cfg.alpha)
        low_thr = float(fusion_cfg.low_conf_threshold)
        fused_xy = list(keypoints_xy)
        for idx, ((curr_x, curr_y), raw_score) in enumerate(
            zip(keypoints_xy, state_scores)
        ):
            score = float(raw_score) if math.isfinite(raw_score) else 0.0
            if score >= low_thr:
                continue
            prev_x, prev_y = prev_xy[idx]
            if not (
                math.isfinite(curr_x)
                and math.isfinite(curr_y)
                and math.isfinite(prev_x)
                and math.isfinite(prev_y)
            ):
                continue
            p_score = (
                float(prev_scores[idx])
                if prev_scores is not None and idx < len(prev_scores)
                else 1.0
            )
            if not math.isfinite(p_score) or p_score <= 1e-6:
                continue
            deficit = 1.0 - max(0.0, score) / low_thr
            w_prev = min(0.95, max(0.0, alpha * deficit))
            cand_x, cand_y = self._clip_xy_to_frame(
                (1.0 - w_prev) * float(curr_x) + w_prev * float(prev_x),
                (1.0 - w_prev) * float(curr_y) + w_prev * float(prev_y),
                frame_h=h0,
                frame_w=w0,
            )
            if (
                mask_u8 is not None
                and _in_mask(curr_x, curr_y)
                and not _in_mask(cand_x, cand_y)
            ):
                continue
            fused_xy[idx] = (float(cand_x), float(cand_y))
            state_scores[idx] = max(score, p_score * (1.0 - alpha))
        return fused_xy, state_scores

    @staticmethod
    def _local_peaks_2d(
        heatmap: torch.Tensor,
        *,
        topk: int,
        threshold: float,
        nms_radius: int,
    ) -> Tuple[List[Tuple[int, int]], List[float]]:
        """Return top-K local maxima (x_idx, y_idx) and their scores from a 2D heatmap."""
        if heatmap.ndim != 2:
            raise ValueError("Expected heatmap in HW format")
        if topk <= 0:
            return [], []
        thr = float(threshold)
        if not math.isfinite(thr):
            thr = 0.0
        r = max(0, int(nms_radius))
        k = 2 * r + 1
        if k <= 1:
            pooled = heatmap
        else:
            pooled = F.max_pool2d(
                heatmap[None, None, ...],
                kernel_size=int(k),
                stride=1,
                padding=int(r),
            )[0, 0]
        if thr <= 0.0:
            # Probability maps contain large zero-valued background plateaus.
            # Treating those as peaks makes top-k NMS scan and emit background
            # locations when callers intentionally use a permissive threshold.
            score_mask = heatmap > 0.0
        else:
            score_mask = heatmap >= thr
        peaks = score_mask & (heatmap >= pooled)
        ys, xs = torch.nonzero(peaks, as_tuple=True)
        if xs.numel() == 0:
            # Always return at least the global maximum, even if below threshold,
            # so downstream pipelines can continue deterministically.
            flat_idx = int(torch.argmax(heatmap).item())
            w = int(heatmap.shape[1])
            y = flat_idx // max(1, w)
            x = flat_idx % max(1, w)
            return [(int(x), int(y))], [float(heatmap[int(y), int(x)].item())]

        scores = heatmap[ys, xs]
        k_eff = min(int(topk), int(scores.numel()))
        top_scores, top_idx = torch.topk(scores, k=k_eff, largest=True)
        coords = [(int(xs[i].item()), int(ys[i].item())) for i in top_idx]
        return coords, [float(v.item()) for v in top_scores]

    def _compute_probs(
        self,
        feats: torch.Tensor,
        *,
        frame_shape: Tuple[int, int],
        mask: Optional[np.ndarray] = None,
        tta_hflip: bool = False,
        tta_merge: str = "mean",
    ) -> Tuple[torch.Tensor, Tuple[int, int], int]:
        """Compute keypoint probability maps in patch-grid resolution (K, H_p, W_p)."""
        feats = self._validate_features(feats)
        _, h_p, w_p = feats.shape
        patch_size = int(self.extractor.patch_size)
        resized_h, resized_w = int(h_p) * patch_size, int(w_p) * patch_size

        x = feats.unsqueeze(0).to(self.device, dtype=torch.float32)
        logits = self.head(x)[0]  # [K, H_p, W_p]
        probs_raw = torch.sigmoid(logits)
        probs = probs_raw
        if bool(tta_hflip):
            # Test-time augmentation: run a horizontal flip pass and average.
            x_flip = torch.flip(x, dims=[3])
            logits_flip = self.head(x_flip)[0]
            probs_flip = torch.sigmoid(logits_flip)
            probs_flip = self._flip_probs_horizontal(probs_flip)
            probs_flip = self._restore_flip_semantics(probs_flip)
            probs_raw = self._merge_tta_probs(
                probs_raw,
                probs_flip,
                mode=str(tta_merge),
            )
            probs = probs_raw

        if mask is not None:
            mask_arr = self._mask_to_uint8(mask, frame_shape=frame_shape)

            mask_patch = self.extractor.quantize_mask(mask_arr).to(
                dtype=probs_raw.dtype, device=probs_raw.device
            )
            probs = self._apply_mask_gate(probs_raw, mask_patch)

        return probs, (int(resized_h), int(resized_w)), int(patch_size)

    @torch.inference_mode()
    def predict_multi_peaks_from_features(
        self,
        feats: torch.Tensor,
        *,
        frame_shape: Tuple[int, int],
        mask: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        topk: int = 5,
        nms_radius_px: float = 12.0,
        keypoint_indices: Optional[Iterable[int]] = None,
        tta_hflip: bool = False,
        tta_merge: str = "mean",
    ) -> List[List[Tuple[float, float, float]]]:
        """Return multiple peaks per keypoint channel as [(x, y, score), ...]."""
        probs, (resized_h, resized_w), patch_size = self._compute_probs(
            feats,
            frame_shape=frame_shape,
            mask=mask,
            tta_hflip=bool(tta_hflip),
            tta_merge=str(tta_merge),
        )
        thr = self._sanitize_threshold(
            float(threshold) if threshold is not None else float(self.meta.threshold)
        )
        nms_patch = max(
            0, int(round(float(nms_radius_px) / max(1.0, float(patch_size))))
        )

        if keypoint_indices is None:
            indices = list(range(int(probs.shape[0])))
        else:
            indices = [int(i) for i in keypoint_indices if i is not None]

        out: List[List[Tuple[float, float, float]]] = [
            [] for _ in range(int(probs.shape[0]))
        ]
        h0, w0 = int(frame_shape[0]), int(frame_shape[1])

        for k in indices:
            if k < 0 or k >= int(probs.shape[0]):
                continue
            coords_patch, scores = self._local_peaks_2d(
                probs[int(k)].to(dtype=torch.float32),
                topk=int(topk),
                threshold=float(thr),
                nms_radius=int(nms_patch),
            )
            peaks: List[Tuple[float, float, float]] = []
            for (x_idx, y_idx), score in zip(coords_patch, scores):
                x_res = (float(x_idx) + 0.5) * float(patch_size)
                y_res = (float(y_idx) + 0.5) * float(patch_size)
                x_orig, y_orig = self._resized_to_original_xy(
                    x_res,
                    y_res,
                    resized_h=resized_h,
                    resized_w=resized_w,
                    frame_h=h0,
                    frame_w=w0,
                )
                peaks.append((float(x_orig), float(y_orig), float(score)))
            out[int(k)] = peaks

        return out

    @torch.inference_mode()
    def predict_multi_peaks(
        self,
        frame_bgr: np.ndarray,
        *,
        mask: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        topk: int = 5,
        nms_radius_px: float = 12.0,
        keypoint_indices: Optional[Iterable[int]] = None,
        tta_hflip: bool = False,
        tta_merge: str = "mean",
    ) -> List[List[Tuple[float, float, float]]]:
        feats = self.extract_features(frame_bgr)
        return self.predict_multi_peaks_from_features(
            feats,
            frame_shape=(int(frame_bgr.shape[0]), int(frame_bgr.shape[1])),
            mask=mask,
            threshold=threshold,
            topk=topk,
            nms_radius_px=nms_radius_px,
            keypoint_indices=keypoint_indices,
            tta_hflip=bool(tta_hflip),
            tta_merge=str(tta_merge),
        )

    def extract_features(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Extract frozen DINO features (CHW) for a frame or crop."""
        feats = self.extractor.extract(
            frame_bgr, color_space="BGR", return_type="torch"
        )
        feats = merge_feature_layers(feats, mode=str(self.meta.feature_merge))
        if feats.ndim != 3:
            raise ValueError("Expected DINO features as CHW")
        return feats

    def _validate_features(self, feats: torch.Tensor) -> torch.Tensor:
        if not isinstance(feats, torch.Tensor):
            raise TypeError("features must be a torch.Tensor")
        if feats.ndim != 3:
            raise ValueError("Expected DINO features as CHW")
        if int(feats.shape[0]) != int(self.head.in_dim):
            raise RuntimeError(
                "DinoKPSEG checkpoint/backbone mismatch: "
                f"checkpoint expects {self.head.in_dim} channels but extractor produced {int(feats.shape[0])}. "
                "This often happens when training reused stale cached features from a different DINO backbone or layer set. "
                "Fix by retraining with cache disabled (--no-cache) or clearing "
                "~/.cache/annolid/dinokpseg/features, and ensure the checkpoint matches the backbone/layers/feature_merge."
            )
        return feats

    @staticmethod
    def _sanitize_offset_xy(
        offset_xy: Optional[Sequence[float]],
    ) -> Tuple[float, float]:
        if offset_xy is None or len(offset_xy) < 2:
            return (0.0, 0.0)
        ox = float(offset_xy[0])
        oy = float(offset_xy[1])
        return (
            ox if math.isfinite(ox) else 0.0,
            oy if math.isfinite(oy) else 0.0,
        )

    def _call_predict_from_features_compat(
        self, feats: torch.Tensor, **kwargs: object
    ) -> DinoKPSEGPrediction:
        try:
            return self.predict_from_features(feats, **kwargs)  # type: ignore[arg-type]
        except TypeError:
            if "offset_xy" in kwargs:
                no_offset = dict(kwargs)
                no_offset.pop("offset_xy", None)
                try:
                    return self.predict_from_features(feats, **no_offset)  # type: ignore[arg-type]
                except TypeError:
                    kwargs = no_offset
            # Backward compatibility for monkeypatched or legacy callables.
            legacy_kwargs = dict(kwargs)
            legacy_kwargs.pop("tta_hflip", None)
            legacy_kwargs.pop("tta_merge", None)
            return self.predict_from_features(feats, **legacy_kwargs)  # type: ignore[arg-type]

    def seed_instance_state(
        self,
        instance_id: int,
        *,
        keypoints_xy: Sequence[Sequence[float]],
        keypoint_scores: Optional[Sequence[float]] = None,
    ) -> None:
        """Seed per-instance stabilization state from external keypoints (e.g., manual labels)."""
        instance_id_int = int(instance_id)
        coords = [(float(x), float(y)) for x, y in keypoints_xy]
        if keypoint_scores is None:
            scores = [1.0 for _ in coords]
        else:
            scores = [float(s) for s in keypoint_scores]
        if len(scores) != len(coords):
            raise ValueError("keypoint_scores must match keypoints_xy length")
        self._track_state.set(
            instance_id=instance_id_int,
            keypoints_xy=coords,
            keypoint_scores=scores,
        )

    @torch.inference_mode()
    def predict_from_features(
        self,
        feats: torch.Tensor,
        *,
        frame_shape: Tuple[int, int],
        mask: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        return_patch_masks: bool = False,
        stabilize_lr: bool = False,
        stabilize_cfg: Optional[LRStabilizeConfig] = None,
        instance_id: Optional[int] = None,
        tta_hflip: bool = False,
        tta_merge: str = "mean",
        offset_xy: Optional[Tuple[float, float]] = None,
    ) -> DinoKPSEGPrediction:
        ox, oy = self._sanitize_offset_xy(offset_xy)
        prev_global_xy, prev_scores = self._track_state.get(instance_id=instance_id)
        prev_xy: Optional[List[Tuple[float, float]]] = None
        if prev_global_xy is not None:
            prev_xy = [(float(px) - ox, float(py) - oy) for px, py in prev_global_xy]

        probs_raw, (resized_h, resized_w), patch_size = self._compute_probs(
            feats,
            frame_shape=frame_shape,
            mask=mask,
            tta_hflip=bool(tta_hflip),
            tta_merge=str(tta_merge),
        )
        probs = probs_raw

        thr = self._sanitize_threshold(
            float(threshold) if threshold is not None else float(self.meta.threshold)
        )
        masks: Optional[np.ndarray] = None
        masks_t = None
        if return_patch_masks:
            masks_t = probs >= thr
            masks = masks_t.detach().to("cpu").numpy().astype(np.uint8, copy=False)

        # Decode by peak location to avoid global-center drift on diffuse maps.
        coords_resized = self._argmax_coords(
            probs.to(dtype=torch.float32), patch_size=patch_size
        )

        # Scores from peak probability for consistency with prior outputs.
        flat = probs.view(probs.shape[0], -1)
        scores = flat.max(dim=1).values.detach().to("cpu").tolist()

        keypoints_xy: List[Tuple[float, float]] = []
        h0, w0 = int(frame_shape[0]), int(frame_shape[1])
        for x_res, y_res in coords_resized:
            x_orig, y_orig = self._resized_to_original_xy(
                x_res,
                y_res,
                resized_h=resized_h,
                resized_w=resized_w,
                frame_h=h0,
                frame_w=w0,
            )
            keypoints_xy.append((float(x_orig), float(y_orig)))

        if stabilize_lr and self._symmetric_pairs and prev_xy is not None:
            keypoints_xy = stabilize_symmetric_keypoints_xy(
                prev_xy,
                list(keypoints_xy),
                pairs=self._symmetric_pairs,
                prev_scores=prev_scores,
                curr_scores=[float(s) for s in scores],
                cfg=stabilize_cfg,
            )

        keypoints_xy, state_scores = self._apply_temporal_coordinate_fusion(
            keypoints_xy,
            [float(s) for s in scores],
            prev_xy,
            prev_scores,
            frame_shape=(h0, w0),
            mask=mask,
        )

        global_xy = [(float(x) + ox, float(y) + oy) for x, y in keypoints_xy]
        self._track_state.set(
            instance_id=instance_id,
            keypoints_xy=global_xy,
            keypoint_scores=state_scores,
        )
        self._track_state.prune_to_max_instances(
            max_instances=int(self._max_track_instances)
        )

        return DinoKPSEGPrediction(
            keypoints_xy=keypoints_xy,
            keypoint_scores=[float(s) for s in scores],
            masks_patch=masks,
            resized_hw=(resized_h, resized_w),
            patch_size=patch_size,
        )

    @torch.inference_mode()
    def predict(
        self,
        frame_bgr: np.ndarray,
        *,
        mask: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        return_patch_masks: bool = False,
        stabilize_lr: bool = False,
        stabilize_cfg: Optional[LRStabilizeConfig] = None,
        instance_id: Optional[int] = None,
        tta_hflip: bool = False,
        tta_merge: str = "mean",
        offset_xy: Optional[Tuple[float, float]] = None,
    ) -> DinoKPSEGPrediction:
        feats = self.extract_features(frame_bgr)
        kwargs: dict[str, object] = dict(
            frame_shape=(int(frame_bgr.shape[0]), int(frame_bgr.shape[1])),
            mask=mask,
            threshold=threshold,
            return_patch_masks=return_patch_masks,
            stabilize_lr=stabilize_lr,
            stabilize_cfg=stabilize_cfg,
            instance_id=instance_id,
            tta_hflip=bool(tta_hflip),
            tta_merge=str(tta_merge),
        )
        if offset_xy is not None:
            kwargs["offset_xy"] = offset_xy
        return self._call_predict_from_features_compat(feats, **kwargs)

    def predict_instances(
        self,
        frame_bgr: np.ndarray,
        *,
        bboxes_xyxy: Sequence[Sequence[float]],
        instance_ids: Optional[Sequence[object]] = None,
        threshold: Optional[float] = None,
        return_patch_masks: bool = False,
        stabilize_lr: bool = False,
        stabilize_cfg: Optional[LRStabilizeConfig] = None,
        bbox_scale: float = 1.0,
        normalized: bool = False,
        tta_hflip: bool = False,
        tta_merge: str = "mean",
    ) -> List[Tuple[int, DinoKPSEGPrediction]]:
        if frame_bgr.ndim != 3:
            raise ValueError("Expected BGR frame with shape HxWx3")
        frame_h, frame_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        if frame_h <= 1 or frame_w <= 1:
            return []

        bboxes = list(bboxes_xyxy)
        resolved_ids = self._resolve_instance_ids(
            count=len(bboxes),
            instance_ids=instance_ids,
        )
        results: List[Tuple[int, DinoKPSEGPrediction]] = []
        scale = float(bbox_scale) if bbox_scale is not None else 1.0
        for bbox, instance_id in zip(bboxes, resolved_ids):
            if len(bbox) < 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            if normalized:
                x1 *= float(frame_w)
                x2 *= float(frame_w)
                y1 *= float(frame_h)
                y2 *= float(frame_h)

            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            bw = max(1.0, float(x2 - x1)) * scale
            bh = max(1.0, float(y2 - y1)) * scale
            rx1 = max(0, int(math.floor(cx - bw / 2.0)))
            ry1 = max(0, int(math.floor(cy - bh / 2.0)))
            rx2 = min(frame_w, int(math.ceil(cx + bw / 2.0)))
            ry2 = min(frame_h, int(math.ceil(cy + bh / 2.0)))
            if rx2 - rx1 < 2 or ry2 - ry1 < 2:
                continue

            crop = frame_bgr[ry1:ry2, rx1:rx2]
            feats = self.extract_features(crop)
            kwargs = dict(
                frame_shape=(int(crop.shape[0]), int(crop.shape[1])),
                threshold=threshold,
                return_patch_masks=return_patch_masks,
                stabilize_lr=stabilize_lr,
                stabilize_cfg=stabilize_cfg,
                instance_id=int(instance_id),
                tta_hflip=bool(tta_hflip),
                tta_merge=str(tta_merge),
                offset_xy=(float(rx1), float(ry1)),
            )
            pred = self._call_predict_from_features_compat(feats, **kwargs)
            shifted_xy = [
                (float(x) + float(rx1), float(y) + float(ry1))
                for x, y in pred.keypoints_xy
            ]
            results.append(
                (
                    int(instance_id),
                    DinoKPSEGPrediction(
                        keypoints_xy=shifted_xy,
                        keypoint_scores=pred.keypoint_scores,
                        masks_patch=pred.masks_patch,
                        resized_hw=pred.resized_hw,
                        patch_size=pred.patch_size,
                    ),
                )
            )
        return results
