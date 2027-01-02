"""Dataset and feature-cache pipeline for DinoKPSEG pose training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import pickle
import tempfile
from typing import Dict, List, Optional, Tuple
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch

from annolid.features import Dinov3Config, Dinov3FeatureExtractor
from annolid.segmentation.dino_kpseg.augmentations import (
    DinoKPSEGAugmentConfig as DinoKPSEGAugmentConfig,
    _affine_matrix as _affine_matrix,
    _apply_affine_to_keypoints as _apply_affine_to_keypoints,
    _apply_hflip_to_keypoints as _apply_hflip_to_keypoints,
    _apply_pose_augmentations as _apply_pose_augmentations,
    _build_keypoint_targets as _build_keypoint_targets,
    _crop_instance as _crop_instance,
    _invert_affine_3x3_to_pil_coeffs as _invert_affine_3x3_to_pil_coeffs,
    _pil_color_jitter as _pil_color_jitter,
)
from annolid.segmentation.dino_kpseg.dataset_specs import (
    _IMAGE_SUFFIXES as _IMAGE_SUFFIXES,
    _LABELME_SUFFIX as _LABELME_SUFFIX,
    CocoPoseDatasetSpec as CocoPoseDatasetSpec,
    LabelMePoseDatasetSpec as LabelMePoseDatasetSpec,
    LabelMePoseLabelsSummary as LabelMePoseLabelsSummary,
    YoloPoseDatasetSpec as YoloPoseDatasetSpec,
    YoloPoseLabelsSummary as YoloPoseLabelsSummary,
    _extract_labelme_pose_payload as _extract_labelme_pose_payload,
    _image_to_label_path as _image_to_label_path,
    _image_to_labelme_path as _image_to_labelme_path,
    _infer_flip_idx_from_names as _infer_flip_idx_from_names,
    _install_file as _install_file,
    _labelme_iter_pairs_from_dir as _labelme_iter_pairs_from_dir,
    _labelme_iter_pairs_from_jsonl as _labelme_iter_pairs_from_jsonl,
    _labelme_iter_pairs_from_list as _labelme_iter_pairs_from_list,
    _labelme_keypoint_instances_dict_from_payload as _labelme_keypoint_instances_dict_from_payload,
    _labelme_keypoint_instances_from_payload as _labelme_keypoint_instances_from_payload,
    _labelme_keypoint_instances_with_group_ids_from_payload as _labelme_keypoint_instances_with_group_ids_from_payload,
    _load_coco_payload as _load_coco_payload,
    _load_kpt_names as _load_kpt_names,
    _parse_yolo_pose_instance as _parse_yolo_pose_instance,
    _parse_yolo_pose_line as _parse_yolo_pose_line,
    _resolve_coco_image_path as _resolve_coco_image_path,
    _resolve_dataset_path as _resolve_dataset_path,
    _resolve_split_images as _resolve_split_images,
    _resolve_yaml_path as _resolve_yaml_path,
    _safe_bool as _safe_bool,
    _safe_float as _safe_float,
    _safe_float_pair as _safe_float_pair,
    _safe_int as _safe_int,
    _yolo_list_images as _yolo_list_images,
    load_coco_pose_spec as load_coco_pose_spec,
    load_labelme_pose_spec as load_labelme_pose_spec,
    load_yolo_pose_spec as load_yolo_pose_spec,
    materialize_coco_pose_as_yolo as materialize_coco_pose_as_yolo,
    summarize_labelme_pose_labels as summarize_labelme_pose_labels,
    summarize_yolo_pose_labels as summarize_yolo_pose_labels,
)
from annolid.utils.logger import logger
from annolid.utils.safe_torch_load import safe_torch_load

__all__ = [
    "CocoPoseDatasetSpec",
    "DinoKPSEGAugmentConfig",
    "DinoKPSEGPoseDataset",
    "LabelMePoseDatasetSpec",
    "LabelMePoseLabelsSummary",
    "YoloPoseDatasetSpec",
    "YoloPoseLabelsSummary",
    "_IMAGE_SUFFIXES",
    "_LABELME_SUFFIX",
    "_affine_matrix",
    "_apply_affine_to_keypoints",
    "_apply_hflip_to_keypoints",
    "_apply_pose_augmentations",
    "_build_keypoint_targets",
    "_crop_instance",
    "_extract_labelme_pose_payload",
    "_image_to_label_path",
    "_image_to_labelme_path",
    "_infer_flip_idx_from_names",
    "_install_file",
    "_invert_affine_3x3_to_pil_coeffs",
    "_labelme_iter_pairs_from_dir",
    "_labelme_iter_pairs_from_jsonl",
    "_labelme_iter_pairs_from_list",
    "_labelme_keypoint_instances_dict_from_payload",
    "_labelme_keypoint_instances_from_payload",
    "_labelme_keypoint_instances_with_group_ids_from_payload",
    "_load_coco_payload",
    "_load_kpt_names",
    "_parse_yolo_pose_instance",
    "_parse_yolo_pose_line",
    "_pil_color_jitter",
    "_resolve_coco_image_path",
    "_resolve_dataset_path",
    "_resolve_split_images",
    "_resolve_yaml_path",
    "_safe_bool",
    "_safe_float",
    "_safe_float_pair",
    "_safe_int",
    "_yolo_list_images",
    "build_extractor",
    "load_coco_pose_spec",
    "load_labelme_pose_spec",
    "load_yolo_pose_spec",
    "materialize_coco_pose_as_yolo",
    "merge_feature_layers",
    "summarize_labelme_pose_labels",
    "summarize_yolo_pose_labels",
]


def merge_feature_layers(feats: torch.Tensor, *, mode: str = "concat") -> torch.Tensor:
    """Merge multi-layer DINO features into a single CHW tensor.

    Supported modes:
      - concat: [L,D,H,W] -> [L*D,H,W]
      - mean:   [L,D,H,W] -> [D,H,W]
      - max:    [L,D,H,W] -> [D,H,W]
    """
    if feats.ndim == 3:
        return feats
    if feats.ndim != 4:
        raise ValueError("Expected DINO features as CHW or LDHW")
    mode_norm = str(mode or "concat").strip().lower()
    layer_count, dim, h, w = feats.shape
    if mode_norm == "concat":
        return feats.contiguous().view(int(layer_count * dim), int(h), int(w))
    if mode_norm == "mean":
        return feats.mean(dim=0)
    if mode_norm == "max":
        return feats.max(dim=0).values
    raise ValueError(
        f"Unsupported feature merge mode: {mode!r} (expected concat/mean/max)"
    )


class DinoKPSEGPoseDataset(torch.utils.data.Dataset):
    """Dataset yielding frozen DINO features + keypoint masks at patch resolution."""

    @dataclass(frozen=True)
    class _InstanceRecord:
        image_path: Path
        bbox: np.ndarray
        kpts: np.ndarray
        cache_salt: bytes

    def __init__(
        self,
        image_paths: List[Path],
        *,
        kpt_count: int,
        kpt_dims: int,
        radius_px: float,
        extractor: Dinov3FeatureExtractor,
        label_format: str = "yolo",
        label_paths: Optional[List[Optional[Path]]] = None,
        keypoint_names: Optional[List[str]] = None,
        flip_idx: Optional[List[int]] = None,
        augment: Optional[DinoKPSEGAugmentConfig] = None,
        cache_dir: Optional[Path] = None,
        mask_type: str = "gaussian",
        heatmap_sigma_px: Optional[float] = None,
        instance_mode: str = "union",
        bbox_scale: float = 1.25,
        cache_dtype: torch.dtype = torch.float16,
        return_images: bool = False,
        return_keypoints: bool = False,
        feature_merge: str = "concat",
    ) -> None:
        self.image_paths = list(image_paths)
        self.kpt_count = int(kpt_count)
        self.kpt_dims = int(kpt_dims)
        self.radius_px = float(radius_px)
        self.extractor = extractor
        self.label_format = str(label_format or "yolo").strip().lower()
        if self.label_format not in {"yolo", "labelme"}:
            raise ValueError(f"Unsupported label_format: {self.label_format!r}")
        self.label_paths = list(label_paths) if label_paths is not None else None
        self.keypoint_names = (
            list(keypoint_names) if keypoint_names is not None else None
        )
        if self.label_format == "labelme" and not self.keypoint_names:
            raise ValueError("LabelMe datasets require `keypoint_names`.")
        self.flip_idx = list(flip_idx) if flip_idx else None
        self.augment = augment or DinoKPSEGAugmentConfig(enabled=False)
        self.rng = np.random.default_rng(self.augment.seed)
        self.return_images = bool(return_images)
        self.return_keypoints = bool(return_keypoints)
        self.mask_type = str(mask_type or "gaussian").strip().lower()
        self.heatmap_sigma_px = (
            float(heatmap_sigma_px) if heatmap_sigma_px is not None else None
        )
        self.instance_mode = str(instance_mode or "auto").strip().lower()
        if self.instance_mode not in {"auto", "union", "per_instance"}:
            raise ValueError(f"Unsupported instance_mode: {self.instance_mode!r}")
        if self.instance_mode == "auto":
            self.instance_mode = self._infer_instance_mode()
        self.bbox_scale = float(bbox_scale) if bbox_scale is not None else 1.25
        self._instance_records: List[DinoKPSEGPoseDataset._InstanceRecord] = []

        # Feature caching is incompatible with random image augmentations.
        self.cache_dir = None if self.augment.enabled else cache_dir
        self.cache_dtype = cache_dtype
        self.feature_merge = str(feature_merge or "concat").strip().lower()
        if self.feature_merge not in {"concat", "mean", "max"}:
            raise ValueError(
                f"Unsupported feature_merge: {self.feature_merge!r} "
                "(expected concat/mean/max)"
            )

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._getitem_error_count = 0

        if self.instance_mode == "per_instance":
            self._build_instance_records()

    def __len__(self) -> int:  # pragma: no cover - trivial
        if self.instance_mode == "per_instance":
            return len(self._instance_records)
        return len(self.image_paths)

    def _label_path_for(self, idx: int, image_path: Path) -> Optional[Path]:
        if self.label_format == "yolo":
            return _image_to_label_path(Path(image_path))
        if self.label_paths is not None and idx < len(self.label_paths):
            p = self.label_paths[idx]
            return Path(p) if p is not None else None
        candidate = _image_to_labelme_path(Path(image_path))
        return candidate if candidate.exists() else None

    def _load_pose_instances_for_mode_infer(self, label_path: Path) -> List[np.ndarray]:
        if self.label_format == "yolo":
            try:
                lines = Path(label_path).read_text(encoding="utf-8").splitlines()
            except Exception:
                return []
            out: List[np.ndarray] = []
            for line in lines:
                tokens = str(line).strip().split()
                if not tokens:
                    continue
                parsed = _parse_yolo_pose_instance(
                    tokens, kpt_count=self.kpt_count, dims=self.kpt_dims
                )
                if parsed is None:
                    continue
                _, kpts = parsed
                if kpts.ndim != 2 or kpts.shape[1] < 2:
                    continue
                if kpts.shape[1] >= 3 and not bool((kpts[:, 2] > 0).any()):
                    continue
                out.append(kpts.astype(np.float32, copy=False))
            return out

        from annolid.utils.annotation_store import load_labelme_json

        try:
            payload = load_labelme_json(label_path)
        except Exception:
            return []
        if not isinstance(payload, dict):
            return []

        try:
            h = int(payload.get("imageHeight") or 0)
            w = int(payload.get("imageWidth") or 0)
        except Exception:
            h, w = 0, 0
        image_hw = (h, w)
        if image_hw[0] <= 0 or image_hw[1] <= 0:
            from annolid.datasets.labelme_collection import resolve_image_path

            img = resolve_image_path(Path(label_path))
            if img and Path(img).exists():
                try:
                    with Image.open(img) as pil:
                        pil = ImageOps.exif_transpose(pil)
                        w2, h2 = pil.size
                    image_hw = (int(h2), int(w2))
                except Exception:
                    image_hw = (0, 0)

        return _labelme_keypoint_instances_from_payload(
            payload,
            keypoint_names=list(self.keypoint_names or []),
            kpt_dims=int(self.kpt_dims),
            image_hw=image_hw,
            label_path=Path(label_path),
        )

    def _load_pose_instances_with_bbox(
        self, label_path: Path
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        if self.label_format == "yolo":
            try:
                lines = Path(label_path).read_text(encoding="utf-8").splitlines()
            except Exception:
                return []
            out: List[Tuple[np.ndarray, np.ndarray]] = []
            for line in lines:
                tokens = str(line).strip().split()
                if not tokens:
                    continue
                parsed = _parse_yolo_pose_instance(
                    tokens, kpt_count=self.kpt_count, dims=self.kpt_dims
                )
                if parsed is None:
                    continue
                out.append(parsed)
            return out

        from annolid.utils.annotation_store import load_labelme_json

        try:
            payload = load_labelme_json(label_path)
        except Exception:
            return []
        if not isinstance(payload, dict):
            return []

        try:
            h = int(payload.get("imageHeight") or 0)
            w = int(payload.get("imageWidth") or 0)
        except Exception:
            h, w = 0, 0
        image_hw = (h, w)
        if image_hw[0] <= 0 or image_hw[1] <= 0:
            from annolid.datasets.labelme_collection import resolve_image_path

            img = resolve_image_path(Path(label_path))
            if img and Path(img).exists():
                try:
                    with Image.open(img) as pil:
                        pil = ImageOps.exif_transpose(pil)
                        w2, h2 = pil.size
                    image_hw = (int(h2), int(w2))
                except Exception:
                    image_hw = (0, 0)

        instances_map, poly_by_gid, _ambig = _extract_labelme_pose_payload(
            payload,
            keypoint_names=list(self.keypoint_names or []),
            kpt_dims=int(self.kpt_dims),
            image_hw=image_hw,
            label_path=Path(label_path),
        )
        if not instances_map:
            return []
        kpt_instances = [
            (gid, arr)
            for gid, arr in sorted(instances_map.items(), key=lambda kv: kv[0])
        ]

        height, width = int(image_hw[0]), int(image_hw[1])
        out: List[Tuple[np.ndarray, np.ndarray]] = []
        for gid, kpts in kpt_instances:
            pts = poly_by_gid.get(gid)
            xs: List[float] = []
            ys: List[float] = []
            if pts:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
            else:
                visible = kpts[:, 2] > 0
                if bool(visible.any()):
                    xs = (kpts[visible, 0] * float(width)).tolist()
                    ys = (kpts[visible, 1] * float(height)).tolist()
            if not xs or not ys:
                continue
            x1, x2 = float(min(xs)), float(max(xs))
            y1, y2 = float(min(ys)), float(max(ys))
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            cx = x1 + bw / 2.0
            cy = y1 + bh / 2.0
            bbox = np.asarray(
                [
                    cx / max(1.0, float(width)),
                    cy / max(1.0, float(height)),
                    bw / max(1.0, float(width)),
                    bh / max(1.0, float(height)),
                ],
                dtype=np.float32,
            )
            out.append((bbox, kpts.astype(np.float32, copy=True)))
        return out

    def _infer_instance_mode(self) -> str:
        """Pick a default instance mode based on the label files.

        - Use `per_instance` when any label file contains >1 valid pose instances.
        - Otherwise default to `union`.
        """
        for idx, image_path in enumerate(self.image_paths):
            label_path = self._label_path_for(idx, Path(image_path))
            if label_path is None or not label_path.exists():
                continue
            if len(self._load_pose_instances_for_mode_infer(label_path)) > 1:
                return "per_instance"
        return "union"

    def _build_instance_records(self) -> None:
        records: List[DinoKPSEGPoseDataset._InstanceRecord] = []
        for idx, image_path in enumerate(self.image_paths):
            image_path = Path(image_path)
            label_path = self._label_path_for(idx, image_path)
            if label_path is None or not Path(label_path).exists():
                continue

            for inst_idx, (bbox, kpts) in enumerate(
                self._load_pose_instances_with_bbox(Path(label_path))
            ):
                if kpts.ndim != 2 or kpts.shape[1] < 2:
                    continue
                if kpts.shape[1] >= 3 and not bool((kpts[:, 2] > 0).any()):
                    continue
                bbox_f32 = bbox.astype(np.float32, copy=True)
                kpts_f32 = kpts.astype(np.float32, copy=True)
                cache_salt = b"|".join(
                    [
                        b"per_instance",
                        str(label_path).encode("utf-8", errors="ignore"),
                        str(int(inst_idx)).encode("utf-8"),
                        str(float(self.bbox_scale)).encode("utf-8"),
                        bbox_f32.tobytes(),
                    ]
                )
                records.append(
                    DinoKPSEGPoseDataset._InstanceRecord(
                        image_path=image_path,
                        bbox=bbox_f32,
                        kpts=kpts_f32,
                        cache_salt=cache_salt,
                    )
                )
        self._instance_records = records

    def _cache_path(
        self, image_path: Path, *, cache_salt: Optional[bytes] = None
    ) -> Path:
        assert self.cache_dir is not None
        # Cache key must include extractor config; otherwise switching DINO backbones
        # will reuse incompatible cached features (e.g., 384 vs 1024 channels).
        cfg = getattr(self.extractor, "cfg", None)
        layers = getattr(cfg, "layers", None)
        if layers is None:
            layers_token = ""
        else:
            try:
                layers_token = ",".join(
                    str(int(x))
                    # type: ignore[arg-type]
                    for x in layers
                )
            except Exception:
                layers_token = str(layers)

        model_id = str(getattr(self.extractor, "model_id", "") or "")
        short_side = str(getattr(cfg, "short_side", "") or "")
        patch_size = str(getattr(self.extractor, "patch_size", "") or "")
        stat_token = ""
        try:
            st = Path(image_path).stat()
            stat_token = f"{st.st_mtime_ns}:{st.st_size}"
        except OSError:
            stat_token = ""
        payload = (
            f"{model_id}|{short_side}|{patch_size}|{layers_token}|{self.feature_merge}"
            f"|{self.cache_dtype}|{stat_token}|{image_path}"
        ).encode("utf-8", errors="ignore")
        if cache_salt:
            payload = payload + b"|" + bytes(cache_salt)
        digest = hashlib.sha1(payload, usedforsecurity=False).hexdigest()
        return self.cache_dir / f"{digest}.pt"

    def _load_or_compute_features(
        self,
        image_path: Path,
        pil: Image.Image,
        *,
        cache_salt: Optional[bytes] = None,
    ) -> torch.Tensor:
        if self.cache_dir is None:
            feats = self.extractor.extract(pil, return_type="torch")
            feats = merge_feature_layers(feats, mode=self.feature_merge)
            return feats.to(dtype=self.cache_dtype)

        cache_path = self._cache_path(image_path, cache_salt=cache_salt)
        if cache_path.exists():
            try:
                payload = safe_torch_load(cache_path, map_location="cpu")
                if isinstance(payload, torch.Tensor):
                    cached = merge_feature_layers(payload, mode=self.feature_merge)
                    if self._is_compatible_cached_features(cached):
                        return cached
                if isinstance(payload, dict) and isinstance(
                    payload.get("feats"), torch.Tensor
                ):
                    cached = merge_feature_layers(
                        payload["feats"], mode=self.feature_merge
                    )
                    if self._is_compatible_cached_features(cached):
                        return cached
            except (
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                EOFError,
                KeyError,
                pickle.UnpicklingError,
                zipfile.BadZipFile,
            ) as exc:
                logger.debug(
                    "Ignoring unreadable or incompatible DINO feature cache %s: %s",
                    cache_path,
                    exc,
                )

        feats = self.extractor.extract(pil, return_type="torch")
        feats = merge_feature_layers(feats, mode=self.feature_merge).to(
            dtype=self.cache_dtype
        )
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{cache_path.name}.",
                suffix=".tmp",
                dir=str(cache_path.parent),
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                torch.save({"feats": feats}, tmp_path)
                os.replace(tmp_path, cache_path)
            except Exception:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError as cleanup_exc:
                    logger.debug(
                        "Failed to remove temporary feature cache %s: %s",
                        tmp_path,
                        cleanup_exc,
                    )
                raise
        except (OSError, RuntimeError) as exc:
            logger.debug(
                "Failed to persist DINO feature cache %s: %s",
                cache_path,
                exc,
            )
        return feats

    def _is_compatible_cached_features(self, feats: torch.Tensor) -> bool:
        try:
            if feats.ndim == 4:
                feats = merge_feature_layers(feats, mode=self.feature_merge)
            if feats.ndim != 3:
                return False
            expected = getattr(getattr(self.extractor, "model", None), "config", None)
            expected_dim = int(getattr(expected, "hidden_size", 0) or 0)
            if expected_dim <= 0:
                return True
            if self.feature_merge == "concat":
                layers = getattr(getattr(self.extractor, "cfg", None), "layers", None)
                if layers is not None:
                    try:
                        layer_count = len(list(layers))
                    except Exception:
                        layer_count = 1
                else:
                    layer_count = 1
                return int(feats.shape[0]) == int(expected_dim) * int(layer_count)
            return int(feats.shape[0]) == int(expected_dim)
        except Exception:
            return False

    def _expected_feature_channels(self) -> int:
        expected = getattr(getattr(self.extractor, "model", None), "config", None)
        expected_dim = int(getattr(expected, "hidden_size", 0) or 0)
        if expected_dim <= 0:
            return 1
        if self.feature_merge == "concat":
            layers = getattr(getattr(self.extractor, "cfg", None), "layers", None)
            if layers is not None:
                try:
                    layer_count = len(list(layers))
                except Exception:
                    layer_count = 1
            else:
                layer_count = 1
            return max(1, int(expected_dim) * int(layer_count))
        return max(1, int(expected_dim))

    def _fallback_sample(self) -> Dict[str, torch.Tensor]:
        ch = int(self._expected_feature_channels())
        h_p = 1
        w_p = 1
        sample: Dict[str, torch.Tensor] = {
            "feats": torch.zeros((ch, h_p, w_p), dtype=torch.float32),
            "masks": torch.zeros((self.kpt_count, h_p, w_p), dtype=torch.float32),
            "coords": torch.zeros((self.kpt_count, 2), dtype=torch.float32),
            "coord_mask": torch.zeros((self.kpt_count,), dtype=torch.float32),
        }
        if self.return_keypoints:
            sample["gt_instances"] = []
            sample["image_hw"] = (0, 0)
        if self.return_images:
            patch = max(1, int(getattr(self.extractor, "patch_size", 16)))
            sample["image"] = torch.zeros((3, patch, patch), dtype=torch.float32)
        return sample

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.instance_mode == "per_instance":
            record = self._instance_records[idx]
            image_path = record.image_path
            instance_bbox = record.bbox
            instance_kpts = record.kpts
            cache_salt = record.cache_salt
        else:
            image_path = self.image_paths[idx]
            instance_kpts = None
            cache_salt = None

        try:
            with Image.open(image_path) as raw_pil:
                pil = ImageOps.exif_transpose(raw_pil.convert("RGB"))
        except Exception as exc:
            self._getitem_error_count += 1
            if self._getitem_error_count <= 5 or self._getitem_error_count % 50 == 0:
                logger.warning(
                    "DinoKPSEGPoseDataset failed to load image idx=%d path=%s (%s: %s); "
                    "using fallback sample.",
                    int(idx),
                    str(image_path),
                    type(exc).__name__,
                    exc,
                )
            return self._fallback_sample()
        width, height = pil.size

        keypoint_instances: List[np.ndarray] = []
        if self.instance_mode == "per_instance":
            keypoint_instances = [instance_kpts] if instance_kpts is not None else []
            if instance_bbox is not None and keypoint_instances:
                pil, instance_kpts = _crop_instance(
                    pil,
                    bbox=instance_bbox,
                    keypoints=keypoint_instances[0],
                    bbox_scale=self.bbox_scale,
                )
                keypoint_instances = [instance_kpts]
        else:
            label_path = self._label_path_for(idx, Path(image_path))
            if label_path is not None and Path(label_path).exists():
                if self.label_format == "yolo":
                    try:
                        lines = (
                            Path(label_path).read_text(encoding="utf-8").splitlines()
                        )
                    except Exception:
                        lines = []
                    for line in lines:
                        line = line.strip()
                        if not line:
                            continue
                        tokens = line.split()
                        kpts = _parse_yolo_pose_line(
                            tokens, kpt_count=self.kpt_count, dims=self.kpt_dims
                        )
                        if kpts is not None:
                            keypoint_instances.append(kpts)
                else:
                    from annolid.utils.annotation_store import load_labelme_json

                    try:
                        payload = load_labelme_json(Path(label_path))
                    except Exception:
                        payload = None
                    if isinstance(payload, dict):
                        keypoint_instances.extend(
                            _labelme_keypoint_instances_from_payload(
                                payload,
                                keypoint_names=list(self.keypoint_names or []),
                                kpt_dims=int(self.kpt_dims),
                                image_hw=(int(height), int(width)),
                                label_path=Path(label_path),
                            )
                        )

        pil, keypoint_instances = _apply_pose_augmentations(
            pil,
            keypoint_instances,
            cfg=self.augment,
            flip_idx=self.flip_idx,
            rng=self.rng,
        )
        width, height = pil.size

        try:
            feats = self._load_or_compute_features(
                image_path, pil, cache_salt=cache_salt
            )
        except Exception as exc:
            self._getitem_error_count += 1
            if self._getitem_error_count <= 5 or self._getitem_error_count % 50 == 0:
                logger.warning(
                    "DinoKPSEGPoseDataset feature extraction failed idx=%d path=%s (%s: %s); "
                    "using fallback sample.",
                    int(idx),
                    str(image_path),
                    type(exc).__name__,
                    exc,
                )
            return self._fallback_sample()
        _, h_p, w_p = feats.shape
        resized_h = int(h_p) * int(self.extractor.patch_size)
        resized_w = int(w_p) * int(self.extractor.patch_size)

        if not keypoint_instances:
            masks = torch.zeros((self.kpt_count, h_p, w_p), dtype=torch.float32)
            coords = torch.zeros((self.kpt_count, 2), dtype=torch.float32)
            coord_mask = torch.zeros((self.kpt_count,), dtype=torch.float32)
        else:
            try:
                masks, coords, coord_mask = _build_keypoint_targets(
                    keypoint_instances,
                    grid_hw=(h_p, w_p),
                    patch_size=int(self.extractor.patch_size),
                    resized_hw_px=(resized_h, resized_w),
                    radius_px=self.radius_px,
                    original_hw_px=(height, width),
                    mask_type=self.mask_type,
                    heatmap_sigma_px=self.heatmap_sigma_px,
                )
            except Exception as exc:
                self._getitem_error_count += 1
                if (
                    self._getitem_error_count <= 5
                    or self._getitem_error_count % 50 == 0
                ):
                    logger.warning(
                        "DinoKPSEGPoseDataset target build failed idx=%d path=%s (%s: %s); "
                        "using fallback sample.",
                        int(idx),
                        str(image_path),
                        type(exc).__name__,
                        exc,
                    )
                return self._fallback_sample()

        sample = {
            "feats": feats.to(dtype=torch.float32),
            "masks": masks.to(dtype=torch.float32),
            "coords": coords.to(dtype=torch.float32),
            "coord_mask": coord_mask.to(dtype=torch.float32),
        }
        if self.return_keypoints:
            sample["gt_instances"] = [
                np.asarray(kpt, dtype=np.float32) for kpt in keypoint_instances
            ]
            sample["image_hw"] = (int(height), int(width))
        if self.return_images:
            try:
                pil_resized = pil.resize(
                    (int(resized_w), int(resized_h)), resample=Image.BILINEAR
                )
                # Use a writable array for safe torch conversion on all platforms.
                arr = np.array(pil_resized, dtype=np.uint8, copy=True)
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    arr = arr[..., :3]
                img = (
                    torch.from_numpy(arr).permute(2, 0, 1).to(dtype=torch.float32)
                    / 255.0
                )
                sample["image"] = img
            except (OSError, ValueError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed to build resized image tensor for %s: %s",
                    image_path,
                    exc,
                )
        return sample


def build_extractor(
    *,
    model_name: str,
    short_side: int,
    layers: Tuple[int, ...] = (-1,),
    device: Optional[str] = None,
) -> Dinov3FeatureExtractor:
    return_layer = "all" if len(layers) > 1 else "last"
    cfg = Dinov3Config(
        model_name=model_name,
        short_side=int(short_side),
        device=device,
        layers=layers,
        return_layer=return_layer,
    )
    return Dinov3FeatureExtractor(cfg)
