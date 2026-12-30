from __future__ import annotations

import collections
import copy
from pathlib import Path
from typing import Any

import numpy as np

from annolid.utils.annotation_store import (
    iter_dual_source_frame_records,
    load_labelme_json,
)
from annolid.utils.atomic_io import atomic_write_json


class LabelStats:
    """Count per-instance label frequencies across an annotation directory."""

    def __init__(self, anno_dir: str | Path) -> None:
        self.anno_dir = anno_dir
        self.instance_counter: collections.defaultdict[str, int] = (
            collections.defaultdict(int)
        )

    def count(self) -> collections.defaultdict[str, int]:
        for _vpath, _fnum, label_file, _stat_path in iter_dual_source_frame_records(
            Path(self.anno_dir), recursive=False
        ):
            if not isinstance(label_file, dict):
                continue
            raw_shapes = label_file.get("shapes")
            if not isinstance(raw_shapes, list):
                continue
            for shape in raw_shapes:
                if isinstance(shape, dict) and shape.get("label") is not None:
                    self.instance_counter[shape["label"]] += 1
        return self.instance_counter

    def to_table(self) -> Any:
        import pandas as pd

        count_dict = self.count()
        df = pd.DataFrame(dict(count_dict).items(), columns=["instance_name", "counts"])
        return df.sort_values(by="counts")


class Augmentation(LabelStats):
    """Augment under-represented labeled instances with deterministic photometric transforms."""

    def __init__(self, anno_dir: str | Path, *, seed: int = 4) -> None:
        super().__init__(anno_dir)
        self._seed = int(seed)
        self.df = self.to_table()
        self.df.reset_index(drop=True, inplace=True)
        self.augment_list: list[Path] = []

    @staticmethod
    def _resolve_image_path(label_path: Path, label_file: dict[str, Any]) -> Path:
        raw_image_path = label_file.get("imagePath")
        if isinstance(raw_image_path, str) and raw_image_path.strip():
            candidate = Path(raw_image_path)
            if not candidate.is_absolute():
                candidate = label_path.parent / candidate
            if candidate.is_file():
                return candidate
        return label_path.with_suffix(".jpg")

    @staticmethod
    def _apply_photometric_augmentation(
        image: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Apply additive Gaussian noise, occasional bright speckles, and HSV jitter."""
        import cv2

        arr = np.asarray(image)
        if arr.ndim == 2:
            rgb = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = arr[:, :, :3].copy()
        else:
            raise ValueError(f"Unsupported image shape for augmentation: {arr.shape}")

        # 1. Additive Gaussian noise (sigma=10)
        noisy = rgb.astype(np.float32) + rng.normal(0.0, 10.0, size=rgb.shape).astype(
            np.float32
        )
        out = np.clip(noisy, 0.0, 255.0).astype(np.uint8)

        # 2. Occasional bright speckle overlay (~5% probability)
        if rng.random() < 0.05:
            h, w = out.shape[:2]
            speckle_mask = rng.random((h, w)) < 0.015
            out[speckle_mask] = 255

        # 3. Hue and saturation jitter matching [-50, 50] range
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.int16)
        hue_delta = int(rng.integers(-50, 51))
        sat_delta = int(rng.integers(-50, 51))
        # OpenCV HSV hue is in [0, 179] (half of 360 deg).
        hsv[:, :, 0] = (hsv[:, :, 0] + int(round(hue_delta / 2.0))) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + sat_delta, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def augment(self) -> set[Path]:
        if self.df.empty:
            return set()

        from PIL import Image

        instance_counts_median = float(self.df["counts"].median())
        few_instances = self.df[self.df["counts"] < instance_counts_median]
        aug_list = set(few_instances["instance_name"])
        if not aug_list:
            return set()

        counts_by_label = dict(
            zip(self.df["instance_name"].tolist(), self.df["counts"].tolist())
        )
        label_files = sorted(Path(self.anno_dir).glob("*.json"))
        rng = np.random.default_rng(self._seed)

        for lf in label_files:
            label_file = load_labelme_json(lf)
            if not isinstance(label_file, dict):
                continue
            shapes = label_file.get("shapes")
            if not isinstance(shapes, list):
                continue

            img_path = self._resolve_image_path(lf, label_file)
            if not img_path.is_file():
                continue

            with Image.open(img_path) as raw_img:
                base_image = np.asarray(raw_img.convert("RGB"))

            aug_dir = img_path.parent.parent / f"{img_path.parent.stem}_aug"
            aug_dir.mkdir(exist_ok=True)

            for i, shape in enumerate(shapes):
                if not isinstance(shape, dict):
                    continue
                label = shape.get("label")
                if label not in aug_list:
                    continue
                points = shape.get("points")
                if not points:
                    continue

                instance_counts = int(counts_by_label[label])
                num_needed = max(0, int(instance_counts_median - instance_counts))
                for j in range(num_needed):
                    aug_img = self._apply_photometric_augmentation(base_image, rng)
                    aug_img_path = aug_dir / f"{img_path.stem}_{i}_{j}_aug.jpg"
                    aug_json_path = aug_img_path.with_suffix(".json")
                    Image.fromarray(aug_img).save(aug_img_path, format="JPEG")

                    aug_record = copy.deepcopy(label_file)
                    aug_record["imageData"] = None
                    aug_record["imagePath"] = aug_img_path.name
                    atomic_write_json(
                        aug_json_path, aug_record, ensure_ascii=False, indent=2
                    )

                self.augment_list.append(lf)
        return set(self.augment_list)
