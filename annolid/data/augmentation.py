from __future__ import annotations

import collections
import copy
from pathlib import Path
from typing import Any

import numpy as np

from annolid.datasets._utils import is_path_within_roots
from annolid.datasets.labelme_collection import IMAGE_EXTENSIONS, is_non_labelme_json
from annolid.utils.annotation_store import (
    iter_dual_source_frame_records,
)
from annolid.utils.atomic_io import atomic_save_pil_image, atomic_write_json


class LabelStats:
    """Count per-instance label frequencies across an annotation directory."""

    def __init__(self, anno_dir: str | Path) -> None:
        self.anno_dir = anno_dir
        self.instance_counter: collections.defaultdict[str, int] = (
            collections.defaultdict(int)
        )

    def count(self) -> collections.defaultdict[str, int]:
        self.instance_counter.clear()
        for _vpath, _fnum, label_file, _stat_path in iter_dual_source_frame_records(
            Path(self.anno_dir),
            recursive=False,
            exclude_json=is_non_labelme_json,
            canonical_store_only=False,
        ):
            if not isinstance(label_file, dict):
                continue
            raw_shapes = label_file.get("shapes")
            if not isinstance(raw_shapes, list):
                continue
            for shape in raw_shapes:
                if not isinstance(shape, dict):
                    continue
                label = shape.get("label")
                if isinstance(label, (str, int, float)) and str(label).strip():
                    self.instance_counter[label] += 1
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
        self._counts = dict(self.count())
        try:
            self.df = self.to_table()
            self.df.reset_index(drop=True, inplace=True)
        except ImportError:
            self.df = None
        self.augment_list: list[Path] = []

    @staticmethod
    def _resolve_image_path(label_path: Path, label_file: dict[str, Any]) -> Path:
        root_dir = label_path.parent.expanduser().resolve()
        raw_image_path = label_file.get("imagePath")
        if isinstance(raw_image_path, str) and raw_image_path.strip():
            normalized = raw_image_path.strip().replace("\\", "/")
            has_win_drive = len(normalized) >= 2 and normalized[1] == ":"
            if not has_win_drive:
                candidate = Path(normalized)
                if not candidate.is_absolute():
                    candidate = label_path.parent / candidate
                if (
                    candidate.suffix.lower() in IMAGE_EXTENSIONS
                    and candidate.is_file()
                    and is_path_within_roots(candidate, (root_dir,))
                ):
                    return candidate
            basename = Path(normalized).name
            if basename and basename not in {".", ".."}:
                local_cand = label_path.parent / basename
                if (
                    local_cand.suffix.lower() in IMAGE_EXTENSIONS
                    and local_cand.is_file()
                    and is_path_within_roots(local_cand, (root_dir,))
                ):
                    return local_cand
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
        if self.df is not None:
            if self.df.empty:
                return set()
            counts_map = {
                name: int(cnt)
                for name, cnt in zip(
                    self.df["instance_name"].tolist(), self.df["counts"].tolist()
                )
            }
        else:
            counts_map = {name: int(cnt) for name, cnt in self._counts.items()}
            if not counts_map:
                return set()

        from PIL import Image, ImageOps

        instance_counts_median = float(
            np.median(np.asarray(list(counts_map.values()), dtype=np.float64))
        )
        aug_list = {
            name for name, cnt in counts_map.items() if cnt < instance_counts_median
        }
        if not aug_list:
            return set()

        remaining_needed: dict[Any, int] = {
            name: max(0, int(instance_counts_median - cnt))
            for name, cnt in counts_map.items()
            if name in aug_list
        }
        self.augment_list = []

        anno_root = Path(self.anno_dir).expanduser().resolve()
        records = list(
            iter_dual_source_frame_records(
                anno_root,
                recursive=False,
                exclude_json=is_non_labelme_json,
                canonical_store_only=False,
            )
        )
        records.sort(key=lambda item: item[0].name)
        rng = np.random.default_rng(self._seed)

        # Count how many valid frames contain each rare label so we distribute copies
        # evenly instead of generating O(c * (median - c)) duplicates.
        rare_frames_by_label: dict[Any, int] = collections.defaultdict(int)
        eligible_records: list[tuple[Path, dict[str, Any], Path, list[Any]]] = []
        for lf, _fnum, label_file, _stat_path in records:
            if not isinstance(label_file, dict):
                continue
            shapes = label_file.get("shapes")
            if not isinstance(shapes, list):
                continue
            frame_rare_labels = []
            seen_in_frame: set[Any] = set()
            for shape in shapes:
                if not isinstance(shape, dict):
                    continue
                label = shape.get("label")
                if (
                    label in aug_list
                    and shape.get("points")
                    and label not in seen_in_frame
                ):
                    seen_in_frame.add(label)
                    frame_rare_labels.append(label)
            if not frame_rare_labels:
                continue
            img_path = self._resolve_image_path(lf, label_file)
            if not img_path.is_file():
                continue
            for lbl in frame_rare_labels:
                rare_frames_by_label[lbl] += 1
            eligible_records.append((lf, label_file, img_path, frame_rare_labels))

        if not eligible_records:
            return set()

        aug_dir = anno_root.parent / f"{anno_root.name}_aug"
        aug_dir.mkdir(exist_ok=True)
        frames_left = dict(rare_frames_by_label)

        used_stems: set[str] = set()
        for lf, label_file, img_path, frame_rare_labels in eligible_records:
            copies_for_frame = 0
            for lbl in frame_rare_labels:
                rem = remaining_needed.get(lbl, 0)
                fl = max(1, frames_left.get(lbl, 1))
                if rem > 0:
                    share = (rem + fl - 1) // fl
                    copies_for_frame = max(copies_for_frame, share)
            for lbl in frame_rare_labels:
                frames_left[lbl] = max(0, frames_left.get(lbl, 1) - 1)

            if copies_for_frame <= 0:
                continue

            with Image.open(img_path) as raw_img:
                base_image = np.asarray(ImageOps.exif_transpose(raw_img).convert("RGB"))

            base_stem = img_path.stem
            if base_stem in used_stems:
                suffix_tag = img_path.suffix.lstrip(".").lower() or "img"
                base_stem = f"{base_stem}_{suffix_tag}"
                dedup_idx = 1
                while base_stem in used_stems:
                    base_stem = f"{img_path.stem}_{suffix_tag}_{dedup_idx}"
                    dedup_idx += 1
            used_stems.add(base_stem)

            for j in range(copies_for_frame):
                aug_img = self._apply_photometric_augmentation(base_image, rng)
                aug_img_path = aug_dir / f"{base_stem}_{j}_aug.jpg"
                aug_json_path = aug_img_path.with_suffix(".json")
                atomic_save_pil_image(Image.fromarray(aug_img), aug_img_path)

                aug_record = copy.deepcopy(label_file)
                aug_record["imageData"] = None
                aug_record["imagePath"] = aug_img_path.name
                atomic_write_json(
                    aug_json_path, aug_record, ensure_ascii=False, indent=2
                )

            for lbl in frame_rare_labels:
                remaining_needed[lbl] = max(
                    0, remaining_needed.get(lbl, 0) - copies_for_frame
                )
            self.augment_list.append(lf)

        return set(self.augment_list)
