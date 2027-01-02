"""Dataset directory layout, split discovery, image/label writing, and YAML export mixin for Labelme2YoloIOMixin."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path
import PIL.Image
import shutil
import yaml
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple
from annolid.utils.annotation_compat import img_b64_to_arr
from annolid.annotation._labelme_yolo_helpers import (
    disambiguate_output_stem,
    split_sequence_deterministic,
)
from annolid.utils.annotation_store import load_labelme_json
from annolid.datasets.labelme_collection import (
    is_non_labelme_json,
    normalize_split_name,
)
from annolid.utils.atomic_io import atomic_write_text

logger = logging.getLogger(__name__)

_normalize_split_name = normalize_split_name


__all__ = ["Labelme2YoloIOMixin"]


class Labelme2YoloIOMixin:
    """Handle LabelMe source discovery, train/val/test splits, image copying, and YOLO YAML/txt export."""

    @dataclass(frozen=True)
    class _LabelmeItem:
        json_path: Path
        image_path: Optional[Path]
        output_stem: str
        preset_split: Optional[str] = None  # train/val/test or None
        payload: Optional[Dict[str, object]] = field(
            default=None, compare=False, repr=False
        )

    def _dataset_output_dir(self) -> Path:
        if self.output_dir is not None:
            return self.output_dir
        return Path(self.json_file_dir) / self.yolo_dataset_name

    def create_yolo_dataset_dirs(self):
        """
        Create necessary directories for YOLO dataset and delete
        any existing directories with the same name.

        Args:
            None

        Returns:
            None
        """

        dataset_root = self._dataset_output_dir()
        source_root = Path(self.json_file_dir).expanduser().resolve()
        resolved_dataset_root = dataset_root.expanduser().resolve()
        if resolved_dataset_root == source_root or source_root.is_relative_to(
            resolved_dataset_root
        ):
            raise ValueError(
                f"Refusing to create YOLO dataset at {resolved_dataset_root}: "
                f"cannot be the same as or a parent of source directory {source_root}."
            )
        dataset_root.mkdir(parents=True, exist_ok=True)
        # Define label and image directory paths
        self.label_folder = os.path.join(str(dataset_root), "labels/")
        self.image_folder = os.path.join(str(dataset_root), "images/")

        # Define YOLO paths for train, validation, and test directories for both images and labels
        yolo_paths = [
            os.path.join(self.label_folder, "train"),
            os.path.join(self.label_folder, "val"),
            os.path.join(self.label_folder, "test"),
            os.path.join(self.image_folder, "train"),
            os.path.join(self.image_folder, "val"),
            os.path.join(self.image_folder, "test"),
        ]

        # Remove any stale data.yaml so 0-item or cancelled runs never appear valid.
        stale_yaml = dataset_root / "data.yaml"
        if stale_yaml.is_file():
            try:
                stale_yaml.unlink()
            except OSError:
                logger.debug("Could not unlink stale %s", stale_yaml, exc_info=True)

        # Delete existing directories and create new ones
        for yolo_path in yolo_paths:
            if os.path.exists(yolo_path):
                shutil.rmtree(yolo_path)
            os.makedirs(yolo_path)

    def split_jsons(
        self,
        folders,
        json_names,
        val_size,
        test_size,
        *,
        seed: int = 0,
        group_by_source: bool = False,
    ):
        """Splits json files into training, validation, and test sets deterministically."""
        if (
            len(folders) > 0
            and "train" in folders
            and "val" in folders
            and "test" in folders
        ):
            train_folder = os.path.join(self.json_file_dir, "train/")
            train_jsons = [
                train_name + ".json"
                for train_name in sorted(os.listdir(train_folder))
                if os.path.isdir(os.path.join(train_folder, train_name))
            ]

            val_folder = os.path.join(self.json_file_dir, "val/")
            val_jsons = [
                val_name + ".json"
                for val_name in sorted(os.listdir(val_folder))
                if os.path.isdir(os.path.join(val_folder, val_name))
            ]

            test_folder = os.path.join(self.json_file_dir, "test/")
            test_jsons = [
                test_name + ".json"
                for test_name in sorted(os.listdir(test_folder))
                if os.path.isdir(os.path.join(test_folder, test_name))
            ]

            return train_jsons, val_jsons, test_jsons

        root_path = (
            Path(self.json_file_dir).expanduser() if self.json_file_dir else None
        )
        return split_sequence_deterministic(
            json_names,
            val_size=float(val_size or 0.0),
            test_size=float(test_size or 0.0),
            seed=int(seed),
            group_by_source=bool(group_by_source),
            root=root_path,
        )

    @staticmethod
    def _safe_output_stem(relative_path: Path) -> str:
        raw = relative_path.as_posix()
        if raw.lower().endswith(".json"):
            raw = raw[:-5]
        raw = raw.strip().strip("/")
        if not raw:
            raw = "item"
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.replace("/", "__"))
        if len(safe) <= 200:
            return safe
        digest = hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[
            :10
        ]
        return f"{safe[:180]}_{digest}"

    @staticmethod
    def _resolve_image_path(
        json_data: Dict[str, object], *, json_path: Path
    ) -> Optional[Path]:
        from annolid.datasets.labelme_collection import resolve_image_path

        return resolve_image_path(json_path, payload=json_data)

    def _iter_labelme_json_paths(self) -> Iterable[Path]:
        root = Path(self.json_file_dir).expanduser()
        if not root.exists():
            return []
        ignore_prefixes = {
            self.yolo_dataset_name,
            "YOLO_dataset",
            "YOLO_pose_vis",
            "annolid_logs",
            "logs",
        }

        def should_ignore(path: Path) -> bool:
            try:
                rel_parts = set(path.relative_to(root).parts)
            except Exception:
                rel_parts = set(path.parts)
            for name in ignore_prefixes:
                if name and name in rel_parts:
                    return True
            return False

        paths = root.rglob("*.json") if self.recursive else root.glob("*.json")
        return (
            p
            for p in sorted(paths)
            if p.is_file() and not should_ignore(p) and not is_non_labelme_json(p)
        )

    def _iter_annotation_store_paths(self) -> Iterable[Path]:
        root = Path(self.json_file_dir).expanduser()
        if not root.exists():
            return []
        ignore_prefixes = {
            self.yolo_dataset_name,
            "YOLO_dataset",
            "YOLO_pose_vis",
            "annolid_logs",
            "logs",
        }

        def should_ignore(path: Path) -> bool:
            try:
                rel_parts = set(path.relative_to(root).parts)
            except Exception:
                rel_parts = set(path.parts)
            for name in ignore_prefixes:
                if name and name in rel_parts:
                    return True
            return False

        paths = (
            root.rglob("*_annotations.ndjson")
            if self.recursive
            else root.glob("*_annotations.ndjson")
        )
        return (p for p in sorted(paths) if p.is_file() and not should_ignore(p))

    def _discover_items(self, *, require_image: bool = True) -> List["_LabelmeItem"]:
        root = Path(self.json_file_dir).expanduser().resolve()
        items: List[Labelme2YoloIOMixin._LabelmeItem] = []
        used_stems_lower: Set[str] = set()
        for json_path in self._iter_labelme_json_paths():
            try:
                data = load_labelme_json(json_path)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            if "shapes" not in data:
                continue
            rel = None
            try:
                rel = json_path.resolve().relative_to(root)
            except Exception:
                rel = Path(json_path.name)
            base_stem = self._safe_output_stem(rel)
            output_stem = disambiguate_output_stem(
                base_stem, rel.as_posix(), used_stems_lower
            )
            image_path = self._resolve_image_path(data, json_path=json_path)
            if require_image and not image_path and not data.get("imageData"):
                continue

            preset_split = None
            for part in reversed(rel.parts[:-1]):
                split_name = _normalize_split_name(part)
                if split_name:
                    preset_split = split_name
                    break

            items.append(
                Labelme2YoloIOMixin._LabelmeItem(
                    json_path=json_path,
                    image_path=image_path,
                    output_stem=output_stem,
                    preset_split=preset_split,
                    payload=data,
                )
            )
        return items

    @staticmethod
    def _yaml_scalar(value: object) -> str:
        """Return a one-line YAML scalar for user-controlled labels and paths."""
        dumped = yaml.safe_dump(
            [str(value)],
            default_flow_style=True,
            sort_keys=False,
            allow_unicode=True,
        ).strip()
        if dumped.startswith("[") and dumped.endswith("]"):
            return dumped[1:-1].strip() or "''"
        return repr(str(value))

    @staticmethod
    def save_or_copy_image(
        json_data: dict,
        output_stem: str,
        image_dir_path: str,
        target_dir: str,
        json_path: Optional[str] = None,
        source_image_path: Optional[str] = None,
    ) -> str:
        """Save or copy an image into the target YOLO split directory."""
        output_stem = str(output_stem or "").strip() or "image"
        ext = ".png"
        if source_image_path:
            try:
                src_ext = Path(source_image_path).suffix.lower()
                if src_ext in (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".bmp",
                    ".webp",
                    ".tif",
                    ".tiff",
                ):
                    ext = src_ext
            except (TypeError, ValueError, OSError):
                logger.debug(
                    "Ignoring invalid source_image_path suffix for %r",
                    source_image_path,
                    exc_info=True,
                )
        if not source_image_path:
            image_path_field = json_data.get("imagePath")
            if isinstance(image_path_field, str) and image_path_field.strip():
                try:
                    field_ext = Path(image_path_field).suffix.lower()
                    if field_ext in (
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".bmp",
                        ".webp",
                        ".tif",
                        ".tiff",
                    ):
                        ext = field_ext
                except (TypeError, ValueError, OSError):
                    logger.debug(
                        "Ignoring invalid imagePath suffix for %r",
                        image_path_field,
                        exc_info=True,
                    )
        img_name = f"{output_stem}{ext}"
        target_root = (Path(image_dir_path) / target_dir).resolve()
        dst_path = (target_root / img_name).resolve()
        if dst_path != target_root and target_root not in dst_path.parents:
            raise ValueError(f"Unsafe YOLO output image path: {dst_path}")
        img_path = str(dst_path)

        if not os.path.exists(img_path):
            image_data = json_data.get("imageData")
            if image_data:
                from PIL import ImageOps
                from annolid.utils.atomic_io import atomic_save_pil_image

                img = img_b64_to_arr(image_data)
                pil_img = ImageOps.exif_transpose(PIL.Image.fromarray(img))
                if ext in (".jpg", ".jpeg") and pil_img.mode not in ("RGB", "L"):
                    pil_img = pil_img.convert("RGB")
                atomic_save_pil_image(pil_img, dst_path)
            else:
                from annolid.datasets.labelme_collection import IMAGE_EXTENSIONS
                from annolid.utils.atomic_io import install_file

                src_img_path = json_data.get("imagePath") or ""
                candidates = []
                if source_image_path:
                    candidates.append(source_image_path)
                if src_img_path:
                    norm_src = str(src_img_path).strip().replace("\\", "/")
                    if json_path:
                        candidates.append(
                            os.path.join(os.path.dirname(json_path), norm_src)
                        )
                    candidates.append(norm_src)
                chosen = None
                for candidate in candidates:
                    if (
                        candidate
                        and Path(candidate).suffix.lower() in IMAGE_EXTENSIONS
                        and os.path.isfile(candidate)
                    ):
                        chosen = candidate
                        break
                if chosen:
                    install_file(chosen, dst_path, mode="copy", overwrite=False)
        return img_path

    def save_data_yaml(self):
        """Save the dataset information as a portable YAML file."""
        dataset_root = self._dataset_output_dir()
        dataset_root.mkdir(parents=True, exist_ok=True)
        yaml_path = dataset_root / "data.yaml"

        if self.label_to_id_dict:
            names_section = "names:\n"
            for label, label_id in self.label_to_id_dict.items():
                names_section += f"  {label_id}: {self._yaml_scalar(label)}\n"
        else:
            names_section = "names: {}\n"

        # Portable path "." works even if the dataset folder is moved or renamed.
        path_value = "."
        lines = [
            f"path: {self._yaml_scalar(path_value)}\n",
            "train: images/train\n",
            "val: images/val\n",
            "test: images/test\n",
            "\n",
        ]
        if self.annotation_type == "pose" and self.kpt_shape:
            dims = 3 if self.include_visibility else 2
            lines.append(f"kpt_shape: [{self.kpt_shape[0]}, {dims}]\n")
            if self.keypoint_labels_order:
                lines.append("kpt_labels:\n")
                for idx, name in enumerate(self.keypoint_labels_order):
                    lines.append(f"  {idx}: {self._yaml_scalar(name)}\n")

                lines.append("\n")
                lines.append("kpt_names:\n")
                for class_id in sorted(self.label_to_id_dict.values()):
                    lines.append(f"  {class_id}:\n")
                    for name in self.keypoint_labels_order:
                        lines.append(f"    - {self._yaml_scalar(name)}\n")

            flip_idx = None
            nkpt = len(self.keypoint_labels_order)
            if self.pose_schema:
                cand_flip = self.pose_schema.compute_flip_idx(
                    self.keypoint_labels_order
                )
                if (
                    isinstance(cand_flip, list)
                    and len(cand_flip) == nkpt
                    and len(set(cand_flip)) == nkpt
                    and all(
                        0 <= v < nkpt and cand_flip[cand_flip[i]] == i
                        for i, v in enumerate(cand_flip)
                    )
                ):
                    flip_idx = cand_flip
            if flip_idx:
                lines.append("\n")
                lines.append(f"flip_idx: {flip_idx}\n")
            else:
                lines.append(
                    "#(Optional) if the points are symmetric then need flip_idx, like left-right side of human or face. For example if we assume five keypoints of facial landmark: [left eye, right eye, nose, left mouth, right mouth], and the original index is [0, 1, 2, 3, 4], then flip_idx is [1, 0, 2, 4, 3] (just exchange the left-right index, i.e. 0-1 and 3-4, and do not modify others like nose in this example.)\n"
                )
                lines.append(
                    "#flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n"
                )

        lines.append(names_section)
        atomic_write_text(yaml_path, "".join(lines), encoding="utf-8")

    @staticmethod
    def save_yolo_txt_label_file(
        json_name: str,
        label_folder_path: str,
        target_dir: str,
        yolo_objects: List[Tuple[str, List[float]]],
    ) -> None:
        """Atomically save YOLO objects as a text label file in the specified directory."""
        base = str(json_name)
        if base.lower().endswith(".json"):
            base = base[:-5]
        target_root = (Path(label_folder_path) / target_dir).resolve()
        txt_path = (target_root / f"{base}.txt").resolve()
        if txt_path != target_root and target_root not in txt_path.parents:
            raise ValueError(f"Unsafe YOLO label output path: {txt_path}")
        lines = [
            f"{label} {' '.join(str(item) for item in points)}\n"
            for label, points in yolo_objects
        ]
        atomic_write_text(txt_path, "".join(lines), encoding="utf-8")
