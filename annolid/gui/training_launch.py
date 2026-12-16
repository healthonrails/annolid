"""Shared training backend normalization, dataset inspection, and CLI command helpers.

Pure Python + stdlib/YAML/dataset-helper layer with zero heavy ML or Qt
dependencies so lean installs, GUI dialogs, wizards, and mixins can share one
source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import yaml

from annolid.datasets.coco import (
    build_coco_spec_from_dataset_path,
    load_coco_class_names,
    load_coco_keypoint_meta,
)

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)
_VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
)
_MAX_DIR_SCAN_ENTRIES = 25_000

BACKEND_DISPLAY_LABELS: Dict[str, str] = {
    "yolo": "YOLO (Ultralytics)",
    "fast_pose": "Annolid FastPose",
    "dino_kpseg": "DINO KPSEG",
    "maskrcnn": "Mask R-CNN (Torchvision)",
    "keypoint_rcnn": "Keypoint R-CNN (Torchvision)",
    "behavior_classifier": "Behavior Classifier (Video)",
    "tcn_behavior": "TCN Behavior (Pose/CSV)",
    "polygon_classifier": "Polygon Classifier (Tracking)",
}

BACKEND_DIALOG_NAMES: Dict[str, str] = {
    "yolo": "YOLO",
    "fast_pose": "Annolid FastPose",
    "dino_kpseg": "DINO KPSEG",
    "maskrcnn": "MaskRCNN",
    "keypoint_rcnn": "Keypoint RCNN",
    "behavior_classifier": "Behavior Classifier",
    "tcn_behavior": "TCN Behavior",
    "polygon_classifier": "Polygon Classifier",
}

BACKEND_DESCRIPTIONS: Dict[str, str] = {
    "yolo": (
        "Recommended default for detection, instance segmentation, and pose. "
        "Accepts a YOLO data.yaml, a YOLO folder, or a COCO folder."
    ),
    "fast_pose": (
        "High-speed sub-pixel single- & multi-animal pose estimation (FastPose v4 DARK + "
        "SimCC/CenterPose, RepVGG heads, HRNet-W18s/ResNet-18/ShuffleNetV2) with fused CPU INT8 ONNX export. "
        "Accepts LabelMe dirs, COCO keypoints, SLEAP (.slp/.h5), DLC, or annotated videos."
    ),
    "dino_kpseg": (
        "Self-supervised DINO backbone with lightweight pose/keypoint heads. "
        "Great for few-shot keypoint datasets (YOLO pose YAML, LabelMe spec, or COCO keypoints)."
    ),
    "maskrcnn": (
        "Torchvision Mask R-CNN (ResNet-50 FPN) for COCO instance segmentation. "
        "Expects a dataset folder containing train/annotations.json (and optional valid/annotations.json)."
    ),
    "keypoint_rcnn": (
        "Torchvision Keypoint R-CNN (ResNet-50 FPN) for COCO multi-instance pose keypoints. "
        "Expects a dataset folder containing train/annotations.json with categories[*].keypoints."
    ),
    "behavior_classifier": (
        "Video-folder behavior classifier using DINOv3, ResNet-18, or CLIP features. "
        "Expects a folder with one subfolder per behavior class containing labeled video clips."
    ),
    "tcn_behavior": (
        "Frame-level Temporal Convolutional Network (TCN) behavior classifier for pose or tracking feature CSVs. "
        "Expects a TCN YAML config defining train/test sessions and labels."
    ),
    "polygon_classifier": (
        "Polygon tracking behavior classifier (TCN or ConvNet) trained on polygon feature CSVs "
        "or a polygon classifier run_config.yaml."
    ),
}

MASKRCNN_ARCH_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("ResNet-50 FPN v2 (Recommended)", "resnet50_fpn_v2"),
    ("ResNet-50 FPN (Classic)", "resnet50_fpn"),
)

FASTPOSE_BACKBONE_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("HRNet-W18-Small-v2 (Multi/Panoptic Peak, 4.3M)", "hrnet_w18_small_v2"),
    ("ResNet-18 (Balanced Multi / Single Peak, 3.0–3.2M)", "resnet18"),
    ("ShuffleNetV2 (Fastest CPU / Sub-MB INT8, 0.4M)", "shufflenet_v2"),
    ("MobileNetV3-Small (Ultra-Compact CLE+QAT, 0.3M)", "mobilenet_v3_small"),
    ("HRNet-W32 (High-Capacity / Teacher, 29.3M)", "hrnet_w32"),
    ("RepRes (Offline Zero-Download Scratch, 1.8M)", "repres"),
)

FASTPOSE_VARIANT_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("Nano (Fastest)", "nano"),
    ("Small (Recommended)", "small"),
    ("Base (Higher capacity)", "base"),
)

FASTPOSE_MODE_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("Auto-detect", "auto"),
    ("Single-animal", "single"),
    ("Multi-animal", "multi"),
)

FASTPOSE_INPUT_SIZE_CHOICES: Tuple[str, ...] = (
    "256",
    "192",
    "192x256",
    "192x320",
    "224x384",
    "320",
    "384",
)

FASTPOSE_PRESET_SPECS: Dict[str, Dict[str, Any]] = {
    "multi_v4_hrnet": {
        "label": "Multi-Animal — Peak Accuracy v4 (HRNet-W18s s32 + RepVGG)",
        "backbone": "hrnet_w18_small_v2",
        "variant": "small",
        "pretrained": True,
        "mode": "multi",
        "input_size": "192x320",
        "epochs": 25,
        "batch_size": 16,
        "lr": 2.0e-3,
        "export_onnx": True,
    },
    "multi_peak_accuracy": {
        "label": "Multi-Animal — Fast Balanced v4 (ResNet-18 RepVGG)",
        "backbone": "resnet18",
        "variant": "small",
        "pretrained": True,
        "mode": "auto",
        "input_size": "256",
        "epochs": 35,
        "batch_size": 16,
        "lr": 2.0e-3,
        "export_onnx": True,
    },
    "single_v4_accuracy": {
        "label": "Single Animal — Peak Accuracy v4 (ResNet-18 Compact)",
        "backbone": "resnet18",
        "variant": "small",
        "pretrained": True,
        "mode": "single",
        "input_size": "192x256",
        "epochs": 30,
        "batch_size": 16,
        "lr": 2.0e-3,
        "export_onnx": True,
    },
    "single_cpu_fast": {
        "label": "Single Animal — Fastest CPU v4 (ShuffleNetV2 Compact)",
        "backbone": "shufflenet_v2",
        "variant": "nano",
        "pretrained": True,
        "mode": "single",
        "input_size": "192",
        "epochs": 25,
        "batch_size": 16,
        "lr": 2.0e-3,
        "export_onnx": True,
    },
    "insect_compact": {
        "label": "Ultra-Compact Edge — MobileNetV3-Small (CLE+QAT Ready)",
        "backbone": "mobilenet_v3_small",
        "variant": "small",
        "pretrained": True,
        "mode": "single",
        "input_size": "256",
        "epochs": 30,
        "batch_size": 16,
        "lr": 2.0e-3,
        "export_onnx": True,
    },
    "offline_scratch": {
        "label": "Offline Scratch — Zero Downloads (RepRes-nano v4)",
        "backbone": "repres",
        "variant": "nano",
        "pretrained": False,
        "mode": "auto",
        "input_size": "256",
        "epochs": 35,
        "batch_size": 16,
        "lr": 2.5e-3,
        "export_onnx": True,
    },
}

BEHAVIOR_BACKBONE_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("DINOv3 (Recommended)", "dinov3"),
    ("ResNet-18", "resnet18"),
    ("CLIP", "clip"),
)

POLYGON_MODEL_TYPE_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("TCN (Temporal ConvNet)", "tcn"),
    ("ConvNet (Window Classifier)", "convnet"),
)


@dataclass(frozen=True)
class DatasetInspectionResult:
    """Compact inline validation result for non-YOLO training backends."""

    source_path: Path
    resolved_path: Path
    format_kind: str
    task: str
    train_items: int = 0
    val_items: int = 0
    class_names: Tuple[str, ...] = ()
    keypoint_names: Tuple[str, ...] = ()
    issues: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        return len(self.issues) == 0


def normalize_training_backend(name: Optional[str]) -> str:
    """Normalize GUI/wizard/CLI backend labels to canonical backend keys."""
    raw = str(name or "").strip().lower().replace("-", "_")
    mapping = {
        "yolo": "yolo",
        "ultralytics": "yolo",
        "yolo_ultralytics": "yolo",
        "fast_pose": "fast_pose",
        "fastpose": "fast_pose",
        "fast pose": "fast_pose",
        "annolid fastpose": "fast_pose",
        "annolid_fastpose": "fast_pose",
        "annolid fast pose": "fast_pose",
        "annolid_fast_pose": "fast_pose",
        "dino": "dino_kpseg",
        "dino kpseg": "dino_kpseg",
        "dino_kpseg": "dino_kpseg",
        "dinokpseg": "dino_kpseg",
        "maskrcnn": "maskrcnn",
        "mask_rcnn": "maskrcnn",
        "mask r-cnn": "maskrcnn",
        "mask rcnn": "maskrcnn",
        "detectron2": "maskrcnn",
        "maskrcnn_detectron2": "maskrcnn",
        "keypoint rcnn": "keypoint_rcnn",
        "keypoint r-cnn": "keypoint_rcnn",
        "keypoint_rcnn": "keypoint_rcnn",
        "keypointrcnn": "keypoint_rcnn",
        "behavior_classifier": "behavior_classifier",
        "behavior classifier": "behavior_classifier",
        "behavior": "behavior_classifier",
        "video_behavior": "behavior_classifier",
        "tcn_behavior": "tcn_behavior",
        "tcn behavior": "tcn_behavior",
        "tcn": "tcn_behavior",
        "polygon_classifier": "polygon_classifier",
        "polygon classifier": "polygon_classifier",
        "polygon": "polygon_classifier",
        "yolact": "yolact",
    }
    return mapping.get(raw, raw or "yolo")


def backend_to_dialog_algo(backend: Optional[str]) -> str:
    """Map canonical backend key to ``TrainModelDialog.algo`` display string."""
    key = normalize_training_backend(backend)
    return BACKEND_DIALOG_NAMES.get(key, str(backend or "YOLO"))


def resolve_coco_training_dataset_dir(path: str | Path) -> Path:
    """Resolve a user-supplied COCO dataset path to the root dataset directory.

    Torchvision Mask R-CNN and Keypoint R-CNN expect ``<dataset_dir>/train/annotations.json``.
    Users may select:
      - ``<dataset_dir>`` directly (directory containing ``train/annotations.json``),
      - ``<dataset_dir>/train`` or ``<dataset_dir>/valid``,
      - ``<dataset_dir>/train/annotations.json`` or ``<dataset_dir>/valid/annotations.json``,
      - ``<dataset_dir>/annotations/train.json`` or ``<dataset_dir>/annotations``,
      - any config/spec file directly inside ``<dataset_dir>``.
    """
    candidate = Path(str(path or "").strip()).expanduser()
    try:
        resolved = candidate.resolve()
    except OSError:
        resolved = candidate

    if resolved.is_dir():
        if (resolved / "train" / "annotations.json").is_file():
            return resolved
        if (
            resolved.name.lower() in {"train", "valid", "val", "annotations"}
            and (resolved.parent / "train" / "annotations.json").is_file()
        ):
            return resolved.parent
        return resolved

    # File path: walk up if it points inside train/, valid/, or annotations/.
    parent = resolved.parent
    if (
        parent.name.lower() in {"train", "valid", "val", "annotations"}
        and parent.parent != parent
    ):
        if (parent.parent / "train" / "annotations.json").is_file() or (
            resolved.name.lower() in {"annotations.json", "train.json", "val.json"}
        ):
            return parent.parent
    return parent


def inspect_rcnn_dataset(
    path: str | Path,
    *,
    require_keypoints: bool = False,
) -> DatasetInspectionResult:
    """Inspect a COCO dataset directory for Mask R-CNN or Keypoint R-CNN training."""
    raw = str(path or "").strip()
    if not raw:
        return DatasetInspectionResult(
            source_path=Path(),
            resolved_path=Path(),
            format_kind="coco",
            task="keypoint" if require_keypoints else "segmentation",
            issues=("Dataset path is empty.",),
        )

    source = Path(raw).expanduser()
    if not source.exists():
        return DatasetInspectionResult(
            source_path=source,
            resolved_path=source,
            format_kind="coco",
            task="keypoint" if require_keypoints else "segmentation",
            issues=(f"Path not found: {source}",),
        )

    dataset_dir = resolve_coco_training_dataset_dir(source)
    train_json = dataset_dir / "train" / "annotations.json"
    val_json = dataset_dir / "valid" / "annotations.json"
    issues: List[str] = []
    warnings: List[str] = []

    if not train_json.is_file():
        alt_coco = build_coco_spec_from_dataset_path(dataset_dir)
        if alt_coco is not None:
            issues.append(
                "Expected 'train/annotations.json' for Torchvision R-CNN "
                "(found alternate COCO layout; export COCO train/valid or use YOLO/DINO)."
            )
        else:
            issues.append(
                f"Missing required COCO annotations file: {train_json.name} inside train/."
            )
        return DatasetInspectionResult(
            source_path=source,
            resolved_path=dataset_dir,
            format_kind="coco",
            task="keypoint" if require_keypoints else "segmentation",
            issues=tuple(issues),
        )

    train_items = 0
    val_items = 0
    class_names: Tuple[str, ...] = ()
    keypoint_names: Tuple[str, ...] = ()

    try:
        train_payload = json.loads(train_json.read_text(encoding="utf-8"))
        if not isinstance(train_payload, dict):
            issues.append("train/annotations.json must be a JSON object.")
        else:
            train_items = len(train_payload.get("images") or [])
            class_names = tuple(
                name for name in load_coco_class_names(train_json) if name
            )
            kp_meta = load_coco_keypoint_meta(train_json)
            keypoint_names = tuple(
                str(k) for k in (kp_meta.get("keypoint_names") or ()) if str(k).strip()
            )
            if require_keypoints and int(kp_meta.get("num_keypoints") or 0) <= 0:
                issues.append(
                    "Keypoint R-CNN requires COCO categories[*].keypoints in train/annotations.json."
                )
            if train_items == 0:
                issues.append("train/annotations.json contains 0 images.")
            elif train_items < 20:
                warnings.append(
                    f"Small training set ({train_items} images); consider labeling more frames."
                )
    except (OSError, ValueError, TypeError) as exc:
        issues.append(f"Invalid train/annotations.json: {exc}")

    if val_json.is_file():
        try:
            val_payload = json.loads(val_json.read_text(encoding="utf-8"))
            if isinstance(val_payload, dict):
                val_items = len(val_payload.get("images") or [])
        except (OSError, ValueError, TypeError) as exc:
            warnings.append(f"Could not read valid/annotations.json: {exc}")
    else:
        warnings.append("No valid/annotations.json found (validation will be skipped).")

    return DatasetInspectionResult(
        source_path=source,
        resolved_path=dataset_dir,
        format_kind="coco",
        task="keypoint" if require_keypoints else "segmentation",
        train_items=train_items,
        val_items=val_items,
        class_names=class_names,
        keypoint_names=keypoint_names,
        issues=tuple(issues),
        warnings=tuple(warnings),
    )


def _count_split_entries(entry: Any, *, root_dir: Path, data_format: str) -> int:
    if not entry:
        return 0
    if isinstance(entry, (list, tuple)):
        return sum(
            _count_split_entries(item, root_dir=root_dir, data_format=data_format)
            for item in entry
        )
    text = str(entry).strip()
    if not text or text.startswith(("http://", "https://", "rtsp://", "rtmp://")):
        return 0
    if any(ch in text for ch in ("*", "?", "[")):
        return 0
    p = Path(text).expanduser()
    if not p.is_absolute():
        p = root_dir / p
    try:
        if p.is_dir():
            count = 0
            scanned = 0
            want_ext = {".json"} if data_format == "labelme" else _IMAGE_EXTENSIONS
            for item in p.rglob("*"):
                scanned += 1
                if item.suffix.lower() in want_ext:
                    count += 1
                if scanned >= _MAX_DIR_SCAN_ENTRIES:
                    break
            return count
        if p.is_file():
            suffix = p.suffix.lower()
            if suffix in {".txt", ".list", ".jsonl"}:
                return sum(
                    1
                    for line in p.read_text(
                        encoding="utf-8", errors="ignore"
                    ).splitlines()
                    if line.strip()
                )
            if suffix == ".json":
                payload = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and isinstance(
                    payload.get("images"), list
                ):
                    return len(payload["images"])
                return 1
    except (OSError, ValueError, TypeError):
        return 0
    return 0


def inspect_dino_dataset(
    path: str | Path,
    *,
    data_format: str = "auto",
) -> DatasetInspectionResult:
    """Inspect a YOLO pose YAML, LabelMe spec YAML, or COCO keypoints folder/YAML for DINO KPSEG."""
    from annolid.segmentation.dino_kpseg.format_utils import (
        normalize_dino_kpseg_data_format,
    )

    raw = str(path or "").strip()
    if not raw:
        return DatasetInspectionResult(
            source_path=Path(),
            resolved_path=Path(),
            format_kind="unknown",
            task="pose",
            issues=("Dataset path is empty.",),
        )

    target = Path(raw).expanduser()
    if not target.exists():
        return DatasetInspectionResult(
            source_path=target,
            resolved_path=target,
            format_kind="unknown",
            task="pose",
            issues=(f"Dataset path not found: {target}",),
        )

    data_cfg: Dict[str, Any] = {}
    root_dir = target if target.is_dir() else target.parent
    resolved_target = target

    if target.is_dir():
        for yaml_name in ("labelme_spec.yaml", "coco_spec.yaml", "data.yaml"):
            candidate = target / yaml_name
            if candidate.is_file():
                resolved_target = candidate
                break
        if resolved_target.is_dir():
            coco_spec = build_coco_spec_from_dataset_path(target)
            if coco_spec is not None:
                data_cfg = dict(coco_spec)
            else:
                return DatasetInspectionResult(
                    source_path=target,
                    resolved_path=target,
                    format_kind="unknown",
                    task="pose",
                    issues=(
                        "Folder has no labelme_spec.yaml, coco_spec.yaml, data.yaml, "
                        "or recognizable COCO annotations.",
                    ),
                )

    if not data_cfg and resolved_target.is_file():
        try:
            loaded = yaml.safe_load(resolved_target.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError, ValueError) as exc:
            return DatasetInspectionResult(
                source_path=target,
                resolved_path=resolved_target,
                format_kind="unknown",
                task="pose",
                issues=(f"Could not read dataset YAML: {exc}",),
            )
        if not isinstance(loaded, dict):
            return DatasetInspectionResult(
                source_path=target,
                resolved_path=resolved_target,
                format_kind="unknown",
                task="pose",
                issues=("Dataset specification must be a YAML mapping.",),
            )
        data_cfg = dict(loaded)
        if data_cfg.get("path"):
            p = Path(str(data_cfg["path"])).expanduser()
            root_dir = p if p.is_absolute() else (resolved_target.parent / p)
        else:
            root_dir = resolved_target.parent

    fmt = normalize_dino_kpseg_data_format(data_cfg, data_format=data_format)
    issues: List[str] = []
    warnings: List[str] = []

    if fmt in {"yolo", "labelme"} and not data_cfg.get("kpt_shape"):
        issues.append("Pose dataset YAML must define 'kpt_shape' for DINO KPSEG.")
    if fmt == "labelme" and not (
        data_cfg.get("keypoint_names") or data_cfg.get("kpt_names")
    ):
        issues.append("LabelMe spec requires 'keypoint_names' (or 'kpt_names').")

    kp_names: List[str] = []
    raw_kpts = (
        data_cfg.get("keypoint_names")
        or data_cfg.get("kpt_names")
        or data_cfg.get("kpt_labels")
    )
    if isinstance(raw_kpts, dict):
        if 0 in raw_kpts and isinstance(raw_kpts[0], list):
            kp_names = [str(v) for v in raw_kpts[0] if str(v).strip()]
        else:
            kp_names = [str(v) for v in raw_kpts.values() if str(v).strip()]
    elif isinstance(raw_kpts, (list, tuple)):
        kp_names = [str(v) for v in raw_kpts if str(v).strip()]

    if not kp_names and isinstance(data_cfg.get("kpt_shape"), (list, tuple)):
        try:
            nkpt = int(data_cfg["kpt_shape"][0])
            if nkpt > 0:
                kp_names = [f"kp{i}" for i in range(nkpt)]
        except (TypeError, ValueError, IndexError):
            pass

    if fmt == "coco" and not kp_names:
        train_entry = data_cfg.get("train")
        if isinstance(train_entry, str) and train_entry.strip():
            ann_p = Path(train_entry).expanduser()
            if not ann_p.is_absolute():
                ann_p = root_dir / ann_p
            if ann_p.is_file():
                meta = load_coco_keypoint_meta(ann_p)
                kp_names = [
                    str(k) for k in (meta.get("keypoint_names") or ()) if str(k).strip()
                ]
                if int(meta.get("num_keypoints") or 0) <= 0:
                    issues.append("COCO dataset has no keypoints metadata.")

    train_items = _count_split_entries(
        data_cfg.get("train"), root_dir=root_dir, data_format=fmt
    )
    val_items = _count_split_entries(
        data_cfg.get("val"), root_dir=root_dir, data_format=fmt
    )
    if train_items == 0 and not issues:
        warnings.append("Could not verify training item count from split path.")
    elif 0 < train_items < 20:
        warnings.append(
            f"Small training set ({train_items} items); few-shot DINO works well, but more frames improve robustness."
        )

    return DatasetInspectionResult(
        source_path=target,
        resolved_path=resolved_target,
        format_kind=fmt,
        task="pose",
        train_items=train_items,
        val_items=val_items,
        keypoint_names=tuple(kp_names),
        issues=tuple(issues),
        warnings=tuple(warnings),
    )


def normalize_cli_device(device: Optional[str]) -> str:
    """Map GUI device selector values (e.g. '', '0', 'cpu', 'mps') to PyTorch CLI strings."""
    raw = str(device or "").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in {"cpu", "mps", "cuda"} or raw.startswith("cuda:"):
        return raw
    if raw.isdigit():
        return f"cuda:{raw}"
    if "," in raw and all(
        tok.strip().isdigit() for tok in raw.split(",") if tok.strip()
    ):
        first = raw.split(",", 1)[0].strip()
        return f"cuda:{first}"
    return raw


def inspect_fastpose_dataset(path: str | Path) -> DatasetInspectionResult:
    """Inspect a pose source for Annolid FastPose training without heavy ML imports."""
    raw = str(path or "").strip()
    if not raw:
        return DatasetInspectionResult(
            source_path=Path(),
            resolved_path=Path(),
            format_kind="pose",
            task="pose",
            issues=("Pose dataset path is empty.",),
        )

    source = Path(raw).expanduser()
    if not source.exists():
        return DatasetInspectionResult(
            source_path=source,
            resolved_path=source,
            format_kind="pose",
            task="pose",
            issues=(f"Path not found: {source}",),
        )

    resolved = source.resolve()
    issues: List[str] = []
    warnings: List[str] = []
    train_items = 0
    keypoint_names: Tuple[str, ...] = ()
    format_kind = "pose"

    if resolved.is_file():
        suffix = resolved.suffix.lower()
        if suffix in _VIDEO_EXTENSIONS:
            format_kind = "annotated_video"
            sib_ndjson = resolved.parent / f"{resolved.stem}_annotations.ndjson"
            sib_dir = resolved.with_suffix("")
            has_ndjson = sib_ndjson.is_file()
            has_json_dir = sib_dir.is_dir() and any(sib_dir.glob("*.json"))
            if not has_ndjson and not has_json_dir:
                issues.append(
                    "Video has no sibling LabelMe annotations folder or *_annotations.ndjson."
                )
            elif has_json_dir:
                train_items = _count_split_entries(
                    str(sib_dir), root_dir=sib_dir, data_format="labelme"
                )
        elif suffix in {".slp", ".h5"}:
            format_kind = "sleap" if suffix == ".slp" else "sleap_or_dlc_h5"
        elif suffix == ".csv":
            format_kind = "dlc_or_tracking_csv"
            try:
                with resolved.open("r", encoding="utf-8-sig", errors="replace") as fh:
                    head = [fh.readline() for _ in range(5)]
                first_cells = [line.split(",", 1)[0].strip().lower() for line in head]
                is_dlc = (
                    len(first_cells) >= 3
                    and first_cells[0] == "scorer"
                    and (
                        (first_cells[1] == "bodyparts" and first_cells[2] == "coords")
                        or (
                            len(first_cells) >= 4
                            and first_cells[1] in ("individuals", "animals", "animal")
                            and first_cells[2] == "bodyparts"
                            and first_cells[3] == "coords"
                        )
                    )
                )
                header_tokens = {
                    tok.strip().lower() for tok in (head[0].split(",") if head else [])
                }
                is_tracking = {"frame_number", "instance_name"}.issubset(
                    header_tokens
                ) and (
                    {"cx", "cy"}.issubset(header_tokens)
                    or {"cx_tracked", "cy_tracked"}.issubset(header_tokens)
                    or {"x1", "y1", "x2", "y2"}.issubset(header_tokens)
                )
                if is_dlc:
                    format_kind = "deeplabcut_csv"
                elif is_tracking:
                    format_kind = "annolid_tracking_csv"
                else:
                    issues.append(
                        "CSV header does not match DeepLabCut (scorer/bodyparts/coords) "
                        "or Annolid pose tracking CSV format."
                    )
            except OSError as exc:
                issues.append(f"Could not read CSV file: {exc}")
        elif suffix == ".json":
            try:
                payload = json.loads(resolved.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError) as exc:
                issues.append(f"Could not parse JSON file: {exc}")
                payload = {}
            if isinstance(payload, dict) and {
                "images",
                "annotations",
                "categories",
            }.issubset(payload.keys()):
                format_kind = "coco"
                train_items = len(payload.get("images") or ())
                kp_names, _ = load_coco_keypoint_meta(resolved)
                keypoint_names = tuple(kp_names)
                if not keypoint_names:
                    issues.append(
                        "COCO JSON has no categories[*].keypoints for FastPose training."
                    )
            elif isinstance(payload, dict) and "shapes" in payload:
                format_kind = "labelme_json"
                train_items = 1
            elif not issues:
                issues.append(
                    "JSON file is neither a COCO keypoints file nor a LabelMe annotation."
                )
        elif suffix in {".yaml", ".yml"}:
            try:
                spec = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError) as exc:
                issues.append(f"Could not parse YAML file: {exc}")
                spec = {}
            if not isinstance(spec, dict):
                issues.append("YAML file must be a mapping.")
            elif spec.get("train"):
                train_entry = spec["train"]
                if isinstance(train_entry, list) and train_entry:
                    train_entry = train_entry[0]
                cand = Path(str(train_entry)).expanduser()
                if not cand.is_absolute():
                    cand = (resolved.parent / cand).resolve()
                if cand.is_dir() and (
                    any(cand.glob("*.json")) or any(cand.glob("*_annotations.ndjson"))
                ):
                    format_kind = "labelme_spec"
                    train_items = _count_split_entries(
                        str(cand), root_dir=cand, data_format="labelme"
                    )
                    raw_kps = spec.get("keypoint_names") or spec.get("kpt_names") or []
                    if isinstance(raw_kps, dict):
                        raw_kps = [raw_kps[k] for k in sorted(raw_kps)]
                    if isinstance(raw_kps, list):
                        keypoint_names = tuple(
                            str(k) for k in raw_kps if str(k).strip()
                        )
                else:
                    issues.append(
                        "FastPose accepts LabelMe dirs/specs, COCO keypoints JSON/folders, "
                        "SLEAP (.slp/.h5), DeepLabCut (CSV/H5/project), or annotated videos "
                        "(for YOLO pose data.yaml, use YOLO or DINO KPSEG)."
                    )
            elif not issues:
                issues.append(
                    "YAML file does not specify a LabelMe pose training split."
                )
        else:
            issues.append(
                f"Unsupported FastPose input '{resolved.name}'. Choose a LabelMe folder, "
                "COCO keypoints JSON/folder, SLEAP (.slp/.h5), DLC CSV/H5, or annotated video."
            )
    else:
        # Directory input: LabelMe dir, DLC training project, or COCO folder
        if (
            (resolved / "labeled-data").is_dir()
            or any(resolved.glob("CollectedData_*.csv"))
            or any(resolved.glob("CollectedData_*.h5"))
        ):
            format_kind = "deeplabcut_training"
        elif any(resolved.glob("*_annotations.ndjson")) or any(resolved.glob("*.json")):
            format_kind = "labelme_dir"
            train_items = _count_split_entries(
                str(resolved), root_dir=resolved, data_format="labelme"
            )
        elif (resolved / "train" / "annotations.json").is_file():
            coco_res = inspect_rcnn_dataset(resolved, require_keypoints=True)
            return DatasetInspectionResult(
                source_path=source,
                resolved_path=resolved / "train" / "annotations.json",
                format_kind="coco",
                task="pose",
                train_items=coco_res.train_items,
                val_items=coco_res.val_items,
                class_names=coco_res.class_names,
                keypoint_names=coco_res.keypoint_names,
                issues=coco_res.issues,
                warnings=coco_res.warnings,
            )
        else:
            issues.append(
                "Folder does not contain LabelMe JSONs, *_annotations.ndjson, "
                "COCO train/annotations.json, or DeepLabCut labeled-data."
            )

    return DatasetInspectionResult(
        source_path=source,
        resolved_path=resolved,
        format_kind=format_kind,
        task="pose",
        train_items=train_items,
        keypoint_names=keypoint_names,
        issues=tuple(issues),
        warnings=tuple(warnings),
    )


def inspect_behavior_video_folder(path: str | Path) -> DatasetInspectionResult:
    """Inspect a labeled video-class directory for Behavior Classifier training."""
    raw = str(path or "").strip()
    if not raw:
        return DatasetInspectionResult(
            source_path=Path(),
            resolved_path=Path(),
            format_kind="video_folder",
            task="behavior_classification",
            issues=("Labeled video folder path is empty.",),
        )
    source = Path(raw).expanduser()
    if not source.exists():
        return DatasetInspectionResult(
            source_path=source,
            resolved_path=source,
            format_kind="video_folder",
            task="behavior_classification",
            issues=(f"Path not found: {source}",),
        )
    resolved = source.resolve()
    if not resolved.is_dir():
        return DatasetInspectionResult(
            source_path=source,
            resolved_path=resolved,
            format_kind="video_folder",
            task="behavior_classification",
            issues=(
                "Behavior Classifier requires a directory with one subfolder per behavior class.",
            ),
        )

    class_names: List[str] = []
    total_videos = 0
    paired_csv_videos = 0
    scanned = 0
    issues: List[str] = []
    warnings: List[str] = []
    format_kind = "video_folder"
    try:
        # 1. Check paired video + <stem>.csv layout (recursively, bounded)
        for item in sorted(resolved.rglob("*")):
            scanned += 1
            if item.is_file() and item.suffix.lower() in _VIDEO_EXTENSIONS:
                if item.with_suffix(".csv").is_file():
                    paired_csv_videos += 1
            if scanned >= _MAX_DIR_SCAN_ENTRIES:
                break

        if paired_csv_videos > 0:
            format_kind = "video_csv_pairs"
            total_videos = paired_csv_videos
        else:
            scanned = 0
            for child in sorted(resolved.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                cls_count = 0
                for item in child.rglob("*"):
                    scanned += 1
                    if item.is_file() and item.suffix.lower() in _VIDEO_EXTENSIONS:
                        cls_count += 1
                    if scanned >= _MAX_DIR_SCAN_ENTRIES:
                        break
                if cls_count > 0:
                    class_names.append(child.name)
                    total_videos += cls_count
                if scanned >= _MAX_DIR_SCAN_ENTRIES:
                    break
    except OSError as exc:
        issues.append(f"Could not inspect video folder: {exc}")

    if not issues:
        if total_videos == 0:
            issues.append(
                "No labeled videos found (expected <folder>/<class_name>/*.mp4 or paired <video> + <video>.csv files)."
            )
        elif format_kind == "video_folder" and len(class_names) < 2:
            warnings.append(
                "Only 1 behavior class subfolder found; add at least 2 classes for classification."
            )

    return DatasetInspectionResult(
        source_path=source,
        resolved_path=resolved,
        format_kind=format_kind,
        task="behavior_classification",
        train_items=total_videos,
        class_names=tuple(class_names),
        issues=tuple(issues),
        warnings=tuple(warnings),
    )


def inspect_tcn_behavior_config(path: str | Path) -> DatasetInspectionResult:
    """Inspect a TCN behavior YAML configuration file."""
    raw = str(path or "").strip()
    if not raw:
        return DatasetInspectionResult(
            source_path=Path(),
            resolved_path=Path(),
            format_kind="tcn_yaml",
            task="tcn_behavior",
            issues=("TCN behavior YAML config path is empty.",),
        )
    source = Path(raw).expanduser()
    if not source.exists():
        return DatasetInspectionResult(
            source_path=source,
            resolved_path=source,
            format_kind="tcn_yaml",
            task="tcn_behavior",
            issues=(f"Config file not found: {source}",),
        )
    resolved = source.resolve()
    if not resolved.is_file() or resolved.suffix.lower() not in {".yaml", ".yml"}:
        return DatasetInspectionResult(
            source_path=source,
            resolved_path=resolved,
            format_kind="tcn_yaml",
            task="tcn_behavior",
            issues=(
                "TCN Behavior expects a YAML config file (.yaml / .yml) with 'sessions'.",
            ),
        )

    issues: List[str] = []
    warnings: List[str] = []
    train_sessions = 0
    val_sessions = 0
    labels: List[str] = []
    try:
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        return DatasetInspectionResult(
            source_path=source,
            resolved_path=resolved,
            format_kind="tcn_yaml",
            task="tcn_behavior",
            issues=(f"Could not parse TCN YAML config: {exc}",),
        )

    if not isinstance(payload, dict):
        issues.append("TCN config must be a YAML mapping.")
    else:
        sessions = payload.get("sessions")
        if not isinstance(sessions, list) or not sessions:
            issues.append("TCN config must define a non-empty 'sessions' list.")
        else:
            for sess in sessions:
                if not isinstance(sess, dict):
                    continue
                split = str(sess.get("split") or "train").strip().lower()
                if split == "train":
                    train_sessions += 1
                else:
                    val_sessions += 1
            if train_sessions == 0:
                issues.append(
                    "TCN config needs at least one session with split: train."
                )
            if val_sessions == 0:
                warnings.append(
                    "No test/val sessions defined; evaluation metrics will be skipped."
                )
        raw_labels = payload.get("labels")
        if isinstance(raw_labels, list):
            labels = [str(v) for v in raw_labels if str(v).strip()]

    return DatasetInspectionResult(
        source_path=source,
        resolved_path=resolved,
        format_kind="tcn_yaml",
        task="tcn_behavior",
        train_items=train_sessions,
        val_items=val_sessions,
        class_names=tuple(labels),
        issues=tuple(issues),
        warnings=tuple(warnings),
    )


def inspect_polygon_classifier_input(
    path: str | Path,
    *,
    test_csv: Optional[str | Path] = None,
    require_test_csv: bool = True,
) -> DatasetInspectionResult:
    """Inspect a Polygon Classifier run_config.yaml or train feature CSV."""
    raw = str(path or "").strip()
    if not raw:
        return DatasetInspectionResult(
            source_path=Path(),
            resolved_path=Path(),
            format_kind="polygon",
            task="polygon_classifier",
            issues=("Provide a polygon run_config.yaml or train feature CSV.",),
        )
    source = Path(raw).expanduser()
    if not source.exists():
        return DatasetInspectionResult(
            source_path=source,
            resolved_path=source,
            format_kind="polygon",
            task="polygon_classifier",
            issues=(f"Path not found: {source}",),
        )
    resolved = source.resolve()
    issues: List[str] = []
    warnings: List[str] = []
    train_items = 0
    val_items = 0

    if resolved.is_file() and resolved.suffix.lower() in {".yaml", ".yml"}:
        format_kind = "run_config"
        try:
            payload = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            issues.append(f"Could not parse YAML config: {exc}")
            payload = {}
        if not isinstance(payload, dict):
            issues.append("Run config must be a YAML mapping.")
        elif not any(
            payload.get(k)
            for k in ("train_csv", "train_video", "train_videos", "test_csv", "data")
        ):
            warnings.append(
                "YAML does not declare train_csv or train_video keys; verify keys match polygon_classifier."
            )
    elif resolved.is_file() and resolved.suffix.lower() == ".csv":
        format_kind = "csv"
        try:
            with resolved.open("r", encoding="utf-8", errors="replace") as fh:
                line_count = sum(1 for _ in fh)
            train_items = max(0, line_count - 1)
            if train_items == 0:
                issues.append("Training CSV has no data rows.")
        except OSError as exc:
            issues.append(f"Could not read CSV file: {exc}")
        if test_csv and str(test_csv).strip():
            tc = Path(str(test_csv).strip()).expanduser()
            if not tc.is_file():
                issues.append(f"Test CSV not found: {tc}")
            else:
                try:
                    with tc.open("r", encoding="utf-8", errors="replace") as fh:
                        val_items = max(0, sum(1 for _ in fh) - 1)
                except OSError:
                    val_items = 0
        else:
            msg = (
                "Polygon Classifier requires a Test CSV when training from a Train CSV "
                "(select Test CSV or provide a run_config.yaml)."
            )
            if require_test_csv:
                issues.append(msg)
            else:
                warnings.append(msg)
    else:
        format_kind = "polygon"
        issues.append(
            "Polygon Classifier expects a run_config.yaml or a train feature .csv "
            "(or open Polygon Classifier Workbench to generate CSVs from labeled videos)."
        )

    return DatasetInspectionResult(
        source_path=source,
        resolved_path=resolved,
        format_kind=format_kind,
        task="polygon_classifier",
        train_items=train_items,
        val_items=val_items,
        issues=tuple(issues),
        warnings=tuple(warnings),
    )


def format_dataset_inspection_summary(result: Optional[DatasetInspectionResult]) -> str:
    """Format a ``DatasetInspectionResult`` into a concise one-line status string."""
    if result is None:
        return ""
    if not result.is_valid:
        return "Dataset check: " + "; ".join(result.issues[:2])

    parts = [f"Format: {result.format_kind.upper()}"]
    if result.train_items:
        parts.append(f"Train: {result.train_items}")
    if result.val_items:
        parts.append(f"Val: {result.val_items}")
    if result.class_names:
        preview = ", ".join(result.class_names[:4])
        if len(result.class_names) > 4:
            preview += f", +{len(result.class_names) - 4} more"
        parts.append(f"Classes ({len(result.class_names)}): {preview}")
    if result.keypoint_names:
        parts.append(f"Keypoints: {len(result.keypoint_names)}")
    summary = "  •  ".join(parts)
    if result.warnings:
        summary += f"  ({result.warnings[0]})"
    return summary


def resolve_annolid_run_argv_prefix() -> List[str]:
    """Return an executable argv prefix for ``annolid-run`` with Python module fallback."""
    cli_bin = shutil.which("annolid-run")
    if cli_bin:
        return [cli_bin]
    python_exe = str(sys.executable or "").strip()
    if python_exe:
        return [python_exe, "-m", "annolid.engine.cli"]
    return ["annolid-run"]


def build_maskrcnn_train_command(
    *,
    dataset_dir: str | Path,
    output_dir: str | Path,
    max_iterations: int = 2000,
    batch_size: int = 8,
    weights: Optional[str] = None,
    base_lr: Optional[float] = None,
    score_threshold: Optional[float] = None,
    checkpoint_period: Optional[int] = None,
    model_arch: Optional[str] = None,
    num_workers: int = 0,
    cli_prefix: Optional[List[str]] = None,
) -> List[str]:
    """Build the ``annolid-run train maskrcnn_detectron2`` CLI argument list."""
    prefix = list(cli_prefix) if cli_prefix else resolve_annolid_run_argv_prefix()
    resolved_ds = resolve_coco_training_dataset_dir(dataset_dir)
    resolved_out = Path(output_dir).expanduser().resolve()
    cmd = [
        *prefix,
        "train",
        "maskrcnn_detectron2",
        f"--dataset-dir={resolved_ds}",
        f"--max-iterations={int(max_iterations)}",
        f"--batch-size={int(batch_size)}",
        f"--output-dir={resolved_out}",
        f"--num-workers={int(num_workers)}",
    ]
    if weights and str(weights).strip():
        cmd.append(f"--weights={Path(str(weights).strip()).expanduser().resolve()}")
    if base_lr is not None and float(base_lr) > 0:
        cmd.append(f"--base-lr={float(base_lr)}")
    if score_threshold is not None and 0.0 < float(score_threshold) < 1.0:
        cmd.append(f"--score-threshold={float(score_threshold)}")
    if checkpoint_period is not None and int(checkpoint_period) > 0:
        cmd.append(f"--checkpoint-period={int(checkpoint_period)}")
    if model_arch and str(model_arch).strip():
        cmd.append(f"--model-arch={str(model_arch).strip()}")
    return cmd


def build_keypoint_rcnn_train_command(
    *,
    dataset_dir: str | Path,
    output_dir: str | Path,
    max_iterations: int = 2000,
    batch_size: int = 2,
    weights: Optional[str] = None,
    base_lr: Optional[float] = None,
    score_threshold: Optional[float] = None,
    checkpoint_period: Optional[int] = None,
    num_workers: int = 0,
    cli_prefix: Optional[List[str]] = None,
) -> List[str]:
    """Build the ``annolid-run train keypoint_rcnn`` CLI argument list."""
    prefix = list(cli_prefix) if cli_prefix else resolve_annolid_run_argv_prefix()
    resolved_ds = resolve_coco_training_dataset_dir(dataset_dir)
    resolved_out = Path(output_dir).expanduser().resolve()
    cmd = [
        *prefix,
        "train",
        "keypoint_rcnn",
        f"--dataset-dir={resolved_ds}",
        f"--max-iterations={int(max_iterations)}",
        f"--batch-size={int(batch_size)}",
        f"--output-dir={resolved_out}",
        f"--num-workers={int(num_workers)}",
    ]
    if weights and str(weights).strip():
        cmd.append(f"--weights={Path(str(weights).strip()).expanduser().resolve()}")
    if base_lr is not None and float(base_lr) > 0:
        cmd.append(f"--base-lr={float(base_lr)}")
    if score_threshold is not None and 0.0 < float(score_threshold) < 1.0:
        cmd.append(f"--score-threshold={float(score_threshold)}")
    if checkpoint_period is not None and int(checkpoint_period) > 0:
        cmd.append(f"--checkpoint-period={int(checkpoint_period)}")
    return cmd


def build_fastpose_train_command(
    *,
    data_path: str | Path,
    output_dir: str | Path,
    preset: Optional[str] = None,
    backbone: str = "resnet18",
    variant: str = "small",
    mode: str = "auto",
    input_size: str = "256",
    epochs: int = 35,
    batch_size: int = 16,
    lr: float = 2.0e-3,
    device: Optional[str] = "auto",
    pretrained: bool = True,
    export_onnx: bool = True,
    seed: int = 42,
    pose_schema: Optional[str] = None,
    cli_prefix: Optional[List[str]] = None,
) -> List[str]:
    """Build the ``annolid-run train fast_pose`` CLI argument list."""
    prefix = list(cli_prefix) if cli_prefix else resolve_annolid_run_argv_prefix()
    resolved_data = Path(data_path).expanduser().resolve()
    resolved_out = Path(output_dir).expanduser().resolve()
    cmd = [
        *prefix,
        "train",
        "fast_pose",
        f"--data={resolved_data}",
        f"--output={resolved_out}",
    ]
    preset_key = str(preset or "").strip()
    if preset_key and preset_key != "custom" and preset_key in FASTPOSE_PRESET_SPECS:
        cmd.append(f"--preset={preset_key}")
    cmd.extend(
        [
            f"--backbone={str(backbone or 'resnet18').strip().lower()}",
            f"--variant={str(variant or 'small').strip().lower()}",
            f"--mode={str(mode or 'auto').strip().lower()}",
            f"--input-size={str(input_size or '256').strip()}",
            f"--epochs={max(1, int(epochs))}",
            f"--batch={max(1, int(batch_size))}",
            f"--lr={float(lr)}",
            f"--device={normalize_cli_device(device)}",
            f"--seed={int(seed)}",
        ]
    )
    if pretrained:
        cmd.append("--pretrained")
    elif preset_key and preset_key in FASTPOSE_PRESET_SPECS:
        cmd.append("--no-pretrained")
    if not export_onnx:
        cmd.append("--no-onnx")
    if pose_schema and str(pose_schema).strip():
        cmd.append(
            f"--pose-schema={Path(str(pose_schema).strip()).expanduser().resolve()}"
        )
    return cmd


def build_behavior_classifier_train_command(
    *,
    video_folder: str | Path,
    output_dir: str | Path,
    feature_backbone: str = "dinov3",
    epochs: int = 10,
    batch_size: int = 1,
    learning_rate: float = 1e-3,
    validation_split: float = 0.2,
    dinov3_model_name: Optional[str] = None,
    unfreeze_dinov3: bool = False,
    transformer_dim: Optional[int] = None,
    feature_dim: Optional[int] = None,
    device: Optional[str] = None,
    cli_prefix: Optional[List[str]] = None,
) -> List[str]:
    """Build the ``annolid-run train behavior_classifier`` CLI argument list."""
    prefix = list(cli_prefix) if cli_prefix else resolve_annolid_run_argv_prefix()
    resolved_videos = Path(video_folder).expanduser().resolve()
    resolved_out = Path(output_dir).expanduser().resolve()
    cmd = [
        *prefix,
        "train",
        "behavior_classifier",
        f"--video-folder={resolved_videos}",
        f"--checkpoint-dir={resolved_out}",
        f"--tensorboard-log-dir={resolved_out / 'tensorboard'}",
        f"--feature-backbone={str(feature_backbone or 'dinov3').strip().lower()}",
        f"--epochs={max(1, int(epochs))}",
        f"--batch-size={max(1, int(batch_size))}",
        f"--learning-rate={float(learning_rate)}",
        f"--validation-split={float(validation_split)}",
        "--num-workers=0",
    ]
    if dinov3_model_name and str(dinov3_model_name).strip():
        cmd.append(f"--dinov3-model-name={str(dinov3_model_name).strip()}")
    if unfreeze_dinov3:
        cmd.append("--unfreeze-dinov3")
    if transformer_dim is not None and int(transformer_dim) > 0:
        cmd.append(f"--transformer-dim={int(transformer_dim)}")
    if feature_dim is not None and int(feature_dim) > 0:
        cmd.append(f"--feature-dim={int(feature_dim)}")
    norm_dev = normalize_cli_device(device)
    if norm_dev and norm_dev != "auto":
        cmd.append(f"--device={norm_dev}")
    return cmd


def build_tcn_behavior_train_command(
    *,
    config_path: str | Path,
    output_dir: str | Path,
    checkpoint_name: str = "best_model.pt",
    epochs: Optional[int] = None,
    device: Optional[str] = None,
    cli_prefix: Optional[List[str]] = None,
) -> List[str]:
    """Build the ``annolid-run train tcn_behavior`` CLI argument list."""
    prefix = list(cli_prefix) if cli_prefix else resolve_annolid_run_argv_prefix()
    resolved_cfg = Path(config_path).expanduser().resolve()
    resolved_out = Path(output_dir).expanduser().resolve()
    cmd = [
        *prefix,
        "train",
        "tcn_behavior",
        f"--config={resolved_cfg}",
        f"--output-dir={resolved_out}",
        f"--checkpoint-name={str(checkpoint_name or 'best_model.pt').strip()}",
    ]
    if epochs is not None and int(epochs) > 0:
        cmd.append(f"--epochs={int(epochs)}")
    norm_dev = normalize_cli_device(device)
    if norm_dev:
        cmd.append(f"--device={norm_dev}")
    return cmd


def build_polygon_classifier_train_command(
    *,
    input_path: str | Path,
    output_dir: str | Path,
    model_type: str = "tcn",
    test_csv: Optional[str | Path] = None,
    run_name: str = "exp",
    num_epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    window_size: Optional[int] = None,
    hidden_dim: Optional[int] = None,
    num_residual_blocks: Optional[int] = None,
    kernel_size: Optional[int] = None,
    dropout: Optional[float] = None,
    device: Optional[str] = None,
    use_output_dir_directly: bool = True,
    cli_prefix: Optional[List[str]] = None,
) -> List[str]:
    """Build the ``annolid-run train polygon_classifier`` CLI argument list."""
    prefix = list(cli_prefix) if cli_prefix else resolve_annolid_run_argv_prefix()
    resolved_in = Path(input_path).expanduser().resolve()
    resolved_out = Path(output_dir).expanduser().resolve()
    cmd = [*prefix, "train", "polygon_classifier"]
    if resolved_in.suffix.lower() in {".yaml", ".yml"}:
        cmd.append(f"--run-config={resolved_in}")
    else:
        cmd.append(f"--train-csv={resolved_in}")
        if test_csv and str(test_csv).strip():
            cmd.append(
                f"--test-csv={Path(str(test_csv).strip()).expanduser().resolve()}"
            )
    cmd.extend(
        [
            f"--output-dir={resolved_out}",
            f"--model-type={str(model_type or 'tcn').strip().lower()}",
            f"--run-name={str(run_name or 'exp').strip()}",
        ]
    )
    if use_output_dir_directly:
        cmd.append("--no-run-subdir")
    if num_epochs is not None and int(num_epochs) > 0:
        cmd.append(f"--num-epochs={int(num_epochs)}")
    if batch_size is not None and int(batch_size) > 0:
        cmd.append(f"--batch-size={int(batch_size)}")
    if learning_rate is not None and float(learning_rate) > 0:
        cmd.append(f"--learning-rate={float(learning_rate)}")
    if window_size is not None and int(window_size) > 0:
        cmd.append(f"--window-size={int(window_size)}")
    if hidden_dim is not None and int(hidden_dim) > 0:
        cmd.append(f"--hidden-dim={int(hidden_dim)}")
    if num_residual_blocks is not None and int(num_residual_blocks) > 0:
        cmd.append(f"--num-residual-blocks={int(num_residual_blocks)}")
    if kernel_size is not None and int(kernel_size) > 0:
        cmd.append(f"--kernel-size={int(kernel_size)}")
    if dropout is not None and 0.0 <= float(dropout) < 1.0:
        cmd.append(f"--dropout={float(dropout)}")
    norm_dev = normalize_cli_device(device)
    if norm_dev and norm_dev != "auto":
        cmd.append(f"--device={norm_dev}")
    return cmd


def detect_project_training_dataset(window: Any) -> Optional[str]:
    """Best-effort detection of a trainable dataset path from the active GUI window."""
    if window is None:
        return None
    video_file = str(getattr(window, "video_file", "") or "").strip()
    if video_file:
        stem_dir = Path(video_file).with_suffix("")
        for candidate in (
            stem_dir / "data.yaml",
            stem_dir / "YOLO_dataset" / "data.yaml",
            stem_dir / "labelme_spec.yaml",
            stem_dir / "coco_spec.yaml",
        ):
            if candidate.is_file():
                return str(candidate)
        if (stem_dir / "train" / "annotations.json").is_file():
            return str(stem_dir)

    for attr in ("annotation_dir", "video_results_folder"):
        raw_dir = str(getattr(window, attr, "") or "").strip()
        if not raw_dir:
            continue
        folder = Path(raw_dir)
        if not folder.is_dir():
            continue
        for candidate in (
            folder / "data.yaml",
            folder / "YOLO_dataset" / "data.yaml",
            folder / "labelme_spec.yaml",
            folder / "coco_spec.yaml",
        ):
            if candidate.is_file():
                return str(candidate)
        if (folder / "train" / "annotations.json").is_file():
            return str(folder)
    return None


__all__ = [
    "BACKEND_DESCRIPTIONS",
    "BACKEND_DIALOG_NAMES",
    "BACKEND_DISPLAY_LABELS",
    "BEHAVIOR_BACKBONE_CHOICES",
    "DatasetInspectionResult",
    "FASTPOSE_BACKBONE_CHOICES",
    "FASTPOSE_INPUT_SIZE_CHOICES",
    "FASTPOSE_MODE_CHOICES",
    "FASTPOSE_PRESET_SPECS",
    "FASTPOSE_VARIANT_CHOICES",
    "MASKRCNN_ARCH_CHOICES",
    "POLYGON_MODEL_TYPE_CHOICES",
    "backend_to_dialog_algo",
    "build_behavior_classifier_train_command",
    "build_fastpose_train_command",
    "build_keypoint_rcnn_train_command",
    "build_maskrcnn_train_command",
    "build_polygon_classifier_train_command",
    "build_tcn_behavior_train_command",
    "detect_project_training_dataset",
    "format_dataset_inspection_summary",
    "inspect_behavior_video_folder",
    "inspect_dino_dataset",
    "inspect_fastpose_dataset",
    "inspect_polygon_classifier_input",
    "inspect_rcnn_dataset",
    "inspect_tcn_behavior_config",
    "normalize_cli_device",
    "normalize_training_backend",
    "resolve_annolid_run_argv_prefix",
    "resolve_coco_training_dataset_dir",
]
