from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import yaml

from annolid.datasets.coco import (
    build_coco_spec_from_dataset_path,
    infer_coco_task,
    materialize_coco_spec_as_yolo,
)
from annolid.datasets.importers.deeplabcut_training_data import (
    DeepLabCutTrainingImportConfig,
)
from annolid.datasets.labelme_collection import (
    DEFAULT_LABEL_INDEX_DIRNAME,
    DEFAULT_LABEL_INDEX_NAME,
    generate_labelme_spec_and_splits,
    index_labelme_dataset,
    infer_split_pairs_from_sources,
    is_labeled_labelme_json,
    iter_labelme_json_files,
    resolve_image_path,
)
from annolid.services.export import (
    build_yolo_dataset_from_index,
    import_deeplabcut_dataset,
    import_sleap_dataset,
)
from annolid.utils.annotation_store import load_labelme_json

from .common import (
    _is_within_root,
    _normalize_allowed_read_roots,
    _resolve_read_path,
    _resolve_write_path,
)
from .function_base import FunctionTool


def _read_yaml_dict(path: Path) -> dict[str, object]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML object in {path}")
    return payload


def _resolve_yaml_output_path(
    raw_output: str,
    *,
    default_path: Path,
    allowed_dir: Path | None,
) -> Path:
    if not str(raw_output or "").strip():
        return _resolve_write_path(str(default_path), allowed_dir=allowed_dir)
    resolved = _resolve_write_path(raw_output, allowed_dir=allowed_dir)
    if resolved.exists() and resolved.is_dir():
        return resolved / default_path.name
    if resolved.suffix.lower() in {".yml", ".yaml"}:
        return resolved
    return resolved / default_path.name


def _infer_coco_payload(dataset_root: Path) -> dict[str, object] | None:
    payload = build_coco_spec_from_dataset_path(dataset_root)
    if payload is None or not isinstance(payload, dict):
        return None
    return payload


def _infer_coco_task(payload: dict[str, object], *, config_path: Path) -> str | None:
    try:
        return infer_coco_task(config_path=config_path, payload=payload)
    except Exception:
        return None


def _find_trainable_specs(
    dataset_root: Path,
    *,
    allowed_read_roots: Sequence[Path] | None = None,
) -> dict[str, str]:
    specs: dict[str, str] = {}
    labelme_spec = dataset_root / "labelme_spec.yaml"
    if labelme_spec.exists():
        resolved = _validate_read_path_in_roots(
            labelme_spec, allowed_read_roots, context="LabelMe spec"
        )
        specs["labelme_spec"] = str(resolved)
    coco_spec = dataset_root / "coco_spec.yaml"
    if coco_spec.exists():
        resolved = _validate_read_path_in_roots(
            coco_spec, allowed_read_roots, context="COCO spec"
        )
        specs["coco_spec"] = str(resolved)
    data_yaml = dataset_root / "data.yaml"
    data_yaml_resolved: Path | None = None
    if data_yaml.exists():
        data_yaml_resolved = _validate_read_path_in_roots(
            data_yaml, allowed_read_roots, context="YOLO data.yaml"
        )
        specs["data_yaml"] = str(data_yaml_resolved)
    for candidate in sorted(dataset_root.rglob("data.yaml")):
        resolved_cand = _validate_read_path_in_roots(
            candidate, allowed_read_roots, context="Nested YOLO data.yaml"
        )
        if data_yaml_resolved is not None and resolved_cand == data_yaml_resolved:
            continue
        specs.setdefault("nested_data_yaml", str(resolved_cand))
        break
    return specs


def _detect_external_dataset_kinds(dataset_root: Path) -> list[str]:
    root = Path(dataset_root).expanduser().resolve()
    kinds: list[str] = []
    labeled_data = root / "labeled-data"
    if labeled_data.exists() and (
        any(labeled_data.rglob("CollectedData_*.csv"))
        or any(labeled_data.rglob("CollectedData_*.h5"))
    ):
        kinds.append("deeplabcut")
    if (
        any(root.rglob("*.slp"))
        or any(root.rglob("*.pkg.slp"))
        or any(root.rglob("*.analysis.h5"))
    ):
        kinds.append("sleap")
    coco_payload = _infer_coco_payload(root)
    annotations_dir = root / "annotations"
    if annotations_dir.exists():
        if any(annotations_dir.glob("instances_*.json")):
            kinds.append("coco_instances")
        if any(annotations_dir.glob("person_keypoints_*.json")):
            kinds.append("coco_keypoints")
    if coco_payload is not None and not any(kind.startswith("coco_") for kind in kinds):
        kinds.append("coco")
    return kinds


def _recommend_models_from_summary(
    *,
    shape_counts: dict[str, int],
    external_kinds: Sequence[str],
    coco_task: str | None,
    yolo_cfg: dict[str, object] | None,
    labelme_cfg: dict[str, object] | None,
) -> list[dict[str, str]]:
    recommendations: list[dict[str, str]] = []
    has_points = bool(shape_counts.get("point"))
    if labelme_cfg:
        recommendations.append(
            {
                "model": "dino_kpseg",
                "task": "keypoint_segmentation",
                "reason": "LabelMe pose spec is available for DinoKPSEG training.",
            }
        )
        recommendations.append(
            {
                "model": "fast_pose",
                "task": "pose",
                "reason": "LabelMe pose spec can train Annolid FastPose directly with fused ONNX export.",
            }
        )
    if "coco_keypoints" in external_kinds or coco_task == "pose":
        recommendations.append(
            {
                "model": "dino_kpseg",
                "task": "keypoint_segmentation",
                "reason": "COCO pose datasets can train DinoKPSEG through a COCO spec.",
            }
        )
        recommendations.append(
            {
                "model": "fast_pose",
                "task": "pose",
                "reason": "COCO pose datasets can train Annolid FastPose directly for sub-pixel pose and ONNX export.",
            }
        )
        recommendations.append(
            {
                "model": "yolo",
                "task": "pose",
                "reason": "COCO pose datasets can be materialized into a YOLO pose dataset.",
            }
        )
        recommendations.append(
            {
                "model": "keypoint_rcnn",
                "task": "pose",
                "reason": "COCO keypoint annotations are compatible with keypoint detection workflows.",
            }
        )
    elif coco_task == "seg":
        recommendations.append(
            {
                "model": "yolo",
                "task": "segmentation",
                "reason": "COCO instance segmentation datasets can be materialized into a YOLO segmentation dataset.",
            }
        )
        recommendations.append(
            {
                "model": "maskrcnn_detectron2",
                "task": "segmentation",
                "reason": "COCO instance annotations are compatible with Detectron2/Mask R-CNN workflows.",
            }
        )
    elif "coco_instances" in external_kinds or coco_task == "detect":
        recommendations.append(
            {
                "model": "yolo",
                "task": "detection",
                "reason": "COCO detection datasets can be materialized into a YOLO detection dataset.",
            }
        )
        recommendations.append(
            {
                "model": "maskrcnn_detectron2",
                "task": "segmentation",
                "reason": "COCO instance annotations are compatible with Detectron2/Mask R-CNN workflows.",
            }
        )
    if yolo_cfg is not None:
        kpt_shape = yolo_cfg.get("kpt_shape")
        if isinstance(kpt_shape, (list, tuple)) and len(kpt_shape) >= 2:
            recommendations.append(
                {
                    "model": "fast_pose",
                    "task": "pose",
                    "reason": "YOLO pose data.yaml with kpt_shape can train Annolid FastPose directly.",
                }
            )
            recommendations.append(
                {
                    "model": "yolo",
                    "task": "pose",
                    "reason": "YOLO pose data.yaml is available with kpt_shape.",
                }
            )
            recommendations.append(
                {
                    "model": "keypoint_rcnn",
                    "task": "pose",
                    "reason": "Pose dataset metadata is present and can support keypoint models.",
                }
            )
        else:
            shape_task = "segmentation" if shape_counts.get("polygon") else "detection"
            recommendations.append(
                {
                    "model": "yolo",
                    "task": shape_task,
                    "reason": "YOLO data.yaml is available for direct training.",
                }
            )
    elif "deeplabcut" in external_kinds:
        recommendations.append(
            {
                "model": "fast_pose",
                "task": "pose",
                "reason": "DeepLabCut training data can train Annolid FastPose directly or after LabelMe import.",
            }
        )
        recommendations.append(
            {
                "model": "dino_kpseg",
                "task": "keypoint_segmentation",
                "reason": "DeepLabCut training data can be imported into LabelMe pose annotations for DinoKPSEG training.",
            }
        )
        recommendations.append(
            {
                "model": "yolo",
                "task": "pose",
                "reason": "DeepLabCut training data can be imported, indexed, and exported into a YOLO pose dataset.",
            }
        )
    elif "sleap" in external_kinds:
        recommendations.append(
            {
                "model": "fast_pose",
                "task": "pose",
                "reason": "SLEAP (.slp/.pkg.slp/.analysis.h5) pose files can train Annolid FastPose directly or after LabelMe import.",
            }
        )
        recommendations.append(
            {
                "model": "dino_kpseg",
                "task": "keypoint_segmentation",
                "reason": "SLEAP (.slp/.pkg.slp/.analysis.h5) pose files can be imported into LabelMe annotations + PoseSchema for DinoKPSEG training.",
            }
        )
        recommendations.append(
            {
                "model": "yolo",
                "task": "pose",
                "reason": "SLEAP pose files can be imported, indexed, and exported into a YOLO pose dataset.",
            }
        )
    elif has_points:
        recommendations.append(
            {
                "model": "fast_pose",
                "task": "pose",
                "reason": "Raw LabelMe folder contains point annotations and can train Annolid FastPose directly.",
            }
        )
        recommendations.append(
            {
                "model": "dino_kpseg",
                "task": "keypoint_segmentation",
                "reason": "Raw LabelMe folder contains point annotations but still needs a spec file.",
            }
        )
        recommendations.append(
            {
                "model": "yolo",
                "task": "pose",
                "reason": "Raw LabelMe folder contains point annotations and can be exported to YOLO pose format.",
            }
        )
    elif shape_counts.get("polygon"):
        recommendations.append(
            {
                "model": "yolo",
                "task": "segmentation",
                "reason": "Raw LabelMe folder contains polygon annotations and can be exported to YOLO segmentation format.",
            }
        )
    return recommendations


def _validate_read_path_in_roots(
    candidate: Path,
    allowed_read_roots: Sequence[Path] | None,
    *,
    context: str,
) -> Path:
    resolved = Path(candidate).expanduser().resolve()
    if not allowed_read_roots:
        return resolved
    if not any(_is_within_root(resolved, root) for root in allowed_read_roots):
        allowed_text = ", ".join(str(r) for r in allowed_read_roots)
        raise PermissionError(
            f"{context} ({resolved}) resolves outside allowed roots ({allowed_text})"
        )
    return resolved


def _validate_coco_payload_in_roots(
    payload: dict[str, Any],
    *,
    spec_dir: Path,
    allowed_read_roots: Sequence[Path] | None,
) -> None:
    if not allowed_read_roots:
        return
    raw_base = str(payload.get("path") or "").strip()
    if raw_base:
        base_cand = Path(raw_base).expanduser()
        base_root = (
            base_cand.resolve()
            if base_cand.is_absolute()
            else (spec_dir / base_cand).resolve()
        )
        _validate_read_path_in_roots(
            base_root, allowed_read_roots, context="COCO dataset path"
        )
    else:
        base_root = spec_dir.resolve()
    raw_img_root = str(payload.get("image_root") or payload.get("images") or "").strip()
    if raw_img_root:
        img_cand = Path(raw_img_root).expanduser()
        img_root = (
            img_cand.resolve()
            if img_cand.is_absolute()
            else (base_root / img_cand).resolve()
        )
        _validate_read_path_in_roots(
            img_root, allowed_read_roots, context="COCO image_root"
        )
    for split in ("train", "val", "test"):
        val = payload.get(split)
        if not val:
            continue
        entries = val if isinstance(val, (list, tuple)) else [val]
        for entry in entries:
            if not isinstance(entry, str) or not entry.strip():
                continue
            cand = Path(entry.strip()).expanduser()
            resolved = (
                cand.resolve() if cand.is_absolute() else (base_root / cand).resolve()
            )
            _validate_read_path_in_roots(
                resolved, allowed_read_roots, context=f"COCO {split} split"
            )


def _validate_labelme_folder_images_in_roots(
    root: Path,
    *,
    allowed_read_roots: Sequence[Path] | None,
) -> None:
    if not allowed_read_roots:
        return
    for store_path in sorted(root.rglob("*_annotations.ndjson")):
        if store_path.is_file() or store_path.is_symlink():
            _validate_read_path_in_roots(
                store_path, allowed_read_roots, context="AnnotationStore"
            )
    for json_path in iter_labelme_json_files(root, recursive=True):
        _validate_read_path_in_roots(
            json_path, allowed_read_roots, context="LabelMe annotation"
        )
        try:
            payload = load_labelme_json(json_path)
        except Exception:
            payload = None
        payload_dict = payload if isinstance(payload, dict) else None
        image_path = resolve_image_path(json_path, payload=payload_dict)
        if image_path is not None and Path(image_path).exists():
            _validate_read_path_in_roots(
                Path(image_path), allowed_read_roots, context="LabelMe imagePath"
            )


def _validate_sleap_external_videos_in_roots(
    sleap_file: Path,
    *,
    allowed_read_roots: Sequence[Path] | None,
) -> None:
    """Validate external video paths embedded inside a SLEAP ``.slp`` before reading frames."""
    if not allowed_read_roots:
        return
    try:
        from annolid.annotation.pose_interop.sleap import (
            SleapH5Reader,
            detect_sleap_h5_kind,
        )

        kind = detect_sleap_h5_kind(sleap_file)
        if kind != "slp":
            return
        with SleapH5Reader(sleap_file) as reader:
            raw_videos = reader._read_video_metadata_entries()
    except Exception:
        return

    for entry in raw_videos:
        if not isinstance(entry, dict):
            continue
        backend = entry.get("backend")
        if not isinstance(backend, dict):
            continue
        raw_fn = str(backend.get("filename") or "").strip()
        if not raw_fn or raw_fn == ".":
            continue
        cand = Path(raw_fn).expanduser()
        resolved = (
            cand.resolve()
            if cand.is_absolute()
            else (sleap_file.parent / cand).resolve()
        )
        _validate_read_path_in_roots(
            resolved, allowed_read_roots, context="SLEAP embedded video path"
        )


def inspect_dataset_folder(
    dataset_root: Path,
    *,
    allowed_read_roots: Sequence[Path] | None = None,
) -> dict[str, object]:
    root = Path(dataset_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a dataset folder, got: {root}")

    if allowed_read_roots:
        _validate_read_path_in_roots(root, allowed_read_roots, context="Dataset folder")
        for store_path in sorted(root.rglob("*_annotations.ndjson")):
            if store_path.is_file() or store_path.is_symlink():
                _validate_read_path_in_roots(
                    store_path, allowed_read_roots, context="AnnotationStore"
                )

    trainable_specs = _find_trainable_specs(root, allowed_read_roots=allowed_read_roots)
    labelme_cfg = None
    if "labelme_spec" in trainable_specs:
        try:
            labelme_cfg = _read_yaml_dict(Path(trainable_specs["labelme_spec"]))
        except Exception:
            labelme_cfg = None
    yolo_cfg = None
    yolo_cfg_path = trainable_specs.get("data_yaml") or trainable_specs.get(
        "nested_data_yaml"
    )
    if yolo_cfg_path:
        try:
            yolo_cfg = _read_yaml_dict(Path(yolo_cfg_path))
        except Exception:
            yolo_cfg = None
    coco_cfg = None
    coco_cfg_path = trainable_specs.get("coco_spec")
    if coco_cfg_path:
        try:
            coco_cfg = _read_yaml_dict(Path(coco_cfg_path))
        except Exception:
            coco_cfg = None
    else:
        coco_cfg = _infer_coco_payload(root)
    if coco_cfg is not None and allowed_read_roots:
        _validate_coco_payload_in_roots(
            coco_cfg,
            spec_dir=Path(coco_cfg_path).parent if coco_cfg_path else root,
            allowed_read_roots=allowed_read_roots,
        )
    inferred_coco_task = (
        _infer_coco_task(
            coco_cfg,
            config_path=Path(coco_cfg_path)
            if coco_cfg_path
            else root / "coco_spec.yaml",
        )
        if coco_cfg is not None
        else None
    )

    external_kinds = _detect_external_dataset_kinds(root)
    labelme_pairs: list[tuple[Path, Path]] = []
    labeled_pairs: list[tuple[Path, Path]] = []
    shape_counts: dict[str, int] = {}
    shape_sample_limit = 200
    sampled_files = 0
    for json_path in iter_labelme_json_files(root, recursive=True):
        if allowed_read_roots:
            _validate_read_path_in_roots(
                json_path, allowed_read_roots, context="LabelMe annotation"
            )
        try:
            payload = load_labelme_json(json_path)
        except Exception:
            payload = None
        payload_dict = payload if isinstance(payload, dict) else None
        image_path = resolve_image_path(json_path, payload=payload_dict)
        if image_path is None or not Path(image_path).exists():
            continue
        if allowed_read_roots:
            _validate_read_path_in_roots(
                Path(image_path), allowed_read_roots, context="LabelMe imagePath"
            )
        pair = (Path(json_path), Path(image_path))
        labelme_pairs.append(pair)
        if is_labeled_labelme_json(json_path, payload=payload_dict):
            labeled_pairs.append(pair)
        if sampled_files < shape_sample_limit and payload_dict is not None:
            sampled_files += 1
            shapes = payload_dict.get("shapes")
            if isinstance(shapes, list):
                for shape in shapes:
                    if not isinstance(shape, dict):
                        continue
                    shape_type = (
                        str(shape.get("shape_type") or "polygon").strip().lower()
                        or "polygon"
                    )
                    shape_counts[shape_type] = shape_counts.get(shape_type, 0) + 1

    labelme_jsons = [pair[0] for pair in labelme_pairs]
    inferred_splits = (
        infer_split_pairs_from_sources(labelme_pairs, sources=[root])
        if labelme_pairs
        else {}
    )

    dataset_kinds: list[str] = []
    if labelme_jsons:
        dataset_kinds.append("labelme")
    dataset_kinds.extend(kind for kind in external_kinds if kind not in dataset_kinds)
    if yolo_cfg is not None:
        dataset_kinds.append("yolo")
    if coco_cfg is not None:
        dataset_kinds.append("coco_spec" if coco_cfg_path else "coco")
    if labelme_cfg is not None:
        dataset_kinds.append("labelme_spec")

    has_saved_trainable_spec = bool(labelme_cfg or yolo_cfg or coco_cfg_path)
    ready_for_training = has_saved_trainable_spec
    next_actions: list[str] = []
    if not has_saved_trainable_spec and "deeplabcut" in external_kinds:
        next_actions.append(
            "Run annolid_dataset_prepare with mode=deeplabcut_import to convert DeepLabCut training data into LabelMe plus an Annolid index."
        )
    if not has_saved_trainable_spec and "sleap" in external_kinds:
        next_actions.append(
            "Run annolid_dataset_prepare with mode=sleap_import to convert SLEAP (.slp/.pkg.slp/.analysis.h5) files into LabelMe JSON + PoseSchema."
        )
    if coco_cfg is not None and not coco_cfg_path:
        next_actions.append(
            "Run annolid_dataset_prepare with mode=coco_spec to write a reusable COCO spec YAML for training."
        )
        next_actions.append(
            "DinoKPSEG training can also auto-stage an inferred COCO spec when you call annolid_train_start with dataset_folder."
        )
        next_actions.append(
            "For YOLO training from COCO, run annolid_dataset_prepare with mode=coco_to_yolo first."
        )
    if not has_saved_trainable_spec and labelme_jsons:
        if shape_counts.get("point"):
            next_actions.append(
                "Run annolid_dataset_prepare with mode=labelme_spec to generate LabelMe train/val/test spec files."
            )
            next_actions.append(
                "Run annolid_dataset_prepare with mode=yolo_from_labelme to export a YOLO pose dataset."
            )
        else:
            next_actions.append(
                "Run annolid_dataset_prepare with mode=yolo_from_labelme to export a YOLO dataset from LabelMe annotations."
            )
    if ready_for_training:
        next_actions.append(
            "Use annolid_train_start with dataset_folder set to this path to auto-resolve the trainable dataset config."
        )

    return {
        "dataset_root": str(root),
        "dataset_kinds": dataset_kinds,
        "trainable_specs": trainable_specs,
        "ready_for_training": ready_for_training,
        "inferred_formats": ["coco"]
        if coco_cfg is not None and not coco_cfg_path
        else [],
        "external_formats": external_kinds,
        "labelme": {
            "json_files": len(labelme_jsons),
            "labeled_pairs": len(labeled_pairs),
            "shape_type_counts": shape_counts,
            "inferred_split_counts": {
                "train": len(inferred_splits.get("train", [])),
                "val": len(inferred_splits.get("val", [])),
                "test": len(inferred_splits.get("test", [])),
            }
            if inferred_splits
            else {},
        },
        "labelme_spec": {
            "path": trainable_specs.get("labelme_spec"),
            "kpt_shape": labelme_cfg.get("kpt_shape") if labelme_cfg else None,
            "keypoint_names": list(labelme_cfg.get("keypoint_names", []))
            if isinstance(labelme_cfg.get("keypoint_names"), list)
            else [],
        }
        if labelme_cfg
        else None,
        "coco_spec": {
            "path": coco_cfg_path,
            "format": coco_cfg.get("format") if coco_cfg else None,
            "task": (inferred_coco_task),
            "train": coco_cfg.get("train") if coco_cfg else None,
            "val": coco_cfg.get("val") if coco_cfg else None,
            "test": coco_cfg.get("test") if coco_cfg else None,
        }
        if coco_cfg
        else None,
        "yolo": {
            "path": yolo_cfg_path,
            "kpt_shape": yolo_cfg.get("kpt_shape") if yolo_cfg else None,
            "train": yolo_cfg.get("train") if yolo_cfg else None,
            "val": yolo_cfg.get("val") if yolo_cfg else None,
            "test": yolo_cfg.get("test") if yolo_cfg else None,
            "names": yolo_cfg.get("names") if yolo_cfg else None,
        }
        if yolo_cfg is not None
        else None,
        "recommended_models": _recommend_models_from_summary(
            shape_counts=shape_counts,
            external_kinds=external_kinds,
            coco_task=inferred_coco_task,
            yolo_cfg=yolo_cfg,
            labelme_cfg=labelme_cfg,
        ),
        "next_actions": next_actions,
    }


class AnnolidDatasetInspectTool(FunctionTool):
    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = (
            Path(allowed_dir).expanduser().resolve()
            if allowed_dir is not None
            else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._allowed_dir,
            allowed_read_roots,
        )

    @property
    def name(self) -> str:
        return "annolid_dataset_inspect"

    @property
    def description(self) -> str:
        return (
            "Inspect a dataset folder, detect whether it already contains a trainable "
            "spec such as data.yaml, labelme_spec.yaml, or coco_spec.yaml, summarize "
            "raw datasets, and recommend the next training-preparation step."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "dataset_folder": {"type": "string", "minLength": 1},
            },
            "required": ["dataset_folder"],
        }

    async def execute(self, dataset_folder: str, **kwargs: Any) -> str:
        del kwargs
        try:
            root = _resolve_read_path(
                dataset_folder,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            report = inspect_dataset_folder(
                root,
                allowed_read_roots=(self._allowed_read_roots or None),
            )
            return json.dumps({"ok": True, "dataset": report}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


class AnnolidDatasetPrepareTool(FunctionTool):
    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = (
            Path(allowed_dir).expanduser().resolve()
            if allowed_dir is not None
            else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._allowed_dir,
            allowed_read_roots,
        )

    @property
    def name(self) -> str:
        return "annolid_dataset_prepare"

    @property
    def description(self) -> str:
        return (
            "Prepare a dataset folder for training. Supports generating a LabelMe "
            "spec with train/val/test splits, inferring a COCO spec, importing "
            "DeepLabCut data, or exporting datasets into YOLO format."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "dataset_folder": {"type": "string", "minLength": 1},
                "mode": {
                    "type": "string",
                    "enum": [
                        "labelme_spec",
                        "yolo_from_labelme",
                        "deeplabcut_import",
                        "sleap_import",
                        "coco_spec",
                        "coco_to_yolo",
                    ],
                },
                "allow_mutation": {"type": "boolean"},
                "val_size": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "test_size": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "seed": {"type": "integer"},
                "keypoint_names": {"type": "array", "items": {"type": "string"}},
                "kpt_dims": {"type": "integer", "enum": [2, 3]},
                "task": {
                    "type": "string",
                    "enum": ["auto", "detect", "segmentation", "pose"],
                },
                "dataset_name": {"type": "string"},
                "output_dir": {"type": "string"},
                "include_empty": {"type": "boolean"},
                "group_by_source": {"type": "boolean"},
                "pose_schema_path": {"type": "string"},
                "labeled_data": {"type": "string"},
                "instance_label": {"type": "string"},
                "overwrite": {"type": "boolean"},
                "write_pose_schema": {"type": "boolean"},
                "pose_schema_out": {"type": "string"},
                "pose_schema_preset": {"type": "string"},
                "instance_separator": {"type": "string"},
                "write_index": {"type": "boolean"},
                "index_file": {"type": "string"},
            },
            "required": ["dataset_folder", "mode"],
        }

    async def execute(
        self,
        dataset_folder: str,
        mode: str,
        allow_mutation: bool = False,
        val_size: float = 0.1,
        test_size: float = 0.0,
        seed: int = 0,
        keypoint_names: list[str] | None = None,
        kpt_dims: int = 3,
        task: str = "auto",
        dataset_name: str = "YOLO_dataset",
        output_dir: str = "",
        include_empty: bool = False,
        group_by_source: bool = False,
        pose_schema_path: str = "",
        labeled_data: str = "labeled-data",
        instance_label: str = "mouse",
        overwrite: bool = False,
        write_pose_schema: bool = True,
        pose_schema_out: str = "",
        pose_schema_preset: str = "mouse",
        instance_separator: str = "_",
        write_index: bool = True,
        index_file: str = "",
        **kwargs: Any,
    ) -> str:
        del kwargs
        if not allow_mutation:
            return json.dumps(
                {
                    "ok": False,
                    "error": (
                        "Preparing a dataset modifies files. Retry with "
                        "allow_mutation=true only when that is intended."
                    ),
                    "dataset_folder": dataset_folder,
                    "mode": mode,
                },
                ensure_ascii=False,
            )
        try:
            root = _resolve_read_path(
                dataset_folder,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            mode_name = str(mode or "").strip().lower()
            enforced_read_roots = self._allowed_read_roots or None
            if mode_name == "labelme_spec":
                _validate_labelme_folder_images_in_roots(
                    root,
                    allowed_read_roots=enforced_read_roots,
                )
                spec_root = (
                    _resolve_write_path(output_dir, allowed_dir=self._allowed_dir)
                    if str(output_dir or "").strip()
                    else _resolve_write_path(str(root), allowed_dir=self._allowed_dir)
                )
                result = generate_labelme_spec_and_splits(
                    sources=[root],
                    dataset_root=spec_root,
                    recursive=True,
                    include_empty=bool(include_empty),
                    val_size=float(val_size),
                    test_size=float(test_size),
                    seed=int(seed),
                    keypoint_names=[
                        str(name).strip()
                        for name in (keypoint_names or [])
                        if str(name).strip()
                    ]
                    or None,
                    kpt_dims=int(kpt_dims) if kpt_dims is not None else 3,
                    infer_flip_idx=True,
                    source="annolid_bot",
                )
            elif mode_name == "yolo_from_labelme":
                _validate_labelme_folder_images_in_roots(
                    root,
                    allowed_read_roots=enforced_read_roots,
                )
                destination = (
                    _resolve_write_path(output_dir, allowed_dir=self._allowed_dir)
                    if str(output_dir or "").strip()
                    else _resolve_write_path(str(root), allowed_dir=self._allowed_dir)
                )
                resolved_pose_schema: Path | None = None
                if str(pose_schema_path or "").strip():
                    resolved_pose_schema = _resolve_read_path(
                        pose_schema_path,
                        allowed_dir=self._allowed_dir,
                        allowed_read_roots=self._allowed_read_roots,
                    )
                if str(index_file or "").strip():
                    raw_index = Path(index_file).expanduser()
                    index_candidate = (
                        raw_index
                        if raw_index.is_absolute()
                        else destination / raw_index
                    )
                    resolved_index_file = _resolve_write_path(
                        str(index_candidate), allowed_dir=self._allowed_dir
                    )
                else:
                    index_base = (
                        root
                        if (
                            self._allowed_dir is None
                            or _is_within_root(root, self._allowed_dir)
                        )
                        else destination
                    )
                    resolved_index_file = _resolve_write_path(
                        str(
                            index_base
                            / DEFAULT_LABEL_INDEX_DIRNAME
                            / DEFAULT_LABEL_INDEX_NAME
                        ),
                        allowed_dir=self._allowed_dir,
                    )
                index_summary = index_labelme_dataset(
                    [root],
                    index_file=resolved_index_file,
                    recursive=True,
                    include_empty=bool(include_empty),
                    dedupe=True,
                    source="annolid_bot",
                )
                dims_val = int(kpt_dims) if kpt_dims is not None else 3
                export_summary = build_yolo_dataset_from_index(
                    index_file=resolved_index_file,
                    output_dir=destination,
                    dataset_name=str(dataset_name or "YOLO_dataset").strip()
                    or "YOLO_dataset",
                    val_size=float(val_size),
                    test_size=float(test_size),
                    task=str(task or "auto").strip().lower() or "auto",
                    include_empty=bool(include_empty),
                    include_visibility=(dims_val == 3),
                    pose_schema_path=resolved_pose_schema,
                    group_by_source=bool(group_by_source),
                    seed=int(seed) if seed is not None else 0,
                    overwrite=bool(overwrite),
                    allowed_read_roots=enforced_read_roots,
                )
                result = {
                    "index_file": str(resolved_index_file.resolve()),
                    "index_summary": index_summary,
                    **export_summary,
                }
            elif mode_name == "deeplabcut_import":
                writable_root = _resolve_write_path(
                    str(root), allowed_dir=self._allowed_dir
                )
                labeled_raw = Path(str(labeled_data or "labeled-data")).expanduser()
                labeled_candidate = (
                    labeled_raw
                    if labeled_raw.is_absolute()
                    else writable_root / labeled_raw
                )
                labeled_root_resolved = _resolve_write_path(
                    str(labeled_candidate), allowed_dir=self._allowed_dir
                )
                schema_raw = (
                    Path(pose_schema_out).expanduser()
                    if str(pose_schema_out or "").strip()
                    else labeled_root_resolved / "pose_schema.json"
                )
                schema_candidate = (
                    schema_raw
                    if schema_raw.is_absolute()
                    else writable_root / schema_raw
                )
                schema_out_path = _resolve_write_path(
                    str(schema_candidate), allowed_dir=self._allowed_dir
                )
                idx_raw = (
                    Path(index_file).expanduser()
                    if str(index_file or "").strip()
                    else Path(DEFAULT_LABEL_INDEX_DIRNAME) / DEFAULT_LABEL_INDEX_NAME
                )
                idx_candidate = (
                    idx_raw if idx_raw.is_absolute() else writable_root / idx_raw
                )
                resolved_index_file = _resolve_write_path(
                    str(idx_candidate), allowed_dir=self._allowed_dir
                )
                import_summary = import_deeplabcut_dataset(
                    DeepLabCutTrainingImportConfig(
                        source_dir=writable_root,
                        labeled_data_root=labeled_root_resolved,
                        instance_label=str(instance_label or "mouse"),
                        overwrite=bool(overwrite),
                        recursive=True,
                    ),
                    write_pose_schema=bool(write_pose_schema),
                    pose_schema_out=schema_out_path,
                    pose_schema_preset=str(pose_schema_preset or "mouse"),
                    instance_separator=str(instance_separator or "_"),
                    allowed_read_roots=enforced_read_roots,
                )
                if write_index:
                    index_summary = index_labelme_dataset(
                        sources=[labeled_root_resolved],
                        index_file=resolved_index_file,
                        recursive=True,
                        include_empty=False,
                        dedupe=True,
                        source="annolid_bot",
                    )
                    result = {
                        **import_summary,
                        "index_file": str(resolved_index_file.resolve()),
                        "index_summary": index_summary,
                    }
                else:
                    result = import_summary
            elif mode_name == "sleap_import":
                sleap_candidates = sorted(
                    list(root.rglob("*.pkg.slp"))
                    + [
                        p
                        for p in root.rglob("*.slp")
                        if not p.name.lower().endswith(".pkg.slp")
                    ]
                    + list(root.rglob("*.analysis.h5"))
                )
                if not sleap_candidates:
                    raise FileNotFoundError(
                        f"No SLEAP (.slp, .pkg.slp, .analysis.h5) file found under {root}"
                    )
                sleap_file = _resolve_read_path(
                    str(sleap_candidates[0]),
                    allowed_dir=self._allowed_dir,
                    allowed_read_roots=self._allowed_read_roots,
                )
                _validate_sleap_external_videos_in_roots(
                    sleap_file, allowed_read_roots=enforced_read_roots
                )
                default_out = root / f"{sleap_file.stem.replace('.pkg', '')}_labelme"
                dest_dir = (
                    _resolve_write_path(output_dir, allowed_dir=self._allowed_dir)
                    if str(output_dir or "").strip()
                    else _resolve_write_path(
                        str(default_out), allowed_dir=self._allowed_dir
                    )
                )
                import_summary = import_sleap_dataset(
                    sleap_file,
                    dest_dir,
                    save_frames=True,
                    overwrite=bool(overwrite),
                )
                if write_index:
                    idx_raw = (
                        Path(index_file).expanduser()
                        if str(index_file or "").strip()
                        else Path(DEFAULT_LABEL_INDEX_DIRNAME)
                        / DEFAULT_LABEL_INDEX_NAME
                    )
                    idx_candidate = (
                        idx_raw if idx_raw.is_absolute() else dest_dir / idx_raw
                    )
                    resolved_index_file = _resolve_write_path(
                        str(idx_candidate), allowed_dir=self._allowed_dir
                    )
                    index_summary = index_labelme_dataset(
                        sources=[dest_dir],
                        index_file=resolved_index_file,
                        recursive=True,
                        include_empty=False,
                        dedupe=True,
                        source="annolid_bot",
                    )
                    result = {
                        **import_summary,
                        "index_file": str(resolved_index_file.resolve()),
                        "index_summary": index_summary,
                    }
                else:
                    result = import_summary
            elif mode_name == "coco_spec":
                from annolid.utils.atomic_io import atomic_write_text

                payload = build_coco_spec_from_dataset_path(root)
                if payload is None:
                    raise ValueError(
                        "Could not infer a COCO dataset layout from dataset_folder."
                    )
                if enforced_read_roots:
                    _validate_coco_payload_in_roots(
                        payload,
                        spec_dir=root,
                        allowed_read_roots=enforced_read_roots,
                    )
                spec_out = _resolve_yaml_output_path(
                    output_dir,
                    default_path=root / "coco_spec.yaml",
                    allowed_dir=self._allowed_dir,
                )
                spec_out.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(
                    spec_out,
                    yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                result = {
                    "spec_path": str(spec_out.resolve()),
                    "task": infer_coco_task(
                        config_path=spec_out,
                        payload=payload,
                    ),
                }
            elif mode_name == "coco_to_yolo":
                result = self._execute_coco_to_yolo(
                    root=root,
                    output_dir=output_dir,
                    val_size=val_size,
                    seed=seed,
                    task=task,
                    overwrite=overwrite,
                    enforced_read_roots=enforced_read_roots,
                )
            else:
                raise ValueError(f"Unsupported mode: {mode!r}")
            return json.dumps(
                {
                    "ok": True,
                    "dataset_folder": str(root),
                    "mode": mode_name,
                    "result": result,
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "dataset_folder": dataset_folder,
                    "mode": mode,
                },
                ensure_ascii=False,
            )

    def _execute_coco_to_yolo(
        self,
        *,
        root: Path,
        output_dir: str,
        val_size: float | None,
        seed: int | None,
        task: str,
        overwrite: bool,
        enforced_read_roots: Sequence[Path] | None,
    ) -> dict[str, str]:
        from annolid.utils.atomic_io import atomic_write_text

        payload = build_coco_spec_from_dataset_path(root)
        if payload is None:
            raise ValueError(
                "Could not infer a COCO dataset layout from dataset_folder."
            )
        if enforced_read_roots:
            _validate_coco_payload_in_roots(
                payload,
                spec_dir=root,
                allowed_read_roots=enforced_read_roots,
            )
        if val_size is not None and float(val_size) >= 0.0:
            payload["val_split"] = float(val_size)
        if seed is not None:
            payload["val_seed"] = int(seed)
        destination = (
            _resolve_write_path(output_dir, allowed_dir=self._allowed_dir)
            if str(output_dir or "").strip()
            else _resolve_write_path(
                str(root / "YOLO_dataset"), allowed_dir=self._allowed_dir
            )
        )
        dest_resolved = destination.resolve()
        root_resolved = root.resolve()
        if dest_resolved == root_resolved or dest_resolved in root_resolved.parents:
            raise ValueError(
                f"Refusing to materialize YOLO dataset into source COCO root or ancestor: {dest_resolved}"
            )
        if dest_resolved.exists() and not overwrite and any(dest_resolved.iterdir()):
            raise FileExistsError(
                f"Output directory already exists and is non-empty (overwrite=False): {dest_resolved}"
            )
        root_is_writable = self._allowed_dir is None or _is_within_root(
            root_resolved, self._allowed_dir
        )
        if root_is_writable:
            spec_path = _resolve_write_path(
                str(root_resolved / "coco_spec.yaml"),
                allowed_dir=self._allowed_dir,
            )
        else:
            spec_path = _resolve_write_path(
                str(dest_resolved.parent / f"{dest_resolved.name}_coco_spec.yaml"),
                allowed_dir=self._allowed_dir,
            )
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        effective_spec_path = spec_path
        if overwrite or not spec_path.exists():
            atomic_write_text(
                spec_path,
                yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        else:
            try:
                existing_spec = _read_yaml_dict(spec_path)
            except Exception:
                existing_spec = {}
            merged_spec = dict(existing_spec) if existing_spec else dict(payload)
            changed = False
            if (
                "val_split" in payload
                and merged_spec.get("val_split") != payload["val_split"]
            ):
                merged_spec["val_split"] = payload["val_split"]
                changed = True
            if (
                "val_seed" in payload
                and merged_spec.get("val_seed") != payload["val_seed"]
            ):
                merged_spec["val_seed"] = payload["val_seed"]
                changed = True
            if changed:
                effective_spec_path = _resolve_write_path(
                    str(dest_resolved.parent / f"{dest_resolved.name}_coco_spec.yaml"),
                    allowed_dir=self._allowed_dir,
                )
                effective_spec_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(
                    effective_spec_path,
                    yaml.safe_dump(merged_spec, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
        if enforced_read_roots:
            from .annolid_run import AnnolidRunTool

            AnnolidRunTool(
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )._validate_argv_paths(
                ["train", "yolo", "--data", str(effective_spec_path)],
                working_dir=root_resolved,
                allow_mutation=False,
            )
        req_task = str(task or "auto").strip().lower()
        expected_task_arg = (
            None
            if req_task in {"", "auto"}
            else (
                "seg"
                if req_task in {"seg", "segment", "segmentation"}
                else ("detect" if req_task in {"detect", "detection"} else req_task)
            )
        )
        data_yaml = materialize_coco_spec_as_yolo(
            config_path=effective_spec_path,
            output_dir=destination,
            expected_task=expected_task_arg,
        )
        return {
            "spec_path": str(effective_spec_path.resolve()),
            "data_yaml": str(Path(data_yaml).resolve()),
            "output_dir": str(Path(destination).resolve()),
        }


__all__ = [
    "AnnolidDatasetInspectTool",
    "AnnolidDatasetPrepareTool",
    "inspect_dataset_folder",
]
