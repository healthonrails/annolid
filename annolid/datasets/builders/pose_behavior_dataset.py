"""Automated build pipeline for pose + behavior datasets.

This orchestrates LabelMe annotation export, schema-aware class mapping,
validation/test splits, and summary reporting so users can go from
annotations to a YOLO-compatible dataset with minimal manual steps.
"""

from __future__ import annotations

import json
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from annolid.annotation.labelme2yolo import Labelme2YOLO
from annolid.annotation.pose_schema import PoseSchema
from annolid.core.behavior.spec import (
    DEFAULT_SCHEMA_FILENAME,
    ProjectSchema,
    load_behavior_spec,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger


SUMMARY_FILENAME = "dataset_summary.json"


def build_pose_behavior_dataset(
    source_dir: Path,
    *,
    output_dir: Optional[Path] = None,
    schema_path: Optional[Path] = None,
    class_map_path: Optional[Path] = None,
    dataset_name: str = "pose_behavior_dataset",
    val_size: float = 0.1,
    test_size: float = 0.1,
    include_visibility: bool = False,
    seed: int = 0,
    group_by_source: bool = False,
) -> Dict[str, object]:
    """Create a YOLO dataset from LabelMe annotations with schema integration."""
    source_dir = Path(source_dir).expanduser().resolve()
    if not source_dir.exists():
        raise FileNotFoundError(f"Annotation directory not found: {source_dir}")

    target_output_dir: Optional[Path] = None
    if output_dir is not None:
        target_output_dir = Path(output_dir).expanduser().resolve()
        if target_output_dir == source_dir or target_output_dir in source_dir.parents:
            raise ValueError(
                f"output_dir ({target_output_dir}) must not equal or contain source_dir ({source_dir})."
            )

    resolved_schema, schema_location = _resolve_schema(schema_path, source_dir)
    class_map = _load_class_map(class_map_path) if class_map_path else None
    pose_schema_file = None
    if resolved_schema and getattr(resolved_schema, "pose_schema_path", None):
        cand = Path(str(resolved_schema.pose_schema_path)).expanduser()
        if not cand.is_absolute() and schema_location is not None:
            cand = schema_location.parent / cand
        if cand.exists():
            pose_schema_file = str(cand)

    converter = Labelme2YOLO(
        str(source_dir),
        yolo_dataset_name=dataset_name,
        include_visibility=include_visibility,
        pose_schema_path=pose_schema_file,
        output_dir=target_output_dir,
    )
    if resolved_schema is not None and converter.pose_schema is None:
        embedded = getattr(resolved_schema, "pose_schema", None)
        if isinstance(embedded, dict) and embedded:
            try:
                converter.pose_schema = PoseSchema.from_dict(embedded)
                converter.pose_schema.normalize_prefixed_keypoints()
                if converter.pose_schema.keypoints:
                    merged = list(converter.pose_schema.keypoints)
                    sep = str(converter.pose_schema.instance_separator or "_")
                    prefixes = [
                        f"{inst}{sep}"
                        for inst in (converter.pose_schema.instances or [])
                        if inst
                    ]
                    for kp in converter.keypoint_labels_order:
                        base_kp = kp
                        for pref in prefixes:
                            if base_kp.startswith(pref):
                                stripped = base_kp[len(pref) :].strip()
                                if stripped:
                                    base_kp = stripped
                                break
                        if base_kp not in merged:
                            merged.append(base_kp)
                    converter.keypoint_labels_order = merged
                    dims = 3 if converter.include_visibility else 2
                    converter.kpt_shape = [len(merged), dims]
            except Exception as exc:
                logger.warning("Failed to apply embedded pose_schema: %s", exc)
    if class_map:
        updated_map = OrderedDict(sorted(class_map.items(), key=lambda item: item[1]))
        next_id = max(updated_map.values(), default=-1) + 1
        for label in converter.label_to_id_dict:
            if label not in updated_map:
                updated_map[label] = next_id
                next_id += 1
        converter.label_to_id_dict = updated_map

    logger.info(
        "Starting dataset build for %s (val_size=%.2f, test_size=%.2f)",
        source_dir,
        val_size,
        test_size,
    )
    converter.convert(
        val_size=val_size,
        test_size=test_size,
        seed=int(seed),
        group_by_source=bool(group_by_source),
    )

    dataset_root = (
        target_output_dir
        if target_output_dir is not None
        else source_dir / dataset_name
    )

    summary = _summarize_dataset(dataset_root, schema=resolved_schema)
    summary_path = dataset_root / SUMMARY_FILENAME
    atomic_write_json(summary_path, summary, indent=2)
    logger.info("Dataset summary written to %s", summary_path)
    return summary


def _discover_schema_path(source_dir: Path) -> Optional[Path]:
    for folder in (source_dir, source_dir.parent):
        candidate = folder / DEFAULT_SCHEMA_FILENAME
        if candidate.is_file():
            return candidate
    return None


def _resolve_schema(
    schema_path: Optional[Path],
    source_dir: Path,
) -> Tuple[Optional[ProjectSchema], Optional[Path]]:
    if schema_path:
        schema_path = Path(schema_path)
        if not schema_path.exists():
            raise FileNotFoundError(f"Schema file not found: {schema_path}")
        schema, _ = load_behavior_spec(path=schema_path)
        return schema, schema_path

    candidate = _discover_schema_path(source_dir)
    if candidate:
        try:
            schema, _ = load_behavior_spec(path=candidate)
        except Exception as exc:
            logger.warning("Failed to load schema at %s: %s", candidate, exc)
            return None, None
        return schema, candidate
    return None, None


def _load_class_map(class_map_path: Path) -> Dict[str, int]:
    path = Path(class_map_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Class map file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml  # type: ignore

        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)
    if isinstance(payload, list):
        return {
            str(name).strip(): idx
            for idx, name in enumerate(payload)
            if str(name).strip()
        }
    if isinstance(payload, dict):
        names_obj = payload.get("names")
        if isinstance(names_obj, (dict, list)) and (
            len(payload) <= 3
            or bool(
                set(payload.keys())
                & {"path", "train", "val", "test", "nc", "kpt_shape"}
            )
        ):
            payload = names_obj
            if isinstance(payload, list):
                return {
                    str(name).strip(): idx
                    for idx, name in enumerate(payload)
                    if str(name).strip()
                }
        parsed: Dict[str, int] = {}
        for k, v in payload.items():
            try:
                parsed[str(k).strip()] = int(v)
            except (TypeError, ValueError):
                try:
                    parsed[str(v).strip()] = int(k)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid class map entry ({k!r}: {v!r}) in {path}"
                    ) from exc
        return parsed
    raise ValueError(f"Unsupported class map format in {path}")


def _summarize_dataset(
    dataset_root: Path, schema: Optional[ProjectSchema]
) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "dataset_root": str(dataset_root),
        "splits": {},
        "class_counts": {},
        "subject_counts": {},
    }
    labels_dir = dataset_root / "labels"
    if not labels_dir.exists():
        return summary

    names = _load_names(dataset_root / "data.yaml")
    class_counts: Counter = Counter()
    subject_counts: Counter = Counter()
    split_counts: Dict[str, int] = {}

    for split in ("train", "val", "test"):
        split_dir = labels_dir / split
        if not split_dir.exists():
            continue
        files = sorted(split_dir.glob("*.txt"))
        split_counts[split] = len(files)
        for label_file in files:
            class_ids = _parse_label_file(label_file)
            class_counts.update(class_ids)
            subj_file = label_file.with_suffix(".subjects.json")
            if subj_file.exists():
                try:
                    data = json.loads(subj_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    logger.warning("Failed to parse subject metadata: %s", subj_file)
                else:
                    if isinstance(data, dict):
                        subjects_list = data.get("subjects", [])
                        if isinstance(subjects_list, list):
                            subject_counts.update(
                                entry["subject_id"]
                                for entry in subjects_list
                                if isinstance(entry, dict) and entry.get("subject_id")
                            )

    summary["splits"] = split_counts
    summary["class_counts"] = {
        names[class_id] if class_id in names else str(class_id): count
        for class_id, count in sorted(class_counts.items())
    }
    if schema:
        subject_name_map = {subj.id: subj.name or subj.id for subj in schema.subjects}
    else:
        subject_name_map = defaultdict(lambda: None)  # type: ignore
    merged_subject_counts: Dict[str, int] = {}
    for subject_id, count in sorted(subject_counts.items()):
        display_name = subject_name_map.get(subject_id) or subject_id
        merged_subject_counts[display_name] = merged_subject_counts.get(
            display_name, 0
        ) + int(count)
    summary["subject_counts"] = merged_subject_counts
    return summary


def _parse_label_file(label_file: Path) -> Iterable[int]:
    try:
        with label_file.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                try:
                    class_id = int(line.split()[0])
                except (ValueError, IndexError):
                    continue
                yield class_id
    except OSError as exc:
        logger.warning("Failed to read label file %s: %s", label_file, exc)


def _load_names(data_yaml_path: Path) -> Dict[int, str]:
    if not data_yaml_path.exists():
        return {}
    try:
        import yaml  # type: ignore

        payload = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.warning("Failed to load data.yaml names: %s", exc)
        return {}
    names = payload.get("names", {})
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    return {}
