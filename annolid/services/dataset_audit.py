"""YOLO, COCO, and multi-split training dataset readiness and leakage auditing.

Lean-install safe: uses only the Python standard library plus core ``PyYAML``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)
import yaml

from annolid.datasets._utils import is_definitely_labelme_json

__all__ = [
    "IMAGE_EXTENSIONS",
    "audit_coco_dataset",
    "audit_dataset_for_training",
    "audit_yolo_dataset",
    "check_split_leakage",
    "detect_training_dataset_format",
    "infer_source_group",
]

IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)
_SPLIT_DIR_ALIASES: Dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}
_GENERIC_GROUP_NAMES = frozenset(
    {
        "",
        "default",
        "images",
        "image",
        "frames",
        "frame",
        "labels",
        "annotations",
        "train",
        "val",
        "valid",
        "validation",
        "test",
        "dataset",
        "data",
    }
)
_EXPLICIT_FRAME_SUFFIX_RE = re.compile(
    r"(?:^|[_\-.])(?:frame|frm|img|f)[_\-.]?\d+$",
    re.IGNORECASE,
)
_NUMERIC_FRAME_SUFFIX_RE = re.compile(
    r"(?:[_\-.]\d{3,}|\d{4,})$",
)
_HASH_DISAMBIG_SUFFIX_RE = re.compile(r"__[0-9a-f]{8,16}$", re.IGNORECASE)
_COORD_EPS = 1e-3


def _normalize_read_roots(
    allowed_read_roots: Optional[Sequence[str | Path]],
) -> Optional[Tuple[Path, ...]]:
    if not allowed_read_roots:
        return None
    roots: List[Path] = []
    for raw in allowed_read_roots:
        txt = str(raw or "").strip()
        if not txt:
            continue
        cand = Path(txt).expanduser().resolve()
        if cand not in roots:
            roots.append(cand)
    return tuple(roots) if roots else None


def _enforce_allowed_read_path(
    path: Path,
    allowed_roots: Optional[Sequence[Path]],
    *,
    context: str = "dataset path",
) -> Path:
    resolved = path.expanduser().resolve()
    if not allowed_roots:
        return resolved
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    allowed_str = ", ".join(str(r) for r in allowed_roots)
    raise PermissionError(
        f"Referenced {context} {path} resolves outside allowed read roots: [{allowed_str}]."
    )


def _compile_group_regex(
    group_regex: Optional[str | re.Pattern[str]],
) -> Optional[re.Pattern[str]]:
    if group_regex is None:
        return None
    if isinstance(group_regex, re.Pattern):
        return group_regex
    raw = str(group_regex).strip()
    if not raw:
        return None
    try:
        return re.compile(raw)
    except re.error as exc:
        raise ValueError(f"Invalid group_regex {raw!r}: {exc}") from exc


def infer_source_group(
    image_path: str | Path,
    *,
    split_root: Optional[Path] = None,
    group_regex: Optional[str | re.Pattern[str]] = None,
) -> str:
    """Infer a video/session source group from a frame path for leakage auditing."""
    raw_str = str(image_path).replace("\\", "/")
    path = Path(raw_str)
    compiled = _compile_group_regex(group_regex)

    rel_to_split: Optional[Path] = None
    if split_root is not None:
        try:
            rel_to_split = path.resolve().relative_to(split_root.resolve())
        except (ValueError, OSError):
            try:
                rel_to_split = path.relative_to(split_root)
            except ValueError:
                rel_to_split = None

    if compiled is not None:
        candidates = []
        if rel_to_split is not None:
            candidates.append(rel_to_split.as_posix())
        candidates.append(path.stem)
        candidates.append(path.name)
        candidates.append(raw_str)
        for text in candidates:
            m = compiled.search(text)
            if m is not None:
                captured = (
                    m.group(1)
                    if m.lastindex and m.lastindex >= 1 and m.group(1)
                    else m.group(0)
                )
                cleaned = str(captured or "").strip(" _-./\\")
                if cleaned:
                    return cleaned

    if split_root is not None and rel_to_split is not None:
        # Only inspect subdirectories strictly inside split_root so flat roots
        # (e.g. /data/my_study/videoA_0001.png) never collapse into 'my_study'.
        for part in rel_to_split.parts[:-1]:
            cleaned_part = part.strip()
            if cleaned_part and cleaned_part.lower() not in _GENERIC_GROUP_NAMES:
                return cleaned_part
    elif not path.is_absolute():
        for part in reversed(path.parts[:-1]):
            cleaned_part = part.strip()
            if cleaned_part and cleaned_part.lower() not in _GENERIC_GROUP_NAMES:
                return cleaned_part
    else:
        parent_name = path.parent.name.strip()
        if parent_name and parent_name.lower() not in _GENERIC_GROUP_NAMES:
            return parent_name

    stem = _HASH_DISAMBIG_SUFFIX_RE.sub("", path.stem.strip()).strip(" _-.")
    stripped = _EXPLICIT_FRAME_SUFFIX_RE.sub("", stem).strip(" _-.")
    if stripped == stem:
        stripped = _NUMERIC_FRAME_SUFFIX_RE.sub("", stem).strip(" _-.")
    if stripped and stripped.lower() not in _GENERIC_GROUP_NAMES:
        return stripped
    return "default"


def _canonical_split_name(raw: str) -> Optional[str]:
    lowered = str(raw or "").strip().lower()
    if lowered in _SPLIT_DIR_ALIASES:
        return _SPLIT_DIR_ALIASES[lowered]
    for token, canonical in _SPLIT_DIR_ALIASES.items():
        if re.search(rf"(?:^|[_\-.]){token}(?:$|[_\-.])", lowered):
            return canonical
    return None


def _emit_issue(
    issues: List[Dict[str, Any]],
    *,
    severity: str,
    code: str,
    path: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    issues.append(
        {
            "severity": severity,
            "code": code,
            "path": str(path),
            "message": message,
            "fixable": False,
            "frame": None,
            "details": dict(details or {}),
        }
    )


def check_split_leakage(
    split_samples: Mapping[str, Sequence[Tuple[str, str]]],
    *,
    root_path: str | Path,
    issues: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Detect exact duplicate stems and shared video source groups across dataset splits.

    ``split_samples`` maps split name (e.g. ``'train'``, ``'val'``, ``'test'``) to a
    sequence of ``(image_stem_or_relname, source_group)`` pairs.
    """
    split_names = [s for s in ("train", "val", "test") if s in split_samples]
    for extra in sorted(split_samples):
        if extra not in split_names:
            split_names.append(extra)

    duplicate_stems: List[str] = []
    leakage_groups: List[str] = []
    pair_details: Dict[str, Dict[str, Any]] = {}

    if len(split_names) < 2:
        return {
            "duplicate_stems": duplicate_stems,
            "leakage_groups": leakage_groups,
            "pairs": pair_details,
        }

    stems_by_split: Dict[str, set[str]] = {}
    groups_by_split: Dict[str, Counter[str]] = {}
    for split in split_names:
        stems: set[str] = set()
        groups: Counter[str] = Counter()
        for stem, group in split_samples.get(split, ()):
            norm_stem = str(stem or "").strip().lower()
            if norm_stem:
                stems.add(norm_stem)
            norm_group = str(group or "").strip()
            if norm_group and norm_group.lower() not in _GENERIC_GROUP_NAMES:
                groups[norm_group] += 1
        stems_by_split[split] = stems
        groups_by_split[split] = groups

    dup_set: set[str] = set()
    leak_set: set[str] = set()
    for i, split_a in enumerate(split_names):
        for split_b in split_names[i + 1 :]:
            pair_key = f"{split_a}_vs_{split_b}"
            common_stems = sorted(stems_by_split[split_a] & stems_by_split[split_b])
            common_groups = sorted(
                set(groups_by_split[split_a]) & set(groups_by_split[split_b])
            )
            if common_stems:
                dup_set.update(common_stems)
                preview = ", ".join(common_stems[:5])
                more = (
                    f" (+{len(common_stems) - 5} more)" if len(common_stems) > 5 else ""
                )
                _emit_issue(
                    issues,
                    severity="error",
                    code="training_split_duplicate_images",
                    path=str(root_path),
                    message=(
                        f"{len(common_stems)} image filename(s) appear in both "
                        f"{split_a!r} and {split_b!r} splits ({preview}{more}); "
                        "remove duplicates to prevent direct evaluation leakage."
                    ),
                    details={
                        "splits": [split_a, split_b],
                        "count": len(common_stems),
                        "sample_stems": common_stems[:20],
                    },
                )
            if common_groups:
                leak_set.update(common_groups)
                preview = ", ".join(common_groups[:5])
                more = (
                    f" (+{len(common_groups) - 5} more)"
                    if len(common_groups) > 5
                    else ""
                )
                _emit_issue(
                    issues,
                    severity="warning",
                    code="training_split_leakage",
                    path=str(root_path),
                    message=(
                        f"{len(common_groups)} video/source group(s) span both "
                        f"{split_a!r} and {split_b!r} splits ({preview}{more}); "
                        "split by source video/group to avoid temporal frame leakage."
                    ),
                    details={
                        "splits": [split_a, split_b],
                        "groups": common_groups[:20],
                    },
                )
            if common_stems or common_groups:
                pair_details[pair_key] = {
                    "duplicate_stems": common_stems[:20],
                    "duplicate_count": len(common_stems),
                    "leakage_groups": common_groups[:20],
                    "leakage_group_count": len(common_groups),
                }

    return {
        "duplicate_stems": sorted(dup_set),
        "leakage_groups": sorted(leak_set),
        "pairs": pair_details,
    }


def _load_yaml_dict(path: Path) -> Optional[Dict[str, Any]]:
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _is_yolo_yaml_dict(data: Mapping[str, Any]) -> bool:
    fmt = str(data.get("format") or data.get("type") or "").strip().lower()
    if fmt in {
        "coco",
        "coco_pose",
        "coco_keypoints",
        "labelme",
        "labelme_pose",
        "labelme_dinokpseg",
    }:
        return False
    for split in ("train", "val", "test"):
        val = data.get(split)
        entries = val if isinstance(val, (list, tuple)) else [val]
        for entry in entries:
            if isinstance(entry, str) and entry.strip().lower().endswith(
                (".json", ".jsonl")
            ):
                return False
    has_split = any(k in data for k in ("train", "val", "test"))
    has_names = "names" in data or "nc" in data
    return bool(has_split and has_names)


_GENERIC_SPLIT_PREFIX_DIRS = frozenset(
    {"train", "val", "valid", "validation", "test", "images"}
)


def _strip_leading_split_dirs(parts: Sequence[str]) -> List[str]:
    out = [p for p in parts if p not in {"", "."}]
    while len(out) > 1 and out[0].lower() in _GENERIC_SPLIT_PREFIX_DIRS:
        out = out[1:]
    return out


def _is_coco_json_file(
    path: Path,
    *,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> bool:
    if path.suffix.lower() != ".json" or path.name.endswith(".idx.json"):
        return False
    if allowed_roots:
        try:
            _enforce_allowed_read_path(
                path, allowed_roots, context="COCO candidate JSON"
            )
        except PermissionError:
            return False
    if is_definitely_labelme_json(path):
        return False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return (
        isinstance(raw, dict)
        and isinstance(raw.get("images"), list)
        and isinstance(raw.get("annotations"), list)
        and isinstance(raw.get("categories"), list)
    )


def _find_yolo_yaml(
    root: Path,
    *,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Optional[Path]:
    def _is_allowed_yaml(cand: Path) -> Optional[Dict[str, Any]]:
        if allowed_roots:
            try:
                cand = _enforce_allowed_read_path(
                    cand, allowed_roots, context="YOLO YAML candidate"
                )
            except PermissionError:
                return None
        return _load_yaml_dict(cand)

    if root.is_file():
        if root.suffix.lower() in {".yaml", ".yml"}:
            data = _is_allowed_yaml(root)
            if data is not None and _is_yolo_yaml_dict(data):
                return root
        return None
    for preferred in ("data.yaml", "dataset.yaml", "data.yml", "dataset.yml"):
        cand = root / preferred
        if cand.is_file():
            data = _is_allowed_yaml(cand)
            if data is not None and _is_yolo_yaml_dict(data):
                return cand
    yaml_candidates = sorted(
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}
    )
    for cand in yaml_candidates:
        data = _is_allowed_yaml(cand)
        if data is not None and _is_yolo_yaml_dict(data):
            return cand
    return None


def _find_coco_json_files(
    root: Path,
    *,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> List[Tuple[str, Path]]:
    if root.is_file():
        if _is_coco_json_file(root, allowed_roots=allowed_roots):
            split = _canonical_split_name(root.stem) or _canonical_split_name(
                root.parent.name
            )
            return [(split or "all", root)]
        return []

    found: List[Tuple[str, Path]] = []
    search_dirs: List[Path] = [root]
    for sub_name in (
        "annotations",
        "train",
        "val",
        "valid",
        "validation",
        "test",
    ):
        sub = root / sub_name
        if sub.is_dir():
            search_dirs.append(sub)

    seen: set[Path] = set()
    for folder in search_dirs:
        for cand in sorted(folder.glob("*.json")):
            resolved = cand.resolve()
            if resolved in seen or not cand.is_file():
                continue
            seen.add(resolved)
            if _is_coco_json_file(cand, allowed_roots=allowed_roots):
                split = (
                    _canonical_split_name(cand.stem)
                    or _canonical_split_name(cand.parent.name)
                    or "all"
                )
                found.append((split, cand))
    # Annolid's labelme2coco writes both root annotations_{train,valid}.json and
    # split-subdirectory {train,valid}/annotations.json. Deduplicate per split
    # (preferring split-subdirectory files) so datasets are not double-counted.
    sub_splits = {split for split, p in found if p.parent != root}
    if sub_splits:
        found = [
            (split, p)
            for split, p in found
            if not (p.parent == root and split in sub_splits)
        ]
    return found


def detect_training_dataset_format(
    target_path: str | Path,
    *,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Tuple[str, Optional[Path]]:
    """Detect whether ``target_path`` points to a YOLO, COCO, or LabelMe dataset."""
    root = Path(target_path).expanduser()
    if not root.exists():
        return "unknown", None

    yolo_yaml = _find_yolo_yaml(root, allowed_roots=allowed_roots)
    if yolo_yaml is not None:
        return "yolo", yolo_yaml

    if root.is_dir():
        if (root / "images" / "train").is_dir() and (
            root / "labels" / "train"
        ).is_dir():
            return "yolo", None
        if (root / "train" / "images").is_dir() and (
            root / "train" / "labels"
        ).is_dir():
            return "yolo", None

    coco_files = _find_coco_json_files(root, allowed_roots=allowed_roots)
    if coco_files:
        return "coco", coco_files[0][1]

    return "labelme", None


def _parse_yolo_names(data: Mapping[str, Any]) -> Tuple[Dict[int, str], Optional[int]]:
    raw_names = data.get("names")
    names: Dict[int, str] = {}
    if isinstance(raw_names, list):
        for idx, val in enumerate(raw_names):
            names[int(idx)] = str(val)
    elif isinstance(raw_names, dict):
        for key, val in raw_names.items():
            try:
                names[int(key)] = str(val)
            except (TypeError, ValueError):
                continue
    raw_nc = data.get("nc")
    nc: Optional[int] = None
    if raw_nc is not None:
        try:
            nc = int(raw_nc)
        except (TypeError, ValueError):
            nc = None
    if nc is None and names:
        nc = max(names.keys()) + 1
    return names, nc


def _resolve_yolo_split_images(
    entry: Any,
    *,
    dataset_root: Path,
    yaml_dir: Path,
    issues: List[Dict[str, Any]],
    split_name: str,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Tuple[List[Path], Optional[Path]]:
    """Resolve a YOLO ``train``/``val``/``test`` YAML entry into concrete image paths."""
    items = entry if isinstance(entry, list) else [entry]
    images: List[Path] = []
    seen_images: set[Path] = set()
    split_root: Optional[Path] = None

    def _add_image(resolved_img: Path) -> None:
        if resolved_img not in seen_images:
            seen_images.add(resolved_img)
            images.append(resolved_img)

    for item in items:
        raw = str(item or "").strip()
        if not raw:
            continue
        if any(ch in raw for ch in ("*", "?", "[")):
            base_for_glob = dataset_root
            pattern_str = raw
            raw_p = Path(raw).expanduser()
            if raw_p.is_absolute():
                # Walk up to longest non-glob parent prefix.
                parts = raw_p.parts
                prefix_parts = []
                glob_parts = []
                in_glob = False
                for pt in parts:
                    if not in_glob and not any(ch in pt for ch in ("*", "?", "[")):
                        prefix_parts.append(pt)
                    else:
                        in_glob = True
                        glob_parts.append(pt)
                base_for_glob = (
                    Path(*prefix_parts) if prefix_parts else Path(raw_p.anchor)
                )
                pattern_str = "/".join(glob_parts)
            else:
                rel_parts = Path(raw.replace("\\", "/")).parts
                prefix_parts = []
                glob_parts = []
                in_glob = False
                for pt in rel_parts:
                    if not in_glob and not any(ch in pt for ch in ("*", "?", "[")):
                        prefix_parts.append(pt)
                    else:
                        in_glob = True
                        glob_parts.append(pt)
                if prefix_parts:
                    base_for_glob = (dataset_root / Path(*prefix_parts)).resolve()
                    pattern_str = "/".join(glob_parts)
            base_for_glob = _enforce_allowed_read_path(
                base_for_glob, allowed_roots, context=f"YOLO {split_name} glob base"
            )
            matched = sorted(
                p
                for p in base_for_glob.glob(pattern_str)
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not matched:
                severity = "error" if split_name == "train" else "warning"
                _emit_issue(
                    issues,
                    severity=severity,
                    code="yolo_missing_split",
                    path=str(base_for_glob / pattern_str),
                    message=f"YOLO {split_name!r} glob matched no images: {raw!r}.",
                )
            else:
                if split_root is None:
                    split_root = base_for_glob
                for img in matched:
                    _add_image(
                        _enforce_allowed_read_path(
                            img, allowed_roots, context=f"YOLO {split_name} image"
                        )
                    )
            continue
        cand = Path(raw).expanduser()
        if not cand.is_absolute():
            first_try = (dataset_root / cand).resolve()
            second_try = (yaml_dir / cand).resolve()
            cand = first_try if first_try.exists() else second_try
        cand = _enforce_allowed_read_path(
            cand, allowed_roots, context=f"YOLO {split_name} split"
        )
        if cand.is_dir():
            if split_root is None:
                split_root = cand
            for img in sorted(cand.rglob("*")):
                if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS:
                    _add_image(
                        _enforce_allowed_read_path(
                            img, allowed_roots, context=f"YOLO {split_name} image"
                        )
                    )
        elif cand.is_file() and cand.suffix.lower() == ".txt":
            if split_root is None:
                split_root = cand.parent
            try:
                lines = cand.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError) as exc:
                _emit_issue(
                    issues,
                    severity="error",
                    code="yolo_manifest_unreadable",
                    path=str(cand),
                    message=f"Could not read YOLO {split_name} list file: {exc}",
                )
                continue
            for line in lines:
                rel_line = line.strip()
                if not rel_line or rel_line.startswith("#"):
                    continue
                img_path = Path(rel_line).expanduser()
                if not img_path.is_absolute():
                    p1 = (dataset_root / img_path).resolve()
                    p2 = (cand.parent / img_path).resolve()
                    img_path = p1 if p1.exists() else p2
                img_path = _enforce_allowed_read_path(
                    img_path, allowed_roots, context=f"YOLO {split_name} manifest image"
                )
                _add_image(img_path)
        elif cand.is_file() and cand.suffix.lower() in IMAGE_EXTENSIONS:
            _add_image(cand)
        else:
            severity = "error" if split_name == "train" else "warning"
            _emit_issue(
                issues,
                severity=severity,
                code="yolo_missing_split",
                path=str(cand),
                message=f"YOLO {split_name!r} split path does not exist: {raw!r}.",
            )
    return images, split_root


def _yolo_label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            parts[idx] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def _validate_yolo_label_file(
    label_path: Path,
    *,
    nc: Optional[int],
    names: Mapping[int, str],
    kpt_shape: Optional[Tuple[int, int]],
    issues: List[Dict[str, Any]],
    label_counts: Counter[str],
) -> Tuple[int, int]:
    """Validate one YOLO ``.txt`` file, returning ``(valid_objects, error_count)``."""
    try:
        raw_text = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        _emit_issue(
            issues,
            severity="error",
            code="yolo_label_unreadable",
            path=str(label_path),
            message=f"Failed reading YOLO label file: {exc}",
        )
        return 0, 1

    valid_objects = 0
    errors = 0
    expected_pose_vals = (
        4 + int(kpt_shape[0]) * int(kpt_shape[1]) if kpt_shape is not None else None
    )

    for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        try:
            cls_id = int(tokens[0])
        except ValueError:
            errors += 1
            _emit_issue(
                issues,
                severity="error",
                code="yolo_invalid_class_id",
                path=str(label_path),
                message=f"Line {lineno}: non-integer class id {tokens[0]!r}.",
            )
            continue

        invalid_cls = False
        if cls_id < 0:
            invalid_cls = True
        elif names:
            if cls_id not in names:
                invalid_cls = True
        elif nc is not None:
            if nc == 0 or cls_id >= nc:
                invalid_cls = True
        if invalid_cls:
            errors += 1
            expected_desc = (
                f"declared class ids {sorted(names)}"
                if names
                else f"[0, {max(0, (nc or 0) - 1)}]"
            )
            _emit_issue(
                issues,
                severity="error",
                code="yolo_invalid_class_id",
                path=str(label_path),
                message=f"Line {lineno}: class id {cls_id} not in {expected_desc}.",
            )
            continue

        coords: List[float] = []
        bad_float = False
        for tok in tokens[1:]:
            try:
                val = float(tok)
            except ValueError:
                bad_float = True
                break
            if not math.isfinite(val):
                bad_float = True
                break
            coords.append(val)
        if bad_float:
            errors += 1
            _emit_issue(
                issues,
                severity="error",
                code="yolo_nonfinite_coords",
                path=str(label_path),
                message=f"Line {lineno}: contains non-numeric or non-finite coordinate.",
            )
            continue

        n_vals = len(coords)
        if expected_pose_vals is not None:
            if n_vals != expected_pose_vals:
                errors += 1
                _emit_issue(
                    issues,
                    severity="error",
                    code="yolo_malformed_row",
                    path=str(label_path),
                    message=(
                        f"Line {lineno}: pose dataset expects {expected_pose_vals} "
                        f"coordinate values (4 + {kpt_shape[0]}*{kpt_shape[1]}), got {n_vals}."
                    ),
                )
                continue
            cx, cy, w, h = coords[:4]
            if w <= 0.0 or h <= 0.0:
                errors += 1
                _emit_issue(
                    issues,
                    severity="error",
                    code="yolo_degenerate_box",
                    path=str(label_path),
                    message=f"Line {lineno}: pose bounding box has non-positive width/height.",
                )
                continue
            kpt_dim = int(kpt_shape[1]) if kpt_shape is not None else 3
            kp_vals = coords[4:]
            out_of_range = any(
                v < -_COORD_EPS or v > 1.0 + _COORD_EPS for v in (cx, cy, w, h)
            )
            bad_vis = False
            for i in range(0, len(kp_vals), kpt_dim):
                kx, ky = kp_vals[i], kp_vals[i + 1]
                if kpt_dim == 3:
                    vis = kp_vals[i + 2]
                    if not any(
                        abs(vis - allowed) < 1e-3 for allowed in (0.0, 1.0, 2.0)
                    ):
                        bad_vis = True
                if kx == 0.0 and ky == 0.0:
                    continue
                if (
                    kx < -_COORD_EPS
                    or kx > 1.0 + _COORD_EPS
                    or ky < -_COORD_EPS
                    or ky > 1.0 + _COORD_EPS
                ):
                    out_of_range = True
            if bad_vis:
                _emit_issue(
                    issues,
                    severity="warning",
                    code="yolo_invalid_kpt_visibility",
                    path=str(label_path),
                    message=f"Line {lineno}: pose keypoint visibility flag outside {{0, 1, 2}}.",
                )
            if out_of_range:
                _emit_issue(
                    issues,
                    severity="warning",
                    code="yolo_coords_out_of_range",
                    path=str(label_path),
                    message=f"Line {lineno}: normalized pose coordinates outside [0, 1].",
                )
        elif n_vals == 4:
            cx, cy, w, h = coords
            if w <= 0.0 or h <= 0.0:
                errors += 1
                _emit_issue(
                    issues,
                    severity="error",
                    code="yolo_degenerate_box",
                    path=str(label_path),
                    message=f"Line {lineno}: bounding box has non-positive width/height ({w}, {h}).",
                )
                continue
            if any(v < -_COORD_EPS or v > 1.0 + _COORD_EPS for v in (cx, cy, w, h)):
                _emit_issue(
                    issues,
                    severity="warning",
                    code="yolo_coords_out_of_range",
                    path=str(label_path),
                    message=f"Line {lineno}: normalized box coordinates outside [0, 1].",
                )
        elif n_vals >= 6 and n_vals % 2 == 0:
            if any(v < -_COORD_EPS or v > 1.0 + _COORD_EPS for v in coords):
                _emit_issue(
                    issues,
                    severity="warning",
                    code="yolo_coords_out_of_range",
                    path=str(label_path),
                    message=f"Line {lineno}: normalized polygon coordinates outside [0, 1].",
                )
        else:
            errors += 1
            _emit_issue(
                issues,
                severity="error",
                code="yolo_malformed_row",
                path=str(label_path),
                message=(
                    f"Line {lineno}: unexpected coordinate count {n_vals} "
                    "(expected 4 for bbox, >=6 even for polygon, or 4+K*D for pose)."
                ),
            )
            continue

        valid_objects += 1
        cls_label = names.get(cls_id, f"class_{cls_id}")
        label_counts[cls_label] += 1

    return valid_objects, errors


def _finalize_training_summary(
    *,
    dataset_format: str,
    root: Path,
    label_counts: Counter[str],
    source_groups: set[str],
    labeled_frames: int,
    empty_frames: int,
    missing_image_frames: int,
    split_counts: Dict[str, int],
    split_samples: Mapping[str, Sequence[Tuple[str, str]]],
    min_class_examples: int,
    issues: List[Dict[str, Any]],
    labeled_by_split: Optional[Mapping[str, int]] = None,
    missing_label_files: Optional[int] = None,
) -> Dict[str, Any]:
    min_req = max(1, int(min_class_examples))
    imbalance_ratio: Optional[float] = None
    if len(label_counts) >= 2:
        counts = list(label_counts.values())
        imbalance_ratio = round(float(max(counts)) / float(max(1, min(counts))), 3)

    if labeled_frames == 0:
        _emit_issue(
            issues,
            severity="error",
            code="training_no_labeled_frames",
            path=str(root),
            message=f"No labeled frames with valid annotations found in {dataset_format.upper()} dataset.",
        )
    if missing_image_frames > 0:
        _emit_issue(
            issues,
            severity="error",
            code="training_missing_images",
            path=str(root),
            message=(
                f"{missing_image_frames} referenced dataset image(s) do not exist on disk."
            ),
        )
    if labeled_frames > 0 and len(source_groups) < 2:
        _emit_issue(
            issues,
            severity="warning",
            code="training_single_source_group",
            path=str(root),
            message=(
                f"All {labeled_frames} labeled frame(s) come from 1 source group "
                f"({sorted(source_groups)[0] if source_groups else 'unknown'}); "
                "add multiple videos/groups before train/val splitting to avoid data leakage."
            ),
        )
    for lbl, count in sorted(label_counts.items()):
        if count < min_req:
            _emit_issue(
                issues,
                severity="warning",
                code="training_rare_class",
                path=str(root),
                message=(
                    f"Class {lbl!r} has only {count} valid example(s) "
                    f"(recommended >= {min_req})."
                ),
            )
    if imbalance_ratio is not None and imbalance_ratio > 20.0:
        _emit_issue(
            issues,
            severity="warning",
            code="training_class_imbalance",
            path=str(root),
            message=(
                f"Severe class imbalance detected (max/min ratio = {imbalance_ratio:.1f}x > 20x)."
            ),
        )

    if (
        labeled_by_split is not None
        and labeled_frames > 0
        and (
            ("val" in split_counts and int(labeled_by_split.get("val", 0)) == 0)
            or (
                dataset_format == "yolo"
                and "train" in split_counts
                and "val" not in split_counts
            )
        )
    ):
        _emit_issue(
            issues,
            severity="warning",
            code="training_empty_val_split",
            path=str(root),
            message=(
                f"Validation split ('val') in {dataset_format.upper()} dataset has "
                "0 labeled frames; validation metrics will not reflect generalization."
            ),
        )

    leakage = check_split_leakage(split_samples, root_path=root, issues=issues)
    has_blocking_errors = any(item["severity"] == "error" for item in issues)
    ready = (
        labeled_frames > 0
        and missing_image_frames == 0
        and not leakage["duplicate_stems"]
        and not has_blocking_errors
    )

    result: Dict[str, Any] = {
        "format": dataset_format,
        "ready": ready,
        "total_labeled_frames": labeled_frames,
        "total_empty_frames": empty_frames,
        "missing_image_frames": missing_image_frames,
        "unique_labels": len(label_counts),
        "label_counts": dict(sorted(label_counts.items())),
        "source_groups": sorted(source_groups),
        "source_group_count": len(source_groups),
        "imbalance_ratio": imbalance_ratio,
        "min_class_examples": min_req,
        "splits": dict(split_counts),
        "split_duplicate_stems": leakage["duplicate_stems"],
        "split_leakage_groups": leakage["leakage_groups"],
    }
    if missing_label_files is not None:
        result["missing_label_files"] = int(missing_label_files)
    return result


def audit_yolo_dataset(
    target_path: str | Path,
    *,
    min_class_examples: int = 5,
    check_images: bool = True,
    group_regex: Optional[str] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Audit a YOLO dataset directory or ``data.yaml`` for schema, coords, and split leakage."""
    allowed_roots = _normalize_read_roots(allowed_read_roots)
    compiled_regex = _compile_group_regex(group_regex)
    root = _enforce_allowed_read_path(
        Path(target_path), allowed_roots, context="YOLO dataset root"
    )
    issues: List[Dict[str, Any]] = []
    yaml_path = _find_yolo_yaml(root, allowed_roots=allowed_roots)
    if yaml_path is not None:
        yaml_path = _enforce_allowed_read_path(
            yaml_path, allowed_roots, context="YOLO data.yaml"
        )
    yaml_dir = yaml_path.parent if yaml_path is not None else root

    data: Dict[str, Any] = {}
    if yaml_path is not None:
        loaded = _load_yaml_dict(yaml_path)
        if loaded is None:
            _emit_issue(
                issues,
                severity="error",
                code="yolo_invalid_yaml",
                path=str(yaml_path),
                message="Could not parse YOLO data.yaml as a YAML mapping.",
            )
            return (
                _finalize_training_summary(
                    dataset_format="yolo",
                    root=root,
                    label_counts=Counter(),
                    source_groups=set(),
                    labeled_frames=0,
                    empty_frames=0,
                    missing_image_frames=0,
                    split_counts={},
                    split_samples={},
                    min_class_examples=min_class_examples,
                    issues=issues,
                ),
                issues,
            )
        data = loaded

    names, nc = _parse_yolo_names(data)
    if nc is not None and names and len(names) != nc:
        _emit_issue(
            issues,
            severity="warning",
            code="yolo_nc_mismatch",
            path=str(yaml_path or root),
            message=f"data.yaml declares nc={nc} but lists {len(names)} class name(s).",
        )
    if names and sorted(names.keys()) != list(range(len(names))):
        _emit_issue(
            issues,
            severity="warning",
            code="yolo_nc_mismatch",
            path=str(yaml_path or root),
            message=f"data.yaml class IDs {sorted(names.keys())} are not contiguous 0..{len(names) - 1}.",
        )

    kpt_shape: Optional[Tuple[int, int]] = None
    raw_kpt = data.get("kpt_shape")
    if raw_kpt is not None:
        if isinstance(raw_kpt, (list, tuple)) and len(raw_kpt) == 2:
            try:
                k_count, k_dim = int(raw_kpt[0]), int(raw_kpt[1])
                if k_count > 0 and k_dim in {2, 3}:
                    kpt_shape = (k_count, k_dim)
                else:
                    _emit_issue(
                        issues,
                        severity="error",
                        code="yolo_invalid_kpt_shape",
                        path=str(yaml_path or root),
                        message=f"Invalid kpt_shape={raw_kpt!r}; expected [num_kpts > 0, 2 or 3].",
                    )
            except (TypeError, ValueError):
                _emit_issue(
                    issues,
                    severity="error",
                    code="yolo_invalid_kpt_shape",
                    path=str(yaml_path or root),
                    message=f"Invalid kpt_shape={raw_kpt!r}; expected two integers.",
                )
        else:
            _emit_issue(
                issues,
                severity="error",
                code="yolo_invalid_kpt_shape",
                path=str(yaml_path or root),
                message=f"Invalid kpt_shape={raw_kpt!r}; expected [num_kpts, dims].",
            )

    raw_flip = data.get("flip_idx")
    if raw_flip is not None and kpt_shape is not None:
        nk = int(kpt_shape[0])
        valid_flip = False
        if isinstance(raw_flip, (list, tuple)) and len(raw_flip) == nk:
            try:
                fvals = [int(v) for v in raw_flip]
                valid_flip = (
                    all(0 <= v < nk for v in fvals)
                    and len(set(fvals)) == nk
                    and all(fvals[fvals[i]] == i for i in range(nk))
                )
            except (TypeError, ValueError):
                valid_flip = False
        if not valid_flip:
            _emit_issue(
                issues,
                severity="warning",
                code="yolo_invalid_flip_idx",
                path=str(yaml_path or root),
                message=f"flip_idx={raw_flip!r} is not a valid involution permutation of 0..{nk - 1}.",
            )

    raw_base = data.get("path")
    if raw_base:
        base_cand = Path(str(raw_base)).expanduser()
        dataset_root = (
            base_cand.resolve()
            if base_cand.is_absolute()
            else (yaml_dir / base_cand).resolve()
        )
    else:
        dataset_root = yaml_dir
    dataset_root = _enforce_allowed_read_path(
        dataset_root, allowed_roots, context="YOLO data.yaml 'path'"
    )

    split_entries: Dict[str, Any] = {}
    if data:
        for split in ("train", "val", "test"):
            if data.get(split):
                split_entries[split] = data[split]
    else:
        for split in ("train", "val", "test"):
            for cand in (
                dataset_root / "images" / split,
                dataset_root / split / "images",
            ):
                if cand.is_dir():
                    split_entries[split] = str(cand)
                    break

    label_counts: Counter[str] = Counter()
    source_groups: set[str] = set()
    split_counts: Dict[str, int] = {}
    labeled_by_split: Counter[str] = Counter()
    split_samples: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    labeled_frames = 0
    empty_frames = 0
    missing_image_frames = 0
    total_missing_label_files = 0
    cancelled = False

    for split_name, entry in split_entries.items():
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        images, split_root = _resolve_yolo_split_images(
            entry,
            dataset_root=dataset_root,
            yaml_dir=yaml_dir,
            issues=issues,
            split_name=split_name,
            allowed_roots=allowed_roots,
        )
        split_counts[split_name] = len(images)
        missing_labels_in_split = 0

        for img_path in images:
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            if check_images and not img_path.is_file():
                missing_image_frames += 1
                continue
            group = infer_source_group(
                img_path, split_root=split_root, group_regex=compiled_regex
            )
            sample_rel_key = img_path.name
            if split_root is not None:
                try:
                    rel_p = img_path.resolve().relative_to(split_root.resolve())
                    stripped_parts = _strip_leading_split_dirs(rel_p.parts)
                    if stripped_parts:
                        sample_rel_key = "/".join(stripped_parts)
                except (ValueError, OSError):
                    pass
            split_samples[split_name].append((sample_rel_key, group))
            label_path = _yolo_label_path_for_image(img_path)
            label_path = _enforce_allowed_read_path(
                label_path, allowed_roots, context=f"YOLO {split_name} label"
            )
            if not label_path.is_file():
                missing_labels_in_split += 1
                total_missing_label_files += 1
                empty_frames += 1
                continue
            valid_objs, _errs = _validate_yolo_label_file(
                label_path,
                nc=nc,
                names=names,
                kpt_shape=kpt_shape,
                issues=issues,
                label_counts=label_counts,
            )
            if valid_objs > 0:
                labeled_frames += 1
                labeled_by_split[split_name] += 1
                source_groups.add(group)
            else:
                empty_frames += 1

        if images and missing_labels_in_split == len(images):
            _emit_issue(
                issues,
                severity="error",
                code="yolo_missing_labels",
                path=str(split_root or dataset_root),
                message=(
                    f"All {len(images)} image(s) in {split_name!r} split are missing "
                    "matching .txt label files."
                ),
            )

    summary = _finalize_training_summary(
        dataset_format="yolo",
        root=yaml_path or root,
        label_counts=label_counts,
        source_groups=source_groups,
        labeled_frames=labeled_frames,
        empty_frames=empty_frames,
        missing_image_frames=missing_image_frames,
        split_counts=split_counts,
        split_samples=split_samples,
        min_class_examples=min_class_examples,
        issues=issues,
        labeled_by_split=labeled_by_split,
        missing_label_files=total_missing_label_files,
    )
    if cancelled:
        summary["cancelled"] = True
        summary["ready"] = False
    return summary, issues


def _resolve_coco_image_path(
    json_path: Path,
    file_name: str,
    *,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Optional[Path]:
    raw = str(file_name or "").replace("\\", "/").strip()
    if (
        not raw
        or raw.startswith("/")
        or ".." in Path(raw).parts
        or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha())
    ):
        return None
    for idx, base in enumerate(
        (
            json_path.parent,
            json_path.parent / "images",
            json_path.parent.parent,
            json_path.parent.parent / "images",
        )
    ):
        cand = base / raw
        if not cand.is_file():
            continue
        try:
            return _enforce_allowed_read_path(cand, allowed_roots, context="COCO image")
        except PermissionError:
            # Probing parent fallback dirs outside allowed_roots must not mask a valid image or error out.
            if idx >= 2:
                continue
            raise
    return None


def audit_coco_dataset(
    target_path: str | Path,
    *,
    min_class_examples: int = 5,
    check_images: bool = True,
    group_regex: Optional[str] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Audit COCO JSON dataset(s) for references, bboxes, images, and split leakage."""
    allowed_roots = _normalize_read_roots(allowed_read_roots)
    compiled_regex = _compile_group_regex(group_regex)
    root = _enforce_allowed_read_path(
        Path(target_path), allowed_roots, context="COCO dataset root"
    )
    issues: List[Dict[str, Any]] = []
    coco_files = _find_coco_json_files(root, allowed_roots=allowed_roots)

    label_counts: Counter[str] = Counter()
    source_groups: set[str] = set()
    split_counts: Dict[str, int] = defaultdict(int)
    labeled_by_split: Counter[str] = Counter()
    split_samples: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    labeled_frames = 0
    empty_frames = 0
    missing_image_frames = 0
    cancelled = False

    for split_name, json_path in coco_files:
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        json_path = _enforce_allowed_read_path(
            json_path, allowed_roots, context="COCO annotations JSON"
        )
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            _emit_issue(
                issues,
                severity="error",
                code="coco_invalid_json",
                path=str(json_path),
                message=f"Could not parse COCO JSON: {exc}",
            )
            continue

        cat_by_id: Dict[int, str] = {}
        for cat in payload.get("categories", []):
            if not isinstance(cat, dict) or "id" not in cat:
                continue
            try:
                cid = int(cat["id"])
            except (TypeError, ValueError):
                continue
            cat_by_id[cid] = str(cat.get("name") or f"category_{cid}")

        img_by_id: Dict[int, Dict[str, Any]] = {}
        group_by_img_id: Dict[int, str] = {}
        for img in payload.get("images", []):
            if not isinstance(img, dict) or "id" not in img:
                continue
            try:
                iid = int(img["id"])
            except (TypeError, ValueError):
                continue
            if iid in img_by_id:
                _emit_issue(
                    issues,
                    severity="warning",
                    code="coco_duplicate_image_id",
                    path=str(json_path),
                    message=f"Duplicate COCO image id={iid} in {json_path.name}.",
                )
                continue
            img_by_id[iid] = img
            split_counts[split_name] += 1
            file_name = str(img.get("file_name") or "").strip()
            group = infer_source_group(
                file_name or f"image_{iid}", group_regex=compiled_regex
            )
            group_by_img_id[iid] = group
            norm_fn = file_name.replace("\\", "/").lstrip("/")
            fn_parts = _strip_leading_split_dirs(Path(norm_fn).parts)
            sample_rel_key = "/".join(fn_parts) if fn_parts else str(iid)
            split_samples[split_name].append((sample_rel_key, group))
            if check_images:
                if (
                    _resolve_coco_image_path(
                        json_path, file_name, allowed_roots=allowed_roots
                    )
                    is None
                ):
                    missing_image_frames += 1

        ann_count_per_img: Counter[int] = Counter()
        for ann in payload.get("annotations", []):
            if not isinstance(ann, dict):
                continue
            try:
                iid = int(ann.get("image_id"))
                cid = int(ann.get("category_id"))
            except (TypeError, ValueError):
                _emit_issue(
                    issues,
                    severity="error",
                    code="coco_broken_reference",
                    path=str(json_path),
                    message="COCO annotation is missing valid integer image_id/category_id.",
                )
                continue
            if iid not in img_by_id:
                _emit_issue(
                    issues,
                    severity="error",
                    code="coco_broken_reference",
                    path=str(json_path),
                    message=f"COCO annotation references unknown image_id={iid}.",
                )
                continue
            if cid not in cat_by_id:
                _emit_issue(
                    issues,
                    severity="error",
                    code="coco_broken_reference",
                    path=str(json_path),
                    message=f"COCO annotation references unknown category_id={cid}.",
                )
                continue
            bbox = ann.get("bbox")
            if bbox is not None:
                if (
                    not isinstance(bbox, (list, tuple))
                    or len(bbox) != 4
                    or not all(
                        isinstance(v, (int, float)) and math.isfinite(float(v))
                        for v in bbox
                    )
                    or float(bbox[2]) <= 0.0
                    or float(bbox[3]) <= 0.0
                ):
                    _emit_issue(
                        issues,
                        severity="error",
                        code="coco_invalid_bbox",
                        path=str(json_path),
                        message=f"COCO annotation for image_id={iid} has invalid bbox {bbox!r}.",
                    )
                    continue
            ann_count_per_img[iid] += 1
            label_counts[cat_by_id[cid]] += 1

        for iid in img_by_id:
            if ann_count_per_img.get(iid, 0) > 0:
                labeled_frames += 1
                labeled_by_split[split_name] += 1
                source_groups.add(group_by_img_id[iid])
            else:
                empty_frames += 1

    summary = _finalize_training_summary(
        dataset_format="coco",
        root=root,
        label_counts=label_counts,
        source_groups=source_groups,
        labeled_frames=labeled_frames,
        empty_frames=empty_frames,
        missing_image_frames=missing_image_frames,
        split_counts=dict(split_counts),
        split_samples=split_samples,
        min_class_examples=min_class_examples,
        issues=issues,
        labeled_by_split=labeled_by_split,
    )
    if cancelled:
        summary["cancelled"] = True
        summary["ready"] = False
    return summary, issues


def audit_dataset_for_training(
    target_path: str | Path,
    *,
    min_class_examples: int = 5,
    check_images: bool = True,
    group_regex: Optional[str] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Auto-detect and audit YOLO or COCO datasets; returns ``None`` for LabelMe inputs."""
    allowed_roots = _normalize_read_roots(allowed_read_roots)
    checked_target = _enforce_allowed_read_path(
        Path(target_path), allowed_roots, context="dataset root"
    )
    fmt, _ = detect_training_dataset_format(checked_target, allowed_roots=allowed_roots)
    if fmt == "yolo":
        return audit_yolo_dataset(
            checked_target,
            min_class_examples=min_class_examples,
            check_images=check_images,
            group_regex=group_regex,
            allowed_read_roots=allowed_read_roots,
            cancel_check=cancel_check,
        )
    if fmt == "coco":
        return audit_coco_dataset(
            checked_target,
            min_class_examples=min_class_examples,
            check_images=check_images,
            group_regex=group_regex,
            allowed_read_roots=allowed_read_roots,
            cancel_check=cancel_check,
        )
    return None
