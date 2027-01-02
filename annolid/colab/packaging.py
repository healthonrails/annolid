from __future__ import annotations

import json
import re
import shlex
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import yaml

from .models import ColabPredictRequest, ColabTrainRequest
from .runner_snippets import (
    SNIPPET_ATOMIC_COPY_TO_DRIVE,
    SNIPPET_ENSURE_YOLO_LABELME_QT,
    SNIPPET_FILTER_SUPPORTED_CLI_FLAGS,
    SNIPPET_NORMALIZE_YOLO_YAML,
    SNIPPET_PACKAGE_OUTPUT_DIR,
    SNIPPET_SAFE_EXTRACT_ZIP,
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

_MODEL_EXTRAS: dict[str, tuple[str, ...]] = {
    "yolo": ("yolo",),
    "yolo_labelme": ("yolo",),
    "fast_pose": ("ml", "training"),
    "dino_kpseg": ("ml", "training"),
    "maskrcnn_detectron2": ("ml", "training"),
    "keypoint_rcnn": ("ml", "training"),
    "tcn_behavior": ("ml", "training"),
    "polygon_classifier": ("ml", "scientific"),
    "behavior_classifier": ("ml", "scientific"),
}


def required_extras_for_model(model_name: str) -> tuple[str, ...]:
    key = str(model_name or "").strip().lower()
    return _MODEL_EXTRAS.get(key, ("ml",))


def build_pip_install_spec(base_spec: str, model_name: str) -> str:
    """Attach model-appropriate Annolid extras when installing from PyPI/git."""
    raw = str(base_spec or "annolid").strip() or "annolid"
    if "[" in raw and "]" in raw:
        return raw
    extras = ",".join(required_extras_for_model(model_name))
    if not extras:
        return raw
    # git+https://... or editable path vs package name
    if raw.startswith(("git+", "http://", "https://")):
        return f"annolid[{extras}] @ {raw}"
    return f"{raw}[{extras}]"


def _is_local_weight_file(weights: Optional[str]) -> Optional[Path]:
    raw = str(weights or "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    return None


def _write_weight_with_sidecars(
    zf: zipfile.ZipFile,
    local_weights: Path,
    *,
    allowed_read_roots: Optional[Sequence[Path]] = None,
) -> tuple[str, int]:
    """Write a local weight file (plus FastPose ``.fastpose.json`` / ONNX ``.data`` sidecars) into ``zf``."""
    weights_entry = f"weights/{local_weights.name}"
    zf.write(local_weights, weights_entry)
    written = 1
    if local_weights.suffix.lower() == ".onnx":
        for sidecar in (
            local_weights.with_suffix(".fastpose.json"),
            local_weights.with_name(f"{local_weights.name}.data"),
        ):
            if sidecar.is_file():
                checked = _validate_allowed_read(sidecar, allowed_read_roots)
                zf.write(checked, f"weights/{checked.name}")
                written += 1
    return weights_entry, written


@dataclass(frozen=True)
class StagedInputBundle:
    archive_path: Path
    dataset_entry: str  # relative path inside extracted input dir (e.g. "data.yaml", "dataset", "source/video.mp4")
    weights_entry: Optional[str] = (
        None  # relative path inside extracted input dir if local weights were bundled
    )
    extra_dataset_entry: Optional[str] = (
        None  # optional COCO dataset dir for maskrcnn predict
    )
    file_count: int = 0
    archive_bytes: int = 0
    notes: tuple[str, ...] = ()


def _normalize_allowed_roots(
    allowed_read_roots: Optional[Sequence[Path]],
) -> Optional[Tuple[Path, ...]]:
    if not allowed_read_roots:
        return None
    return tuple(Path(root).expanduser().resolve() for root in allowed_read_roots)


def _validate_allowed_read(
    path: Path, allowed_read_roots: Optional[Sequence[Path]] = None
) -> Path:
    resolved = path.expanduser().resolve()
    if not allowed_read_roots:
        return resolved
    for root in allowed_read_roots:
        root_resolved = (
            root
            if isinstance(root, Path) and root.is_absolute()
            else Path(root).expanduser().resolve()
        )
        if resolved == root_resolved or resolved.is_relative_to(root_resolved):
            return resolved
    raise PermissionError(f"Refusing to package path outside allowed roots: {resolved}")


def _write_dir_to_zip(
    zf: zipfile.ZipFile,
    src_dir: Path,
    arc_prefix: str,
    *,
    allowed_read_roots: Optional[Sequence[Path]] = None,
) -> int:
    norm_roots = _normalize_allowed_roots(allowed_read_roots)
    count = 0
    src_resolved = _validate_allowed_read(src_dir, norm_roots)
    for path in sorted(src_resolved.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src_resolved)
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        # Reject symlinks escaping src_dir or allowed_read_roots.
        resolved_target = path.resolve()
        if path.is_symlink() and not resolved_target.is_relative_to(src_resolved):
            raise PermissionError(
                f"Refusing to package symlink escaping dataset root: {path} -> {resolved_target}"
            )
        _validate_allowed_read(resolved_target, norm_roots)
        arcname = f"{arc_prefix}/{rel.as_posix()}" if arc_prefix else rel.as_posix()
        zf.write(resolved_target, arcname)
        count += 1
    return count


def _write_json_dataset_to_zip(
    zf: zipfile.ZipFile,
    src_json: Path,
    *,
    prefix: str = "dataset",
    allowed_read_roots: Optional[Sequence[Path]] = None,
    image_root: Optional[Path] = None,
) -> int:
    """Package a single JSON annotation file plus ONLY its referenced media assets.

    Avoids sweeping unrelated sibling files or secrets from ``src_json.parent``.
    """
    norm_roots = _normalize_allowed_roots(allowed_read_roots)
    src_resolved = _validate_allowed_read(src_json, norm_roots)
    parent_dir = src_resolved.parent.resolve()
    parent_images = (parent_dir.parent / "images").resolve()
    search_bases: list[Tuple[Path, str]] = [
        (parent_dir, ""),
        ((parent_dir / "images").resolve(), "images"),
    ]
    if image_root is not None:
        img_root_res = image_root.expanduser().resolve()
        if img_root_res.is_dir():
            search_bases.append((img_root_res, "images"))
    if parent_images.is_dir() and (
        norm_roots is None
        or any(
            parent_images == r or parent_images.is_relative_to(r) for r in norm_roots
        )
    ):
        search_bases.append((parent_images, "images"))

    written_arcnames: set[str] = set()

    def _add_file(file_path: Path, arc_rel: str) -> None:
        resolved = _validate_allowed_read(file_path, norm_roots)
        if not resolved.is_file():
            return
        arcname = f"{prefix}/{arc_rel.lstrip('/')}" if prefix else arc_rel.lstrip("/")
        if arcname in written_arcnames:
            return
        zf.write(resolved, arcname)
        written_arcnames.add(arcname)

    _add_file(src_resolved, src_resolved.name)

    # Include adjacent pose schema metadata if present.
    for schema_path in sorted(parent_dir.glob("pose_schema*.json")):
        if schema_path.is_file() and not schema_path.is_symlink():
            _add_file(schema_path, schema_path.name)

    try:
        payload = json.loads(src_resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return len(written_arcnames)
    if not isinstance(payload, dict):
        return len(written_arcnames)

    referenced_relpaths: list[str] = []
    if isinstance(payload.get("images"), list):
        for img in payload["images"]:
            if isinstance(img, dict) and str(img.get("file_name") or "").strip():
                referenced_relpaths.append(str(img["file_name"]).strip())
    elif (
        isinstance(payload.get("shapes"), list)
        and str(payload.get("imagePath") or "").strip()
    ):
        referenced_relpaths.append(str(payload["imagePath"]).strip())

    for raw_ref in referenced_relpaths:
        norm_ref = raw_ref.replace("\\", "/")
        if norm_ref.startswith("/") or (len(norm_ref) >= 2 and norm_ref[1] == ":"):
            continue
        ref_path = Path(norm_ref)
        if ref_path.is_absolute() or ref_path.drive or ".." in ref_path.parts:
            continue
        for base, arc_sub in search_bases:
            cand = (base / ref_path).resolve()
            if not cand.is_relative_to(base):
                continue
            if cand.is_file():
                rel_sub = cand.relative_to(base).as_posix()
                rel_arc = f"{arc_sub}/{rel_sub}" if arc_sub else rel_sub
                _add_file(cand, rel_arc)
                break

    return len(written_arcnames)


def _resolve_yolo_split_path(
    base_root: Path, yaml_dir: Path, entry: str
) -> Optional[Path]:
    raw = Path(str(entry).strip()).expanduser()
    candidates = [raw] if raw.is_absolute() else [base_root / raw, yaml_dir / raw]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    return None


def _find_corresponding_yolo_labels_dir(images_dir: Path) -> Optional[Path]:
    parts = list(images_dir.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            cand = Path(*parts[:idx], "labels", *parts[idx + 1 :])
            if cand.is_dir():
                return cand.resolve()
    nested_sibling = images_dir.parent / "labels" / images_dir.name
    if nested_sibling.is_dir():
        return nested_sibling.resolve()
    sibling = images_dir.parent / "labels"
    if sibling.is_dir():
        # Never copy a multi-split labels/ root into a single split's labels/<split>/ archive.
        if images_dir.name.lower() in {"train", "val", "valid", "validation", "test"}:
            has_split_subdirs = any(
                (sibling / sp).is_dir()
                for sp in ("train", "val", "valid", "validation", "test")
            )
            if has_split_subdirs:
                return None
        return sibling.resolve()
    return None


def _write_flat_yolo_split_dir_to_zip(
    zf: zipfile.ZipFile,
    src_dir: Path,
    img_arc_prefix: str,
    lbl_arc_prefix: str,
    *,
    allowed_read_roots: Optional[Sequence[Path]] = None,
) -> int:
    """Package a split directory whose label ``.txt`` files may sit beside images."""
    count = 0
    src_resolved = _validate_allowed_read(src_dir, allowed_read_roots)
    for path in sorted(src_resolved.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src_resolved)
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        resolved_target = path.resolve()
        if path.is_symlink() and not resolved_target.is_relative_to(src_resolved):
            raise PermissionError(
                f"Refusing to package symlink escaping dataset root: {path} -> {resolved_target}"
            )
        _validate_allowed_read(resolved_target, allowed_read_roots)
        is_label_txt = path.suffix.lower() == ".txt" and path.name.lower() not in {
            "classes.txt",
            "labels.txt",
        }
        prefix = lbl_arc_prefix if is_label_txt else img_arc_prefix
        arcname = f"{prefix}/{rel.as_posix()}" if prefix else rel.as_posix()
        zf.write(resolved_target, arcname)
        count += 1
    return count


def _package_yolo_yaml_dataset(
    yaml_path: Path,
    archive_path: Path,
    *,
    allowed_read_roots: Optional[Sequence[Path]] = None,
) -> StagedInputBundle:
    """Create a portable zip archive from a YOLO data.yaml without mutating the source."""
    yaml_resolved = _validate_allowed_read(yaml_path, allowed_read_roots)
    raw_cfg = yaml.safe_load(yaml_resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Expected a YAML mapping in {yaml_resolved}")

    yaml_dir = yaml_resolved.parent
    raw_base = raw_cfg.get("path")
    if raw_base:
        base_cand = Path(str(raw_base)).expanduser()
        base_root = (
            base_cand.resolve()
            if base_cand.is_absolute()
            else (yaml_dir / base_cand).resolve()
        )
        if not base_root.exists():
            base_root = yaml_dir
    else:
        base_root = yaml_dir
    _validate_allowed_read(base_root, allowed_read_roots)

    portable_cfg: dict[str, Any] = dict(raw_cfg)
    portable_cfg["path"] = "."
    file_count = 0
    notes: list[str] = []

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for split_key in ("train", "val", "test"):
            split_val = raw_cfg.get(split_key)
            if not split_val:
                continue
            entries = split_val if isinstance(split_val, list) else [split_val]
            portable_entries: list[str] = []
            for idx, entry in enumerate(entries):
                resolved = _resolve_yolo_split_path(base_root, yaml_dir, str(entry))
                if resolved is None:
                    notes.append(f"Skipped missing split entry {split_key}={entry}")
                    continue
                resolved = _validate_allowed_read(resolved, allowed_read_roots)
                suffix = f"_{idx}" if len(entries) > 1 else ""
                if resolved.is_dir():
                    img_arc = f"images/{split_key}{suffix}"
                    lbl_arc = f"labels/{split_key}{suffix}"
                    labels_dir = _find_corresponding_yolo_labels_dir(resolved)
                    if labels_dir is not None and labels_dir != resolved:
                        file_count += _write_dir_to_zip(
                            zf,
                            resolved,
                            img_arc,
                            allowed_read_roots=allowed_read_roots,
                        )
                        file_count += _write_dir_to_zip(
                            zf,
                            labels_dir,
                            lbl_arc,
                            allowed_read_roots=allowed_read_roots,
                        )
                    else:
                        file_count += _write_flat_yolo_split_dir_to_zip(
                            zf,
                            resolved,
                            img_arc,
                            lbl_arc,
                            allowed_read_roots=allowed_read_roots,
                        )
                    portable_entries.append(img_arc)
                elif resolved.is_file():
                    # Handle .txt image list file by bundling listed images + matching labels.
                    if resolved.suffix.lower() == ".txt":
                        img_arc = f"images/{split_key}{suffix}"
                        lbl_arc = f"labels/{split_key}{suffix}"
                        listed_arcs: list[str] = []
                        used_stems: set[str] = set()
                        for line in resolved.read_text(encoding="utf-8").splitlines():
                            item = line.strip()
                            if not item or item.startswith("#"):
                                continue
                            raw_item = Path(item).expanduser()
                            if raw_item.is_absolute():
                                img_path = raw_item.resolve()
                            else:
                                img_path = (resolved.parent / raw_item).resolve()
                                if not img_path.is_file():
                                    base_cand = (base_root / raw_item).resolve()
                                    if base_cand.is_file():
                                        img_path = base_cand
                                    else:
                                        yaml_cand = (yaml_dir / raw_item).resolve()
                                        if yaml_cand.is_file():
                                            img_path = yaml_cand
                            img_path = _validate_allowed_read(
                                img_path, allowed_read_roots
                            )
                            if not img_path.is_file():
                                continue
                            base_stem = img_path.stem
                            unique_stem = base_stem
                            dup_idx = 1
                            while unique_stem.lower() in used_stems:
                                unique_stem = f"{base_stem}_{dup_idx}"
                                dup_idx += 1
                            used_stems.add(unique_stem.lower())
                            arc_img = f"{img_arc}/{unique_stem}{img_path.suffix}"
                            zf.write(img_path, arc_img)
                            file_count += 1
                            listed_arcs.append(f"./{arc_img}")
                            # Check matching label .txt
                            lbl_cand = img_path.with_suffix(".txt")
                            if not lbl_cand.is_file():
                                parts = list(img_path.parts)
                                for p_idx in range(len(parts) - 1, -1, -1):
                                    if parts[p_idx].lower() == "images":
                                        alt = Path(
                                            *parts[:p_idx],
                                            "labels",
                                            *parts[p_idx + 1 :],
                                        ).with_suffix(".txt")
                                        if alt.is_file():
                                            lbl_cand = alt
                                            break
                            if lbl_cand.is_file():
                                lbl_cand = _validate_allowed_read(
                                    lbl_cand, allowed_read_roots
                                )
                                zf.write(lbl_cand, f"{lbl_arc}/{unique_stem}.txt")
                                file_count += 1
                        manifest_name = f"{split_key}{suffix}.txt"
                        zf.writestr(manifest_name, "\n".join(listed_arcs) + "\n")
                        file_count += 1
                        portable_entries.append(manifest_name)
                    else:
                        arc_file = f"splits/{split_key}{suffix}/{resolved.name}"
                        zf.write(resolved, arc_file)
                        file_count += 1
                        portable_entries.append(arc_file)
            if portable_entries:
                portable_cfg[split_key] = (
                    portable_entries[0]
                    if len(portable_entries) == 1
                    else portable_entries
                )
            else:
                portable_cfg.pop(split_key, None)

        # Preserve pose_schema.json or labels.txt next to data.yaml if present
        for extra_name in ("pose_schema.json", "labels.txt", "classes.txt"):
            extra_file = yaml_dir / extra_name
            if extra_file.is_file():
                extra_resolved = extra_file.resolve()
                if (
                    extra_resolved != yaml_dir
                    and yaml_dir not in extra_resolved.parents
                ):
                    raise PermissionError(
                        f"Refusing to package sidecar symlink escaping dataset directory: {extra_file}"
                    )
                extra_resolved = _validate_allowed_read(
                    extra_resolved, allowed_read_roots
                )
                zf.write(extra_resolved, extra_name)
                file_count += 1

        zf.writestr(
            "data.yaml",
            yaml.safe_dump(portable_cfg, sort_keys=False),
        )
        file_count += 1

    return StagedInputBundle(
        archive_path=archive_path,
        dataset_entry="data.yaml",
        file_count=file_count,
        archive_bytes=int(archive_path.stat().st_size),
        notes=tuple(notes),
    )


def _package_generic_yaml_spec(
    yaml_path: Path,
    archive_path: Path,
    *,
    allowed_read_roots: Optional[Sequence[Path]] = None,
) -> StagedInputBundle:
    """Package a LabelMe/COCO/DINO spec.yaml + referenced dataset dirs portably."""
    yaml_resolved = _validate_allowed_read(yaml_path, allowed_read_roots)
    raw_cfg = yaml.safe_load(yaml_resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Expected a YAML mapping in {yaml_resolved}")

    yaml_dir = yaml_resolved.parent
    base_root = yaml_dir
    raw_path = raw_cfg.get("path")
    if raw_path:
        cand_root = Path(str(raw_path)).expanduser()
        base_root = (
            cand_root.resolve()
            if cand_root.is_absolute()
            else (yaml_dir / cand_root).resolve()
        )
        base_root = _validate_allowed_read(base_root, allowed_read_roots)
    portable_cfg: dict[str, Any] = dict(raw_cfg)
    if "path" in portable_cfg:
        portable_cfg["path"] = "."

    file_count = 0
    notes: list[str] = []

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        raw_image_root = raw_cfg.get("image_root") or raw_cfg.get("images")
        resolved_image_root: Optional[Path] = None
        if isinstance(raw_image_root, (str, Path)) and str(raw_image_root).strip():
            cand_ir = Path(str(raw_image_root)).expanduser()
            resolved_image_root = (
                cand_ir.resolve()
                if cand_ir.is_absolute()
                else (base_root / cand_ir).resolve()
            )
            resolved_image_root = _validate_allowed_read(
                resolved_image_root, allowed_read_roots
            )

        for key in (
            "image_root",
            "images",
            "train",
            "val",
            "valid",
            "test",
            "train_images",
            "val_images",
            "test_images",
            "train_ann",
            "val_ann",
            "test_ann",
            "images_dir",
            "annotations",
            "train_csv",
            "test_csv",
            "pose_schema",
        ):
            val = raw_cfg.get(key)
            if not val or not isinstance(val, (str, Path)):
                continue
            cand = Path(str(val)).expanduser()
            if cand.is_absolute():
                resolved = cand.resolve()
            else:
                candidate_base = (base_root / cand).resolve()
                candidate_yaml = (yaml_dir / cand).resolve()
                resolved = candidate_base if candidate_base.exists() else candidate_yaml
            resolved = _validate_allowed_read(resolved, allowed_read_roots)
            if not resolved.exists():
                notes.append(f"Skipped missing spec path {key}={val}")
                continue
            if resolved.is_dir():
                if resolved == base_root and key in {"image_root", "images"}:
                    portable_cfg[key] = "."
                    continue
                arc_dir = f"data/{key}"
                file_count += _write_dir_to_zip(
                    zf,
                    resolved,
                    arc_dir,
                    allowed_read_roots=allowed_read_roots,
                )
                portable_cfg[key] = arc_dir
            elif resolved.is_file():
                if resolved.suffix.lower() == ".json" and key in {
                    "train",
                    "val",
                    "valid",
                    "test",
                    "train_ann",
                    "val_ann",
                    "test_ann",
                    "annotations",
                }:
                    arc_prefix = f"data/{key}"
                    file_count += _write_json_dataset_to_zip(
                        zf,
                        resolved,
                        prefix=arc_prefix,
                        allowed_read_roots=allowed_read_roots,
                        image_root=resolved_image_root,
                    )
                    portable_cfg[key] = f"{arc_prefix}/{resolved.name}"
                elif resolved.suffix.lower() == ".jsonl" and key in {
                    "train",
                    "val",
                    "valid",
                    "test",
                }:
                    arc_prefix = f"data/{key}"
                    rewritten_lines: list[str] = []
                    used_stems: set[str] = set()
                    for line in resolved.read_text(encoding="utf-8").splitlines():
                        stripped = line.strip()
                        if not stripped:
                            continue
                        try:
                            rec = json.loads(stripped)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(rec, dict):
                            continue
                        rec_copy = dict(rec)
                        img_raw = rec.get("image_path")
                        js_raw = rec.get("json_path")
                        stem_base = (
                            Path(str(img_raw)).stem
                            if isinstance(img_raw, str) and img_raw
                            else f"sample_{len(used_stems)}"
                        )
                        unique_stem = stem_base
                        dup_i = 1
                        while unique_stem.lower() in used_stems:
                            unique_stem = f"{stem_base}_{dup_i}"
                            dup_i += 1
                        used_stems.add(unique_stem.lower())
                        if isinstance(img_raw, str) and img_raw.strip():
                            img_p = Path(img_raw.strip()).expanduser()
                            if not img_p.is_absolute():
                                img_p = (resolved.parent / img_p).resolve()
                            img_p = _validate_allowed_read(img_p, allowed_read_roots)
                            if img_p.is_file():
                                arc_img = (
                                    f"{arc_prefix}/files/{unique_stem}{img_p.suffix}"
                                )
                                zf.write(img_p, arc_img)
                                file_count += 1
                                rec_copy["image_path"] = (
                                    f"files/{unique_stem}{img_p.suffix}"
                                )
                        if isinstance(js_raw, str) and js_raw.strip():
                            js_p = Path(js_raw.strip()).expanduser()
                            if not js_p.is_absolute():
                                js_p = (resolved.parent / js_p).resolve()
                            js_p = _validate_allowed_read(js_p, allowed_read_roots)
                            if js_p.is_file():
                                arc_js = f"{arc_prefix}/files/{unique_stem}.json"
                                zf.write(js_p, arc_js)
                                file_count += 1
                                rec_copy["json_path"] = f"files/{unique_stem}.json"
                        rewritten_lines.append(
                            json.dumps(rec_copy, separators=(",", ":"))
                        )
                    arc_file = f"{arc_prefix}/{resolved.name}"
                    zf.writestr(
                        arc_file,
                        ("\n".join(rewritten_lines) + "\n") if rewritten_lines else "",
                    )
                    file_count += 1
                    portable_cfg[key] = arc_file
                else:
                    arc_file = f"data/{key}/{resolved.name}"
                    zf.write(resolved, arc_file)
                    file_count += 1
                    portable_cfg[key] = arc_file

        raw_sessions = raw_cfg.get("sessions")
        if isinstance(raw_sessions, list):
            portable_sessions: list[Any] = []
            for s_idx, sess in enumerate(raw_sessions):
                if not isinstance(sess, dict):
                    portable_sessions.append(sess)
                    continue
                sess_copy = dict(sess)
                for skey in ("features", "labels", "tracking_csv", "boris_csv"):
                    sval = sess.get(skey)
                    if not sval or not isinstance(sval, (str, Path)):
                        continue
                    scand = Path(str(sval)).expanduser()
                    if scand.is_absolute():
                        sresolved = scand.resolve()
                    else:
                        cand_b = (base_root / scand).resolve()
                        cand_y = (yaml_dir / scand).resolve()
                        sresolved = cand_b if cand_b.exists() else cand_y
                    sresolved = _validate_allowed_read(sresolved, allowed_read_roots)
                    if not sresolved.is_file():
                        notes.append(
                            f"Skipped missing session path sessions[{s_idx}].{skey}={sval}"
                        )
                        continue
                    arc_file = f"data/sessions/s{s_idx}_{skey}_{sresolved.name}"
                    zf.write(sresolved, arc_file)
                    file_count += 1
                    sess_copy[skey] = arc_file
                portable_sessions.append(sess_copy)
            portable_cfg["sessions"] = portable_sessions

        for vid_key in ("train_video", "train_videos", "test_video", "test_videos"):
            raw_pairs = raw_cfg.get(vid_key)
            if not isinstance(raw_pairs, list):
                continue
            portable_pairs: list[Any] = []
            for p_idx, pair in enumerate(raw_pairs):
                is_dict_pair = isinstance(pair, dict)
                if is_dict_pair:
                    ann_key = next(
                        (
                            k
                            for k in ("annotation_dir", "video_dir", "dir")
                            if pair.get(k)
                        ),
                        None,
                    )
                    lbl_key = next(
                        (k for k in ("label_csv", "labels", "csv") if pair.get(k)),
                        None,
                    )
                    if not ann_key or not lbl_key:
                        portable_pairs.append(pair)
                        continue
                    elems = [pair[ann_key], pair[lbl_key]]
                elif isinstance(pair, (list, tuple)) and len(pair) == 2:
                    ann_key = lbl_key = None
                    elems = [pair[0], pair[1]]
                else:
                    portable_pairs.append(pair)
                    continue
                new_pair: list[str] = []
                for elem_idx, raw_elem in enumerate(elems):
                    ecand = Path(str(raw_elem)).expanduser()
                    if ecand.is_absolute():
                        eres = ecand.resolve()
                    else:
                        cand_b = (base_root / ecand).resolve()
                        cand_y = (yaml_dir / ecand).resolve()
                        eres = cand_b if cand_b.exists() else cand_y
                    eres = _validate_allowed_read(eres, allowed_read_roots)
                    if not eres.exists():
                        notes.append(
                            f"Skipped missing path {vid_key}[{p_idx}][{elem_idx}]={raw_elem}"
                        )
                        new_pair.append(str(raw_elem))
                        continue
                    if eres.is_dir():
                        arc_d = f"data/{vid_key}/p{p_idx}_{elem_idx}"
                        file_count += _write_dir_to_zip(
                            zf, eres, arc_d, allowed_read_roots=allowed_read_roots
                        )
                        new_pair.append(arc_d)
                    else:
                        arc_f = f"data/{vid_key}/p{p_idx}_{elem_idx}_{eres.name}"
                        zf.write(eres, arc_f)
                        file_count += 1
                        new_pair.append(arc_f)
                if is_dict_pair and ann_key and lbl_key:
                    updated = dict(pair)
                    updated[ann_key] = new_pair[0]
                    updated[lbl_key] = new_pair[1]
                    portable_pairs.append(updated)
                else:
                    portable_pairs.append(new_pair)
            portable_cfg[vid_key] = portable_pairs

        zf.writestr(
            yaml_resolved.name,
            yaml.safe_dump(portable_cfg, sort_keys=False),
        )
        file_count += 1

    return StagedInputBundle(
        archive_path=archive_path,
        dataset_entry=yaml_resolved.name,
        file_count=file_count,
        archive_bytes=int(archive_path.stat().st_size),
        notes=tuple(notes),
    )


def _validate_zip_members(zip_path: Path) -> list[str]:
    import stat

    names: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(
                    f"Refusing symlink member in zip archive: {info.filename}"
                )
            member = info.filename
            normalized = str(member or "").replace("\\", "/")
            if (
                "\x00" in normalized
                or normalized.startswith("/")
                or Path(normalized).is_absolute()
                or Path(normalized).drive
                or (len(normalized) >= 2 and normalized[1] == ":")
            ):
                raise ValueError(f"Unsafe absolute path in zip archive: {member}")
            parts = Path(normalized).parts
            if ".." in parts:
                raise ValueError(
                    f"Unsafe path traversal entry in zip archive: {member}"
                )
            names.append(member)
    return names


def _extract_local_flag_file(
    extra_args: Sequence[str], flag_name: str
) -> Optional[Path]:
    tokens = [str(tok).strip() for tok in extra_args if str(tok).strip()]
    prefix = f"{flag_name}="
    for idx, tok in enumerate(tokens):
        raw_val: Optional[str] = None
        if tok == flag_name and idx + 1 < len(tokens):
            raw_val = tokens[idx + 1]
        elif tok.startswith(prefix):
            raw_val = tok[len(prefix) :].strip()
        if raw_val:
            cand = Path(raw_val).expanduser()
            if cand.is_file():
                return cand.resolve()
    return None


def _strip_flag_from_args(extra_args: Sequence[str], flag_name: str) -> list[str]:
    tokens = [str(tok).strip() for tok in extra_args if str(tok).strip()]
    prefix = f"{flag_name}="
    out: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == flag_name:
            idx += 2
            continue
        if tok.startswith(prefix):
            idx += 1
            continue
        out.append(tok)
        idx += 1
    return out


_REPEATABLE_CLI_FLAGS = frozenset({"--override"})
_KNOWN_BOOL_CLI_FLAGS = frozenset(
    {
        "--plots",
        "--resume",
        "--save",
        "--save-csv",
        "--no-tracking",
        "--track",
        "--temporal-smooth",
        "--appearance-reid",
        "--no-onnx",
        "--pretrained",
        "--no-display",
        "--no-run-subdir",
        "--cos-lr",
        "--unfreeze-dinov3",
    }
)


def _is_cli_flag_token(tok: str) -> bool:
    """Return True for option flags like ``--batch`` or ``-b``, but False for negative numbers like ``-1``."""
    return tok.startswith("--") or bool(re.match(r"^-[A-Za-z]", tok))


def _deduplicate_extra_args(cmd: Sequence[str], extra_args: Sequence[str]) -> list[str]:
    """Drop extra_args flags already emitted as structured flags in ``cmd``."""
    emitted_flags: set[str] = set()
    for tok in cmd:
        text = str(tok).strip()
        if text.startswith("--"):
            emitted_flags.add(text.partition("=")[0])
    tokens = [str(tok).strip() for tok in extra_args if str(tok).strip()]
    out: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        flag_name, has_eq, _val = tok.partition("=")
        if (
            flag_name.startswith("--")
            and flag_name in emitted_flags
            and flag_name not in _REPEATABLE_CLI_FLAGS
        ):
            if has_eq or flag_name in _KNOWN_BOOL_CLI_FLAGS:
                idx += 1
            elif idx + 1 < len(tokens) and not _is_cli_flag_token(tokens[idx + 1]):
                idx += 2
            else:
                idx += 1
            continue
        out.append(tok)
        idx += 1
    return out


def package_training_dataset(
    dataset_path: str | Path,
    *,
    model: str,
    staging_dir: Path,
    weights: Optional[str] = None,
    extra_args: Sequence[str] = (),
    allowed_read_roots: Optional[Sequence[Path]] = None,
) -> StagedInputBundle:
    """Package a local dataset (and optional local weights) into a portable Colab zip."""
    src = Path(str(dataset_path).strip()).expanduser().resolve()
    src = _validate_allowed_read(src, allowed_read_roots)
    if not src.exists():
        raise FileNotFoundError(f"Dataset path not found: {src}")

    staging_dir.mkdir(parents=True, exist_ok=True)
    archive_path = staging_dir / "input_dataset.zip"
    model_key = str(model or "").strip().lower()
    local_weights = _is_local_weight_file(weights)
    if local_weights is not None:
        local_weights = _validate_allowed_read(local_weights, allowed_read_roots)
    weights_entry: Optional[str] = None

    if src.is_file() and src.suffix.lower() == ".zip":
        members = _validate_zip_members(src)
        shutil.copy2(src, archive_path)
        entry = "."
        for candidate in ("data.yaml", "labelme_spec.yaml", "coco_spec.yaml"):
            matches = [
                m for m in members if m.endswith(f"/{candidate}") or m == candidate
            ]
            if matches:
                entry = sorted(matches, key=len)[0]
                break
        extra_weight_count = 0
        if local_weights is not None:
            with zipfile.ZipFile(
                archive_path, "a", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                weights_entry, extra_weight_count = _write_weight_with_sidecars(
                    zf, local_weights, allowed_read_roots=allowed_read_roots
                )
        return StagedInputBundle(
            archive_path=archive_path,
            dataset_entry=entry,
            weights_entry=weights_entry,
            file_count=len(members) + extra_weight_count,
            archive_bytes=int(archive_path.stat().st_size),
        )

    if src.is_file() and src.suffix.lower() in {".yaml", ".yml"}:
        from annolid.datasets.coco import looks_like_coco_spec

        is_coco_spec = False
        try:
            peek_cfg = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
            if isinstance(peek_cfg, dict) and looks_like_coco_spec(peek_cfg):
                is_coco_spec = True
        except Exception:
            is_coco_spec = False
        if not is_coco_spec and (
            model_key == "yolo" or src.name.lower() == "data.yaml"
        ):
            bundle = _package_yolo_yaml_dataset(
                src, archive_path, allowed_read_roots=allowed_read_roots
            )
        else:
            bundle = _package_generic_yaml_spec(
                src, archive_path, allowed_read_roots=allowed_read_roots
            )
    elif src.is_dir():
        data_yaml = src / "data.yaml"
        if model_key == "yolo" and data_yaml.is_file():
            bundle = _package_yolo_yaml_dataset(
                data_yaml, archive_path, allowed_read_roots=allowed_read_roots
            )
        else:
            with zipfile.ZipFile(
                archive_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                count = _write_dir_to_zip(
                    zf, src, "dataset", allowed_read_roots=allowed_read_roots
                )
            entry = "dataset"
            dir_only_models = {
                "behavior_classifier",
                "maskrcnn_detectron2",
                "keypoint_rcnn",
            }
            if model_key in dir_only_models:
                entry = "dataset"
            elif model_key == "fast_pose":
                has_pose_dir_signals = (
                    (src / "train" / "annotations.json").is_file()
                    or (src / "labeled-data").is_dir()
                    or any(src.glob("*.json"))
                    or any(src.glob("*_annotations.ndjson"))
                )
                if not has_pose_dir_signals and (src / "labelme_spec.yaml").is_file():
                    entry = "dataset/labelme_spec.yaml"
            else:
                if (src / "data.yaml").is_file():
                    entry = "dataset/data.yaml"
                elif (src / "labelme_spec.yaml").is_file():
                    entry = "dataset/labelme_spec.yaml"
                elif (src / "coco_spec.yaml").is_file():
                    entry = "dataset/coco_spec.yaml"
            bundle = StagedInputBundle(
                archive_path=archive_path,
                dataset_entry=entry,
                file_count=count,
                archive_bytes=int(archive_path.stat().st_size),
            )
    elif src.is_file() and src.suffix.lower() in {
        ".json",
        ".slp",
        ".h5",
        ".csv",
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm",
        ".m4v",
    }:
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if src.suffix.lower() == ".json":
                count = _write_json_dataset_to_zip(
                    zf,
                    src,
                    prefix="dataset",
                    allowed_read_roots=allowed_read_roots,
                )
                entry = f"dataset/{src.name}"
            elif (
                model_key == "fast_pose"
                and src.suffix.lower() in {".csv", ".h5"}
                and src.name.startswith("CollectedData_")
            ):
                # Bundle sibling images + annotations so DLC CollectedData references resolve remotely.
                parent_dir = _validate_allowed_read(src.parent, allowed_read_roots)
                count = _write_dir_to_zip(
                    zf, parent_dir, "dataset", allowed_read_roots=allowed_read_roots
                )
                entry = f"dataset/{src.name}"
            else:
                entry = f"dataset/{src.name}"
                zf.write(src, entry)
                count = 1
                if src.suffix.lower() in {
                    ".mp4",
                    ".avi",
                    ".mov",
                    ".mkv",
                    ".webm",
                    ".m4v",
                }:
                    sib_ndjson = src.parent / f"{src.stem}_annotations.ndjson"
                    if sib_ndjson.is_file():
                        _validate_allowed_read(sib_ndjson, allowed_read_roots)
                        zf.write(sib_ndjson, f"dataset/{sib_ndjson.name}")
                        count += 1
                    sib_dir = src.with_suffix("")
                    if sib_dir.is_dir():
                        count += _write_dir_to_zip(
                            zf,
                            sib_dir,
                            f"dataset/{sib_dir.name}",
                            allowed_read_roots=allowed_read_roots,
                        )
        bundle = StagedInputBundle(
            archive_path=archive_path,
            dataset_entry=entry,
            file_count=count,
            archive_bytes=int(archive_path.stat().st_size),
        )
    else:
        raise ValueError(
            f"Unsupported dataset input {src}. Provide a YOLO data.yaml, "
            "LabelMe/COCO/TCN spec.yaml, pose file (.slp/.h5/.csv/.json), dataset folder, or .zip archive."
        )

    extra_dataset_entry: Optional[str] = bundle.extra_dataset_entry
    extra_added = 0
    if model_key == "polygon_classifier":
        local_test_csv = _extract_local_flag_file(extra_args, "--test-csv")
        if local_test_csv is not None:
            local_test_csv = _validate_allowed_read(local_test_csv, allowed_read_roots)
            extra_dataset_entry = f"dataset/test_{local_test_csv.name}"
            with zipfile.ZipFile(
                archive_path, "a", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                zf.write(local_test_csv, extra_dataset_entry)
            extra_added += 1

    if local_weights is not None:
        with zipfile.ZipFile(archive_path, "a", compression=zipfile.ZIP_DEFLATED) as zf:
            weights_entry, added_w = _write_weight_with_sidecars(
                zf, local_weights, allowed_read_roots=allowed_read_roots
            )
        extra_added += added_w

    if extra_added > 0:
        return StagedInputBundle(
            archive_path=bundle.archive_path,
            dataset_entry=bundle.dataset_entry,
            weights_entry=weights_entry,
            extra_dataset_entry=extra_dataset_entry,
            file_count=bundle.file_count + extra_added,
            archive_bytes=int(archive_path.stat().st_size),
            notes=bundle.notes,
        )
    return bundle


def package_inference_inputs(
    source_path: str | Path,
    *,
    staging_dir: Path,
    weights: Optional[str] = None,
    dataset_dir: Optional[str | Path] = None,
    allowed_read_roots: Optional[Sequence[Path]] = None,
) -> StagedInputBundle:
    """Package inference media (video/image/folder) and optional local weights into a zip."""
    src = Path(str(source_path).strip()).expanduser().resolve()
    src = _validate_allowed_read(src, allowed_read_roots)
    if not src.exists():
        raise FileNotFoundError(f"Inference source not found: {src}")

    staging_dir.mkdir(parents=True, exist_ok=True)
    archive_path = staging_dir / "input_inference.zip"
    local_weights = _is_local_weight_file(weights)
    if local_weights is not None:
        local_weights = _validate_allowed_read(local_weights, allowed_read_roots)
    weights_entry: Optional[str] = None
    extra_dataset_entry: Optional[str] = None
    file_count = 0

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if src.is_file():
            source_entry = f"source/{src.name}"
            zf.write(src, source_entry)
            file_count += 1
        else:
            source_entry = "source"
            file_count += _write_dir_to_zip(
                zf, src, source_entry, allowed_read_roots=allowed_read_roots
            )

        if local_weights is not None:
            weights_entry, added_w = _write_weight_with_sidecars(
                zf, local_weights, allowed_read_roots=allowed_read_roots
            )
            file_count += added_w

        if dataset_dir:
            ds_path = Path(str(dataset_dir).strip()).expanduser().resolve()
            ds_path = _validate_allowed_read(ds_path, allowed_read_roots)
            if not ds_path.exists():
                raise FileNotFoundError(f"Dataset directory not found: {ds_path}")
            if ds_path.is_dir():
                extra_dataset_entry = "dataset_meta"
                file_count += _write_dir_to_zip(
                    zf,
                    ds_path,
                    extra_dataset_entry,
                    allowed_read_roots=allowed_read_roots,
                )
            else:
                extra_dataset_entry = f"dataset_meta/{ds_path.name}"
                zf.write(ds_path, extra_dataset_entry)
                file_count += 1

    return StagedInputBundle(
        archive_path=archive_path,
        dataset_entry=source_entry,
        weights_entry=weights_entry,
        extra_dataset_entry=extra_dataset_entry,
        file_count=file_count,
        archive_bytes=int(archive_path.stat().st_size),
    )


_MAX_ARCHIVE_EXTRACT_BYTES = 4 * 1024 * 1024 * 1024
_MAX_ARCHIVE_EXTRACT_ENTRIES = 100_000


def _validate_archive_member_path(raw_name: str, dest: Path) -> Path:
    normalized = str(raw_name or "").replace("\\", "/")
    if (
        "\x00" in normalized
        or normalized.startswith("/")
        or (len(normalized) >= 2 and normalized[1] == ":")
    ):
        raise ValueError(
            f"Refusing to extract archive member outside destination: {raw_name}"
        )
    rel = Path(normalized)
    if rel.is_absolute() or rel.drive or ".." in rel.parts:
        raise ValueError(
            f"Refusing to extract archive member outside destination: {raw_name}"
        )
    # Check unresolved path components BEFORE calling .resolve() so symlinks inside dest
    # cannot be silently followed and overwritten.
    probe = dest
    for part in rel.parts:
        if part in {"", "."}:
            continue
        probe = probe / part
        if probe.is_symlink():
            raise ValueError(
                f"Refusing to overwrite symlink at destination: {raw_name}"
            )
    member_path = (dest / rel).resolve()
    if dest != member_path and dest not in member_path.parents:
        raise ValueError(
            f"Refusing to extract archive member outside destination: {raw_name}"
        )
    return member_path


def safe_extract_archive(archive_path: str | Path, dest_dir: str | Path) -> list[Path]:
    """Safely extract a .zip or .tar.gz archive with path-traversal protection."""
    import stat

    src = Path(archive_path).expanduser().resolve()
    dest = Path(dest_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    total_extracted_bytes = 0

    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src, "r") as zf:
            infos = zf.infolist()
            if len(infos) > _MAX_ARCHIVE_EXTRACT_ENTRIES:
                raise ValueError(
                    f"Archive contains too many entries ({len(infos)} > {_MAX_ARCHIVE_EXTRACT_ENTRIES})"
                )
            for info in infos:
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise ValueError(
                        f"Refusing to extract symlink from archive: {info.filename}"
                    )
                member_path = _validate_archive_member_path(info.filename, dest)
                if info.is_dir():
                    member_path.mkdir(parents=True, exist_ok=True)
                    continue
                member_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, open(member_path, "wb") as dst_f:
                    while True:
                        chunk = src_f.read(64 * 1024)
                        if not chunk:
                            break
                        total_extracted_bytes += len(chunk)
                        if total_extracted_bytes > _MAX_ARCHIVE_EXTRACT_BYTES:
                            raise ValueError(
                                "Extracted archive exceeds maximum allowed size limit."
                            )
                        dst_f.write(chunk)
                extracted.append(member_path)
        return extracted

    if tarfile.is_tarfile(src):
        with tarfile.open(src, "r:*") as tf:
            members = tf.getmembers()
            if len(members) > _MAX_ARCHIVE_EXTRACT_ENTRIES:
                raise ValueError(
                    f"Archive contains too many entries ({len(members)} > {_MAX_ARCHIVE_EXTRACT_ENTRIES})"
                )
            for member in members:
                if member.issym() or member.islnk():
                    raise ValueError(
                        f"Refusing to extract symlink/hardlink from archive: {member.name}"
                    )
                member_path = _validate_archive_member_path(member.name, dest)
                if member.isdir():
                    member_path.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    continue
                member_path.parent.mkdir(parents=True, exist_ok=True)
                src_obj = tf.extractfile(member)
                if src_obj is None:
                    continue
                with src_obj, open(member_path, "wb") as dst_f:
                    while True:
                        chunk = src_obj.read(64 * 1024)
                        if not chunk:
                            break
                        total_extracted_bytes += len(chunk)
                        if total_extracted_bytes > _MAX_ARCHIVE_EXTRACT_BYTES:
                            raise ValueError(
                                "Extracted archive exceeds maximum allowed size limit."
                            )
                        dst_f.write(chunk)
                extracted.append(member_path)
        return extracted

    raise ValueError(f"Unsupported archive format: {src}")


def build_remote_train_command(
    request: ColabTrainRequest,
    *,
    remote_input_root: str,
    remote_output_root: str,
    dataset_entry: str,
    weights_entry: Optional[str] = None,
    extra_dataset_entry: Optional[str] = None,
) -> list[str]:
    """Construct the exact remote `annolid-run train <model> ...` command."""
    model = str(request.model or "yolo").strip()
    remote_data = (
        remote_input_root
        if dataset_entry in {"", "."}
        else f"{remote_input_root.rstrip('/')}/{dataset_entry.lstrip('/')}"
    )
    remote_weights: Optional[str] = None
    if weights_entry:
        remote_weights = f"{remote_input_root.rstrip('/')}/{weights_entry.lstrip('/')}"
    elif request.weights and not _is_local_weight_file(request.weights):
        remote_weights = str(request.weights).strip()

    cmd: list[str] = ["annolid-run", "train", model]

    if model == "yolo":
        cmd.extend(
            ["--data", remote_data, "--project", remote_output_root, "--name", "run"]
        )
        if remote_weights:
            cmd.extend(["--weights", remote_weights])
        if request.preset:
            cmd.extend(["--preset", str(request.preset)])
        if request.epochs is not None:
            cmd.extend(["--epochs", str(int(request.epochs))])
        if request.batch is not None:
            cmd.extend(["--batch", str(int(request.batch))])
        if request.imgsz is not None:
            cmd.extend(["--imgsz", str(int(request.imgsz))])
        if request.plots:
            cmd.append("--plots")
        if request.resume:
            cmd.append("--resume")
    elif model == "fast_pose":
        cmd.extend(["--data", remote_data, "--output", remote_output_root])
        if request.preset:
            cmd.extend(["--preset", str(request.preset)])
        has_extra_init_weights = any(
            str(tok).strip() == "--init-weights"
            or str(tok).strip().startswith("--init-weights=")
            for tok in request.extra_args
        )
        if remote_weights and not has_extra_init_weights:
            cmd.extend(["--init-weights", remote_weights])
        if request.epochs is not None:
            cmd.extend(["--epochs", str(int(request.epochs))])
        if request.batch is not None:
            cmd.extend(["--batch", str(int(request.batch))])
        has_extra_input_size = any(
            str(tok).strip() == "--input-size"
            or str(tok).strip().startswith("--input-size=")
            for tok in request.extra_args
        )
        if request.imgsz is not None and not has_extra_input_size:
            cmd.extend(["--input-size", str(int(request.imgsz))])
    elif model == "dino_kpseg":
        cmd.extend(["--data", remote_data, "--output", remote_output_root])
        if request.data_format:
            cmd.extend(["--data-format", str(request.data_format)])
        if remote_weights:
            cmd.extend(["--model-name", remote_weights])
        if request.epochs is not None:
            cmd.extend(["--epochs", str(int(request.epochs))])
        if request.batch is not None:
            cmd.extend(["--batch", str(int(request.batch))])
    elif model in {"maskrcnn_detectron2", "keypoint_rcnn"}:
        cmd.extend(["--dataset-dir", remote_data, "--output-dir", remote_output_root])
        if remote_weights:
            cmd.extend(["--weights", remote_weights])
        if request.max_iterations is not None:
            cmd.extend(["--max-iterations", str(int(request.max_iterations))])
        elif request.epochs is not None:
            cmd.extend(["--max-iterations", str(int(request.epochs))])
        if request.batch is not None:
            cmd.extend(["--batch-size", str(int(request.batch))])
    elif model == "tcn_behavior":
        cmd.extend(["--config", remote_data, "--output-dir", remote_output_root])
        if request.epochs is not None:
            cmd.extend(["--epochs", str(int(request.epochs))])
    elif model == "behavior_classifier":
        cmd.extend(
            [
                "--video-folder",
                remote_data,
                "--checkpoint-dir",
                remote_output_root,
                "--tensorboard-log-dir",
                f"{remote_output_root}/tensorboard",
            ]
        )
        if request.epochs is not None:
            cmd.extend(["--epochs", str(int(request.epochs))])
        if request.batch is not None:
            cmd.extend(["--batch-size", str(int(request.batch))])
    elif model == "polygon_classifier":
        if remote_data.lower().endswith((".yaml", ".yml")):
            cmd.extend(["--run-config", remote_data])
        else:
            cmd.extend(["--train-csv", remote_data])
            if extra_dataset_entry:
                cmd.extend(
                    [
                        "--test-csv",
                        f"{remote_input_root.rstrip('/')}/{extra_dataset_entry.lstrip('/')}",
                    ]
                )
        cmd.extend(["--output-dir", remote_output_root, "--no-run-subdir"])
        if request.epochs is not None:
            cmd.extend(["--num-epochs", str(int(request.epochs))])
        if request.batch is not None:
            cmd.extend(["--batch-size", str(int(request.batch))])
    else:
        cmd.extend(["--data", remote_data, "--output", remote_output_root])
        if remote_weights:
            cmd.extend(["--weights", remote_weights])
        if request.epochs is not None:
            cmd.extend(["--epochs", str(int(request.epochs))])
        if request.batch is not None:
            cmd.extend(["--batch", str(int(request.batch))])

    extra_tokens = (
        _strip_flag_from_args(request.extra_args, "--test-csv")
        if (model == "polygon_classifier" and extra_dataset_entry)
        else list(request.extra_args)
    )
    for token in _deduplicate_extra_args(cmd, extra_tokens):
        cmd.append(token)
    return cmd


def build_remote_predict_command(
    request: ColabPredictRequest,
    *,
    remote_input_root: str,
    remote_output_root: str,
    source_entry: str,
    weights_entry: Optional[str] = None,
    extra_dataset_entry: Optional[str] = None,
) -> list[str]:
    """Construct the exact remote `annolid-run predict <model> ...` command."""
    model = str(request.model or "yolo_labelme").strip()
    remote_source = f"{remote_input_root.rstrip('/')}/{source_entry.lstrip('/')}"
    remote_weights: Optional[str] = None
    if weights_entry:
        remote_weights = f"{remote_input_root.rstrip('/')}/{weights_entry.lstrip('/')}"
    elif request.weights and not _is_local_weight_file(request.weights):
        remote_weights = str(request.weights).strip()

    cmd: list[str] = ["annolid-run", "predict", model]

    if model == "yolo_labelme":
        cmd.extend(
            [
                "--source",
                remote_source,
                "--output-dir",
                f"{remote_output_root}/predictions",
            ]
        )
        if remote_weights:
            cmd.extend(["--weights", remote_weights])
        if request.conf is not None:
            cmd.extend(["--conf", str(float(request.conf))])
        if request.iou is not None:
            cmd.extend(["--iou", str(float(request.iou))])
        if request.imgsz is not None:
            cmd.extend(["--imgsz", str(int(request.imgsz))])
        if request.batch is not None:
            cmd.extend(["--batch", str(int(request.batch))])
        if request.save_csv:
            cmd.append("--save-csv")
        if request.save_video:
            cmd.extend(["--save-video", f"{remote_output_root}/preview.mp4"])
        if request.no_tracking:
            cmd.append("--no-tracking")
        if request.classes:
            cmd.extend(["--classes", str(request.classes)])
    elif model == "yolo":
        cmd.extend(
            [
                "--source",
                remote_source,
                "--project",
                remote_output_root,
                "--name",
                "predict",
                "--save",
            ]
        )
        if remote_weights:
            cmd.extend(["--weights", remote_weights])
        if request.conf is not None:
            cmd.extend(["--conf", str(float(request.conf))])
        if request.iou is not None:
            cmd.extend(["--iou", str(float(request.iou))])
        if request.imgsz is not None:
            cmd.extend(["--imgsz", str(int(request.imgsz))])
        if not request.no_tracking:
            cmd.append("--track")
        if request.classes:
            cmd.extend(["--classes", str(request.classes)])
    elif model == "fast_pose":
        cmd.extend(
            [
                "--input",
                remote_source,
                "--out",
                f"{remote_output_root}/predictions",
            ]
        )
        if remote_weights:
            cmd.extend(["--weights", remote_weights])
        if request.conf is not None:
            cmd.extend(["--score-threshold", str(float(request.conf))])
        if request.batch is not None:
            cmd.extend(["--batch", str(int(request.batch))])
        if not request.no_tracking:
            cmd.append("--temporal-smooth")
    elif model == "dino_kpseg":
        cmd.extend(
            [
                "--image",
                remote_source,
                "--out",
                f"{remote_output_root}/predictions.json",
            ]
        )
        if remote_weights:
            cmd.extend(["--weights", remote_weights])
        if request.conf is not None:
            cmd.extend(["--threshold", str(float(request.conf))])
    elif model == "tcn_behavior":
        cmd.extend(
            [
                "--config",
                remote_source,
                "--output-csv",
                f"{remote_output_root}/tcn_behavior_predictions.csv",
            ]
        )
        if remote_weights:
            cmd.extend(["--checkpoint-path", remote_weights])
    elif model == "polygon_classifier":
        cmd.extend(
            [
                "--input",
                remote_source,
                "--output-csv",
                f"{remote_output_root}/polygon_classifier_predictions.csv",
            ]
        )
        if remote_weights:
            cmd.extend(["--checkpoint-path", remote_weights])
    elif model == "behavior_classifier":
        cmd.extend(
            [
                "--video-folder",
                remote_source,
                "--output-dir",
                remote_output_root,
                "--output-csv",
                f"{remote_output_root}/behavior_classifier_predictions.csv",
            ]
        )
        if remote_weights:
            cmd.extend(["--checkpoint-path", remote_weights])
        if request.batch is not None:
            cmd.extend(["--batch-size", str(int(request.batch))])
    elif model == "keypoint_rcnn":
        cmd.extend(
            [
                "--source",
                remote_source,
                "--output-dir",
                f"{remote_output_root}/predictions",
                "--no-display",
            ]
        )
        if remote_weights:
            cmd.extend(["--weights", remote_weights])
        if request.conf is not None:
            cmd.extend(["--score-threshold", str(float(request.conf))])
        if request.batch is not None:
            cmd.extend(["--batch-size", str(int(request.batch))])
        if request.save_video:
            cmd.extend(["--save-video", f"{remote_output_root}/preview.mp4"])
    elif model == "maskrcnn_detectron2":
        cmd.extend(
            [
                "--image",
                remote_source,
                "--output-dir",
                f"{remote_output_root}/predictions",
                "--no-display",
            ]
        )
        if extra_dataset_entry:
            cmd.extend(
                [
                    "--dataset-dir",
                    f"{remote_input_root.rstrip('/')}/{extra_dataset_entry.lstrip('/')}",
                ]
            )
        if remote_weights:
            cmd.extend(["--weights", remote_weights])
        if request.conf is not None:
            cmd.extend(["--score-threshold", str(float(request.conf))])
    else:
        cmd.extend(["--source", remote_source])
        if remote_weights:
            cmd.extend(["--weights", remote_weights])

    for token in _deduplicate_extra_args(cmd, request.extra_args):
        cmd.append(token)
    return cmd


def build_remote_runner_script(
    *,
    job_id: str,
    kind: str,
    model: str,
    install_spec: str,
    remote_job_root: str,
    input_archive_remote_path: str,
    remote_command: Sequence[str],
    drive_job_dir: Optional[str] = None,
) -> str:
    """Generate a self-contained Python script executed on a remote Colab runtime."""
    pip_spec = build_pip_install_spec(install_spec, model)
    cmd_json = json.dumps(list(remote_command))
    drive_sync_block = (
        f"DRIVE_JOB_DIR = Path({drive_job_dir!r})\n"
        if drive_job_dir
        else "DRIVE_JOB_DIR = None\n"
    )
    return f'''"""Auto-generated Annolid Colab runner for job {job_id}."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

JOB_ID = {job_id!r}
JOB_KIND = {kind!r}
MODEL_NAME = {model!r}
PIP_SPEC = {pip_spec!r}
JOB_ROOT = Path({remote_job_root!r})
INPUT_ARCHIVE = Path({input_archive_remote_path!r})
INPUT_DIR = JOB_ROOT / "input"
OUTPUT_DIR = JOB_ROOT / "output"
OUTPUT_ARCHIVE = JOB_ROOT / "output_bundle.zip"
RESULT_MANIFEST = JOB_ROOT / "job_result.json"
REMOTE_CMD = {cmd_json}
{drive_sync_block}

def log(msg: str) -> None:
    print(f"[annolid-colab][{{JOB_ID}}] {{msg}}", flush=True)


def run_cmd(cmd: list[str], *, check: bool = True) -> int:
    log("Running: " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = int(proc.wait())
    if check and rc != 0:
        raise RuntimeError(f"Command exited with code {{rc}}: {{cmd}}")
    return rc


{SNIPPET_SAFE_EXTRACT_ZIP}

{SNIPPET_NORMALIZE_YOLO_YAML}

{SNIPPET_FILTER_SUPPORTED_CLI_FLAGS}

{SNIPPET_ENSURE_YOLO_LABELME_QT}

{SNIPPET_PACKAGE_OUTPUT_DIR}

{SNIPPET_ATOMIC_COPY_TO_DRIVE}

def _pip_install(spec: str) -> None:
    uv_bin = shutil.which("uv")
    if uv_bin:
        rc = run_cmd(
            [uv_bin, "pip", "install", "--system", "--no-progress", spec],
            check=False,
        )
        if rc == 0:
            return
    run_cmd([sys.executable, "-m", "pip", "install", "--no-input", "--upgrade", spec])


def ensure_annolid_installed() -> None:
    marker_path = Path("/content/.annolid_colab_env.json")
    installed_specs: list[str] = []
    if marker_path.is_file():
        try:
            raw = json.loads(marker_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("specs"), list):
                installed_specs = [str(s) for s in raw["specs"]]
        except Exception:
            installed_specs = []

    already_installed = PIP_SPEC in installed_specs
    if already_installed:
        probe = subprocess.run(
            [sys.executable, "-c", "import annolid"],
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            log(f"Reusing already-installed Annolid runtime ({{PIP_SPEC}}) in this session.")
        else:
            already_installed = False

    if not already_installed:
        log(f"Ensuring Annolid runtime ({{PIP_SPEC}})...")
        _pip_install(PIP_SPEC)
        if PIP_SPEC not in installed_specs:
            installed_specs.append(PIP_SPEC)
        try:
            marker_path.write_text(
                json.dumps({{"specs": installed_specs}}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # Legacy PyPI Annolid (<=1.7.1) imported qtpy eagerly inside yolo_labelme.
    # Probe headlessly and install lean PySide6-Essentials only when needed.
    ensure_yolo_labelme_qt_bindings(MODEL_NAME, _pip_install, log_fn=log)


def _is_drive_mount_available(drive_job_dir: Path | None) -> bool:
    if drive_job_dir is None:
        return False
    for mount_root in (
        Path("/content/drive/MyDrive"),
        Path("/content/drive/Shareddrives"),
        Path("/content/drive"),
    ):
        if drive_job_dir == mount_root or mount_root in drive_job_dir.parents:
            return mount_root.exists()
    return drive_job_dir.parent.exists()


def main() -> None:
    started = time.time()
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")
    JOB_ROOT.mkdir(parents=True, exist_ok=True)
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Log hardware
    if shutil.which("nvidia-smi"):
        run_cmd(["nvidia-smi"], check=False)

    # 2. Ensure Annolid and model extras are installed (cached across warm sessions)
    ensure_annolid_installed()

    # 3. Extract staged input bundle safely
    if not INPUT_ARCHIVE.is_file():
        raise FileNotFoundError(f"Staged input archive missing: {{INPUT_ARCHIVE}}")
    log(f"Extracting {{INPUT_ARCHIVE}} -> {{INPUT_DIR}}")
    safe_extract_zip(INPUT_ARCHIVE, INPUT_DIR)
    try:
        INPUT_ARCHIVE.unlink()
    except OSError:
        pass

    # Resolve relative `path: .` in extracted YOLO data.yaml to the absolute
    # remote directory because Ultralytics resolves `path: .` against cwd (`/content`).
    normalize_extracted_yolo_yaml_paths(INPUT_DIR, log_fn=log)

    # 4. Run Annolid training or inference
    cmd = list(REMOTE_CMD)
    if cmd and cmd[0] == "annolid-run" and not shutil.which("annolid-run"):
        cmd = [sys.executable, "-m", "annolid.engine.cli", *cmd[1:]]
    cmd = filter_supported_cli_flags(cmd, log_fn=log)
    run_cmd(cmd, check=True)

    # 5. Bundle outputs for download
    artifacts = package_output_dir(OUTPUT_DIR, OUTPUT_ARCHIVE)

    elapsed_s = round(time.time() - started, 2)
    result = {{
        "job_id": JOB_ID,
        "kind": JOB_KIND,
        "model": MODEL_NAME,
        "status": "completed",
        "elapsed_seconds": elapsed_s,
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
        "output_archive": str(OUTPUT_ARCHIVE),
    }}
    RESULT_MANIFEST.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if _is_drive_mount_available(DRIVE_JOB_DIR):
        assert DRIVE_JOB_DIR is not None
        DRIVE_JOB_DIR.mkdir(parents=True, exist_ok=True)
        atomic_copy_to_drive(OUTPUT_ARCHIVE, DRIVE_JOB_DIR / OUTPUT_ARCHIVE.name)
        atomic_copy_to_drive(RESULT_MANIFEST, DRIVE_JOB_DIR / RESULT_MANIFEST.name)
        log(f"Synced outputs to Google Drive: {{DRIVE_JOB_DIR}}")

    log(f"Finished in {{elapsed_s}}s ({{len(artifacts)}} artifacts).")
    print("ANNOLID_COLAB_RESULT_JSON=" + json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as _exc:
        _err_payload = {{
            "job_id": JOB_ID,
            "kind": JOB_KIND,
            "model": MODEL_NAME,
            "status": "failed",
            "error": str(_exc),
        }}
        try:
            JOB_ROOT.mkdir(parents=True, exist_ok=True)
            RESULT_MANIFEST.write_text(json.dumps(_err_payload, indent=2), encoding="utf-8")
            if _is_drive_mount_available(DRIVE_JOB_DIR):
                assert DRIVE_JOB_DIR is not None
                DRIVE_JOB_DIR.mkdir(parents=True, exist_ok=True)
                atomic_copy_to_drive(RESULT_MANIFEST, DRIVE_JOB_DIR / RESULT_MANIFEST.name)
        except Exception:
            pass
        print(
            "ANNOLID_COLAB_ERROR_JSON=" + json.dumps(_err_payload),
            flush=True,
        )
        raise
'''


def format_command_shell(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(tok)) for tok in cmd)
