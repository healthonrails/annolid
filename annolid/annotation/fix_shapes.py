"""Normalize LabelMe JSON & NDJSON ``imagePath`` entries to basenames safely."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from annolid.utils.annotation_store import (
    AnnotationStore,
    iter_annotation_stores_in_dir,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger


def _normalize_image_basename(raw_image_path: object) -> str | None:
    if not isinstance(raw_image_path, str):
        return None
    stripped = raw_image_path.strip()
    if not stripped:
        return None
    normalized = stripped.replace("\\", "/")
    candidate = Path(normalized).name
    if not candidate or candidate in {".", ".."}:
        return None
    return candidate


def fix_image_path(
    anno_dir: str | Path,
    *,
    include_stores: bool = False,
) -> int:
    """Rewrite ``imagePath`` fields to their basenames across LabelMe JSONs (and optionally NDJSON stores)."""
    folder = Path(anno_dir)
    updated = 0
    for js in sorted(folder.glob("*.json")):
        if not js.is_file():
            continue
        try:
            raw = json.loads(js.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.debug("Skipping unreadable JSON file: %s", js, exc_info=True)
            continue
        if not isinstance(raw, dict):
            continue
        # Preserve AnnotationStore stubs cleanly rather than overwriting them.
        if "annotation_store" in raw and "shapes" not in raw:
            continue
        raw_image_path = raw.get("imagePath")
        new_image_path = _normalize_image_basename(raw_image_path)
        if new_image_path is not None and raw_image_path != new_image_path:
            raw["imagePath"] = new_image_path
            atomic_write_json(js, raw, indent=2)
            updated += 1
            logger.info("Updated %s imagePath -> %s", js, new_image_path)

    if include_stores:
        for store_path in iter_annotation_stores_in_dir(folder, recursive=False):
            try:
                store = AnnotationStore(store_path)
                records = store.iter_records()
            except Exception:
                logger.debug(
                    "Skipping unreadable NDJSON store: %s", store_path, exc_info=True
                )
                continue
            updates: dict[int, dict] = {}
            for frame_key, rec in records.items():
                if not isinstance(rec, dict):
                    continue
                raw_image_path = rec.get("imagePath")
                new_image_path = _normalize_image_basename(raw_image_path)
                if new_image_path is not None and raw_image_path != new_image_path:
                    new_rec = dict(rec)
                    new_rec["imagePath"] = new_image_path
                    updates[int(frame_key)] = new_rec
            if updates:
                store.update_frames(updates)
                updated += len(updates)
                logger.info(
                    "Updated %d NDJSON record imagePath entries in %s",
                    len(updates),
                    store_path,
                )
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize LabelMe JSON imagePath fields to basenames."
    )
    parser.add_argument("anno_dir", help="Directory containing LabelMe JSON files.")
    parser.add_argument(
        "--include-stores",
        action="store_true",
        help="Also normalize imagePath fields inside sibling *_annotations.ndjson stores.",
    )
    args = parser.parse_args()
    fix_image_path(args.anno_dir, include_stores=args.include_stores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
