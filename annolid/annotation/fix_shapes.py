"""Normalize LabelMe JSON ``imagePath`` entries to basenames safely."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger


def fix_image_path(anno_dir: str | Path) -> int:
    """Rewrite ``imagePath`` fields to their basenames for JSONs in ``anno_dir``."""
    updated = 0
    for js in sorted(Path(anno_dir).glob("*.json")):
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
        if not raw_image_path:
            continue
        normalized = str(raw_image_path).replace("\\", "/")
        new_image_path = Path(normalized).name
        if raw_image_path != new_image_path:
            raw["imagePath"] = new_image_path
            atomic_write_json(js, raw, indent=2)
            updated += 1
            logger.info("Updated %s imagePath -> %s", js, new_image_path)
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize LabelMe JSON imagePath fields to basenames."
    )
    parser.add_argument("anno_dir", help="Directory containing LabelMe JSON files.")
    args = parser.parse_args()
    fix_image_path(args.anno_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
