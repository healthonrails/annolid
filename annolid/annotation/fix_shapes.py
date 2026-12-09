"""Normalize LabelMe JSON ``imagePath`` entries to basenames safely."""

from __future__ import annotations

import argparse
from pathlib import Path

from annolid.utils.annotation_store import load_labelme_json
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger


def fix_image_path(anno_dir: str | Path) -> int:
    """Rewrite ``imagePath`` fields to their basenames for JSONs in ``anno_dir``."""
    updated = 0
    for js in sorted(Path(anno_dir).glob("*.json")):
        data = load_labelme_json(js)
        if not isinstance(data, dict) or not data.get("imagePath"):
            continue
        new_image_path = Path(str(data["imagePath"])).name
        if data["imagePath"] != new_image_path:
            data["imagePath"] = new_image_path
            atomic_write_json(js, data, indent=2)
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
