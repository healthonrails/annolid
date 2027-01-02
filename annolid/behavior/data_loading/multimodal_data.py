from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def load_jsonl(file_path: str | Path) -> List[Dict[str, Any]]:
    """Load a JSONL file and return a list of dictionary entries."""
    path = Path(file_path)
    entries: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as file:
        for line_no, raw_line in enumerate(file, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON on line {line_no} of {path}: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Expected JSON object on line {line_no} of {path}, got {type(parsed).__name__}."
                )
            entries.append(parsed)
    return entries


def transform_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Transform a single entry into chat-video format with a ``<video>`` token."""
    if not isinstance(entry, dict):
        raise ValueError(f"Expected dict entry, got {type(entry).__name__}.")
    if "response" not in entry or "videos" not in entry:
        raise ValueError("Entry must include both 'response' and 'videos' fields.")
    query = str(entry.get("query") or "").strip()
    if not query:
        content = "<video>"
    elif query.startswith("<video>"):
        content = query
    else:
        content = f"<video> {query}"
    return {
        "messages": [
            {"content": content, "role": "user"},
            {"content": entry["response"], "role": "assistant"},
        ],
        "videos": entry["videos"],
    }


def transform_dataset(dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Transform a dataset to chat-video format."""
    return [transform_entry(entry) for entry in dataset]


def save_json(data: List[Dict[str, Any]], file_path: str | Path) -> Path:
    """Atomically save a list of dictionaries to a JSON file."""
    from annolid.utils.atomic_io import atomic_write_json

    out_path = Path(file_path)
    atomic_write_json(out_path, data, indent=2)
    logger.info("Transformed dataset saved to %s", out_path)
    return out_path


def main(input_path: str | Path, output_path: str | Path) -> None:
    """Load, transform, and atomically save a multimodal JSONL dataset."""
    dataset = load_jsonl(input_path)
    if not dataset:
        logger.warning("No entries found in %s; skipping write.", input_path)
        return
    transformed_data = transform_dataset(dataset)
    save_json(transformed_data, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert behavior JSONL annotations into multimodal chat JSON."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default="train_video_annotations.jsonl",
        help="Path to input JSONL file.",
    )
    parser.add_argument(
        "output_path",
        nargs="?",
        default="transformed_train_video_annotations.json",
        help="Path to output JSON file.",
    )
    cli_args = parser.parse_args()
    main(cli_args.input_path, cli_args.output_path)
