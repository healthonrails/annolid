from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

from annolid.datasets._utils import sanitize_filename_component
from annolid.utils.atomic_io import atomic_write_json


class CalMS21ToLabelme:
    """Convert CalMS21 dataset to LabelMe format.
    Reference: https://data.caltech.edu/records/s0vdx-0k302
    """

    def __init__(self, calms21_json_path: str, output_dir: str):
        """Initialize the converter.

        Args:
            calms21_json_path: Path to CalMS21 JSON file
            output_dir: Directory to save LabelMe JSON files
        """
        self.calms21_json_path = Path(calms21_json_path)
        self.output_dir = Path(output_dir)
        self.image_width = 1024  # Original image dimensions
        self.image_height = 570
        self.body_parts = [
            "nose",
            "left_ear",
            "right_ear",
            "neck",
            "left_hip",
            "right_hip",
            "tail_base",
        ]
        self.video_name: Optional[str] = None
        self.behavior_mapping = {
            0: "attack",
            1: "investigation",
            2: "mount",
            3: "other",
        }

    def convert(self) -> None:
        """Convert CalMS21 JSON to LabelMe format."""
        with open(self.calms21_json_path, encoding="utf-8") as f:
            calms21_data = json.load(f)

        multi_annotator = isinstance(calms21_data, dict) and len(calms21_data) > 1
        for annotator_id, videos in calms21_data.items():
            if not isinstance(videos, dict):
                continue
            safe_ann = sanitize_filename_component(annotator_id, fallback="annotator")
            for video_path, video_data in videos.items():
                if not isinstance(video_data, dict):
                    continue
                raw_name = Path(str(video_path).replace("\\", "/")).name
                safe_video = sanitize_filename_component(raw_name, fallback="video")
                video_name = (
                    f"{safe_ann}_{safe_video}" if multi_annotator else safe_video
                )
                self.video_name = video_name
                video_dir = self.output_dir / video_name
                video_dir.mkdir(parents=True, exist_ok=True)

                keypoints = video_data.get("keypoints") or []
                scores = video_data.get("scores")
                annotations = video_data.get("annotations") or []
                metadata = video_data.get("metadata") or {}

                for frame_idx, frame_keypoints in enumerate(keypoints):
                    frame_scores = (
                        scores[frame_idx]
                        if isinstance(scores, list) and frame_idx < len(scores)
                        else None
                    )
                    behavior_id = (
                        annotations[frame_idx]
                        if isinstance(annotations, list)
                        and frame_idx < len(annotations)
                        else None
                    )
                    labelme_json = self._create_labelme_json(
                        frame_keypoints,
                        frame_scores,
                        behavior_id,
                        metadata,
                        frame_idx,
                    )
                    json_path = video_dir / f"{self.video_name}_{frame_idx:09d}.json"
                    atomic_write_json(
                        json_path, labelme_json, indent=2, allow_nan=False
                    )

    def _resolve_behavior_name(
        self, behavior_id: Any, metadata: Optional[Dict[str, Any]]
    ) -> str:
        if isinstance(metadata, dict):
            vocab = metadata.get("vocab")
            if isinstance(vocab, dict):
                for name, idx in vocab.items():
                    if idx == behavior_id:
                        return str(name)
        return self.behavior_mapping.get(behavior_id, "unknown")

    def _create_labelme_json(
        self,
        frame_keypoints: Any,
        frame_scores: Any = None,
        behavior_id: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
        frame_idx: int = 0,
    ) -> Dict[str, Any]:
        """Create LabelMe JSON for a single frame."""
        shapes = []
        n_mice = min(2, len(frame_keypoints)) if frame_keypoints is not None else 0

        for mouse_idx in range(n_mice):
            mouse_name = "resident" if mouse_idx == 0 else "intruder"
            mouse_kpts = frame_keypoints[mouse_idx]
            if len(mouse_kpts) < 2:
                continue
            xs_row, ys_row = mouse_kpts[0], mouse_kpts[1]
            mouse_scores = (
                frame_scores[mouse_idx]
                if frame_scores is not None and mouse_idx < len(frame_scores)
                else None
            )

            for part_idx, part_name in enumerate(self.body_parts):
                if part_idx >= len(xs_row) or part_idx >= len(ys_row):
                    continue
                try:
                    x = float(xs_row[part_idx])
                    y = float(ys_row[part_idx])
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(x) and math.isfinite(y)):
                    continue

                confidence = 1.0
                if mouse_scores is not None and part_idx < len(mouse_scores):
                    raw_conf = mouse_scores[part_idx]
                    if raw_conf is not None:
                        try:
                            parsed_conf = float(raw_conf)
                            if math.isfinite(parsed_conf):
                                confidence = parsed_conf
                        except (TypeError, ValueError):
                            pass

                shape = {
                    "label": f"{mouse_name}_{part_name}",
                    "points": [[x, y]],
                    "group_id": mouse_idx,
                    "shape_type": "point",
                    "flags": {},
                    "description": f"{confidence:.4f}",
                    "visible": True,
                }
                shapes.append(shape)

        behavior_flags = (
            {self._resolve_behavior_name(behavior_id, metadata): True}
            if behavior_id is not None
            else {}
        )
        return {
            "version": "5.5.0",
            "flags": behavior_flags,
            "shapes": shapes,
            "imagePath": "",
            "imageData": None,
            "imageHeight": self.image_height,
            "imageWidth": self.image_width,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert CalMS21 to LabelMe format")
    parser.add_argument("calms21_json", help="Path to CalMS21 JSON file")
    parser.add_argument("output_dir", help="Output directory for LabelMe JSON files")
    args = parser.parse_args()

    converter = CalMS21ToLabelme(args.calms21_json, args.output_dir)
    converter.convert()
