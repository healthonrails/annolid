import os
import re
from annolid.utils.annotation_compat import shapes_to_label
from typing import Any, ClassVar, Dict, List, Tuple
from annolid.utils.logger import logger
from annolid.utils.annotation_store import AnnotationStoreError, load_labelme_json
from annolid.utils.zone_shapes import is_zone_shape_payload

_ZONE_WORD_RE = re.compile(r"(?<![a-z])zone(?:s)?(?![a-z])", re.IGNORECASE)


class LabelProcessor:
    EXCLUDED_LABEL_KEYWORDS: ClassVar[set[str]] = {"zone"}

    def __init__(self, label_json_file: str):
        """
        Initialize the LabelProcessor with data from a JSON file.

        Args:
            label_json_file (str): Path to the label JSON file.
        """
        self.data = self.load_label_json(label_json_file)
        self.image_size = self.get_image_size(self.data)
        self.shapes = self.filter_shapes(self.data.get("shapes") or [])
        self.label_name_to_value = self.generate_label_mapping(self.shapes)
        self.id_to_label_mapping = {v: k for k, v in self.label_name_to_value.items()}

    @staticmethod
    def load_label_json(label_json_file: str) -> Dict[str, Any]:
        """Load label data from a JSON file."""
        try:
            return load_labelme_json(label_json_file)
        except (FileNotFoundError, AnnotationStoreError):
            logger.error(f"File not found: {label_json_file}")
            return {}

    @staticmethod
    def _is_excluded_zone_shape(shape: Any) -> bool:
        if not isinstance(shape, dict):
            return False
        if not is_zone_shape_payload(shape):
            return False
        # Preserve explicit zone metadata (semantic_type, flags, zone_kind, etc.)
        # while avoiding substring false positives like "ozone" on plain labels.
        stripped = {
            key: value
            for key, value in shape.items()
            if key not in {"label", "description"}
        }
        if is_zone_shape_payload(stripped):
            return True
        label_text = str(shape.get("label") or "")
        desc_text = str(shape.get("description") or "")
        return bool(_ZONE_WORD_RE.search(label_text) or _ZONE_WORD_RE.search(desc_text))

    @staticmethod
    def filter_shapes(shapes: List[Dict[str, Any]] | None) -> List[Dict[str, Any]]:
        """Filter out non-dict entries and zone shapes using canonical zone detection."""
        if not isinstance(shapes, list):
            return []
        return [
            shape
            for shape in shapes
            if isinstance(shape, dict)
            and not LabelProcessor._is_excluded_zone_shape(shape)
        ]

    @staticmethod
    def generate_label_mapping(shapes: List[Dict[str, Any]]) -> Dict[str, int]:
        """Generate a dictionary mapping label names to unique integer values."""
        label_name_to_value = {"_background_": 0}
        valid_shapes = [s for s in (shapes or []) if isinstance(s, dict)]
        for shape in sorted(valid_shapes, key=lambda x: str(x.get("label") or "")):
            label_name = str(shape.get("label") or "")
            if label_name and label_name not in label_name_to_value:
                label_name_to_value[label_name] = len(label_name_to_value)
        return label_name_to_value

    @staticmethod
    def get_image_size(data: Dict[str, Any]) -> Tuple[int, int]:
        """Extract image size (height, width) from the JSON data."""
        raw_h = data.get("imageHeight")
        raw_w = data.get("imageWidth")
        try:
            h = max(0, int(raw_h)) if raw_h is not None else 0
        except (TypeError, ValueError):
            h = 0
        try:
            w = max(0, int(raw_w)) if raw_w is not None else 0
        except (TypeError, ValueError):
            w = 0
        return h, w

    def get_mask(self, shape) -> Any:
        """Generate and return the binary mask using the stored shapes and label mapping."""
        mask, _ = shapes_to_label(self.image_size, [shape], self.label_name_to_value)
        return mask

    def get_label_mapping(self) -> Dict[str, int]:
        """Return the label name to value mapping."""
        return self.label_name_to_value

    def get_id_to_labels(self) -> Dict[int, str]:
        """Return the ID to label name mapping."""
        return self.id_to_label_mapping

    def convert_shapes_to_annotations(self, ann_frame_idx=0) -> List[Dict[str, Any]]:
        """
        Convert LabelMe shapes to a custom annotations format.

        Returns:
            list: List of annotations with 'type', 'points', 'labels', and 'obj_id'.
        """
        annotations = []
        obj_id = 1  # Starting object ID

        for shape in self.shapes:
            shape_type = shape.get("shape_type")
            points = shape.get("points") or []
            label = shape.get("label", "")
            label_value = self.label_name_to_value.get(label, 0)

            _mask = None
            # Normalize point-based shapes
            if shape_type == "point":
                shape_type = "points"
            if shape_type == "points":
                # LabelMe stores points as a list of [x, y] pairs; ensure iterable
                if not isinstance(points, list):
                    logger.warning(
                        "Skipping malformed points shape for label '%s'", label
                    )
                    continue
            if shape_type == "rectangle":
                if not isinstance(points, list) or len(points) < 2:
                    logger.warning(
                        "Skipping rectangle with <2 points for label '%s'", label
                    )
                    continue
                try:
                    points = self.convert_rectangle_to_points(points)
                except (IndexError, TypeError, ValueError):
                    logger.warning("Skipping malformed rectangle for label '%s'", label)
                    continue
                shape_type = "box"
            elif shape_type == "polygon":
                if len(points) < 3:
                    logger.warning(
                        "Skipping polygon with <3 points for label '%s'", label
                    )
                    continue
                _mask = self.get_mask(shape)
                shape_type = "mask"
            elif shape_type == "mask":
                if shape.get("mask") is None and len(points) < 2:
                    logger.warning(
                        "Skipping mask without mask data or bounding points for label '%s'",
                        label,
                    )
                    continue
                _mask = self.get_mask(shape)
                shape_type = "mask"

            annotation = {
                "type": shape_type,
                shape_type: _mask if shape_type == "mask" else points,
                "labels": [label_value] * len(points)
                if shape_type == "points"
                else [label_value],
                "obj_id": obj_id,
                "ann_frame_idx": ann_frame_idx,
            }
            annotations.append(annotation)
            obj_id += 1  # Increment obj_id for each shape

        return annotations

    @staticmethod
    def convert_rectangle_to_points(rectangle: List[List[float]]) -> List[float]:
        """
        Convert a rectangle shape to a list of points.

        Args:
            rectangle (list): Rectangle coordinates as [[x_min, y_min], [x_max, y_max]]

        Returns:
            list: List of points as [x_min, y_min, x_max, y_max]
        """
        x1, y1 = rectangle[0][0], rectangle[0][1]
        x2, y2 = rectangle[1][0], rectangle[1][1]
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


if __name__ == "__main__":
    # Path to your LabelMe JSON file
    label_json_file = os.path.expanduser("~/Downloads/mouse/00000.json")
    # Create an instance of the LabelProcessor class with the JSON file
    label_processor = LabelProcessor(label_json_file)
    # Convert shapes to the custom annotations format
    annotations = label_processor.convert_shapes_to_annotations()
    logger.info(f"ID to Labels Mapping:{label_processor.get_id_to_labels()}")
    # Output the annotations
    logger.info(f"Annotations:{annotations}")
