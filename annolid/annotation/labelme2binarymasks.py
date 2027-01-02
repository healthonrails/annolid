from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from annolid.datasets._utils import probe_image_size
from annolid.datasets.labelme_collection import resolve_image_path
from annolid.utils.annotation_store import load_labelme_json
from annolid.utils.zone_shapes import is_zone_shape_payload

_UNSET = object()
_skimage_polygon: object = _UNSET


def _get_skimage_polygon():
    global _skimage_polygon
    if _skimage_polygon is _UNSET:
        try:
            from skimage.draw import polygon as _loaded_polygon

            _skimage_polygon = _loaded_polygon
        except ImportError:
            _skimage_polygon = None
    return _skimage_polygon


class LabelMeProcessor:
    """
    A class to process and visualize LabelMe JSON annotations.

    Attributes:
        json_path (str): Path to the LabelMe JSON file.
        data (dict): The JSON data loaded from the file.
        image_shape (tuple): The shape of the image (height, width).
        polygons (list): List of tuples containing polygon points and their labels.
    """

    def __init__(self, json_path):
        """
        Initializes the LabelMeProcessor with a path to the JSON file.

        Args:
            json_path (str): Path to the LabelMe JSON file.
        """
        self.json_path = json_path
        self.data = self._load_labelme_json()
        self.image_shape = self._extract_image_shape()
        self.polygons = self._extract_polygons()

    def _load_labelme_json(self):
        """
        Loads the LabelMe JSON data from the specified file.

        Returns:
            dict: The JSON data loaded from the file.
        """
        return load_labelme_json(self.json_path)

    def _extract_image_shape(self):
        """
        Extracts the image shape from the JSON data.

        Returns:
            tuple: The shape of the image (height, width).
        """
        data = self.data if isinstance(self.data, dict) else {}
        image_height = data.get("imageHeight")
        image_width = data.get("imageWidth")
        if image_height is None or image_width is None:
            img_path = resolve_image_path(Path(self.json_path), payload=data)
            if img_path is not None and img_path.is_file():
                probed = probe_image_size(img_path)
                if probed is not None:
                    image_width, image_height = probed
        if image_height is None or image_width is None:
            raise ValueError(
                f"Missing imageHeight/imageWidth in LabelMe JSON: {self.json_path}"
            )
        h, w = int(image_height), int(image_width)
        if h <= 0 or w <= 0:
            raise ValueError(
                f"Invalid image dimensions ({h}, {w}) in LabelMe JSON: {self.json_path}"
            )
        return (h, w)

    def _extract_polygons(self):
        """
        Extracts the polygon points and their labels from the JSON data.

        Returns:
            list: List of tuples containing polygon points and their labels.
        """
        data = self.data if isinstance(self.data, dict) else {}
        raw_shapes = data.get("shapes")
        if not isinstance(raw_shapes, list):
            return []
        polygons = []
        for shape in raw_shapes:
            if not isinstance(shape, dict) or is_zone_shape_payload(shape):
                continue
            shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
            if shape_type not in {"polygon", "oriented_rectangle"}:
                continue
            points = shape.get("points")
            if not isinstance(points, list) or len(points) < 3:
                continue
            label = str(shape.get("label") or "").strip()
            polygons.append((points, label))
        return polygons

    def create_binary_mask(self, polygon_points):
        """
        Creates a binary mask for the given polygon points.

        Args:
            polygon_points (list): List of points defining the polygon.

        Returns:
            np.ndarray: Binary mask of the polygon.
        """
        mask = np.zeros(self.image_shape, dtype=np.uint8)
        if not polygon_points:
            return mask
        clean_pts = []
        for point in polygon_points:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                clean_pts.append((x, y))
        if len(clean_pts) < 3:
            return mask

        skimage_polygon = _get_skimage_polygon()
        if skimage_polygon is not None:
            poly_x = [point[0] for point in clean_pts]
            poly_y = [point[1] for point in clean_pts]
            rr, cc = skimage_polygon(poly_y, poly_x, self.image_shape)
            mask[rr, cc] = 1
            return mask

        import cv2

        pts = np.round(np.asarray(clean_pts, dtype=np.float64)).astype(np.int32)
        if pts.ndim == 2 and pts.shape[1] == 2:
            cv2.fillPoly(mask, [pts], 1)
        return mask

    def get_all_masks(self):
        """
        Generates binary masks for all polygons in the JSON data.

        Returns:
            list: List of tuples containing binary masks and their labels.
        """
        masks = [
            (self.create_binary_mask(polygon_points), label)
            for polygon_points, label in self.polygons
        ]
        return masks

    def visualize_masks(self, masks):
        """
        Visualizes all binary masks.

        Args:
            masks (list): List of binary masks to visualize.
        """
        import matplotlib.pyplot as plt

        for i, (mask, label) in enumerate(masks):
            plt.figure(figsize=(10, 5))
            plt.imshow(mask, cmap="gray")
            plt.title(f"Binary Mask {i + 1}: {label}")
        plt.show()


# Example usage:
if __name__ == "__main__":
    json_path = "path/to/labelme.json"

    processor = LabelMeProcessor(json_path)
    masks = processor.get_all_masks()
    processor.visualize_masks(masks)
