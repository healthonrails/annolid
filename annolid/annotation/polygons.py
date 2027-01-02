from shapely import make_valid
from shapely.geometry import Polygon
import cv2
import numpy as np
import math


def _clean_polygon_points(points) -> list[tuple[float, float]]:
    if points is None:
        return []
    cleaned: list[tuple[float, float]] = []
    for pt in points:
        if hasattr(pt, "x") and hasattr(pt, "y") and callable(pt.x):
            x, y = float(pt.x()), float(pt.y())
        else:
            try:
                x, y = float(pt[0]), float(pt[1])
            except (IndexError, TypeError, ValueError):
                return []
        if not (math.isfinite(x) and math.isfinite(y)):
            return []
        cleaned.append((x, y))
    return cleaned


def _safe_polygon(points) -> Polygon | None:
    cleaned = _clean_polygon_points(points)
    if len(cleaned) < 3:
        return None
    try:
        poly = Polygon(cleaned)
        if not poly.is_valid:
            poly = make_valid(poly)
            if poly.is_empty:
                return None
    except Exception:
        return None
    return poly if not poly.is_empty else None


def simplify_polygons(masks_xy):
    """Simplifies polygons using OpenCV while preserving original array dtype."""
    if masks_xy is None or len(masks_xy) == 0:
        return []

    simplified_polygons = []
    for mask_xy in masks_xy:
        # Duck-type torch.Tensor without requiring torch at module import time.
        if (
            hasattr(mask_xy, "detach")
            and hasattr(mask_xy, "cpu")
            and hasattr(mask_xy, "numpy")
        ):
            mask_np = mask_xy.detach().cpu().numpy()
        elif hasattr(mask_xy, "cpu") and hasattr(mask_xy, "numpy"):
            mask_np = mask_xy.cpu().numpy()
        elif isinstance(mask_xy, np.ndarray):
            mask_np = mask_xy
        else:
            raise TypeError(
                f"Expected torch.Tensor or numpy.ndarray, got {type(mask_xy)}"
            )

        if len(mask_np) == 0:  # Skip empty masks
            continue

        orig_dtype = mask_np.dtype
        mask_f32 = np.asarray(mask_np, dtype=np.float32).reshape((-1, 1, 2))
        if not np.all(np.isfinite(mask_f32)):
            continue

        epsilon = 0.005 * cv2.arcLength(mask_f32, True)
        approx = cv2.approxPolyDP(mask_f32, epsilon, True).reshape((-1, 2))
        if np.issubdtype(orig_dtype, np.integer):
            approx = np.rint(approx).astype(orig_dtype)
        else:
            approx = approx.astype(orig_dtype, copy=False)
        simplified_polygons.append(approx)

    return simplified_polygons


def polygon_iou(this_polygon_points, other_polygon_points):
    """
    Calculate the Intersection-over-Union (IoU) of two polygons represented by lists of [x, y] points.
    """
    polygon1 = _safe_polygon(this_polygon_points)
    polygon2 = _safe_polygon(other_polygon_points)
    if polygon1 is None or polygon2 is None:
        return 0.0
    intersect_area = polygon2.intersection(polygon1).area
    union_area = polygon1.area + polygon2.area - intersect_area
    if union_area <= 0.0 or not math.isfinite(union_area):
        return 0.0
    iou = intersect_area / union_area
    return float(iou)


def polygon_features(polygon_points):
    """
    Compute geometric features of a polygon given its [x, y] points.

    Returns:
        dict: A dictionary with keys:
            - area: Polygon area.
            - perimeter: Length of the polygon boundary.
            - centroid: (x, y) coordinates of the polygon centroid.
            - bounding_box: (minx, miny, maxx, maxy) of the polygon.
            - convex_area: Area of the convex hull.
            - extent: Ratio of polygon area to bounding box area.
            - circularity: 4*pi*area/(perimeter^2), with 1 indicating a perfect circle.
            - aspect_ratio: Ratio of the bounding box's width to height.
    """
    polygon = _safe_polygon(polygon_points)
    if polygon is None or polygon.is_empty:
        return {
            "area": 0.0,
            "perimeter": 0.0,
            "centroid": (0.0, 0.0),
            "bounding_box": (0.0, 0.0, 0.0, 0.0),
            "convex_area": 0.0,
            "extent": 0.0,
            "circularity": 0.0,
            "aspect_ratio": 0.0,
        }

    features = {}
    features["area"] = float(polygon.area)
    features["perimeter"] = float(polygon.length)
    centroid = polygon.centroid
    features["centroid"] = (
        (float(centroid.x), float(centroid.y)) if not centroid.is_empty else (0.0, 0.0)
    )
    # Returns (minx, miny, maxx, maxy)
    bounds = polygon.bounds
    if len(bounds) != 4:
        bounds = (0.0, 0.0, 0.0, 0.0)
    features["bounding_box"] = bounds
    convex_hull = polygon.convex_hull
    features["convex_area"] = float(convex_hull.area)

    # Extent: ratio of polygon area to the area of its bounding box
    minx, miny, maxx, maxy = bounds
    bbox_area = (maxx - minx) * (maxy - miny)
    features["extent"] = float(polygon.area / bbox_area) if bbox_area > 0 else 0.0

    # Circularity: 4*pi*area/(perimeter^2) (1 indicates a perfect circle)
    features["circularity"] = (
        float(4 * math.pi * polygon.area / (polygon.length**2))
        if polygon.length > 0
        else 0.0
    )

    # Aspect Ratio: width divided by height of the bounding box
    width = maxx - minx
    height = maxy - miny
    features["aspect_ratio"] = float(width / height) if height > 0 else 0.0

    return features


def resample_polygon(points, num_points=10):
    """
    Resample a closed polygon (sequence/ndarray of [x, y] points) to have exactly ``num_points`` points.
    Uses linear interpolation along the closed polygon perimeter.
    """
    n_out = int(num_points)
    if n_out <= 0:
        return []
    cleaned = _clean_polygon_points(points)
    if not cleaned:
        return [[0.0, 0.0] for _ in range(n_out)]

    arr = np.asarray(cleaned, dtype=np.float64)
    if len(arr) == 1:
        return [arr[0].tolist() for _ in range(n_out)]

    # Close contour so perimeter resampling spans the final edge (last -> first).
    if not np.allclose(arr[0], arr[-1], atol=1e-12):
        ring = np.vstack([arr, arr[0:1]])
    else:
        ring = arr

    distances = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(distances)])
    total_length = float(cumulative[-1])
    if not math.isfinite(total_length) or total_length <= 1e-12:
        return [arr[0].tolist() for _ in range(n_out)]

    # Sample evenly around the closed perimeter without duplicating start/end.
    target_distances = np.linspace(0.0, total_length, n_out, endpoint=False)
    resampled = []
    for d in target_distances:
        idx = int(np.searchsorted(cumulative, d, side="right")) - 1
        idx = max(0, min(idx, len(ring) - 2))
        seg_len = float(cumulative[idx + 1] - cumulative[idx])
        if seg_len <= 1e-12:
            resampled.append(ring[idx].tolist())
        else:
            ratio = (float(d) - float(cumulative[idx])) / seg_len
            new_point = ring[idx] + ratio * (ring[idx + 1] - ring[idx])
            resampled.append(new_point.tolist())
    return resampled


def are_polygons_close_or_overlap(shape1, shape2, threshold):
    """
    Given two shapes, determine if they are close enough or overlapping based on the given threshold.

    Parameters:
        shape1: First shape (dict or object with "points")
        shape2: Second shape (dict or object with "points")
        threshold: Proximity threshold (in pixels)

    Returns:
        bool: True if the shapes are close or overlapping, False otherwise.
    """
    try:
        thr = float(threshold)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(thr) or thr < 0.0:
        return False

    def get_points(shape):
        if isinstance(shape, dict):
            return shape.get("points", [])
        if hasattr(shape, "points"):
            return list(getattr(shape, "points") or [])
        return []

    poly1 = _safe_polygon(get_points(shape1))
    poly2 = _safe_polygon(get_points(shape2))
    if poly1 is None or poly2 is None:
        return False

    return bool(poly1.distance(poly2) <= thr)


# Example usage:
if __name__ == "__main__":
    # Define a mouse polygon
    mouse_polygon_points = np.array(
        [
            [691.0, 365.0],
            [688.0, 369.0],
            [692.0, 385.0],
            [691.0, 441.0],
            [696.0, 455.0],
            [754.0, 499.0],
            [753.0, 508.0],
            [758.0, 511.0],
            [768.0, 511.0],
            [783.0, 503.0],
            [804.0, 505.0],
            [812.0, 510.0],
            [818.0, 510.0],
            [829.0, 497.0],
            [828.0, 484.0],
            [804.0, 428.0],
            [781.0, 386.0],
            [770.0, 376.0],
            [755.0, 370.0],
        ]
    )
    features = polygon_features(mouse_polygon_points)
    print("Polygon Features:")
    for key, value in features.items():
        print(f"{key}: {value}")
    resamped_points = resample_polygon(mouse_polygon_points.tolist(), num_points=20)
    print(f"Resampled Points (20 points):{resamped_points}")
    assert len(resamped_points) == 20, "Resampled points should be exactly 20."
