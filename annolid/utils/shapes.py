from annolid.utils import annotation_compat as labelme
import math
import numpy as np
import uuid
from shapely.geometry import Polygon, Point
import json
import warnings


def load_zone_json(zone_file):
    """Load zone information from the JSON file."""
    with open(zone_file, "r", encoding="utf-8") as f:
        zone_data = json.load(f)
    return zone_data


def is_point_in_polygon(point, polygon_points):
    """
    Check if a point is inside a polygon.

    Args:
        point (tuple): The coordinates of the point (x, y).
        polygon_points (list): List of tuples representing the polygon vertices.

    Returns:
        bool: True if the point is inside the polygon, False otherwise.
    """
    # Create a Shapely Point object
    point = Point(point[0], point[1])

    # Create a Shapely Polygon object
    polygon = Polygon(polygon_points)

    # Check if the point is within the polygon
    return polygon.contains(point)


def shapes_to_label(img_shape, shapes, label_name_to_value):
    cls = np.zeros(img_shape[:2], dtype=np.int32)
    ins = np.zeros_like(cls)
    instances = []
    for shape in shapes:
        raw_points = getattr(shape, "points", None) or []
        points = []
        for point in raw_points:
            if hasattr(point, "x") and hasattr(point, "y"):
                points.append((float(point.x()), float(point.y())))
            elif isinstance(point, (list, tuple, np.ndarray)) and len(point) >= 2:
                points.append((float(point[0]), float(point[1])))
        shape_type = getattr(shape, "shape_type", None) or "polygon"
        shape_mask = getattr(shape, "mask", None)
        if shape_mask is None:
            if shape_type == "polygon" and len(points) < 3:
                # polygon must have more than 2 points
                continue
            if not points:
                continue
        label = shape.label
        cls_name = label
        if cls_name not in label_name_to_value:
            continue
        group_id = getattr(shape, "group_id", None)
        if group_id is None:
            group_id = uuid.uuid1()

        instance = (cls_name, group_id)

        if instance not in instances:
            instances.append(instance)
        ins_id = instances.index(instance) + 1
        cls_id = label_name_to_value[cls_name]

        mask = labelme.utils.shape_to_mask(
            img_shape[:2], points, shape_type, mask=shape_mask
        )
        cls[mask] = cls_id
        ins[mask] = ins_id

    return cls, ins


def masks_to_bboxes(masks):
    if masks.ndim != 3:
        raise ValueError(f"masks.ndim must be 3, but it is {masks.ndim}")
    if masks.dtype != bool:
        raise ValueError(f"masks.dtype must be bool type, but it is {masks.dtype}")
    bboxes = []
    for mask in masks:
        where = np.argwhere(mask)
        if where.size > 0:  # Check if where array is not empty
            (y1, x1), (y2, x2) = where.min(0), where.max(0) + 1
            bboxes.append((x1, y1, x2, y2))
    if not bboxes:
        return np.empty((0, 4), dtype=np.float32)
    return np.asarray(bboxes, dtype=np.float32)


def polygon_center(points):
    # Create a Shapely polygon object
    polygon = Polygon(points)

    # Calculate the centroid of the polygon
    centroid = polygon.centroid

    # Extract centroid coordinates
    centroid_x = centroid.x
    centroid_y = centroid.y

    return centroid_x, centroid_y


def extract_flow_points_in_mask(mask, flow, num_points=8, min_magnitude=1.0):
    """
    Extract representative motion-aware points using KMeans on (x, y, dx, dy).
    Falls back to top-N motion points if sklearn is not installed.

    Args:
        mask (np.ndarray): Binary mask (H, W).
        flow (np.ndarray): Optical flow field (H, W, 2).
        num_points (int): Number of points to extract.
        min_magnitude (float): Threshold for flow magnitude.

    Returns:
        np.ndarray: Array of shape (N, 2) with (x, y) coordinates.
    """
    if num_points <= 0:
        return np.empty((0, 2), dtype=np.float32)

    yx = np.argwhere(mask != 0)
    if len(yx) == 0:
        return np.empty((0, 2), dtype=np.float32)

    flow_vectors = np.asarray(flow[yx[:, 0], yx[:, 1]], dtype=np.float64)
    finite_mask = np.all(np.isfinite(flow_vectors), axis=1)
    if not np.any(finite_mask):
        return np.empty((0, 2), dtype=np.float32)
    yx = yx[finite_mask]
    flow_vectors = flow_vectors[finite_mask]
    magnitudes = np.linalg.norm(flow_vectors, axis=1)

    keep_mask = magnitudes >= min_magnitude
    if not np.any(keep_mask):
        # fallback: keep top-N motion
        top_idx = np.argsort(magnitudes)[-num_points:]
        yx = yx[top_idx]
        flow_vectors = flow_vectors[top_idx]
    else:
        yx = yx[keep_mask]
        flow_vectors = flow_vectors[keep_mask]

    features = np.hstack([yx[:, ::-1], flow_vectors])  # (x, y, dx, dy)

    if len(features) <= num_points:
        return features[:, :2].astype(np.float32)

    try:
        from sklearn.cluster import KMeans

        kmeans = KMeans(n_clusters=num_points, random_state=42, n_init="auto")
        kmeans.fit(features)
        return kmeans.cluster_centers_[:, :2].astype(np.float32)
    except ImportError:
        warnings.warn(
            "scikit-learn is not installed. Falling back to top-N motion-based points.",
            category=ImportWarning,
            stacklevel=2,
        )
        top_idx = np.argsort(np.linalg.norm(flow_vectors, axis=1))[-num_points:]
        return features[top_idx, :2].astype(np.float32)


def sample_grid_in_polygon(polygon_points, grid_size=None):
    """
    Samples a grid with approximately the given number of points inside a polygon's bounding box.

    Args:
        polygon_points (list of tuples): List of (x, y) points defining the polygon.
        grid_size (float or None): Size of the grid cells. If None, the grid size will be adjusted
                                   to produce an 8x8 points grid. Default is None.

    Returns:
        numpy.ndarray: An array of (x, y) pairs representing
        the grid points sampled inside the polygon's bounding box.
    """
    if polygon_points is None or len(polygon_points) < 3:
        return np.empty((0, 2), dtype=np.float64)

    pts_arr = np.asarray(polygon_points, dtype=np.float64)
    if (
        pts_arr.ndim != 2
        or pts_arr.shape[1] < 2
        or not np.all(np.isfinite(pts_arr[:, :2]))
    ):
        return np.empty((0, 2), dtype=np.float64)

    # Create a Shapely polygon from the given points
    polygon = Polygon(pts_arr[:, :2])
    if polygon.is_empty:
        return np.empty((0, 2), dtype=np.float64)

    # Get the bounding box of the polygon
    min_x, min_y, max_x, max_y = polygon.bounds
    if not all(math.isfinite(v) for v in (min_x, min_y, max_x, max_y)):
        return np.empty((0, 2), dtype=np.float64)

    # Calculate the size of the bounding box
    bbox_width = max_x - min_x
    bbox_height = max_y - min_y

    # If grid_size is not specified, adjust it to produce an 8x8 points grid
    if grid_size is None:
        bbox_area = bbox_width * bbox_height
        if bbox_area <= 0:
            return np.empty((0, 2), dtype=np.float64)
        # Calculate the number of points per unit length to achieve approximately 8x8 grid
        points_per_unit_length = np.sqrt(64 / bbox_area)
        # Calculate the grid size based on the number of points per unit length
        grid_size = 1 / points_per_unit_length
    elif (
        not isinstance(grid_size, (int, float, np.number))
        or isinstance(grid_size, bool)
        or not math.isfinite(float(grid_size))
        or float(grid_size) <= 0
    ):
        raise ValueError(f"grid_size must be positive, got {grid_size!r}.")
    else:
        grid_size = float(grid_size)

    # Generate grid points within the bounding box
    ceil_x, floor_x = np.ceil(min_x), np.floor(max_x)
    ceil_y, floor_y = np.ceil(min_y), np.floor(max_y)
    if ceil_x <= floor_x:
        x_points = np.arange(ceil_x, floor_x + 1, grid_size)
    else:
        x_points = np.arange(min_x, max_x, grid_size)
    if ceil_y <= floor_y:
        y_points = np.arange(ceil_y, floor_y + 1, grid_size)
    else:
        y_points = np.arange(min_y, max_y, grid_size)
    if x_points.size == 0 or y_points.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    grid_points = np.array(np.meshgrid(x_points, y_points)).T.reshape(-1, 2)

    # Filter points that lie within the polygon
    try:
        from shapely import contains_xy

        inside_mask = contains_xy(polygon, grid_points[:, 0], grid_points[:, 1])
        valid = grid_points[inside_mask]
        if valid.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        return valid
    except ImportError:
        valid_points = [point for point in grid_points if Point(point).within(polygon)]
        if not valid_points:
            return np.empty((0, 2), dtype=np.float64)
        return np.array(valid_points)


def shape_to_dict(shape):
    """Convert a shape object to a JSON-safe dictionary representation.

    If ``shape`` is already a dict, return it unmodified.
    """
    if isinstance(shape, dict):
        return shape
    from annolid.annotation.shape_io import serialize_shape

    return serialize_shape(
        shape,
        include_manual_tag=False,
        include_point_labels=False,
        sanitize_flags=False,
        include_null_mask=True,
    )
