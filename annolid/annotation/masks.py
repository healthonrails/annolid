import ast
import cv2
import numpy as np
import pycocotools.mask as mask_util


def binary_mask_to_coco_rle(binary_mask):
    # Ensure the binary mask is in the correct format (numpy array with dtype=bool)
    binary_mask = np.asarray(binary_mask, dtype=np.uint8)

    # Convert the binary mask to COCO RLE format
    coco_rle = mask_util.encode(np.asfortranarray(binary_mask))
    coco_rle["counts"] = coco_rle["counts"].decode("UTF-8")  # Convert bytes to string

    return coco_rle


def mask_to_polygons(
    mask,
    use_convex_hull=False,
    *,
    simplify: bool = True,
    epsilon_ratio: float = 0.0025,
    min_epsilon: float = 0.5,
    max_epsilon: float = 4.0,
    epsilon: float | None = None,
    max_vertices: int | None = 1000,
):
    """
    convert predicted mask to polygons
    """
    # for cv2 versions that do not support incontiguous array
    mask = np.ascontiguousarray(mask)
    mask = mask.astype(np.uint8)
    # cv2.RETER_CCOMP flag retrieves all the contours
    # the arranges them to a 2-level hierarchy.
    res = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    hierarchy = res[-1]
    # mask is empty
    if hierarchy is None:
        return [], False

    has_holes = (hierarchy.reshape(-1, 4)[:, 3] >= 0).sum() > 0

    res = res[-2]

    simplified_contours = []
    for contour in res:
        if contour.size == 0:
            continue
        contour = np.asarray(contour, dtype=np.float32)
        if contour.ndim == 2:
            contour = contour.reshape(-1, 1, 2)

        if contour.shape[0] < 3:
            simplified_contours.append(contour)
            continue

        if not simplify:
            simplified_contours.append(contour)
            continue

        perimeter = cv2.arcLength(contour, True)
        # Keep polygon detail even for large objects. The previous behavior used
        # epsilon=0.01*perimeter which could over-simplify big masks into very
        # few vertices (e.g. large animals/objects).
        if epsilon is None:
            approx_epsilon = float(perimeter) * float(epsilon_ratio)
            approx_epsilon = max(
                float(min_epsilon),
                min(approx_epsilon, float(max_epsilon)),
            )
        else:
            approx_epsilon = float(epsilon)

        approx = cv2.approxPolyDP(contour, approx_epsilon, True)
        if approx.shape[0] < 3:
            approx = contour

        if max_vertices is not None and approx.shape[0] > int(max_vertices):
            step = int(np.ceil(float(approx.shape[0]) / float(max_vertices)))
            approx = approx[:: max(step, 1)].copy()
            if approx.shape[0] < 3:
                approx = contour

        simplified_contours.append(approx)

    if simplified_contours:
        res = simplified_contours

    if use_convex_hull:
        hull = [cv2.convexHull(contour, False) for contour in res]
        res = [x.flatten() for x in hull]
    else:
        res = [x.flatten() for x in res]

    # convert OpenCV int coordinates [0, H -1 or W-1] to
    # real value coordinate spaces
    res = [x + 0.5 for x in res if len(x) >= 6]

    return res, has_holes


def _parse_rle_input(mask):
    """Parse a stringified RLE dict safely, leaving dict/list inputs unchanged."""
    if isinstance(mask, str):
        return ast.literal_eval(mask)
    return mask


def _squeeze_decoded_mask_2d(mask_array):
    """Ensure a decoded COCO mask array is 2D ``(H, W)``."""
    arr = np.asarray(mask_array)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[:, :, 0]
        return np.any(arr, axis=2).astype(np.uint8)
    return arr


def mask_perimeter(mask):
    """calculate perimeter for a given binary mask"""
    parsed = _parse_rle_input(mask)
    mask_arr = _squeeze_decoded_mask_2d(mask_util.decode(parsed)).astype(np.uint8)
    contours, hierarchy = cv2.findContours(
        mask_arr, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return 0.0
    cnt = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(cnt, True)
    return perimeter


def mask_area(mask):
    """Calculate the area of a RLE mask."""
    parsed = _parse_rle_input(mask)
    return mask_util.area(parsed)


def mask_iou(this_mask, other_mask):
    """
    Calculate intersection over union between two RLE masks.
    """
    this_rle = _parse_rle_input(this_mask)
    other_rle = _parse_rle_input(other_mask)
    _iou = mask_util.iou([this_rle], [other_rle], [False])
    return _iou.flatten()[0]


def calculate_mask_centroid(mask):
    """
    Calculate the centroid of an instance mask in COCO format.

    Arguments:
    mask -- a binary mask in COCO format (RLE dict, stringified RLE, or list of RLEs)

    Returns:
    A tuple containing the x and y coordinates of the centroid in the original image.
    """
    parsed = _parse_rle_input(mask)
    mask_array = _squeeze_decoded_mask_2d(mask_util.decode(parsed))
    # Calculate the center of mass of the binary mask
    if not np.any(mask_array):
        return 0, 0
    try:
        from scipy import ndimage

        center_of_mass = ndimage.center_of_mass(mask_array)
        if not (np.isfinite(center_of_mass[0]) and np.isfinite(center_of_mass[1])):
            return 0, 0
        x = int(center_of_mass[1])
        y = int(center_of_mass[0])
    except ImportError:
        ys, xs = np.nonzero(mask_array)
        if len(xs) == 0:
            return 0, 0
        x = int(np.mean(xs))
        y = int(np.mean(ys))

    return x, y
