#!/usr/bin/env python3
import argparse
import json
import logging

import numpy as np

from annolid.utils.atomic_io import atomic_write_json


def resample_polygon(points, num_points):
    if not points or int(num_points) <= 0:
        return []
    count = int(num_points)
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return []
    if pts.shape[0] == 1:
        return [pts[0].tolist() for _ in range(count)]

    # Ensure the polygon is closed (first and last point are the same)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])

    # Compute Euclidean distances between consecutive points
    dists = np.sqrt(np.sum(np.diff(pts, axis=0) ** 2, axis=1))
    cumulative = np.concatenate(([0.0], np.cumsum(dists)))
    total_length = float(cumulative[-1])
    if not np.isfinite(total_length) or total_length <= 0.0:
        return [pts[0].tolist() for _ in range(count)]

    # Generate target distances equally spaced along the perimeter.
    # Omit last to avoid duplicate start/end point.
    target_distances = np.linspace(0.0, total_length, count + 1)[:-1]

    new_points = []
    max_seg_index = len(pts) - 2
    for t in target_distances:
        i = int(np.searchsorted(cumulative, t, side="right")) - 1
        i = max(0, min(i, max_seg_index))
        t0 = cumulative[i]
        t1 = cumulative[i + 1]
        ratio = (t - t0) / (t1 - t0) if (t1 - t0) > 0 else 0.0
        new_point = pts[i] + ratio * (pts[i + 1] - pts[i])
        new_points.append(new_point.tolist())
    return new_points


def main(args):
    # Configure logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.points <= 0:
        raise ValueError(f"--points must be positive, got {args.points}")
    logging.info("Reading input JSON file: %s", args.input)

    # Read the input JSON file
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    # List to hold the new, resampled polygon shapes
    resampled_shapes = []

    # Process each shape: if it's a polygon, resample its points
    for shape in data.get("shapes", []):
        if shape.get("shape_type") == "polygon":
            original_points = shape.get("points", [])
            if len(original_points) < 2:
                logging.warning(
                    "Skipping shape '%s' because it has fewer than 2 points.",
                    shape.get("label", "unknown"),
                )
                continue

            logging.info(
                "Resampling shape '%s' with %d original points.",
                shape.get("label", "unknown"),
                len(original_points),
            )
            new_points = resample_polygon(original_points, args.points)

            # Create a new shape with a modified label
            new_shape = shape.copy()
            new_shape["label"] = shape.get("label", "") + "_resampled"
            new_shape["points"] = new_points
            resampled_shapes.append(new_shape)

    # Append the resampled shapes to the original shapes list
    logging.info("Adding %d resampled shapes to JSON.", len(resampled_shapes))
    data.setdefault("shapes", []).extend(resampled_shapes)

    # Atomically save the updated JSON to the output file
    atomic_write_json(args.output, data, indent=2, trailing_newline=True)
    logging.info("Resampled polygons saved to %s", args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Resample polygon points in a JSON file."
    )
    parser.add_argument("--input", required=True, help="Path to the input JSON file.")
    parser.add_argument("--output", required=True, help="Path to the output JSON file.")
    parser.add_argument(
        "--points",
        type=int,
        required=True,
        help="Desired number of points per polygon.",
    )

    args = parser.parse_args()
    main(args)
