"""Lightweight, NumPy-only I/O and processing helpers for 3D meshes and point clouds.

Supports:
- Binary and ASCII STL triangle meshes (`read_stl_mesh`, `write_binary_stl`)
- Binary (little/big-endian) and ASCII PLY point clouds and triangle meshes
  (`read_ply`, `write_ply_point_cloud`, `write_ply_mesh`)
- Delimited CSV and whitespace XYZ point clouds (`read_delimited_point_cloud`,
  `write_point_cloud_csv`)
- Deterministic downsampling (voxel grid and uniform stride) and geometry stats

Intentionally keeps zero optional ML/GUI dependencies so it imports cleanly in
lean ``annolid[gui]`` and frozen desktop distributions.
"""

from __future__ import annotations

import csv
import io
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import numpy as np

from annolid.utils.atomic_io import atomic_write_bytes, atomic_write_text

PathLike = Union[str, Path]

_PLY_TYPE_SPECS: dict[str, tuple[str, int]] = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}

_BINARY_STL_RECORD_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ]
)

_CSV_CHUNK_ROWS = 50_000


@dataclass
class PointCloudData:
    """In-memory 3D point cloud representation."""

    points: np.ndarray
    colors: Optional[np.ndarray] = None
    intensity: Optional[np.ndarray] = None
    regions: Optional[list[str]] = None


@dataclass
class TriangleMeshData:
    """In-memory 3D triangle mesh representation."""

    vertices: np.ndarray
    faces: np.ndarray
    normals: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None


def normalize_rgb_uint8(colors: np.ndarray) -> np.ndarray:
    """Normalize ``(N, 3)`` RGB colors in ``[0, 1]`` or ``[0, 255]`` to ``uint8``."""
    arr = np.asarray(colors)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    arr = arr.reshape(-1, 3)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    f32 = np.asarray(arr, dtype=np.float32)
    f32 = np.nan_to_num(f32, nan=0.0, posinf=255.0, neginf=0.0)
    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(np.max(f32))
        min_val = float(np.min(f32))
        if min_val >= 0.0 and max_val <= 1.0:
            f32 = f32 * 255.0
    return np.ascontiguousarray(np.clip(np.rint(f32), 0.0, 255.0).astype(np.uint8))


def filter_finite_points(
    points: np.ndarray,
    *,
    colors: Optional[np.ndarray] = None,
    intensity: Optional[np.ndarray] = None,
    regions: Optional[Sequence[Any]] = None,
) -> PointCloudData:
    """Drop non-finite XYZ rows while keeping aligned colors, intensity, and regions."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return PointCloudData(
            points=np.zeros((0, 3), dtype=np.float32),
            colors=np.zeros((0, 3), dtype=np.uint8) if colors is not None else None,
            intensity=np.zeros((0,), dtype=np.float32)
            if intensity is not None
            else None,
            regions=[] if regions is not None else None,
        )
    if pts.ndim != 2 or pts.shape[1] != 3:
        pts = pts.reshape(-1, 3)

    n = int(pts.shape[0])
    finite_mask = np.all(np.isfinite(pts), axis=1)
    clean_pts = np.ascontiguousarray(pts[finite_mask], dtype=np.float32)

    clean_colors: Optional[np.ndarray] = None
    if colors is not None:
        color_arr = normalize_rgb_uint8(np.asarray(colors))
        if color_arr.shape[0] != n:
            raise ValueError(
                f"Color row count ({color_arr.shape[0]}) does not match point count ({n})."
            )
        clean_colors = np.ascontiguousarray(color_arr[finite_mask], dtype=np.uint8)

    clean_intensity: Optional[np.ndarray] = None
    if intensity is not None:
        inten_arr = np.asarray(intensity, dtype=np.float32).reshape(-1)
        if inten_arr.shape[0] != n:
            raise ValueError(
                f"Intensity count ({inten_arr.shape[0]}) does not match point count ({n})."
            )
        inten_arr = np.nan_to_num(
            inten_arr[finite_mask], nan=0.0, posinf=0.0, neginf=0.0
        )
        clean_intensity = np.ascontiguousarray(inten_arr, dtype=np.float32)

    clean_regions: Optional[list[str]] = None
    if regions is not None:
        if len(regions) != n:
            raise ValueError(
                f"Region count ({len(regions)}) does not match point count ({n})."
            )
        clean_regions = [
            "" if regions[idx] in (None, "") else str(regions[idx])
            for idx in np.flatnonzero(finite_mask)
        ]

    return PointCloudData(
        points=clean_pts,
        colors=clean_colors,
        intensity=clean_intensity,
        regions=clean_regions,
    )


def compute_point_cloud_stats(points: np.ndarray) -> dict[str, Any]:
    """Return finite count, bounding box, center, and spatial extent statistics."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return {
            "total_count": 0,
            "finite_count": 0,
            "non_finite_count": 0,
            "bbox_min": [0.0, 0.0, 0.0],
            "bbox_max": [0.0, 0.0, 0.0],
            "center": [0.0, 0.0, 0.0],
            "extent": [0.0, 0.0, 0.0],
            "max_extent": 0.0,
        }
    pts = pts.reshape(-1, 3)
    total = int(pts.shape[0])
    finite_mask = np.all(np.isfinite(pts), axis=1)
    finite_pts = pts[finite_mask]
    finite_count = int(finite_pts.shape[0])
    if finite_count == 0:
        return {
            "total_count": total,
            "finite_count": 0,
            "non_finite_count": total,
            "bbox_min": [0.0, 0.0, 0.0],
            "bbox_max": [0.0, 0.0, 0.0],
            "center": [0.0, 0.0, 0.0],
            "extent": [0.0, 0.0, 0.0],
            "max_extent": 0.0,
        }
    bbox_min = finite_pts.min(axis=0)
    bbox_max = finite_pts.max(axis=0)
    extent = bbox_max - bbox_min
    center = 0.5 * (bbox_min + bbox_max)
    return {
        "total_count": total,
        "finite_count": finite_count,
        "non_finite_count": total - finite_count,
        "bbox_min": [float(v) for v in bbox_min],
        "bbox_max": [float(v) for v in bbox_max],
        "center": [float(v) for v in center],
        "extent": [float(v) for v in extent],
        "max_extent": float(np.max(extent)),
    }


def downsample_point_cloud(
    points: np.ndarray,
    *,
    max_points: Optional[int] = None,
    voxel_size: Optional[float] = None,
    colors: Optional[np.ndarray] = None,
    intensity: Optional[np.ndarray] = None,
    regions: Optional[Sequence[Any]] = None,
) -> PointCloudData:
    """Deterministically downsample a 3D point cloud via voxel grid and/or stride."""
    cloud = filter_finite_points(
        points,
        colors=colors,
        intensity=intensity,
        regions=regions,
    )
    pts = cloud.points
    cols = cloud.colors
    inten = cloud.intensity
    regs = cloud.regions

    if pts.shape[0] == 0:
        return cloud

    if voxel_size is not None:
        vsize = float(voxel_size)
        if not np.isfinite(vsize) or vsize <= 0.0:
            raise ValueError("voxel_size must be a finite positive number.")
        origin = pts.min(axis=0)
        voxel_keys = np.floor((pts.astype(np.float64) - origin) / vsize).astype(
            np.int64
        )
        _, first_indices, inverse, counts = np.unique(
            voxel_keys,
            axis=0,
            return_index=True,
            return_inverse=True,
            return_counts=True,
        )
        num_voxels = int(counts.shape[0])
        counts_f64 = counts.astype(np.float64)[:, None]

        sum_pts = np.zeros((num_voxels, 3), dtype=np.float64)
        np.add.at(sum_pts, inverse, pts.astype(np.float64))
        pts = np.ascontiguousarray(sum_pts / counts_f64, dtype=np.float32)

        if cols is not None:
            sum_cols = np.zeros((num_voxels, 3), dtype=np.float64)
            np.add.at(sum_cols, inverse, cols.astype(np.float64))
            cols = np.ascontiguousarray(
                np.clip(np.rint(sum_cols / counts_f64), 0.0, 255.0).astype(np.uint8)
            )
        if inten is not None:
            sum_inten = np.zeros((num_voxels,), dtype=np.float64)
            np.add.at(sum_inten, inverse, inten.astype(np.float64))
            inten = np.ascontiguousarray(
                sum_inten / counts.astype(np.float64), dtype=np.float32
            )
        if regs is not None:
            regs = [regs[int(idx)] for idx in first_indices]

    if max_points is not None:
        cap = int(max_points)
        if cap <= 0:
            raise ValueError("max_points must be a positive integer.")
        if pts.shape[0] > cap:
            keep = np.linspace(0, pts.shape[0] - 1, cap, dtype=np.int64)
            pts = np.ascontiguousarray(pts[keep], dtype=np.float32)
            if cols is not None:
                cols = np.ascontiguousarray(cols[keep], dtype=np.uint8)
            if inten is not None:
                inten = np.ascontiguousarray(inten[keep], dtype=np.float32)
            if regs is not None:
                regs = [regs[int(idx)] for idx in keep]

    return PointCloudData(points=pts, colors=cols, intensity=inten, regions=regs)


def compute_triangle_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute unit face normals for ``(V, 3)`` vertices and ``(F, 3)`` faces."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if tris.shape[0] == 0 or verts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = np.where(norms > 1e-12, cross / safe_norms, 0.0)
    return np.ascontiguousarray(unit, dtype=np.float32)


def _sanitized_valid_faces(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(vertices, dtype=np.float32)
    if verts.size == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    verts = verts.reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int64)
    if tris.size == 0:
        return verts, np.zeros((0, 3), dtype=np.int32)
    tris = tris.reshape(-1, 3)
    n_verts = int(verts.shape[0])
    in_bounds = np.all((tris >= 0) & (tris < n_verts), axis=1)
    tris = tris[in_bounds]
    if tris.shape[0] == 0:
        return verts, np.zeros((0, 3), dtype=np.int32)
    finite_verts = np.all(np.isfinite(verts), axis=1)
    valid_tris = np.all(finite_verts[tris], axis=1)
    return verts, np.ascontiguousarray(tris[valid_tris], dtype=np.int32)


def write_binary_stl(
    path: PathLike,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    header_text: str = "Annolid binary STL",
) -> Path:
    """Atomically write a standard binary STL triangle mesh."""
    out_path = Path(path).expanduser().resolve()
    verts, tris = _sanitized_valid_faces(vertices, faces)

    clean_header = str(header_text or "Annolid binary STL").strip()
    # Binary STL headers must never begin with "solid" so strict parsers do not
    # misidentify them as ASCII STL files.
    if clean_header.lower().startswith("solid"):
        clean_header = f"Binary: {clean_header}"
    header_bytes = clean_header.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")

    tri_count = int(tris.shape[0])
    records = np.zeros(tri_count, dtype=_BINARY_STL_RECORD_DTYPE)
    if tri_count > 0:
        normals = compute_triangle_normals(verts, tris)
        records["normal"] = normals
        records["v0"] = verts[tris[:, 0]]
        records["v1"] = verts[tris[:, 1]]
        records["v2"] = verts[tris[:, 2]]
        records["attr"] = 0

    payload = bytearray(84 + tri_count * 50)
    payload[0:80] = header_bytes
    struct.pack_into("<I", payload, 80, tri_count)
    if tri_count > 0:
        payload[84:] = records.tobytes()

    atomic_write_bytes(out_path, payload)
    return out_path


def _parse_ascii_stl(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    text = raw.decode("utf-8", errors="ignore")
    tri_verts: list[tuple[float, float, float]] = []
    tri_normals: list[tuple[float, float, float]] = []
    current_normal = (0.0, 0.0, 0.0)
    facet_vertices: list[tuple[float, float, float]] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if lower.startswith("facet normal"):
            parts = stripped.split()
            if len(parts) >= 5:
                try:
                    nx, ny, nz = float(parts[2]), float(parts[3]), float(parts[4])
                    if np.isfinite(nx) and np.isfinite(ny) and np.isfinite(nz):
                        current_normal = (nx, ny, nz)
                    else:
                        current_normal = (0.0, 0.0, 0.0)
                except ValueError:
                    current_normal = (0.0, 0.0, 0.0)
            facet_vertices = []
        elif lower.startswith("vertex"):
            parts = stripped.split()
            if len(parts) >= 4:
                try:
                    vx, vy, vz = float(parts[1]), float(parts[2]), float(parts[3])
                    if np.isfinite(vx) and np.isfinite(vy) and np.isfinite(vz):
                        facet_vertices.append((vx, vy, vz))
                except ValueError:
                    pass
        elif lower.startswith("endfacet"):
            if len(facet_vertices) >= 3:
                # Fan-triangulate in case a facet lists >3 vertices
                v0 = facet_vertices[0]
                for idx in range(1, len(facet_vertices) - 1):
                    tri_verts.extend((v0, facet_vertices[idx], facet_vertices[idx + 1]))
                    tri_normals.append(current_normal)
            facet_vertices = []

    if not tri_verts:
        return np.zeros((0, 3, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    verts_arr = np.asarray(tri_verts, dtype=np.float32).reshape(-1, 3, 3)
    normals_arr = np.asarray(tri_normals, dtype=np.float32).reshape(-1, 3)
    return verts_arr, normals_arr


def read_stl_mesh(
    path: PathLike, *, deduplicate_vertices: bool = True
) -> TriangleMeshData:
    """Read a binary or ASCII STL file into ``TriangleMeshData``."""
    src_path = Path(path).expanduser().resolve()
    raw = src_path.read_bytes()
    if len(raw) == 0:
        raise ValueError(f"STL file is empty: {src_path}")

    is_binary = False
    if len(raw) >= 84:
        expected_tris = struct.unpack_from("<I", raw, 80)[0]
        if 84 + int(expected_tris) * 50 == len(raw):
            is_binary = True

    if is_binary:
        expected_tris = struct.unpack_from("<I", raw, 80)[0]
        if expected_tris == 0:
            return TriangleMeshData(
                vertices=np.zeros((0, 3), dtype=np.float32),
                faces=np.zeros((0, 3), dtype=np.int32),
                normals=np.zeros((0, 3), dtype=np.float32),
            )
        records = np.frombuffer(
            raw, dtype=_BINARY_STL_RECORD_DTYPE, count=int(expected_tris), offset=84
        )
        tri_verts = np.stack((records["v0"], records["v1"], records["v2"]), axis=1)
        normals = np.array(records["normal"], dtype=np.float32, copy=True)
    else:
        probe = raw[:512]
        probe_lower = probe.decode("ascii", errors="ignore").lower()
        looks_ascii = (b"\x00" not in probe) and (
            "solid" in probe_lower or "facet" in probe_lower
        )
        if not looks_ascii:
            if len(raw) >= 84:
                expected_tris = struct.unpack_from("<I", raw, 80)[0]
                expected_size = 84 + int(expected_tris) * 50
                raise ValueError(
                    f"Truncated or malformed binary STL '{src_path.name}': "
                    f"expected {expected_size} bytes for {expected_tris} triangles, "
                    f"got {len(raw)} bytes."
                )
            raise ValueError(
                f"Malformed STL file '{src_path.name}': neither valid binary nor ASCII STL."
            )
        tri_verts, normals = _parse_ascii_stl(raw)

    if tri_verts.shape[0] == 0:
        return TriangleMeshData(
            vertices=np.zeros((0, 3), dtype=np.float32),
            faces=np.zeros((0, 3), dtype=np.int32),
            normals=np.zeros((0, 3), dtype=np.float32),
        )

    finite_tris = np.all(np.isfinite(tri_verts), axis=(1, 2))
    tri_verts = np.ascontiguousarray(tri_verts[finite_tris], dtype=np.float32)
    normals = np.ascontiguousarray(normals[finite_tris], dtype=np.float32)
    flat_verts = tri_verts.reshape(-1, 3)

    if deduplicate_vertices and flat_verts.shape[0] > 0:
        unique_verts, inverse = np.unique(flat_verts, axis=0, return_inverse=True)
        vertices = np.ascontiguousarray(unique_verts, dtype=np.float32)
        faces = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int32)
    else:
        vertices = np.ascontiguousarray(flat_verts, dtype=np.float32)
        faces = np.arange(flat_verts.shape[0], dtype=np.int32).reshape(-1, 3)

    # Fill missing or non-finite normals from triangle geometry.
    bad_normals = (~np.all(np.isfinite(normals), axis=1)) | (
        np.linalg.norm(normals, axis=1) < 1e-8
    )
    if np.any(bad_normals):
        computed = compute_triangle_normals(vertices, faces)
        normals = np.where(bad_normals[:, None], computed, normals).astype(
            np.float32, copy=False
        )

    return TriangleMeshData(vertices=vertices, faces=faces, normals=normals)


def write_ply_point_cloud(
    path: PathLike,
    points: np.ndarray,
    *,
    colors: Optional[np.ndarray] = None,
    intensity: Optional[np.ndarray] = None,
    binary: bool = True,
    comment: Optional[str] = None,
) -> Path:
    """Atomically write a binary or ASCII PLY point cloud with optional RGB/intensity."""
    out_path = Path(path).expanduser().resolve()
    cloud = filter_finite_points(points, colors=colors, intensity=intensity)
    pts = cloud.points
    cols = cloud.colors
    inten = cloud.intensity
    count = int(pts.shape[0])

    header = [
        "ply",
        "format binary_little_endian 1.0" if binary else "format ascii 1.0",
    ]
    if comment:
        clean_comment = str(comment).replace("\r", " ").replace("\n", " ").strip()
        if clean_comment:
            header.append(f"comment {clean_comment}")
    header.extend(
        [
            f"element vertex {count}",
            "property float x",
            "property float y",
            "property float z",
        ]
    )
    if cols is not None:
        header.extend(
            [
                "property uchar red",
                "property uchar green",
                "property uchar blue",
            ]
        )
    if inten is not None:
        header.append("property float intensity")
    header.append("end_header")
    header_bytes = ("\n".join(header) + "\n").encode("ascii")

    if binary:
        fields: list[tuple[str, str]] = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
        if cols is not None:
            fields.extend([("red", "u1"), ("green", "u1"), ("blue", "u1")])
        if inten is not None:
            fields.append(("intensity", "<f4"))
        rec = np.empty(count, dtype=np.dtype(fields))
        if count > 0:
            rec["x"] = pts[:, 0]
            rec["y"] = pts[:, 1]
            rec["z"] = pts[:, 2]
            if cols is not None:
                rec["red"] = cols[:, 0]
                rec["green"] = cols[:, 1]
                rec["blue"] = cols[:, 2]
            if inten is not None:
                rec["intensity"] = inten
        atomic_write_bytes(out_path, header_bytes + rec.tobytes())
        return out_path

    lines = list(header)
    if count > 0:
        xs = pts[:, 0].tolist()
        ys = pts[:, 1].tolist()
        zs = pts[:, 2].tolist()
        if cols is not None and inten is not None:
            rs = cols[:, 0].tolist()
            gs = cols[:, 1].tolist()
            bs = cols[:, 2].tolist()
            iv = inten.tolist()
            lines.extend(
                f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b} {val:.6f}"
                for x, y, z, r, g, b, val in zip(xs, ys, zs, rs, gs, bs, iv)
            )
        elif cols is not None:
            rs = cols[:, 0].tolist()
            gs = cols[:, 1].tolist()
            bs = cols[:, 2].tolist()
            lines.extend(
                f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}"
                for x, y, z, r, g, b in zip(xs, ys, zs, rs, gs, bs)
            )
        elif inten is not None:
            iv = inten.tolist()
            lines.extend(
                f"{x:.6f} {y:.6f} {z:.6f} {val:.6f}"
                for x, y, z, val in zip(xs, ys, zs, iv)
            )
        else:
            lines.extend(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in zip(xs, ys, zs))
    atomic_write_text(out_path, "\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_ply_mesh(
    path: PathLike,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    colors: Optional[np.ndarray] = None,
    binary: bool = False,
) -> Path:
    """Atomically write an ASCII or binary little-endian PLY triangle mesh."""
    out_path = Path(path).expanduser().resolve()
    verts, tris = _sanitized_valid_faces(vertices, faces)
    cols: Optional[np.ndarray] = None
    if colors is not None:
        cols = normalize_rgb_uint8(colors)
        if cols.shape[0] != verts.shape[0]:
            raise ValueError(
                f"Vertex color count ({cols.shape[0]}) does not match vertex count ({verts.shape[0]})."
            )

    header = [
        "ply",
        "format binary_little_endian 1.0" if binary else "format ascii 1.0",
        f"element vertex {int(verts.shape[0])}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if cols is not None:
        header.extend(
            [
                "property uchar red",
                "property uchar green",
                "property uchar blue",
            ]
        )
    header.extend(
        [
            f"element face {int(tris.shape[0])}",
            "property list uchar int vertex_indices",
            "end_header",
        ]
    )

    if binary:
        header_bytes = ("\n".join(header) + "\n").encode("ascii")
        v_fields: list[tuple[str, str]] = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
        if cols is not None:
            v_fields.extend([("red", "u1"), ("green", "u1"), ("blue", "u1")])
        v_rec = np.empty(int(verts.shape[0]), dtype=np.dtype(v_fields))
        if verts.shape[0] > 0:
            v_rec["x"] = verts[:, 0]
            v_rec["y"] = verts[:, 1]
            v_rec["z"] = verts[:, 2]
            if cols is not None:
                v_rec["red"] = cols[:, 0]
                v_rec["green"] = cols[:, 1]
                v_rec["blue"] = cols[:, 2]
        f_dtype = np.dtype([("count", "u1"), ("idx", "<i4", (3,))])
        f_rec = np.empty(int(tris.shape[0]), dtype=f_dtype)
        if tris.shape[0] > 0:
            f_rec["count"] = 3
            f_rec["idx"] = tris
        atomic_write_bytes(out_path, header_bytes + v_rec.tobytes() + f_rec.tobytes())
        return out_path

    lines = list(header)
    if verts.shape[0] > 0:
        xs = verts[:, 0].tolist()
        ys = verts[:, 1].tolist()
        zs = verts[:, 2].tolist()
        if cols is not None:
            rs = cols[:, 0].tolist()
            gs = cols[:, 1].tolist()
            bs = cols[:, 2].tolist()
            lines.extend(
                f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}"
                for x, y, z, r, g, b in zip(xs, ys, zs, rs, gs, bs)
            )
        else:
            lines.extend(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in zip(xs, ys, zs))
    if tris.shape[0] > 0:
        a_col = tris[:, 0].tolist()
        b_col = tris[:, 1].tolist()
        c_col = tris[:, 2].tolist()
        lines.extend(f"3 {a} {b} {c}" for a, b, c in zip(a_col, b_col, c_col))

    atomic_write_text(out_path, "\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _find_ply_header_end(raw: bytes) -> tuple[str, int]:
    """Locate ``end_header`` in a PLY byte stream (LF or CRLF) and return exact byte offset."""
    search_window = raw[:65536]
    pos = 0
    while pos < len(search_window):
        nl = search_window.find(b"\n", pos)
        if nl == -1:
            line = search_window[pos:]
            next_pos = len(search_window)
        else:
            line = search_window[pos:nl]
            next_pos = nl + 1
        if line.rstrip(b"\r").strip() == b"end_header":
            return search_window[:pos].decode("ascii", errors="ignore"), next_pos
        pos = next_pos
    raise ValueError("Invalid PLY file: missing 'end_header'.")


def read_ply(path: PathLike) -> tuple[PointCloudData, Optional[np.ndarray]]:
    """Read an ASCII or binary (little/big-endian) PLY point cloud or triangle mesh."""
    src_path = Path(path).expanduser().resolve()
    raw = src_path.read_bytes()
    header_text, body_offset = _find_ply_header_end(raw)
    header_lines = [line.strip() for line in header_text.splitlines() if line.strip()]
    if not header_lines or header_lines[0].lower() != "ply":
        raise ValueError(f"Not a valid PLY file: {src_path}")

    ply_format = ""
    elements: list[dict[str, Any]] = []
    current_element: Optional[dict[str, Any]] = None

    for line in header_lines[1:]:
        parts = line.split()
        if not parts:
            continue
        keyword = parts[0].lower()
        if keyword in ("comment", "obj_info"):
            continue
        if keyword == "format" and len(parts) >= 2:
            ply_format = parts[1].lower()
        elif keyword == "element" and len(parts) >= 3:
            elem_count = int(parts[2])
            if elem_count < 0:
                raise ValueError(
                    f"Invalid negative PLY element count ({elem_count}) for '{parts[1]}'."
                )
            current_element = {
                "name": parts[1].lower(),
                "count": elem_count,
                "properties": [],
            }
            elements.append(current_element)
        elif keyword == "property" and current_element is not None:
            if len(parts) >= 5 and parts[1].lower() == "list":
                current_element["properties"].append(
                    {
                        "is_list": True,
                        "count_type": parts[2].lower(),
                        "item_type": parts[3].lower(),
                        "name": parts[4].lower(),
                    }
                )
            elif len(parts) >= 3:
                current_element["properties"].append(
                    {
                        "is_list": False,
                        "type": parts[1].lower(),
                        "name": parts[2].lower(),
                    }
                )

    if ply_format not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise ValueError(f"Unsupported PLY format '{ply_format}' in {src_path}")

    points = np.zeros((0, 3), dtype=np.float32)
    colors: Optional[np.ndarray] = None
    intensity: Optional[np.ndarray] = None
    faces: Optional[np.ndarray] = None

    if ply_format == "ascii":
        text_lines = [
            line.strip()
            for line in raw[body_offset:].decode("utf-8", errors="ignore").splitlines()
            if line.strip()
        ]
        cursor = 0
        for elem in elements:
            name = elem["name"]
            count = int(elem["count"])
            props = elem["properties"]
            if name == "vertex":
                prop_idx = {
                    p["name"]: idx for idx, p in enumerate(props) if not p["is_list"]
                }
                ix, iy, iz = prop_idx.get("x"), prop_idx.get("y"), prop_idx.get("z")
                ir = prop_idx.get("red", prop_idx.get("r"))
                ig = prop_idx.get("green", prop_idx.get("g"))
                ib = prop_idx.get("blue", prop_idx.get("b"))
                has_rgb = ir is not None and ig is not None and ib is not None
                ii = prop_idx.get("intensity", prop_idx.get("scalar"))
                available = min(count, max(0, len(text_lines) - cursor))
                pts_list = np.zeros((available, 3), dtype=np.float32)
                cols_list = (
                    np.zeros((available, 3), dtype=np.float32) if has_rgb else None
                )
                inten_list = (
                    np.zeros((available,), dtype=np.float32) if ii is not None else None
                )
                for row_i in range(available):
                    tokens = text_lines[cursor + row_i].split()
                    if (
                        ix is not None
                        and iy is not None
                        and iz is not None
                        and max(ix, iy, iz) < len(tokens)
                    ):
                        pts_list[row_i, 0] = float(tokens[ix])
                        pts_list[row_i, 1] = float(tokens[iy])
                        pts_list[row_i, 2] = float(tokens[iz])
                    if cols_list is not None and max(ir, ig, ib) < len(tokens):
                        cols_list[row_i, 0] = float(tokens[ir])
                        cols_list[row_i, 1] = float(tokens[ig])
                        cols_list[row_i, 2] = float(tokens[ib])
                    if inten_list is not None and ii < len(tokens):
                        inten_list[row_i] = float(tokens[ii])
                points = pts_list
                if cols_list is not None:
                    colors = normalize_rgb_uint8(cols_list)
                intensity = inten_list
                cursor += available
            elif name == "face":
                available = min(count, max(0, len(text_lines) - cursor))
                tri_list: list[tuple[int, int, int]] = []
                for row_i in range(available):
                    tokens = text_lines[cursor + row_i].split()
                    if not tokens:
                        continue
                    n_vert = int(tokens[0])
                    if n_vert < 0:
                        raise ValueError(
                            f"Invalid negative PLY face vertex count ({n_vert}) in '{name}'."
                        )
                    if n_vert >= 3 and len(tokens) >= 1 + n_vert:
                        idxs = [int(tokens[1 + k]) for k in range(n_vert)]
                        for k in range(1, n_vert - 1):
                            tri_list.append((idxs[0], idxs[k], idxs[k + 1]))
                faces = (
                    np.asarray(tri_list, dtype=np.int32).reshape(-1, 3)
                    if tri_list
                    else np.zeros((0, 3), dtype=np.int32)
                )
                cursor += available
            else:
                cursor += count
    else:
        endian = "<" if ply_format == "binary_little_endian" else ">"
        pos = body_offset
        total_len = len(raw)

        for elem in elements:
            name = elem["name"]
            count = int(elem["count"])
            props = elem["properties"]
            has_list = any(p["is_list"] for p in props)

            if not has_list:
                dtype_fields: list[tuple[str, str]] = []
                for idx, p in enumerate(props):
                    spec = _PLY_TYPE_SPECS.get(p["type"])
                    if spec is None:
                        raise ValueError(f"Unsupported PLY property type: {p['type']}")
                    code, size = spec
                    dt = f"{endian}{code}" if size > 1 else code
                    field_name = p["name"] or f"prop_{idx}"
                    dtype_fields.append((field_name, dt))
                rec_dtype = np.dtype(dtype_fields)
                stride = int(rec_dtype.itemsize)
                needed = count * stride
                if pos + needed > total_len:
                    raise ValueError(
                        f"Truncated binary PLY element '{name}': expected {needed} bytes, "
                        f"only {max(0, total_len - pos)} available."
                    )
                if name == "vertex" and count > 0:
                    rec = np.frombuffer(raw, dtype=rec_dtype, count=count, offset=pos)
                    field_names = set(rec.dtype.names or ())
                    if {"x", "y", "z"}.issubset(field_names):
                        points = np.column_stack(
                            (
                                rec["x"].astype(np.float32),
                                rec["y"].astype(np.float32),
                                rec["z"].astype(np.float32),
                            )
                        )
                    r_key = (
                        "red"
                        if "red" in field_names
                        else ("r" if "r" in field_names else None)
                    )
                    g_key = (
                        "green"
                        if "green" in field_names
                        else ("g" if "g" in field_names else None)
                    )
                    b_key = (
                        "blue"
                        if "blue" in field_names
                        else ("b" if "b" in field_names else None)
                    )
                    if r_key and g_key and b_key:
                        raw_cols = np.column_stack((rec[r_key], rec[g_key], rec[b_key]))
                        colors = normalize_rgb_uint8(raw_cols)
                    i_key = (
                        "intensity"
                        if "intensity" in field_names
                        else ("scalar" if "scalar" in field_names else None)
                    )
                    if i_key:
                        intensity = np.ascontiguousarray(rec[i_key].astype(np.float32))
                pos += needed
            else:
                validated_props: list[dict[str, Any]] = []
                for p in props:
                    if p["is_list"]:
                        c_spec = _PLY_TYPE_SPECS.get(p["count_type"])
                        if c_spec is None:
                            raise ValueError(
                                f"Unsupported PLY list count type: {p['count_type']}"
                            )
                        i_spec = _PLY_TYPE_SPECS.get(p["item_type"])
                        if i_spec is None:
                            raise ValueError(
                                f"Unsupported PLY list item type: {p['item_type']}"
                            )
                        validated_props.append(
                            {
                                "is_list": True,
                                "name": p["name"],
                                "c_code": c_spec[0],
                                "c_size": c_spec[1],
                                "i_code": i_spec[0],
                                "i_size": i_spec[1],
                            }
                        )
                    else:
                        s_spec = _PLY_TYPE_SPECS.get(p["type"])
                        if s_spec is None:
                            raise ValueError(
                                f"Unsupported PLY property type: {p['type']}"
                            )
                        validated_props.append(
                            {
                                "is_list": False,
                                "s_size": s_spec[1],
                            }
                        )
                tri_list = []
                for _ in range(count):
                    for p in validated_props:
                        if p["is_list"]:
                            c_code = p["c_code"]
                            c_size = p["c_size"]
                            i_code = p["i_code"]
                            i_size = p["i_size"]
                            if pos + c_size > total_len:
                                raise ValueError(
                                    f"Truncated binary PLY list length in '{name}'."
                                )
                            list_len = struct.unpack_from(
                                f"{endian}{c_code}", raw, pos
                            )[0]
                            pos += c_size
                            if list_len < 0:
                                raise ValueError(
                                    f"Invalid negative PLY list length ({list_len}) in '{name}'."
                                )
                            byte_len = int(list_len) * i_size
                            if pos + byte_len > total_len:
                                raise ValueError(
                                    f"Truncated binary PLY list items in '{name}'."
                                )
                            if name == "face" and p["name"] in (
                                "vertex_indices",
                                "vertex_index",
                            ):
                                idxs = struct.unpack_from(
                                    f"{endian}{int(list_len)}{i_code}", raw, pos
                                )
                                for k in range(1, len(idxs) - 1):
                                    tri_list.append(
                                        (int(idxs[0]), int(idxs[k]), int(idxs[k + 1]))
                                    )
                            pos += byte_len
                        else:
                            s_size = p["s_size"]
                            if pos + s_size > total_len:
                                raise ValueError(
                                    f"Truncated binary PLY scalar in '{name}'."
                                )
                            pos += s_size
                if name == "face":
                    faces = (
                        np.asarray(tri_list, dtype=np.int32).reshape(-1, 3)
                        if tri_list
                        else np.zeros((0, 3), dtype=np.int32)
                    )

    # Preserve exact vertex indices when faces are present; filter non-finite points
    # for pure point clouds.
    if faces is None:
        cloud = filter_finite_points(points, colors=colors, intensity=intensity)
    else:
        cloud = PointCloudData(
            points=np.ascontiguousarray(points, dtype=np.float32),
            colors=colors,
            intensity=intensity,
        )
        _, faces = _sanitized_valid_faces(cloud.points, faces)
    return cloud, faces


def _format_csv_region(raw_label: Any) -> str:
    if raw_label in (None, ""):
        return ""
    escaped = str(raw_label).replace('"', '""')
    return f'"{escaped}"'


def write_point_cloud_csv(
    path: PathLike,
    points: np.ndarray,
    *,
    intensity: Optional[np.ndarray] = None,
    colors: Optional[np.ndarray] = None,
    region_labels: Optional[Sequence[Any]] = None,
    drop_non_finite: bool = True,
) -> Path:
    """Atomically write a delimited point cloud CSV using chunked formatting."""
    out_path = Path(path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pts_raw = np.asarray(points, dtype=np.float32)
    pts = pts_raw.reshape(-1, 3) if pts_raw.size else np.zeros((0, 3), dtype=np.float32)
    n = int(pts.shape[0])

    inten_arr: Optional[np.ndarray] = None
    if intensity is not None:
        inten_arr = np.asarray(intensity, dtype=np.float32).reshape(-1)
        if inten_arr.shape[0] != n:
            raise ValueError(
                f"Intensity count ({inten_arr.shape[0]}) does not match point count ({n})."
            )

    color_arr: Optional[np.ndarray] = None
    if colors is not None:
        color_arr = normalize_rgb_uint8(np.asarray(colors))
        if color_arr.shape[0] != n:
            raise ValueError(
                f"Color count ({color_arr.shape[0]}) does not match point count ({n})."
            )

    region_seq: Optional[Sequence[Any]] = None
    if region_labels is not None:
        if len(region_labels) == n:
            region_seq = region_labels

    if drop_non_finite and n > 0:
        finite_mask = np.all(np.isfinite(pts), axis=1)
        if not np.all(finite_mask):
            keep = np.flatnonzero(finite_mask)
            pts = np.ascontiguousarray(pts[keep], dtype=np.float32)
            if inten_arr is not None:
                inten_arr = inten_arr[keep]
            if color_arr is not None:
                color_arr = color_arr[keep]
            if region_seq is not None:
                region_seq = [region_seq[int(i)] for i in keep]

    if inten_arr is not None:
        inten_arr = np.nan_to_num(inten_arr, nan=0.0, posinf=0.0, neginf=0.0)

    header_parts = ["x", "y", "z"]
    if inten_arr is not None:
        header_parts.append("intensity")
    if region_seq is not None:
        header_parts.append("region")
    if color_arr is not None:
        header_parts.extend(["red", "green", "blue"])

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(",".join(header_parts) + "\n")
            total = int(pts.shape[0])
            for start in range(0, total, _CSV_CHUNK_ROWS):
                stop = min(total, start + _CSV_CHUNK_ROWS)
                xs = pts[start:stop, 0].tolist()
                ys = pts[start:stop, 1].tolist()
                zs = pts[start:stop, 2].tolist()
                ivs = inten_arr[start:stop].tolist() if inten_arr is not None else None
                regs = region_seq[start:stop] if region_seq is not None else None
                if color_arr is not None:
                    rs = color_arr[start:stop, 0].tolist()
                    gs = color_arr[start:stop, 1].tolist()
                    bs = color_arr[start:stop, 2].tolist()
                else:
                    rs = gs = bs = None

                if ivs is not None and regs is not None and rs is not None:
                    lines = [
                        f"{x:.6f},{y:.6f},{z:.6f},{iv:.6f},{_format_csv_region(rg)},{r},{g},{b}"
                        for x, y, z, iv, rg, r, g, b in zip(
                            xs, ys, zs, ivs, regs, rs, gs, bs
                        )
                    ]
                elif ivs is not None and rs is not None:
                    lines = [
                        f"{x:.6f},{y:.6f},{z:.6f},{iv:.6f},{r},{g},{b}"
                        for x, y, z, iv, r, g, b in zip(xs, ys, zs, ivs, rs, gs, bs)
                    ]
                elif ivs is not None and regs is not None:
                    lines = [
                        f"{x:.6f},{y:.6f},{z:.6f},{iv:.6f},{_format_csv_region(rg)}"
                        for x, y, z, iv, rg in zip(xs, ys, zs, ivs, regs)
                    ]
                elif ivs is not None:
                    lines = [
                        f"{x:.6f},{y:.6f},{z:.6f},{iv:.6f}"
                        for x, y, z, iv in zip(xs, ys, zs, ivs)
                    ]
                elif regs is not None and rs is not None:
                    lines = [
                        f"{x:.6f},{y:.6f},{z:.6f},{_format_csv_region(rg)},{r},{g},{b}"
                        for x, y, z, rg, r, g, b in zip(xs, ys, zs, regs, rs, gs, bs)
                    ]
                elif rs is not None:
                    lines = [
                        f"{x:.6f},{y:.6f},{z:.6f},{r},{g},{b}"
                        for x, y, z, r, g, b in zip(xs, ys, zs, rs, gs, bs)
                    ]
                elif regs is not None:
                    lines = [
                        f"{x:.6f},{y:.6f},{z:.6f},{_format_csv_region(rg)}"
                        for x, y, z, rg in zip(xs, ys, zs, regs)
                    ]
                else:
                    lines = [f"{x:.6f},{y:.6f},{z:.6f}" for x, y, z in zip(xs, ys, zs)]

                if lines:
                    fh.write("\n".join(lines) + "\n")
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return out_path


def _parse_float_token(value: str) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(parsed):
        return None
    return parsed


def _iter_delimited_rows(text: str) -> Iterable[list[str]]:
    first_data = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            first_data = stripped
            break
    if not first_data:
        return

    if "," in first_data:
        reader = csv.reader(io.StringIO(text))
        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if not first or first.startswith("#"):
                continue
            yield [cell.strip() for cell in row]
        return

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        yield stripped.split()


def read_delimited_point_cloud(
    path: PathLike,
    *,
    max_points: Optional[int] = None,
) -> PointCloudData:
    """Read a header-aware CSV or whitespace-delimited XYZ point cloud file."""
    src_path = Path(path).expanduser().resolve()
    text = src_path.read_text(encoding="utf-8", errors="ignore")
    rows = list(_iter_delimited_rows(text))
    if not rows:
        return PointCloudData(points=np.zeros((0, 3), dtype=np.float32))

    # Detect header row vs numeric first row
    col_x, col_y, col_z = 0, 1, 2
    col_r: Optional[int] = None
    col_g: Optional[int] = None
    col_b: Optional[int] = None
    col_intensity: Optional[int] = None
    col_region: Optional[int] = None

    first = rows[0]
    first_is_header = (
        len(first) >= 3
        and _parse_float_token(first[0]) is None
        and _parse_float_token(first[1]) is None
        and _parse_float_token(first[2]) is None
    )
    data_rows = rows[1:] if first_is_header else rows

    if first_is_header:
        header_map = {name.strip().lower(): idx for idx, name in enumerate(first)}
        col_x = header_map.get("x", 0)
        col_y = header_map.get("y", 1)
        col_z = header_map.get("z", 2)
        col_r = header_map.get("red", header_map.get("r"))
        col_g = header_map.get("green", header_map.get("g"))
        col_b = header_map.get("blue", header_map.get("b"))
        col_intensity = header_map.get(
            "intensity", header_map.get("scalar", header_map.get("confidence"))
        )
        col_region = header_map.get("region", header_map.get("label"))
    elif data_rows and len(data_rows[0]) >= 6:
        # Standard headerless XYZRGB format: x y z r g b
        if all(_parse_float_token(data_rows[0][i]) is not None for i in range(6)):
            col_r, col_g, col_b = 3, 4, 5
    elif data_rows and len(data_rows[0]) == 4:
        if _parse_float_token(data_rows[0][3]) is not None:
            col_intensity = 3

    has_rgb = col_r is not None and col_g is not None and col_b is not None
    pts_list: list[tuple[float, float, float]] = []
    cols_list: list[tuple[float, float, float]] = []
    inten_list: list[float] = []
    reg_list: list[str] = []

    req_xyz = max(col_x, col_y, col_z)
    for row in data_rows:
        if len(row) <= req_xyz:
            continue
        x = _parse_float_token(row[col_x])
        y = _parse_float_token(row[col_y])
        z = _parse_float_token(row[col_z])
        if x is None or y is None or z is None:
            continue
        pts_list.append((x, y, z))
        if has_rgb and col_r is not None and col_g is not None and col_b is not None:
            if max(col_r, col_g, col_b) < len(row):
                r = _parse_float_token(row[col_r])
                g = _parse_float_token(row[col_g])
                b = _parse_float_token(row[col_b])
                cols_list.append(
                    (
                        r if r is not None else 0.0,
                        g if g is not None else 0.0,
                        b if b is not None else 0.0,
                    )
                )
            else:
                cols_list.append((0.0, 0.0, 0.0))
        if col_intensity is not None:
            iv = (
                _parse_float_token(row[col_intensity])
                if col_intensity < len(row)
                else None
            )
            inten_list.append(iv if iv is not None else 0.0)
        if col_region is not None:
            reg_list.append(row[col_region] if col_region < len(row) else "")

    pts_arr = (
        np.asarray(pts_list, dtype=np.float32).reshape(-1, 3)
        if pts_list
        else np.zeros((0, 3), dtype=np.float32)
    )
    cols_arr = (
        normalize_rgb_uint8(np.asarray(cols_list, dtype=np.float32))
        if has_rgb and cols_list
        else None
    )
    inten_arr = (
        np.asarray(inten_list, dtype=np.float32)
        if col_intensity is not None and inten_list
        else None
    )
    regions_out = reg_list if col_region is not None else None

    if max_points is not None:
        return downsample_point_cloud(
            pts_arr,
            max_points=max_points,
            colors=cols_arr,
            intensity=inten_arr,
            regions=regions_out,
        )
    return PointCloudData(
        points=pts_arr,
        colors=cols_arr,
        intensity=inten_arr,
        regions=regions_out,
    )


__all__ = [
    "PointCloudData",
    "TriangleMeshData",
    "compute_point_cloud_stats",
    "compute_triangle_normals",
    "downsample_point_cloud",
    "filter_finite_points",
    "normalize_rgb_uint8",
    "read_delimited_point_cloud",
    "read_ply",
    "read_stl_mesh",
    "write_binary_stl",
    "write_ply_mesh",
    "write_ply_point_cloud",
    "write_point_cloud_csv",
]
