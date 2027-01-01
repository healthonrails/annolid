"""TIFF volume and atlas overlay payload generation mixin for ThreeJsManager."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

from annolid.gui.widgets.threejs_zarr_payloads import ThreeJsZarrPayloadMixin
from annolid.utils.logger import logger

__all__ = ["ThreeJsTiffPayloadMixin"]


class ThreeJsTiffPayloadMixin:
    """Mixin providing TIFF volume, atlas overlay, and ontology color payload builders."""

    _TIFF_TARGET_SAMPLED_VOXELS = 1_000_000
    _ZARR_MAX_POINTS = 120_000

    @classmethod
    def _atlas_asset_roots_for_tiff(cls, path: Path) -> dict[str, Path]:
        mesh_dir = cls._atlas_mesh_dir_for_source(path.parent)
        if mesh_dir.exists() and mesh_dir.is_dir():
            return {"atlas_meshes": mesh_dir}
        return {}

    @staticmethod
    def _atlas_mesh_dir_for_source(source_dir: Path) -> Path:
        smooth_mesh_dir = source_dir / "meshes_cropped_smooth"
        if smooth_mesh_dir.exists() and smooth_mesh_dir.is_dir():
            return smooth_mesh_dir
        return source_dir / "meshes"

    @classmethod
    def _candidate_atlas_catalog_paths(cls, source_dir: Path) -> list[Path]:
        candidates: list[Path] = []
        for name in (
            "structures.json",
            "structures.csv",
            "metadata.json",
            "atlas_metadata.json",
        ):
            path = source_dir / name
            if path.exists() and path.is_file():
                candidates.append(path)
        mesh_dir = cls._atlas_mesh_dir_for_source(source_dir)
        if mesh_dir.exists() and mesh_dir.is_dir():
            candidates.append(mesh_dir)
        return candidates

    @staticmethod
    def _resolve_tiff_overlay_paths(path: Path) -> dict[str, Path] | None:
        """Detect atlas-style reference/annotation TIFF siblings."""
        suffix = path.suffix.lower()
        if suffix not in {".tif", ".tiff"}:
            return None
        base = path.parent
        stem = path.stem.lower()
        selected_name = path.name.lower()

        def _first_existing(names: list[str]) -> Path | None:
            for name in names:
                candidate = base / name
                if candidate.exists() and candidate.is_file():
                    return candidate
            return None

        def _first_changed_existing(names: list[str]) -> Path | None:
            for name in names:
                if name == path.name:
                    continue
                candidate = base / name
                if candidate.exists() and candidate.is_file():
                    return candidate
            return None

        generic_reference = _first_existing(["reference.tif", "reference.tiff"])
        generic_annotation = _first_existing(["annotation.tif", "annotation.tiff"])
        reference: Path | None = None
        annotation: Path | None = None
        if selected_name in {"reference.tif", "reference.tiff"}:
            reference = path
            annotation = generic_annotation
        elif selected_name in {"annotation.tif", "annotation.tiff"}:
            reference = generic_reference
            annotation = path
        if reference is None or annotation is None:
            if "reference" in stem or "_image" in stem:
                annotation = annotation or _first_changed_existing(
                    [
                        path.name.replace("reference", "annotation"),
                        path.name.replace("Reference", "Annotation"),
                        path.name.replace("_image", "_annotation"),
                        path.name.replace("_reference", "_annotation"),
                    ]
                )
                reference = reference or path
            elif any(k in stem for k in ("annotation", "label", "atlas")):
                reference = reference or _first_changed_existing(
                    [
                        path.name.replace("annotation", "reference"),
                        path.name.replace("Annotation", "Reference"),
                        path.name.replace("_labels", "_reference"),
                        path.name.replace("_label", "_reference"),
                        path.name.replace("_atlas", "_reference"),
                    ]
                )
                annotation = annotation or path
        if reference is None or annotation is None:
            return None
        try:
            if reference.resolve() == annotation.resolve():
                return None
        except Exception:
            return None
        metadata = _first_existing(["metadata.json", "atlas_metadata.json"])
        result: dict[str, Path] = {
            "reference": reference,
            "annotation": annotation,
        }
        if metadata is not None:
            result["metadata"] = metadata
        return result

    def _build_tiff_overlay_simulation_payload(
        self,
        *,
        reference_path: Path,
        annotation_path: Path,
        metadata_path: Path | None = None,
    ) -> dict[str, Any]:
        reference_payload = self._build_tiff_simulation_payload(reference_path)
        annotation_payload = self._build_tiff_simulation_payload(annotation_path)
        atlas_metadata: dict[str, Any] = {}
        if metadata_path is not None:
            try:
                parsed = json.loads(metadata_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    atlas_metadata = parsed
            except Exception as exc:
                logger.warning(
                    "Unable to read atlas overlay metadata %s: %s", metadata_path, exc
                )
        atlas_resolution_zyx = self._normalize_atlas_resolution_zyx(atlas_metadata)
        self._apply_tiff_payload_world_spacing(
            reference_payload,
            atlas_resolution_zyx,
            source=str(metadata_path or reference_path),
        )
        self._apply_tiff_payload_world_spacing(
            annotation_payload,
            atlas_resolution_zyx,
            source=str(metadata_path or annotation_path),
        )
        reference_metadata = dict(reference_payload.get("metadata") or {})
        annotation_metadata = dict(annotation_payload.get("metadata") or {})

        reference_shape = reference_metadata.get("volume_grid_shape")
        annotation_shape = annotation_metadata.get("volume_grid_shape")
        if reference_shape != annotation_shape:
            raise RuntimeError(
                "Reference and annotation TIFF volumes must have the same sampled "
                f"shape for overlay rendering: reference={reference_shape}, "
                f"annotation={annotation_shape}"
            )
        orientation = self._normalize_atlas_orientation(atlas_metadata)
        atlas_crop_bbox_zyx = self._normalize_atlas_crop_bbox_zyx(atlas_metadata)
        reference_metadata["volume_render_defaults"] = (
            self._build_napari_reference_volume_render_defaults()
        )

        layer_defaults = dict(annotation_metadata.get("volume_render_defaults") or {})
        # Keep atlas overlays on the same 3D texture path as the reference volume.
        # Mixing reference raymarching with annotation slab planes makes aligned
        # data look flipped because the slab canvas path has different UV origin
        # semantics.
        layer_defaults["render_style"] = "raymarch"
        layer_defaults["opacity"] = max(
            0.64, min(0.82, float(layer_defaults.get("opacity", 0.68)))
        )
        layer_defaults["density"] = max(
            0.9, min(1.0, float(layer_defaults.get("density", 1.0)))
        )
        layer_defaults["saturation"] = max(
            1.18, min(1.6, float(layer_defaults.get("saturation", 1.28)))
        )
        layer_defaults["raymarch_steps"] = max(
            300, min(520, int(float(layer_defaults.get("raymarch_steps", 360))))
        )
        layer_defaults["raymarch_step_scale"] = float(
            layer_defaults.get("raymarch_step_scale", 0.78)
        )
        layer_defaults["raymarch_jitter"] = float(
            layer_defaults.get("raymarch_jitter", 0.08)
        )
        layer_defaults["gradient_opacity"] = True
        layer_defaults["gradient_opacity_factor"] = float(
            layer_defaults.get("gradient_opacity_factor", 3.4)
        )
        layer_defaults["use_shading"] = True
        layer_defaults["ambient_strength"] = float(
            layer_defaults.get("ambient_strength", 0.52)
        )
        layer_defaults["diffuse_strength"] = float(
            layer_defaults.get("diffuse_strength", 0.96)
        )
        layer_defaults["specular_strength"] = float(
            layer_defaults.get("specular_strength", 0.18)
        )
        layer_defaults["specular_power"] = float(
            layer_defaults.get("specular_power", 22.0)
        )
        layer_defaults["light_direction"] = layer_defaults.get(
            "light_direction", [-0.28, 0.42, 0.86]
        )
        layer_defaults["blend_mode"] = "normal"
        annotation_metadata["volume_render_defaults"] = layer_defaults
        annotation_metadata["layer_id"] = "annotation"
        annotation_metadata["layer_role"] = "annotation"
        annotation_metadata["layer_name"] = annotation_path.stem
        annotation_metadata["volume_orientation"] = orientation
        annotation_metadata["volume_orientation_source"] = str(
            metadata_path or annotation_path
        )
        if atlas_crop_bbox_zyx is not None:
            annotation_metadata["atlas_crop_bbox_zyx"] = atlas_crop_bbox_zyx
            annotation_metadata["atlas_resolution_zyx_um"] = atlas_resolution_zyx
            annotation_metadata["atlas_mesh_coordinate_space"] = "atlas_zyx_um"

        reference_metadata["volume_overlay"] = True
        reference_metadata["atlas_overlay_metadata"] = atlas_metadata
        reference_metadata["volume_layers"] = [annotation_metadata]
        reference_metadata["volume_layer_count"] = 2
        reference_metadata["layer_id"] = "reference"
        reference_metadata["layer_role"] = "reference"
        reference_metadata["layer_name"] = reference_path.stem
        reference_metadata["volume_orientation"] = orientation
        reference_metadata["volume_orientation_source"] = str(
            metadata_path or reference_path
        )
        if atlas_crop_bbox_zyx is not None:
            reference_metadata["atlas_crop_bbox_zyx"] = atlas_crop_bbox_zyx
            reference_metadata["atlas_resolution_zyx_um"] = atlas_resolution_zyx
            reference_metadata["atlas_mesh_coordinate_space"] = "atlas_zyx_um"
        reference_metadata["overlay_validation"] = {
            "reference_shape_zyx": reference_metadata.get("shape"),
            "annotation_shape_zyx": annotation_metadata.get("shape"),
            "reference_grid_shape_zyx": reference_shape,
            "annotation_grid_shape_zyx": annotation_shape,
            "orientation": orientation,
        }
        atlas_catalog = self._load_atlas_region_catalog(
            source_dir=reference_path.parent,
            annotation_metadata=annotation_metadata,
            atlas_metadata=atlas_metadata,
        )
        if atlas_catalog:
            annotation_metadata["atlas_region_layers"] = atlas_catalog
            annotation_metadata["atlas_mesh_alias"] = "atlas_meshes"
            reference_metadata["atlas_region_layers"] = atlas_catalog
            reference_metadata["atlas_region_count"] = int(len(atlas_catalog))
            reference_metadata["atlas_mesh_alias"] = "atlas_meshes"
        reference_payload["metadata"] = reference_metadata
        reference_payload["adapter"] = "tiff-volume"
        return reference_payload

    @staticmethod
    def _normalize_atlas_crop_bbox_zyx(
        atlas_metadata: dict[str, Any],
    ) -> list[int] | None:
        raw = atlas_metadata.get("crop_bbox_zyx")
        if not isinstance(raw, (list, tuple)) or len(raw) != 6:
            return None
        try:
            values = [int(v) for v in raw]
        except Exception:
            return None
        candidates = [
            # Pairwise bounds: [z0, z1, y0, y1, x0, x1].
            [values[0], values[1], values[2], values[3], values[4], values[5]],
            # Min corner followed by max corner: [z0, y0, x0, z1, y1, x1].
            [values[0], values[3], values[1], values[4], values[2], values[5]],
        ]
        for candidate in candidates:
            z0, z1, y0, y1, x0, x1 = candidate
            if z1 > z0 and y1 > y0 and x1 > x0:
                return candidate
        return None

    @staticmethod
    def _normalize_atlas_resolution_zyx(
        atlas_metadata: dict[str, Any],
    ) -> list[float]:
        raw = atlas_metadata.get("resolution_um")
        if not isinstance(raw, (list, tuple)) or len(raw) < 3:
            return [1.0, 1.0, 1.0]
        try:
            values = [max(1e-6, float(v)) for v in raw[:3]]
        except Exception:
            return [1.0, 1.0, 1.0]
        return values

    @staticmethod
    def _apply_tiff_payload_world_spacing(
        payload: dict[str, Any],
        spacing_zyx: list[float],
        *,
        source: str,
    ) -> None:
        """Update TIFF payload world coordinates from atlas metadata spacing."""
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            return
        shape = metadata.get("volume_grid_shape")
        if not isinstance(shape, list) or len(shape) != 3:
            return
        try:
            z_len, y_len, x_len = [max(1, int(v)) for v in shape]
            z_spacing, y_spacing, x_spacing = [max(1e-6, float(v)) for v in spacing_zyx]
            stride = max(1, int(metadata.get("downsample_stride", 1)))
        except Exception:
            return

        old_spacing_raw = metadata.get("voxel_spacing_zyx")
        try:
            old_z_spacing, old_y_spacing, old_x_spacing = [
                max(1e-6, float(v)) for v in old_spacing_raw
            ]
        except Exception:
            old_z_spacing = old_y_spacing = old_x_spacing = 1.0

        old_z_scale = stride * old_z_spacing
        old_y_scale = stride * old_y_spacing
        old_x_scale = stride * old_x_spacing
        z_scale = stride * z_spacing
        y_scale = stride * y_spacing
        x_scale = stride * x_spacing

        metadata["voxel_spacing_zyx"] = [z_spacing, y_spacing, x_spacing]
        metadata["voxel_spacing_xyz"] = [x_spacing, y_spacing, z_spacing]
        metadata["volume_spacing_source"] = source
        metadata["section_step_world"] = float(z_scale)
        metadata["volume_bounds"] = {
            "x": [0.0, float(max(0, x_len - 1) * x_scale)],
            "y": [float(-max(0, y_len - 1) * y_scale), 0.0],
            "z": [float(-max(0, z_len - 1) * z_scale), 0.0],
        }

        for frame in payload.get("frames", []) or []:
            if not isinstance(frame, dict):
                continue
            for point in frame.get("points", []) or []:
                if not isinstance(point, dict):
                    continue
                try:
                    point["x"] = float(point.get("x", 0.0)) / old_x_scale * x_scale
                    point["y"] = float(point.get("y", 0.0)) / old_y_scale * y_scale
                    point["z"] = float(point.get("z", 0.0)) / old_z_scale * z_scale
                except Exception:
                    continue

    @staticmethod
    def _build_napari_reference_volume_render_defaults() -> dict[str, Any]:
        return {
            "preset": "napari_reference",
            "render_style": "raymarch",
            "intensity": 2.15,
            "contrast": 1.08,
            "gamma": 0.68,
            "opacity": 0.82,
            "size": 0.028,
            "threshold": 0.003,
            "density": 0.84,
            "saturation": 0.0,
            "tf_low": 0.0,
            "tf_mid": 0.56,
            "tf_high": 1.0,
            "clip_axis": "none",
            "clip_center": 0.5,
            "clip_thickness": 1.0,
            "clip_invert": False,
            "palette": "grayscale",
            "blend_mode": "normal",
            "point_texture": "section",
            "background_theme": "dark",
            "section_emphasis": "neutral",
            "raymarch_steps": 400,
            "raymarch_step_scale": 0.85,
            "raymarch_jitter": 0.15,
            "gradient_opacity": True,
            "gradient_opacity_factor": 1.8,
            "use_shading": True,
            "ambient_strength": 0.78,
            "diffuse_strength": 0.72,
            "specular_strength": 0.1,
            "specular_power": 16.0,
            "light_direction": [0.2, 0.35, 0.92],
        }

    @classmethod
    def _load_atlas_region_catalog(
        cls,
        *,
        source_dir: Path,
        annotation_metadata: dict[str, Any],
        atlas_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        structures = cls._load_atlas_structures(
            source_dir,
            atlas_metadata=atlas_metadata,
        )
        if not structures:
            return []
        mesh_dir = cls._atlas_mesh_dir_for_source(source_dir)
        label_ids = annotation_metadata.get("volume_label_id_lut")
        wanted_ids = (
            {
                int(v)
                for v in label_ids
                if isinstance(v, (int, float)) or str(v).strip().isdigit()
            }
            if isinstance(label_ids, list)
            else set()
        )
        rows: list[dict[str, Any]] = []
        for region_id in sorted(structures):
            if wanted_ids and region_id not in wanted_ids:
                continue
            structure = structures[region_id]
            mesh_path = mesh_dir / f"{region_id}.obj"
            color: list[int] | None = None
            rgba = cls._extract_label_color_from_record(structure)
            if rgba is not None:
                color = [int(rgba[0]), int(rgba[1]), int(rgba[2])]
            row: dict[str, Any] = {
                "id": int(region_id),
                "name": str(structure.get("name") or f"Region {region_id}"),
                "acronym": str(structure.get("acronym") or region_id),
                "structure_id_path": structure.get("structure_id_path") or [],
                "parent_structure_id": structure.get("parent_structure_id"),
                "has_mesh": bool(mesh_path.exists() and mesh_path.is_file()),
            }
            if color is not None:
                row["color"] = color
            if row["has_mesh"]:
                row["mesh_path"] = f"atlas_meshes/{mesh_path.name}"
                try:
                    row["mesh_size_bytes"] = int(mesh_path.stat().st_size)
                except (OSError, ValueError, TypeError):
                    logger.debug(
                        "Failed reading atlas mesh size for %s",
                        mesh_path,
                        exc_info=True,
                    )
            rows.append(row)
        return rows

    @classmethod
    def _load_atlas_structures(
        cls,
        source_dir: Path,
        *,
        atlas_metadata: dict[str, Any] | None = None,
    ) -> dict[int, dict[str, Any]]:
        structures: dict[int, dict[str, Any]] = {}
        for structure_dir in cls._candidate_atlas_structure_dirs(
            source_dir,
            atlas_metadata=atlas_metadata,
        ):
            json_path = structure_dir / "structures.json"
            csv_path = structure_dir / "structures.csv"
            cls._read_atlas_structure_files(
                json_path=json_path,
                csv_path=csv_path,
                structures=structures,
            )
        return structures

    @staticmethod
    def _candidate_atlas_structure_dirs(
        source_dir: Path,
        *,
        atlas_metadata: dict[str, Any] | None = None,
    ) -> list[Path]:
        candidates: list[Path] = [source_dir]
        names: list[str] = []
        metadata = atlas_metadata or {}
        for key in ("source_atlas", "atlas_name", "name"):
            value = str(metadata.get(key, "") or "").strip()
            if value and value not in names:
                names.append(value)
        search_roots = [
            source_dir,
            source_dir.parent,
            Path.home() / ".brainglobe",
        ]
        for name in names:
            for root in search_roots:
                if not root.exists() or not root.is_dir():
                    continue
                direct = root / name
                if direct.exists() and direct.is_dir():
                    candidates.append(direct)
                try:
                    candidates.extend(
                        sorted(
                            (p for p in root.glob(f"{name}_v*") if p.is_dir()),
                            key=lambda p: p.name,
                            reverse=True,
                        )
                    )
                except Exception as exc:
                    logger.debug("Failed scanning atlas cache root %s: %s", root, exc)
                    continue
        unique: list[Path] = []
        seen: set[str] = set()
        for candidate in candidates:
            try:
                resolved = str(candidate.resolve())
            except Exception:
                resolved = str(candidate)
            if resolved in seen:
                continue
            seen.add(resolved)
            unique.append(candidate)
        return unique

    @classmethod
    def _read_atlas_structure_files(
        cls,
        *,
        json_path: Path,
        csv_path: Path,
        structures: dict[int, dict[str, Any]],
    ) -> None:
        if json_path.exists() and json_path.is_file():
            try:
                parsed = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Unable to read atlas structures %s: %s", json_path, exc)
                parsed = None
            if isinstance(parsed, list):
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    region_id = cls._extract_label_id_from_record(item)
                    if region_id is None:
                        continue
                    structures.setdefault(int(region_id), dict(item))
        if csv_path.exists() and csv_path.is_file():
            try:
                with csv_path.open(newline="", encoding="utf-8-sig") as handle:
                    reader = csv.DictReader(handle)
                    for item in reader:
                        if not isinstance(item, dict):
                            continue
                        region_id = cls._extract_label_id_from_record(item)
                        if region_id is None:
                            continue
                        existing = structures.setdefault(int(region_id), {})
                        for key, value in item.items():
                            if value not in (None, ""):
                                existing.setdefault(str(key), value)
            except Exception as exc:
                logger.warning("Unable to read atlas structures %s: %s", csv_path, exc)

    @staticmethod
    def _normalize_atlas_orientation(metadata: dict[str, Any]) -> str:
        value = str(metadata.get("orientation", "") or "").strip().lower()
        if len(value) == 3 and all(ch in "lrasip" for ch in value):
            return value
        return "zyx"

    def _build_tiff_simulation_payload(self, path: Path) -> dict[str, Any]:
        try:
            import numpy as np
        except Exception as exc:
            raise RuntimeError("TIFF volume support requires `numpy` package.") from exc

        volume, spacing_zyx = self._read_tiff_volume(path)
        if volume.ndim != 3:
            raise RuntimeError(
                f"Unsupported TIFF dimensionality for 3D viewer: ndim={int(volume.ndim)}"
            )
        if volume.size <= 0:
            raise RuntimeError(f"TIFF volume is empty: {path}")

        z_len_full, y_len_full, x_len_full = [int(v) for v in volume.shape]
        spatial_voxels = float(
            np.prod(np.asarray([z_len_full, y_len_full, x_len_full], dtype=np.float64))
        )
        stride = max(
            1,
            int(
                math.ceil(
                    (spatial_voxels / float(self._TIFF_TARGET_SAMPLED_VOXELS))
                    ** (1.0 / 3.0)
                )
            ),
        )
        sampled = volume[::stride, ::stride, ::stride]
        if sampled.size <= 0:
            sampled = volume
            stride = 1

        sampled = np.asarray(sampled)
        finite = sampled[np.isfinite(sampled)]
        if finite.size <= 0:
            raise RuntimeError(f"TIFF volume has no finite values: {path}")
        (
            is_label_volume,
            label_indices,
            label_id_lut,
            label_id_total,
            label_id_truncated,
        ) = self._prepare_tiff_label_volume(sampled=sampled, source_path=path)
        threshold = 0.0
        intensity_inverted = False
        label_indices_i32: Any | None = None
        if is_label_volume:
            dense_volume = label_indices
            label_indices_i32 = np.asarray(dense_volume, dtype=np.int32)
            mask = label_indices_i32 > 0
            coords = np.argwhere(mask)
            values = np.ones(coords.shape[0], dtype=np.float32)
            if coords.shape[0] > int(self._ZARR_MAX_POINTS):
                step = max(
                    1, int(math.ceil(coords.shape[0] / float(self._ZARR_MAX_POINTS)))
                )
                coords = coords[::step]
                if coords.shape[0] > int(self._ZARR_MAX_POINTS):
                    coords = coords[: int(self._ZARR_MAX_POINTS)]
                values = np.ones(coords.shape[0], dtype=np.float32)
            histogram = self._build_zarr_histogram(
                dense_volume.astype(np.float32) / 255.0
            )
            render_defaults = self._build_label_volume_render_defaults()
            render_defaults["label_color_seed"] = int(
                self._stable_label_color_seed(path)
            )
            render_profile = "label_ids"
        else:
            sampled_f32 = sampled.astype(np.float32, copy=False)
            lo = float(np.min(finite))
            hi = float(np.max(finite))
            scale = hi - lo
            if scale <= 1e-8:
                normalized = np.ones_like(sampled_f32, dtype=np.float32)
            else:
                normalized = (sampled_f32 - lo) / scale

            intensity_inverted = self._should_invert_zarr_signal(normalized)
            if intensity_inverted:
                normalized = 1.0 - normalized
            dense_volume = np.clip(np.round(normalized * 255.0), 0, 255).astype(
                np.uint8
            )

            threshold_quantile = 0.70 if intensity_inverted else 0.92
            threshold_floor = 0.10 if intensity_inverted else 0.18
            threshold = max(
                threshold_floor,
                float(
                    np.quantile(normalized[np.isfinite(normalized)], threshold_quantile)
                ),
            )
            mask = np.isfinite(normalized) & (normalized >= threshold)
            if int(mask.sum()) < 2000:
                threshold = max(
                    0.05 if intensity_inverted else 0.45,
                    float(
                        np.quantile(
                            normalized[np.isfinite(normalized)],
                            0.52 if intensity_inverted else 0.80,
                        )
                    ),
                )
                mask = np.isfinite(normalized) & (normalized >= threshold)
            if int(mask.sum()) <= 0:
                mask = np.isfinite(normalized)

            coords = np.argwhere(mask)
            values = normalized[mask]
            max_points = int(self._ZARR_MAX_POINTS)
            if coords.shape[0] > max_points:
                keep = np.argpartition(values, -max_points)[-max_points:]
                coords = coords[keep]
                values = values[keep]
            histogram = self._build_zarr_histogram(values)
            render_defaults = self._build_zarr_render_defaults(
                values=values,
                stride=int(stride),
                source_path=path,
                intensity_inverted=bool(intensity_inverted),
            )
            if str(render_defaults.get("render_style", "")).lower() in {
                "points",
                "hybrid",
            }:
                render_defaults["render_style"] = "raymarch"
            render_profile = self._classify_zarr_render_profile(
                source_path=path,
                intensity_inverted=bool(intensity_inverted),
            )
        z_len, y_len, x_len = [int(v) for v in dense_volume.shape]
        z_scale = float(max(1, int(stride)) * float(spacing_zyx[0]))
        y_scale = float(max(1, int(stride)) * float(spacing_zyx[1]))
        x_scale = float(max(1, int(stride)) * float(spacing_zyx[2]))
        render_defaults.setdefault(
            "section_emphasis", "auto" if render_profile != "cinematic" else "neutral"
        )
        if is_label_volume:
            render_defaults["section_emphasis"] = "neutral"
        interleaved_detected = "interleaved" in str(path.stem or "").lower()

        points: list[dict[str, Any]]
        if coords.shape[0] > 0:
            xs = (
                np.minimum(coords[:, 2], x_len - 1).astype(np.float64) * x_scale
            ).tolist()
            ys = (
                -np.minimum(coords[:, 1], y_len - 1).astype(np.float64) * y_scale
            ).tolist()
            zs = (
                -np.minimum(coords[:, 0], z_len - 1).astype(np.float64) * z_scale
            ).tolist()
            confs = values.tolist()
            if is_label_volume and label_indices_i32 is not None:
                label_idxs = label_indices_i32[
                    coords[:, 0], coords[:, 1], coords[:, 2]
                ].tolist()
                lut_len = len(label_id_lut)
                points = [
                    {
                        "label": f"v{idx}",
                        "x": x,
                        "y": y,
                        "z": z,
                        "confidence": conf,
                        "label_index": lidx,
                        "label_id": int(label_id_lut[lidx - 1])
                        if 0 < lidx <= lut_len
                        else lidx,
                    }
                    for idx, (x, y, z, conf, lidx) in enumerate(
                        zip(xs, ys, zs, confs, label_idxs)
                    )
                ]
            else:
                points = [
                    {
                        "label": f"v{idx}",
                        "x": x,
                        "y": y,
                        "z": z,
                        "confidence": conf,
                    }
                    for idx, (x, y, z, conf) in enumerate(zip(xs, ys, zs, confs))
                ]
        else:
            points = []

        payload: dict[str, Any] = {
            "kind": "annolid-simulation-v1",
            "adapter": "tiff-volume",
            "metadata": {
                "source_path": str(path),
                "shape": [int(v) for v in volume.shape],
                "source_dataset_path": "",
                "axes": ["z", "y", "x"],
                "downsample_stride": int(stride),
                "threshold": float(threshold),
                "channel_index": 0,
                "render_mode": "label_ids" if is_label_volume else "gaussian_splatting",
                "render_profile": render_profile,
                "interleaved_detected": bool(interleaved_detected),
                "section_axis": "z",
                "section_step_world": float(z_scale),
                "voxel_spacing_zyx": [float(v) for v in spacing_zyx],
                "voxel_spacing_xyz": [
                    float(spacing_zyx[2]),
                    float(spacing_zyx[1]),
                    float(spacing_zyx[0]),
                ],
                "signal_polarity": "dark_on_light"
                if intensity_inverted
                else "light_on_dark",
                "intensity_inverted": bool(intensity_inverted),
                "splat_size": float(render_defaults["size"]),
                "splat_opacity": float(render_defaults["opacity"]),
                "point_count": int(len(points)),
                "label_volume": bool(is_label_volume),
                "label_mode": "categorical_ids" if is_label_volume else "continuous",
                "label_id_count": int(label_id_total) if is_label_volume else 0,
                "label_id_lut_count": int(len(label_id_lut)) if is_label_volume else 0,
                "label_id_lut_truncated": bool(label_id_truncated)
                if is_label_volume
                else False,
                "volume_label_id_lut": [int(v) for v in label_id_lut]
                if is_label_volume
                else [],
                "volume_label_color_seed": int(self._stable_label_color_seed(path))
                if is_label_volume
                else 1337,
                "volume_label_colors": self._load_label_color_overrides(
                    source_path=path,
                    label_ids=label_id_lut,
                )
                if is_label_volume
                else {},
                "confidence_range": [
                    float(np.min(values)) if values.size > 0 else 0.0,
                    float(np.max(values)) if values.size > 0 else 1.0,
                ],
                "volume_grid_shape": [int(v) for v in dense_volume.shape],
                "volume_grid_base64": self._encode_zarr_volume_grid(dense_volume),
                "volume_histogram": histogram,
                "volume_bounds": {
                    "x": [0.0, float(max(0, x_len - 1) * x_scale)],
                    "y": [float(-max(0, y_len - 1) * y_scale), 0.0],
                    "z": [float(-max(0, z_len - 1) * z_scale), 0.0],
                },
                "volume_render_defaults": render_defaults,
            },
            "edges": [],
            "display": {
                "show_points": True,
                "show_labels": False,
                "show_edges": False,
                "show_trails": False,
            },
            "playback": {
                "autoplay": False,
                "loop": False,
                "interval_ms": 200,
            },
            "frames": [
                {
                    "frame_index": 0,
                    "points": points,
                }
            ],
        }
        return payload

    @classmethod
    def _read_tiff_volume(cls, path: Path) -> tuple[Any, list[float]]:
        try:
            import numpy as np
            import tifffile
        except Exception as exc:
            raise RuntimeError(
                "TIFF volume support requires `tifffile` and `numpy` packages."
            ) from exc

        with tifffile.TiffFile(str(path)) as tif:
            volume = np.asarray(tif.asarray())
            spacing_zyx = cls._resolve_tiff_spacing_zyx(
                tif=tif,
                source_path=path,
            )

        volume = np.squeeze(volume)
        if volume.ndim == 2:
            volume = volume[np.newaxis, :, :]
        elif volume.ndim >= 4:
            # Collapse likely color channels, then select the first sample on extra axes.
            if int(volume.shape[-1]) <= 4:
                volume = np.mean(volume, axis=-1)
            while volume.ndim > 3:
                volume = volume[0]
        if volume.ndim != 3:
            raise RuntimeError(
                f"Unsupported TIFF shape for volume rendering: {tuple(int(v) for v in volume.shape)}"
            )
        return np.asarray(volume), spacing_zyx

    @classmethod
    def _build_label_volume_render_defaults(cls) -> dict[str, Any]:
        with_defaults = getattr(
            cls,
            "_with_volume_renderer_defaults",
            ThreeJsZarrPayloadMixin._with_volume_renderer_defaults,
        )
        defaults = with_defaults(
            {
                "preset": "label_ids",
                "intensity": 1.0,
                "contrast": 1.0,
                "gamma": 1.0,
                "opacity": 0.72,
                "size": 0.032,
                "threshold": 0.0,
                "density": 1.0,
                "saturation": 1.28,
                "tf_low": 0.0,
                "tf_mid": 0.5,
                "tf_high": 1.0,
                "clip_axis": "none",
                "clip_center": 0.5,
                "clip_thickness": 1.0,
                "clip_invert": False,
                "palette": "allen_labels",
                "blend_mode": "normal",
                "point_texture": "section",
                "background_theme": "dark",
            },
            profile="cinematic",
        )
        defaults["render_style"] = "raymarch"
        defaults["gradient_opacity"] = True
        defaults["gradient_opacity_factor"] = 3.4
        defaults["use_shading"] = True
        defaults["raymarch_steps"] = 360
        defaults["raymarch_step_scale"] = 0.78
        defaults["raymarch_jitter"] = 0.08
        defaults["ambient_strength"] = 0.52
        defaults["diffuse_strength"] = 0.96
        defaults["specular_strength"] = 0.18
        defaults["specular_power"] = 22.0
        defaults["light_direction"] = [-0.28, 0.42, 0.86]
        defaults["section_emphasis"] = "neutral"
        return defaults

    @staticmethod
    def _stable_label_color_seed(source_path: Path) -> int:
        stem = str(source_path.stem or source_path.name or "")
        seed = 1337
        for ch in stem:
            seed = ((seed * 33) ^ ord(ch)) & 0xFFFFFFFF
        return int(seed % 100000)

    @staticmethod
    def _normalize_mapping_header(value: str) -> str:
        return str(value or "").strip().lower().replace(" ", "_").replace("-", "_")

    @staticmethod
    def _parse_rgb_triplet(value: str) -> list[int] | None:
        text = str(value or "").strip()
        if not text:
            return None
        text = re.sub(r"[\[\](){}]", " ", text)
        parts = [p for p in re.split(r"[\s,;|]+", text) if p]
        if len(parts) < 3:
            return None
        try:
            rgb = [int(float(parts[i])) for i in range(3)]
        except Exception:
            return None
        if not all(0 <= ch <= 255 for ch in rgb):
            return None
        return [rgb[0], rgb[1], rgb[2], 255]

    @staticmethod
    def _parse_hex_color(value: str) -> list[int] | None:
        text = str(value or "").strip()
        if not text:
            return None
        if text.lower().startswith("0x"):
            text = text[2:]
        if text.startswith("#"):
            text = text[1:]
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) != 6:
            return None
        try:
            r = int(text[0:2], 16)
            g = int(text[2:4], 16)
            b = int(text[4:6], 16)
        except Exception:
            return None
        return [r, g, b, 255]

    @staticmethod
    def _candidate_ontology_color_tables(source_path: Path) -> list[Path]:
        base = source_path.parent
        stem = source_path.stem
        stem_root = re.sub(
            r"(?i)(_labels?|_annotation|_annot|_seg(mentation)?|_atlas)$", "", stem
        ).strip("_-")
        names = [
            "structure_tree_safe_2017.csv",
            "structure_tree_safe_2017.json",
            "structure_tree.csv",
            "structure_tree.json",
            "allen_structure_tree.csv",
            "allen_structure_tree.json",
            "ontology.csv",
            "ontology.json",
            "structures.csv",
            "structures.json",
            f"{stem}_structure_tree.csv",
            f"{stem}_structure_tree.json",
            f"{stem}_ontology.csv",
            f"{stem}_ontology.json",
            f"{stem}_structures.csv",
            f"{stem}_structures.json",
        ]
        if stem_root and stem_root != stem:
            names.extend(
                [
                    f"{stem_root}_structure_tree.csv",
                    f"{stem_root}_structure_tree.json",
                    f"{stem_root}_ontology.csv",
                    f"{stem_root}_ontology.json",
                    f"{stem_root}_structures.csv",
                    f"{stem_root}_structures.json",
                ]
            )
        candidates: list[Path] = []
        for name in names:
            p = base / name
            if p.exists() and p.is_file():
                candidates.append(p)
        patterns = (
            "*structure*tree*.csv",
            "*structure*tree*.json",
            "*ontology*.csv",
            "*ontology*.json",
            "*atlas*structure*.csv",
            "*atlas*structure*.json",
            "*atlas*label*.csv",
            "*atlas*label*.json",
            "*label*map*.csv",
            "*label*map*.json",
        )
        for pattern in patterns:
            for p in sorted(base.glob(pattern)):
                if not p.is_file():
                    continue
                if p not in candidates:
                    candidates.append(p)
                if len(candidates) >= 24:
                    return candidates
        return candidates

    @classmethod
    def _extract_label_color_from_record(
        cls, record: dict[str, Any]
    ) -> list[int] | None:
        if not isinstance(record, dict):
            return None
        hex_keys = (
            "color_hex_triplet",
            "hex_triplet",
            "color_hex",
            "hex_color",
            "hex",
            "color",
        )
        rgb_keys = (
            "rgb",
            "rgb_triplet",
            "rgb_color",
            "color_rgb",
        )
        for key in hex_keys:
            if key in record:
                rgba = cls._parse_hex_color(str(record.get(key, "")))
                if rgba is not None:
                    return rgba
        for key in rgb_keys:
            if key in record:
                rgba = cls._parse_rgb_triplet(str(record.get(key, "")))
                if rgba is not None:
                    return rgba
        if all(k in record for k in ("r", "g", "b")):
            rgba = cls._parse_rgb_triplet(
                f"{record.get('r', '')},{record.get('g', '')},{record.get('b', '')}"
            )
            if rgba is not None:
                return rgba
        if all(k in record for k in ("red", "green", "blue")):
            rgba = cls._parse_rgb_triplet(
                f"{record.get('red', '')},{record.get('green', '')},{record.get('blue', '')}"
            )
            if rgba is not None:
                return rgba
        return None

    @staticmethod
    def _extract_label_id_from_record(record: dict[str, Any]) -> int | None:
        if not isinstance(record, dict):
            return None
        for key in (
            "id",
            "structure_id",
            "atlas_id",
            "label_id",
            "region_id",
            "value",
            "index",
        ):
            if key not in record:
                continue
            try:
                return int(float(str(record.get(key, "")).strip()))
            except Exception:
                continue
        return None

    @classmethod
    def _collect_color_records_from_json(cls, value: Any) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if isinstance(value, dict):
            normalized = {
                cls._normalize_mapping_header(str(k)): v for k, v in value.items()
            }
            candidate: dict[str, Any] = {}
            for k, v in normalized.items():
                candidate[k] = v
            if cls._extract_label_id_from_record(candidate) is not None:
                records.append(candidate)
            for child in value.values():
                records.extend(cls._collect_color_records_from_json(child))
            return records
        if isinstance(value, list):
            for item in value:
                records.extend(cls._collect_color_records_from_json(item))
        return records

    @classmethod
    def _load_label_color_overrides_from_json(
        cls, *, json_path: Path, wanted: set[int]
    ) -> dict[str, list[int]]:
        try:
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        discovered: dict[str, list[int]] = {}
        for record in cls._collect_color_records_from_json(parsed):
            if len(discovered) >= len(wanted):
                break
            label_id = cls._extract_label_id_from_record(record)
            if label_id is None or label_id not in wanted:
                continue
            key = str(label_id)
            if key in discovered:
                continue
            rgba = cls._extract_label_color_from_record(record)
            if rgba is None:
                continue
            discovered[key] = rgba
        return discovered

    @classmethod
    def _load_label_color_overrides_from_csv(
        cls, *, csv_path: Path, wanted: set[int]
    ) -> dict[str, list[int]]:
        id_column_candidates = (
            "id",
            "structure_id",
            "atlas_id",
            "label_id",
            "region_id",
            "value",
            "index",
        )
        hex_color_candidates = (
            "color_hex_triplet",
            "hex_triplet",
            "color_hex",
            "hex_color",
            "hex",
            "color",
        )
        rgb_compact_candidates = (
            "rgb",
            "rgb_triplet",
            "rgb_color",
            "color_rgb",
        )
        rgb_r_candidates = ("r", "red")
        rgb_g_candidates = ("g", "green")
        rgb_b_candidates = ("b", "blue")

        def _select_column(
            fieldnames: list[str], candidates: tuple[str, ...]
        ) -> str | None:
            normalized = {
                cls._normalize_mapping_header(name): name for name in fieldnames if name
            }
            for candidate in candidates:
                if candidate in normalized:
                    return normalized[candidate]
            return None

        try:
            raw = csv_path.read_text(encoding="utf-8-sig")
        except Exception:
            return {}
        if not raw.strip():
            return {}
        try:
            dialect = csv.Sniffer().sniff(raw[:4096], delimiters=",\t;")
        except Exception:
            dialect = csv.excel
        reader = csv.DictReader(raw.splitlines(), dialect=dialect)
        fieldnames = list(reader.fieldnames or [])
        id_col = _select_column(fieldnames, id_column_candidates)
        if id_col is None:
            return {}
        hex_col = _select_column(fieldnames, hex_color_candidates)
        rgb_compact_col = _select_column(fieldnames, rgb_compact_candidates)
        r_col = _select_column(fieldnames, rgb_r_candidates)
        g_col = _select_column(fieldnames, rgb_g_candidates)
        b_col = _select_column(fieldnames, rgb_b_candidates)
        if (
            hex_col is None
            and rgb_compact_col is None
            and not (r_col and g_col and b_col)
        ):
            return {}
        discovered: dict[str, list[int]] = {}
        for row in reader:
            try:
                label_id = int(float(str(row.get(id_col, "")).strip()))
            except Exception:
                continue
            if label_id not in wanted:
                continue
            if str(label_id) in discovered:
                continue
            rgba = None
            if hex_col:
                rgba = cls._parse_hex_color(str(row.get(hex_col, "")))
            if rgba is None and rgb_compact_col:
                rgba = cls._parse_rgb_triplet(str(row.get(rgb_compact_col, "")))
            if rgba is None and r_col and g_col and b_col:
                rgba = cls._parse_rgb_triplet(
                    f"{row.get(r_col, '')},{row.get(g_col, '')},{row.get(b_col, '')}"
                )
            if rgba is None:
                continue
            discovered[str(label_id)] = rgba
        return discovered

    @classmethod
    def _load_label_color_overrides(
        cls, *, source_path: Path, label_ids: list[int]
    ) -> dict[str, list[int]]:
        wanted = {int(v) for v in label_ids if int(v) > 0}
        if not wanted:
            return {}
        discovered: dict[str, list[int]] = {}
        for table_path in cls._candidate_ontology_color_tables(source_path):
            if len(discovered) >= len(wanted):
                break
            current: dict[str, list[int]]
            if table_path.suffix.lower() == ".json":
                current = cls._load_label_color_overrides_from_json(
                    json_path=table_path,
                    wanted=wanted,
                )
            else:
                current = cls._load_label_color_overrides_from_csv(
                    csv_path=table_path,
                    wanted=wanted,
                )
            for key, value in current.items():
                if key not in discovered:
                    discovered[key] = value
                if len(discovered) >= len(wanted):
                    break
        return discovered

    @staticmethod
    def _prepare_tiff_label_volume(
        *, sampled: Any, source_path: Path
    ) -> tuple[bool, Any, list[int], int, bool]:
        try:
            import numpy as np
        except Exception:
            return False, sampled, [], 0, False

        finite = sampled[np.isfinite(sampled)]
        if finite.size <= 0:
            return False, sampled, [], 0, False

        integer_dtype = np.issubdtype(sampled.dtype, np.integer)
        if integer_dtype:
            labels_raw = sampled.astype(np.int64, copy=False)
        else:
            rounded = np.rint(finite)
            fractional = np.abs(finite - rounded)
            if float(np.quantile(fractional, 0.995)) > 1e-4:
                return False, sampled, [], 0, False
            labels_raw = np.rint(sampled).astype(np.int64)

        labels_nonzero = labels_raw[labels_raw > 0]
        if labels_nonzero.size <= 0:
            return False, sampled, [], 0, False
        label_ids, label_counts = np.unique(labels_nonzero, return_counts=True)
        if label_ids.size <= 1:
            return False, sampled, [], 0, False

        label_span = max(1, int(label_ids[-1] - label_ids[0] + 1))
        fill_ratio = float(label_ids.size) / float(label_span)
        hint = str(source_path.stem or "").lower()
        hinted = any(k in hint for k in ("label", "annotation", "atlas", "seg", "mask"))
        if not integer_dtype and not hinted:
            return False, sampled, [], 0, False
        # Detect categorical label volumes conservatively.
        # Continuous integer-valued microscopy stacks (e.g. 12/16-bit intensity)
        # can have max values >255 and should not be treated as label IDs.
        unique_count = int(label_ids.size)
        nonzero_count = int(labels_nonzero.size)
        unique_ratio = float(unique_count) / float(max(1, nonzero_count))
        is_sparse_id_space = fill_ratio < 0.45
        is_small_vocab = unique_count <= 2048
        is_low_unique_ratio = unique_ratio <= 0.01

        is_label_volume = bool(
            hinted or (is_sparse_id_space and is_small_vocab and is_low_unique_ratio)
        )
        if not is_label_volume:
            return False, sampled, [], 0, False

        label_ids_total = int(label_ids.size)
        max_lut = 255
        if label_ids.size > max_lut:
            keep = np.argpartition(label_counts, -max_lut)[-max_lut:]
            label_ids = label_ids[keep]
        selected = np.sort(label_ids.astype(np.int64))
        lut = [int(v) for v in selected.tolist()]
        selected_arr = selected
        if selected_arr.size <= 0:
            return False, sampled, [], 0, False

        flat = labels_raw.reshape(-1)
        indices = np.searchsorted(selected_arr, flat)
        valid = (indices >= 0) & (indices < selected_arr.size)
        matched = np.zeros(flat.shape, dtype=bool)
        if np.any(valid):
            matched[valid] = selected_arr[indices[valid]] == flat[valid]
        mapped = np.zeros(flat.shape, dtype=np.uint8)
        if np.any(matched):
            mapped[matched] = (indices[matched] + 1).astype(np.uint8)
        mapped_volume = mapped.reshape(labels_raw.shape)

        return (
            True,
            mapped_volume,
            lut,
            label_ids_total,
            bool(label_ids_total > len(lut)),
        )

    @classmethod
    def _resolve_tiff_spacing_zyx(
        cls,
        *,
        tif: Any,
        source_path: Path | None = None,
    ) -> list[float]:
        spacing_zyx = [1.0, 1.0, 1.0]
        filename_spacing = cls._resolve_tiff_spacing_from_filename(source_path)
        if filename_spacing is not None:
            return filename_spacing
        try:
            page0 = tif.pages[0]
        except Exception:
            return spacing_zyx

        def _resolution_to_spacing(value: Any) -> float | None:
            try:
                num, den = value
                num_f = float(num)
                den_f = float(den)
                if num_f > 0.0:
                    return den_f / num_f
            except Exception:
                return None
            return None

        z_spacing: float | None = None
        try:
            imagej = getattr(tif, "imagej_metadata", None)
            raw_z_spacing = imagej.get("spacing") if isinstance(imagej, dict) else None
            if raw_z_spacing is not None:
                z_spacing = float(raw_z_spacing)
        except (ValueError, TypeError, AttributeError):
            logger.debug("Failed parsing ImageJ z-spacing metadata", exc_info=True)
        if z_spacing is not None:
            spacing_zyx[0] = float(z_spacing)

        # XResolution/YResolution are often inherited from display/print DPI
        # metadata such as 72 DPI. Without an explicit z spacing, using those
        # values as voxel spacing flattens real 3D stacks into thin lines.
        if z_spacing is not None:
            try:
                xres_tag = page0.tags.get("XResolution")
                x_spacing = (
                    _resolution_to_spacing(getattr(xres_tag, "value", None))
                    if xres_tag is not None
                    else None
                )
                if x_spacing is not None:
                    spacing_zyx[2] = float(x_spacing)
            except (ValueError, TypeError, AttributeError, KeyError):
                logger.debug(
                    "Failed parsing TIFF XResolution spacing tag", exc_info=True
                )
            try:
                yres_tag = page0.tags.get("YResolution")
                y_spacing = (
                    _resolution_to_spacing(getattr(yres_tag, "value", None))
                    if yres_tag is not None
                    else None
                )
                if y_spacing is not None:
                    spacing_zyx[1] = float(y_spacing)
            except (ValueError, TypeError, AttributeError, KeyError):
                logger.debug(
                    "Failed parsing TIFF YResolution spacing tag", exc_info=True
                )
        return [max(1e-6, float(v)) for v in spacing_zyx]

    @staticmethod
    def _resolve_tiff_spacing_from_filename(path: Path | None) -> list[float] | None:
        if path is None:
            return None
        name = str(path.name or "")
        patterns = (
            r"(?i)(?:^|[_\-])res(?:olution)?[_\-]?([0-9]+(?:\.[0-9]+)?)\s*(?:u|µ)?m(?:$|[_\-.])",
            r"(?i)(?:^|[_\-])voxel[_\-]?([0-9]+(?:\.[0-9]+)?)\s*(?:u|µ)?m(?:$|[_\-.])",
            r"(?i)(?:^|[_\-])spacing[_\-]?([0-9]+(?:\.[0-9]+)?)\s*(?:u|µ)?m(?:$|[_\-.])",
        )
        for pattern in patterns:
            match = re.search(pattern, name)
            if match is None:
                continue
            try:
                spacing = float(match.group(1))
            except Exception:
                continue
            if spacing > 0.0:
                return [spacing, spacing, spacing]
        return None
