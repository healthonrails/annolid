"""Zarr volume discovery, normalization, and payload generation mixin for ThreeJsManager."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any, Optional

from annolid.utils.logger import logger

__all__ = ["ThreeJsZarrPayloadMixin"]


class ThreeJsZarrPayloadMixin:
    """Mixin providing Zarr volume payload serialization and shared volume helpers."""

    _ZARR_TARGET_SAMPLED_VOXELS = 1_000_000
    _ZARR_MAX_POINTS = 120_000
    _ZARR_MULTISCALE_MAX_VOXELS = 16_000_000

    def _build_zarr_simulation_payload(self, path: Path) -> dict[str, Any]:
        try:
            import numpy as np
            import zarr
        except Exception as exc:
            raise RuntimeError(
                "Zarr support requires `zarr` and `numpy` packages."
            ) from exc

        source = zarr.open(str(path), mode="r")
        candidates = self._resolve_zarr_array_candidates_for_viewer(source)
        failures: list[tuple[str, Exception]] = []
        for array, source_dataset_path, axis_names in candidates:
            try:
                return self._build_zarr_payload_from_array(
                    source=source,
                    source_path=path,
                    array=array,
                    source_dataset_path=source_dataset_path,
                    axis_names=axis_names,
                    np_module=np,
                )
            except Exception as exc:
                failures.append((str(source_dataset_path or ""), exc))
                logger.warning(
                    "Failed to read Zarr dataset '%s' for Three.js viewer: %s",
                    source_dataset_path or "<root>",
                    exc,
                )
        if failures:
            last_dataset, last_exc = failures[-1]
            if len(failures) == 1:
                raise RuntimeError(str(last_exc)) from last_exc
            failed_paths = ", ".join(
                f"'{dataset or '<root>'}'" for dataset, _exc in failures
            )
            raise RuntimeError(
                f"Unable to read any Zarr dataset for 3D viewer; tried {failed_paths}. "
                f"Last error from '{last_dataset or '<root>'}': {last_exc}"
            ) from last_exc
        raise RuntimeError("No readable array found in Zarr store.")

    def _build_zarr_payload_from_array(
        self,
        *,
        source: Any,
        source_path: Path,
        array: Any,
        source_dataset_path: str,
        axis_names: list[str],
        np_module: Any,
    ) -> dict[str, Any]:
        np = np_module
        shape = tuple(int(v) for v in getattr(array, "shape", ()) or ())
        if not shape:
            raise RuntimeError(f"Zarr store has invalid shape metadata: {source_path}")
        if any(int(v) <= 0 for v in shape):
            raise RuntimeError(
                f"Zarr store has non-positive shape dimensions: {source_path}"
            )

        axis_map = self._resolve_zarr_axis_map(shape=shape, axis_names=axis_names)
        spatial_axes = axis_map["spatial_axes"]
        if len(spatial_axes) < 2:
            raise RuntimeError(
                f"Unsupported Zarr axis layout for 3D viewer: shape={shape}, axes={axis_names}"
            )

        spatial_spacing = self._resolve_zarr_spatial_spacing(
            source=source,
            source_dataset_path=source_dataset_path,
            axis_names=axis_names,
            shape=shape,
            spatial_axes=spatial_axes,
        )
        spatial_shape = [int(shape[idx]) for idx in spatial_axes]
        spatial_voxels = float(np.prod(np.asarray(spatial_shape, dtype=np.float64)))
        stride = max(
            1,
            int(
                math.ceil(
                    (spatial_voxels / float(self._ZARR_TARGET_SAMPLED_VOXELS))
                    ** (1.0 / max(1, len(spatial_axes)))
                )
            ),
        )
        channel_axis = axis_map.get("channel_axis")
        channel_index = self._choose_zarr_channel_index(
            array=array,
            shape=shape,
            channel_axis=channel_axis,
            spatial_axes=spatial_axes,
            stride=stride,
        )
        sampled, sampled_shape = self._sample_zarr_spatial_data(
            array=array,
            shape=shape,
            spatial_axes=spatial_axes,
            stride=stride,
            fixed_channel_axis=channel_axis,
            fixed_channel_index=channel_index,
        )
        _ = sampled_shape
        if sampled.ndim == 2:
            sampled = sampled[np.newaxis, :, :]
        if sampled.ndim != 3:
            raise RuntimeError(
                f"Unsupported sampled Zarr dimensionality for 3D viewer: ndim={int(sampled.ndim)}"
            )
        if sampled.size <= 0:
            raise RuntimeError(f"Zarr volume is empty: {source_path}")

        dark_on_light_hint = self._zarr_prefers_dark_on_light(
            source=source,
            array=array,
            source_path=source_path,
        )
        finite_mask = np.isfinite(sampled)
        data_mask = np.array(finite_mask, dtype=bool, copy=True)
        if dark_on_light_hint:
            fill_value = self._zarr_array_fill_value(array)
            if fill_value is not None:
                data_mask &= sampled != float(fill_value)
            if int(data_mask.sum()) <= 0:
                data_mask = np.array(finite_mask, dtype=bool, copy=True)

        finite = sampled[data_mask]
        if finite.size <= 0:
            raise RuntimeError(f"Zarr volume has no finite values: {source_path}")
        lo = float(np.min(finite))
        hi = float(np.max(finite))
        scale = hi - lo
        normalized = np.zeros_like(sampled, dtype=np.float32)
        if scale <= 1e-8:
            normalized[data_mask] = 1.0
        else:
            normalized[data_mask] = (sampled[data_mask] - lo) / scale

        intensity_inverted = bool(
            dark_on_light_hint or self._should_invert_zarr_signal(normalized)
        )
        if intensity_inverted:
            normalized[data_mask] = 1.0 - normalized[data_mask]
        render_profile = self._classify_zarr_render_profile(
            source_path=source_path,
            intensity_inverted=bool(intensity_inverted),
        )
        crop_origin = [0, 0, 0]
        if render_profile in {"nissl_sections", "myelin_sections", "section_stack"}:
            normalized, data_mask, crop_origin = self._crop_zarr_foreground_volume(
                normalized=normalized,
                data_mask=data_mask,
                intensity_inverted=bool(intensity_inverted),
                np_module=np,
            )
        dense_volume = np.clip(np.round(normalized * 255.0), 0, 255).astype(np.uint8)

        threshold_quantile = 0.70 if intensity_inverted else 0.92
        threshold_floor = 0.10 if intensity_inverted else 0.18
        threshold = max(
            threshold_floor,
            float(np.quantile(normalized[data_mask], threshold_quantile)),
        )
        mask = data_mask & (normalized >= threshold)
        if int(mask.sum()) < 2000:
            threshold = max(
                0.05 if intensity_inverted else 0.45,
                float(
                    np.quantile(
                        normalized[data_mask],
                        0.52 if intensity_inverted else 0.80,
                    )
                ),
            )
            mask = data_mask & (normalized >= threshold)
        if int(mask.sum()) <= 0:
            mask = data_mask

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
            source_path=source_path,
            intensity_inverted=bool(intensity_inverted),
        )
        z_len, y_len, x_len = [int(v) for v in dense_volume.shape]
        z_scale = float(max(1, int(stride)) * float(spatial_spacing[0]))
        y_scale = float(max(1, int(stride)) * float(spatial_spacing[1]))
        x_scale = float(max(1, int(stride)) * float(spatial_spacing[2]))
        interleaved_detected = "interleaved" in str(source_path.stem or "").lower()
        points = self._build_volume_points(
            coords=coords,
            values=values,
            z_len=z_len,
            y_len=y_len,
            x_len=x_len,
            z_scale=z_scale,
            y_scale=y_scale,
            x_scale=x_scale,
            np_module=np,
        )

        payload: dict[str, Any] = {
            "kind": "annolid-simulation-v1",
            "adapter": "zarr-volume",
            "metadata": {
                "source_path": str(source_path),
                "shape": [int(v) for v in shape],
                "source_dataset_path": str(source_dataset_path or ""),
                "axes": [str(v) for v in axis_names],
                "downsample_stride": int(stride),
                "threshold": float(threshold),
                "channel_index": int(channel_index) if channel_index is not None else 0,
                "render_mode": "gaussian_splatting",
                "render_profile": render_profile,
                "interleaved_detected": bool(interleaved_detected),
                "section_axis": "z",
                "section_step_world": float(z_scale),
                "voxel_spacing_zyx": [float(v) for v in spatial_spacing],
                "voxel_spacing_xyz": [
                    float(spatial_spacing[2]),
                    float(spatial_spacing[1]),
                    float(spatial_spacing[0]),
                ],
                "signal_polarity": "dark_on_light"
                if intensity_inverted
                else "light_on_dark",
                "intensity_inverted": bool(intensity_inverted),
                "splat_size": float(render_defaults["size"]),
                "splat_opacity": float(render_defaults["opacity"]),
                "point_count": int(len(points)),
                "confidence_range": [
                    float(np.min(values)) if values.size > 0 else 0.0,
                    float(np.max(values)) if values.size > 0 else 1.0,
                ],
                "volume_grid_shape": [int(v) for v in dense_volume.shape],
                "volume_grid_base64": self._encode_zarr_volume_grid(dense_volume),
                "volume_crop_origin_zyx": [int(v) for v in crop_origin],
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
    def _build_zarr_render_defaults(
        cls, *, values: Any, stride: int, source_path: Path, intensity_inverted: bool
    ) -> dict[str, Any]:
        try:
            import numpy as np
        except Exception:
            np = None

        mean_value = 0.78
        peak_value = 1.0
        if np is not None and getattr(values, "size", 0):
            finite = values[np.isfinite(values)]
            if finite.size > 0:
                mean_value = float(np.mean(finite))
                peak_value = float(np.max(finite))

        profile = cls._classify_zarr_render_profile(
            source_path=source_path,
            intensity_inverted=bool(intensity_inverted),
        )
        if profile == "nissl_sections":
            return cls._with_volume_renderer_defaults(
                {
                    "preset": "nissl_sections",
                    "intensity": 1.26,
                    "contrast": 1.62,
                    "gamma": 0.82,
                    "opacity": 0.66,
                    "size": 0.048,
                    "threshold": 0.03,
                    "density": 1.0,
                    "saturation": 0.96,
                    "tf_low": 0.02,
                    "tf_mid": 0.34,
                    "tf_high": 0.84,
                    "clip_axis": "none",
                    "clip_center": 0.5,
                    "clip_thickness": 1.0,
                    "clip_invert": False,
                    "palette": "nissl",
                    "blend_mode": "normal",
                    "point_texture": "section",
                    "background_theme": "light",
                },
                profile=profile,
            )
        if profile == "myelin_sections":
            return cls._with_volume_renderer_defaults(
                {
                    "preset": "myelin_sections",
                    "intensity": 1.14,
                    "contrast": 1.78,
                    "gamma": 0.88,
                    "opacity": 0.72,
                    "size": 0.05,
                    "threshold": 0.04,
                    "density": 1.0,
                    "saturation": 0.22,
                    "tf_low": 0.03,
                    "tf_mid": 0.3,
                    "tf_high": 0.82,
                    "clip_axis": "none",
                    "clip_center": 0.5,
                    "clip_thickness": 1.0,
                    "clip_invert": False,
                    "palette": "myelin",
                    "blend_mode": "normal",
                    "point_texture": "section",
                    "background_theme": "light",
                },
                profile=profile,
            )
        if profile == "section_stack":
            return cls._with_volume_renderer_defaults(
                {
                    "preset": "section_stack",
                    "intensity": 1.22,
                    "contrast": 1.56,
                    "gamma": 0.84,
                    "opacity": 0.68,
                    "size": 0.05,
                    "threshold": 0.03,
                    "density": 1.0,
                    "saturation": 0.78,
                    "tf_low": 0.02,
                    "tf_mid": 0.32,
                    "tf_high": 0.84,
                    "clip_axis": "none",
                    "clip_center": 0.5,
                    "clip_thickness": 1.0,
                    "clip_invert": False,
                    "palette": "section_ink",
                    "blend_mode": "normal",
                    "point_texture": "section",
                    "background_theme": "light",
                },
                profile=profile,
            )

        size = 0.024 + min(max(int(stride), 1), 6) * 0.004
        density = 0.9 if mean_value >= 0.68 else 0.82
        intensity = 1.1 if peak_value >= 0.95 else 1.2
        contrast = 1.28 if mean_value >= 0.72 else 1.42
        gamma = 0.9 if mean_value >= 0.72 else 0.82
        return cls._with_volume_renderer_defaults(
            {
                "preset": "cinematic",
                "intensity": float(intensity),
                "contrast": float(contrast),
                "gamma": float(gamma),
                "opacity": 0.42,
                "size": float(size),
                "threshold": 0.16,
                "density": float(density),
                "saturation": 1.08,
                "tf_low": 0.06,
                "tf_mid": 0.48,
                "tf_high": 0.96,
                "clip_axis": "none",
                "clip_center": 0.5,
                "clip_thickness": 1.0,
                "clip_invert": False,
                "palette": "ice_fire",
                "blend_mode": "additive",
                "point_texture": "glow",
                "background_theme": "dark",
            },
            profile=profile,
        )

    @staticmethod
    def _with_volume_renderer_defaults(
        defaults: dict[str, Any], *, profile: str
    ) -> dict[str, Any]:
        merged = dict(defaults)
        is_histology = profile in {"nissl_sections", "myelin_sections", "section_stack"}
        merged.setdefault("render_style", "raymarch" if is_histology else "hybrid")
        merged.setdefault(
            "section_emphasis",
            "nissl"
            if profile == "nissl_sections"
            else "myelin"
            if profile == "myelin_sections"
            else "auto",
        )
        merged.setdefault("raymarch_steps", 256 if is_histology else 208)
        merged.setdefault("raymarch_step_scale", 1.0)
        merged.setdefault("raymarch_jitter", 0.45)
        merged.setdefault("gradient_opacity", bool(is_histology))
        merged.setdefault("gradient_opacity_factor", 3.6 if is_histology else 2.6)
        merged.setdefault("use_shading", True)
        merged.setdefault("ambient_strength", 0.34)
        merged.setdefault("diffuse_strength", 0.86)
        merged.setdefault("specular_strength", 0.22)
        merged.setdefault("specular_power", 24.0)
        merged.setdefault("light_direction", [0.38, 0.52, 0.76])
        return merged

    @staticmethod
    def _classify_zarr_render_profile(
        *, source_path: Path, intensity_inverted: bool
    ) -> str:
        stem = str(source_path.stem or "").lower()
        if "myelin" in stem:
            return "myelin_sections"
        if "nissl" in stem:
            return "nissl_sections"
        if intensity_inverted or "interleaved" in stem or "atlas" in stem:
            return "section_stack"
        return "cinematic"

    @staticmethod
    def _zarr_prefers_dark_on_light(
        *, source: Any, array: Any, source_path: Path
    ) -> bool:
        stem = str(source_path.stem or "").lower()
        if any(token in stem for token in ("nissl", "myelin", "histology")):
            return True
        for node in (array, source):
            attrs = getattr(node, "attrs", None)
            if attrs is None:
                continue
            stain = str(attrs.get("stain", "") or "").strip().lower()
            if stain in {"nissl", "myelin"}:
                return True
            polarity = str(attrs.get("signal_polarity", "") or "").strip().lower()
            if polarity in {"dark_on_light", "dark-on-light"}:
                return True
        return False

    @staticmethod
    def _zarr_array_fill_value(array: Any) -> float | None:
        for attr_name in ("fill_value", "fillvalue"):
            try:
                value = getattr(array, attr_name)
            except Exception:
                value = None
            if value is None:
                continue
            try:
                parsed = float(value)
            except Exception:
                continue
            if math.isfinite(parsed):
                return parsed
        return None

    @staticmethod
    def _crop_zarr_foreground_volume(
        *,
        normalized: Any,
        data_mask: Any,
        intensity_inverted: bool,
        np_module: Any,
    ) -> tuple[Any, Any, list[int]]:
        np = np_module
        if getattr(normalized, "ndim", 0) != 3 or normalized.size <= 0:
            return normalized, data_mask, [0, 0, 0]
        if not bool(intensity_inverted):
            return normalized, data_mask, [0, 0, 0]
        values = normalized[data_mask]
        if values.size <= 0:
            return normalized, data_mask, [0, 0, 0]
        threshold = max(0.18, float(np.quantile(values, 0.20)))
        foreground = data_mask & (normalized >= threshold)
        if int(foreground.sum()) <= 0:
            return normalized, data_mask, [0, 0, 0]
        coords = np.argwhere(foreground)
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0) + 1
        margin = np.asarray([1, 3, 3], dtype=np.int64)
        mins = np.maximum(mins - margin, 0)
        maxs = np.minimum(maxs + margin, np.asarray(normalized.shape, dtype=np.int64))
        if np.all(mins == 0) and np.all(maxs == np.asarray(normalized.shape)):
            return normalized, data_mask, [0, 0, 0]
        slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(mins, maxs))
        return (
            normalized[slices],
            data_mask[slices],
            [int(v) for v in mins.tolist()],
        )

    @staticmethod
    def _should_invert_zarr_signal(normalized: Any) -> bool:
        try:
            import numpy as np
        except Exception:
            return False

        if getattr(normalized, "ndim", 0) != 3:
            return False
        if normalized.size <= 0:
            return False
        z_len, y_len, x_len = [int(v) for v in normalized.shape]
        z_margin = max(1, z_len // 10)
        y_margin = max(1, y_len // 10)
        x_margin = max(1, x_len // 10)
        center = normalized[
            z_margin : max(z_margin + 1, z_len - z_margin),
            y_margin : max(y_margin + 1, y_len - y_margin),
            x_margin : max(x_margin + 1, x_len - x_margin),
        ]
        border_mask = np.ones_like(normalized, dtype=bool)
        border_mask[
            z_margin : max(z_margin + 1, z_len - z_margin),
            y_margin : max(y_margin + 1, y_len - y_margin),
            x_margin : max(x_margin + 1, x_len - x_margin),
        ] = False
        border = normalized[border_mask]
        center_finite = center[np.isfinite(center)]
        border_finite = border[np.isfinite(border)]
        if center_finite.size <= 0 or border_finite.size <= 0:
            return False
        center_med = float(np.median(center_finite))
        border_med = float(np.median(border_finite))
        return border_med > center_med + 0.08

    @staticmethod
    def _build_zarr_histogram(values: Any, bins: int = 32) -> dict[str, Any]:
        try:
            import numpy as np
        except Exception:
            return {"bins": [], "counts": []}

        finite = values[np.isfinite(values)]
        if finite.size <= 0:
            return {"bins": [], "counts": []}
        counts, edges = np.histogram(finite, bins=max(4, int(bins)), range=(0.0, 1.0))
        max_count = int(np.max(counts)) if counts.size > 0 else 0
        normalized = (
            [float(v / max_count) for v in counts.tolist()] if max_count > 0 else []
        )
        return {
            "bins": [float(v) for v in edges[:-1].tolist()],
            "counts": [int(v) for v in counts.tolist()],
            "normalized_counts": normalized,
        }

    @staticmethod
    def _encode_zarr_volume_grid(volume: Any) -> str:
        return base64.b64encode(memoryview(volume).tobytes()).decode("ascii")

    @classmethod
    def _select_zarr_array(cls, node: Any) -> Any:
        if hasattr(node, "shape") and hasattr(node, "__getitem__"):
            return node
        if hasattr(node, "arrays"):
            candidates: list[Any] = []
            try:
                for _name, arr in node.arrays():
                    if hasattr(arr, "shape"):
                        candidates.append(arr)
            except Exception as exc:
                logger.debug("Failed iterating Zarr group arrays: %s", exc)
                candidates = []
            if candidates:
                return max(
                    candidates, key=lambda arr: int(getattr(arr, "size", 0) or 0)
                )
        if hasattr(node, "groups"):
            nested: list[Any] = []
            try:
                for _name, grp in node.groups():
                    nested.append(grp)
            except Exception as exc:
                logger.debug("Failed iterating Zarr subgroups: %s", exc)
                nested = []
            for grp in nested:
                selected = cls._select_zarr_array(grp)
                if selected is not None:
                    return selected
        return None

    def _resolve_zarr_array_for_viewer(self, source: Any) -> tuple[Any, str, list[str]]:
        return self._resolve_zarr_array_candidates_for_viewer(source)[0]

    def _resolve_zarr_array_candidates_for_viewer(
        self, source: Any
    ) -> list[tuple[Any, str, list[str]]]:
        shape = tuple(int(v) for v in getattr(source, "shape", ()) or ())
        if shape:
            axis_names = self._normalize_zarr_axes(
                None,
                ndim=len(shape),
                array=source,
            )
            return [(source, "", axis_names)]

        multiscale_candidates = self._zarr_multiscale_candidates(source)
        if multiscale_candidates:
            preferred = self._choose_zarr_multiscale_candidate(multiscale_candidates)
            ordered: list[tuple[Any, str, Any]] = [preferred]
            for candidate in multiscale_candidates:
                if candidate is preferred:
                    continue
                ordered.append(candidate)
            resolved: list[tuple[Any, str, list[str]]] = []
            for array, path, axes in ordered:
                axis_names = self._normalize_zarr_axes(
                    axes, ndim=len(array.shape), array=array
                )
                resolved.append((array, path, axis_names))
            return resolved

        selected = self._select_zarr_array(source)
        if selected is None:
            raise RuntimeError("No readable array found in Zarr store.")
        axis_names = self._normalize_zarr_axes(
            None,
            ndim=len(getattr(selected, "shape", ()) or ()),
            array=selected,
        )
        return [(selected, "", axis_names)]

    @staticmethod
    def _normalize_zarr_axes(axes_raw: Any, *, ndim: int, array: Any) -> list[str]:
        names: list[str] = []
        candidate = axes_raw
        if candidate is None and hasattr(array, "attrs"):
            with_names = array.attrs.get("_ARRAY_DIMENSIONS")
            if isinstance(with_names, list):
                candidate = with_names
            else:
                zarr_axes = array.attrs.get("axes")
                if isinstance(zarr_axes, list):
                    candidate = zarr_axes
        if isinstance(candidate, list):
            for item in candidate:
                if isinstance(item, dict):
                    names.append(str(item.get("name", "") or "").strip().lower())
                else:
                    names.append(str(item or "").strip().lower())
        if len(names) != int(ndim):
            names = []
        return names

    @staticmethod
    def _build_volume_points(
        *,
        coords: Any,
        values: Any,
        z_len: int,
        y_len: int,
        x_len: int,
        z_scale: float,
        y_scale: float,
        x_scale: float,
        np_module: Any,
    ) -> list[dict[str, Any]]:
        if getattr(coords, "shape", (0,))[0] <= 0:
            return []
        np = np_module
        xs = (np.minimum(coords[:, 2], x_len - 1).astype(np.float64) * x_scale).tolist()
        ys = (
            -np.minimum(coords[:, 1], y_len - 1).astype(np.float64) * y_scale
        ).tolist()
        zs = (
            -np.minimum(coords[:, 0], z_len - 1).astype(np.float64) * z_scale
        ).tolist()
        confs = values.tolist()
        return [
            {
                "label": f"v{idx}",
                "x": x,
                "y": y,
                "z": z,
                "confidence": conf,
            }
            for idx, (x, y, z, conf) in enumerate(zip(xs, ys, zs, confs))
        ]

    @staticmethod
    def _extract_zarr_multiscales(attrs: Any) -> list[Any] | None:
        """Extract OME-Zarr v0.4 (root ``multiscales``) or v0.5 (``ome.multiscales``)."""
        if attrs is None:
            return None
        multiscales = attrs.get("multiscales")
        if isinstance(multiscales, list) and multiscales:
            return multiscales
        ome = attrs.get("ome")
        if isinstance(ome, dict):
            ome_multiscales = ome.get("multiscales")
            if isinstance(ome_multiscales, list) and ome_multiscales:
                return ome_multiscales
        return None

    def _zarr_multiscale_candidates(self, root: Any) -> list[tuple[Any, str, Any]]:
        attrs = getattr(root, "attrs", None)
        multiscales = self._extract_zarr_multiscales(attrs)
        if not multiscales:
            return []
        primary = multiscales[0]
        if not isinstance(primary, dict):
            return []
        datasets = primary.get("datasets")
        axes = primary.get("axes")
        if not isinstance(datasets, list):
            return []
        resolved: list[tuple[Any, str, Any]] = []
        for dataset in datasets:
            if not isinstance(dataset, dict):
                continue
            path = str(dataset.get("path", "") or "").strip()
            node = root
            try:
                if path:
                    node = root[path]
            except Exception as exc:
                logger.debug(
                    "Skipping unreadable Zarr multiscale dataset %s: %s", path, exc
                )
                continue
            arr = self._select_zarr_array(node)
            if arr is None:
                continue
            resolved.append((arr, path, axes))
        return resolved

    @classmethod
    def _resolve_zarr_spatial_spacing(
        cls,
        *,
        source: Any,
        source_dataset_path: str,
        axis_names: list[str],
        shape: tuple[int, ...],
        spatial_axes: list[int],
    ) -> list[float]:
        spacing_by_axis: list[float] = [1.0 for _ in range(len(shape))]
        attrs = getattr(source, "attrs", None)
        multiscales = cls._extract_zarr_multiscales(attrs)
        if multiscales:
            primary = multiscales[0]
            if isinstance(primary, dict):
                datasets = primary.get("datasets")
                if isinstance(datasets, list):
                    target = None
                    for dataset in datasets:
                        if not isinstance(dataset, dict):
                            continue
                        if str(dataset.get("path", "") or "").strip() == str(
                            source_dataset_path or ""
                        ):
                            target = dataset
                            break
                    transforms = (
                        target.get("coordinateTransformations")
                        if isinstance(target, dict)
                        else None
                    )
                    if isinstance(transforms, list):
                        for transform in transforms:
                            if not isinstance(transform, dict):
                                continue
                            if str(transform.get("type", "") or "").lower() != "scale":
                                continue
                            scale = transform.get("scale")
                            if isinstance(scale, list) and len(scale) == len(shape):
                                parsed: list[float] = []
                                for value in scale:
                                    try:
                                        parsed.append(float(value))
                                    except Exception:
                                        parsed.append(1.0)
                                spacing_by_axis = parsed
                                break
        if all(float(v) == 1.0 for v in spacing_by_axis):
            attr_spacing = cls._zarr_spacing_from_attrs(
                attrs=attrs,
                ndim=len(shape),
            )
            if attr_spacing is not None:
                spacing_by_axis = attr_spacing
        if axis_names and len(axis_names) == len(shape):
            resolved: dict[str, float] = {}
            for axis_index, axis_name in enumerate(axis_names):
                if axis_name in {"z", "y", "x"}:
                    resolved[axis_name] = float(spacing_by_axis[axis_index] or 1.0)
            if resolved:
                return [
                    float(resolved.get("z", 1.0)),
                    float(resolved.get("y", 1.0)),
                    float(resolved.get("x", 1.0)),
                ]
        spatial_values = [
            float(spacing_by_axis[idx] or 1.0) for idx in spatial_axes[-3:]
        ]
        while len(spatial_values) < 3:
            spatial_values.insert(0, 1.0)
        return spatial_values[-3:]

    @staticmethod
    def _zarr_spacing_from_attrs(*, attrs: Any, ndim: int) -> list[float] | None:
        if attrs is None or int(ndim) <= 0:
            return None

        def _positive_float(value: Any) -> float | None:
            try:
                parsed = float(value)
            except Exception:
                return None
            if not math.isfinite(parsed) or parsed <= 0.0:
                return None
            return parsed

        scalar_keys = ("voxel_um", "voxel_size_um")
        for key in scalar_keys:
            value = _positive_float(attrs.get(key))
            if value is not None:
                return [value for _ in range(int(ndim))]

        sequence_keys = (
            "voxel_spacing",
            "voxel_size",
            "spacing",
            "resolution",
            "scale",
        )
        for key in sequence_keys:
            raw = attrs.get(key)
            if not isinstance(raw, (list, tuple)) or len(raw) != int(ndim):
                continue
            parsed: list[float] = []
            for value in raw:
                spacing = _positive_float(value)
                parsed.append(spacing if spacing is not None else 1.0)
            return parsed
        return None

    def _choose_zarr_multiscale_candidate(
        self, candidates: list[tuple[Any, str, Any]]
    ) -> tuple[Any, str, Any]:
        if len(candidates) == 1:
            return candidates[0]
        chosen = candidates[-1]
        for candidate in candidates:
            arr = candidate[0]
            size = int(getattr(arr, "size", 0) or 0)
            if size <= int(self._ZARR_MULTISCALE_MAX_VOXELS):
                chosen = candidate
                break
        return chosen

    @staticmethod
    def _resolve_zarr_axis_map(
        *, shape: tuple[int, ...], axis_names: list[str]
    ) -> dict[str, Any]:
        ndim = len(shape)
        if ndim <= 0:
            return {"spatial_axes": [], "channel_axis": None}
        if axis_names and len(axis_names) == ndim:
            z_axis = axis_names.index("z") if "z" in axis_names else None
            y_axis = axis_names.index("y") if "y" in axis_names else None
            x_axis = axis_names.index("x") if "x" in axis_names else None
            channel_axis = axis_names.index("c") if "c" in axis_names else None
            spatial: list[int] = [v for v in [z_axis, y_axis, x_axis] if v is not None]
            if len(spatial) >= 2:
                return {
                    "spatial_axes": spatial,
                    "channel_axis": channel_axis,
                }
        if ndim >= 3:
            return {
                "spatial_axes": [ndim - 3, ndim - 2, ndim - 1],
                "channel_axis": 1 if ndim >= 4 and int(shape[1]) <= 8 else None,
            }
        if ndim == 2:
            return {"spatial_axes": [0, 1], "channel_axis": None}
        return {"spatial_axes": [0], "channel_axis": None}

    def _choose_zarr_channel_index(
        self,
        *,
        array: Any,
        shape: tuple[int, ...],
        channel_axis: Optional[int],
        spatial_axes: list[int],
        stride: int,
    ) -> Optional[int]:
        if channel_axis is None:
            return None
        channel_count = int(shape[channel_axis] or 0)
        if channel_count <= 1:
            return 0
        try:
            import numpy as np
        except Exception:
            return 0
        best_idx = 0
        best_score = -1.0
        test_count = min(4, channel_count)
        for candidate in range(test_count):
            sampled, _shape = self._sample_zarr_spatial_data(
                array=array,
                shape=shape,
                spatial_axes=spatial_axes,
                stride=stride,
                fixed_channel_axis=channel_axis,
                fixed_channel_index=candidate,
            )
            finite = sampled[np.isfinite(sampled)]
            if finite.size <= 0:
                score = -1.0
            else:
                score = float(np.max(finite) - np.min(finite))
            if score > best_score:
                best_score = score
                best_idx = candidate
        return int(best_idx)

    @staticmethod
    def _sample_zarr_spatial_data(
        *,
        array: Any,
        shape: tuple[int, ...],
        spatial_axes: list[int],
        stride: int,
        fixed_channel_axis: Optional[int],
        fixed_channel_index: Optional[int],
    ) -> tuple[Any, tuple[int, ...]]:
        import numpy as np

        ndim = len(shape)
        indexers: list[Any] = []
        for axis in range(ndim):
            if axis in spatial_axes:
                indexers.append(slice(0, int(shape[axis]), max(1, int(stride))))
                continue
            if fixed_channel_axis is not None and axis == int(fixed_channel_axis):
                indexers.append(int(fixed_channel_index or 0))
                continue
            indexers.append(0)

        sampled = np.asarray(array[tuple(indexers)], dtype=np.float32)
        sampled_shape = tuple(int(v) for v in sampled.shape)

        kept_axes: list[int] = []
        for axis, indexer in enumerate(indexers):
            if isinstance(indexer, int):
                continue
            kept_axes.append(axis)
        remapped: list[int] = []
        for axis in spatial_axes:
            if axis in kept_axes:
                remapped.append(kept_axes.index(axis))
        if not remapped:
            return sampled, sampled_shape

        sampled = np.moveaxis(sampled, remapped, range(len(remapped)))
        if len(remapped) == 2:
            sampled = sampled[np.newaxis, :, :]
        return sampled, sampled_shape
