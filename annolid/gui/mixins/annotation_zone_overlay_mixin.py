from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from annolid.gui.shape import Shape
from annolid.gui.widgets.zone_manager_utils import (
    is_zone_shape,
    zone_file_for_source,
    zone_payload_to_shape,
)
from annolid.postprocessing.zone_schema import load_zone_shapes
from annolid.utils.logger import logger


class AnnotationZoneOverlayMixin:
    """Cross-frame persistent zone overlay discovery, caching, and merging."""

    _ZONE_OVERLAY_CACHE_PATH_KEY = "_zone_overlay_cache_path"
    _ZONE_OVERLAY_CACHE_MTIME_KEY = "_zone_overlay_cache_mtime_ns"
    _ZONE_OVERLAY_CACHE_PAYLOADS_KEY = "_zone_overlay_cache_payloads"
    _ZONE_OVERLAY_FILE_CACHE_KEY = "_zone_overlay_file_cache"
    _ZONE_OVERLAY_FILE_CACHE_MAX_ENTRIES = 1024
    _ZONE_OVERLAY_DIR_CACHE_KEY = "_zone_overlay_dir_cache"

    @staticmethod
    def _zone_shape_signature(shape: Shape) -> tuple:
        points = []
        for point in list(getattr(shape, "points", []) or []):
            x = point.x() if hasattr(point, "x") else point[0]
            y = point.y() if hasattr(point, "y") else point[1]
            points.append((round(float(x), 3), round(float(y), 3)))
        return (
            str(getattr(shape, "label", "") or ""),
            str(getattr(shape, "shape_type", "") or ""),
            tuple(points),
        )

    @staticmethod
    def _clone_zone_shapes(shapes) -> list[Shape]:
        cloned: list[Shape] = []
        for shape in list(shapes or []):
            if not is_zone_shape(shape):
                continue
            payload = {
                "label": str(getattr(shape, "label", "") or ""),
                "description": str(getattr(shape, "description", "") or ""),
                "shape_type": str(getattr(shape, "shape_type", "polygon") or "polygon"),
                "points": [
                    [float(point.x()), float(point.y())]
                    for point in list(getattr(shape, "points", []) or [])
                ],
                "flags": dict(getattr(shape, "flags", {}) or {}),
                "group_id": getattr(shape, "group_id", None),
                "visible": bool(getattr(shape, "visible", True)),
                "locked": bool(
                    shape.is_locked()
                    if hasattr(shape, "is_locked")
                    else getattr(shape, "locked", False)
                ),
                "other_data": dict(getattr(shape, "other_data", {}) or {}),
            }
            if getattr(shape, "_has_explicit_point_labels", False) and getattr(
                shape, "point_labels", None
            ):
                payload["point_labels"] = list(shape.point_labels)
            cloned.append(zone_payload_to_shape(payload))
        return cloned

    def _display_zones_on_all_frames_enabled(self) -> bool:
        return bool(getattr(self, "_display_zones_on_all_frames", True))

    def _manual_pair_json_paths_for_dir(self, directory: Path) -> list[Path]:
        """Return sorted `.json` paths in `directory` that have sibling `.png` files."""
        try:
            stat_result = directory.stat()
            signature = (
                int(getattr(stat_result, "st_mtime_ns", 0)),
                int(getattr(stat_result, "st_size", 0)),
            )
        except OSError:
            return []

        cache_key = ("manual_pair_jsons", str(directory))
        cached = self._frame_label_index_cache_get(cache_key, signature)
        if isinstance(cached, list):
            return list(cached)

        image_stems: set[str] = set()
        image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        json_entries: list[tuple[str, Path]] = []
        try:
            with os.scandir(directory) as it:
                for entry in it:
                    try:
                        if not entry.is_file():
                            continue
                    except OSError:
                        continue
                    name = entry.name
                    dot_idx = name.rfind(".")
                    if dot_idx <= 0:
                        continue
                    ext = name[dot_idx:].lower()
                    stem = name[:dot_idx]
                    if ext in image_exts:
                        image_stems.add(stem)
                    elif ext == ".json":
                        json_entries.append((stem, Path(entry.path)))
        except OSError:
            return []

        matched = sorted(
            (path for stem, path in json_entries if stem in image_stems),
            key=lambda p: p.name,
        )
        self._frame_label_index_cache_set(cache_key, signature, list(matched))
        return matched

    def _zone_overlay_candidate_files(self, frame_path: Optional[Path]) -> list[Path]:
        candidates: list[Path] = []
        seen: set[Path] = set()

        def _append(path_value, *, verify_exists: bool = True) -> None:
            if not path_value:
                return
            path = Path(path_value).expanduser()
            if path in seen:
                return
            if verify_exists and not (path.exists() and path.is_file()):
                return
            seen.add(path)
            candidates.append(path)

        zone_path = getattr(self, "zone_path", None)
        if zone_path:
            _append(zone_path, verify_exists=True)
        _append(
            zone_file_for_source(getattr(self, "video_file", None)), verify_exists=True
        )
        _append(
            zone_file_for_source(getattr(self, "filename", None)), verify_exists=True
        )
        if frame_path is not None:
            _append(zone_file_for_source(frame_path), verify_exists=True)
            for json_path in self._manual_pair_json_paths_for_dir(frame_path.parent):
                # Already verified via os.scandir in `_manual_pair_json_paths_for_dir`.
                _append(json_path, verify_exists=False)
        return candidates

    def _load_zone_payloads_from_file(self, zone_file: Path) -> list[dict]:
        try:
            stat_result = zone_file.stat()
            mtime_ns = int(getattr(stat_result, "st_mtime_ns", 0))
            size = int(getattr(stat_result, "st_size", 0))
        except OSError:
            return []

        signature = (mtime_ns, size)
        file_key = str(zone_file)
        file_cache = getattr(self, self._ZONE_OVERLAY_FILE_CACHE_KEY, None)
        if isinstance(file_cache, OrderedDict):
            cached_entry = file_cache.get(file_key)
            if (
                isinstance(cached_entry, tuple)
                and len(cached_entry) == 2
                and cached_entry[0] == signature
                and isinstance(cached_entry[1], list)
            ):
                file_cache.move_to_end(file_key)
                return [dict(payload) for payload in cached_entry[1]]

        try:
            payload = json.loads(zone_file.read_text(encoding="utf-8"))
            specs = load_zone_shapes(payload)
            normalized = [spec.to_shape_dict() for spec in specs]
        except Exception:
            logger.debug(
                "Failed to load zone overlay file: %s", zone_file, exc_info=True
            )
            normalized = []

        stored = [dict(item) for item in normalized]
        if not isinstance(file_cache, OrderedDict):
            file_cache = OrderedDict()
            setattr(self, self._ZONE_OVERLAY_FILE_CACHE_KEY, file_cache)
        file_cache[file_key] = (signature, stored)
        file_cache.move_to_end(file_key)
        while len(file_cache) > int(self._ZONE_OVERLAY_FILE_CACHE_MAX_ENTRIES):
            file_cache.popitem(last=False)

        setattr(self, self._ZONE_OVERLAY_CACHE_PATH_KEY, file_key)
        setattr(self, self._ZONE_OVERLAY_CACHE_MTIME_KEY, mtime_ns)
        setattr(self, self._ZONE_OVERLAY_CACHE_PAYLOADS_KEY, stored)
        return [dict(payload) for payload in stored]

    def _load_manual_dir_zone_payloads(self, directory: Path) -> list[dict]:
        """Return cached zone payloads across manual `.png`+`.json` pairs in `directory`.

        Avoids re-statting or re-parsing hundreds/thousands of frame JSONs on every
        frame navigation while immediately detecting added/removed files or edits
        to any zone-bearing JSON file.
        """
        try:
            dir_stat = directory.stat()
            dir_sig = (
                int(getattr(dir_stat, "st_mtime_ns", 0)),
                int(getattr(dir_stat, "st_size", 0)),
            )
        except OSError:
            return []

        dir_key = str(directory)
        dir_cache = getattr(self, self._ZONE_OVERLAY_DIR_CACHE_KEY, None)
        if isinstance(dir_cache, dict):
            cached = dir_cache.get(dir_key)
            if isinstance(cached, dict) and cached.get("dir_sig") == dir_sig:
                zone_file_sigs = cached.get("zone_file_sigs") or ()
                valid = True
                for zpath_str, expected_sig in zone_file_sigs:
                    try:
                        st = Path(zpath_str).stat()
                        actual_sig = (
                            int(getattr(st, "st_mtime_ns", 0)),
                            int(getattr(st, "st_size", 0)),
                        )
                    except OSError:
                        valid = False
                        break
                    if actual_sig != expected_sig:
                        valid = False
                        break
                if valid:
                    return [dict(p) for p in (cached.get("payloads") or ())]

        payloads: list[dict] = []
        zone_file_sigs: list[tuple[str, tuple[int, int]]] = []
        for json_path in self._manual_pair_json_paths_for_dir(directory):
            file_payloads = self._load_zone_payloads_from_file(json_path)
            if file_payloads:
                payloads.extend(file_payloads)
                try:
                    st = json_path.stat()
                    zone_file_sigs.append(
                        (
                            str(json_path),
                            (
                                int(getattr(st, "st_mtime_ns", 0)),
                                int(getattr(st, "st_size", 0)),
                            ),
                        )
                    )
                except OSError as exc:
                    logger.debug("Failed statting zone JSON %s: %s", json_path, exc)

        if not isinstance(dir_cache, dict):
            dir_cache = {}
            setattr(self, self._ZONE_OVERLAY_DIR_CACHE_KEY, dir_cache)
        dir_cache[dir_key] = {
            "dir_sig": dir_sig,
            "zone_file_sigs": tuple(zone_file_sigs),
            "payloads": [dict(p) for p in payloads],
        }
        return [dict(p) for p in payloads]

    def _invalidate_zone_overlay_cache(self, directory: Optional[Path] = None) -> None:
        """Invalidate cached manual-directory and per-file zone overlay payloads.

        In-place edits to an existing `.json` file do not bump the parent
        directory's `mtime` on Windows NTFS, Linux ext4, or macOS APFS, so
        explicit invalidation ensures newly added or removed zones appear on
        other frames immediately.
        """
        dir_cache = getattr(self, self._ZONE_OVERLAY_DIR_CACHE_KEY, None)
        file_cache = getattr(self, self._ZONE_OVERLAY_FILE_CACHE_KEY, None)
        if directory is None:
            if isinstance(dir_cache, dict):
                dir_cache.clear()
            if isinstance(file_cache, OrderedDict):
                file_cache.clear()
            return

        target_dir = Path(directory)
        target_keys = {str(target_dir)}
        try:
            target_keys.add(str(target_dir.resolve()))
        except OSError as exc:
            logger.debug(
                "Failed resolving zone cache target dir %s: %s", target_dir, exc
            )

        if isinstance(dir_cache, dict):
            for key in list(dir_cache.keys()):
                if key in target_keys:
                    dir_cache.pop(key, None)
                    continue
                try:
                    if str(Path(key).resolve()) in target_keys:
                        dir_cache.pop(key, None)
                except OSError as exc:
                    logger.debug("Failed resolving cached zone dir %s: %s", key, exc)

        if isinstance(file_cache, OrderedDict):
            for key in list(file_cache.keys()):
                parent = Path(key).parent
                if str(parent) in target_keys:
                    file_cache.pop(key, None)
                    continue
                try:
                    if str(parent.resolve()) in target_keys:
                        file_cache.pop(key, None)
                except OSError as exc:
                    logger.debug(
                        "Failed resolving cached zone file parent %s: %s", parent, exc
                    )

    def _persistent_zone_shapes_for_frame(
        self, frame_path: Optional[Path]
    ) -> list[Shape]:
        if not self._display_zones_on_all_frames_enabled():
            return []
        zone_shapes = self._clone_zone_shapes(getattr(self.canvas, "shapes", []) or [])

        explicit_candidates: list[Path] = []
        seen_explicit: set[Path] = set()

        def _append_explicit(path_value) -> None:
            if not path_value:
                return
            path = Path(path_value).expanduser()
            if path in seen_explicit:
                return
            if not (path.exists() and path.is_file()):
                return
            seen_explicit.add(path)
            explicit_candidates.append(path)

        zone_path = getattr(self, "zone_path", None)
        if zone_path:
            _append_explicit(zone_path)
        _append_explicit(zone_file_for_source(getattr(self, "video_file", None)))
        _append_explicit(zone_file_for_source(getattr(self, "filename", None)))
        if frame_path is not None:
            _append_explicit(zone_file_for_source(frame_path))

        for zone_file in explicit_candidates:
            for payload in self._load_zone_payloads_from_file(zone_file):
                try:
                    zone_shapes.append(zone_payload_to_shape(payload))
                except Exception:
                    logger.debug(
                        "Failed to materialize zone payload from %s",
                        zone_file,
                        exc_info=True,
                    )

        if frame_path is not None:
            for payload in self._load_manual_dir_zone_payloads(frame_path.parent):
                try:
                    zone_shapes.append(zone_payload_to_shape(payload))
                except Exception:
                    logger.debug(
                        "Failed to materialize cached manual zone payload from %s",
                        frame_path.parent,
                        exc_info=True,
                    )
        if not zone_shapes:
            return []
        deduped: list[Shape] = []
        seen: set[tuple] = set()
        for shape in zone_shapes:
            signature = self._zone_shape_signature(shape)
            if signature in seen:
                continue
            seen.add(signature)
            deduped.append(shape)
        return deduped

    def _merge_persistent_zones_into_shapes(
        self,
        shapes,
        frame_path: Optional[Path],
        *,
        persistent_zone_shapes: Optional[list[Shape]] = None,
    ) -> list[Shape]:
        merged: list[Shape] = []
        for shape in list(shapes or []):
            if isinstance(shape, Shape):
                merged.append(shape)
            else:
                merged.extend(self._materialize_label_shapes([shape]))
        existing = {
            self._zone_shape_signature(shape)
            for shape in merged
            if is_zone_shape(shape)
        }
        zone_shapes = (
            list(persistent_zone_shapes or [])
            if persistent_zone_shapes is not None
            else self._persistent_zone_shapes_for_frame(frame_path)
        )
        for zone_shape in zone_shapes:
            signature = self._zone_shape_signature(zone_shape)
            if signature in existing:
                continue
            existing.add(signature)
            merged.append(zone_shape)
        return merged


__all__ = [
    "AnnotationZoneOverlayMixin",
]
