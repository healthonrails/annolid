"""Controller for tiled raster overlay layer transforms, z-ordering, paging, and state restore."""

from __future__ import annotations

import math
from pathlib import Path
from uuid import uuid4

from annolid.gui.controllers._binding import WindowControllerBase
from annolid.gui.large_image import open_large_image
from annolid.utils.coerce import safe_float, safe_int
from annolid.utils.logger import logger

__all__ = ["RasterLayerController"]


def _opt_float(mapping: dict | None, key: str, default: float) -> float:
    val = safe_float((mapping or {}).get(key), default=default)
    if val is None or not math.isfinite(val):
        return float(default)
    return float(val)


def _opt_int(mapping: dict | None, key: str, default: int) -> int:
    val = safe_int((mapping or {}).get(key), default=default)
    return int(default) if val is None else int(val)


def _normalize_angle_deg(angle_deg: float) -> float:
    if not math.isfinite(angle_deg):
        return 0.0
    wrapped = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def _find_raster_layer_record(records: list[dict], layer_id: str) -> dict | None:
    target = str(layer_id or "")
    for record in records:
        if str((record or {}).get("id") or "") == target:
            return record
    return None


def _normalized_path_key(raw_path: str | Path) -> str:
    text = str(raw_path or "").strip()
    if not text:
        return ""
    path = Path(text).expanduser()
    try:
        return str(path.resolve())
    except Exception:
        return str(path)


class RasterLayerController(WindowControllerBase):
    """Coordinate tiled raster overlay transforms, z-ordering, paging, renaming, and restore."""

    def _get_records(self) -> list[dict]:
        getter = getattr(self._window, "_raster_layer_records", None)
        if callable(getter):
            return list(getter())
        data = getattr(self._window, "otherData", None)
        if not isinstance(data, dict):
            return []
        return list(data.get("raster_image_layers") or [])

    def _set_records(self, records: list[dict]) -> None:
        setter = getattr(self._window, "_set_raster_layer_records", None)
        if callable(setter):
            setter(records)
            return
        if not isinstance(getattr(self._window, "otherData", None), dict):
            self._window.otherData = {}
        self._window.otherData["raster_image_layers"] = list(records or [])

    def _mark_dirty(self) -> None:
        mark_fn = getattr(self._window, "_mark_raster_layers_dirty", None)
        if callable(mark_fn):
            mark_fn()

    def _sync_doc(self) -> None:
        sync_fn = getattr(self._window, "_syncLargeImageDocument", None)
        if callable(sync_fn):
            sync_fn()

    def _base_z_index(self) -> float:
        fn = getattr(self._window, "_base_raster_layer_z_index", None)
        return float(fn()) if callable(fn) else 0.0

    def _resolve_source_path(self, raw_path: str | Path) -> Path | None:
        text = str(raw_path or "").strip()
        if not text:
            return None
        candidate = Path(text).expanduser()
        if candidate.exists() or candidate.is_absolute():
            return candidate
        win = self._window
        label_file = getattr(win, "labelFile", None)
        for anchor in (
            getattr(label_file, "filename", None),
            getattr(win, "filename", None),
            getattr(win, "imagePath", None),
        ):
            anchor_text = str(anchor or "").strip()
            if not anchor_text:
                continue
            resolved = Path(anchor_text).expanduser().parent / candidate
            if resolved.exists():
                return resolved
        return candidate

    def set_transform(
        self,
        layer_id: str,
        *,
        tx: float | None = None,
        ty: float | None = None,
        sx: float | None = None,
        sy: float | None = None,
        rotation_deg: float | None = None,
    ) -> bool:
        win = self._window
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        ensure_ctx = getattr(win, "_ensure_raster_alignment_context", None)
        if callable(ensure_ctx):
            ensure_ctx(layer_id)
        records = self._get_records()
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False

        cur_tx = _opt_float(target_record, "tx", 0.0)
        cur_ty = _opt_float(target_record, "ty", 0.0)
        cur_sx = max(1e-6, _opt_float(target_record, "sx", 1.0))
        cur_sy = max(1e-6, _opt_float(target_record, "sy", 1.0))
        cur_rotation = _opt_float(target_record, "rotation_deg", 0.0)

        next_tx = cur_tx if tx is None else float(tx)
        next_ty = cur_ty if ty is None else float(ty)
        next_sx = max(1e-6, cur_sx if sx is None else float(sx))
        next_sy = max(1e-6, cur_sy if sy is None else float(sy))
        next_rotation = cur_rotation if rotation_deg is None else float(rotation_deg)
        if not all(
            math.isfinite(v)
            for v in (next_tx, next_ty, next_sx, next_sy, next_rotation)
        ):
            return False
        if (
            abs(cur_tx - next_tx) < 1e-9
            and abs(cur_ty - next_ty) < 1e-9
            and abs(cur_sx - next_sx) < 1e-9
            and abs(cur_sy - next_sy) < 1e-9
            and abs(cur_rotation - next_rotation) < 1e-9
        ):
            return False

        large_view = getattr(win, "large_image_view", None)
        if large_view is not None and hasattr(
            large_view, "set_raster_overlay_layer_transform"
        ):
            changed = bool(
                large_view.set_raster_overlay_layer_transform(
                    layer_id,
                    tx=float(next_tx),
                    ty=float(next_ty),
                    sx=float(next_sx),
                    sy=float(next_sy),
                    rotation_deg=float(next_rotation),
                )
            )
            if not changed:
                return False

        target_record["tx"] = float(next_tx)
        target_record["ty"] = float(next_ty)
        target_record["sx"] = float(next_sx)
        target_record["sy"] = float(next_sy)
        target_record["rotation_deg"] = float(next_rotation)
        self._set_records(records)
        self._mark_dirty()
        self._sync_doc()
        return True

    def content_size(self) -> tuple[float, float]:
        win = self._window
        large_view = getattr(win, "large_image_view", None)
        if large_view is not None and hasattr(large_view, "content_size"):
            try:
                width, height = large_view.content_size()
                if float(width) > 0.0 and float(height) > 0.0:
                    return float(width), float(height)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Failed reading large_image_view content_size: %s", exc)
        backend = getattr(win, "large_image_backend", None)
        if backend is not None and hasattr(backend, "get_level_shape"):
            try:
                width, height = backend.get_level_shape(0)
                if float(width) > 0.0 and float(height) > 0.0:
                    return float(width), float(height)
            except Exception as exc:
                logger.debug(
                    "Failed reading large_image_backend level 0 shape: %s", exc
                )
        return (0.0, 0.0)

    def scale_layer(
        self,
        layer_id: str,
        *,
        factor: float,
        keep_center: bool = True,
    ) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        scale_factor = max(1e-6, float(factor))
        if abs(scale_factor - 1.0) < 1e-9:
            return False
        records = self._get_records()
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        tx = _opt_float(target_record, "tx", 0.0)
        ty = _opt_float(target_record, "ty", 0.0)
        sx = max(1e-6, _opt_float(target_record, "sx", 1.0))
        sy = max(1e-6, _opt_float(target_record, "sy", 1.0))
        next_sx = max(1e-6, sx * scale_factor)
        next_sy = max(1e-6, sy * scale_factor)
        next_tx = tx
        next_ty = ty
        if bool(keep_center):
            full_w, full_h = self._win_method("_rasterContentSize", self.content_size)()
            if full_w > 0.0 and full_h > 0.0:
                next_tx = tx + (full_w * (sx - next_sx) * 0.5)
                next_ty = ty + (full_h * (sy - next_sy) * 0.5)
        return bool(
            self._win_method("setRasterImageLayerTransform", self.set_transform)(
                layer_id,
                tx=float(next_tx),
                ty=float(next_ty),
                sx=float(next_sx),
                sy=float(next_sy),
                rotation_deg=_opt_float(target_record, "rotation_deg", 0.0),
            )
        )

    def align_layer(
        self,
        layer_id: str,
        *,
        horizontal: str | None = None,
        vertical: str | None = None,
    ) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        records = self._get_records()
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        full_w, full_h = self._win_method("_rasterContentSize", self.content_size)()
        if full_w <= 0.0 or full_h <= 0.0:
            return False
        sx = max(1e-6, _opt_float(target_record, "sx", 1.0))
        sy = max(1e-6, _opt_float(target_record, "sy", 1.0))
        next_tx = _opt_float(target_record, "tx", 0.0)
        next_ty = _opt_float(target_record, "ty", 0.0)
        horizontal_mode = str(horizontal or "").strip().lower()
        vertical_mode = str(vertical or "").strip().lower()
        if horizontal_mode == "left":
            next_tx = 0.0
        elif horizontal_mode == "center":
            next_tx = (full_w * (1.0 - sx)) * 0.5
        elif horizontal_mode == "right":
            next_tx = full_w * (1.0 - sx)
        if vertical_mode == "top":
            next_ty = 0.0
        elif vertical_mode == "center":
            next_ty = (full_h * (1.0 - sy)) * 0.5
        elif vertical_mode == "bottom":
            next_ty = full_h * (1.0 - sy)
        return bool(
            self._win_method("setRasterImageLayerTransform", self.set_transform)(
                layer_id,
                tx=float(next_tx),
                ty=float(next_ty),
                sx=float(sx),
                sy=float(sy),
                rotation_deg=_opt_float(target_record, "rotation_deg", 0.0),
            )
        )

    def rotate_layer(self, layer_id: str, *, delta_deg: float) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        records = self._get_records()
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        current_rotation = _opt_float(target_record, "rotation_deg", 0.0)
        delta_val = safe_float(delta_deg, default=None)
        if delta_val is None or not math.isfinite(delta_val):
            return False
        next_rotation = _normalize_angle_deg(current_rotation + delta_val)
        return bool(
            self._win_method("setRasterImageLayerTransform", self.set_transform)(
                layer_id,
                tx=_opt_float(target_record, "tx", 0.0),
                ty=_opt_float(target_record, "ty", 0.0),
                sx=_opt_float(target_record, "sx", 1.0),
                sy=_opt_float(target_record, "sy", 1.0),
                rotation_deg=float(next_rotation),
            )
        )

    def set_page_index(self, layer_id: str, page_index: int) -> bool:
        win = self._window
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        records = self._get_records()
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        source_path = self._resolve_source_path(
            str(target_record.get("source_path") or "")
        )
        if source_path is None or not source_path.exists():
            return False
        large_view = getattr(win, "large_image_view", None)
        runtime = (
            large_view._raster_overlay_runtime(layer_id)
            if large_view is not None and hasattr(large_view, "_raster_overlay_runtime")
            else None
        )
        normalized_page = max(0, int(page_index))
        if runtime is not None and getattr(runtime, "backend", None) is not None:
            try:
                page_count = int(
                    getattr(runtime.backend, "get_page_count", lambda: 1)() or 1
                )
                normalized_page = max(0, min(normalized_page, max(0, page_count - 1)))
            except Exception as exc:
                logger.debug("Failed querying active raster layer page count: %s", exc)
        else:
            temp_backend = None
            try:
                temp_backend = open_large_image(source_path)
                page_count = int(
                    getattr(temp_backend, "get_page_count", lambda: 1)() or 1
                )
                normalized_page = max(0, min(normalized_page, max(0, page_count - 1)))
            except Exception as exc:
                logger.debug(
                    "Failed querying raster layer page count from %s: %s",
                    source_path,
                    exc,
                )
            finally:
                if temp_backend is not None and hasattr(temp_backend, "close"):
                    try:
                        temp_backend.close()
                    except Exception as exc:
                        logger.debug(
                            "Failed closing temporary raster backend for %s: %s",
                            source_path,
                            exc,
                        )
        current_page = _opt_int(target_record, "page_index", 0)
        if current_page == normalized_page and bool(
            target_record.get("page_locked", False)
        ):
            return False
        if (
            runtime is not None
            and large_view is not None
            and hasattr(large_view, "set_raster_overlay_layer_page")
        ):
            try:
                changed = bool(
                    large_view.set_raster_overlay_layer_page(
                        layer_id, int(normalized_page), lock_page=True
                    )
                )
            except TypeError:
                changed = bool(
                    large_view.set_raster_overlay_layer_page(
                        layer_id, int(normalized_page)
                    )
                )
            if not changed and current_page != normalized_page:
                return False
            target_record["page_index"] = int(normalized_page)
            target_record["page_locked"] = True
            self._set_records(records)
        else:
            target_record["page_index"] = int(normalized_page)
            target_record["page_locked"] = True
            self._set_records(records)
            self._win_method(
                "_restoreRasterImageLayersFromState", self.restore_from_state
            )()
        self._mark_dirty()
        self._sync_doc()
        return True

    def translate_layer(self, layer_id: str, dx: float = 0.0, dy: float = 0.0) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        records = self._get_records()
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        next_tx = _opt_float(target_record, "tx", 0.0) + float(dx)
        next_ty = _opt_float(target_record, "ty", 0.0) + float(dy)
        return bool(
            self._win_method("setRasterImageLayerTransform", self.set_transform)(
                layer_id,
                tx=next_tx,
                ty=next_ty,
                sx=_opt_float(target_record, "sx", 1.0),
                sy=_opt_float(target_record, "sy", 1.0),
            )
        )

    def move_layer(self, layer_id: str, direction: int) -> bool:
        win = self._window
        layer_id = str(layer_id or "").strip()
        step = int(direction)
        if not layer_id or step not in {-1, 1}:
            return False
        all_layers = list(getattr(win, "viewerLayerModels", lambda: [])() or [])
        if not all_layers:
            return False
        ordered = sorted(
            all_layers,
            key=lambda layer: float(getattr(layer, "z_index", 0.0) or 0.0),
        )
        current_index = next(
            (idx for idx, layer in enumerate(ordered) if str(layer.id) == layer_id),
            -1,
        )
        if current_index < 0:
            return False
        target_index = current_index + (1 if step < 0 else -1)
        if target_index < 0 or target_index >= len(ordered):
            return False
        target_layer = ordered[target_index]
        target_z = float(getattr(target_layer, "z_index", 0.0) or 0.0)
        base_z = self._base_z_index()
        if step < 0:
            next_index = min(len(ordered) - 1, target_index + 1)
            if next_index == target_index:
                new_z = target_z + 1.0
            else:
                next_z = float(getattr(ordered[next_index], "z_index", 0.0) or 0.0)
                new_z = (
                    (target_z + next_z) * 0.5 if next_z > target_z else target_z + 0.5
                )
        else:
            prev_index = max(0, target_index - 1)
            if prev_index == target_index:
                new_z = target_z - 1.0
            else:
                prev_z = float(getattr(ordered[prev_index], "z_index", 0.0) or 0.0)
                new_z = (
                    (target_z + prev_z) * 0.5 if prev_z < target_z else target_z - 0.5
                )
            new_z = max(base_z + 0.1, new_z)
        records = self._get_records()
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        large_view = getattr(win, "large_image_view", None)
        if large_view is not None and hasattr(
            large_view, "set_raster_overlay_layer_z_index"
        ):
            changed = bool(large_view.set_raster_overlay_layer_z_index(layer_id, new_z))
            if not changed:
                return False
            target_record["z_index"] = float(new_z)
            self._set_records(records)
        else:
            target_record["z_index"] = float(new_z)
            self._set_records(records)
            self._win_method(
                "_restoreRasterImageLayersFromState", self.restore_from_state
            )()
        self._mark_dirty()
        self._sync_doc()
        return True

    def move_layer_to_edge(self, layer_id: str, where: str) -> bool:
        win = self._window
        layer_id = str(layer_id or "").strip()
        edge = str(where or "").strip().lower()
        if not layer_id or edge not in {"top", "bottom"}:
            return False
        all_layers = list(getattr(win, "viewerLayerModels", lambda: [])() or [])
        if not all_layers:
            return False
        ordered = sorted(
            all_layers,
            key=lambda layer: float(getattr(layer, "z_index", 0.0) or 0.0),
        )
        current_index = next(
            (idx for idx, layer in enumerate(ordered) if str(layer.id) == layer_id),
            -1,
        )
        if current_index < 0:
            return False
        if edge == "top":
            target_z = float(getattr(ordered[-1], "z_index", 0.0) or 0.0) + 1.0
        else:
            target_z = max(
                self._base_z_index() + 0.1,
                float(getattr(ordered[0], "z_index", 0.0) or 0.0) - 1.0,
            )
        records = self._get_records()
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        large_view = getattr(win, "large_image_view", None)
        if large_view is not None and hasattr(
            large_view, "set_raster_overlay_layer_z_index"
        ):
            changed = bool(
                large_view.set_raster_overlay_layer_z_index(layer_id, target_z)
            )
            if not changed:
                return False
            target_record["z_index"] = float(target_z)
            self._set_records(records)
        else:
            target_record["z_index"] = float(target_z)
            self._set_records(records)
            self._win_method(
                "_restoreRasterImageLayersFromState", self.restore_from_state
            )()
        self._mark_dirty()
        self._sync_doc()
        return True

    def rename_layer(self, layer_id: str, name: str) -> bool:
        win = self._window
        layer_id = str(layer_id or "").strip()
        normalized = str(name or "").strip()
        if not layer_id or not normalized:
            return False
        records = self._get_records()
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None or str(target_record.get("name") or "") == normalized:
            return False
        target_record["name"] = normalized
        self._set_records(records)
        large_view = getattr(win, "large_image_view", None)
        if large_view is not None and hasattr(
            large_view, "set_raster_overlay_layer_name"
        ):
            large_view.set_raster_overlay_layer_name(layer_id, normalized)
        self._mark_dirty()
        self._sync_doc()
        return True

    def _close_unreferenced_overlay_backends(
        self,
        candidates: list[object],
        *,
        active_backends: set[int],
    ) -> None:
        base_backend = getattr(self._window, "large_image_backend", None)
        if base_backend is not None:
            active_backends = active_backends | {id(base_backend)}
        closed_ids: set[int] = set()
        for backend in candidates:
            if backend is None:
                continue
            bid = id(backend)
            if bid in active_backends or bid in closed_ids:
                continue
            closed_ids.add(bid)
            close_fn = getattr(backend, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    logger.debug(
                        "Failed closing replaced raster overlay backend: %s", exc
                    )

    def remove_layer(self, layer_id: str) -> bool:
        win = self._window
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        records = self._get_records()
        kept = [
            record
            for record in records
            if str((record or {}).get("id") or "") != layer_id
        ]
        if len(kept) == len(records):
            return False
        self._set_records(kept)
        large_view = getattr(win, "large_image_view", None)
        removed_backend = None
        if large_view is not None and hasattr(large_view, "_raster_overlay_runtime"):
            rt = large_view._raster_overlay_runtime(layer_id)
            removed_backend = getattr(rt, "backend", None) if rt is not None else None
        if large_view is not None and hasattr(
            large_view, "remove_raster_overlay_layer"
        ):
            large_view.remove_raster_overlay_layer(layer_id)
            if removed_backend is not None:
                remaining_ids = {
                    id(getattr(rt, "backend", None))
                    for rt in (
                        getattr(large_view, "_raster_overlay_layers", None) or {}
                    ).values()
                    if getattr(rt, "backend", None) is not None
                }
                self._close_unreferenced_overlay_backends(
                    [removed_backend], active_backends=remaining_ids
                )
        else:
            self._win_method(
                "_restoreRasterImageLayersFromState", self.restore_from_state
            )()
        self._mark_dirty()
        self._sync_doc()
        return True

    def restore_from_state(self) -> None:
        win = self._window
        large_view = getattr(win, "large_image_view", None)
        if large_view is None:
            return
        existing_runtimes = dict(
            getattr(large_view, "_raster_overlay_layers", {}) or {}
        )
        previous_backends = [
            getattr(rt, "backend", None)
            for rt in existing_runtimes.values()
            if getattr(rt, "backend", None) is not None
        ]
        if getattr(win, "_active_image_view", "") != "tiled":
            if hasattr(large_view, "clear_raster_overlay_layers"):
                large_view.clear_raster_overlay_layers()
            self._close_unreferenced_overlay_backends(
                previous_backends, active_backends=set()
            )
            return
        records = self._get_records()
        if not records:
            if hasattr(large_view, "clear_raster_overlay_layers"):
                large_view.clear_raster_overlay_layers()
            self._close_unreferenced_overlay_backends(
                previous_backends, active_backends=set()
            )
            return
        newly_opened_backends: list[object] = []
        layer_payloads: list[dict] = []
        base_backend = getattr(win, "large_image_backend", None)
        base_page = int(getattr(base_backend, "get_current_page", lambda: 0)() or 0)
        base_page_count = int(getattr(base_backend, "get_page_count", lambda: 1)() or 1)
        valid_records: list[dict] = []
        ordered_records = sorted(
            records,
            key=lambda item: _opt_float(item, "z_index", 0.0),
        )
        for index, record in enumerate(ordered_records):
            if not isinstance(record, dict):
                continue
            source_path = str(record.get("source_path") or "").strip()
            if not source_path:
                continue
            path = self._resolve_source_path(source_path)
            if path is None or not path.exists():
                # Preserve unresolvable/unmounted layer metadata so alignment
                # settings are never silently lost on save.
                valid_records.append(dict(record))
                logger.debug(
                    "Raster overlay layer source missing; preserving record: %s",
                    source_path,
                )
                continue
            layer_id = str(record.get("id") or "")
            if not layer_id:
                layer_id = f"raster_overlay_{uuid4().hex[:10]}"
            path_key = _normalized_path_key(path)
            existing_runtime = existing_runtimes.get(layer_id)
            if (
                existing_runtime is not None
                and getattr(existing_runtime, "backend", None) is not None
                and _normalized_path_key(getattr(existing_runtime, "source_path", ""))
                == path_key
            ):
                backend = existing_runtime.backend
            else:
                try:
                    backend = open_large_image(path)
                    newly_opened_backends.append(backend)
                except Exception as exc:
                    valid_records.append(dict(record))
                    logger.debug(
                        "Failed opening raster overlay layer %s; preserving record: %s",
                        path,
                        exc,
                    )
                    continue
            target_page = _opt_int(record, "page_index", 0)
            try:
                overlay_page_count = int(
                    getattr(backend, "get_page_count", lambda: 1)() or 1
                )
            except Exception as exc:
                logger.debug("Failed querying overlay page count for %s: %s", path, exc)
                overlay_page_count = 1
            page_locked = bool(record.get("page_locked", False))
            if (
                overlay_page_count == base_page_count
                and overlay_page_count > 1
                and not page_locked
            ):
                target_page = base_page
            target_page = max(0, min(target_page, max(0, overlay_page_count - 1)))
            try:
                backend.set_page(target_page)
            except Exception as exc:
                logger.debug(
                    "Failed setting overlay page %s for %s: %s", target_page, path, exc
                )
                target_page = int(
                    getattr(backend, "get_current_page", lambda: 0)() or 0
                )
            layer_name = str(record.get("name") or path.name or layer_id)
            opacity = max(0.0, min(1.0, _opt_float(record, "opacity", 1.0)))
            visible = bool(record.get("visible", True))
            z_index = _opt_float(record, "z_index", float(10 + index))
            tx = _opt_float(record, "tx", 0.0)
            ty = _opt_float(record, "ty", 0.0)
            sx = max(1e-6, _opt_float(record, "sx", 1.0))
            sy = max(1e-6, _opt_float(record, "sy", 1.0))
            rotation_deg = _opt_float(record, "rotation_deg", 0.0)
            payload_item = {
                "id": layer_id,
                "name": layer_name,
                "source_path": str(path),
                "backend": backend,
                "visible": visible,
                "opacity": opacity,
                "z_index": z_index,
                "page_index": int(target_page),
                "page_locked": page_locked,
                "tx": tx,
                "ty": ty,
                "sx": sx,
                "sy": sy,
                "rotation_deg": rotation_deg,
            }
            layer_payloads.append(payload_item)
            valid_record = {
                "id": layer_id,
                "name": layer_name,
                "source_path": str(path),
                "visible": visible,
                "opacity": opacity,
                "z_index": z_index,
                "page_index": int(target_page),
                "tx": tx,
                "ty": ty,
                "sx": sx,
                "sy": sy,
                "rotation_deg": rotation_deg,
            }
            if page_locked:
                valid_record["page_locked"] = True
            valid_records.append(valid_record)
        if hasattr(large_view, "set_raster_overlay_layers"):
            try:
                large_view.set_raster_overlay_layers(layer_payloads)
            except Exception:
                self._close_unreferenced_overlay_backends(
                    newly_opened_backends,
                    active_backends={id(b) for b in previous_backends},
                )
                raise
            mounted_ids = {
                id(getattr(rt, "backend", None))
                for rt in (
                    getattr(large_view, "_raster_overlay_layers", None) or {}
                ).values()
                if getattr(rt, "backend", None) is not None
            }
            self._close_unreferenced_overlay_backends(
                previous_backends + newly_opened_backends,
                active_backends=mounted_ids,
            )
        self._set_records(valid_records)
        self._sync_doc()

    def sync_pages(self) -> None:
        win = self._window
        large_view = getattr(win, "large_image_view", None)
        base_backend = getattr(win, "large_image_backend", None)
        if (
            large_view is None
            or base_backend is None
            or not hasattr(large_view, "sync_raster_overlay_pages")
        ):
            return
        base_page = int(getattr(base_backend, "get_current_page", lambda: 0)() or 0)
        base_page_count = int(getattr(base_backend, "get_page_count", lambda: 1)() or 1)
        large_view.sync_raster_overlay_pages(
            base_page=int(base_page),
            base_page_count=int(base_page_count),
        )
        state = (
            list(large_view.raster_overlay_layers_state() or [])
            if hasattr(large_view, "raster_overlay_layers_state")
            else []
        )
        if state:
            state_by_id = {
                str(item.get("id") or ""): dict(item)
                for item in state
                if isinstance(item, dict) and str(item.get("id") or "")
            }
            existing_records = self._get_records()
            merged: list[dict] = []
            seen: set[str] = set()
            for rec in existing_records:
                if not isinstance(rec, dict):
                    continue
                rec_id = str(rec.get("id") or "")
                if rec_id and rec_id in state_by_id:
                    updated = dict(state_by_id[rec_id])
                    if bool(rec.get("page_locked", False)):
                        updated["page_locked"] = True
                    merged.append(updated)
                    seen.add(rec_id)
                else:
                    merged.append(dict(rec))
            for item in state:
                if not isinstance(item, dict):
                    continue
                rec_id = str(item.get("id") or "")
                if rec_id and rec_id not in seen:
                    merged.append(dict(item))
                    seen.add(rec_id)
            self._set_records(merged)
