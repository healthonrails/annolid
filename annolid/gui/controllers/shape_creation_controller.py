"""Controller for new-shape creation, keypoint sequence labeling, and point-polygon binding."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

from qtpy import QtWidgets
from qtpy.QtCore import Qt

from annolid.gui.controllers._binding import WindowControllerBase
from annolid.utils.logger import logger
from annolid.utils.zone_shapes import is_zone_shape_payload

__all__ = ["ShapeCreationController"]


class ShapeCreationController(WindowControllerBase):
    """Coordinate new-shape labeling, keypoint sequences, and overlapping-polygon ownership."""

    def _sync_created_shapes_to_canvas(self, editor: Any, shapes: list[Any]) -> None:
        win = self._window
        canvas = getattr(win, "canvas", None)
        if canvas is None or editor is canvas or not shapes:
            return
        canvas_shapes = getattr(canvas, "shapes", None)
        if not isinstance(canvas_shapes, list):
            return
        added = False
        visible_map = getattr(canvas, "visible", None)
        for shape in shapes:
            if shape not in canvas_shapes:
                canvas_shapes.append(shape)
                added = True
            if isinstance(visible_map, dict):
                visible_map[shape] = True
        if added:
            store_fn = getattr(canvas, "storeShapes", None)
            if callable(store_fn):
                try:
                    store_fn()
                except Exception as exc:
                    logger.debug(
                        "Failed recording canvas backup after tiled shape creation: %s",
                        exc,
                    )

    def _active_editor(self) -> Any:
        fn = getattr(self._window, "_active_shape_editor", None)
        return fn() if callable(fn) else getattr(self._window, "canvas", None)

    def new_shape(self) -> None:
        """Pop-up and give focus to the label editor."""
        win = self._window
        editor = self._active_editor()
        if win.canvas.createMode == "grounding_sam":
            win.labelList.clearSelection()
            shape = (
                win.canvas.shapes[-1]
                if win.canvas.shapes
                and getattr(win.canvas.shapes[-1], "description", None)
                == "grounding_sam"
                else None
            )
            if shape is None:
                shapes = [
                    candidate
                    for candidate in win.canvas.shapes
                    if candidate.description == "grounding_sam"
                ]
                if not shapes:
                    return
                shape = shapes[-1]
            win.addLabel(shape)
            win.actions.editMode.setEnabled(True)
            win.actions.undoLastPoint.setEnabled(False)
            win.actions.undo.setEnabled(True)
            win.setDirty()
        else:
            if self._win_method(
                "_try_apply_keypoint_sequence_labeling",
                self.try_apply_keypoint_sequence_labeling,
            )():
                return
            items = win.uniqLabelList.selectedItems()
            text = None
            if items:
                text = items[0].data(Qt.UserRole)
            flags: dict[str, Any] = {}
            group_id = None
            description = ""
            zone_defaults = getattr(win, "_zone_authoring_defaults", None)
            zone_default_flags: dict[str, Any] = {}
            if isinstance(zone_defaults, dict):
                text = zone_defaults.get("text") or text
                zone_default_flags = dict(zone_defaults.get("flags") or {})
                flags = dict(zone_default_flags)
                group_id = zone_defaults.get("group_id", None)
                description = str(zone_defaults.get("description") or "")
            if str(text or "").strip().lower() == "chamber_1":
                text = ""
            show_popup = (
                bool(zone_defaults) or win._config["display_label_popup"] or not text
            )
            if show_popup:
                previous_text = win.labelDialog.edit.text()
                popup_flags = (
                    {**flags, "zone": True}
                    if isinstance(zone_defaults, dict)
                    else flags
                )
                text, flags, group_id, description = win.labelDialog.popUp(
                    text,
                    flags=popup_flags,
                    group_id=group_id,
                    description=description,
                    show_flags=not bool(zone_defaults),
                )
                if not text:
                    win.labelDialog.edit.setText(previous_text)
                elif isinstance(zone_defaults, dict) and zone_default_flags:
                    # Preserve rich Zone Studio default semantics when the user
                    # accepts the shape as a zone (while respecting unchecking
                    # "Zone type" in the label dialog).
                    is_accepted_zone = bool(
                        flags.get("zone")
                        or str(flags.get("semantic_type") or "").strip().lower()
                        == "zone"
                    )
                    if is_accepted_zone:
                        merged_flags = dict(zone_default_flags)
                        merged_flags.update(flags)
                        if zone_default_flags.get("zone_kind") and (
                            not flags.get("zone_kind")
                            or flags.get("zone_kind") == "custom"
                        ):
                            merged_flags["zone_kind"] = zone_default_flags["zone_kind"]
                        merged_flags["zone_label"] = str(text).strip()
                        flags = merged_flags
            if text and not win.validateLabel(text):
                win.errorMessage(
                    self._tr("Invalid label"),
                    self._tr("Invalid label '{}' with validation type '{}'").format(
                        text, win._config["validate_label"]
                    ),
                )
                text = ""
            if text:
                preselected_polygons = self._win_method(
                    "_collect_preselected_polygons",
                    self.collect_preselected_polygons,
                )(editor)
                win.labelList.clearSelection()
                shapes = editor.setLastLabel(text, flags)
                for shape in shapes:
                    shape.group_id = group_id
                    shape.description = description
                    self._win_method(
                        "_resolve_created_point_polygon_association",
                        self.resolve_created_point_polygon_association,
                    )(
                        shape,
                        editor=editor,
                        preselected_polygons=preselected_polygons,
                    )
                    win.addLabel(shape)
                self._sync_created_shapes_to_canvas(editor, list(shapes or []))
                if (
                    hasattr(win.canvas, "isNegativeFrame")
                    and win.canvas.isNegativeFrame()
                ):
                    if any(
                        not is_zone_shape_payload(
                            {
                                "label": getattr(s, "label", ""),
                                "flags": getattr(s, "flags", {}) or {},
                                "other_data": getattr(s, "other_data", {}) or {},
                                "description": getattr(s, "description", ""),
                            }
                        )
                        for s in shapes
                    ):
                        win.canvas.setNegativeFrame(False)
                if editor is win.canvas and getattr(win.canvas, "shapesBackups", None):
                    win.canvas.shapesBackups[-1] = [s.copy() for s in win.canvas.shapes]
                win.actions.editMode.setEnabled(True)
                win.actions.undoLastPoint.setEnabled(False)
                win.actions.undo.setEnabled(True)
                win.setDirty()
            else:
                editor.undoLastLine()
                if (
                    editor is win.canvas
                    and hasattr(win.canvas, "shapesBackups")
                    and win.canvas.shapesBackups
                ):
                    win.canvas.shapesBackups.pop()

    def try_apply_keypoint_sequence_labeling(self) -> bool:
        win = self._window
        canvas = getattr(win, "canvas", None)
        if canvas is None or getattr(canvas, "createMode", None) != "point":
            return False

        sequencer = getattr(win, "keypoint_sequence_widget", None)
        if sequencer is None or not bool(
            getattr(sequencer, "is_sequence_enabled", lambda: False)()
        ):
            return False

        next_label = getattr(sequencer, "consume_next_label", lambda: None)()
        if not next_label:
            return False

        editor = self._active_editor()
        preselected_polygons = self._win_method(
            "_collect_preselected_polygons",
            self.collect_preselected_polygons,
        )(editor)
        win.labelList.clearSelection()
        shapes = editor.setLastLabel(next_label, {})
        for shape in shapes:
            self._win_method(
                "_resolve_created_point_polygon_association",
                self.resolve_created_point_polygon_association,
            )(
                shape,
                editor=editor,
                preselected_polygons=preselected_polygons,
            )
            win.addLabel(shape)
        self._sync_created_shapes_to_canvas(editor, list(shapes or []))
        if hasattr(canvas, "isNegativeFrame") and canvas.isNegativeFrame():
            canvas.setNegativeFrame(False)
        if editor is canvas and getattr(canvas, "shapesBackups", None):
            canvas.shapesBackups[-1] = [s.copy() for s in canvas.shapes]
        win.actions.editMode.setEnabled(True)
        win.actions.undoLastPoint.setEnabled(False)
        win.actions.undo.setEnabled(True)
        win.setDirty()

        should_auto_save = bool(
            getattr(sequencer, "auto_save_on_click", lambda: False)()
        )
        if should_auto_save and getattr(win, "filename", None):
            try:
                win.saveFile()
            except Exception as exc:
                logger.debug("Failed auto-saving after shape label update: %s", exc)
        return True

    @staticmethod
    def shape_point_xy(point: object) -> tuple[float, float] | None:
        if (
            hasattr(point, "x")
            and hasattr(point, "y")
            and callable(point.x)
            and callable(point.y)
        ):
            try:
                x = float(point.x())
                y = float(point.y())
                return (x, y) if (math.isfinite(x) and math.isfinite(y)) else None
            except Exception:
                return None
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            try:
                x = float(point[0])
                y = float(point[1])
                return (x, y) if (math.isfinite(x) and math.isfinite(y)) else None
            except Exception:
                return None
        return None

    @staticmethod
    def point_in_polygon(
        x: float,
        y: float,
        vertices: list[tuple[float, float]],
    ) -> bool:
        n = len(vertices)
        if n < 3:
            return False
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = vertices[i]
            xj, yj = vertices[j]
            dx = xj - xi
            dy = yj - yi
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq <= 1e-12:
                if math.hypot(x - xi, y - yi) <= 1e-6:
                    return True
            else:
                t = ((x - xi) * dx + (y - yi) * dy) / seg_len_sq
                if 0.0 <= t <= 1.0:
                    proj_x = xi + t * dx
                    proj_y = yi + t * dy
                    if math.hypot(x - proj_x, y - proj_y) <= 1e-4:
                        return True
            if (yi > y) != (yj > y):
                x_intersect = (xj - xi) * (y - yi) / ((yj - yi) + 1e-15) + xi
                if x <= x_intersect:
                    inside = not inside
            j = i
        return inside

    @staticmethod
    def is_zone_shape_object(shape: object) -> bool:
        flags = getattr(shape, "flags", None)
        payload = {
            "label": getattr(shape, "label", ""),
            "description": getattr(shape, "description", ""),
            "flags": flags if isinstance(flags, dict) else {},
        }
        return is_zone_shape_payload(payload)

    def collect_preselected_polygons(self, editor: object) -> list[object]:
        win = self._window
        polygons: list[object] = []
        seen_ids: set[int] = set()
        is_zone_fn = getattr(win, "_is_zone_shape_object", self.is_zone_shape_object)

        def _consider(candidate: object) -> None:
            if candidate is None or id(candidate) in seen_ids:
                return
            stype = str(getattr(candidate, "shape_type", "") or "").strip()
            if stype != "polygon" or is_zone_fn(candidate):
                return
            seen_ids.add(id(candidate))
            polygons.append(candidate)

        label_list = getattr(win, "labelList", None)
        selected_items_fn = getattr(label_list, "selectedItems", None)
        if callable(selected_items_fn):
            try:
                for item in selected_items_fn():
                    shape_fn = getattr(item, "shape", None)
                    if callable(shape_fn):
                        _consider(shape_fn())
            except Exception as exc:
                logger.debug(
                    "Failed collecting selected shapes from labelList: %s", exc
                )

        for surface in (editor, getattr(win, "canvas", None)):
            if surface is None:
                continue
            for cand in list(getattr(surface, "selectedShapes", None) or []):
                _consider(cand)

        return polygons

    def prompt_overlapping_polygon_owner(
        self,
        shape: object,
        containing_entries: list[dict[str, object]],
    ) -> dict[str, object] | None:
        win = self._window
        if getattr(win, "_suppress_overlap_owner_prompt", False):
            return None
        force_prompt = bool(getattr(win, "_force_overlap_owner_prompt", False))
        if not force_prompt:
            if QtWidgets.QApplication.instance() is None:
                return None
            if not isinstance(win, QtWidgets.QWidget) or not win.isVisible():
                return None

        options: list[str] = []
        for idx, entry in enumerate(containing_entries):
            raw_lbl = str(
                entry.get("raw_label") or entry.get("inst_label") or "polygon"
            )
            inst_lbl = str(entry.get("inst_label") or raw_lbl)
            gid = entry.get("group_id")
            if gid is not None:
                display = f"{raw_lbl} (group {gid})"
            elif inst_lbl != raw_lbl:
                display = f"{raw_lbl} [{inst_lbl}]"
            else:
                display = f"{raw_lbl} #{idx + 1}"
            options.append(display)

        kp_name = str(getattr(shape, "label", "") or "keypoint")
        choice, accepted = QtWidgets.QInputDialog.getItem(
            self._parent_widget(),
            "Overlapping Polygon Keypoint",
            f"Select the polygon instance that owns '{kp_name}':",
            options,
            0,
            False,
        )
        if not accepted or not choice:
            return None
        try:
            chosen_idx = options.index(choice)
        except ValueError:
            return None
        return containing_entries[chosen_idx]

    @staticmethod
    def bind_point_to_polygon_entry(
        shape: object,
        entry: dict[str, object],
        *,
        set_instance_flag: bool,
    ) -> None:
        gid = entry.get("group_id")
        if gid is not None and getattr(shape, "group_id", None) is None:
            shape.group_id = gid
        if set_instance_flag:
            inst_label = str(entry.get("inst_label") or "").strip()
            if inst_label:
                flags = getattr(shape, "flags", None)
                updated_flags = dict(flags) if isinstance(flags, dict) else {}
                updated_flags["instance_label"] = inst_label
                raw_label = str(getattr(shape, "label", "") or "").strip()
                if raw_label and "display_label" not in updated_flags:
                    updated_flags["display_label"] = raw_label
                shape.flags = updated_flags

    def resolve_created_point_polygon_association(
        self,
        shape: object,
        *,
        editor: object = None,
        preselected_polygons: list[object] | tuple[object, ...] = (),
    ) -> None:
        win = self._window
        point_xy_fn = getattr(win, "_shape_point_xy", self.shape_point_xy)
        in_poly_fn = getattr(win, "_point_in_polygon", self.point_in_polygon)
        is_zone_fn = getattr(win, "_is_zone_shape_object", self.is_zone_shape_object)
        bind_fn = getattr(
            win, "_bind_point_to_polygon_entry", self.bind_point_to_polygon_entry
        )
        prompt_fn = getattr(
            win,
            "_prompt_overlapping_polygon_owner",
            self.prompt_overlapping_polygon_owner,
        )

        stype = str(getattr(shape, "shape_type", "") or "").strip() or "point"
        raw_pts = getattr(shape, "points", None)
        if (
            stype != "point"
            or not isinstance(raw_pts, (list, tuple))
            or len(raw_pts) != 1
        ):
            return
        xy = point_xy_fn(raw_pts[0])
        if xy is None:
            return
        px, py = xy

        if getattr(shape, "group_id", None) is not None:
            return
        raw_kp_label = str(getattr(shape, "label", "") or "").strip()
        if ":" in raw_kp_label:
            return
        raw_flags = getattr(shape, "flags", None)
        if (
            isinstance(raw_flags, dict)
            and str(raw_flags.get("instance_label") or "").strip()
        ):
            return

        raw_shapes = getattr(editor, "shapes", None)
        if not isinstance(raw_shapes, (list, tuple)):
            raw_shapes = getattr(getattr(win, "canvas", None), "shapes", None)
        if not isinstance(raw_shapes, (list, tuple)) or not raw_shapes:
            return

        base_counts: Counter[str] = Counter()
        poly_raw: list[
            tuple[object, str, str, object, bool, list[tuple[float, float]]]
        ] = []
        for cand in raw_shapes:
            if cand is shape or is_zone_fn(cand):
                continue
            if str(getattr(cand, "shape_type", "") or "").strip() != "polygon":
                continue
            cand_pts = getattr(cand, "points", None) or []
            verts = [pt_xy for pt in cand_pts if (pt_xy := point_xy_fn(pt)) is not None]
            if len(verts) < 3:
                continue
            c_label = str(getattr(cand, "label", "") or "").strip()
            c_flags = getattr(cand, "flags", None)
            explicit_inst = (
                str(c_flags.get("instance_label") or "").strip()
                if isinstance(c_flags, dict)
                else ""
            )
            base_inst = explicit_inst or (
                c_label[:-5] if c_label.endswith("_mask") else c_label
            )
            if not base_inst:
                continue
            base_counts[base_inst] += 1
            poly_raw.append(
                (
                    cand,
                    c_label,
                    base_inst,
                    getattr(cand, "group_id", None),
                    bool(explicit_inst),
                    verts,
                )
            )

        if not poly_raw:
            return

        used_inst_labels: set[str] = set()
        dup_ordinals: Counter[str] = Counter()
        poly_entries: list[dict[str, object]] = []
        for cand, c_label, base_inst, c_gid, has_explicit, verts in poly_raw:
            inst_label = base_inst
            if base_counts[base_inst] > 1 and not has_explicit:
                gid_str = str(c_gid).strip() if c_gid is not None else ""
                if not gid_str or f"{base_inst}_{gid_str}" in used_inst_labels:
                    ordinal = dup_ordinals[base_inst]
                    while f"{base_inst}_{ordinal}" in used_inst_labels:
                        ordinal += 1
                    dup_ordinals[base_inst] = ordinal + 1
                    gid_str = str(ordinal)
                inst_label = f"{base_inst}_{gid_str}"
            used_inst_labels.add(inst_label)
            poly_entries.append(
                {
                    "shape": cand,
                    "raw_label": c_label or base_inst,
                    "inst_label": inst_label,
                    "group_id": c_gid,
                    "has_explicit_inst": has_explicit,
                    "vertices": verts,
                }
            )

        containing = [
            entry
            for entry in poly_entries
            if in_poly_fn(px, py, entry["vertices"])  # type: ignore[arg-type]
        ]
        if not containing:
            return

        multi_poly_scene = len(poly_entries) >= 2
        if len(containing) == 1:
            sole = containing[0]
            if (
                multi_poly_scene
                or sole.get("group_id") is not None
                or bool(sole.get("has_explicit_inst"))
            ):
                bind_fn(
                    shape,
                    sole,
                    set_instance_flag=(
                        multi_poly_scene or bool(sole.get("has_explicit_inst"))
                    ),
                )
            return

        # Overlapping (>= 2) polygons contain this point:
        preselected_matches = [
            entry
            for entry in containing
            if any(entry["shape"] is sel for sel in preselected_polygons)
        ]
        if len(preselected_matches) == 1:
            bind_fn(shape, preselected_matches[0], set_instance_flag=True)
            return

        # Prefix match against containing polygon labels/instance_labels:
        lower_kp = raw_kp_label.lower()
        prefix_matches: list[dict[str, object]] = []
        for entry in containing:
            for token in {
                str(entry.get("inst_label") or "").strip(),
                str(entry.get("raw_label") or "").strip(),
            }:
                if (
                    token
                    and len(raw_kp_label) > len(token)
                    and lower_kp.startswith(token.lower())
                    and raw_kp_label[len(token)] in "_-:| "
                ):
                    prefix_matches.append(entry)
                    break
        if len(prefix_matches) == 1:
            bind_fn(shape, prefix_matches[0], set_instance_flag=True)
            return

        # Unique missing landmark among containing polygons:
        norm_kp = raw_kp_label.lower()
        if norm_kp:
            owned_by_inst: dict[str, set[str]] = {
                str(entry["inst_label"]): set() for entry in containing
            }
            gid_to_inst: dict[str, str | None] = {}
            for entry in poly_entries:
                if entry.get("group_id") is None:
                    continue
                gkey = str(entry["group_id"]).strip()
                if gkey not in gid_to_inst:
                    gid_to_inst[gkey] = str(entry["inst_label"])
                elif gid_to_inst[gkey] != str(entry["inst_label"]):
                    gid_to_inst[gkey] = None

            for other in raw_shapes:
                if other is shape or is_zone_fn(other):
                    continue
                o_type = str(getattr(other, "shape_type", "") or "").strip() or "point"
                o_pts = getattr(other, "points", None)
                if (
                    o_type != "point"
                    or not isinstance(o_pts, (list, tuple))
                    or len(o_pts) != 1
                ):
                    continue
                o_xy = point_xy_fn(o_pts[0])
                if o_xy is None:
                    continue
                o_lbl = str(getattr(other, "label", "") or "").strip()
                o_flags = getattr(other, "flags", None)
                o_disp = (
                    str(o_flags.get("display_label") or "").strip()
                    if isinstance(o_flags, dict)
                    else ""
                )
                o_inst = (
                    str(o_flags.get("instance_label") or "").strip()
                    if isinstance(o_flags, dict)
                    else ""
                )
                o_kp = o_disp or (o_lbl.split(":", 1)[1] if ":" in o_lbl else o_lbl)
                if ":" in o_lbl and not o_inst:
                    o_inst = o_lbl.split(":", 1)[0]
                if not o_inst and getattr(other, "group_id", None) is not None:
                    mapped = gid_to_inst.get(str(getattr(other, "group_id")).strip())
                    if mapped:
                        o_inst = mapped
                if not o_inst:
                    o_cont = [
                        entry
                        for entry in poly_entries
                        if in_poly_fn(
                            o_xy[0],
                            o_xy[1],
                            entry["vertices"],  # type: ignore[arg-type]
                        )
                    ]
                    if len(o_cont) == 1:
                        o_inst = str(o_cont[0]["inst_label"])
                if o_inst in owned_by_inst and o_kp.strip():
                    owned_by_inst[o_inst].add(o_kp.strip().lower())

            missing_entries = [
                entry
                for entry in containing
                if norm_kp not in owned_by_inst.get(str(entry["inst_label"]), set())
            ]
            if len(missing_entries) == 1:
                bind_fn(shape, missing_entries[0], set_instance_flag=True)
                return

        chosen = prompt_fn(shape, containing)
        if chosen is not None:
            bind_fn(shape, chosen, set_instance_flag=True)
