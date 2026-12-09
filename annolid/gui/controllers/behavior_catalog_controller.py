"""Controller for project behavior catalog CRUD, UI sync, and schema persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from annolid.core.behavior.catalog import (
    behavior_catalog_entries,
    delete_behavior_definition,
    find_behavior,
    normalize_behavior_code,
    update_behavior_definition,
    upsert_behavior_definition,
)
from annolid.domain import (
    DEFAULT_SCHEMA_FILENAME,
    save_behavior_spec,
)
from annolid.utils.logger import logger

__all__ = ["BehaviorCatalogController"]


class BehaviorCatalogController:
    """Coordinate project behavior catalog synchronization, CRUD, and persistence."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def save_path(self) -> Path:
        win = self._window
        target_path = getattr(win, "project_schema_path", None)
        if target_path is not None:
            return Path(target_path)
        project_root = None
        try:
            project_controller = getattr(win, "project_controller", None)
            if project_controller is not None:
                project_root = project_controller.get_current_project_path()
        except Exception:
            project_root = None
        if project_root is not None:
            return Path(project_root) / DEFAULT_SCHEMA_FILENAME
        video_file = str(getattr(win, "video_file", "") or "").strip()
        if video_file:
            return Path(video_file).with_suffix("") / DEFAULT_SCHEMA_FILENAME
        return Path.cwd() / DEFAULT_SCHEMA_FILENAME

    def refresh_views(self) -> None:
        win = self._window
        schema = getattr(win, "project_schema", None)
        behavior_controller = getattr(win, "behavior_controller", None)
        if behavior_controller is not None:
            try:
                behavior_controller.configure_from_schema(schema)
            except Exception as exc:
                logger.debug(
                    "Failed configuring behavior controller from project schema: %s",
                    exc,
                    exc_info=True,
                )
        try:
            populate = getattr(win, "_populate_behavior_controls_from_schema", None)
            if callable(populate):
                populate(schema)
        except Exception as exc:
            logger.debug(
                "Failed populating behavior controls from project schema: %s",
                exc,
                exc_info=True,
            )
        try:
            sync_flags = getattr(win, "_sync_behavior_flags_from_schema", None)
            if callable(sync_flags):
                sync_flags(schema)
        except Exception as exc:
            logger.debug(
                "Failed syncing behavior flags from project schema: %s",
                exc,
                exc_info=True,
            )
        try:
            update_modifiers = getattr(
                win, "_update_modifier_controls_for_behavior", None
            )
            if callable(update_modifiers):
                update_modifiers(getattr(win, "event_type", None))
        except Exception as exc:
            logger.debug(
                "Failed updating modifier controls for active behavior: %s",
                exc,
                exc_info=True,
            )
        timeline_panel = getattr(win, "timeline_panel", None)
        if timeline_panel is not None:
            try:
                timeline_panel.refresh_behavior_catalog()
            except Exception as exc:
                logger.debug(
                    "Failed refreshing timeline panel behavior catalog: %s",
                    exc,
                    exc_info=True,
                )
        try:
            refresh_overlay = getattr(win, "_refresh_behavior_overlay", None)
            if callable(refresh_overlay):
                refresh_overlay()
        except Exception as exc:
            logger.debug(
                "Failed refreshing behavior overlay: %s",
                exc,
                exc_info=True,
            )

    def entries(self) -> List[Dict[str, Any]]:
        return behavior_catalog_entries(getattr(self._window, "project_schema", None))

    def entry_for_code(self, code: str) -> Dict[str, Any]:
        target = find_behavior(getattr(self._window, "project_schema", None), code)
        if target is None:
            return {}
        return {
            "code": target.code,
            "name": target.name,
            "description": target.description or "",
            "category_id": target.category_id or "",
            "modifier_ids": list(target.modifier_ids or []),
            "key_binding": target.key_binding or "",
            "is_state": bool(target.is_state),
            "exclusive_with": list(target.exclusive_with or []),
            "color": getattr(target, "color", None) or "",
        }

    def sync_from_ui(self, *, save: bool = True) -> Dict[str, Any]:
        win = self._window
        schema = getattr(win, "project_schema", None)
        if schema is None:
            return {"ok": False, "error": "No project schema is loaded."}

        candidate_names: List[str] = []
        flag_widget = getattr(win, "flag_widget", None)
        if flag_widget is not None:
            try:
                candidate_names.extend(list(flag_widget.behavior_names()))
            except Exception as exc:
                logger.debug(
                    "Failed reading behavior names from flag widget: %s",
                    exc,
                    exc_info=True,
                )
        timeline_panel = getattr(win, "timeline_panel", None)
        if timeline_panel is not None:
            try:
                candidate_names.extend(
                    list(timeline_panel._timeline_behavior_catalog())
                )
            except Exception as exc:
                logger.debug(
                    "Failed reading behavior catalog from timeline panel: %s",
                    exc,
                    exc_info=True,
                )
        behavior_controller = getattr(win, "behavior_controller", None)
        if behavior_controller is not None:
            try:
                candidate_names.extend(
                    list(getattr(behavior_controller, "behavior_names", []) or [])
                )
            except Exception as exc:
                logger.debug(
                    "Failed reading behavior names from behavior controller: %s",
                    exc,
                    exc_info=True,
                )
        try:
            candidate_names.extend(
                [
                    str(behavior.code)
                    for behavior in getattr(schema, "behaviors", [])
                    if getattr(behavior, "code", "")
                ]
            )
        except Exception as exc:
            logger.debug(
                "Failed collecting behavior codes from project schema: %s",
                exc,
                exc_info=True,
            )

        unique_codes: List[str] = []
        for candidate in candidate_names:
            normalized = normalize_behavior_code(candidate)
            if normalized and normalized not in unique_codes:
                unique_codes.append(normalized)

        updated_schema = schema
        created_codes: List[str] = []
        for code in unique_codes:
            if find_behavior(updated_schema, code) is not None:
                continue
            updated_schema, ok, _message = upsert_behavior_definition(
                updated_schema,
                code=code,
                name=code,
                replace_existing=False,
            )
            if ok:
                created_codes.append(code)

        refresh_fn = getattr(win, "_refresh_behavior_catalog_views", self.refresh_views)
        entries_fn = getattr(win, "behavior_catalog_entries", self.entries)
        save_fn = getattr(win, "save_behavior_catalog", self.save_catalog)

        if created_codes:
            win.project_schema = updated_schema
            refresh_fn()

        payload: Dict[str, Any] = {
            "ok": True,
            "created_count": len(created_codes),
            "created_codes": created_codes,
            "behavior_catalog": entries_fn(),
        }
        if save and created_codes:
            save_result = save_fn()
            payload["saved"] = bool(save_result.get("ok", False))
            if not save_result.get("ok", False):
                payload["save_error"] = save_result.get("error")
            else:
                payload["path"] = save_result.get("path")
        else:
            payload["saved"] = False
        return payload

    def list_catalog(self) -> Dict[str, Any]:
        win = self._window
        schema = getattr(win, "project_schema", None)
        entries_fn = getattr(win, "behavior_catalog_entries", self.entries)
        entries = entries_fn()
        return {
            "ok": True,
            "count": len(entries),
            "behavior_catalog": entries,
            "project_schema_path": str(getattr(win, "project_schema_path", "") or ""),
            "behavior_codes": [
                str(item.get("code") or "").strip()
                for item in entries
                if str(item.get("code") or "").strip()
            ],
            "behavior_names": [
                str(item.get("name") or "").strip()
                for item in entries
                if str(item.get("name") or "").strip()
            ],
            "project_loaded": bool(schema is not None),
        }

    def save_catalog(self) -> Dict[str, Any]:
        win = self._window
        schema = getattr(win, "project_schema", None)
        if schema is None:
            return {"ok": False, "error": "No project schema is loaded."}
        save_path_fn = getattr(win, "_behavior_catalog_save_path", self.save_path)
        refresh_fn = getattr(win, "_refresh_behavior_catalog_views", self.refresh_views)
        entries_fn = getattr(win, "behavior_catalog_entries", self.entries)
        target_path = save_path_fn()
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            save_behavior_spec(schema, target_path)
            win.project_schema_path = target_path
            refresh_fn()
            return {
                "ok": True,
                "path": str(target_path),
                "rows": len(schema.behaviors),
                "behavior_catalog": entries_fn(),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def create_item(
        self,
        *,
        code: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        category_id: Optional[str] = None,
        modifier_ids: Optional[List[str]] = None,
        key_binding: Optional[str] = None,
        is_state: Optional[bool] = None,
        exclusive_with: Optional[List[str]] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        win = self._window
        schema = getattr(win, "project_schema", None)
        if schema is None:
            return {"ok": False, "error": "No project schema is loaded."}
        updated_schema, ok, message = upsert_behavior_definition(
            schema,
            code=code,
            name=name,
            description=description,
            category_id=category_id,
            modifier_ids=modifier_ids,
            key_binding=key_binding,
            is_state=is_state,
            exclusive_with=exclusive_with,
        )
        if not ok:
            return {"ok": False, "error": message}
        win.project_schema = updated_schema
        refresh_fn = getattr(win, "_refresh_behavior_catalog_views", self.refresh_views)
        entry_fn = getattr(win, "_behavior_catalog_entry_for_code", self.entry_for_code)
        save_fn = getattr(win, "save_behavior_catalog", self.save_catalog)
        refresh_fn()
        payload: Dict[str, Any] = {
            "ok": True,
            "message": message,
            "behavior": entry_fn(code),
        }
        if save:
            save_result = save_fn()
            payload["saved"] = bool(save_result.get("ok", False))
            if not save_result.get("ok", False):
                payload["save_error"] = save_result.get("error")
            else:
                payload["path"] = save_result.get("path")
        return payload

    def update_item(
        self,
        *,
        code: str,
        updates: Dict[str, Any],
        save: bool = True,
    ) -> Dict[str, Any]:
        win = self._window
        schema = getattr(win, "project_schema", None)
        if schema is None:
            return {"ok": False, "error": "No project schema is loaded."}
        updated_schema, ok, message = update_behavior_definition(
            schema,
            code=code,
            updates=updates,
        )
        if not ok:
            return {"ok": False, "error": message}
        win.project_schema = updated_schema
        refresh_fn = getattr(win, "_refresh_behavior_catalog_views", self.refresh_views)
        entry_fn = getattr(win, "_behavior_catalog_entry_for_code", self.entry_for_code)
        save_fn = getattr(win, "save_behavior_catalog", self.save_catalog)
        refresh_fn()
        payload: Dict[str, Any] = {
            "ok": True,
            "message": message,
            "behavior": entry_fn(code),
        }
        if save:
            save_result = save_fn()
            payload["saved"] = bool(save_result.get("ok", False))
            if not save_result.get("ok", False):
                payload["save_error"] = save_result.get("error")
            else:
                payload["path"] = save_result.get("path")
        return payload

    def delete_item(
        self,
        *,
        code: str,
        save: bool = True,
    ) -> Dict[str, Any]:
        win = self._window
        schema = getattr(win, "project_schema", None)
        if schema is None:
            return {"ok": False, "error": "No project schema is loaded."}
        target_behavior = find_behavior(schema, code)
        if target_behavior is None:
            return {"ok": False, "error": f"Behavior '{code}' not found."}
        updated_schema, ok, message = delete_behavior_definition(schema, code=code)
        if not ok:
            return {"ok": False, "error": message}
        win.project_schema = updated_schema
        try:
            if hasattr(win, "pinned_flags"):
                pinned_flags = dict(getattr(win, "pinned_flags", {}) or {})
                if target_behavior.code in pinned_flags:
                    pinned_flags.pop(target_behavior.code, None)
                    load_flags = getattr(win, "loadFlags", None)
                    if callable(load_flags):
                        load_flags(pinned_flags)
                    else:
                        win.pinned_flags = pinned_flags
        except Exception as exc:
            logger.debug(
                "Failed removing deleted behavior '%s' from pinned flags: %s",
                target_behavior.code,
                exc,
                exc_info=True,
            )
        refresh_fn = getattr(win, "_refresh_behavior_catalog_views", self.refresh_views)
        save_fn = getattr(win, "save_behavior_catalog", self.save_catalog)
        refresh_fn()
        payload: Dict[str, Any] = {
            "ok": True,
            "message": message,
            "code": target_behavior.code,
        }
        if save:
            save_result = save_fn()
            payload["saved"] = bool(save_result.get("ok", False))
            if not save_result.get("ok", False):
                payload["save_error"] = save_result.get("error")
            else:
                payload["path"] = save_result.get("path")
        return payload
