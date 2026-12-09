"""Service-layer workspace settings memory adapter."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from annolid.domain.memory.scopes import MemoryCategory, MemoryScope, MemorySource
from annolid.domain.memory.settings_model import SettingsProfile, SettingsSnapshot
from annolid.services.memory.registry import get_memory_service, get_retrieval_service

logger = logging.getLogger(__name__)


class WorkspaceMemoryAdapter:
    """Adapter for Annolid workspace-level settings memory."""

    def __init__(self, workspace_id: str):
        self.workspace_id = workspace_id

    def _memory_service(self):
        return get_memory_service()

    def _retrieval_service(self):
        return get_retrieval_service()

    def store_settings_snapshot(
        self,
        description: str,
        settings_dict: Dict[str, Any],
        context: Optional[str] = None,
    ) -> Optional[str]:
        """Stores a recoverable settings snapshot summary for the workspace."""
        service = self._memory_service()
        if not service:
            return None

        metadata: Dict[str, Any] = {"settings": settings_dict}
        if context:
            metadata["context"] = context

        return service.store_memory(
            text=description,
            scope=MemoryScope.workspace(self.workspace_id),
            category=MemoryCategory.SETTING,
            source=MemorySource.SETTINGS,
            importance=0.6,
            metadata=metadata,
            dedupe=True,
        )

    def retrieve_settings_snapshots(
        self, query: str = "", top_k: int = 5
    ) -> List[SettingsSnapshot]:
        """Retrieves past settings snapshots relevant to the query."""
        retrieval = self._retrieval_service()
        if not retrieval:
            return []

        hits = retrieval.search_memory(
            query=query,
            top_k=top_k,
            scope=MemoryScope.workspace(self.workspace_id),
            filters={"category": MemoryCategory.SETTING},
        )

        snapshots = []
        for hit in hits:
            settings_data = hit.metadata.get("settings", {})
            snapshot = SettingsSnapshot(
                id=hit.id,
                description=hit.text,
                settings=settings_data,
                timestamp_ms=hit.timestamp_ms,
                context=hit.metadata.get("context"),
                tags=hit.tags,
            )
            snapshots.append(snapshot)

        return snapshots

    def store_settings_profile(self, profile: SettingsProfile) -> Optional[str]:
        """Stores a typed settings profile for later reuse."""
        service = self._memory_service()
        if not service:
            return None

        profile.validate()
        metadata = {
            "profile_type": "settings_profile",
            "settings_profile": profile.to_dict(),
            "settings": profile.settings,
            "context": profile.context,
        }
        description = f"Settings profile '{profile.name}' for {profile.workflow}"
        memory_id = service.store_memory(
            text=description,
            scope=MemoryScope.workspace(self.workspace_id),
            category=MemoryCategory.SETTING,
            source=MemorySource.SETTINGS,
            importance=0.7,
            tags=profile.tags,
            metadata=metadata,
            dedupe=True,
        )
        return memory_id

    def retrieve_settings_profiles(
        self,
        query: str = "",
        top_k: int = 10,
        workflow: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> List[SettingsProfile]:
        retrieval = self._retrieval_service()
        if not retrieval:
            return []

        hits = retrieval.search_memory(
            query=query,
            top_k=top_k,
            scope=MemoryScope.workspace(self.workspace_id),
            filters={"category": MemoryCategory.SETTING},
        )
        profiles: List[SettingsProfile] = []
        for hit in hits:
            payload = hit.metadata.get("settings_profile")
            if not isinstance(payload, dict):
                continue
            try:
                profile = SettingsProfile.from_dict(payload)
            except Exception:
                continue
            profile.id = hit.id
            if workflow and profile.workflow != workflow:
                continue
            if project_id and profile.project_id != project_id:
                continue
            profiles.append(profile)
        return profiles

    def delete_settings_profile(self, profile_id: str) -> bool:
        """Delete a stored settings profile by its memory record ID."""
        cleaned_id = str(profile_id or "").strip()
        if not cleaned_id:
            return False
        service = self._memory_service()
        if not service or not callable(getattr(service, "delete_memory", None)):
            return False
        return bool(service.delete_memory(cleaned_id))


__all__ = ["WorkspaceMemoryAdapter"]
