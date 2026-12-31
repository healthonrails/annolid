"""Framework-agnostic data contracts for the Annolid Pretrained Model Zoo."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

MODEL_ZOO_SCHEMA_VERSION = "1.0"

MODEL_WEIGHT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pt",
        ".pth",
        ".onnx",
        ".engine",
        ".mlpackage",
        ".safetensors",
        ".ckpt",
    }
)


def _clean_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip()


def _clean_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple, set)):
        items = [str(part).strip() for part in value]
    else:
        return ()
    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return tuple(deduped)


def _clean_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0.0 else None


def _clean_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


@dataclass(frozen=True)
class ModelZooArtifact:
    """Downloadable or locally stored checkpoint file belonging to a Model Zoo entry."""

    file_name: str
    url: str = ""
    sha256: str | None = None
    md5: str | None = None
    size_mb: float | None = None
    mirror_url: str = ""
    source_type: str = "http"
    note: str = ""
    relative_search_paths: tuple[str, ...] = ()
    local_path: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelZooArtifact:
        sha_val = _clean_str(data.get("sha256")).lower() or None
        md5_val = _clean_str(data.get("md5")).lower() or None
        return cls(
            file_name=_clean_str(data.get("file_name")),
            url=_clean_str(data.get("url")),
            sha256=sha_val,
            md5=md5_val,
            size_mb=_clean_optional_float(data.get("size_mb")),
            mirror_url=_clean_str(data.get("mirror_url")),
            source_type=_clean_str(data.get("source_type"), "http").lower(),
            note=_clean_str(data.get("note")),
            relative_search_paths=_clean_str_tuple(data.get("relative_search_paths")),
            local_path=_clean_str(data.get("local_path")),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "file_name": self.file_name,
            "url": self.url,
            "source_type": self.source_type,
        }
        if self.sha256:
            payload["sha256"] = self.sha256
        if self.md5:
            payload["md5"] = self.md5
        if self.size_mb is not None:
            payload["size_mb"] = round(float(self.size_mb), 2)
        if self.mirror_url:
            payload["mirror_url"] = self.mirror_url
        if self.note:
            payload["note"] = self.note
        if self.relative_search_paths:
            payload["relative_search_paths"] = list(self.relative_search_paths)
        if self.local_path:
            payload["local_path"] = self.local_path
        return payload


@dataclass(frozen=True)
class ModelZooEntry:
    """Metadata describing a pretrained or community model organized by behavioral paradigm."""

    id: str
    name: str
    paradigm: str
    task: str
    backend: str
    species: tuple[str, ...] = ()
    camera_view: str = "any"
    classes: tuple[str, ...] = ()
    training_mode: str = "pretrained_ready"
    summary: str = ""
    fine_tune_guide: str = ""
    recommended_imgsz: int | None = None
    artifacts: tuple[ModelZooArtifact, ...] = ()
    dataset_url: str = ""
    folder_url: str = ""
    preview_image: str = ""
    video_demo_url: str = ""
    docs_path: str = ""
    license: str = ""
    citation: str = ""
    tags: tuple[str, ...] = ()
    origin: str = "builtin"
    local_dir: str | None = None

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        origin: str | None = None,
        local_dir: str | Path | None = None,
    ) -> ModelZooEntry:
        raw_artifacts = data.get("artifacts")
        artifacts: list[ModelZooArtifact] = []
        if isinstance(raw_artifacts, (list, tuple)):
            for item in raw_artifacts:
                if isinstance(item, Mapping):
                    art = ModelZooArtifact.from_dict(item)
                    if art.file_name:
                        artifacts.append(art)
        resolved_origin = (
            _clean_str(origin) if origin else _clean_str(data.get("origin"), "builtin")
        )
        resolved_local_dir = (
            str(local_dir)
            if local_dir is not None
            else (_clean_str(data.get("local_dir")) or None)
        )
        return cls(
            id=_clean_str(data.get("id")),
            name=_clean_str(data.get("name")),
            paradigm=_clean_str(data.get("paradigm"), "General Behavioral Tracking"),
            task=_clean_str(data.get("task"), "instance_segmentation"),
            backend=_clean_str(data.get("backend"), "custom"),
            species=_clean_str_tuple(data.get("species")),
            camera_view=_clean_str(data.get("camera_view"), "any"),
            classes=_clean_str_tuple(data.get("classes")),
            training_mode=_clean_str(data.get("training_mode"), "pretrained_ready"),
            summary=_clean_str(data.get("summary")),
            fine_tune_guide=_clean_str(data.get("fine_tune_guide")),
            recommended_imgsz=_clean_optional_int(data.get("recommended_imgsz")),
            artifacts=tuple(artifacts),
            dataset_url=_clean_str(data.get("dataset_url")),
            folder_url=_clean_str(data.get("folder_url")),
            preview_image=_clean_str(data.get("preview_image")),
            video_demo_url=_clean_str(data.get("video_demo_url")),
            docs_path=_clean_str(data.get("docs_path")),
            license=_clean_str(data.get("license")),
            citation=_clean_str(data.get("citation")),
            tags=_clean_str_tuple(data.get("tags")),
            origin=resolved_origin,
            local_dir=resolved_local_dir,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": MODEL_ZOO_SCHEMA_VERSION,
            "id": self.id,
            "name": self.name,
            "paradigm": self.paradigm,
            "species": list(self.species),
            "camera_view": self.camera_view,
            "task": self.task,
            "backend": self.backend,
            "classes": list(self.classes),
            "training_mode": self.training_mode,
            "summary": self.summary,
            "fine_tune_guide": self.fine_tune_guide,
            "artifacts": [art.to_dict() for art in self.artifacts],
            "tags": list(self.tags),
            "origin": self.origin,
        }
        if self.recommended_imgsz is not None:
            payload["recommended_imgsz"] = int(self.recommended_imgsz)
        if self.dataset_url:
            payload["dataset_url"] = self.dataset_url
        if self.folder_url:
            payload["folder_url"] = self.folder_url
        if self.preview_image:
            payload["preview_image"] = self.preview_image
        if self.video_demo_url:
            payload["video_demo_url"] = self.video_demo_url
        if self.docs_path:
            payload["docs_path"] = self.docs_path
        if self.license:
            payload["license"] = self.license
        if self.citation:
            payload["citation"] = self.citation
        if self.local_dir:
            payload["local_dir"] = self.local_dir
        return payload

    @property
    def searchable_text(self) -> str:
        parts = [
            self.id,
            self.name,
            self.paradigm,
            self.task,
            self.backend,
            self.camera_view,
            self.training_mode,
            self.summary,
            *self.species,
            *self.classes,
            *self.tags,
            *(art.file_name for art in self.artifacts),
        ]
        return " ".join(part for part in parts if part).lower()


@dataclass(frozen=True)
class ModelZooStatus:
    """Resolved installation and local path status for a Model Zoo entry."""

    entry: ModelZooEntry
    installed: bool
    local_paths: tuple[Path, ...] = ()
    missing_files: tuple[str, ...] = ()
    total_size_bytes: int = 0
    verified: bool | None = None
    location_hint: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def primary_weight_path(self) -> Path | None:
        return self.local_paths[0] if self.local_paths else None

    @property
    def total_size_mb(self) -> float:
        return round(self.total_size_bytes / (1024.0 * 1024.0), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.entry.to_dict(),
            "installed": bool(self.installed),
            "local_paths": [str(path) for path in self.local_paths],
            "primary_weight_path": (
                str(self.primary_weight_path)
                if self.primary_weight_path is not None
                else None
            ),
            "missing_files": list(self.missing_files),
            "total_size_bytes": int(self.total_size_bytes),
            "total_size_mb": self.total_size_mb,
            "verified": self.verified,
            "location_hint": self.location_hint,
            "warnings": list(self.warnings),
        }


__all__ = [
    "MODEL_WEIGHT_EXTENSIONS",
    "MODEL_ZOO_SCHEMA_VERSION",
    "ModelZooArtifact",
    "ModelZooEntry",
    "ModelZooStatus",
]
