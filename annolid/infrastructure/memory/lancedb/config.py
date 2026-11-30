from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    token = raw.strip().lower()
    if token in {"1", "true", "yes", "y", "on"}:
        return True
    if token in {"0", "false", "no", "n", "off"}:
        return False
    logger.warning(
        "Invalid boolean value %r for %s; using default %s.",
        raw,
        name,
        default,
    )
    return default


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid integer value %r for %s; using default %s.",
            raw,
            name,
            default,
        )
        return default
    return max(minimum, parsed)


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid float value %r for %s; using default %s.",
            raw,
            name,
            default,
        )
        return default
    if not math.isfinite(parsed):
        logger.warning(
            "Non-finite float value %r for %s; using default %s.",
            raw,
            name,
            default,
        )
        return default
    return max(minimum, parsed)


@dataclass
class LanceDBConfig:
    enabled: bool
    db_path: Path
    embedding_provider: str
    embedding_model: str
    vector_dim: int
    vector_weight: float
    bm25_weight: float
    rerank_provider: str

    @classmethod
    def from_env(cls) -> "LanceDBConfig":
        db_path_str = (
            os.getenv("ANNOLID_MEMORY_LANCEDB_PATH", "").strip()
            or "~/.annolid/memory/lancedb"
        )
        db_path = Path(db_path_str).expanduser()

        return cls(
            enabled=_env_bool("ANNOLID_MEMORY_ENABLED", True),
            db_path=db_path,
            embedding_provider=(
                os.getenv("ANNOLID_MEMORY_EMBEDDING_PROVIDER", "").strip() or "jina"
            ),
            embedding_model=(
                os.getenv("ANNOLID_MEMORY_EMBEDDING_MODEL", "").strip()
                or "jina-embeddings-v3"
            ),
            vector_dim=_env_int("ANNOLID_MEMORY_VECTOR_DIM", 1024, minimum=1),
            vector_weight=_env_float("ANNOLID_MEMORY_VECTOR_WEIGHT", 0.65, minimum=0.0),
            bm25_weight=_env_float("ANNOLID_MEMORY_BM25_WEIGHT", 0.35, minimum=0.0),
            rerank_provider=(
                os.getenv("ANNOLID_MEMORY_RERANK_PROVIDER", "").strip() or "none"
            ),
        )
