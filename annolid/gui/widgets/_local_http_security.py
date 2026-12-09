"""Shared loopback CORS origin validation for embedded local HTTP viewer servers."""

from __future__ import annotations

from typing import Optional
from urllib.parse import urlparse


def allowed_loopback_cors_origin(
    origin: str, server_port: Optional[int]
) -> Optional[str]:
    """Allow CORS only for exact loopback origins matching this local server."""
    raw = str(origin or "").strip()
    if not raw:
        return None
    try:
        parsed = urlparse(raw)
    except Exception:
        return None
    if parsed.scheme.lower() != "http":
        return None
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        return None
    host = str(parsed.hostname or "").strip().lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return None
    if server_port is not None and server_port > 0:
        try:
            if parsed.port != int(server_port):
                return None
        except ValueError:
            return None
    return f"{parsed.scheme.lower()}://{parsed.netloc}"


__all__ = ["allowed_loopback_cors_origin"]
