from __future__ import annotations

import atexit
import json
import mimetypes
import shutil
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlparse

from annolid.gui.widgets._local_http_security import (
    allowed_loopback_cors_origin as _allowed_threejs_cors_origin,
)
from annolid.utils.logger import logger

_THREEJS_HTTP_SERVER: Optional[ThreadingHTTPServer] = None
_THREEJS_HTTP_PORT: Optional[int] = None
_THREEJS_HTTP_THREAD: Optional[threading.Thread] = None
_THREEJS_HTTP_LOCK = threading.Lock()
_THREEJS_HTTP_TOKENS: dict[str, Path] = {}
_THREEJS_HTTP_TOKEN_ASSET_ROOTS: dict[str, dict[str, Path]] = {}
_THREEJS_HTTP_ASSET_CACHE: dict[str, tuple[int, bytes]] = {}
_THREEJS_HTTP_TOKEN_CREATED_AT: dict[str, float] = {}
_THREEJS_HTTP_MAX_TOKENS = 512
_THREEJS_HTTP_TOKEN_TTL_SECONDS = 6 * 60 * 60
_THREEJS_ALLOWED_ASSETS = frozenset(
    {
        "annolid_3d_loaders.js",
        "annolid_threejs_viewer.js",
        "annolid_threejs_viewer.css",
        "annolid_threejs_runtime.js",
        "annolid_threejs_css2d.js",
        "annolid_shaders.js",
        "annolid_gaussian_splats.js",
        "three.core.min.js",
        "three.module.min.js",
        "three_orbit_controls.min.js",
        "three_room_environment.min.js",
        "three_css2d_renderer.min.js",
        "lil-gui.esm.min.js",
        "points_3d.html",
        "two_mice.html",
        "fly_brain_mouse.html",
        "two_mice_scene.js",
        "two_mice_model.js",
        "two_mice_arenas.js",
        "two_mice_simulation.js",
        "two_mice_control.js",
        "two_mice_fly_brain.js",
        "mouse_mujoco_viewer_bridge.js",
        "rat_ncap.html",
        "rat_ncap_scene.js",
        "rat_ncap_circuit.js",
        "rat_ncap_model.js",
        "rat_v2_skin.glb",
        "rat_blackhooded.jpg",
        "rat_cinnamon.jpg",
        "rat_gray.jpg",
        "swarm_visualizer.html",
        "parser.worker.js",
    }
)

# Global Swarm State for 3D Visualizer
_SWARM_STATE: dict[str, dict[str, Any]] = {}
_SWARM_STATE_LOCK = threading.Lock()
_SWARM_STATE_MAX_NODES = 256
_CLIENT_DISCONNECT_ERRORS = (
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
    OSError,
)
_EXTRA_MODEL_MIME_TYPES = {
    ".stl": "model/stl",
    ".obj": "model/obj",
    ".mtl": "model/mtl",
    ".ply": "model/ply",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".json": "application/json",
    ".csv": "text/csv; charset=utf-8",
    ".xyz": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tga": "image/x-tga",
    ".ktx2": "image/ktx2",
    ".dds": "image/vnd-ms.dds",
    ".bin": "application/octet-stream",
}


def update_swarm_node(
    node_id: str,
    status: str,
    task: str,
    thinking: str = "",
    output: str = "",
    parent: str = "",
    turn_latency_ms: float | None = None,
) -> None:
    """Update the status, current task, thinking, and output of a specific swarm agent node."""
    with _SWARM_STATE_LOCK:
        if node_id in _SWARM_STATE:
            del _SWARM_STATE[node_id]
        elif len(_SWARM_STATE) >= _SWARM_STATE_MAX_NODES:
            oldest_key = next(iter(_SWARM_STATE))
            _SWARM_STATE.pop(oldest_key, None)
        _SWARM_STATE[node_id] = {
            "status": status,
            "task": task,
            "thinking": thinking,
            "output": output,
            "parent": parent,
            "turn_latency_ms": turn_latency_ms,
        }


def clear_swarm_state() -> None:
    """Reset the global swarm state."""
    global _SWARM_STATE
    with _SWARM_STATE_LOCK:
        _SWARM_STATE = {}


def get_swarm_state() -> dict[str, dict[str, Any]]:
    """Get a copy of the current swarm state."""
    with _SWARM_STATE_LOCK:
        return {k: dict(v) for k, v in _SWARM_STATE.items()}


_THREEJS_ALLOWED_MODEL_SUFFIXES = frozenset(
    {
        ".stl",
        ".obj",
        ".mtl",
        ".ply",
        ".json",
        ".glb",
        ".gltf",
        ".bin",
        ".csv",
        ".xyz",
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".gif",
        ".webp",
        ".tga",
        ".ktx2",
        ".dds",
    }
)


def _prune_threejs_http_tokens(*, now_ts: float | None = None) -> None:
    now = float(now_ts if now_ts is not None else time.time())
    expired = [
        token
        for token, created_at in _THREEJS_HTTP_TOKEN_CREATED_AT.items()
        if (now - float(created_at)) > _THREEJS_HTTP_TOKEN_TTL_SECONDS
    ]
    for token in expired:
        _THREEJS_HTTP_TOKEN_CREATED_AT.pop(token, None)
        _THREEJS_HTTP_TOKENS.pop(token, None)
        _THREEJS_HTTP_TOKEN_ASSET_ROOTS.pop(token, None)
    if len(_THREEJS_HTTP_TOKENS) <= _THREEJS_HTTP_MAX_TOKENS:
        return
    oldest = sorted(
        _THREEJS_HTTP_TOKEN_CREATED_AT.items(),
        key=lambda kv: float(kv[1]),
    )
    to_remove = len(_THREEJS_HTTP_TOKENS) - _THREEJS_HTTP_MAX_TOKENS
    for token, _created_at in oldest[:to_remove]:
        _THREEJS_HTTP_TOKEN_CREATED_AT.pop(token, None)
        _THREEJS_HTTP_TOKENS.pop(token, None)
        _THREEJS_HTTP_TOKEN_ASSET_ROOTS.pop(token, None)


def _threejs_asset_path(filename: str) -> Optional[Path]:
    try:
        root = (Path(__file__).resolve().parents[1] / "assets" / "threejs").resolve()
        candidate = (root / filename).resolve()
        if candidate.parent != root:
            return None
        if candidate.exists() and candidate.is_file():
            return candidate
    except Exception:
        return None
    return None


class _ThreeJsHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 64
    daemon_threads = True


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    raw = str(if_none_match or "").strip()
    if not raw:
        return False
    if raw == "*":
        return True
    candidates = [part.strip() for part in raw.split(",") if part.strip()]
    return etag in candidates or etag.removeprefix("W/") in [
        cand.removeprefix("W/") for cand in candidates
    ]


def _parse_byte_range(
    range_header: str | None, file_size: int
) -> tuple[int, int] | None | str:
    """Parse a single HTTP ``Range: bytes=...`` header.

    Returns:
      - ``None`` when no Range header is present (serve full 200 OK).
      - ``(start, end)`` inclusive byte range for a valid 206 Partial Content response.
      - ``"invalid"`` when the range cannot be satisfied (416).
    """
    if not range_header:
        return None
    spec = str(range_header).strip()
    if not spec.lower().startswith("bytes="):
        return None
    range_spec = spec[len("bytes=") :].strip()
    if not range_spec or "," in range_spec:
        # Multi-range responses are uncommon for binary 3D assets; fall back to full response.
        return None
    if "-" not in range_spec or file_size <= 0:
        return "invalid"
    start_str, end_str = range_spec.split("-", 1)
    start_str = start_str.strip()
    end_str = end_str.strip()
    try:
        if not start_str:
            # Suffix range: bytes=-N
            suffix_len = int(end_str)
            if suffix_len <= 0:
                return "invalid"
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str else (file_size - 1)
            if start < 0 or start >= file_size or end < start:
                return "invalid"
            end = min(end, file_size - 1)
    except ValueError:
        return "invalid"
    return (start, end)


class _ThreeJsRequestHandler(BaseHTTPRequestHandler):
    server_version = "AnnolidThreeJsServer/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:  # noqa: D401
        return

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        headers = getattr(self, "headers", None)
        origin = headers.get("Origin", "") if headers is not None else ""
        server_port = getattr(getattr(self, "server", None), "server_port", None)
        if server_port is None:
            server_port = _THREEJS_HTTP_PORT
        allowed_origin = _allowed_threejs_cors_origin(origin, server_port)
        if allowed_origin:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Vary", "Origin")

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve(send_body=False)

    def do_GET(self) -> None:  # noqa: N802
        self._serve(send_body=True)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._send_security_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range, Content-Type")
        self.send_header(
            "Access-Control-Expose-Headers",
            "Accept-Ranges, Content-Range, Content-Length",
        )
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _serve(self, *, send_body: bool) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path or ""
        except Exception:
            self.send_error(400)
            return

        if path == "/swarm/status":
            payload = json.dumps(get_swarm_state()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if send_body:
                try:
                    self.wfile.write(payload)
                except _CLIENT_DISCONNECT_ERRORS:
                    return
            return

        if path.startswith("/threejs/"):
            name = unquote(path[len("/threejs/") :]).strip().lstrip("/")
            if "\0" in name:
                self.send_error(400)
                return
            if name not in _THREEJS_ALLOWED_ASSETS:
                self.send_error(404)
                return
            try:
                asset = _threejs_asset_path(name)
                if asset is None:
                    self.send_error(404)
                    return
                mtime_ns = int(asset.stat().st_mtime_ns)
                with _THREEJS_HTTP_LOCK:
                    cached = _THREEJS_HTTP_ASSET_CACHE.get(name)
                if cached is None or cached[0] != mtime_ns:
                    payload = asset.read_bytes()
                    cached = (mtime_ns, payload)
                    with _THREEJS_HTTP_LOCK:
                        _THREEJS_HTTP_ASSET_CACHE[name] = cached
            except Exception:
                self.send_error(404)
                return
            mtime_ns, payload = cached
            etag = f'W/"{mtime_ns:x}-{len(payload):x}"'
            headers = getattr(self, "headers", None)
            if_none_match = (
                headers.get("If-None-Match") if headers is not None else None
            )
            if _etag_matches(if_none_match, etag):
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache")
                self._send_security_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if name.endswith(".css"):
                content_type = "text/css"
            elif name.endswith(".html"):
                content_type = "text/html"
            elif name.endswith(".glb"):
                content_type = "model/gltf-binary"
            elif name.endswith((".jpg", ".jpeg")):
                content_type = "image/jpeg"
            elif name.endswith(".png"):
                content_type = "image/png"
            elif name.endswith(".webp"):
                content_type = "image/webp"
            elif name.endswith(".json"):
                content_type = "application/json"
            else:
                content_type = "application/javascript"

            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-cache")
            self._send_security_headers()
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if send_body:
                try:
                    self.wfile.write(payload)
                except _CLIENT_DISCONNECT_ERRORS:
                    return
            return

        if not path.startswith("/model/"):
            self.send_error(404)
            return

        token_and_path = unquote(path[len("/model/") :]).strip()
        if "\0" in token_and_path:
            self.send_error(400)
            return
        parts = token_and_path.split("/", 1)
        token = parts[0]

        # Get the base model file path
        with _THREEJS_HTTP_LOCK:
            _prune_threejs_http_tokens()
            base_file_path = _THREEJS_HTTP_TOKENS.get(token)
            asset_roots = dict(_THREEJS_HTTP_TOKEN_ASSET_ROOTS.get(token) or {})
        if base_file_path is None:
            logger.warning("Token not found: %s", token)
            self.send_error(404)
            return

        logger.debug(
            "Model request: token=%s, base_file=%s, parts=%s",
            token,
            base_file_path,
            parts,
        )

        # If no additional path, serve the base file
        if len(parts) == 1:
            file_path = base_file_path
        else:
            # Serve a related file in the same directory
            requested_filename = parts[1]
            model_dir = base_file_path.parent
            requested_parts = Path(requested_filename).parts
            asset_root: Path | None = None
            if requested_parts:
                alias = requested_parts[0]
                asset_root = asset_roots.get(alias)
            if asset_root is not None:
                relative_asset = (
                    Path(*requested_parts[1:]) if len(requested_parts) > 1 else Path()
                )
                file_path = asset_root / relative_asset
                allowed_root = asset_root
            else:
                file_path = model_dir / requested_filename
                allowed_root = model_dir

            logger.debug(
                "Related file request: %s, full_path=%s, exists=%s",
                requested_filename,
                file_path,
                file_path.exists(),
            )

            # Security check: only serve files in the same directory or subdirectories
            try:
                rel_target = file_path.resolve().relative_to(allowed_root.resolve())
            except ValueError:
                # File is outside the model directory
                logger.warning(
                    "Security violation: requested file %s is outside allowed root %s",
                    file_path,
                    allowed_root,
                )
                self.send_error(403)
                return
            if any(part.startswith(".") for part in rel_target.parts):
                self.send_error(403)
                return

        if file_path.name.startswith("."):
            self.send_error(403)
            return
        if file_path.suffix.lower() not in _THREEJS_ALLOWED_MODEL_SUFFIXES:
            self.send_error(403)
            return

        if not file_path.exists() or not file_path.is_file():
            self.send_error(404)
            return

        try:
            file_size = file_path.stat().st_size
        except Exception:
            self.send_error(404)
            return

        suffix = file_path.suffix.lower()
        content_type = _EXTRA_MODEL_MIME_TYPES.get(suffix)
        if not content_type:
            content_type, _ = mimetypes.guess_type(str(file_path))
        if not content_type:
            content_type = "application/octet-stream"

        headers = getattr(self, "headers", None)
        range_header = headers.get("Range") if headers is not None else None
        byte_range = _parse_byte_range(range_header, file_size)
        if byte_range == "invalid":
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if isinstance(byte_range, tuple):
            start, end = byte_range
            content_length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            self.send_header("Content-Length", str(content_length))
            self.end_headers()
            if send_body:
                try:
                    remaining = content_length
                    with file_path.open("rb") as f:
                        f.seek(start)
                        while remaining > 0:
                            chunk = f.read(min(65536, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                except _CLIENT_DISCONNECT_ERRORS:
                    return
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.send_header("Content-Length", str(file_size))
        self.end_headers()
        if send_body:
            try:
                with file_path.open("rb") as f:
                    shutil.copyfileobj(f, self.wfile)
            except _CLIENT_DISCONNECT_ERRORS:
                return


def _ensure_threejs_http_server() -> str:
    global _THREEJS_HTTP_SERVER, _THREEJS_HTTP_PORT, _THREEJS_HTTP_THREAD
    with _THREEJS_HTTP_LOCK:
        if _THREEJS_HTTP_SERVER is not None and _THREEJS_HTTP_PORT is not None:
            return f"http://127.0.0.1:{_THREEJS_HTTP_PORT}"

        httpd = _ThreeJsHttpServer(("127.0.0.1", 0), _ThreeJsRequestHandler)
        _THREEJS_HTTP_SERVER = httpd
        _THREEJS_HTTP_PORT = int(getattr(httpd, "server_port", 0) or 0)
        thread = threading.Thread(
            target=httpd.serve_forever,
            name="annolid-threejs-http",
            daemon=True,
        )
        thread.start()
        _THREEJS_HTTP_THREAD = thread
        logger.info(
            "Three.js local HTTP server started on 127.0.0.1:%s", _THREEJS_HTTP_PORT
        )
        return f"http://127.0.0.1:{_THREEJS_HTTP_PORT}"


def shutdown_threejs_http_server() -> None:
    """Stop the local Three.js HTTP server and clear registered temporary tokens."""
    global _THREEJS_HTTP_SERVER, _THREEJS_HTTP_PORT, _THREEJS_HTTP_THREAD
    with _THREEJS_HTTP_LOCK:
        httpd = _THREEJS_HTTP_SERVER
        thread = _THREEJS_HTTP_THREAD
        _THREEJS_HTTP_SERVER = None
        _THREEJS_HTTP_PORT = None
        _THREEJS_HTTP_THREAD = None
        _THREEJS_HTTP_TOKENS.clear()
        _THREEJS_HTTP_TOKEN_ASSET_ROOTS.clear()
        _THREEJS_HTTP_TOKEN_CREATED_AT.clear()
    if httpd is not None:
        try:
            httpd.shutdown()
        except Exception:
            logger.debug("Failed shutting down Three.js HTTP server", exc_info=True)
        try:
            httpd.server_close()
        except Exception:
            logger.debug("Failed closing Three.js HTTP server socket", exc_info=True)
    if thread is not None and thread.is_alive():
        thread.join(timeout=1.0)


atexit.register(shutdown_threejs_http_server)


def _register_threejs_http_model(
    path: Path,
    *,
    asset_roots: dict[str, str | Path] | None = None,
) -> str:
    base = _ensure_threejs_http_server()
    token = uuid.uuid4().hex
    normalized_asset_roots: dict[str, Path] = {}
    for alias, root in (asset_roots or {}).items():
        safe_alias = str(alias or "").strip().strip("/")
        if not safe_alias or "/" in safe_alias or "\\" in safe_alias:
            continue
        root_path = Path(root)
        if root_path.exists() and root_path.is_dir():
            normalized_asset_roots[safe_alias] = root_path
    with _THREEJS_HTTP_LOCK:
        _prune_threejs_http_tokens()
        _THREEJS_HTTP_TOKENS[token] = path
        if normalized_asset_roots:
            _THREEJS_HTTP_TOKEN_ASSET_ROOTS[token] = normalized_asset_roots
        _THREEJS_HTTP_TOKEN_CREATED_AT[token] = time.time()
    return f"{base}/model/{token}/{path.name}"


def _unregister_threejs_http_model(url_or_token: str) -> None:
    """Remove a previously registered temporary model token from the local HTTP server."""
    raw = str(url_or_token or "").strip()
    if not raw:
        return
    token = raw
    if "/model/" in raw:
        tail = raw.split("/model/", 1)[1]
        token = tail.split("/", 1)[0]
    with _THREEJS_HTTP_LOCK:
        _THREEJS_HTTP_TOKENS.pop(token, None)
        _THREEJS_HTTP_TOKEN_ASSET_ROOTS.pop(token, None)
        _THREEJS_HTTP_TOKEN_CREATED_AT.pop(token, None)


__all__ = [
    "_ensure_threejs_http_server",
    "_register_threejs_http_model",
    "_unregister_threejs_http_model",
    "shutdown_threejs_http_server",
]
