from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import re
import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit, urlunsplit

from annolid.gui.realtime_launch import parse_camera_source
from annolid.utils.safe_http import is_loopback_host, normalize_ip, parse_ip_literal

from .function_base import FunctionTool


def _unwrap_safelinks_url(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    with contextlib.suppress(Exception):
        parts = urlsplit(text)
        host = str(parts.netloc or "").lower()
        if host.endswith("safelinks.protection.outlook.com"):
            query = parse_qs(parts.query or "", keep_blank_values=True)
            wrapped = str((query.get("url") or [""])[0] or "").strip()
            if wrapped:
                return unquote(wrapped)
    return text


def _normalize_stream_source(value: str) -> object:
    text = str(value or "").strip().strip("<>").rstrip(").,;!?`")
    if not text:
        return 0
    text = _unwrap_safelinks_url(text).strip().strip("<>").rstrip(").,;!?`")
    if not text:
        return 0
    return parse_camera_source(text)


_BLOCKED_CAMERA_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)


def _redact_camera_source_display(value: object) -> str:
    text = str(value if value != "" else 0)
    if "://" not in text:
        return text
    try:
        from annolid.realtime.sources import redact_stream_url_credentials

        return redact_stream_url_credentials(text)
    except Exception:
        with contextlib.suppress(Exception):
            parsed = urlsplit(text)
            if parsed.username is not None or parsed.password is not None:
                host = parsed.hostname or ""
                if ":" in host and not host.startswith("["):
                    host = f"[{host}]"
                port_part = f":{parsed.port}" if parsed.port is not None else ""
                netloc = f"***@{host}{port_part}"
                return urlunsplit(
                    (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
                )
        return text


def _is_ssrf_sensitive_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    norm = normalize_ip(addr)
    return bool(norm.is_loopback or norm.is_link_local or norm.is_unspecified)


def _validate_stream_source(value: object) -> tuple[bool, str]:
    if isinstance(value, int):
        if value < 0 or value > 9999:
            return False, "camera_source index must be between 0 and 9999."
        return True, ""
    text = str(value or "").strip()
    if not text:
        return True, ""
    if re.fullmatch(r"\d{1,4}", text):
        return True, ""
    has_scheme = bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text))
    if not has_scheme:
        return (
            False,
            "camera_source must be a camera index or stream URL "
            "(rtsp/rtsps/rtp/http/https/srt/tcp/udp).",
        )
    scheme = text.split("://", 1)[0].strip().lower()
    if scheme not in {"rtsp", "rtsps", "rtp", "http", "https", "srt", "tcp", "udp"}:
        return False, f"Unsupported stream URL scheme: {scheme}"
    parsed = urlsplit(text)
    hostname = str(parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return False, "camera_source URL must include a valid hostname."
    if hostname in _BLOCKED_CAMERA_HOSTS or is_loopback_host(hostname):
        return (
            False,
            f"Blocked loopback or metadata camera_source hostname: {hostname}",
        )
    literal = parse_ip_literal(hostname)
    if literal is not None:
        if _is_ssrf_sensitive_ip(literal):
            return (
                False,
                f"Blocked loopback or link-local/metadata camera_source address: {literal}",
            )
    else:
        try:
            infos = socket.getaddrinfo(
                hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM
            )
        except OSError:
            infos = []
        for info in infos:
            try:
                resolved = ipaddress.ip_address(info[4][0])
            except (IndexError, ValueError):
                continue
            if _is_ssrf_sensitive_ip(resolved):
                return (
                    False,
                    f"Blocked loopback or link-local/metadata resolved camera_source address: {resolved}",
                )
    return True, ""


def _safe_snapshot_filename(filename: str) -> str:
    text = Path(str(filename or "").strip()).name
    if not text:
        return ""
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    if not sanitized:
        return ""
    lower = sanitized.lower()
    if not lower.endswith((".jpg", ".jpeg", ".png")):
        sanitized = f"{sanitized}.jpg"
    return sanitized


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except Exception:
        return False


def _resolve_snapshot_output_path(
    *,
    workspace_root: Path,
    filename: str,
) -> tuple[Path | None, str]:
    root = Path(workspace_root).expanduser().resolve()
    snapshots_dir = root / "camera_snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    snapshots_real = snapshots_dir.resolve()
    if not _is_relative_to(snapshots_real, root):
        return None, "camera_snapshots directory resolves outside workspace root."

    safe_filename = _safe_snapshot_filename(filename)
    if not safe_filename:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_filename = f"camera_probe_{stamp}.jpg"
    out_path = snapshots_real / safe_filename

    parent_real = out_path.parent.resolve()
    if not _is_relative_to(parent_real, snapshots_real):
        return None, "Snapshot output path resolves outside camera_snapshots directory."
    if out_path.exists() and out_path.is_symlink():
        return None, "Snapshot output path cannot be a symlink."
    return out_path, ""


def _annotate_snapshot_frame(frame: Any, camera_source: str) -> bool:
    try:
        import cv2
    except Exception:
        return False
    text = (
        f"Annolid camera probe | {datetime.now().isoformat(timespec='seconds')} | "
        f"{str(camera_source or '').strip() or '0'}"
    )
    put_text = getattr(cv2, "putText", None)
    font = getattr(cv2, "FONT_HERSHEY_SIMPLEX", None)
    line_type = getattr(cv2, "LINE_AA", None)
    if not callable(put_text) or font is None:
        return False
    try:
        put_text(
            frame,
            text,
            (10, 24),
            int(font),
            0.55,
            (32, 255, 32),
            2,
            int(line_type) if line_type is not None else 16,
        )
        return True
    except Exception:
        return False


def build_camera_mission_status(
    *,
    probe_ok: bool,
    snapshot_path: str = "",
    snapshot_rendered: bool = False,
    email_requested: bool = False,
    email_sent: bool = False,
    email_result: str = "",
    camera_source: str = "",
    error: str = "",
    annotated_snapshot: bool = False,
) -> dict[str, Any]:
    capture_ok = bool(snapshot_path)
    notify_ok = (not email_requested) or bool(email_sent)
    mission_ok = bool(probe_ok) and capture_ok and notify_ok
    delivery_consistent = (
        (not snapshot_rendered or capture_ok)
        and (not email_requested or capture_ok)
        and (not email_sent or email_requested)
    )
    return {
        "ok": mission_ok,
        "camera_source": str(camera_source or ""),
        "steps": {
            "probe": {"ok": bool(probe_ok), "error": str(error or "")},
            "capture": {"ok": capture_ok, "snapshot_path": str(snapshot_path or "")},
            "annotate": {
                "ok": bool(annotated_snapshot) if capture_ok else False,
                "annotated_snapshot": bool(annotated_snapshot),
            },
            "notify": {
                "requested": bool(email_requested),
                "ok": notify_ok,
                "email_sent": bool(email_sent),
                "email_result": str(email_result or ""),
            },
        },
        "delivery": {
            "snapshot_saved": capture_ok,
            "snapshot_rendered_on_canvas": bool(snapshot_rendered),
            "email_requested": bool(email_requested),
            "email_sent": bool(email_sent),
            "delivery_consistent": bool(delivery_consistent),
        },
    }


class CameraSnapshotTool(FunctionTool):
    def __init__(self, allowed_dir: Path | None = None):
        self._allowed_dir = (
            Path(allowed_dir).expanduser().resolve() if allowed_dir else None
        )

    @property
    def name(self) -> str:
        return "camera_snapshot"

    @property
    def description(self) -> str:
        return (
            "Probe a local or network camera stream and save a snapshot into the "
            "workspace camera_snapshots directory."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "camera_source": {"type": "string"},
                "timeout_sec": {"type": "number", "minimum": 0.5, "maximum": 30.0},
                "probe_frames": {"type": "integer", "minimum": 1, "maximum": 60},
                "filename": {"type": "string"},
                "annotate_snapshot": {"type": "boolean"},
            },
            "required": [],
        }

    async def execute(
        self,
        camera_source: str = "0",
        timeout_sec: float = 3.0,
        probe_frames: int = 3,
        filename: str = "",
        annotate_snapshot: bool = True,
        **kwargs: Any,
    ) -> str:
        del kwargs
        try:
            return await asyncio.to_thread(
                self._capture_snapshot_sync,
                camera_source=str(camera_source or ""),
                timeout_sec=float(timeout_sec),
                probe_frames=int(probe_frames),
                filename=str(filename or ""),
                annotate_snapshot=bool(annotate_snapshot),
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"camera snapshot failed: {exc}"})

    def _capture_snapshot_sync(
        self,
        *,
        camera_source: str,
        timeout_sec: float,
        probe_frames: int,
        filename: str,
        annotate_snapshot: bool,
    ) -> str:
        try:
            import cv2
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"OpenCV is unavailable: {exc}"})

        timeout_value = max(0.5, min(30.0, float(timeout_sec)))
        probe_value = max(1, min(60, int(probe_frames)))

        source_value = _normalize_stream_source(camera_source)
        source_display = _redact_camera_source_display(source_value)
        is_valid, error = _validate_stream_source(source_value)
        if not is_valid:
            return json.dumps(
                {"ok": False, "error": error, "camera_source": source_display}
            )

        cap = None
        try:
            cap = cv2.VideoCapture()
            with contextlib.suppress(Exception):
                open_timeout_key = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
                if open_timeout_key is not None:
                    cap.set(open_timeout_key, timeout_value * 1000.0)
            with contextlib.suppress(Exception):
                read_timeout_key = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
                if read_timeout_key is not None:
                    cap.set(read_timeout_key, timeout_value * 1000.0)

            opened = bool(cap.open(source_value))
            if not opened:
                return json.dumps(
                    {
                        "ok": False,
                        "camera_source": source_display,
                        "error": f"Failed to open stream source: {source_display}",
                    }
                )

            got_frame = False
            frame = None
            frame_shape = None
            attempts = probe_value
            t0 = time.perf_counter()
            while attempts > 0 and (time.perf_counter() - t0) <= timeout_value:
                ret, candidate = cap.read()
                if ret and candidate is not None:
                    frame = candidate
                    got_frame = True
                    with contextlib.suppress(Exception):
                        frame_shape = tuple(int(v) for v in candidate.shape[:2])
                    break
                attempts -= 1
                time.sleep(0.05)

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not got_frame or frame is None:
                return json.dumps(
                    {
                        "ok": False,
                        "camera_source": source_display,
                        "opened": True,
                        "got_frame": False,
                        "frame_width": width,
                        "frame_height": height,
                        "fps": fps,
                        "error": "Stream opened but no frame received within timeout.",
                    }
                )

            workspace = self._allowed_dir or Path.cwd()
            snapshot_path, path_error = _resolve_snapshot_output_path(
                workspace_root=workspace,
                filename=filename,
            )
            if snapshot_path is None:
                return json.dumps(
                    {
                        "ok": False,
                        "camera_source": source_display,
                        "opened": True,
                        "got_frame": True,
                        "error": path_error,
                    }
                )
            saved = bool(cv2.imwrite(str(snapshot_path), frame))
            if not saved:
                return json.dumps(
                    {
                        "ok": False,
                        "camera_source": source_display,
                        "opened": True,
                        "got_frame": True,
                        "error": f"Failed to save snapshot: {snapshot_path}",
                    }
                )

            annotated = False
            if bool(annotate_snapshot):
                annotated = _annotate_snapshot_frame(frame, source_display)
                if annotated:
                    saved = bool(cv2.imwrite(str(snapshot_path), frame))
                    if not saved:
                        return json.dumps(
                            {
                                "ok": False,
                                "camera_source": source_display,
                                "opened": True,
                                "got_frame": True,
                                "error": f"Failed to save annotated snapshot: {snapshot_path}",
                            }
                        )
            return json.dumps(
                {
                    "ok": True,
                    "camera_source": source_display,
                    "opened": True,
                    "got_frame": True,
                    "frame_height": int(frame_shape[0]) if frame_shape else height,
                    "frame_width": int(frame_shape[1]) if frame_shape else width,
                    "fps": fps,
                    "timeout_sec": timeout_value,
                    "probe_frames": probe_value,
                    "snapshot_path": str(snapshot_path),
                    "annotated_snapshot": bool(annotated),
                }
            )
        except Exception as exc:
            return json.dumps(
                {
                    "ok": False,
                    "camera_source": source_display,
                    "error": f"Stream probe failed: {exc}",
                }
            )
        finally:
            if cap is not None:
                with contextlib.suppress(Exception):
                    cap.release()


__all__ = [
    "CameraSnapshotTool",
    "_unwrap_safelinks_url",
    "_normalize_stream_source",
    "_validate_stream_source",
    "_resolve_snapshot_output_path",
    "_annotate_snapshot_frame",
    "build_camera_mission_status",
]
