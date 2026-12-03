"""Qt-free camera/RTSP/video/image probing and media-attachment inspection helpers."""

from __future__ import annotations

import contextlib
from datetime import datetime
from email.utils import parseaddr
import os
from pathlib import Path
import re
import time
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)
from urllib.parse import parse_qs, urlsplit, urlunsplit


def canonical_existing_path(path_value: Any) -> str:
    """Resolve ``path_value`` if it points to an existing regular file."""
    text = str(path_value or "").strip()
    if not text:
        return ""
    try:
        candidate = Path(text).expanduser().resolve()
    except Exception:
        return ""
    try:
        if candidate.exists() and candidate.is_file():
            return str(candidate)
    except (OSError, ValueError):
        return ""
    return ""


def build_media_payload(image_path: Optional[str]) -> Optional[List[str]]:
    """Return a single-element media payload when ``image_path`` exists on disk."""
    if image_path and os.path.exists(image_path):
        return [image_path]
    return None


def resolve_default_analysis_source(
    *,
    host_candidates: Sequence[Any],
    workspace: str | Path,
) -> Optional[Path]:
    """Select the first existing host path candidate, falling back to ``workspace``."""
    for raw in host_candidates:
        text = str(raw or "").strip()
        if text:
            cand = Path(text).expanduser()
            if cand.exists():
                return cand
    ws = Path(workspace).expanduser()
    return ws if ws.exists() else None


def normalize_email_recipient(value: str) -> str:
    """Validate and normalize a single email recipient address."""
    text = str(value or "").strip()
    if not text:
        return ""
    _name, addr = parseaddr(text)
    normalized = str(addr or text).strip()
    if not normalized or "@" not in normalized:
        return ""
    if any(ch.isspace() for ch in normalized):
        return ""
    local, _, domain = normalized.rpartition("@")
    if not local or "." not in domain:
        return ""
    return normalized


def prompt_requests_camera_email(prompt: str) -> bool:
    """Return True when the prompt asks to email a camera probe/snapshot."""
    text = str(prompt or "").strip().lower()
    if not text:
        return False
    if not re.search(r"\b(?:email|e-mail|mail)\b", text):
        return False
    return bool(
        re.search(r"\b(?:send|forward|share|deliver)\b", text)
        or re.search(r"\bto\s+(?:me|myself|us)\b", text)
        or re.search(r"\bemail\s+me\b", text)
    )


def missing_email_recipient_note_required(
    command: Mapping[str, Any], *, message: str
) -> bool:
    """Determine if a user-facing note about missing email recipient is required."""
    if str(command.get("name") or "").strip() != "check_stream_source":
        return False
    args = dict(command.get("args") or {})
    if not bool(args.get("_email_requested_without_recipient", False)):
        return False
    lower = str(message or "").lower()
    return not any(
        phrase in lower
        for phrase in ("email sent", "email send failed", "email requested")
    )


def select_first_valid_email_recipient(candidates: Sequence[str]) -> str:
    """Return the first syntactically valid email recipient from ``candidates``."""
    for candidate in candidates:
        normalized = normalize_email_recipient(candidate)
        if normalized:
            return normalized
    return ""


def is_network_camera_source(value: str) -> bool:
    """Return True if ``value`` looks like a network camera stream URI."""
    text = str(value or "").strip()
    if not text:
        return False
    if re.fullmatch(r"\d{1,4}", text):
        return False
    if text.startswith(("~", "/", "./", "../")):
        return False
    return bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text))


def looks_like_network_camera_intent(text: str) -> bool:
    """Return True if natural-language text refers to a wireless/IP/RTSP camera."""
    content = str(text or "").lower()
    if not content:
        return False
    return bool(
        re.search(
            r"\b(?:wireless|network|ip\s+camera|rtsp|rtsps|rtp|mjpeg|stream|http://|https://)\b",
            content,
        )
    )


def infer_realtime_camera_intent(
    *,
    camera_source: str = "",
    prompt: str = "",
    model_name: str = "",
    classify_eye_blinks: bool = False,
) -> str:
    """Classify realtime stream launch intent as ``blink``, ``network``, or ``local``."""
    explicit_camera_source = str(camera_source or "").strip()
    prompt_text = str(prompt or "")
    if bool(classify_eye_blinks) or str(model_name or "").strip().lower() in {
        "mediapipe_face",
        "face_landmarks",
    }:
        return "blink"
    if is_network_camera_source(explicit_camera_source) or (
        looks_like_network_camera_intent(prompt_text)
        and not re.search(r"\b(?:camera\s*0|webcam|built-?in)\b", prompt_text.lower())
    ):
        return "network"
    return "local"


def infer_stream_probe_intent(*, camera_source: str = "", prompt: str = "") -> str:
    """Classify stream probe intent as ``network`` or ``local``."""
    if is_network_camera_source(camera_source) or looks_like_network_camera_intent(
        prompt
    ):
        return "network"
    return "local"


def extract_camera_source_from_memory_text(text: str) -> str:
    """Extract the most recently mentioned network camera URL from memory text."""
    content = str(text or "")
    if not content:
        return ""
    matches = re.findall(
        r"\b(?:rtsp|rtsps|rtp|udp|tcp|srt|http|https)://[^\s\"'<>]+",
        content,
        flags=re.IGNORECASE,
    )
    # Prefer the most recently mentioned network stream endpoint.
    for candidate in reversed(matches):
        cleaned = str(candidate).strip().rstrip(").,;!?")
        if cleaned:
            return cleaned
    return ""


def select_preferred_camera_source(
    explicit_source: str,
    candidates: Sequence[str],
    *,
    prefer_network: bool = True,
) -> str:
    """Deduplicate camera candidates and choose a preferred network or first source."""
    explicit = str(explicit_source or "").strip()
    if explicit:
        return explicit
    unique_candidates: List[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = str(candidate or "").strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(normalized)
    if prefer_network:
        for candidate in unique_candidates:
            if is_network_camera_source(candidate):
                return candidate
    return unique_candidates[0] if unique_candidates else ""


def resolve_camera_source_by_intent(
    camera_source: str,
    *,
    intent: str,
    preferred_resolver: Callable[..., str],
) -> str:
    """Resolve a camera source using explicit value, intent, and preferred candidates."""
    explicit = str(camera_source or "").strip()
    if explicit:
        return explicit
    normalized_intent = str(intent or "").strip().lower()
    if normalized_intent == "blink":
        return "0"
    prefer_network = normalized_intent == "network"
    resolved = preferred_resolver(
        camera_source,
        prefer_network=prefer_network,
    )
    if resolved:
        return resolved
    if normalized_intent in {"blink", "local"}:
        return "0"
    return ""


def _normalize_http_camera_control_url(source: str) -> str:
    value = str(source or "").strip()
    if not value:
        return value
    lower = value.lower()
    if not (lower.startswith("http://") or lower.startswith("https://")):
        return value
    try:
        parts = urlsplit(value)
        path = (parts.path or "").lower()
        query = parse_qs(parts.query or "", keep_blank_values=True)
    except Exception:
        return value
    if path.endswith("/img/main.cgi") and (
        query.get("next_file", [""])[0].lower() == "main.htm" or not parts.query
    ):
        return urlunsplit((parts.scheme, parts.netloc, "/img/video.mjpeg", "", ""))
    return value


def normalize_camera_probe_source(
    camera_source: object, *, rtsp_transport: str = "auto"
) -> object:
    """Normalize a local camera index, HTTP MJPEG URL, or RTSP stream URL (Qt-free)."""
    value = str(camera_source or "").strip()
    if not value or value.lower() in {"default", "camera", "webcam", "cam", "cam0"}:
        return 0
    value = _normalize_http_camera_control_url(value)
    try:
        return int(value)
    except ValueError:
        # Not a numeric local camera index; continue normalizing as stream URL/path.
        pass
    lower = value.lower()
    if lower.startswith(("rtsp://", "rtsps://")):
        transport = str(rtsp_transport or "auto").strip().lower()
        if transport in {"tcp", "udp"} and "rtsp_transport=" not in lower:
            separator = "&" if "?" in value else "?"
            return f"{value}{separator}rtsp_transport={transport}"
    return value


def probe_stream_source(
    camera_source: str,
    *,
    rtsp_transport: str = "auto",
    timeout_sec: float = 3.0,
    probe_frames: int = 3,
    save_snapshot: bool = False,
    snapshots_dir_provider: Optional[Callable[[], Path]] = None,
    source_normalizer: Optional[Callable[[str, str], object]] = None,
    annotate_frame: Optional[Callable[[Any, str], bool]] = None,
    redact_source: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """Probe a camera/RTSP/video stream via OpenCV and optionally save a snapshot frame."""
    try:
        import cv2
    except Exception as exc:
        return {"ok": False, "error": f"OpenCV is unavailable: {exc}"}

    try:
        if callable(source_normalizer):
            source = source_normalizer(
                str(camera_source or "").strip(),
                str(rtsp_transport or "auto"),
            )
        else:
            source = normalize_camera_probe_source(
                camera_source, rtsp_transport=rtsp_transport
            )
    except Exception as exc:
        return {"ok": False, "error": f"Failed to normalize camera source: {exc}"}

    cap = None
    try:
        cap = cv2.VideoCapture()
        with contextlib.suppress(Exception):
            open_timeout_key = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
            if open_timeout_key is not None:
                cap.set(open_timeout_key, float(timeout_sec) * 1000.0)
        with contextlib.suppress(Exception):
            read_timeout_key = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
            if read_timeout_key is not None:
                cap.set(read_timeout_key, float(timeout_sec) * 1000.0)

        opened = bool(cap.open(source))
        if not opened:
            return {
                "ok": False,
                "error": f"Failed to open stream source: {source}",
                "camera_source": str(source),
                "rtsp_transport": str(rtsp_transport or "auto"),
            }

        got_frame = False
        frame = None
        frame_shape = None
        attempts = max(1, int(probe_frames))
        t0 = time.perf_counter()
        while attempts > 0 and (time.perf_counter() - t0) <= float(timeout_sec):
            ret, frame = cap.read()
            if ret and frame is not None:
                got_frame = True
                try:
                    frame_shape = tuple(int(v) for v in frame.shape[:2])
                except Exception:
                    frame_shape = None
                break
            attempts -= 1
            time.sleep(0.05)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        snapshot_path = ""
        annotated_snapshot = False
        if bool(got_frame) and bool(save_snapshot):
            try:
                if callable(snapshots_dir_provider):
                    snapshots_dir = Path(snapshots_dir_provider())
                else:
                    snapshots_dir = Path.cwd() / "camera_snapshots"
                snapshots_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                snapshot_file = snapshots_dir / f"camera_probe_{stamp}.jpg"
                if frame is not None and callable(annotate_frame):
                    safe_source_label = (
                        redact_source(str(source))
                        if callable(redact_source)
                        else str(source)
                    )
                    annotated_snapshot = bool(annotate_frame(frame, safe_source_label))
                if frame is not None and cv2.imwrite(str(snapshot_file), frame):
                    snapshot_path = str(snapshot_file)
            except Exception:
                snapshot_path = ""
                annotated_snapshot = False
        return {
            "ok": bool(got_frame),
            "camera_source": str(source),
            "rtsp_transport": str(rtsp_transport or "auto"),
            "opened": True,
            "got_frame": bool(got_frame),
            "frame_height": int(frame_shape[0]) if frame_shape else height,
            "frame_width": int(frame_shape[1]) if frame_shape else width,
            "fps": fps,
            "timeout_sec": float(timeout_sec),
            "probe_frames": int(probe_frames),
            "save_snapshot": bool(save_snapshot),
            "snapshot_path": snapshot_path,
            "annotated_snapshot": bool(annotated_snapshot and snapshot_path),
            "error": (
                ""
                if got_frame
                else "Stream opened but no frame received within timeout."
            ),
        }
    except Exception as exc:
        return {
            "ok": False,
            "camera_source": str(source),
            "rtsp_transport": str(rtsp_transport or "auto"),
            "error": f"Stream probe failed: {exc}",
        }
    finally:
        if cap is not None:
            with contextlib.suppress(Exception):
                cap.release()


def extract_video_probe_summary(
    path: str | Path,
    *,
    extract_frame_to: Optional[str | Path] = None,
    frame_index: int = 0,
) -> Dict[str, Any]:
    """Inspect a local video file and optionally extract a single frame via OpenCV."""
    video_path = Path(path).expanduser()
    if not video_path.exists() or not video_path.is_file():
        return {"ok": False, "error": f"Video not found: {path}", "path": str(path)}
    try:
        import cv2
    except Exception as exc:
        return {"ok": False, "error": f"OpenCV is unavailable: {exc}"}

    cap = None
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {
                "ok": False,
                "error": f"Failed to open video: {video_path}",
                "path": str(video_path),
            }
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_sec = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
        extracted_path = ""
        if extract_frame_to is not None:
            target_idx = max(0, int(frame_index))
            if target_idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_idx))
            ok_read, frame = cap.read()
            if ok_read and frame is not None:
                out_file = Path(extract_frame_to).expanduser()
                out_file.parent.mkdir(parents=True, exist_ok=True)
                if cv2.imwrite(str(out_file), frame):
                    extracted_path = str(out_file)
        return {
            "ok": True,
            "path": str(video_path),
            "frame_count": frame_count,
            "fps": fps,
            "width": width,
            "height": height,
            "duration_sec": duration_sec,
            "extracted_frame_path": extracted_path,
        }
    except Exception as exc:
        return {
            "ok": False,
            "path": str(video_path),
            "error": f"Video probe failed: {exc}",
        }
    finally:
        if cap is not None:
            with contextlib.suppress(Exception):
                cap.release()


def inspect_image_attachment(
    path: str | Path,
    *,
    cwd: Optional[Path] = None,
) -> Dict[str, Any]:
    """Inspect a local image attachment without Qt, returning path and dimensions."""
    raw_path = str(path or "").strip()
    if not raw_path:
        return {"ok": False, "error": "Image path is required."}
    image_path = Path(raw_path).expanduser()
    if not image_path.is_absolute():
        base_dir = cwd if cwd is not None else Path.cwd()
        candidate = (base_dir / image_path).resolve()
        image_path = candidate if candidate.exists() else image_path
    if not image_path.exists() or not image_path.is_file():
        return {"ok": False, "error": f"Image not found: {raw_path}"}

    width = 0
    height = 0
    image_format = ""
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            width, height = int(img.width), int(img.height)
            image_format = str(img.format or "")
    except Exception:
        with contextlib.suppress(Exception):
            import cv2

            arr = cv2.imread(str(image_path))
            if arr is not None:
                height, width = int(arr.shape[0]), int(arr.shape[1])

    size_bytes = 0
    with contextlib.suppress(OSError):
        size_bytes = int(image_path.stat().st_size)
    return {
        "ok": True,
        "image_path": str(image_path),
        "name": image_path.name,
        "suffix": image_path.suffix.lower(),
        "size_bytes": size_bytes,
        "width": width,
        "height": height,
        "format": image_format,
    }


def describe_image_with_adapter(
    path: str,
    *,
    prompt: str = "",
    provider: str = "",
    model: str = "",
) -> Dict[str, Any]:
    """Describe an image file using ``LLMChatAdapter`` without Qt dependencies."""
    raw_path = str(path or "").strip()
    if not raw_path:
        return {"ok": False, "error": "Image path is required."}
    image_path = Path(raw_path).expanduser()
    if not image_path.is_absolute():
        candidate = (Path.cwd() / image_path).resolve()
        image_path = candidate if candidate.exists() else image_path
    if not image_path.exists() or not image_path.is_file():
        return {"ok": False, "error": f"Image not found: {raw_path}"}

    try:
        from annolid.core.models.adapters.llm_chat import LLMChatAdapter
        from annolid.core.models.base import ModelRequest

        prompt_text = str(prompt or "").strip() or "Describe this image."
        adapter = LLMChatAdapter(
            provider=str(provider or "").strip() or None,
            model=str(model or "").strip() or None,
            persist=False,
        )
        with adapter:
            response = adapter.predict(
                ModelRequest(
                    task="caption",
                    image_path=str(image_path),
                    text=prompt_text,
                    params={"temperature": 0.0, "max_tokens": 500},
                )
            )
        description = str(
            response.text or (response.output or {}).get("text") or ""
        ).strip()
        if not description:
            return {
                "ok": False,
                "error": "Model returned an empty image description.",
                "image_path": str(image_path),
            }
        return {
            "ok": True,
            "image_path": str(image_path),
            "description": description,
            "provider": str(provider or ""),
            "model": str(model or ""),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Failed to describe image: {exc}",
            "image_path": str(image_path),
        }


def extract_snapshot_path_from_payload(payload: Mapping[str, Any]) -> str:
    """Extract a snapshot path from either top-level or nested camera tool payloads."""
    snapshot_path = str(payload.get("snapshot_path") or "").strip()
    if snapshot_path:
        return snapshot_path
    steps = payload.get("steps")
    if isinstance(steps, Mapping):
        capture = steps.get("capture")
        if isinstance(capture, Mapping):
            return str(capture.get("snapshot_path") or "").strip()
    return ""


def resolve_sim2real_studio_inputs(
    *,
    project_dir: str,
    example_videos: Optional[Sequence[str]],
    workspace: Path,
    allowed_read_roots: Sequence[str],
    resolve_video_path: Callable[[str], Tuple[Optional[str], Optional[str]]],
) -> Tuple[Optional[Dict[str, Any]], str, List[str]]:
    """Validate Sim-to-Real project directory sandbox bounds and example video paths."""
    resolved_project = ""
    raw_project = str(project_dir or "").strip()
    if raw_project:
        try:
            ws_resolved = Path(workspace).resolve()
            cand = Path(raw_project).expanduser()
            target = (cand if cand.is_absolute() else (ws_resolved / cand)).resolve()
            roots = [ws_resolved]
            for extra in allowed_read_roots or ():
                if str(extra).strip():
                    roots.append(Path(str(extra)).expanduser().resolve())
            if not any(target == r or r in target.parents for r in roots):
                return (
                    {
                        "ok": False,
                        "error": (
                            "project_dir resolves outside allowed workspace roots: "
                            f"{raw_project}"
                        ),
                    },
                    "",
                    [],
                )
            resolved_project = str(target)
        except Exception as exc:
            return ({"ok": False, "error": f"Invalid project_dir: {exc}"}, "", [])

    resolved_videos: List[str] = []
    for raw_video in example_videos or ():
        text = str(raw_video or "").strip()
        if not text:
            continue
        resolved_path, err = resolve_video_path(text)
        if err:
            return ({"ok": False, "error": err}, "", [])
        if resolved_path:
            resolved_videos.append(resolved_path)

    return None, resolved_project, resolved_videos


async def send_camera_snapshot_email(
    *,
    to: str,
    subject: str,
    content: str,
    snapshot_path: str,
    email_cfg: Mapping[str, Any],
    allowed_attachment_roots: Sequence[str | Path],
    email_tool_cls: Any,
) -> Dict[str, Any]:
    """Send a camera probe snapshot attachment via the configured EmailTool."""
    recipient = normalize_email_recipient(to)
    if not recipient:
        return {"ok": False, "result": "Error: Invalid recipient email address."}
    snapshot_file = str(snapshot_path or "").strip()
    if snapshot_file and not Path(snapshot_file).exists():
        return {
            "ok": False,
            "result": f"Error: Snapshot not found: {snapshot_file}",
        }

    if not bool(email_cfg.get("enabled", False)):
        return {
            "ok": False,
            "result": (
                "Error: Email channel is disabled in Annolid settings "
                "(tools.email.enabled=false)."
            ),
        }

    tool = email_tool_cls(
        smtp_host=str(email_cfg.get("smtp_host", "") or ""),
        smtp_port=int(email_cfg.get("smtp_port", 587) or 587),
        imap_host=str(email_cfg.get("imap_host", "") or ""),
        imap_port=int(email_cfg.get("imap_port", 993) or 993),
        user=str(email_cfg.get("user", "") or ""),
        password=str(email_cfg.get("password", "") or ""),
        allowed_attachment_roots=list(allowed_attachment_roots),
    )
    body = str(content or "").strip()
    if not body:
        body = "Camera stream probe completed in Annolid."
    if snapshot_file:
        body += f"\n\nSnapshot: {snapshot_file}"
    attachment_paths = [snapshot_file] if snapshot_file else []
    result = await tool.execute(
        to=recipient,
        subject=str(subject or "").strip() or "Annolid camera snapshot",
        content=body,
        attachment_paths=attachment_paths,
    )
    return {
        "ok": not str(result).strip().lower().startswith("error"),
        "result": str(result or ""),
    }


async def finalize_stream_probe_payload(
    *,
    payload: Dict[str, Any],
    resolved_camera_source: str,
    email_to: str,
    email_subject: str,
    email_content: str,
    open_snapshot_on_canvas: Optional[Callable[[str], bool]],
    send_email_fn: Callable[..., Awaitable[Dict[str, Any]]],
    build_mission_status_fn: Callable[..., Dict[str, Any]],
) -> Dict[str, Any]:
    """Attach canvas display state, email delivery outcome, and camera mission status."""
    snapshot_path = str(payload.get("snapshot_path") or "").strip()
    if payload.get("ok") and snapshot_path and callable(open_snapshot_on_canvas):
        payload["snapshot_opened_on_canvas"] = bool(
            open_snapshot_on_canvas(snapshot_path)
        )
    email_target = normalize_email_recipient(
        str(payload.get("email_to") or email_to or "")
    )
    payload["email_requested"] = bool(email_target)
    if email_target:
        payload["email_to"] = email_target
        if not payload.get("ok"):
            payload["email_sent"] = False
            payload["email_result"] = "Skipped email: stream probe did not succeed."
        elif not snapshot_path:
            payload["email_sent"] = False
            payload["email_result"] = (
                "Skipped email: snapshot was not created. "
                "Retry with save_snapshot=true."
            )
        else:
            default_subject = "Annolid camera snapshot"
            email_result = await send_email_fn(
                to=email_target,
                subject=str(email_subject or "").strip() or default_subject,
                content=str(email_content or "").strip(),
                snapshot_path=snapshot_path,
            )
            payload["email_sent"] = bool(email_result.get("ok"))
            payload["email_result"] = str(email_result.get("result") or "")
    mission_status = build_mission_status_fn(
        probe_ok=bool(payload.get("ok")),
        snapshot_path=snapshot_path,
        snapshot_rendered=bool(payload.get("snapshot_opened_on_canvas", False)),
        email_requested=bool(payload.get("email_requested", False)),
        email_sent=bool(payload.get("email_sent", False)),
        email_result=str(payload.get("email_result") or ""),
        camera_source=str(payload.get("camera_source") or resolved_camera_source),
        error=str(payload.get("error") or ""),
        annotated_snapshot=bool(payload.get("annotated_snapshot", False)),
    )
    payload["camera_mission"] = mission_status
    payload["delivery"] = mission_status.get("delivery", {})
    payload["delivery_consistent"] = bool(
        payload["delivery"].get("delivery_consistent", False)
    )
    return payload


__all__ = [
    "build_media_payload",
    "canonical_existing_path",
    "describe_image_with_adapter",
    "extract_camera_source_from_memory_text",
    "extract_snapshot_path_from_payload",
    "extract_video_probe_summary",
    "finalize_stream_probe_payload",
    "infer_realtime_camera_intent",
    "infer_stream_probe_intent",
    "inspect_image_attachment",
    "is_network_camera_source",
    "looks_like_network_camera_intent",
    "missing_email_recipient_note_required",
    "normalize_camera_probe_source",
    "normalize_email_recipient",
    "probe_stream_source",
    "prompt_requests_camera_email",
    "resolve_camera_source_by_intent",
    "resolve_default_analysis_source",
    "resolve_sim2real_studio_inputs",
    "select_first_valid_email_recipient",
    "select_preferred_camera_source",
    "send_camera_snapshot_email",
]
