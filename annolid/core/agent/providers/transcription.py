from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional
import urllib.request
import uuid

from annolid.utils.safe_http import read_bounded, safe_urlopen, validate_http_url

from .call_runtime import sanitize_provider_error

logger = logging.getLogger(__name__)

_MAX_TRANSCRIPTION_RESPONSE_BYTES = 16 * 1024 * 1024


def _validate_transcription_url(
    url: str,
    *,
    allow_loopback: bool = False,
    resolve_dns: bool = False,
) -> str:
    try:
        return validate_http_url(
            url,
            allowed_schemes=("http", "https"),
            allow_private=False,
            allow_loopback=allow_loopback,
            resolve_dns=resolve_dns,
        )
    except ValueError as exc:
        raise ValueError(f"Unsupported transcription URL: {exc}") from exc


def _parse_content_length(headers: Any) -> Optional[int]:
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("content-length")
    if raw is None and hasattr(headers, "items"):
        for key, value in headers.items():
            if str(key).strip().lower() == "content-length":
                raw = value
                break
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value >= 0 else None


async def _read_httpx_response_json_bounded(
    response: Any,
    *,
    max_bytes: int = _MAX_TRANSCRIPTION_RESPONSE_BYTES,
) -> Any:
    limit = max(1, int(max_bytes))
    declared = _parse_content_length(getattr(response, "headers", None))
    if declared is not None and declared > limit:
        raise ValueError("Transcription API response exceeded size limit.")

    aiter_bytes = getattr(response, "aiter_bytes", None)
    if callable(aiter_bytes):
        body = bytearray()
        async for chunk in aiter_bytes():
            if not chunk:
                continue
            if len(body) + len(chunk) > limit:
                raise ValueError("Transcription API response exceeded size limit.")
            body.extend(chunk)
        return json.loads(bytes(body).decode("utf-8"))

    content = getattr(response, "content", None)
    if isinstance(content, (bytes, bytearray, memoryview)):
        if len(content) > limit:
            raise ValueError("Transcription API response exceeded size limit.")
        return json.loads(bytes(content).decode("utf-8"))

    payload = response.json()
    if isinstance(payload, dict):
        text_value = str(payload.get("text") or "")
        if len(text_value.encode("utf-8")) > limit:
            raise ValueError("Transcription API response exceeded size limit.")
    return payload


def _encode_multipart_formdata(
    *,
    fields: dict[str, str],
    file_field: str,
    filename: str,
    content_type: str,
    file_bytes: bytes,
) -> tuple[bytes, str]:
    boundary = f"----AnnolidFormBoundary{uuid.uuid4().hex}"
    safe_filename = filename.replace('"', "_").replace("\r", "_").replace("\n", "_")
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8")
        )
        chunks.append(f"{value}\r\n".encode("utf-8"))
    chunks.append(f"--{boundary}\r\n".encode("ascii"))
    chunks.append(
        (
            f'Content-Disposition: form-data; name="{file_field}"; '
            f'filename="{safe_filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _transcribe_via_urllib(
    *,
    url: str,
    headers: dict[str, str],
    path: Path,
    model: str,
    allow_loopback: bool = False,
) -> str:
    safe_url = _validate_transcription_url(
        url,
        allow_loopback=allow_loopback,
        resolve_dns=False,
    )
    body, content_type = _encode_multipart_formdata(
        fields={"model": model},
        file_field="file",
        filename=path.name,
        content_type="audio/wav",
        file_bytes=path.read_bytes(),
    )
    request_headers = dict(headers)
    request_headers["Content-Type"] = content_type
    request = urllib.request.Request(  # noqa: S310 - scheme/host validated above
        safe_url,
        data=body,
        headers=request_headers,
        method="POST",
    )
    with safe_urlopen(
        request,
        timeout=60.0,
        allowed_schemes=("http", "https"),
        allow_private=False,
        allow_loopback=allow_loopback,
        allow_redirects=False,
    ) as response:
        raw = read_bounded(
            response,
            _MAX_TRANSCRIPTION_RESPONSE_BYTES,
            label="Transcription API response",
        )
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        return ""
    return str(payload.get("text") or "")


class OpenAICompatTranscriptionProvider:
    """Audio transcription via an OpenAI-compatible transcription endpoint."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: str = "whisper-1",
        allow_loopback: bool = False,
    ) -> None:
        self.api_key = str(api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
        self.api_base = str(
            api_base or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = str(model)
        self._allow_loopback = bool(allow_loopback)

    async def transcribe(self, file_path: str | Path) -> str:
        if not self.api_key:
            return ""
        path = Path(file_path).expanduser()
        if not path.exists():
            return ""

        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.api_base}/audio/transcriptions"

        try:
            safe_url = _validate_transcription_url(
                url,
                allow_loopback=self._allow_loopback,
                resolve_dns=False,
            )
            try:
                import httpx
            except ImportError:
                httpx = None  # type: ignore[assignment]

            if httpx is not None:
                client_cls = getattr(httpx, "AsyncClient", None)
                is_real_httpx = str(
                    getattr(client_cls, "__module__", "") or ""
                ).startswith("httpx.")
                if is_real_httpx:
                    client_kwargs: dict[str, Any] = {
                        "timeout": 60.0,
                        "follow_redirects": False,
                    }
                    if not self._allow_loopback:
                        from annolid.core.agent.security_network import (
                            public_httpx_client_kwargs,
                        )

                        client_kwargs.update(public_httpx_client_kwargs())
                    async with httpx.AsyncClient(**client_kwargs) as client:
                        with path.open("rb") as handle:
                            files = {
                                "file": (path.name, handle, "audio/wav"),
                                "model": (None, self.model),
                            }
                            async with client.stream(
                                "POST",
                                safe_url,
                                headers=headers,
                                files=files,
                            ) as response:
                                response.raise_for_status()
                                payload = await _read_httpx_response_json_bounded(
                                    response,
                                    max_bytes=_MAX_TRANSCRIPTION_RESPONSE_BYTES,
                                )
                                if not isinstance(payload, dict):
                                    return ""
                                return str(payload.get("text") or "")

                async with httpx.AsyncClient(timeout=60.0) as client:
                    with path.open("rb") as handle:
                        files = {
                            "file": (path.name, handle, "audio/wav"),
                            "model": (None, self.model),
                        }
                        response = await client.post(
                            safe_url, headers=headers, files=files
                        )
                        response.raise_for_status()
                        payload = await _read_httpx_response_json_bounded(
                            response,
                            max_bytes=_MAX_TRANSCRIPTION_RESPONSE_BYTES,
                        )
                        if not isinstance(payload, dict):
                            return ""
                        return str(payload.get("text") or "")

            return await asyncio.to_thread(
                _transcribe_via_urllib,
                url=safe_url,
                headers=headers,
                path=path,
                model=self.model,
                allow_loopback=self._allow_loopback,
            )
        except Exception as exc:
            logger.warning(
                "Audio transcription failed for %s: %s",
                sanitize_provider_error(url),
                sanitize_provider_error(exc),
            )
            return ""
