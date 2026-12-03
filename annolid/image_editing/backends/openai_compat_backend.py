"""Vendor- and model-agnostic OpenAI-compatible HTTP image generation/editing backend."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import ipaddress
import json
import logging
import os
import re
import socket
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request
import uuid

from PIL import Image

from annolid.image_editing.backends.base import ImageEditingBackend
from annolid.image_editing.errors import BackendNotAvailableError, ImageEditingError
from annolid.image_editing.mask_utils import (
    composite_inpaint_result,
    mask_to_openai_rgba_png,
    pil_to_png_bytes,
    prepare_edit_mask,
)
from annolid.image_editing.types import ImageEditRequest, ImageEditResult

logger = logging.getLogger(__name__)

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_OPENAI_HOSTS = frozenset({"api.openai.com"})
_DEFAULT_MAX_RESPONSE_BYTES = 50 * 1024 * 1024  # 50 MiB cap


def _validate_http_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    parsed = urllib_parse.urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ImageEditingError(
            f"Invalid API URL {url!r}: only http:// and https:// URLs are allowed."
        )
    return cleaned


def _host_of(url: str) -> str:
    return (urllib_parse.urlparse(url).hostname or "").strip().lower()


def _is_local_url(url: str) -> bool:
    return _host_of(url) in _LOCAL_HOSTS


def _is_ip_private_or_special(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        if _is_ip_private_or_special(ip.ipv4_mapped):
            return True
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _is_private_or_loopback_host(host: str, *, resolve_dns: bool = True) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    if not h:
        return True
    if h in _LOCAL_HOSTS or h.endswith(".local") or h.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return _is_ip_private_or_special(ip)
    except ValueError:
        pass
    if not resolve_dns:
        return False
    try:
        infos = socket.getaddrinfo(h, None, type=socket.SOCK_STREAM)
    except OSError:
        return False
    for _family, _socktype, _proto, _canonname, sockaddr in infos:
        if not sockaddr:
            continue
        addr_str = str(sockaddr[0]).split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(addr_str)
        except ValueError:
            continue
        if _is_ip_private_or_special(resolved_ip):
            return True
    return False


def _sanitize_header_token(value: str) -> str:
    cleaned = re.sub(r'[\r\n"\\]+', "_", str(value or ""))
    return cleaned or "file"


def _read_bounded(resp: Any, max_bytes: int) -> bytes:
    data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ImageEditingError(
            f"Remote API response exceeded safety cap of {max_bytes} bytes."
        )
    return data


class _SafeRedirectHandler(urllib_request.HTTPRedirectHandler):
    """Redirect handler that blocks scheme downgrades, SSRF to private IPs, and auth leaks."""

    def __init__(self, *, allow_private_targets: bool) -> None:
        super().__init__()
        self._allow_private_targets = bool(allow_private_targets)

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib_parse.urljoin(req.full_url, str(newurl))
        orig_parsed = urllib_parse.urlparse(req.full_url)
        parsed_new = urllib_parse.urlparse(resolved)
        if parsed_new.scheme.lower() not in _ALLOWED_SCHEMES or not parsed_new.netloc:
            raise urllib_error.HTTPError(
                resolved, code, "Blocked redirect to disallowed URL scheme", headers, fp
            )
        new_host = (parsed_new.hostname or "").strip().lower()
        if not self._allow_private_targets and _is_private_or_loopback_host(new_host):
            raise urllib_error.HTTPError(
                resolved,
                code,
                f"Blocked redirect to private/loopback host {new_host!r}",
                headers,
                fp,
            )
        if (
            orig_parsed.scheme.lower() == "https"
            and parsed_new.scheme.lower() != "https"
        ):
            raise urllib_error.HTTPError(
                resolved,
                code,
                "Blocked HTTPS-to-HTTP redirect downgrade",
                headers,
                fp,
            )
        redirected = super().redirect_request(req, fp, code, msg, headers, resolved)
        if redirected is not None:
            if (
                orig_parsed.scheme.lower() != parsed_new.scheme.lower()
                or orig_parsed.netloc.lower() != parsed_new.netloc.lower()
            ):
                # Strip credentials on cross-origin redirect.
                for header_key in list(redirected.headers.keys()):
                    if header_key.lower() == "authorization":
                        redirected.remove_header(header_key)
                for header_key in list(redirected.unredirected_hdrs.keys()):
                    if header_key.lower() == "authorization":
                        redirected.remove_header(header_key)
        return redirected


def _encode_multipart(
    fields: Sequence[Tuple[str, str]],
    files: Sequence[Tuple[str, str, bytes, str]],
) -> Tuple[bytes, str]:
    boundary = f"----AnnolidBoundary{uuid.uuid4().hex}"
    chunks: List[bytes] = []
    for name, value in fields:
        safe_name = _sanitize_header_token(name)
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(
            f'Content-Disposition: form-data; name="{safe_name}"\r\n\r\n'.encode(
                "utf-8"
            )
        )
        chunks.append(str(value).encode("utf-8"))
        chunks.append(b"\r\n")
    for field_name, filename, content, content_type in files:
        safe_field = _sanitize_header_token(field_name)
        safe_file = _sanitize_header_token(filename)
        safe_ct = _sanitize_header_token(content_type)
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(
            (
                f'Content-Disposition: form-data; name="{safe_field}"; '
                f'filename="{safe_file}"\r\n'
            ).encode("utf-8")
        )
        chunks.append(f"Content-Type: {safe_ct}\r\n\r\n".encode("ascii"))
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _resolve_api_key(
    explicit_key: Optional[str],
    api_key_env: Optional[str],
    *,
    base_url: str = "",
) -> str:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_name = (api_key_env or "OPENAI_API_KEY").strip()
    if env_name:
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    # Only fall back to Annolid's saved OpenAI key when targeting OpenAI itself
    # with the standard OPENAI_API_KEY env name (never leak keys to third-party URLs).
    if env_name == "OPENAI_API_KEY" and _host_of(base_url) in _OPENAI_HOSTS:
        try:
            from annolid.utils.llm_settings import load_llm_settings

            settings = load_llm_settings()
            openai_cfg = (
                settings.get("openai", {}) if isinstance(settings, dict) else {}
            )
            key = str(openai_cfg.get("api_key") or "").strip()
            if key:
                return key
        except (ImportError, OSError, ValueError, TypeError, KeyError, AttributeError):
            logger.debug(
                "Failed to load saved OpenAI API key from Annolid LLM settings",
                exc_info=True,
            )
    return ""


@dataclass
class OpenAICompatImageBackend(ImageEditingBackend):
    """Model-agnostic HTTP backend for any OpenAI-compatible Images API endpoint.

    Works with OpenAI, LiteLLM, LocalAI, OpenRouter/Fireworks/Together proxies,
    ComfyUI/A1111 bridges, or any self-hosted server exposing
    ``POST /images/generations`` and ``POST /images/edits``.
    """

    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    timeout_s: float = 120.0
    max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES
    allow_anonymous: bool = False
    allow_private_host: bool = False

    name: str = "openai_compat"

    _cancel_requested: bool = field(default=False, init=False, repr=False)
    _conn_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _active_resp: Any = field(default=None, init=False, repr=False)

    def cancel(self) -> None:
        self._cancel_requested = True
        with self._conn_lock:
            resp = self._active_resp
        if resp is not None:
            try:
                resp.close()
            except (OSError, RuntimeError, AttributeError, ValueError):
                logger.debug(
                    "Failed to close active OpenAI-compatible HTTP response during cancel",
                    exc_info=True,
                )

    def run(self, request: ImageEditRequest) -> ImageEditResult:
        self._cancel_requested = False
        model_name = (self.model or "").strip()
        if not model_name:
            raise ImageEditingError(
                "A model name is required for the openai_compat image editing backend."
            )
        base = _validate_http_url(self.base_url)
        key = _resolve_api_key(self.api_key, self.api_key_env, base_url=base)
        if not key and not self.allow_anonymous and not _is_local_url(base):
            raise BackendNotAvailableError(
                f"API key missing for {base}. Set environment variable "
                f"{self.api_key_env!r} or configure an API key."
            )

        headers: Dict[str, str] = {"Accept": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        prepared_mask: Optional[Image.Image] = None
        init_rgb: Optional[Image.Image] = None

        if request.mode == "text_to_image":
            endpoint = f"{base}/images/generations"
            payload = {
                "model": model_name,
                "prompt": request.prompt,
                "n": int(request.num_images),
                "size": f"{int(request.width)}x{int(request.height)}",
            }
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        else:
            endpoint = f"{base}/images/edits"
            fields: List[Tuple[str, str]] = [
                ("model", model_name),
                ("prompt", request.prompt),
                ("n", str(int(request.num_images))),
                ("size", f"{int(request.width)}x{int(request.height)}"),
            ]
            files: List[Tuple[str, str, bytes, str]] = []
            if request.mode == "ref_image_edit" and request.ref_images:
                refs = [img.convert("RGB") for img in request.ref_images]
                field_name = "image" if len(refs) == 1 else "image[]"
                for idx, ref_img in enumerate(refs):
                    files.append(
                        (
                            field_name,
                            f"ref_{idx}.png",
                            pil_to_png_bytes(ref_img, mode="RGB"),
                            "image/png",
                        )
                    )
            elif request.init_image is not None:
                init_rgb = request.init_image.convert("RGB")
                files.append(
                    (
                        "image",
                        "init.png",
                        pil_to_png_bytes(init_rgb, mode="RGBA"),
                        "image/png",
                    )
                )
            if request.mask_image is not None:
                target_sz = (
                    init_rgb.size
                    if init_rgb is not None
                    else (int(request.width), int(request.height))
                )
                prepared_mask = prepare_edit_mask(
                    request.mask_image,
                    target_sz,
                    dilate_px=request.mask_dilate,
                    feather_px=request.mask_feather,
                )
                files.append(
                    (
                        "mask",
                        "mask.png",
                        mask_to_openai_rgba_png(prepared_mask),
                        "image/png",
                    )
                )
            body, content_type = _encode_multipart(fields, files)
            headers["Content-Type"] = content_type

        if self._cancel_requested:
            raise ImageEditingError("Image API request cancelled.")

        raw = self._http_post(endpoint, body=body, headers=headers)
        if self._cancel_requested:
            raise ImageEditingError("Image API request cancelled.")

        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ImageEditingError(
                f"Image API returned non-JSON response: {exc}"
            ) from exc

        items = parsed.get("data") if isinstance(parsed, dict) else None
        if not isinstance(items, list) or not items:
            raise ImageEditingError("Image API returned no images in 'data'.")

        allow_private_downloads = bool(self.allow_private_host) or _is_local_url(base)
        images: List[Image.Image] = []
        for entry in items:
            if self._cancel_requested:
                raise ImageEditingError("Image API request cancelled.")
            if not isinstance(entry, dict):
                continue
            img = self._decode_entry(
                entry, allow_private_downloads=allow_private_downloads
            )
            if (
                request.mode == "inpaint"
                and request.preserve_unmasked
                and init_rgb is not None
                and prepared_mask is not None
            ):
                img = composite_inpaint_result(init_rgb, img, prepared_mask)
            images.append(img)

        if not images:
            raise ImageEditingError("Image API response contained no decodable images.")

        return ImageEditResult(
            images=images,
            meta={
                "backend": self.name,
                "model": model_name,
                "base_url": base,
                "mode": request.mode,
            },
        )

    def _open_url(self, req: urllib_request.Request, *, allow_private: bool) -> bytes:
        opener = urllib_request.build_opener(
            _SafeRedirectHandler(allow_private_targets=allow_private)
        )
        with opener.open(req, timeout=float(self.timeout_s)) as resp:
            with self._conn_lock:
                self._active_resp = resp
            try:
                return _read_bounded(resp, int(self.max_response_bytes))
            finally:
                with self._conn_lock:
                    self._active_resp = None

    def _http_post(self, url: str, *, body: bytes, headers: Dict[str, str]) -> bytes:
        safe_url = _validate_http_url(url)
        host = _host_of(safe_url)
        allow_private = bool(self.allow_private_host) or _is_local_url(safe_url)
        if not allow_private and _is_private_or_loopback_host(host):
            raise ImageEditingError(
                f"Blocked request to private/loopback host {host!r}. "
                "Set allow_private_host=True to allow private network endpoints."
            )
        req = urllib_request.Request(
            safe_url, data=body, headers=headers, method="POST"
        )
        try:
            return self._open_url(req, allow_private=allow_private)
        except urllib_error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read(4096).decode("utf-8", errors="replace").strip()
            except (OSError, ValueError, AttributeError, RuntimeError):
                logger.debug(
                    "Failed to read HTTP error response body from OpenAI-compatible endpoint",
                    exc_info=True,
                )
            raise ImageEditingError(
                f"Image API HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except urllib_error.URLError as exc:
            raise ImageEditingError(f"Image API network error: {exc.reason}") from exc
        except Exception as exc:
            if self._cancel_requested:
                raise ImageEditingError("Image API request cancelled.") from exc
            raise ImageEditingError(f"Image API request failed: {exc}") from exc

    def _decode_entry(
        self, entry: Dict[str, Any], *, allow_private_downloads: bool
    ) -> Image.Image:
        b64_payload = entry.get("b64_json")
        if isinstance(b64_payload, str) and b64_payload.strip():
            raw = base64.b64decode(b64_payload)
            with Image.open(io.BytesIO(raw)) as im:
                return im.convert("RGB").copy()

        url_payload = entry.get("url")
        if isinstance(url_payload, str) and url_payload.strip():
            safe_url = _validate_http_url(url_payload)
            dl_host = _host_of(safe_url)
            if not allow_private_downloads and _is_private_or_loopback_host(dl_host):
                raise ImageEditingError(
                    f"Blocked image download from private/loopback host {dl_host!r}."
                )
            req = urllib_request.Request(safe_url, method="GET")
            try:
                raw = self._open_url(req, allow_private=allow_private_downloads)
            except Exception as exc:
                raise ImageEditingError(
                    f"Failed downloading generated image from API URL: {exc}"
                ) from exc
            with Image.open(io.BytesIO(raw)) as im:
                return im.convert("RGB").copy()

        raise ImageEditingError(
            "Image API response item missing both 'b64_json' and 'url'."
        )
