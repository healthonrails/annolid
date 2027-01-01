"""Background QRunnable tasks for WebViewerWidget (PDF save, image fetch, TTS)."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import hashlib
import os
import re
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from qtpy import QtCore

from annolid.gui.widgets.web_viewer_helpers import (
    _build_unique_output_path,
    _fetch_remote_context_image,
    _is_exact_pmc_host,
)
from annolid.utils.safe_http import (
    is_blocked_ip,
    normalize_ip,
    parse_ip_literal,
    read_bounded,
    resolve_http_url_ips,
    safe_urlopen,
    validate_http_url,
)

_SYNC_VALIDATED_TARGET_EXT_KEY = "annolid_validated_target"
_SYNC_PINNED_HOST_IPS: ContextVar[dict[str, tuple[str, ...]] | None] = ContextVar(
    "annolid_sync_pinned_public_host_ips",
    default=None,
)


def _safe_invoke_widget(
    widget: QtCore.QObject | None,
    method_name: str,
    *args: Any,
) -> None:
    """Invoke a Qt slot on ``widget`` via QueuedConnection, ignoring deleted widgets."""
    if widget is None:
        return
    try:
        QtCore.QMetaObject.invokeMethod(
            widget,
            method_name,
            QtCore.Qt.QueuedConnection,
            *args,
        )
    except RuntimeError:
        pass


def _strip_host_brackets(hostname: object) -> str:
    host = str(hostname or "").strip().lower().rstrip(".")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    return host


def _parse_content_length(headers: Any) -> int | None:
    if headers is None:
        return None
    raw = str(
        headers.get("content-length") or headers.get("Content-Length") or ""
    ).strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def _build_pinned_sync_httpx_transport(
    httpx_mod: Any,
    *,
    network_backend: Any | None = None,
) -> Any | None:
    """Build a synchronous IP-pinned HTTPX transport without importing agent code."""
    base_transport = getattr(httpx_mod, "BaseTransport", None)
    http_transport_cls = getattr(httpx_mod, "HTTPTransport", None)
    request_error_cls = getattr(httpx_mod, "RequestError", RuntimeError)
    if not (isinstance(base_transport, type) and isinstance(http_transport_cls, type)):
        return None
    try:
        import httpcore
    except ImportError:
        return None

    class _PinnedSyncNetworkBackend(httpcore.NetworkBackend):
        def __init__(self, inner: Any | None = None) -> None:
            self._inner = inner or httpcore.SyncBackend()

        def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: float | None = None,
            local_address: str | None = None,
            socket_options: Any | None = None,
        ) -> Any:
            host_key = _strip_host_brackets(host)
            candidate_ips = (_SYNC_PINNED_HOST_IPS.get() or {}).get(host_key)
            if not candidate_ips:
                try:
                    _, candidate_ips = resolve_http_url_ips(
                        f"https://{host_key}",
                        allowed_schemes=("https",),
                        allow_private=False,
                        resolve_dns=True,
                    )
                except ValueError as exc:
                    raise httpcore.ConnectError(str(exc)) from exc

            last_exc: Exception | None = None
            for raw_ip in candidate_ips:
                addr = parse_ip_literal(raw_ip)
                if addr is None or is_blocked_ip(addr, allow_loopback=False):
                    raise httpcore.ConnectError(
                        f"Blocked private or internal address: {raw_ip}"
                    )
                try:
                    return self._inner.connect_tcp(
                        str(normalize_ip(addr)),
                        port,
                        timeout=timeout,
                        local_address=local_address,
                        socket_options=socket_options,
                    )
                except (
                    httpcore.ConnectError,
                    httpcore.ConnectTimeout,
                    OSError,
                ) as exc:
                    last_exc = exc
            if last_exc is not None:
                raise last_exc
            raise httpcore.ConnectError(
                f"No validated public IP addresses available for host: {host}"
            )

        def connect_unix_socket(
            self,
            path: str,
            timeout: float | None = None,
            socket_options: Any | None = None,
        ) -> Any:
            del path, timeout, socket_options
            raise httpcore.ConnectError(
                "Unix domain sockets are not allowed for public HTTP requests."
            )

        def sleep(self, seconds: float) -> None:
            self._inner.sleep(seconds)

    class _PinnedSyncHTTPTransport(base_transport):
        def __init__(self) -> None:
            transport = http_transport_cls(trust_env=False)
            base_pool = transport._pool
            pinned_backend = _PinnedSyncNetworkBackend(
                network_backend or getattr(base_pool, "_network_backend", None)
            )
            transport._pool = httpcore.ConnectionPool(
                ssl_context=getattr(base_pool, "_ssl_context", None),
                max_connections=getattr(base_pool, "_max_connections", None),
                max_keepalive_connections=getattr(
                    base_pool, "_max_keepalive_connections", None
                ),
                keepalive_expiry=getattr(base_pool, "_keepalive_expiry", None),
                http1=bool(getattr(base_pool, "_http1", True)),
                http2=bool(getattr(base_pool, "_http2", False)),
                retries=int(getattr(base_pool, "_retries", 0) or 0),
                network_backend=pinned_backend,
            )
            self._inner = transport
            self._network_backend = pinned_backend

        def handle_request(self, request: Any) -> Any:
            req_url = str(getattr(request, "url", "") or "")
            pinned_ips: tuple[str, ...] = ()
            extensions = getattr(request, "extensions", None)
            if isinstance(extensions, dict):
                cached = extensions.get(_SYNC_VALIDATED_TARGET_EXT_KEY)
                if (
                    isinstance(cached, tuple)
                    and len(cached) == 2
                    and cached[0] == req_url
                    and isinstance(cached[1], tuple)
                    and cached[1]
                ):
                    pinned_ips = cached[1]
            if not pinned_ips:
                try:
                    _, pinned_ips = resolve_http_url_ips(
                        req_url,
                        allowed_schemes=("http", "https"),
                        allow_private=False,
                        resolve_dns=True,
                    )
                except ValueError as exc:
                    raise request_error_cls(str(exc), request=request) from exc
            hostname = _strip_host_brackets(urllib.parse.urlparse(req_url).hostname)
            updated_map = dict(_SYNC_PINNED_HOST_IPS.get() or {})
            if hostname:
                updated_map[hostname] = pinned_ips
            token = _SYNC_PINNED_HOST_IPS.set(updated_map)
            try:
                return self._inner.handle_request(request)
            finally:
                _SYNC_PINNED_HOST_IPS.reset(token)

        def close(self) -> None:
            self._inner.close()

    return _PinnedSyncHTTPTransport()


class _SavePdfTask(QtCore.QRunnable):
    """Background task that downloads a PDF URL and reports the saved path."""

    def __init__(
        self,
        widget: QtCore.QObject,
        *,
        source_url: str,
        download_url: str,
        output_dir: Path,
        max_bytes: int = 100 * 1024 * 1024,
    ) -> None:
        super().__init__()
        self.widget = widget
        self.source_url = str(source_url or "").strip()
        self.download_url = str(download_url or "").strip()
        self.output_dir = Path(output_dir).expanduser()
        self.max_bytes = max(1, int(max_bytes or 0))

    @staticmethod
    def _safe_name(name: str) -> str:
        cleaned = "".join(
            ch if (ch.isalnum() or ch in {"-", "_", "."}) else "_"
            for ch in str(name or "")
        ).strip("._")
        return cleaned or "download.pdf"

    @staticmethod
    def _filename_from_content_disposition(header: str) -> str:
        text = str(header or "").strip()
        if not text:
            return ""
        match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', text, re.I)
        if not match:
            return ""
        raw = str(match.group(1) or "").strip()
        if not raw:
            return ""
        return urllib.parse.unquote(raw)

    @staticmethod
    def _filename_from_url(url: str) -> str:
        parsed = urllib.parse.urlparse(str(url or "").strip())
        name = Path(urllib.parse.unquote(parsed.path or "")).name
        return name or ""

    @staticmethod
    def _unique_path(path: Path) -> Path:
        return _build_unique_output_path(
            path.parent,
            path.stem,
            path.suffix,
            default_stem="download",
        )

    @staticmethod
    def _is_pmc_host(parsed: urllib.parse.ParseResult) -> bool:
        return _is_exact_pmc_host(parsed)

    @staticmethod
    def _candidate_download_urls(url: str) -> list[str]:
        primary = str(url or "").strip()
        if not primary:
            return []
        parsed = urllib.parse.urlparse(primary)
        if (
            str(parsed.scheme or "").strip().lower() not in {"http", "https"}
            or not parsed.hostname
        ):
            return []
        candidates = [primary]
        if (
            _SavePdfTask._is_pmc_host(parsed)
            and "/pdf/" in str(parsed.path or "").lower()
        ):
            match = re.search(r"\b(PMC\d+)\b", primary, flags=re.IGNORECASE)
            if match:
                pmcid = match.group(1).upper()
                candidates.insert(
                    0,
                    f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf",
                )
            has_download_query = "download=" in str(parsed.query or "").lower()
            if not has_download_query:
                query = str(parsed.query or "").strip()
                query = f"{query}&download=1" if query else "download=1"
                fallback = urllib.parse.urlunparse(
                    (
                        parsed.scheme,
                        parsed.netloc,
                        parsed.path,
                        parsed.params,
                        query,
                        parsed.fragment,
                    )
                )
                candidates.append(fallback)
        return candidates

    @staticmethod
    def _looks_like_pdf_file(path: Path, content_type: str) -> bool:
        try:
            with path.open("rb") as handle:
                preview = handle.read(256)
        except Exception:
            return False
        stripped = preview.lstrip(b"\xef\xbb\xbf \t\r\n")
        if stripped.startswith(b"%PDF-"):
            return True
        ctype = str(content_type or "").lower()
        return "application/pdf" in ctype and b"%PDF-" in preview

    @staticmethod
    def _chunk_is_obviously_non_pdf(chunk: bytes, content_type: str) -> bool:
        stripped = chunk.lstrip(b"\xef\xbb\xbf \t\r\n")
        if not stripped:
            return False
        if b"%PDF-" in stripped[:256]:
            return False
        lowered_head = stripped[:64].lower()
        ctype = str(content_type or "").lower()
        return ctype.startswith("text/html") or lowered_head.startswith(
            (b"<!doctype html", b"<html", b"<?xml")
        )

    @staticmethod
    def _extract_pmc_pow_params(html_text: str) -> dict[str, object]:
        text = str(html_text or "")
        challenge_match = re.search(
            r'POW_CHALLENGE\s*=\s*"([^"]+)"',
            text,
            flags=re.IGNORECASE,
        )
        difficulty_match = re.search(
            r'POW_DIFFICULTY\s*=\s*"([^"]+)"',
            text,
            flags=re.IGNORECASE,
        )
        cookie_match = re.search(
            r'POW_COOKIE_NAME\s*=\s*"([^"]+)"',
            text,
            flags=re.IGNORECASE,
        )
        path_match = re.search(
            r'POW_COOKIE_PATH\s*=\s*"([^"]+)"',
            text,
            flags=re.IGNORECASE,
        )
        if challenge_match is None or difficulty_match is None or cookie_match is None:
            return {}
        challenge = str(challenge_match.group(1) or "").strip()
        cookie_name = str(cookie_match.group(1) or "").strip()
        cookie_path = str(path_match.group(1) or "/").strip() or "/"
        if not challenge or not cookie_name:
            return {}
        try:
            difficulty = max(1, int(float(str(difficulty_match.group(1) or "4"))))
        except ValueError:
            difficulty = 4
        return {
            "challenge": challenge,
            "difficulty": difficulty,
            "cookie_name": cookie_name,
            "cookie_path": cookie_path,
        }

    @staticmethod
    def _solve_pmc_pow_nonce(
        challenge: str, difficulty: int, *, max_iterations: int = 10_000_000
    ) -> int:
        capped_difficulty = max(1, min(6, int(difficulty)))
        target = "0" * capped_difficulty
        for nonce in range(max_iterations):
            digest = hashlib.sha256(f"{challenge}{nonce}".encode("utf-8")).hexdigest()
            if digest.startswith(target):
                return nonce
        raise RuntimeError(
            f"PMC proof-of-work challenge exceeded {max_iterations} iterations "
            f"(difficulty={capped_difficulty})."
        )

    def _write_httpx_pdf_atomically(
        self,
        response: Any,
        *,
        output_path: Path,
        content_type: str,
    ) -> None:
        declared_length = _parse_content_length(getattr(response, "headers", None))
        if declared_length is not None and declared_length > self.max_bytes:
            raise ValueError(
                f"PDF is too large ({declared_length} bytes). Max is {self.max_bytes} bytes."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Optional[Path] = None
        try:
            temp_handle = tempfile.NamedTemporaryFile(
                mode="wb",
                delete=False,
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".part",
            )
            temp_path = Path(temp_handle.name)
            size = 0
            with temp_handle as handle:
                for chunk in response.iter_bytes():
                    if not chunk:
                        continue
                    size += len(chunk)
                    if size > self.max_bytes:
                        raise ValueError(
                            f"PDF is too large ({size} bytes). Max is {self.max_bytes} bytes."
                        )
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            if size == 0 or not self._looks_like_pdf_file(temp_path, content_type):
                raise ValueError("Downloaded file is not a valid PDF.")
            os.replace(temp_path, output_path)
            temp_path = None
        finally:
            if temp_path is not None:
                with contextlib.suppress(OSError):
                    temp_path.unlink(missing_ok=True)

    def _download_with_pmc_pow_stdlib(
        self,
        *,
        candidate_url: str,
        source_url: str,
        output_path: Path,
        headers: dict[str, str],
        max_challenge_html_bytes: int,
    ) -> tuple[bool, str]:
        """Stdlib IP-pinned PMC PoW fallback when optional ``httpx`` is unavailable."""
        temp_path: Optional[Path] = None
        try:
            init_req = urllib.request.Request(  # noqa: S310 - validated by caller & safe_urlopen
                candidate_url,
                headers=dict(headers),
                method="GET",
            )
            with safe_urlopen(
                init_req,
                timeout=60,
                allow_private=False,
                max_redirects=5,
                urlopen_func=urllib.request.urlopen,
            ) as initial:
                content_type = str(initial.headers.get("Content-Type") or "").lower()
                if content_type.startswith("application/pdf"):
                    declared = _parse_content_length(initial.headers)
                    if declared is not None and declared > self.max_bytes:
                        raise ValueError(
                            f"PDF is too large ({declared} bytes). Max is {self.max_bytes} bytes."
                        )
                    self._stream_urllib_pdf_atomically(
                        initial, output_path=output_path, content_type=content_type
                    )
                    return True, ""
                initial_bytes = read_bounded(
                    initial,
                    max_challenge_html_bytes,
                    label="PMC challenge page",
                )
            initial_text = initial_bytes.decode("utf-8", errors="replace")
            params = self._extract_pmc_pow_params(initial_text)
            if not params:
                return (
                    False,
                    "Failed to save PDF: no PMC challenge parameters found.",
                )
            challenge = str(params.get("challenge") or "").strip()
            difficulty = int(params.get("difficulty") or 4)
            cookie_name = str(params.get("cookie_name") or "").strip()
            if not challenge or not cookie_name or difficulty > 6:
                return (
                    False,
                    "Failed to save PDF: invalid PMC challenge parameters.",
                )
            nonce = self._solve_pmc_pow_nonce(challenge, difficulty)
            solved_headers = dict(headers)
            solved_headers["Cookie"] = f"{cookie_name}={challenge},{nonce}"
            pdf_req = urllib.request.Request(  # noqa: S310 - validated by caller & safe_urlopen
                candidate_url,
                headers=solved_headers,
                method="GET",
            )
            with safe_urlopen(
                pdf_req,
                timeout=60,
                allow_private=False,
                max_redirects=5,
                urlopen_func=urllib.request.urlopen,
            ) as response:
                ctype = str(response.headers.get("Content-Type") or "").lower()
                if not ctype.startswith("application/pdf"):
                    return (
                        False,
                        f"Failed to save PDF: content-type '{ctype or 'unknown'}' not allowed",
                    )
                self._stream_urllib_pdf_atomically(
                    response, output_path=output_path, content_type=ctype
                )
            return True, ""
        except Exception as exc:
            with contextlib.suppress(OSError):
                if temp_path is not None and temp_path.exists():
                    temp_path.unlink()
            return False, f"Failed to save PDF: {exc}"

    def _stream_urllib_pdf_atomically(
        self,
        response: Any,
        *,
        output_path: Path,
        content_type: str,
    ) -> None:
        declared_length = _parse_content_length(getattr(response, "headers", None))
        if declared_length is not None and declared_length > self.max_bytes:
            raise ValueError(
                f"PDF is too large ({declared_length} bytes). Max is {self.max_bytes} bytes."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Optional[Path] = None
        try:
            temp_handle = tempfile.NamedTemporaryFile(
                mode="wb",
                delete=False,
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".part",
            )
            temp_path = Path(temp_handle.name)
            size = 0
            checked_header = False
            with temp_handle as handle:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    if not checked_header:
                        checked_header = True
                        if self._chunk_is_obviously_non_pdf(chunk, content_type):
                            raise ValueError("Downloaded file is not a valid PDF.")
                    size += len(chunk)
                    if size > self.max_bytes:
                        raise ValueError(
                            f"PDF is too large ({size} bytes). Max is {self.max_bytes} bytes."
                        )
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            if size == 0 or not self._looks_like_pdf_file(temp_path, content_type):
                raise ValueError("Downloaded file is not a valid PDF.")
            os.replace(temp_path, output_path)
            temp_path = None
        finally:
            if temp_path is not None:
                with contextlib.suppress(OSError):
                    temp_path.unlink(missing_ok=True)

    def _download_with_pmc_pow(
        self,
        *,
        candidate_url: str,
        source_url: str,
        output_path: Path,
    ) -> tuple[bool, str]:
        parsed = urllib.parse.urlparse(candidate_url)
        if not self._is_pmc_host(parsed):
            return False, "Failed to save PDF: unsupported PMC host."
        host = str(parsed.hostname or "").strip().lower().rstrip(".")

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            ),
            "Accept": "application/pdf,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": source_url,
        }
        max_challenge_html_bytes = 2 * 1024 * 1024

        try:
            import httpx
        except ImportError:
            return self._download_with_pmc_pow_stdlib(
                candidate_url=candidate_url,
                source_url=source_url,
                output_path=output_path,
                headers=headers,
                max_challenge_html_bytes=max_challenge_html_bytes,
            )
        except Exception as exc:
            return False, f"Failed to save PDF: {exc}"

        def _guard_pmc_request(request: object) -> None:
            req_url = str(getattr(request, "url", "") or "")
            _, pinned_ips = resolve_http_url_ips(
                req_url,
                allowed_schemes=("http", "https"),
                allow_private=False,
                resolve_dns=True,
            )
            extensions = getattr(request, "extensions", None)
            if isinstance(extensions, dict) and pinned_ips:
                extensions[_SYNC_VALIDATED_TARGET_EXT_KEY] = (req_url, pinned_ips)

        client_kwargs: dict[str, Any] = {
            "follow_redirects": True,
            "max_redirects": 5,
            "timeout": 60.0,
            "trust_env": False,
            "event_hooks": {"request": [_guard_pmc_request]},
        }
        pinned_transport = _build_pinned_sync_httpx_transport(httpx)
        if pinned_transport is not None:
            client_kwargs["transport"] = pinned_transport

        client_entered = False
        try:
            with httpx.Client(**client_kwargs) as client:
                client_entered = True
                with client.stream("GET", candidate_url, headers=headers) as initial:
                    initial_final_url = str(getattr(initial, "url", "") or "")
                    if initial_final_url and initial_final_url != candidate_url:
                        validate_http_url(
                            initial_final_url,
                            allowed_schemes=("http", "https"),
                            allow_private=False,
                            resolve_dns=True,
                        )
                    content_type = str(
                        initial.headers.get("content-type") or ""
                    ).lower()
                    if content_type.startswith("application/pdf"):
                        initial.raise_for_status()
                        self._write_httpx_pdf_atomically(
                            initial,
                            output_path=output_path,
                            content_type=content_type,
                        )
                        return True, ""

                    declared_html = _parse_content_length(initial.headers)
                    if (
                        declared_html is not None
                        and declared_html > max_challenge_html_bytes
                    ):
                        raise ValueError(
                            f"PMC challenge page exceeded {max_challenge_html_bytes} byte limit."
                        )
                    html_chunks: list[bytes] = []
                    html_size = 0
                    for chunk in initial.iter_bytes():
                        if not chunk:
                            continue
                        html_size += len(chunk)
                        if html_size > max_challenge_html_bytes:
                            raise ValueError(
                                f"PMC challenge page exceeded {max_challenge_html_bytes} byte limit."
                            )
                        html_chunks.append(chunk)
                    initial_text = b"".join(html_chunks).decode(
                        "utf-8", errors="replace"
                    )
                params = self._extract_pmc_pow_params(initial_text)
                if not params:
                    return (
                        False,
                        "Failed to save PDF: no PMC challenge parameters found.",
                    )
                challenge = str(params.get("challenge") or "").strip()
                difficulty = int(params.get("difficulty") or 4)
                cookie_name = str(params.get("cookie_name") or "").strip()
                cookie_path = str(params.get("cookie_path") or "/").strip() or "/"
                if not challenge or not cookie_name or difficulty > 6:
                    return (
                        False,
                        "Failed to save PDF: invalid PMC challenge parameters.",
                    )
                nonce = self._solve_pmc_pow_nonce(challenge, difficulty)
                client.cookies.set(
                    cookie_name,
                    f"{challenge},{nonce}",
                    domain=host,
                    path=cookie_path,
                )
                with client.stream("GET", candidate_url, headers=headers) as response:
                    final_url = str(getattr(response, "url", "") or "")
                    if final_url and final_url != candidate_url:
                        validate_http_url(
                            final_url,
                            allowed_schemes=("http", "https"),
                            allow_private=False,
                            resolve_dns=True,
                        )
                    response.raise_for_status()
                    ctype = str(response.headers.get("content-type") or "").lower()
                    if not ctype.startswith("application/pdf"):
                        return (
                            False,
                            f"Failed to save PDF: content-type '{ctype or 'unknown'}' not allowed",
                        )
                    self._write_httpx_pdf_atomically(
                        response,
                        output_path=output_path,
                        content_type=ctype,
                    )
        except Exception as exc:
            return False, f"Failed to save PDF: {exc}"
        finally:
            if pinned_transport is not None and not client_entered:
                with contextlib.suppress(Exception):
                    pinned_transport.close()
        return True, ""

    def run(self) -> None:  # pragma: no cover - network + filesystem
        saved_path = ""
        message = ""
        error = ""
        output_path: Optional[Path] = None
        last_exc: Optional[Exception] = None
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            urls = self._candidate_download_urls(self.download_url)
            content_type = ""
            for candidate_url in urls:
                parsed_candidate = urllib.parse.urlparse(candidate_url)
                if (
                    str(parsed_candidate.scheme or "").strip().lower()
                    not in {"http", "https"}
                    or not parsed_candidate.hostname
                ):
                    continue
                request = urllib.request.Request(  # noqa: S310 - scheme validated above
                    candidate_url,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/122.0.0.0 Safari/537.36"
                        ),
                        "Accept": "application/pdf,*/*;q=0.8",
                        "Accept-Language": "en-US,en;q=0.9",
                        "Referer": self.source_url,
                    },
                    method="GET",
                )
                temp_path: Optional[Path] = None
                try:
                    with safe_urlopen(
                        request,
                        timeout=60,
                        allow_private=False,
                        urlopen_func=urllib.request.urlopen,
                    ) as response:
                        content_type = str(
                            response.headers.get("Content-Type") or ""
                        ).lower()
                        declared_length = _parse_content_length(response.headers)
                        if (
                            declared_length is not None
                            and declared_length > self.max_bytes
                        ):
                            raise ValueError(
                                f"PDF is too large ({declared_length} bytes). Max is {self.max_bytes} bytes."
                            )
                        disposition = str(
                            response.headers.get("Content-Disposition") or ""
                        ).strip()
                        resolved_url = (
                            str(response.geturl() or "").strip() or candidate_url
                        )
                        file_name = (
                            self._filename_from_content_disposition(disposition)
                            or self._filename_from_url(resolved_url)
                            or self._filename_from_url(self.source_url)
                            or "download.pdf"
                        )
                        file_name = self._safe_name(file_name)
                        if not file_name.lower().endswith(".pdf"):
                            file_name = f"{Path(file_name).stem}.pdf"
                        output_path = self._unique_path(self.output_dir / file_name)
                        size = 0
                        temp_handle = tempfile.NamedTemporaryFile(
                            mode="wb",
                            delete=False,
                            dir=self.output_dir,
                            prefix=f".{output_path.name}.",
                            suffix=".part",
                        )
                        temp_path = Path(temp_handle.name)
                        with temp_handle as handle:
                            checked_header = False
                            while True:
                                chunk = response.read(8192)
                                if not chunk:
                                    break
                                if not checked_header:
                                    checked_header = True
                                    if self._chunk_is_obviously_non_pdf(
                                        chunk, content_type
                                    ):
                                        raise ValueError(
                                            "Downloaded file is not a valid PDF."
                                        )
                                size += len(chunk)
                                if size > self.max_bytes:
                                    raise ValueError(
                                        f"PDF is too large ({size} bytes). Max is {self.max_bytes} bytes."
                                    )
                                handle.write(chunk)
                            handle.flush()
                            os.fsync(handle.fileno())
                    if temp_path is None or not self._looks_like_pdf_file(
                        temp_path, content_type
                    ):
                        raise ValueError("Downloaded file is not a valid PDF.")
                    os.replace(temp_path, output_path)
                    temp_path = None
                    break
                except Exception as exc:
                    last_exc = exc
                    with contextlib.suppress(OSError):
                        if temp_path is not None and temp_path.exists():
                            temp_path.unlink()
                    temp_path = None
                    if self._is_pmc_host(parsed_candidate):
                        if output_path is None:
                            file_name = (
                                self._filename_from_url(candidate_url)
                                or self._filename_from_url(self.source_url)
                                or "download.pdf"
                            )
                            file_name = self._safe_name(file_name)
                            if not file_name.lower().endswith(".pdf"):
                                file_name = f"{Path(file_name).stem}.pdf"
                            output_path = self._unique_path(self.output_dir / file_name)
                        solved, pow_error = self._download_with_pmc_pow(
                            candidate_url=candidate_url,
                            source_url=self.source_url,
                            output_path=output_path,
                        )
                        if solved:
                            content_type = "application/pdf"
                            break
                        if pow_error:
                            last_exc = RuntimeError(pow_error)
                    with contextlib.suppress(OSError):
                        if output_path is not None and output_path.exists():
                            output_path.unlink()
                    output_path = None
                    continue

            if output_path is None:
                if last_exc is not None:
                    raise last_exc
                raise ValueError("No valid download URL resolved.")

            if not self._looks_like_pdf_file(output_path, content_type):
                output_path.unlink(missing_ok=True)
                raise ValueError("Downloaded file is not a valid PDF.")

            saved_path = str(output_path)
            message = f"Saved PDF: {output_path.name}"
        except Exception as exc:
            with contextlib.suppress(OSError):
                if output_path is not None and output_path.exists():
                    output_path.unlink()
            error = f"Failed to save PDF: {exc}"

        _safe_invoke_widget(
            self.widget,
            "_on_pdf_saved_from_web",
            QtCore.Q_ARG(str, saved_path),
            QtCore.Q_ARG(str, message),
            QtCore.Q_ARG(str, error),
            QtCore.Q_ARG(str, self.download_url),
        )


class _FetchContextImageTask(QtCore.QRunnable):
    """Background task to fetch a remote context-menu image off the GUI thread."""

    def __init__(
        self,
        widget: QtCore.QObject,
        *,
        image_src: str,
        source_url: str,
    ) -> None:
        super().__init__()
        self.widget = widget
        self.image_src = str(image_src or "").strip()
        self.source_url = str(source_url or "").strip()

    def run(self) -> None:  # pragma: no cover - network + filesystem
        image_path, error = _fetch_remote_context_image(
            self.image_src,
            urlopen_func=urllib.request.urlopen,
        )

        _safe_invoke_widget(
            self.widget,
            "_on_context_image_fetched",
            QtCore.Q_ARG(str, image_path),
            QtCore.Q_ARG(str, self.image_src),
            QtCore.Q_ARG(str, self.source_url),
            QtCore.Q_ARG(str, error),
        )


class _SpeakToken:
    def __init__(self) -> None:
        self.cancelled = False


class _WebSpeakTask(QtCore.QRunnable):
    """Background task to stream TTS chunks for selected web text."""

    def __init__(
        self,
        widget: QtCore.QObject,
        text: str,
        tts_settings: Dict[str, object],
        token: Optional[_SpeakToken] = None,
    ) -> None:
        super().__init__()
        self.widget = widget
        self.text = text
        self.tts_settings = tts_settings
        self.token = token

    def run(self) -> None:  # pragma: no cover - involves audio device/TTS backends
        try:
            text = str(self.text or "").strip()
            if not text:
                return
            chunks = self._chunk_text(text)
            if not chunks:
                return

            def cancelled() -> bool:
                return bool(self.token is not None and self.token.cancelled)

            import threading

            from annolid.agents.tts_router import synthesize_tts
            from annolid.utils.audio_playback import play_audio_buffer

            def synthesize(chunk: str):
                if cancelled():
                    return None
                audio_data = synthesize_tts(chunk, self.tts_settings)
                if cancelled():
                    return None
                if not audio_data:
                    raise RuntimeError("No audio returned by TTS engine.")
                return audio_data

            def _spawn_synth(chunk: str):
                done = threading.Event()
                box: dict[str, Any] = {}

                def _worker() -> None:
                    try:
                        box["result"] = synthesize(chunk)
                    except BaseException as inner_exc:
                        box["error"] = inner_exc
                    finally:
                        done.set()

                threading.Thread(
                    target=_worker,
                    name="annolid-web-tts-synth",
                    daemon=True,
                ).start()
                return done, box

            def _await_synth(job):
                done, box = job
                while not done.wait(timeout=0.05):
                    if cancelled():
                        return False, None
                if cancelled():
                    return False, None
                if "error" in box:
                    raise box["error"]
                return True, box.get("result")

            current_job = _spawn_synth(chunks[0])
            for idx in range(len(chunks)):
                if cancelled():
                    return
                ok, result = _await_synth(current_job)
                if not ok or result is None or cancelled():
                    return
                samples, sample_rate = result
                next_job = None
                if idx + 1 < len(chunks) and not cancelled():
                    next_job = _spawn_synth(chunks[idx + 1])
                _safe_invoke_widget(
                    self.widget,
                    "_on_speak_status",
                    QtCore.Q_ARG(
                        str, f"Speaking selected text ({idx + 1}/{len(chunks)})…"
                    ),
                )
                if cancelled():
                    return
                played = play_audio_buffer(samples, int(sample_rate), blocking=True)
                if cancelled():
                    return
                if not played:
                    raise RuntimeError("No usable audio device found.")
                if next_job is None:
                    break
                current_job = next_job

            if not cancelled():
                _safe_invoke_widget(
                    self.widget,
                    "_on_speak_status",
                    QtCore.Q_ARG(str, "Finished speaking selected text."),
                )
        except Exception as exc:
            _safe_invoke_widget(
                self.widget,
                "_on_speak_status",
                QtCore.Q_ARG(str, f"Speak selection failed: {exc}"),
            )
        finally:
            _safe_invoke_widget(
                self.widget,
                "_on_speak_finished",
            )

    @staticmethod
    def _chunk_text(text: str, max_chars: int = 420) -> list[str]:
        cleaned = re.sub(r"\s+", " ", str(text or "").strip())
        if not cleaned:
            return []
        sentences = re.split(r"(?<=[.!?。！？])\s+", cleaned)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return [cleaned]

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            sentence_len = len(sentence)
            add_len = sentence_len + (1 if current else 0)
            if current and current_len + add_len > max_chars:
                chunks.append(" ".join(current))
                current = [sentence]
                current_len = sentence_len
            else:
                current.append(sentence)
                current_len += add_len
            if sentence_len > max_chars:
                if current:
                    chunks.append(" ".join(current[:-1]).strip())
                current = []
                current_len = 0
                words = sentence.split()
                piece: list[str] = []
                piece_len = 0
                for word in words:
                    extra = len(word) + (1 if piece else 0)
                    if piece and piece_len + extra > max_chars:
                        chunks.append(" ".join(piece))
                        piece = [word]
                        piece_len = len(word)
                    else:
                        piece.append(word)
                        piece_len += extra
                if piece:
                    current = [" ".join(piece)]
                    current_len = len(current[0])

        if current:
            chunks.append(" ".join(current))
        return [c for c in chunks if c.strip()]


__all__ = [
    "_FetchContextImageTask",
    "_SavePdfTask",
    "_SpeakToken",
    "_WebSpeakTask",
    "_build_pinned_sync_httpx_transport",
]
