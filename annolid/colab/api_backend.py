"""Native Google Colab REST API (v1beta) + Jupyter proxy execution backend."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
import http.client
import inspect
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request
import uuid

from annolid.utils.safe_http import (
    build_http_request,
    read_bounded,
    safe_urlopen,
    validate_http_url,
)

from .auth import ColabAuthManager, ColabAuthRequiredError
from .cli_backend import LogCallback, _emit_log
from .models import (
    ColabRuntimeInfo,
    ColabRuntimeSpec,
    accelerator_to_api_spec,
)

logger = logging.getLogger(__name__)

COLAB_API_BASE = "https://colaboratory.googleapis.com/v1beta"


# ---------------------------------------------------------------------------
# Backend 2: Native Google Colab REST API (v1beta) + Jupyter Proxy
# ---------------------------------------------------------------------------


class ColabApiBackend:
    """Cross-platform native client for `colaboratory.googleapis.com/v1beta` + Jupyter API."""

    _CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB chunks for Contents API uploads
    _STREAM_DOWNLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming binary reads
    _LARGE_UPLOAD_WARN_BYTES = 100 * 1024 * 1024  # 100 MiB advisory threshold
    _TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
    _MAX_RETRIES = 4
    _RETRY_BASE_SECONDS = 1.0

    def __init__(
        self,
        auth_manager: ColabAuthManager,
        *,
        api_base: str = COLAB_API_BASE,
        auth_mode: str = "auto",
        timeout_s: float = 60.0,
    ) -> None:
        self._auth = auth_manager
        self._api_base = str(api_base or COLAB_API_BASE).rstrip("/")
        self._auth_mode = str(auth_mode or "auto").strip().lower()
        self._timeout_s = float(timeout_s)

    @property
    def name(self) -> str:
        return "api"

    def _bearer_headers(self) -> dict[str, str]:
        token = self._auth.get_colab_api_access_token(auth_mode=self._auth_mode)
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        get_qp = getattr(self._auth, "get_colab_api_quota_project", None)
        if callable(get_qp):
            quota_project = str(get_qp() or "").strip()
            if quota_project:
                headers["X-Goog-User-Project"] = quota_project
        return headers

    def _retry_delay_seconds(
        self, attempt: int, exc: Optional[BaseException] = None
    ) -> float:
        hdrs = getattr(exc, "headers", None) if exc is not None else None
        if hdrs is not None and hasattr(hdrs, "get"):
            raw_ra = hdrs.get("Retry-After") or hdrs.get("retry-after")
            if raw_ra is not None:
                try:
                    parsed = float(str(raw_ra).strip())
                    if parsed >= 0:
                        return min(30.0, parsed)
                except ValueError:
                    pass
        return min(30.0, float(self._RETRY_BASE_SECONDS) * (2**attempt))

    def _sleep_backoff(self, attempt: int, exc: Optional[BaseException] = None) -> None:
        delay = self._retry_delay_seconds(attempt, exc)
        if delay > 0:
            time.sleep(delay)

    @staticmethod
    def _summarize_error_body(err_body: str) -> str:
        raw = str(err_body or "").strip()
        if not raw:
            return ""
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict):
                    status = str(err.get("status") or "").strip()
                    msg = str(err.get("message") or "").strip()
                    if status and msg:
                        return f"{status}: {msg}"
                    if msg:
                        return msg
                elif isinstance(err, str) and err.strip():
                    return err.strip()
        except (json.JSONDecodeError, ValueError, TypeError):
            logger.debug("Colab API error body is not JSON; using first line summary")
        first_line = raw.splitlines()[0].strip()
        return first_line[:300]

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        body: Any = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        active_headers = dict(headers)
        refreshed_bearer = False
        last_exc: Optional[Exception] = None
        for attempt in range(self._MAX_RETRIES + 1):
            req = build_http_request(
                url,
                data=data,
                headers=active_headers,
                method=method.upper(),
                allow_private=False,
                allow_loopback=True,
                allow_http_only_for_loopback=True,
            )
            try:
                with safe_urlopen(
                    req,
                    timeout=float(timeout or self._timeout_s),
                    allow_private=False,
                    allow_loopback=True,
                    allow_http_only_for_loopback=True,
                    urlopen_func=urllib.request.urlopen,
                ) as resp:
                    raw = (
                        read_bounded(resp, 20 * 1024 * 1024, label="Colab API response")
                        .decode("utf-8", errors="replace")
                        .strip()
                    )
                    if not raw:
                        return {}
                    parsed = json.loads(raw)
                    return parsed if isinstance(parsed, dict) else {"data": parsed}
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = read_bounded(
                        exc, 256 * 1024, label="Colab API error body"
                    ).decode("utf-8", errors="replace")
                except (
                    OSError,
                    http.client.HTTPException,
                    ValueError,
                    TypeError,
                    AttributeError,
                ):
                    logger.debug("Failed reading Colab API error body", exc_info=True)
                if (
                    exc.code == 401
                    and not refreshed_bearer
                    and url.startswith(self._api_base)
                    and "Authorization" in active_headers
                ):
                    refreshed_bearer = True
                    try:
                        new_headers = self._bearer_headers()
                    except Exception:
                        new_headers = {}
                    if new_headers.get("Authorization") and new_headers.get(
                        "Authorization"
                    ) != active_headers.get("Authorization"):
                        active_headers = new_headers
                        last_exc = exc
                        continue
                if (
                    exc.code in self._TRANSIENT_HTTP_CODES
                    and attempt < self._MAX_RETRIES
                ):
                    self._sleep_backoff(attempt, exc)
                    last_exc = exc
                    continue
                summary = self._summarize_error_body(err_body)
                if exc.code in {401, 403}:
                    if "quota project" in summary.lower():
                        raise ColabAuthRequiredError(
                            f"Google Colab API authorization failed (HTTP {exc.code}): {summary}. "
                            "Set an ADC quota project with "
                            "`gcloud auth application-default set-quota-project <PROJECT_ID>` "
                            "(or set `GOOGLE_CLOUD_QUOTA_PROJECT=<PROJECT_ID>`), "
                            "or use `--backend cli` with your personal Google account.",
                            backend="api",
                            auth_status=self._auth.get_auth_status(),
                        ) from exc
                    raise ColabAuthRequiredError(
                        f"Google Colab API authorization failed (HTTP {exc.code}): {summary}. "
                        "Ensure your token includes the `https://www.googleapis.com/auth/colaboratory` scope "
                        "and run `annolid-run colab auth login --method oauth2` (or `--method adc`).",
                        backend="api",
                        auth_status=self._auth.get_auth_status(),
                    ) from exc
                raise RuntimeError(
                    f"Google Colab API request failed ({method} {url}, HTTP {exc.code}): {summary}"
                ) from exc
            except urllib.error.URLError as exc:
                if attempt < self._MAX_RETRIES:
                    self._sleep_backoff(attempt)
                    last_exc = exc
                    continue
                raise RuntimeError(
                    f"Network error contacting Google Colab API ({url}): {exc.reason}"
                ) from exc
        raise RuntimeError(
            f"Google Colab API request failed after retries ({method} {url}): {last_exc}"
        )

    @staticmethod
    def is_proxy_token_expiring(
        runtime: ColabRuntimeInfo, *, min_ttl_seconds: int = 300
    ) -> bool:
        raw = str(runtime.expire_time or "").strip()
        if not raw:
            return False
        try:
            iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            expiry = datetime.fromisoformat(iso)
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
            remaining = (expiry - datetime.now(timezone.utc)).total_seconds()
            return remaining <= float(min_ttl_seconds)
        except Exception:
            return False

    def refresh_runtime_connection(
        self,
        runtime: ColabRuntimeInfo,
        *,
        force: bool = False,
        min_ttl_seconds: int = 300,
        log_callback: LogCallback = None,
    ) -> ColabRuntimeInfo:
        """Refresh a short-lived Colab Jupyter proxy token before or on expiry."""
        if not runtime.name:
            return runtime
        if not force and not self.is_proxy_token_expiring(
            runtime, min_ttl_seconds=min_ttl_seconds
        ):
            return runtime
        _emit_log(
            log_callback,
            f"Refreshing Colab runtime proxy token for '{runtime.name}'...",
        )
        refreshed = self.get_runtime(runtime.name)
        if refreshed.proxy_url and refreshed.proxy_token:
            return refreshed
        return runtime

    def list_runtime_specs(self) -> list[ColabRuntimeSpec]:
        payload = self._request_json(
            "GET",
            f"{self._api_base}/runtimespecs",
            headers=self._bearer_headers(),
        )
        specs: list[ColabRuntimeSpec] = []
        for item in list(payload.get("runtimeSpecs") or []):
            if not isinstance(item, dict):
                continue
            key = item.get("key") or {}
            if not isinstance(key, dict):
                continue
            specs.append(
                ColabRuntimeSpec(
                    variant=str(key.get("variant") or ""),
                    accelerator=str(key.get("accelerator") or "NONE"),
                    shape=str(key.get("shape") or "SHAPE_STANDARD"),
                    eligible=bool(item.get("eligible", False)),
                )
            )
        return specs

    def list_runtimes(self) -> list[ColabRuntimeInfo]:
        payload = self._request_json(
            "GET",
            f"{self._api_base}/runtimes",
            headers=self._bearer_headers(),
        )
        return [
            self._parse_runtime(item)
            for item in list(payload.get("runtimes") or [])
            if isinstance(item, dict)
        ]

    def _parse_runtime(self, payload: dict[str, Any]) -> ColabRuntimeInfo:
        spec = payload.get("runtimeSpec") or {}
        conn = payload.get("connectionInfo") or {}
        return ColabRuntimeInfo(
            name=str(payload.get("name") or ""),
            backend="api",
            session_name=str(payload.get("name") or "").split("/")[-1],
            accelerator=str(spec.get("accelerator") or ""),
            variant=str(spec.get("variant") or ""),
            shape=str(spec.get("shape") or ""),
            state=str(payload.get("state") or "ACTIVE"),
            proxy_url=str(conn.get("url") or "").rstrip("/"),
            proxy_token=str(conn.get("token") or ""),
            expire_time=str(conn.get("expireTime") or ""),
        )

    def _select_runtime_spec(
        self, accelerator: str, *, high_mem: bool = False
    ) -> dict[str, str]:
        desired = accelerator_to_api_spec(accelerator, high_mem=high_mem)
        try:
            specs = self.list_runtime_specs()
        except Exception:
            return desired

        eligible = [s for s in specs if s.eligible]
        for spec in eligible:
            if (
                spec.variant == desired["variant"]
                and spec.accelerator.upper() == desired["accelerator"].upper()
                and spec.shape == desired["shape"]
            ):
                return {
                    "variant": spec.variant,
                    "accelerator": spec.accelerator,
                    "shape": spec.shape,
                }
        for spec in eligible:
            if (
                spec.variant == desired["variant"]
                and spec.accelerator.upper() == desired["accelerator"].upper()
            ):
                return {
                    "variant": spec.variant,
                    "accelerator": spec.accelerator,
                    "shape": spec.shape,
                }
        return desired

    def create_runtime(
        self,
        *,
        accelerator: str = "T4",
        high_mem: bool = False,
        log_callback: LogCallback = None,
    ) -> ColabRuntimeInfo:
        spec = self._select_runtime_spec(accelerator, high_mem=high_mem)
        request_id = str(uuid.uuid4())
        _emit_log(
            log_callback,
            f"Provisioning Colab API runtime ({spec['variant']} / {spec['accelerator']} / {spec['shape']})...",
        )
        created = self._request_json(
            "POST",
            f"{self._api_base}/runtimes?requestId={urllib.parse.quote(request_id)}",
            headers=self._bearer_headers(),
            body={"runtimeSpec": spec},
            timeout=180.0,
        )
        info = self._parse_runtime(created)
        if info.name and (not info.proxy_url or not info.proxy_token):
            info = self.get_runtime(info.name)
        if not info.proxy_url or not info.proxy_token:
            raise RuntimeError(
                f"Provisioned Colab runtime {info.name!r} did not return Jupyter connectionInfo."
            )
        return info

    def get_runtime(self, runtime_name: str) -> ColabRuntimeInfo:
        clean = str(runtime_name or "").strip().lstrip("/")
        if not clean.startswith("runtimes/"):
            clean = f"runtimes/{clean}"
        payload = self._request_json(
            "GET",
            f"{self._api_base}/{clean}",
            headers=self._bearer_headers(),
        )
        return self._parse_runtime(payload)

    def delete_runtime(self, runtime_name: str) -> None:
        clean = str(runtime_name or "").strip().lstrip("/")
        if not clean.startswith("runtimes/"):
            clean = f"runtimes/{clean}"
        self._request_json(
            "DELETE",
            f"{self._api_base}/{clean}",
            headers=self._bearer_headers(),
        )

    @staticmethod
    def _proxy_headers(runtime: ColabRuntimeInfo) -> dict[str, str]:
        return {
            "X-Colab-Runtime-Proxy-Token": runtime.proxy_token,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _ensure_remote_directory(
        self, runtime: ColabRuntimeInfo, remote_dir: str
    ) -> None:
        parts = [p for p in remote_dir.strip("/").split("/") if p]
        current = ""
        for part in parts:
            current = f"{current}/{part}" if current else part
            encoded = urllib.parse.quote(current, safe="/")
            url = f"{runtime.proxy_url}/api/contents/{encoded}"
            try:
                self._request_json(
                    "PUT",
                    url,
                    headers=self._proxy_headers(runtime),
                    body={"type": "directory"},
                    timeout=30.0,
                )
            except ColabAuthRequiredError:
                raise
            except RuntimeError:
                # Directory may already exist on the remote runtime.
                pass

    def _proxy_request_json(
        self,
        runtime: ColabRuntimeInfo,
        method: str,
        path_and_query: str,
        *,
        body: Any = None,
        timeout: Optional[float] = None,
        log_callback: LogCallback = None,
    ) -> tuple[dict[str, Any], ColabRuntimeInfo]:
        active = self.refresh_runtime_connection(runtime, log_callback=log_callback)
        url = f"{active.proxy_url}{path_and_query}"
        try:
            res = self._request_json(
                method,
                url,
                headers=self._proxy_headers(active),
                body=body,
                timeout=timeout,
            )
            return res, active
        except RuntimeError as exc:
            text = str(exc)
            if active.name and ("HTTP 401" in text or "HTTP 403" in text):
                refreshed = self.refresh_runtime_connection(
                    active, force=True, log_callback=log_callback
                )
                if refreshed.proxy_token != active.proxy_token:
                    res = self._request_json(
                        method,
                        f"{refreshed.proxy_url}{path_and_query}",
                        headers=self._proxy_headers(refreshed),
                        body=body,
                        timeout=timeout,
                    )
                    return res, refreshed
            raise

    def upload_file(
        self,
        *,
        runtime: ColabRuntimeInfo,
        local_path: Path,
        remote_path: str,
        log_callback: LogCallback = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> ColabRuntimeInfo:
        active = self.refresh_runtime_connection(runtime, log_callback=log_callback)
        rel = remote_path.lstrip("/")
        if rel.startswith("content/"):
            rel = rel[len("content/") :]
        parent_rel = str(Path(rel).parent.as_posix())
        if parent_rel and parent_rel != ".":
            self._ensure_remote_directory(active, parent_rel)

        encoded = urllib.parse.quote(rel, safe="/")
        path_q = f"/api/contents/{encoded}"
        total_bytes = int(local_path.stat().st_size)
        total_mb = total_bytes / (1024 * 1024)
        _emit_log(
            log_callback,
            f"Uploading {local_path.name} ({total_mb:.1f} MB) to Colab runtime...",
        )
        if total_bytes >= self._LARGE_UPLOAD_WARN_BYTES:
            _emit_log(
                log_callback,
                f"[INFO] Large bundle ({total_mb:.1f} MB) via Jupyter Contents API: "
                "using 8 MiB retryable chunks. For multi-GB video sets, `--backend cli` "
                "or `--backend notebook` (Google Drive resumable upload) can be faster.",
            )

        if total_bytes <= self._CHUNK_BYTES:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Colab API upload cancelled by user.")
            b64 = base64.b64encode(local_path.read_bytes()).decode("ascii")
            _, active = self._proxy_request_json(
                active,
                "PUT",
                path_q,
                body={"type": "file", "format": "base64", "content": b64},
                timeout=300.0,
                log_callback=log_callback,
            )
            return active

        with open(local_path, "rb") as fh:
            chunk_index = 1
            sent = 0
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Colab API upload cancelled by user.")
                data = fh.read(self._CHUNK_BYTES)
                if not data:
                    break
                sent += len(data)
                is_last = sent >= total_bytes
                payload = {
                    "type": "file",
                    "format": "base64",
                    "content": base64.b64encode(data).decode("ascii"),
                    "chunk": -1 if is_last else chunk_index,
                }
                _, active = self._proxy_request_json(
                    active,
                    "PUT",
                    path_q,
                    body=payload,
                    timeout=300.0,
                    log_callback=log_callback,
                )
                pct = int(round((sent / max(1, total_bytes)) * 100))
                _emit_log(
                    log_callback,
                    f"  uploaded {sent / (1024 * 1024):.1f} / {total_mb:.1f} MB ({pct}%)",
                )
                chunk_index += 1
        return active

    def _stream_download_binary(
        self,
        runtime: ColabRuntimeInfo,
        encoded_rel: str,
        local_path: Path,
        *,
        log_callback: LogCallback = None,
    ) -> tuple[bool, ColabRuntimeInfo]:
        """Stream binary file via Jupyter `/files/` endpoint with O(1) memory."""
        active = self.refresh_runtime_connection(runtime, log_callback=log_callback)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_path.with_name(
            f".{local_path.name}.{os.getpid()}.{uuid.uuid4().hex}.part"
        )
        max_download_bytes = int(
            getattr(self, "_MAX_STREAM_DOWNLOAD_BYTES", 20 * 1024 * 1024 * 1024)
        )
        refreshed_once = False
        try:
            for attempt in range(self._MAX_RETRIES + 1):
                url = f"{active.proxy_url}/files/{encoded_rel}"
                req = build_http_request(
                    url,
                    headers={"X-Colab-Runtime-Proxy-Token": active.proxy_token},
                    method="GET",
                    allow_private=False,
                    allow_loopback=True,
                    allow_http_only_for_loopback=True,
                )
                try:
                    with safe_urlopen(
                        req,
                        timeout=600.0,
                        allow_private=False,
                        allow_loopback=True,
                        allow_http_only_for_loopback=True,
                        urlopen_func=urllib.request.urlopen,
                    ) as resp:
                        downloaded = 0
                        with open(tmp, "wb") as dst:
                            while True:
                                chunk = resp.read(self._STREAM_DOWNLOAD_CHUNK_BYTES)
                                if not chunk:
                                    break
                                downloaded += len(chunk)
                                if (
                                    max_download_bytes > 0
                                    and downloaded > max_download_bytes
                                ):
                                    raise RuntimeError(
                                        f"Colab binary download exceeded max size ({max_download_bytes} bytes)."
                                    )
                                dst.write(chunk)
                    tmp.replace(local_path)
                    return True, active
                except urllib.error.HTTPError as exc:
                    if exc.code in {404, 405, 501}:
                        return False, active
                    if exc.code in {401, 403} and active.name and not refreshed_once:
                        refreshed_once = True
                        active = self.refresh_runtime_connection(
                            active, force=True, log_callback=log_callback
                        )
                        continue
                    if (
                        exc.code in self._TRANSIENT_HTTP_CODES
                        and attempt < self._MAX_RETRIES
                    ):
                        self._sleep_backoff(attempt, exc)
                        continue
                    return False, active
                except urllib.error.URLError:
                    if attempt < self._MAX_RETRIES:
                        self._sleep_backoff(attempt)
                        continue
                    return False, active
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
        return False, active

    def download_file(
        self,
        *,
        runtime: ColabRuntimeInfo,
        remote_path: str,
        local_path: Path,
        log_callback: LogCallback = None,
    ) -> ColabRuntimeInfo:
        active = self.refresh_runtime_connection(runtime, log_callback=log_callback)
        rel = remote_path.lstrip("/")
        if rel.startswith("content/"):
            rel = rel[len("content/") :]
        encoded = urllib.parse.quote(rel, safe="/")
        _emit_log(log_callback, f"Downloading {remote_path} from Colab runtime...")

        # Prefer O(1)-memory binary streaming via Jupyter /files/ endpoint.
        streamed, active = self._stream_download_binary(
            active,
            encoded,
            local_path,
            log_callback=log_callback,
        )
        if streamed:
            return active

        # Fallback: Jupyter Contents API JSON/base64 response.
        payload, active = self._proxy_request_json(
            active,
            "GET",
            f"/api/contents/{encoded}?content=1&type=file",
            timeout=600.0,
            log_callback=log_callback,
        )
        content = payload.get("content")
        fmt = str(payload.get("format") or "").lower()
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_path.with_name(f".{local_path.name}.part")
        try:
            if fmt == "base64" and isinstance(content, str):
                tmp.write_bytes(base64.b64decode(content))
            elif isinstance(content, str):
                tmp.write_text(content, encoding="utf-8")
            else:
                raise RuntimeError(
                    f"Unexpected Jupyter contents response format {fmt!r} for {remote_path}"
                )
            tmp.replace(local_path)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
        return active

    def interrupt_kernel(self, runtime: ColabRuntimeInfo, kernel_id: str) -> None:
        try:
            self._proxy_request_json(
                runtime,
                "POST",
                f"/api/kernels/{urllib.parse.quote(kernel_id)}/interrupt",
                timeout=15.0,
            )
        except (
            ColabAuthRequiredError,
            RuntimeError,
            OSError,
            urllib.error.URLError,
            ValueError,
            TypeError,
        ):
            logger.debug(
                "Best-effort Colab kernel interrupt failed for %s",
                kernel_id,
                exc_info=True,
            )

    def execute_python(
        self,
        *,
        runtime: ColabRuntimeInfo,
        code: str,
        log_callback: LogCallback = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        """Start an ephemeral Jupyter kernel on the runtime and stream execution output."""
        kernel, active = self._proxy_request_json(
            runtime,
            "POST",
            "/api/kernels",
            body={"name": "python3"},
            timeout=60.0,
            log_callback=log_callback,
        )
        kernel_id = str(kernel.get("id") or "").strip()
        if not kernel_id:
            raise RuntimeError("Failed to start Jupyter kernel on Colab runtime.")
        try:
            return asyncio.run(
                self._execute_on_kernel_ws(
                    runtime=active,
                    kernel_id=kernel_id,
                    code=code,
                    log_callback=log_callback,
                    cancel_event=cancel_event,
                )
            )
        finally:
            try:
                self._proxy_request_json(
                    active,
                    "DELETE",
                    f"/api/kernels/{urllib.parse.quote(kernel_id)}",
                    timeout=30.0,
                )
            except (
                ColabAuthRequiredError,
                RuntimeError,
                OSError,
                urllib.error.URLError,
                ValueError,
                TypeError,
            ):
                logger.debug(
                    "Best-effort Colab kernel shutdown failed for %s",
                    kernel_id,
                    exc_info=True,
                )

    _WS_IDLE_TIMEOUT_SECONDS: float = 600.0

    async def _execute_on_kernel_ws(
        self,
        *,
        runtime: ColabRuntimeInfo,
        kernel_id: str,
        code: str,
        log_callback: LogCallback = None,
        cancel_event: Optional[threading.Event] = None,
        idle_timeout_seconds: Optional[float] = None,
    ) -> str:
        try:
            import websockets
        except ImportError as exc:
            raise ImportError(
                "The `websockets` package is required for direct Colab API execution. "
                'Install with `pip install "annolid[annolid_bot]"` (or `pip install websockets`).'
            ) from exc

        safe_proxy_url = validate_http_url(
            runtime.proxy_url,
            allowed_schemes=("https", "http"),
            allow_private=False,
            allow_loopback=True,
            allow_http_only_for_loopback=True,
            resolve_dns=False,
        ).rstrip("/")
        if safe_proxy_url.startswith("https://"):
            ws_base = "wss://" + safe_proxy_url[len("https://") :]
        else:
            ws_base = "ws://" + safe_proxy_url[len("http://") :]
        ws_url = f"{ws_base}/api/kernels/{urllib.parse.quote(kernel_id)}/channels"
        headers = {"X-Colab-Runtime-Proxy-Token": runtime.proxy_token}

        connect_kwargs: dict[str, Any] = {"max_size": 16 * 1024 * 1024}
        sig = inspect.signature(websockets.connect)
        if "additional_headers" in sig.parameters:
            connect_kwargs["additional_headers"] = headers
        else:
            connect_kwargs["extra_headers"] = headers
        if "ping_interval" in sig.parameters:
            connect_kwargs["ping_interval"] = 30
        if "ping_timeout" in sig.parameters:
            connect_kwargs["ping_timeout"] = 30

        msg_id = uuid.uuid4().hex
        session_id = uuid.uuid4().hex
        execute_msg = {
            "header": {
                "msg_id": msg_id,
                "username": "annolid",
                "session": session_id,
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            "channel": "shell",
            "buffers": [],
        }

        collected: list[str] = []
        error_msg: Optional[str] = None
        reply_received = False
        idle_received = False
        max_idle = max(
            1.0,
            float(
                self._WS_IDLE_TIMEOUT_SECONDS
                if idle_timeout_seconds is None
                else idle_timeout_seconds
            ),
        )
        recv_poll_s = min(1.0, max_idle)
        last_activity = time.monotonic()

        async with websockets.connect(ws_url, **connect_kwargs) as ws:
            await ws.send(json.dumps(execute_msg))
            while not (reply_received and idle_received):
                if cancel_event is not None and cancel_event.is_set():
                    await asyncio.to_thread(self.interrupt_kernel, runtime, kernel_id)
                    raise InterruptedError("Colab API execution cancelled by user.")
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=recv_poll_s)
                except asyncio.TimeoutError:
                    if time.monotonic() - last_activity >= max_idle:
                        raise TimeoutError(
                            f"Colab kernel websocket went silent for {max_idle:.0f}s."
                        ) from None
                    continue
                last_activity = time.monotonic()
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                msg = json.loads(raw)
                parent_id = str((msg.get("parent_header") or {}).get("msg_id") or "")
                if parent_id != msg_id:
                    continue
                msg_type = str(
                    msg.get("msg_type")
                    or (msg.get("header") or {}).get("msg_type")
                    or ""
                )
                content = msg.get("content") or {}
                if msg_type == "stream":
                    text = str(content.get("text") or "")
                    if text:
                        collected.append(text)
                        for line in text.splitlines():
                            _emit_log(log_callback, line)
                elif msg_type == "error":
                    ename = str(content.get("ename") or "Error")
                    evalue = str(content.get("evalue") or "")
                    tb_lines = [str(x) for x in (content.get("traceback") or [])]
                    error_msg = f"{ename}: {evalue}".strip(": ")
                    for line in tb_lines:
                        _emit_log(log_callback, line)
                elif msg_type == "execute_reply":
                    reply_received = True
                    if (
                        str(content.get("status") or "").lower() == "error"
                        and not error_msg
                    ):
                        error_msg = (
                            f"{content.get('ename', 'Error')}: {content.get('evalue', '')}"
                        ).strip(": ")
                elif msg_type == "status":
                    if str(content.get("execution_state") or "") == "idle":
                        idle_received = True

        if error_msg:
            raise RuntimeError(f"Colab remote execution error: {error_msg}")
        return "".join(collected)


__all__ = [
    "COLAB_API_BASE",
    "ColabApiBackend",
]
