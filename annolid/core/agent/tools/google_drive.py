from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import mimetypes
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar, Sequence

from .function_base import FunctionTool
from .google_auth import GoogleOAuthHelper


class GoogleDriveTool(FunctionTool):
    """Google Drive tool using shared Google OAuth credentials/token."""

    _SCOPES: ClassVar[list[str]] = ["https://www.googleapis.com/auth/drive"]
    _ACTIONS: ClassVar[set[str]] = {
        "list_files",
        "get_file",
        "create_folder",
        "delete_file",
        "upload_file",
        "download_file",
        "upload_saved_videos",
        "upload_realtime_videos",
    }
    _VIDEO_EXTENSIONS: ClassVar[set[str]] = {
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".m4v",
        ".webm",
    }
    _EXPLICIT_MIMETYPES: ClassVar[dict[str, str]] = {
        ".ipynb": "application/x-ipynb+json",
        ".zip": "application/zip",
        ".gz": "application/gzip",
        ".tgz": "application/gzip",
        ".json": "application/json",
        ".yaml": "text/yaml",
        ".yml": "text/yaml",
        ".csv": "text/csv",
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
        ".pt": "application/octet-stream",
        ".pth": "application/octet-stream",
        ".onnx": "application/octet-stream",
    }

    def __init__(
        self,
        *,
        credentials_file: str = "~/.annolid/agent/google_oauth_credentials.json",
        token_file: str = "~/.annolid/agent/google_oauth_token.json",
        allow_interactive_auth: bool = False,
        allowed_dir: str | Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
        allowed_local_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._credentials_file = str(credentials_file or "").strip()
        self._token_file = str(token_file or "").strip()
        self._allow_interactive_auth = bool(allow_interactive_auth)

        def _dedupe_roots(items: Sequence[str | Path]) -> list[Path]:
            resolved: list[Path] = []
            for item in items:
                raw = str(item or "").strip()
                if not raw:
                    continue
                path = Path(raw).expanduser().resolve()
                if path not in resolved:
                    resolved.append(path)
            return resolved

        self._has_split_roots = (
            allowed_dir is not None or allowed_read_roots is not None
        )
        if self._has_split_roots:
            write_items: list[str | Path] = []
            if allowed_dir is not None and str(allowed_dir).strip():
                write_items.append(allowed_dir)
            self._allowed_write_roots = _dedupe_roots(write_items)
            read_items: list[str | Path] = list(write_items)
            if allowed_read_roots:
                read_items.extend(allowed_read_roots)
            if allowed_local_roots:
                read_items.extend(allowed_local_roots)
            self._allowed_read_roots = _dedupe_roots(read_items)
            self._allowed_local_roots = list(self._allowed_read_roots)
        else:
            legacy_roots = _dedupe_roots(list(allowed_local_roots or []))
            self._allowed_local_roots = legacy_roots
            self._allowed_read_roots = list(legacy_roots)
            self._allowed_write_roots = list(legacy_roots)
        self._service: Any = None
        self._service_local = threading.local()
        self._auth_lock = threading.Lock()

    @property
    def _service_cache(self) -> Any:
        return getattr(self._service_local, "service", None)

    @_service_cache.setter
    def _service_cache(self, value: Any) -> None:
        self._service_local.service = value

    @property
    def _service_cache_key(self) -> tuple[Any, ...] | None:
        return getattr(self._service_local, "cache_key", None)

    @_service_cache_key.setter
    def _service_cache_key(self, value: tuple[Any, ...] | None) -> None:
        self._service_local.cache_key = value

    @property
    def name(self) -> str:
        return "google_drive"

    @property
    def description(self) -> str:
        return (
            "Manage Google Drive files and folders (list/get/create/delete/upload/download) "
            "using Google API OAuth credentials."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": sorted(self._ACTIONS)},
                "query": {
                    "type": "string",
                    "description": "Drive query for list_files, e.g. trashed=false",
                },
                "max_results": {"type": "integer", "minimum": 1, "maximum": 100},
                "file_id": {"type": "string"},
                "folder_name": {"type": "string"},
                "parent_id": {"type": "string"},
                "supports_all_drives": {"type": "boolean"},
                "local_path": {
                    "type": "string",
                    "description": "Local file path for upload_file.",
                },
                "source_dir": {
                    "type": "string",
                    "description": "Local directory for batch upload actions.",
                },
                "remote_folder_id": {
                    "type": "string",
                    "description": "Drive folder id where uploads should be placed.",
                },
                "remote_folder_path": {
                    "type": "string",
                    "description": "Drive folder path to create/use, e.g. annolid/realtime_detect.",
                },
                "chunk_size_mb": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 64,
                    "description": "Resumable upload chunk size in MB.",
                },
                "max_files": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2000,
                    "description": "Max files to upload in batch actions.",
                },
                "modified_within_hours": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 720,
                    "description": "Only upload files modified within this many hours.",
                },
                "skip_if_exists": {
                    "type": "boolean",
                    "description": "Skip upload if same file name+size already exists in target folder.",
                },
            },
            "required": ["action"],
        }

    async def execute(self, action: str, **kwargs: Any) -> str:
        action_name = str(action or "").strip().lower()
        if action_name not in self._ACTIONS:
            return (
                "Error: Unsupported action. Use one of: "
                "list_files, get_file, create_folder, delete_file, "
                "upload_file, download_file, upload_saved_videos, upload_realtime_videos."
            )

        if (
            action_name in {"get_file", "delete_file", "download_file"}
            and not str(kwargs.get("file_id", "") or "").strip()
        ):
            return f"Error: {action_name} requires `file_id`."
        if (
            action_name == "create_folder"
            and not str(kwargs.get("folder_name", "") or "").strip()
        ):
            return "Error: create_folder requires `folder_name`."
        if (
            action_name in {"upload_file", "download_file"}
            and not str(kwargs.get("local_path", "") or "").strip()
        ):
            return f"Error: {action_name} requires `local_path`."

        def _run_in_thread() -> str:
            try:
                service = self._get_service()
            except ImportError as exc:
                return (
                    "Error: Google Drive dependencies are not installed. "
                    'Install optional extras with `pip install "annolid[bot]"` '
                    "(or `pip install google-api-python-client google-auth-oauthlib`). "
                    f"Details: {exc}"
                )
            except FileNotFoundError as exc:
                return f"Error: {exc}"
            except PermissionError as exc:
                return f"Error: Google Drive file permissions prevent access: {exc}"
            except RuntimeError as exc:
                return f"Error: {exc}"
            except Exception as exc:
                return f"Error: Failed to initialize Google Drive service: {exc}"

            try:
                if action_name == "list_files":
                    return self._list_files(
                        service,
                        str(kwargs.get("query", "") or "").strip(),
                        int(kwargs.get("max_results", 20) or 20),
                    )
                if action_name == "get_file":
                    return self._get_file(
                        service,
                        str(kwargs.get("file_id", "") or "").strip(),
                        bool(kwargs.get("supports_all_drives", True)),
                    )
                if action_name == "create_folder":
                    return self._create_folder(
                        service,
                        str(kwargs.get("folder_name", "") or "").strip(),
                        str(kwargs.get("parent_id", "") or "").strip(),
                        bool(kwargs.get("supports_all_drives", True)),
                    )
                if action_name == "delete_file":
                    return self._delete_file(
                        service,
                        str(kwargs.get("file_id", "") or "").strip(),
                        bool(kwargs.get("supports_all_drives", True)),
                    )
                if action_name == "upload_file":
                    return self._upload_file_action(
                        service,
                        local_path=str(kwargs.get("local_path", "") or "").strip(),
                        remote_folder_id=str(
                            kwargs.get("remote_folder_id", "") or ""
                        ).strip(),
                        remote_folder_path=str(
                            kwargs.get("remote_folder_path", "") or ""
                        ).strip(),
                        supports_all_drives=bool(
                            kwargs.get("supports_all_drives", True)
                        ),
                        chunk_size_mb=int(kwargs.get("chunk_size_mb", 8) or 8),
                        skip_if_exists=bool(kwargs.get("skip_if_exists", True)),
                    )
                if action_name == "download_file":
                    return self._download_file_action(
                        service,
                        file_id=str(kwargs.get("file_id", "") or "").strip(),
                        local_path=str(kwargs.get("local_path", "") or "").strip(),
                        supports_all_drives=bool(
                            kwargs.get("supports_all_drives", True)
                        ),
                        chunk_size_mb=int(kwargs.get("chunk_size_mb", 8) or 8),
                    )
                if action_name in {"upload_saved_videos", "upload_realtime_videos"}:
                    default_dir = (
                        "~/.annolid/realtime"
                        if action_name == "upload_realtime_videos"
                        else ""
                    )
                    return self._upload_video_batch_action(
                        service,
                        action_name=action_name,
                        source_dir=str(
                            kwargs.get("source_dir", "") or default_dir
                        ).strip(),
                        remote_folder_id=str(
                            kwargs.get("remote_folder_id", "") or ""
                        ).strip(),
                        remote_folder_path=str(
                            kwargs.get("remote_folder_path", "") or ""
                        ).strip(),
                        supports_all_drives=bool(
                            kwargs.get("supports_all_drives", True)
                        ),
                        chunk_size_mb=int(kwargs.get("chunk_size_mb", 8) or 8),
                        max_files=int(kwargs.get("max_files", 100) or 100),
                        modified_within_hours=int(
                            kwargs.get("modified_within_hours", 72) or 72
                        ),
                        skip_if_exists=bool(kwargs.get("skip_if_exists", True)),
                    )
            except Exception as exc:
                message = str(exc or "")
                if "insufficientpermissions" in message.lower() or "403" in message:
                    return (
                        "Error: Google Drive returned 403 insufficient permissions. "
                        "Re-authorize Google Drive OAuth via "
                        "`annolid-run colab auth login --method drive` (or set "
                        "`tools.googleAuth.allowInteractiveAuth=true` and run a "
                        "drive action from an interactive Annolid session)."
                    )
                return f"Error: Google Drive request failed: {exc}"
            return "Error: Unsupported action."

        return await asyncio.to_thread(_run_in_thread)

    @classmethod
    def is_available(cls) -> bool:
        required_modules = (
            "google.auth.transport.requests",
            "google.oauth2.credentials",
            "google_auth_oauthlib.flow",
            "googleapiclient.discovery",
        )
        for name in required_modules:
            try:
                if importlib.util.find_spec(name) is None:
                    return False
            except (ImportError, ModuleNotFoundError):
                return False
        return True

    @classmethod
    def preflight(
        cls,
        *,
        credentials_file: str,
        token_file: str,
        allow_interactive_auth: bool = False,
    ) -> tuple[bool, str]:
        return GoogleOAuthHelper.preflight(
            credentials_file=credentials_file,
            token_file=token_file,
            allow_interactive_auth=allow_interactive_auth,
        )

    def _resolve_credentials_path(self) -> Path:
        return Path(self._credentials_file).expanduser()

    def _resolve_token_path(self) -> Path:
        return Path(self._token_file).expanduser()

    def _service_files_key(self) -> tuple[Any, ...]:
        token_path = self._resolve_token_path()
        credentials_path = self._resolve_credentials_path()
        return (
            str(token_path),
            self._path_version(token_path),
            str(credentials_path),
            self._path_version(credentials_path),
            self._allow_interactive_auth,
        )

    @staticmethod
    def _path_version(path: Path) -> tuple[bool, int | None, int | None]:
        if not path.exists():
            return (False, None, None)
        try:
            st = path.stat()
            return (True, st.st_mtime_ns, st.st_size)
        except OSError:
            return (True, None, None)

    def _get_service(self) -> Any:
        if self._service is not None:
            return self._service
        cache_key = self._service_files_key()
        cached_service = getattr(self._service_local, "service", None)
        cached_key = getattr(self._service_local, "cache_key", None)
        if cached_service is not None and cached_key == cache_key:
            return cached_service

        from googleapiclient.discovery import build

        with self._auth_lock:
            creds = GoogleOAuthHelper.get_credentials(
                credentials_file=self._credentials_file,
                token_file=self._token_file,
                scopes=self._SCOPES,
                allow_interactive_auth=self._allow_interactive_auth,
                service_label="Google Drive",
            )
            post_auth_key = self._service_files_key()
        service = build("drive", "v3", credentials=creds, cache_discovery=False)
        self._service_local.service = service
        self._service_local.cache_key = post_auth_key
        return service

    def _resolve_local_path(self, raw_path: str, *, for_write: bool = False) -> Path:
        text = str(raw_path or "").strip()
        if not text:
            raise PermissionError("Local path must not be empty.")
        path = Path(text).expanduser()
        resolved = path.resolve()
        if for_write:
            roots = (
                self._allowed_write_roots
                if self._has_split_roots
                else self._allowed_local_roots
            )
            if self._has_split_roots and not roots:
                raise PermissionError(
                    f"Local write path is outside allowed roots: {resolved}"
                )
        else:
            roots = (
                self._allowed_read_roots
                if self._has_split_roots
                else self._allowed_local_roots
            )
        if roots:
            allowed = any(
                resolved == root or root in resolved.parents for root in roots
            )
            if not allowed:
                kind = "write path" if for_write else "path"
                raise PermissionError(
                    f"Local {kind} is outside allowed roots: {resolved}"
                )
        return resolved

    _TRANSIENT_HTTP_STATUSES: ClassVar[frozenset[int]] = frozenset(
        {429, 500, 502, 503, 504}
    )
    _MAX_API_RETRIES: ClassVar[int] = 4
    _RETRY_BASE_SECONDS: ClassVar[float] = 1.0

    @staticmethod
    def _escape_drive_query_value(value: str) -> str:
        return str(value or "").replace("\\", "\\\\").replace("'", "\\'")

    @classmethod
    def _retry_delay_seconds(cls, attempt: int, exc: Exception | None = None) -> float:
        retry_after = None
        resp = getattr(exc, "resp", None) if exc is not None else None
        if resp is not None:
            raw_hdr = (
                resp.get("retry-after")
                if hasattr(resp, "get")
                else getattr(resp, "retry-after", None)
            )
            if raw_hdr is not None:
                try:
                    parsed = float(str(raw_hdr).strip())
                    if parsed >= 0:
                        retry_after = min(30.0, parsed)
                except ValueError:
                    retry_after = None
        if retry_after is not None:
            return retry_after
        return min(30.0, float(cls._RETRY_BASE_SECONDS) * (2**attempt))

    def _sleep_retry(self, attempt: int, exc: Exception | None = None) -> None:
        delay = self._retry_delay_seconds(attempt, exc)
        if delay > 0:
            time.sleep(delay)

    def _execute_with_retry(
        self, request: Any, *, max_retries: int | None = None
    ) -> Any:
        limit = (
            self._MAX_API_RETRIES if max_retries is None else max(0, int(max_retries))
        )
        for attempt in range(limit + 1):
            try:
                return request.execute()
            except Exception as exc:
                status = int(getattr(getattr(exc, "resp", None), "status", 0) or 0)
                is_transient_http = status in self._TRANSIENT_HTTP_STATUSES
                is_transient_net = isinstance(
                    exc, (TimeoutError, ConnectionError, OSError)
                ) and not isinstance(exc, (FileNotFoundError, PermissionError))
                if (is_transient_http or is_transient_net) and attempt < limit:
                    self._sleep_retry(attempt, exc)
                    continue
                raise

    def _find_drive_folder_path(
        self,
        service: Any,
        folder_path: str,
        *,
        supports_all_drives: bool,
    ) -> str:
        """Read-only lookup for a nested Drive folder path; returns '' if missing."""
        cleaned = str(folder_path or "").strip().strip("/")
        if not cleaned:
            return ""
        parent_id = ""
        for part in [p.strip() for p in cleaned.split("/") if p.strip()]:
            escaped = self._escape_drive_query_value(part)
            parent_clause = (
                f" and '{self._escape_drive_query_value(parent_id)}' in parents"
                if parent_id
                else " and 'root' in parents"
            )
            q = (
                "mimeType='application/vnd.google-apps.folder' "
                f"and name='{escaped}' and trashed=false{parent_clause}"
            )
            res = self._execute_with_retry(
                service.files().list(
                    q=q,
                    pageSize=1,
                    fields="files(id,name)",
                    includeItemsFromAllDrives=True,
                    supportsAllDrives=bool(supports_all_drives),
                )
            )
            files = list(res.get("files") or [])
            if not files:
                return ""
            parent_id = str(files[0].get("id") or "")
            if not parent_id:
                return ""
        return parent_id

    def _ensure_drive_folder_path(
        self,
        service: Any,
        folder_path: str,
        *,
        supports_all_drives: bool,
    ) -> str:
        cleaned = str(folder_path or "").strip().strip("/")
        if not cleaned:
            return ""
        parent_id = ""
        for part in [p.strip() for p in cleaned.split("/") if p.strip()]:
            escaped = self._escape_drive_query_value(part)
            parent_clause = (
                f" and '{self._escape_drive_query_value(parent_id)}' in parents"
                if parent_id
                else " and 'root' in parents"
            )
            q = (
                "mimeType='application/vnd.google-apps.folder' "
                f"and name='{escaped}' and trashed=false{parent_clause}"
            )
            res = self._execute_with_retry(
                service.files().list(
                    q=q,
                    pageSize=1,
                    fields="files(id,name)",
                    includeItemsFromAllDrives=True,
                    supportsAllDrives=bool(supports_all_drives),
                )
            )
            files = list(res.get("files") or [])
            if files:
                parent_id = str(files[0].get("id") or "")
                continue
            body: dict[str, Any] = {
                "name": part,
                "mimeType": "application/vnd.google-apps.folder",
            }
            if parent_id:
                body["parents"] = [parent_id]
            created = self._execute_with_retry(
                service.files().create(
                    body=body,
                    fields="id,name",
                    supportsAllDrives=bool(supports_all_drives),
                )
            )
            parent_id = str(created.get("id") or "")
        return parent_id

    def _find_existing_file_by_name(
        self,
        service: Any,
        *,
        file_name: str,
        folder_id: str,
        supports_all_drives: bool,
    ) -> dict[str, Any] | None:
        escaped_name = self._escape_drive_query_value(str(file_name))
        parent_clause = (
            f" and '{self._escape_drive_query_value(folder_id)}' in parents"
            if folder_id
            else " and 'root' in parents"
        )
        q = (
            f"name='{escaped_name}' and trashed=false "
            f"and mimeType!='application/vnd.google-apps.folder'{parent_clause}"
        )
        res = self._execute_with_retry(
            service.files().list(
                q=q,
                pageSize=10,
                orderBy="modifiedTime desc",
                fields="files(id,name,size,modifiedTime,webViewLink)",
                includeItemsFromAllDrives=True,
                supportsAllDrives=bool(supports_all_drives),
            )
        )
        files = list(res.get("files") or [])
        return files[0] if files else None

    def _find_existing_file_by_name_and_size(
        self,
        service: Any,
        *,
        file_name: str,
        size_bytes: int,
        folder_id: str,
        supports_all_drives: bool,
    ) -> dict[str, Any] | None:
        escaped_name = self._escape_drive_query_value(str(file_name))
        parent_clause = (
            f" and '{self._escape_drive_query_value(folder_id)}' in parents"
            if folder_id
            else " and 'root' in parents"
        )
        q = f"name='{escaped_name}' and trashed=false{parent_clause}"
        res = self._execute_with_retry(
            service.files().list(
                q=q,
                pageSize=10,
                fields="files(id,name,size,modifiedTime,webViewLink)",
                includeItemsFromAllDrives=True,
                supportsAllDrives=bool(supports_all_drives),
            )
        )
        for row in list(res.get("files") or []):
            try:
                if int(row.get("size") or -1) == int(size_bytes):
                    return row
            except Exception:
                continue
        return None

    @classmethod
    def _guess_upload_mimetype(cls, local_path: Path) -> str:
        suffix = local_path.suffix.lower()
        if suffix in cls._EXPLICIT_MIMETYPES:
            return cls._EXPLICIT_MIMETYPES[suffix]
        guessed, _encoding = mimetypes.guess_type(str(local_path))
        return guessed or "application/octet-stream"

    def _upload_file_resumable(
        self,
        service: Any,
        *,
        local_path: Path,
        folder_id: str,
        supports_all_drives: bool,
        chunk_size_mb: int,
        mimetype: str | None = None,
        existing_file_id: str = "",
    ) -> dict[str, Any]:
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload

        size_bytes = int(local_path.stat().st_size)
        use_resumable = size_bytes > 0
        chunk_size = max(1, min(64, int(chunk_size_mb))) * 1024 * 1024
        resolved_mimetype = str(mimetype or "").strip() or self._guess_upload_mimetype(
            local_path
        )
        media = MediaFileUpload(
            str(local_path),
            mimetype=resolved_mimetype,
            resumable=use_resumable,
            chunksize=chunk_size if use_resumable else -1,
        )
        fields = "id,name,size,md5Checksum,webViewLink,modifiedTime"
        if existing_file_id:
            request = service.files().update(
                fileId=existing_file_id,
                media_body=media,
                fields=fields,
                supportsAllDrives=bool(supports_all_drives),
            )
        else:
            body: dict[str, Any] = {"name": local_path.name}
            if folder_id:
                body["parents"] = [folder_id]
            request = service.files().create(
                body=body,
                media_body=media,
                fields=fields,
                supportsAllDrives=bool(supports_all_drives),
            )
        if not use_resumable:
            return dict(self._execute_with_retry(request) or {})
        retries = 0
        result = None
        while result is None:
            try:
                _status, result = request.next_chunk()
            except HttpError as exc:
                status = int(getattr(getattr(exc, "resp", None), "status", 0) or 0)
                if status in self._TRANSIENT_HTTP_STATUSES and retries < 5:
                    self._sleep_retry(retries, exc)
                    retries += 1
                    continue
                raise
            except (TimeoutError, ConnectionError, OSError) as exc:
                if retries < 5:
                    self._sleep_retry(retries, exc)
                    retries += 1
                    continue
                raise
        return dict(result or {})

    def _download_file_resumable(
        self,
        service: Any,
        *,
        file_id: str,
        local_path: Path,
        supports_all_drives: bool,
        chunk_size_mb: int,
    ) -> dict[str, Any]:
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaIoBaseDownload

        import tempfile

        chunk_size = max(1, min(64, int(chunk_size_mb))) * 1024 * 1024
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=f".{local_path.name}.",
            suffix=".part",
            dir=str(local_path.parent),
        )
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        request = service.files().get_media(
            fileId=file_id,
            supportsAllDrives=bool(supports_all_drives),
        )
        retries = 0
        done = False
        try:
            with io.FileIO(str(tmp_path), "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request, chunksize=chunk_size)
                while not done:
                    try:
                        _status, done = downloader.next_chunk()
                    except HttpError as exc:
                        status = int(
                            getattr(getattr(exc, "resp", None), "status", 0) or 0
                        )
                        if status in self._TRANSIENT_HTTP_STATUSES and retries < 5:
                            self._sleep_retry(retries, exc)
                            retries += 1
                            continue
                        raise
                    except (TimeoutError, ConnectionError, OSError) as exc:
                        if retries < 5:
                            self._sleep_retry(retries, exc)
                            retries += 1
                            continue
                        raise
            tmp_path.replace(local_path)
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise
        size_bytes = int(local_path.stat().st_size) if local_path.exists() else 0
        return {
            "file_id": file_id,
            "local_path": str(local_path),
            "size_bytes": size_bytes,
        }

    def _download_file_action(
        self,
        service: Any,
        *,
        file_id: str,
        local_path: str,
        supports_all_drives: bool,
        chunk_size_mb: int,
    ) -> str:
        dest_path = self._resolve_local_path(local_path, for_write=True)
        payload = self._download_file_resumable(
            service,
            file_id=file_id,
            local_path=dest_path,
            supports_all_drives=supports_all_drives,
            chunk_size_mb=chunk_size_mb,
        )
        return json.dumps(
            {
                "status": "downloaded",
                **payload,
            },
            ensure_ascii=True,
        )

    def find_folder_path_sync(
        self, folder_path: str, *, supports_all_drives: bool = True
    ) -> str:
        """Read-only lookup for a nested Google Drive folder path (never creates folders)."""
        service = self._get_service()
        return self._find_drive_folder_path(
            service,
            folder_path,
            supports_all_drives=supports_all_drives,
        )

    def ensure_folder_path_sync(
        self, folder_path: str, *, supports_all_drives: bool = True
    ) -> str:
        service = self._get_service()
        return self._ensure_drive_folder_path(
            service,
            folder_path,
            supports_all_drives=supports_all_drives,
        )

    def upload_local_file_sync(
        self,
        local_path: str | Path,
        *,
        remote_folder_id: str = "",
        remote_folder_path: str = "",
        supports_all_drives: bool = True,
        chunk_size_mb: int = 8,
        skip_if_exists: bool = False,
        overwrite_existing: bool = False,
        mimetype: str | None = None,
    ) -> dict[str, Any]:
        service = self._get_service()
        file_path = self._resolve_local_path(str(local_path))
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"Local file not found: {file_path}")
        folder_id = str(remote_folder_id or "").strip()
        if remote_folder_path and not folder_id:
            folder_id = self._ensure_drive_folder_path(
                service,
                remote_folder_path,
                supports_all_drives=supports_all_drives,
            )
        if skip_if_exists:
            existing = self._find_existing_file_by_name_and_size(
                service,
                file_name=file_path.name,
                size_bytes=int(file_path.stat().st_size),
                folder_id=folder_id,
                supports_all_drives=supports_all_drives,
            )
            if existing is not None:
                return {"status": "skipped_existing", "file": existing}
        existing_id = ""
        if overwrite_existing:
            existing_by_name = self._find_existing_file_by_name(
                service,
                file_name=file_path.name,
                folder_id=folder_id,
                supports_all_drives=supports_all_drives,
            )
            if existing_by_name is not None:
                existing_id = str(existing_by_name.get("id") or "").strip()
        uploaded = self._upload_file_resumable(
            service,
            local_path=file_path,
            folder_id=folder_id,
            supports_all_drives=supports_all_drives,
            chunk_size_mb=chunk_size_mb,
            mimetype=mimetype,
            existing_file_id=existing_id,
        )
        return {
            "status": "updated" if existing_id else "uploaded",
            "file": uploaded,
        }

    def download_remote_file_sync(
        self,
        file_id: str,
        local_path: str | Path,
        *,
        supports_all_drives: bool = True,
        chunk_size_mb: int = 8,
    ) -> dict[str, Any]:
        service = self._get_service()
        dest = self._resolve_local_path(str(local_path), for_write=True)
        return self._download_file_resumable(
            service,
            file_id=file_id,
            local_path=dest,
            supports_all_drives=supports_all_drives,
            chunk_size_mb=chunk_size_mb,
        )

    def delete_remote_file_sync(
        self,
        file_id: str,
        *,
        supports_all_drives: bool = True,
    ) -> dict[str, Any]:
        service = self._get_service()
        self._execute_with_retry(
            service.files().delete(
                fileId=file_id,
                supportsAllDrives=bool(supports_all_drives),
            )
        )
        return {"deleted_file_id": file_id}

    def list_folder_files_sync(
        self,
        folder_id: str,
        *,
        max_results: int = 100,
        supports_all_drives: bool = True,
    ) -> list[dict[str, Any]]:
        service = self._get_service()
        safe_folder_id = self._escape_drive_query_value(folder_id)
        q = f"'{safe_folder_id}' in parents and trashed=false"
        target = max(1, min(1000, int(max_results)))
        collected: list[dict[str, Any]] = []
        page_token: str | None = None
        while len(collected) < target:
            remaining = target - len(collected)
            kwargs: dict[str, Any] = {
                "q": q,
                "pageSize": min(100, remaining),
                "orderBy": "modifiedTime desc",
                "fields": "files(id,name,mimeType,size,modifiedTime,webViewLink),nextPageToken",
                "includeItemsFromAllDrives": True,
                "supportsAllDrives": bool(supports_all_drives),
            }
            if page_token:
                kwargs["pageToken"] = page_token
            payload = self._execute_with_retry(service.files().list(**kwargs))
            batch = list(payload.get("files") or [])
            collected.extend(batch)
            page_token = str(payload.get("nextPageToken") or "").strip() or None
            if not page_token or not batch:
                break
        return collected[:target]

    def _is_realtime_detect_video(self, path: Path) -> bool:
        parts = [p.lower() for p in path.parts]
        stem = path.stem.lower()
        return any(
            token in stem
            for token in ("realtime", "detect", "detection", "inference", "live")
        ) or any(
            token in part
            for part in parts
            for token in ("realtime", "detect", "detection", "live")
        )

    def _scan_video_files(
        self,
        source_dir: Path,
        *,
        realtime_only: bool,
        modified_within_hours: int,
        max_files: int,
    ) -> list[Path]:
        cutoff = datetime.now(timezone.utc).timestamp() - (
            max(1, int(modified_within_hours)) * 3600
        )
        found: list[Path] = []
        for root, _dirs, files in os.walk(source_dir):
            for name in files:
                path = Path(root) / name
                if path.suffix.lower() not in self._VIDEO_EXTENSIONS:
                    continue
                try:
                    resolved_path = self._resolve_local_path(str(path), for_write=False)
                except PermissionError:
                    continue
                try:
                    stat = resolved_path.stat()
                except OSError:
                    continue
                if stat.st_mtime < cutoff:
                    continue
                is_realtime = self._is_realtime_detect_video(path)
                if realtime_only and not is_realtime:
                    continue
                if (not realtime_only) and is_realtime:
                    continue
                found.append(resolved_path)
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return found[: max(1, int(max_files))]

    def _upload_file_action(
        self,
        service: Any,
        *,
        local_path: str,
        remote_folder_id: str,
        remote_folder_path: str,
        supports_all_drives: bool,
        chunk_size_mb: int,
        skip_if_exists: bool,
    ) -> str:
        file_path = self._resolve_local_path(local_path)
        if not file_path.exists() or not file_path.is_file():
            return f"Error: local file not found: {file_path}"
        folder_id = str(remote_folder_id or "").strip()
        if remote_folder_path and not folder_id:
            folder_id = self._ensure_drive_folder_path(
                service,
                remote_folder_path,
                supports_all_drives=supports_all_drives,
            )
        size_bytes = int(file_path.stat().st_size)
        if skip_if_exists:
            existing = self._find_existing_file_by_name_and_size(
                service,
                file_name=file_path.name,
                size_bytes=size_bytes,
                folder_id=folder_id,
                supports_all_drives=supports_all_drives,
            )
            if existing is not None:
                return json.dumps(
                    {
                        "status": "skipped_existing",
                        "file": existing,
                        "local_path": str(file_path),
                    },
                    ensure_ascii=True,
                )
        uploaded = self._upload_file_resumable(
            service,
            local_path=file_path,
            folder_id=folder_id,
            supports_all_drives=supports_all_drives,
            chunk_size_mb=chunk_size_mb,
        )
        return json.dumps(
            {
                "status": "uploaded",
                "file": uploaded,
                "local_path": str(file_path),
            },
            ensure_ascii=True,
        )

    def _upload_video_batch_action(
        self,
        service: Any,
        *,
        action_name: str,
        source_dir: str,
        remote_folder_id: str,
        remote_folder_path: str,
        supports_all_drives: bool,
        chunk_size_mb: int,
        max_files: int,
        modified_within_hours: int,
        skip_if_exists: bool,
    ) -> str:
        if not source_dir:
            return "Error: source_dir is required for batch upload actions."
        root = self._resolve_local_path(source_dir)
        if not root.exists() or not root.is_dir():
            return f"Error: source_dir not found: {root}"

        folder_id = str(remote_folder_id or "").strip()
        if remote_folder_path and not folder_id:
            folder_id = self._ensure_drive_folder_path(
                service,
                remote_folder_path,
                supports_all_drives=supports_all_drives,
            )

        realtime_only = action_name == "upload_realtime_videos"
        candidates = self._scan_video_files(
            root,
            realtime_only=realtime_only,
            modified_within_hours=modified_within_hours,
            max_files=max_files,
        )

        uploaded: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        for file_path in candidates:
            try:
                size_bytes = int(file_path.stat().st_size)
                if skip_if_exists:
                    existing = self._find_existing_file_by_name_and_size(
                        service,
                        file_name=file_path.name,
                        size_bytes=size_bytes,
                        folder_id=folder_id,
                        supports_all_drives=supports_all_drives,
                    )
                    if existing is not None:
                        skipped.append(
                            {
                                "local_path": str(file_path),
                                "existing_id": existing.get("id"),
                            }
                        )
                        continue
                payload = self._upload_file_resumable(
                    service,
                    local_path=file_path,
                    folder_id=folder_id,
                    supports_all_drives=supports_all_drives,
                    chunk_size_mb=chunk_size_mb,
                )
                uploaded.append({"local_path": str(file_path), "file": payload})
            except Exception as exc:
                failed.append({"local_path": str(file_path), "error": str(exc)})

        return json.dumps(
            {
                "action": action_name,
                "source_dir": str(root),
                "candidate_count": len(candidates),
                "uploaded_count": len(uploaded),
                "skipped_count": len(skipped),
                "failed_count": len(failed),
                "uploaded": uploaded,
                "skipped": skipped,
                "failed": failed,
            },
            ensure_ascii=True,
        )

    def _list_files(self, service: Any, query: str, max_results: int) -> str:
        payload = self._execute_with_retry(
            service.files().list(
                q=query or None,
                pageSize=max(1, min(100, int(max_results))),
                fields=(
                    "files(id,name,mimeType,modifiedTime,owners(displayName),webViewLink),"
                    "nextPageToken"
                ),
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
            )
        )
        return json.dumps(payload, ensure_ascii=True)

    def _get_file(self, service: Any, file_id: str, supports_all_drives: bool) -> str:
        payload = self._execute_with_retry(
            service.files().get(
                fileId=file_id,
                fields=(
                    "id,name,mimeType,description,createdTime,modifiedTime,"
                    "owners(displayName,emailAddress),parents,webViewLink,size"
                ),
                supportsAllDrives=bool(supports_all_drives),
            )
        )
        return json.dumps(payload, ensure_ascii=True)

    def _create_folder(
        self,
        service: Any,
        folder_name: str,
        parent_id: str,
        supports_all_drives: bool,
    ) -> str:
        body: dict[str, Any] = {
            "name": folder_name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        if parent_id:
            body["parents"] = [parent_id]
        payload = self._execute_with_retry(
            service.files().create(
                body=body,
                fields="id,name,webViewLink",
                supportsAllDrives=bool(supports_all_drives),
            )
        )
        return json.dumps({"created": payload}, ensure_ascii=True)

    def _delete_file(
        self, service: Any, file_id: str, supports_all_drives: bool
    ) -> str:
        self._execute_with_retry(
            service.files().delete(
                fileId=file_id,
                supportsAllDrives=bool(supports_all_drives),
            )
        )
        return json.dumps({"deleted_file_id": file_id}, ensure_ascii=True)


__all__ = ["GoogleDriveTool"]
