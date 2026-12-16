"""Universal Google Drive + generated ``.ipynb`` notebook Colab backend."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .auth import ColabAuthManager
from .cli_backend import LogCallback, _emit_log
from .notebooks import build_colab_drive_url

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Backend 3: Google Drive + Generated Notebook Backend (Universal)
# ---------------------------------------------------------------------------


class ColabDriveNotebookBackend:
    """Universal Colab backend that syncs bundles & .ipynb notebooks via Google Drive."""

    def __init__(self, auth_manager: ColabAuthManager) -> None:
        self._auth = auth_manager

    @property
    def name(self) -> str:
        return "notebook"

    def is_drive_ready(self) -> bool:
        status = self._auth.get_auth_status()
        return bool(status.get("drive_ready", False))

    def probe_drive_account(self) -> dict[str, Any]:
        """Run a lightweight read-only Drive API probe (`about.get`) for diagnostics."""
        drive_tool = self._auth.create_drive_tool(allow_interactive_auth=False)
        service = drive_tool._get_service()
        req = service.about().get(
            fields="user(displayName,emailAddress),storageQuota(limit,usage)"
        )
        exec_retry = getattr(drive_tool, "_execute_with_retry", None)
        payload = exec_retry(req) if callable(exec_retry) else req.execute()
        user = payload.get("user") or {}
        quota = payload.get("storageQuota") or {}
        return {
            "display_name": str(user.get("displayName") or ""),
            "email": str(user.get("emailAddress") or ""),
            "storage_limit_bytes": int(quota.get("limit") or 0),
            "storage_usage_bytes": int(quota.get("usage") or 0),
        }

    def list_drive_folder_files(
        self,
        *,
        drive_folder_id: str = "",
        drive_folder_path: str = "",
        max_results: int = 100,
    ) -> dict[str, Any]:
        """List files/subfolders inside a Google Drive folder without creating it."""
        drive_tool = self._auth.create_drive_tool(
            allow_interactive_auth=self._auth.allow_interactive_auth,
        )
        folder_id = str(drive_folder_id or "").strip()
        clean_path = str(drive_folder_path or "").strip()
        if not folder_id and clean_path:
            find_fn = getattr(drive_tool, "find_folder_path_sync", None)
            if callable(find_fn):
                folder_id = str(find_fn(clean_path) or "").strip()
            else:
                folder_id = str(
                    drive_tool.ensure_folder_path_sync(clean_path) or ""
                ).strip()
        if not folder_id:
            return {
                "found": False,
                "drive_folder": clean_path,
                "drive_folder_id": "",
                "files": [],
            }
        files = drive_tool.list_folder_files_sync(folder_id, max_results=max_results)
        return {
            "found": True,
            "drive_folder": clean_path,
            "drive_folder_id": folder_id,
            "files": files,
        }

    def upload_job_bundle(
        self,
        *,
        drive_job_rel_path: str,
        notebook_path: Path,
        input_archive_path: Path,
        log_callback: LogCallback = None,
    ) -> dict[str, Any]:
        drive_tool = self._auth.create_drive_tool(
            allow_interactive_auth=self._auth.allow_interactive_auth,
        )
        _emit_log(
            log_callback,
            f"Ensuring Google Drive folder '{drive_job_rel_path}'...",
        )
        folder_id = drive_tool.ensure_folder_path_sync(drive_job_rel_path)

        archive_mb = input_archive_path.stat().st_size / (1024 * 1024)
        _emit_log(
            log_callback,
            f"Uploading input bundle {input_archive_path.name} ({archive_mb:.2f} MB) to Google Drive...",
        )
        archive_res = drive_tool.upload_local_file_sync(
            input_archive_path,
            remote_folder_id=folder_id,
            skip_if_exists=False,
            overwrite_existing=True,
        )

        _emit_log(
            log_callback,
            f"Uploading Colab notebook {notebook_path.name} to Google Drive...",
        )
        nb_res = drive_tool.upload_local_file_sync(
            notebook_path,
            remote_folder_id=folder_id,
            skip_if_exists=False,
            overwrite_existing=True,
            mimetype="application/x-ipynb+json",
        )
        nb_file = nb_res.get("file") or {}
        nb_id = str(nb_file.get("id") or "").strip()
        colab_url = build_colab_drive_url(nb_id) if nb_id else ""
        return {
            "drive_folder": drive_job_rel_path,
            "drive_folder_id": folder_id,
            "drive_notebook_id": nb_id,
            "drive_archive_id": str((archive_res.get("file") or {}).get("id") or ""),
            "colab_url": colab_url,
        }

    @staticmethod
    def _select_newest_files_by_name(
        files: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Deduplicate Drive folder items by name, preferring the latest `modifiedTime`."""
        by_name: dict[str, dict[str, Any]] = {}
        for item in files:
            if (
                str(item.get("mimeType") or "").strip()
                == "application/vnd.google-apps.folder"
            ):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            existing = by_name.get(name)
            if existing is None:
                by_name[name] = item
                continue
            new_ts = str(item.get("modifiedTime") or "").strip()
            old_ts = str(existing.get("modifiedTime") or "").strip()
            if new_ts and (not old_ts or new_ts > old_ts):
                by_name[name] = item
        return by_name

    def pull_job_outputs(
        self,
        *,
        drive_folder_id: str = "",
        drive_folder_path: str = "",
        dest_dir: Path,
        log_callback: LogCallback = None,
    ) -> dict[str, Any]:
        drive_tool = self._auth.create_drive_tool(
            allow_interactive_auth=self._auth.allow_interactive_auth,
        )
        folder_id = str(drive_folder_id or "").strip()
        clean_folder_path = str(drive_folder_path or "").strip()
        if not folder_id and clean_folder_path:
            find_fn = getattr(drive_tool, "find_folder_path_sync", None)
            if callable(find_fn):
                folder_id = str(find_fn(clean_folder_path) or "").strip()
                if not folder_id:
                    raise FileNotFoundError(
                        f"Google Drive folder not found: {clean_folder_path!r}. "
                        "Check the job ID or Drive folder path with `annolid-run colab drive ls`."
                    )
            else:
                folder_id = drive_tool.ensure_folder_path_sync(clean_folder_path)
        if not folder_id:
            raise ValueError(
                "Either drive_folder_id or drive_folder_path is required to pull outputs."
            )

        files = drive_tool.list_folder_files_sync(folder_id)
        by_name = self._select_newest_files_by_name(files)
        dest_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[Path] = []
        result_summary: dict[str, Any] = {}

        if "job_result.json" in by_name:
            manifest_local = dest_dir / "job_result.json"
            _emit_log(log_callback, "Downloading job_result.json from Google Drive...")
            drive_tool.download_remote_file_sync(
                str(by_name["job_result.json"]["id"]),
                manifest_local,
            )
            downloaded.append(manifest_local)
            try:
                result_summary = json.loads(manifest_local.read_text(encoding="utf-8"))
            except Exception:
                result_summary = {}

        if "output_bundle.zip" in by_name:
            bundle_local = dest_dir / "output_bundle.zip"
            _emit_log(
                log_callback, "Downloading output_bundle.zip from Google Drive..."
            )
            drive_tool.download_remote_file_sync(
                str(by_name["output_bundle.zip"]["id"]),
                bundle_local,
            )
            downloaded.append(bundle_local)
        else:
            # Download any model weights / CSV / JSON artifacts found directly in folder
            dest_resolved = dest_dir.resolve()
            for name, meta in by_name.items():
                if name.endswith(
                    (".pt", ".pth", ".onnx", ".csv", ".json")
                ) and not name.endswith(".ipynb"):
                    raw_name = str(name or "")
                    if (
                        not raw_name
                        or "\x00" in raw_name
                        or "/" in raw_name
                        or "\\" in raw_name
                        or raw_name in {".", ".."}
                        or ".." in Path(raw_name).parts
                    ):
                        raise ValueError(
                            f"Refusing unsafe Google Drive filename during download: {raw_name!r}"
                        )
                    local_target = (dest_dir / raw_name).resolve()
                    if not local_target.is_relative_to(dest_resolved):
                        raise ValueError(
                            f"Refusing Google Drive path outside destination directory: {raw_name!r}"
                        )
                    _emit_log(
                        log_callback, f"Downloading {raw_name} from Google Drive..."
                    )
                    drive_tool.download_remote_file_sync(
                        str(meta["id"]),
                        local_target,
                    )
                    downloaded.append(local_target)

        return {
            "drive_folder_id": folder_id,
            "downloaded": downloaded,
            "result_summary": result_summary,
            "remote_files": [str(item.get("name") or "") for item in files],
        }


__all__ = [
    "ColabDriveNotebookBackend",
]
