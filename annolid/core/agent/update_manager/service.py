from __future__ import annotations

import hashlib
import hmac
import os
import tempfile
import threading
from dataclasses import dataclass, replace as dataclass_replace
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname, urlopen

from annolid.core.agent.observability import emit_governance_event
from annolid.utils.safe_http import safe_urlopen

from .auto_update import AutoUpdatePolicy
from .manager import SignedUpdateManager, SignedUpdatePlan, _build_apply_commands


@dataclass(frozen=True)
class UpdateArtifact:
    path: str
    sha256: str
    bytes_downloaded: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "bytes_downloaded": self.bytes_downloaded,
        }


class UpdateManagerService:
    """Safe update transaction service around SignedUpdateManager."""

    def __init__(
        self,
        *,
        project: str = "annolid",
        manager: Optional[SignedUpdateManager] = None,
        stage_dir: Optional[Path] = None,
        allow_file_urls: Optional[bool] = None,
    ) -> None:
        self.project = str(project or "annolid").strip() or "annolid"
        self.manager = manager or SignedUpdateManager(project=self.project)
        default_stage = Path.home() / ".annolid" / "updates" / "stage"
        self.stage_dir = Path(stage_dir or default_stage).expanduser().resolve()
        self.allow_file_urls = allow_file_urls

    def check(
        self,
        *,
        channel: str = "stable",
        timeout_s: float = 4.0,
        require_signature: bool = False,
    ) -> SignedUpdatePlan:
        return self.manager.stage(
            channel=channel,
            timeout_s=timeout_s,
            require_signature=bool(require_signature),
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _safe_artifact_filename(artifact_url: str, fallback: str) -> str:
        raw_url = str(artifact_url or "").strip()
        parsed_path = unquote(urlparse(raw_url).path or "")
        candidate = parsed_path.replace("\\", "/").rsplit("/", 1)[-1].strip()
        if (
            not candidate
            or candidate in {".", ".."}
            or candidate.startswith(".")
            or "/" in candidate
            or "\\" in candidate
            or "\x00" in candidate
        ):
            candidate = fallback
        safe = "".join(
            ch if (ch.isalnum() or ch in "._-") else "_" for ch in candidate
        ).lstrip(".")
        if not safe or safe in {".", ".."}:
            return "update.artifact"
        return safe

    @staticmethod
    def _is_remote_manifest_source(source: str) -> bool:
        raw = str(source or "").strip()
        if not raw:
            return False
        parsed = urlparse(raw)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            return False
        host = str(parsed.hostname or "").strip().lower().rstrip(".")
        # RFC 2606 reserved `.invalid` hosts are non-routable local test fixtures.
        if host == "invalid" or host.endswith(".invalid"):
            return False
        return True

    def download_and_verify_artifact(
        self,
        plan: SignedUpdatePlan,
        *,
        timeout_s: float = 20.0,
        execute: bool = False,
        allow_file_urls: Optional[bool] = None,
    ) -> Dict[str, Any]:
        fallback_name = f"{plan.project}-{plan.manifest.version}.artifact"
        artifact_name = self._safe_artifact_filename(
            str(plan.manifest.artifact_url or ""), fallback=fallback_name
        )
        out_path = (self.stage_dir / artifact_name).resolve()
        if out_path.parent != self.stage_dir:
            raise ValueError(
                f"Refusing update artifact path outside stage_dir: {artifact_name!r}"
            )
        payload: Dict[str, Any] = {
            "phase": "stage_artifact",
            "ok": True,
            "executed": bool(execute),
            "artifact_url": str(plan.manifest.artifact_url or ""),
            "path": str(out_path),
        }
        if not execute:
            payload["dry_run"] = True
            return payload
        tmp_path: Optional[Path] = None
        try:
            self.stage_dir.mkdir(parents=True, exist_ok=True)
            url = str(plan.manifest.artifact_url or "").strip()
            parsed_url = urlparse(url)
            scheme = parsed_url.scheme.lower()
            if scheme not in {"https", "file"}:
                raise ValueError(
                    f"Refusing update artifact URL with unsupported scheme: {url!r}"
                )
            effective_allow_file = (
                allow_file_urls if allow_file_urls is not None else self.allow_file_urls
            )
            if scheme == "file":
                if effective_allow_file is False or (
                    effective_allow_file is None
                    and self._is_remote_manifest_source(plan.manifest.source)
                ):
                    raise ValueError(
                        "Refusing file:// artifact URL from remote update manifest."
                    )
                netloc = str(parsed_url.netloc or "").strip().lower()
                if netloc not in {"", "localhost"}:
                    raise ValueError(
                        f"Refusing non-local file:// update artifact URL: {url!r}"
                    )
                local_src = Path(url2pathname(unquote(parsed_url.path or "")))
                if not local_src.is_file():
                    raise FileNotFoundError(
                        f"Local update artifact not found: {local_src}"
                    )
            max_artifact_bytes = 512 * 1024 * 1024
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{artifact_name}.",
                suffix=".part",
                dir=str(self.stage_dir),
            )
            tmp_path = Path(tmp_name)
            hasher = hashlib.sha256()
            total = 0
            try:
                with os.fdopen(fd, "wb") as out_fh:
                    if scheme == "file":
                        stream_cm: Any = local_src.open("rb")
                    else:
                        stream_cm = safe_urlopen(
                            url,
                            timeout=max(1.0, float(timeout_s)),
                            allowed_schemes=("https",),
                            allow_private=False,
                            allow_loopback=False,
                            urlopen_func=urlopen,
                        )
                    with stream_cm as resp:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > max_artifact_bytes:
                                raise ValueError(
                                    "Update artifact exceeds maximum allowed size"
                                )
                            hasher.update(chunk)
                            out_fh.write(chunk)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

            digest = hasher.hexdigest()
            expected = str(plan.manifest.artifact_sha256 or "").strip().lower()
            payload["sha256"] = digest
            payload["bytes_downloaded"] = total
            if not expected:
                tmp_path.unlink(missing_ok=True)
                payload["ok"] = False
                payload["reason"] = "artifact_checksum_missing"
            elif not hmac.compare_digest(digest.lower(), expected):
                tmp_path.unlink(missing_ok=True)
                payload["ok"] = False
                payload["reason"] = "artifact_checksum_mismatch"
            else:
                os.replace(str(tmp_path), str(out_path))
                tmp_path = None
        except Exception as exc:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            payload["ok"] = False
            payload["reason"] = "artifact_download_failed"
            payload["error"] = str(exc)

        emit_governance_event(
            event_type="update",
            action="stage_artifact",
            outcome="ok" if bool(payload.get("ok", False)) else "failed",
            actor="operator" if execute else "system",
            details=dict(payload),
        )
        return payload

    def run_transaction(
        self,
        *,
        channel: str = "stable",
        timeout_s: float = 4.0,
        require_signature: bool = False,
        execute: bool = False,
        run_post_check: bool = True,
        on_output: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
        force_source_sync: bool = False,
    ) -> Dict[str, Any]:
        plan = self.check(
            channel=channel,
            timeout_s=timeout_s,
            require_signature=require_signature,
        )
        transaction: Dict[str, Any] = {
            "project": self.project,
            "channel": channel,
            "executed": bool(execute),
            "steps": [],
            "status": "ok",
            "current_version": plan.current_version,
            "target_version": plan.manifest.version,
            "install_mode": plan.install_mode,
        }
        transaction["steps"].append(
            {"phase": "preflight", "ok": True, "executed": execute}
        )
        transaction["steps"].append(
            {
                "phase": "stage",
                "ok": bool(plan.update_available),
                "executed": bool(execute),
                "verification": plan.verification.to_dict(),
            }
        )
        should_stage_artifact = (not execute) or (
            plan.update_available and plan.install_mode == "package"
        )
        effective_plan = plan
        if should_stage_artifact:
            artifact_step = self.download_and_verify_artifact(plan, execute=execute)
            transaction["steps"].append(artifact_step)
            if execute and not bool(artifact_step.get("ok", False)):
                transaction["status"] = "failed_stage_artifact"
                transaction["reason"] = str(
                    artifact_step.get("reason") or "artifact_download_failed"
                )
                return transaction
            if execute and plan.install_mode == "package":
                staged_raw = str(artifact_step.get("path") or "").strip()
                staged_path = Path(staged_raw) if staged_raw else None
                if staged_path is not None and staged_path.is_file():
                    effective_plan = dataclass_replace(
                        plan,
                        commands=_build_apply_commands(
                            install_mode="package",
                            channel=plan.channel,
                            project=str(staged_path),
                        ),
                    )

        run_kwargs: Dict[str, Any] = {
            "execute": execute,
            "run_post_check": run_post_check,
        }
        if on_output is not None:
            run_kwargs["on_output"] = on_output
        if cancel_event is not None:
            run_kwargs["cancel_event"] = cancel_event
        if force_source_sync:
            run_kwargs["force_source_sync"] = True
        run_payload = self.manager.run(effective_plan, **run_kwargs)
        pipeline = run_payload.get("pipeline")
        if isinstance(pipeline, list):
            transaction["steps"].extend(list(pipeline))
        transaction["status"] = str(run_payload.get("status") or "ok")
        for key in (
            "reason",
            "message",
            "rollback",
            "rollback_plan",
            "verification",
            "canary",
            "restart_required",
            "release_url",
            "failed_step",
        ):
            if key in run_payload:
                transaction[key] = run_payload.get(key)
        return transaction

    def auto_update_tick(
        self,
        *,
        policy: Optional[AutoUpdatePolicy] = None,
        last_check_epoch_s: Optional[float] = None,
        now_epoch_s: Optional[float] = None,
        execute: bool = False,
    ) -> Dict[str, Any]:
        pol = policy or AutoUpdatePolicy.from_config_and_env()
        if not pol.enabled:
            return {"status": "disabled", "policy": pol.to_dict()}
        due = pol.is_due(
            last_check_epoch_s=last_check_epoch_s,
            now_epoch_s=now_epoch_s,
        )
        if not due["due"]:
            return {"status": "not_due", "policy": pol.to_dict(), "schedule": due}
        tx = self.run_transaction(
            channel=pol.channel,
            timeout_s=pol.timeout_s,
            require_signature=pol.require_signature,
            execute=execute,
            run_post_check=True,
        )
        return {
            "status": str(tx.get("status") or "ok"),
            "policy": pol.to_dict(),
            "schedule": due,
            "transaction": tx,
        }
