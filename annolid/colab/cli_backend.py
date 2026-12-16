"""Official Google Colab CLI (``google-colab-cli``) execution backend."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Callable, Optional

from .auth import ColabAuthManager, ColabAuthRequiredError
from .models import ColabRuntimeInfo, normalize_accelerator

logger = logging.getLogger(__name__)

LogCallback = Optional[Callable[[str], None]]


def _emit_log(callback: LogCallback, message: str) -> None:
    if callback is not None:
        try:
            callback(message)
        except (RuntimeError, TypeError, ValueError, OSError, AttributeError):
            logger.debug("Colab log callback failed", exc_info=True)


# ---------------------------------------------------------------------------
# Backend 1: Official Google Colab CLI (`google-colab-cli`)
# ---------------------------------------------------------------------------


class ColabCliBackend:
    """Wrapper around the official `google-colab-cli` (`colab`) binary."""

    _PROXY_MAX_ATTEMPTS = 3
    _PROXY_RETRY_BASE_SECONDS = 2.0
    _TRANSIENT_PROXY_MARKERS: tuple[str, ...] = (
        "wrong_version_number",
        "wrong version number",
        "sslerror",
        "ssl: unexpected_eof",
        "connection reset by peer",
        "connection refused",
        "remotedisconnected",
        "remote end closed connection",
        "502 bad gateway",
        "503 service unavailable",
        "504 gateway timeout",
        "proxy error",
    )

    def __init__(self, auth_manager: ColabAuthManager) -> None:
        self._auth = auth_manager

    @classmethod
    def _is_transient_proxy_error(cls, detail: str) -> bool:
        low = str(detail or "").lower()
        return any(marker in low for marker in cls._TRANSIENT_PROXY_MARKERS)

    @property
    def name(self) -> str:
        return "cli"

    def is_available(self) -> bool:
        return bool(self._auth.find_colab_cli())

    def _binary(self) -> str:
        cli = self._auth.find_colab_cli()
        if not cli:
            raise FileNotFoundError(
                "Official `google-colab-cli` (`colab`) not found on PATH. "
                "Install it with `uv tool install google-colab-cli` "
                "(or `pip install google-colab-cli`)."
            )
        return cli

    def _base_cmd(self) -> list[str]:
        return [
            self._binary(),
            f"--auth={self._auth.resolve_colab_cli_auth_mode()}",
        ]

    def _run_capture(
        self,
        args: list[str],
        *,
        timeout: int = 300,
        retry_transient_proxy: bool = False,
        log_callback: LogCallback = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [*self._base_cmd(), *args]
        max_attempts = self._PROXY_MAX_ATTEMPTS if retry_transient_proxy else 1
        for attempt in range(1, max_attempts + 1):
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode == 0:
                return proc
            detail = (proc.stderr or proc.stdout or "").strip()
            low = detail.lower()
            if any(
                marker in low
                for marker in (
                    "unauthenticated",
                    "unauthorized",
                    "invalid_grant",
                    "not authenticated",
                    "re-authenticate",
                    "token expired",
                    "login required",
                    "http 401",
                    "http 403",
                    "401 ",
                    "403 ",
                )
            ):
                raise ColabAuthRequiredError(
                    f"Colab CLI authentication required (`{' '.join(args)}`, exit {proc.returncode}): {detail}",
                    backend="cli",
                    auth_status=self._auth.get_auth_status(),
                )
            if any(
                marker in low
                for marker in (
                    "allocation refused",
                    "too many active sessions",
                    "precondition failed",
                )
            ):
                raise RuntimeError(
                    f"Colab allocation refused (`{' '.join(args)}`): {detail}\n"
                    "Tip: check running VMs with `annolid-run colab sessions`, stop idle ones "
                    "with `annolid-run colab stop <session>`, or reuse an active one with `--session <name>`."
                )
            if attempt < max_attempts and self._is_transient_proxy_error(detail):
                delay = self._PROXY_RETRY_BASE_SECONDS * attempt
                _emit_log(
                    log_callback,
                    f"Colab HTTPS proxy warming up (`{args[0] if args else 'cmd'}`); "
                    f"retrying in {delay:.1f}s (attempt {attempt + 1}/{max_attempts})...",
                )
                time.sleep(delay)
                continue
            raise RuntimeError(
                f"Colab CLI command failed (`{' '.join(args)}`, exit {proc.returncode}): {detail}"
            )
        raise RuntimeError(f"Colab CLI command failed (`{' '.join(args)}`).")

    def list_sessions(self) -> list[ColabRuntimeInfo]:
        proc = self._run_capture(["sessions"], timeout=60)
        text = (proc.stdout or "").strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [
                    ColabRuntimeInfo(
                        name=str(item.get("name") or item.get("session") or ""),
                        session_name=str(item.get("session") or item.get("name") or ""),
                        backend="cli",
                        accelerator=str(
                            item.get("accelerator") or item.get("gpu") or ""
                        ),
                        variant=str(item.get("variant") or ""),
                        shape=str(item.get("shape") or ""),
                        state=str(item.get("state") or "ACTIVE"),
                        browser_url=str(item.get("url") or ""),
                    )
                    for item in parsed
                    if isinstance(item, dict)
                ]
        except (json.JSONDecodeError, ValueError, TypeError, KeyError, AttributeError):
            logger.debug(
                "Colab CLI sessions output is not JSON; falling back to text parser",
                exc_info=True,
            )

        runtimes: list[ColabRuntimeInfo] = []
        session_line_re = re.compile(
            r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)(?P<rest>.*)$"
        )
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.lower().startswith(
                ("session", "name", "---", "no ", "[colab]")
            ):
                continue
            m = session_line_re.match(line)
            if m:
                sess_name = m.group("name").strip()
                endpoint = m.group("endpoint").strip()
                rest = m.group("rest") or ""
                kv: dict[str, str] = {}
                for seg in rest.split("|"):
                    if ":" in seg:
                        k, v = seg.split(":", 1)
                        kv[k.strip().lower()] = v.strip()
                runtimes.append(
                    ColabRuntimeInfo(
                        name=endpoint if sess_name == "?" else sess_name,
                        session_name=sess_name,
                        backend="cli",
                        accelerator=kv.get("hardware", ""),
                        shape=kv.get("shape", ""),
                        variant=kv.get("variant", ""),
                        state=kv.get("status", "ACTIVE"),
                    )
                )
                continue
            parts = line.split()
            if not parts:
                continue
            session_id = parts[0]
            state = parts[-1] if len(parts) > 1 else "ACTIVE"
            accel = parts[1] if len(parts) > 2 else ""
            runtimes.append(
                ColabRuntimeInfo(
                    name=session_id,
                    session_name=session_id,
                    backend="cli",
                    accelerator=accel,
                    state=state,
                )
            )
        return runtimes

    def _colab_cli_python(self) -> Optional[str]:
        cli = self._auth.find_colab_cli()
        if not cli:
            return None
        resolved = Path(cli).resolve()
        for candidate in (
            resolved.parent / "python",
            resolved.parent / "python3",
        ):
            if candidate.is_file():
                return str(candidate)
        return None

    def _unassign_orphan_endpoint(self, endpoint: str) -> bool:
        """Unassign a server-side Colab endpoint that has no local `colab-cli` session entry."""
        py_bin = self._colab_cli_python()
        if not py_bin:
            return False
        auth_mode = self._auth.resolve_colab_cli_auth_mode()
        script = (
            "import sys\n"
            "from colab_cli.auth import AuthProvider, get_credentials\n"
            "from colab_cli.client import Client, Prod\n"
            "provider = AuthProvider.ADC if sys.argv[2] == 'adc' else AuthProvider.OAUTH2\n"
            "Client(Prod(), get_credentials(provider=provider)).unassign(sys.argv[1])\n"
        )
        proc = subprocess.run(
            [py_bin, "-c", script, str(endpoint), auth_mode],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return proc.returncode == 0

    def create_runtime(
        self,
        *,
        session_name: str,
        accelerator: str = "T4",
        high_mem: bool = False,
        log_callback: LogCallback = None,
    ) -> ColabRuntimeInfo:
        acc = normalize_accelerator(accelerator)
        args = ["new", "-s", session_name]
        if acc.startswith("TPU_"):
            args.extend(["--tpu", acc.removeprefix("TPU_").lower()])
        elif acc != "CPU":
            args.extend(["--gpu", acc])
        if high_mem:
            args.append("--high-mem")
        before_endpoints: set[str] = set()
        try:
            before_endpoints = {
                s.name for s in self.list_sessions() if s.session_name == "?"
            }
        except Exception:
            before_endpoints = set()
        _emit_log(
            log_callback,
            f"Provisioning Colab CLI session '{session_name}' ({acc})...",
        )
        try:
            proc = self._run_capture(args, timeout=300)
        except subprocess.TimeoutExpired as exc:
            # Best-effort cleanup if Google assigned a VM right before timeout
            # so we do not leak an orphaned billable GPU/TPU runtime.
            try:
                after_orphans = [
                    s.name
                    for s in self.list_sessions()
                    if s.session_name == "?" and s.name not in before_endpoints
                ]
                for ep in after_orphans:
                    if self._unassign_orphan_endpoint(ep):
                        _emit_log(
                            log_callback,
                            f"Cleaned up orphaned Colab runtime '{ep}' after provisioning timeout.",
                        )
            except (
                subprocess.SubprocessError,
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                ColabAuthRequiredError,
            ):
                logger.debug(
                    "Best-effort cleanup of orphaned Colab runtimes failed",
                    exc_info=True,
                )
            raise RuntimeError(
                f"Provisioning Colab session '{session_name}' ({acc}) timed out after 300s. "
                "Retry or check `annolid-run colab sessions`."
            ) from exc
        if proc.stdout.strip():
            _emit_log(log_callback, proc.stdout.strip())
        browser_url = ""
        try:
            url_proc = self._run_capture(["url", "-s", session_name], timeout=30)
            for token in (url_proc.stdout or "").split():
                if token.startswith("https://"):
                    browser_url = token
                    break
        except Exception:
            browser_url = ""
        return ColabRuntimeInfo(
            name=session_name,
            session_name=session_name,
            backend="cli",
            accelerator=acc,
            state="ACTIVE",
            browser_url=browser_url,
        )

    def upload_file(
        self,
        *,
        session_name: str,
        local_path: Path,
        remote_path: str,
        log_callback: LogCallback = None,
    ) -> None:
        _emit_log(
            log_callback,
            f"Uploading {local_path.name} -> {remote_path} via Colab CLI...",
        )
        self._run_capture(
            ["upload", "-s", session_name, str(local_path), remote_path],
            timeout=1800,
            retry_transient_proxy=True,
            log_callback=log_callback,
        )

    def download_file(
        self,
        *,
        session_name: str,
        remote_path: str,
        local_path: Path,
        log_callback: LogCallback = None,
    ) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        _emit_log(
            log_callback,
            f"Downloading {remote_path} -> {local_path} via Colab CLI...",
        )
        self._run_capture(
            ["download", "-s", session_name, remote_path, str(local_path)],
            timeout=1800,
            retry_transient_proxy=True,
            log_callback=log_callback,
        )

    def exec_script(
        self,
        *,
        session_name: str,
        script_path: Path,
        log_callback: LogCallback = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        cmd = [
            *self._base_cmd(),
            "exec",
            "-s",
            session_name,
            "--timeout",
            "0",
            "-f",
            str(script_path),
        ]
        _emit_log(
            log_callback,
            f"Executing remote Annolid job on Colab session '{session_name}'...",
        )
        max_attempts = max(1, int(self._PROXY_MAX_ATTEMPTS))
        output = ""
        rc = 0
        for attempt in range(1, max_attempts + 1):
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            lines: list[str] = []
            done_event = threading.Event()
            cancel_watcher: Optional[threading.Thread] = None
            if cancel_event is not None:

                def _watch_cancel(
                    _done: threading.Event = done_event,
                    _proc: subprocess.Popen[str] = proc,
                ) -> None:
                    while not _done.is_set():
                        if cancel_event.wait(0.1):
                            if _proc.poll() is None:
                                try:
                                    _proc.terminate()
                                except OSError:
                                    pass
                            return

                cancel_watcher = threading.Thread(
                    target=_watch_cancel,
                    name="colab-cli-cancel-watch",
                    daemon=True,
                )
                cancel_watcher.start()
            try:
                for line in proc.stdout:
                    lines.append(line)
                    _emit_log(log_callback, line.rstrip("\n"))
                    if cancel_event is not None and cancel_event.is_set():
                        proc.terminate()
                        raise InterruptedError("Colab CLI execution cancelled by user.")
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Colab CLI execution cancelled by user.")
                rc = int(proc.wait())
            finally:
                done_event.set()
                if cancel_watcher is not None:
                    cancel_watcher.join(timeout=0.5)
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=3.0)
                    except TypeError:
                        proc.wait()
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        try:
                            proc.wait(timeout=2.0)
                        except (TypeError, subprocess.TimeoutExpired):
                            pass
                stdout_close = getattr(proc.stdout, "close", None)
                if callable(stdout_close):
                    try:
                        stdout_close()
                    except OSError:
                        pass
            output = "".join(lines)
            if rc == 0:
                break
            if (
                attempt < max_attempts
                and "ANNOLID_COLAB_ERROR_JSON=" not in output
                and self._is_transient_proxy_error(output)
            ):
                delay = self._PROXY_RETRY_BASE_SECONDS * attempt
                _emit_log(
                    log_callback,
                    f"Colab HTTPS proxy warming up; retrying remote script in {delay:.1f}s "
                    f"(attempt {attempt + 1}/{max_attempts})...",
                )
                if cancel_event is not None:
                    if cancel_event.wait(delay):
                        raise InterruptedError("Colab CLI execution cancelled by user.")
                else:
                    time.sleep(delay)
                continue
            raise RuntimeError(f"Colab remote script failed with exit code {rc}.")
        # `colab exec` executes inside a Jupyter kernel and may exit 0 even when
        # the remote Python script raised an exception; detect explicit error marker.
        err_marker = "ANNOLID_COLAB_ERROR_JSON="
        for raw_line in reversed(output.splitlines()):
            idx = raw_line.find(err_marker)
            if idx != -1:
                raw_json = raw_line[idx + len(err_marker) :].strip()
                err_msg = raw_json
                try:
                    parsed_err = json.loads(raw_json)
                    if isinstance(parsed_err, dict) and parsed_err.get("error"):
                        err_msg = str(parsed_err["error"])
                except (json.JSONDecodeError, ValueError, TypeError):
                    logger.debug(
                        "Failed parsing structured Colab remote error JSON",
                        exc_info=True,
                    )
                raise RuntimeError(f"Colab remote script failed: {err_msg}")
        return output

    def mount_drive(
        self,
        *,
        session_name: str,
        mount_path: str = "/content/drive",
        log_callback: LogCallback = None,
    ) -> str:
        """Mount the user's personal Google Drive inside a Colab CLI runtime."""
        target_mount = str(mount_path or "/content/drive").strip() or "/content/drive"
        _emit_log(
            log_callback,
            f"Mounting personal Google Drive at '{target_mount}' on Colab session '{session_name}'...",
        )
        proc = self._run_capture(
            ["drivemount", "-s", session_name, target_mount],
            timeout=300,
            retry_transient_proxy=True,
            log_callback=log_callback,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        if out:
            _emit_log(log_callback, out)
        return out

    def stop_runtime(
        self, session_name: str, *, log_callback: LogCallback = None
    ) -> None:
        _emit_log(log_callback, f"Stopping Colab CLI session '{session_name}'...")
        proc = self._run_capture(["stop", "-s", session_name], timeout=60)
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".lower()
        if "not found" in combined and session_name.startswith(
            ("gpu-", "tpu-", "cpu-", "m-")
        ):
            if not self._unassign_orphan_endpoint(session_name):
                raise RuntimeError(
                    f"Colab session '{session_name}' was not found locally and could not "
                    "be unassigned on the Colab server."
                )


__all__ = [
    "ColabCliBackend",
    "LogCallback",
    "_emit_log",
]
