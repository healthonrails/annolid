from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

from annolid.utils.logger import logger


FLYBODY_GITHUB_URL = "https://github.com/TuragaLab/flybody.git"
_PROBE_CACHE_TTL_SECONDS = 120.0
_PROBE_TIMEOUT_CACHE_TTL_SECONDS = 15.0
_PROBE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_PROBE_CACHE_LOCK = threading.Lock()
_PYTHON_VERSION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")
_SSH_GIT_URL_RE = re.compile(r"^git@[A-Za-z0-9._-]+:[A-Za-z0-9._/-]+(?:\.git)?$")


def _venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _validate_git_clone_url(repo_url: str) -> str:
    url = str(repo_url or "").strip()
    if (
        not url
        or url.startswith("-")
        or any(ord(ch) < 32 or ch.isspace() for ch in url)
    ):
        raise ValueError(f"Invalid git repository URL: {repo_url!r}")
    if _SSH_GIT_URL_RE.match(url):
        return url
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(
            f"Only HTTPS or SSH git repository URLs are allowed, got: {repo_url!r}"
        )
    return url


def clear_flybody_probe_cache() -> None:
    """Clear cached FlyBody runtime probe results so subsequent checks re-probe."""
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE.clear()


def resolve_local_flybody_repo() -> Path | None:
    env_value = os.environ.get("ANNOLID_FLYBODY_PATH", "").strip()
    candidates = []
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.append(Path.home() / "Downloads" / "flybody")
    for candidate in candidates:
        try:
            if (
                candidate / "flybody" / "fruitfly" / "assets" / "fruitfly.xml"
            ).exists():
                return candidate
        except OSError:
            continue
    return None


def default_flybody_install_dir() -> Path:
    return Path.home() / "Downloads" / "flybody"


def default_flybody_runtime_venv() -> Path:
    return Path.cwd() / ".venv311"


def repo_local_flybody_python(repo_root: str | Path | None = None) -> Path | None:
    root = (
        Path(repo_root).expanduser()
        if repo_root is not None
        else resolve_local_flybody_repo()
    )
    if root is None:
        return None
    return _venv_python_path(root / ".venv")


def flybody_runtime_python_candidates() -> list[Path]:
    candidates = []
    repo_python = repo_local_flybody_python()
    if repo_python is not None:
        candidates.append(repo_python)
    candidates.extend(
        [
            _venv_python_path(default_flybody_runtime_venv()),
            _venv_python_path(Path.cwd() / ".venv"),
            Path(sys.executable),
        ]
    )
    seen: set[str] = set()
    resolved: list[Path] = []
    for candidate in candidates:
        key = str(candidate.expanduser())
        if key in seen:
            continue
        seen.add(key)
        resolved.append(Path(key))
    return resolved


def build_clone_flybody_command(repo_url: str, destination: str | Path) -> list[str]:
    safe_url = _validate_git_clone_url(repo_url)
    dest_str = str(Path(destination).expanduser())
    if not dest_str or dest_str.startswith("-") or "\0" in dest_str:
        raise ValueError(f"Invalid FlyBody clone destination: {destination!r}")
    return ["git", "clone", "--", safe_url, dest_str]


def build_setup_flybody_command(
    *,
    repo_root: str | Path,
    flybody_path: str | Path,
    venv_dir: str | Path,
    python_version: str = "3.12",
) -> list[str]:
    py_ver = str(python_version or "").strip()
    if not _PYTHON_VERSION_RE.match(py_ver):
        raise ValueError(f"Invalid Python version specification: {python_version!r}")
    flybody_str = str(Path(flybody_path).expanduser())
    venv_str = str(Path(venv_dir).expanduser())
    for label, val in (("flybody_path", flybody_str), ("venv_dir", venv_str)):
        if not val or val.startswith("-") or "\0" in val:
            raise ValueError(f"Invalid {label}: {val!r}")
    script_path = Path(repo_root).expanduser() / "scripts" / "setup_flybody_uv.sh"
    return [
        "bash",
        str(script_path),
        "--flybody-path",
        flybody_str,
        "--venv-dir",
        venv_str,
        "--python",
        py_ver,
    ]


def build_probe_flybody_command(python_executable: str | Path) -> list[str]:
    return [
        str(Path(python_executable).expanduser()),
        "-m",
        "annolid.simulation.flybody_live",
        "--probe",
        "--json",
    ]


def build_live_flybody_command(
    python_executable: str | Path,
    *,
    out_path: str | Path,
    steps: int = 180,
    seed: int = 7,
    behavior: str = "walk_imitation",
    controller: str | None = None,
    dynamics: str | None = None,
    connectome_path: str | Path | None = None,
) -> list[str]:
    command = [
        str(Path(python_executable).expanduser()),
        "-m",
        "annolid.simulation.flybody_live",
        "--behavior",
        str(behavior),
        "--out",
        str(Path(out_path).expanduser()),
        "--steps",
        str(int(steps)),
        "--seed",
        str(int(seed)),
    ]
    if controller:
        command.extend(["--controller", str(controller)])
    if dynamics:
        command.extend(["--dynamics", str(dynamics)])
    if connectome_path:
        command.extend(["--connectome-path", str(Path(connectome_path).expanduser())])
    return command


def probe_flybody_runtime(
    python_executable: str | Path,
    *,
    timeout: float = 30.0,
    force_refresh: bool = False,
) -> dict[str, Any]:
    python_path = str(Path(python_executable).expanduser())
    now = time.monotonic()
    if not force_refresh:
        with _PROBE_CACHE_LOCK:
            cached = _PROBE_CACHE.get(python_path)
        if cached is not None:
            ttl = (
                _PROBE_TIMEOUT_CACHE_TTL_SECONDS
                if cached[1].get("timed_out")
                else _PROBE_CACHE_TTL_SECONDS
            )
            if (now - cached[0]) < ttl:
                logger.info("Reusing cached FlyBody probe for %s", python_path)
                return dict(cached[1])
    command = build_probe_flybody_command(python_executable)
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=str(Path.cwd()),
            check=False,
            capture_output=True,
            text=True,
            timeout=float(timeout),
        )
    except subprocess.TimeoutExpired:
        payload = {
            "python": python_path,
            "returncode": -1,
            "stderr": f"FlyBody runtime probe timed out after {float(timeout):.1f}s.",
            "ready": False,
            "timed_out": True,
        }
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE[python_path] = (now, dict(payload))
        return payload
    except OSError as exc:
        payload = {
            "python": python_path,
            "returncode": -1,
            "stderr": f"Failed executing FlyBody runtime probe: {exc}",
            "ready": False,
        }
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE[python_path] = (now, dict(payload))
        return payload
    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    payload: dict[str, Any]
    try:
        payload = json.loads(stdout) if stdout else {}
    except json.JSONDecodeError:
        payload = {}
    payload.setdefault("python", python_path)
    payload["returncode"] = int(completed.returncode)
    if stderr:
        payload["stderr"] = stderr
    payload["ready"] = bool(payload.get("ready")) and completed.returncode == 0
    frozen = dict(payload)
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE[python_path] = (now, frozen)
    logger.info(
        "FlyBody probe finished for %s in %.1fms (ready=%s, returncode=%s)",
        python_path,
        (time.perf_counter() - started) * 1000.0,
        bool(frozen.get("ready")),
        frozen.get("returncode"),
    )
    return dict(frozen)


def pick_ready_flybody_runtime(
    *, force_refresh: bool = False
) -> tuple[Path | None, dict[str, Any]]:
    if force_refresh:
        clear_flybody_probe_cache()
    best: dict[str, Any] = {}
    for candidate in flybody_runtime_python_candidates():
        if not candidate.exists():
            continue
        payload = probe_flybody_runtime(candidate)
        if payload.get("ready"):
            return candidate, payload
        if not best:
            best = payload
    return None, best


def summarize_flybody_status(*, force_refresh: bool = False) -> dict[str, Any]:
    if force_refresh:
        clear_flybody_probe_cache()
    repo_root = resolve_local_flybody_repo()
    candidates = []
    ready = False
    for candidate in flybody_runtime_python_candidates():
        record = {
            "python": str(candidate),
            "exists": candidate.exists(),
        }
        if candidate.exists():
            probe = probe_flybody_runtime(candidate)
            record.update(probe)
            ready = ready or bool(probe.get("ready"))
        candidates.append(record)
    return {
        "repo_root": str(repo_root) if repo_root is not None else None,
        "ready": ready,
        "candidates": candidates,
    }
