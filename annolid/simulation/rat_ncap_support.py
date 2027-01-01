"""Pure-Python runtime discovery and subprocess command builders for Rat NCAP."""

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

RAT_NCAP_GITHUB_URL = "https://github.com/rat-ncap/rat-ncap.git"
_PROBE_CACHE_TTL_SECONDS = 120.0
_PROBE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_PROBE_CACHE_LOCK = threading.Lock()
_SSH_GIT_URL_RE = re.compile(r"^git@[A-Za-z0-9._-]+:[A-Za-z0-9._/-]+(?:\.git)?$")


def _venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def clear_rat_ncap_probe_cache() -> None:
    """Clear cached Rat NCAP runtime probe results."""
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE.clear()


def resolve_local_rat_ncap_repo() -> Path | None:
    """Locate an optional external clone of `rat-ncap/rat-ncap`."""
    env_value = os.environ.get("ANNOLID_RAT_NCAP_PATH", "").strip()
    candidates: list[Path] = []
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.extend(
        [
            Path.home() / "Downloads" / "rat-ncap",
            Path.home() / "Desktop" / "rat-ncap",
            Path.cwd().parent / "rat-ncap",
        ]
    )
    for candidate in candidates:
        try:
            if (
                candidate
                / "projects"
                / "rodent"
                / "envs"
                / "bodies"
                / "rat"
                / "rat.xml"
            ).exists():
                return candidate
        except OSError:
            continue
    return None


def resolve_rat_xml_path(repo_root: str | Path | None = None) -> Path | None:
    """Resolve `rat.xml` from an explicit or auto-discovered `rat-ncap` checkout."""
    root = (
        Path(repo_root).expanduser()
        if repo_root is not None
        else resolve_local_rat_ncap_repo()
    )
    if root is None:
        return None
    candidate = root / "projects" / "rodent" / "envs" / "bodies" / "rat" / "rat.xml"
    try:
        return candidate if candidate.exists() else None
    except OSError:
        return None


def default_rat_ncap_install_dir() -> Path:
    return Path.home() / "Downloads" / "rat-ncap"


def rat_ncap_runtime_python_candidates() -> list[Path]:
    candidates: list[Path] = []
    repo = resolve_local_rat_ncap_repo()
    if repo is not None:
        candidates.append(_venv_python_path(repo / ".venv"))
    candidates.extend(
        [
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


def build_clone_rat_ncap_command(
    repo_url: str = RAT_NCAP_GITHUB_URL, destination: str | Path | None = None
) -> list[str]:
    url = str(repo_url or "").strip()
    if (
        not url
        or url.startswith("-")
        or any(ord(ch) < 32 or ch.isspace() for ch in url)
    ):
        raise ValueError(f"Invalid git repository URL: {repo_url!r}")
    if not _SSH_GIT_URL_RE.match(url):
        parsed = urlparse(url)
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            raise ValueError(
                f"Only HTTPS or SSH git repository URLs are allowed, got: {repo_url!r}"
            )
    dest = (
        Path(destination).expanduser()
        if destination is not None
        else default_rat_ncap_install_dir()
    )
    dest_str = str(dest)
    if not dest_str or dest_str.startswith("-") or "\0" in dest_str:
        raise ValueError(f"Invalid Rat NCAP clone destination: {destination!r}")
    return ["git", "clone", "--", url, dest_str]


def build_probe_rat_ncap_command(python_executable: str | Path) -> list[str]:
    return [
        str(Path(python_executable).expanduser()),
        "-m",
        "annolid.simulation.rat_ncap_live",
        "--probe",
        "--json",
    ]


def build_live_rat_ncap_command(
    python_executable: str | Path,
    *,
    out_path: str | Path,
    steps: int = 180,
    seed: int = 7,
    behavior: str = "trot",
    interface: str = "flexor_extensor",
    coat: str = "black_hooded",
    target_speed: float | None = None,
    ablation: str = "none",
    ablation_scale: float = 0.0,
    rg_noise_std: float = 0.0,
    terrain_bump_cm: float = 0.0,
) -> list[str]:
    command = [
        str(Path(python_executable).expanduser()),
        "-m",
        "annolid.simulation.rat_ncap_live",
        "--behavior",
        str(behavior),
        "--interface",
        str(interface),
        "--coat",
        str(coat),
        "--ablation",
        str(ablation),
        "--ablation-scale",
        str(float(ablation_scale)),
        "--rg-noise-std",
        str(float(rg_noise_std)),
        "--terrain-bump-cm",
        str(float(terrain_bump_cm)),
        "--out",
        str(Path(out_path).expanduser()),
        "--steps",
        str(int(steps)),
        "--seed",
        str(int(seed)),
    ]
    if target_speed is not None:
        command.extend(["--target-speed", str(float(target_speed))])
    return command


def probe_rat_ncap_runtime(
    python_executable: str | Path,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    python_path = str(Path(python_executable).expanduser())
    now = time.monotonic()
    if not force_refresh:
        with _PROBE_CACHE_LOCK:
            cached = _PROBE_CACHE.get(python_path)
        if cached is not None and (now - cached[0]) < _PROBE_CACHE_TTL_SECONDS:
            return dict(cached[1])
    command = build_probe_rat_ncap_command(python_executable)
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=str(Path.cwd()),
            check=False,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
    except subprocess.TimeoutExpired:
        payload = {
            "python": python_path,
            "returncode": -1,
            "ready": False,
            "error": "Rat NCAP runtime probe timed out after 15.0s.",
        }
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE[python_path] = (now, dict(payload))
        return payload
    except OSError as exc:
        payload = {
            "python": python_path,
            "returncode": -1,
            "ready": False,
            "error": f"Failed executing Rat NCAP runtime probe: {exc}",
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
        "Rat NCAP probe finished for %s in %.1fms (ready=%s, mujoco=%s)",
        python_path,
        (time.perf_counter() - started) * 1000.0,
        bool(frozen.get("ready")),
        bool(frozen.get("mujoco_available")),
    )
    return dict(frozen)


def pick_ready_rat_ncap_runtime(
    *, force_refresh: bool = False
) -> tuple[Path | None, dict[str, Any]]:
    if force_refresh:
        clear_rat_ncap_probe_cache()
    best: dict[str, Any] = {}
    for candidate in rat_ncap_runtime_python_candidates():
        if not candidate.exists():
            continue
        payload = probe_rat_ncap_runtime(candidate)
        if payload.get("ready"):
            return candidate, payload
        if not best:
            best = payload
    return None, best


def summarize_rat_ncap_status(*, force_refresh: bool = False) -> dict[str, Any]:
    if force_refresh:
        clear_rat_ncap_probe_cache()
    repo_root = resolve_local_rat_ncap_repo()
    rat_xml = resolve_rat_xml_path(repo_root)
    candidates = []
    ready = False
    mujoco_ready = False
    for candidate in rat_ncap_runtime_python_candidates():
        record: dict[str, Any] = {
            "python": str(candidate),
            "exists": candidate.exists(),
        }
        if candidate.exists():
            probe = probe_rat_ncap_runtime(candidate)
            record.update(probe)
            ready = ready or bool(probe.get("ready"))
            mujoco_ready = mujoco_ready or bool(probe.get("mujoco_rat_ready"))
        candidates.append(record)
    return {
        "repo_root": str(repo_root) if repo_root is not None else None,
        "rat_xml_path": str(rat_xml) if rat_xml is not None else None,
        "ready": ready,
        "mujoco_rat_ready": mujoco_ready,
        "candidates": candidates,
    }
