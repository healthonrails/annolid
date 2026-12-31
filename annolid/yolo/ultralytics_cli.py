from __future__ import annotations

import importlib.util
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Union

logger = logging.getLogger(__name__)

_VALID_OVERRIDE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SIGTERM_GRACE_SECONDS: float = 5.0


def locate_yolo_cli() -> List[str]:
    """Return the command prefix used to invoke the Ultralytics YOLO CLI.

    Prefers the ``yolo`` console script living alongside ``sys.executable``
    (checking the un-resolved virtualenv ``bin``/``Scripts`` directory before
    resolving symlinks so ``uv``/``venv`` installs never jump to a global ``yolo``
    binary). Falls back to ``PATH`` lookup and finally to invoking
    ``ultralytics.cfg.entrypoint`` with ``sys.executable``.
    """
    exe_names = ("yolo.exe", "yolo") if os.name == "nt" else ("yolo",)
    py_dirs: List[Path] = []
    if sys.executable:
        raw_parent = Path(sys.executable).parent
        py_dirs.append(raw_parent)
        try:
            resolved_parent = Path(sys.executable).resolve().parent
            if resolved_parent != raw_parent:
                py_dirs.append(resolved_parent)
        except OSError:
            pass
    for py_dir in py_dirs:
        for name in exe_names:
            candidate = py_dir / name
            try:
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    return [str(candidate)]
            except OSError:
                continue

    if sys.executable and importlib.util.find_spec("ultralytics") is not None:
        return [
            sys.executable,
            "-c",
            "import sys; from ultralytics.cfg import entrypoint; entrypoint()",
        ]

    exe = shutil.which("yolo")
    if exe:
        return [exe]

    raise RuntimeError(
        "Ultralytics YOLO CLI not found. Install the optional YOLO runtime with "
        '`python -m pip install "annolid[yolo]"`.'
    )


def _format_cli_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float, str)):
        return str(value)
    # Ultralytics parses structured CLI values with ast.literal_eval, which expects Python literals.
    return repr(value)


def _format_imgsz_value(imgsz: Optional[Any]) -> Optional[Any]:
    if imgsz is None:
        return None
    if isinstance(imgsz, (list, tuple)):
        return [int(v) for v in imgsz]
    return int(imgsz)


def _format_batch_value(
    batch: Optional[Union[int, float]],
) -> Optional[Union[int, float]]:
    if batch is None:
        return None
    if isinstance(batch, bool):
        return int(batch)
    if isinstance(batch, float):
        if 0.0 < batch < 1.0:
            return batch
        return int(batch)
    return int(batch)


def _append_kv(
    cmd: List[str],
    key: str,
    value: Any,
    *,
    seen_keys: Optional[Set[str]] = None,
) -> None:
    if value is None:
        return
    rendered = _format_cli_value(value)
    if rendered == "" or not rendered.strip():
        return
    if any(ch in rendered for ch in ("\r", "\n", "\x00")):
        raise ValueError(
            f"Invalid control character in Ultralytics CLI value for {key!r}"
        )
    norm_key = str(key).strip()
    if not norm_key:
        return
    if seen_keys is not None:
        if norm_key in seen_keys:
            return
        seen_keys.add(norm_key)
    cmd.append(f"{norm_key}={rendered}")


def _append_overrides(
    cmd: List[str],
    overrides: Optional[Dict[str, Any]],
    *,
    seen_keys: Set[str],
    reserved_keys: Set[str],
) -> None:
    if not overrides:
        return
    lower_reserved = {k.lower() for k in reserved_keys}
    lower_seen = {k.lower() for k in seen_keys}
    for key in sorted(overrides.keys()):
        norm_key = str(key).strip()
        if (
            not norm_key
            or norm_key.lower() in lower_reserved
            or norm_key.lower() in lower_seen
        ):
            continue
        if not _VALID_OVERRIDE_KEY_RE.match(norm_key):
            raise ValueError(f"Invalid Ultralytics override key: {key!r}")
        _append_kv(cmd, norm_key, overrides[key], seen_keys=seen_keys)
        lower_seen.add(norm_key.lower())


def build_yolo_train_command(
    *,
    model: str,
    data: str,
    epochs: Optional[int] = None,
    imgsz: Optional[Any] = None,
    batch: Optional[Union[int, float]] = None,
    device: Optional[str] = None,
    project: Optional[str] = None,
    name: Optional[str] = None,
    exist_ok: Optional[bool] = None,
    plots: Optional[bool] = None,
    workers: Optional[int] = None,
    resume: Optional[bool] = None,
    freeze: Optional[int] = None,
    patience: Optional[int] = None,
    cache: Optional[Any] = None,
    overrides: Optional[Dict[str, Any]] = None,
    yolo_cmd: Optional[Sequence[str]] = None,
) -> List[str]:
    cmd: List[str] = list(yolo_cmd or locate_yolo_cli())
    cmd.append("train")
    seen: Set[str] = set()
    _append_kv(cmd, "model", model, seen_keys=seen)
    _append_kv(cmd, "data", data, seen_keys=seen)
    if epochs is not None:
        _append_kv(cmd, "epochs", int(epochs), seen_keys=seen)
    _append_kv(cmd, "imgsz", _format_imgsz_value(imgsz), seen_keys=seen)
    _append_kv(cmd, "batch", _format_batch_value(batch), seen_keys=seen)

    device_str = str(device).strip() if device is not None else ""
    if device_str:
        from annolid.yolo.runtime import resolve_yolo_device

        device_str = resolve_yolo_device(device_str)
    _append_kv(cmd, "device", device_str if device_str else None, seen_keys=seen)
    _append_kv(cmd, "project", project, seen_keys=seen)
    _append_kv(cmd, "name", name, seen_keys=seen)
    _append_kv(cmd, "exist_ok", exist_ok, seen_keys=seen)
    _append_kv(cmd, "plots", plots, seen_keys=seen)
    _append_kv(cmd, "workers", workers, seen_keys=seen)
    if resume is not None:
        seen.add("resume")
        if resume:
            cmd.append("resume=True")
    if freeze is not None:
        seen.add("freeze")
        if int(freeze) > 0:
            cmd.append(f"freeze={int(freeze)}")
    if patience is not None:
        _append_kv(cmd, "patience", int(patience), seen_keys=seen)
    if cache is not None:
        _append_kv(cmd, "cache", cache, seen_keys=seen)

    if overrides:
        for k, v in overrides.items():
            if str(k).strip().lower() == "pretrained" and isinstance(v, (str, Path)):
                v_str = str(v).strip()
                if v_str.lower() not in {"true", "false", "1", "0", ""}:
                    from annolid.yolo.runtime import validate_yolo_weight_source

                    validate_yolo_weight_source(v_str)

    # Primary explicit arguments and control keys must never be clobbered by overrides.
    _append_overrides(
        cmd,
        overrides,
        seen_keys=seen,
        reserved_keys={
            "model",
            "data",
            "cfg",
            "mode",
            "task",
            "project",
            "name",
            "resume",
        },
    )

    return cmd


def build_yolo_val_command(
    *,
    model: str,
    data: str,
    imgsz: Optional[Any] = None,
    batch: Optional[Union[int, float]] = None,
    device: Optional[str] = None,
    project: Optional[str] = None,
    name: Optional[str] = None,
    split: Optional[str] = None,
    plots: Optional[bool] = None,
    save_json: Optional[bool] = None,
    workers: Optional[int] = None,
    overrides: Optional[Dict[str, Any]] = None,
    yolo_cmd: Optional[Sequence[str]] = None,
) -> List[str]:
    cmd: List[str] = list(yolo_cmd or locate_yolo_cli())
    cmd.append("val")
    seen: Set[str] = set()
    _append_kv(cmd, "model", model, seen_keys=seen)
    _append_kv(cmd, "data", data, seen_keys=seen)
    _append_kv(cmd, "imgsz", _format_imgsz_value(imgsz), seen_keys=seen)
    _append_kv(cmd, "batch", _format_batch_value(batch), seen_keys=seen)

    device_str = str(device).strip() if device is not None else ""
    if device_str:
        from annolid.yolo.runtime import resolve_yolo_device

        device_str = resolve_yolo_device(device_str)
    _append_kv(cmd, "device", device_str if device_str else None, seen_keys=seen)
    _append_kv(cmd, "project", project, seen_keys=seen)
    _append_kv(cmd, "name", name, seen_keys=seen)
    _append_kv(cmd, "split", split, seen_keys=seen)
    _append_kv(cmd, "plots", plots, seen_keys=seen)
    _append_kv(cmd, "save_json", save_json, seen_keys=seen)
    _append_kv(cmd, "workers", workers, seen_keys=seen)

    _append_overrides(
        cmd,
        overrides,
        seen_keys=seen,
        reserved_keys={"model", "data", "cfg", "mode", "task", "project", "name"},
    )

    return cmd


def build_yolo_export_command(
    *,
    model: str,
    export_format: str = "onnx",
    imgsz: Optional[Any] = None,
    half: Optional[bool] = None,
    device: Optional[str] = None,
    dynamic: Optional[bool] = None,
    simplify: Optional[bool] = None,
    opset: Optional[int] = None,
    nms: Optional[bool] = None,
    int8: Optional[bool] = None,
    data: Optional[str] = None,
    batch: Optional[int] = None,
    workspace: Optional[float] = None,
    end2end: Optional[bool] = None,
    overrides: Optional[Dict[str, Any]] = None,
    yolo_cmd: Optional[Sequence[str]] = None,
) -> List[str]:
    """Build an Ultralytics ``yolo export`` CLI command."""
    cmd: List[str] = list(yolo_cmd or locate_yolo_cli())
    cmd.append("export")
    seen: Set[str] = set()
    _append_kv(cmd, "model", model, seen_keys=seen)
    _append_kv(cmd, "format", str(export_format).strip() or "onnx", seen_keys=seen)
    _append_kv(cmd, "imgsz", _format_imgsz_value(imgsz), seen_keys=seen)
    _append_kv(cmd, "half", half, seen_keys=seen)
    device_str = str(device).strip() if device is not None else ""
    if device_str:
        from annolid.yolo.runtime import resolve_yolo_device

        device_str = resolve_yolo_device(device_str)
    _append_kv(cmd, "device", device_str if device_str else None, seen_keys=seen)
    _append_kv(cmd, "dynamic", dynamic, seen_keys=seen)
    _append_kv(cmd, "simplify", simplify, seen_keys=seen)
    _append_kv(cmd, "opset", int(opset) if opset is not None else None, seen_keys=seen)
    _append_kv(cmd, "nms", nms, seen_keys=seen)
    _append_kv(cmd, "int8", int8, seen_keys=seen)
    _append_kv(cmd, "data", data, seen_keys=seen)
    _append_kv(cmd, "batch", int(batch) if batch is not None else None, seen_keys=seen)
    _append_kv(cmd, "workspace", workspace, seen_keys=seen)
    _append_kv(cmd, "end2end", end2end, seen_keys=seen)
    _append_overrides(
        cmd,
        overrides,
        seen_keys=seen,
        reserved_keys={"model", "format", "cfg", "mode", "task"},
    )
    return cmd


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    # A POSIX parent can exit while its children still hold the output pipe.
    if os.name == "nt" and proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            # type: ignore[attr-defined]
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        try:
            proc.terminate()
        except (OSError, subprocess.SubprocessError):
            logger.debug(
                "Failed to terminate YOLO CLI subprocess pid=%s",
                getattr(proc, "pid", None),
                exc_info=True,
            )


def _force_kill_process_tree(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                proc.kill()
    except (OSError, ValueError, subprocess.SubprocessError):
        try:
            proc.kill()
        except (OSError, subprocess.SubprocessError):
            logger.debug(
                "Failed to SIGKILL YOLO CLI subprocess pid=%s",
                getattr(proc, "pid", None),
                exc_info=True,
            )


@dataclass(frozen=True)
class YOLOCLICompleted:
    command: List[str]
    returncode: int
    output_tail: List[str]


def run_yolo_cli(
    command: Sequence[str],
    *,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[Path] = None,
    stop_event: Optional[object] = None,
    output_sink: Optional[Callable[[str], None]] = None,
    tail_lines: int = 200,
    timeout_s: Optional[float] = None,
    process_callback: Optional[
        Callable[[Optional[subprocess.Popen[str]]], None]
    ] = None,
) -> YOLOCLICompleted:
    """Run a YOLO CLI command, streaming stdout/stderr to a sink while retaining a tail for errors."""

    if timeout_s is not None and float(timeout_s) <= 0:
        raise ValueError("timeout_s must be positive when provided")
    deadline = time.monotonic() + float(timeout_s) if timeout_s is not None else None

    def check_cancelled() -> None:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("YOLO training cancelled.")
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(
                f"YOLO CLI command timed out after {float(timeout_s):.1f}s."
            )

    if tail_lines < 1:
        raise ValueError("tail_lines must be positive")
    check_cancelled()
    merged_env = os.environ.copy()
    if env:
        merged_env.update({str(k): str(v) for k, v in env.items()})

    # Ensure child subprocess has a writable YOLO_CONFIG_DIR in sandboxed/read-only HOME envs.
    if not merged_env.get("YOLO_CONFIG_DIR"):
        try:
            from annolid.yolo.runtime import ensure_writable_ultralytics_config_dir

            cfg_dir = ensure_writable_ultralytics_config_dir()
            if cfg_dir is not None and os.environ.get("YOLO_CONFIG_DIR"):
                merged_env["YOLO_CONFIG_DIR"] = os.environ["YOLO_CONFIG_DIR"]
        except Exception:
            logger.debug(
                "Skipping YOLO_CONFIG_DIR check for CLI subprocess", exc_info=True
            )

    # Prevent matplotlib backends from requiring a GUI environment in training.
    merged_env.setdefault("MPLBACKEND", "Agg")
    merged_env.setdefault("PYTHONUNBUFFERED", "1")
    merged_env.setdefault("PYTHONUTF8", "1")
    merged_env.setdefault("PYTHONIOENCODING", "utf-8")
    # On Apple Silicon, allow unsupported PyTorch MPS ops to fall back to CPU
    # instead of crashing mid-training unless the user explicitly disabled it.
    if sys.platform == "darwin":
        merged_env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    if output_sink is None:

        def output_sink(_line):
            return None

    cmd_list = [str(part) for part in command]
    proc = subprocess.Popen(
        cmd_list,
        cwd=str(cwd) if cwd is not None else None,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        bufsize=1,
        errors="replace",
        start_new_session=(os.name != "nt"),
        creationflags=(
            # type: ignore[attr-defined]
            subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        ),
    )
    if process_callback is not None:
        try:
            process_callback(proc)
        except Exception:
            logger.debug("YOLO CLI process_callback(proc) failed", exc_info=True)

    # Reading a pipe can block indefinitely while a model is loading or stalled.
    # Keep cancellation in this thread and perform blocking reads separately.
    output: Queue[object] = Queue(maxsize=256)
    reader_stop = threading.Event()
    eof = object()

    def enqueue(item: object) -> None:
        while not reader_stop.is_set():
            try:
                output.put(item, timeout=0.1)
                return
            except Full:
                continue

    def read_output() -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if reader_stop.is_set():
                    break
                enqueue(line)
        except Exception as exc:
            enqueue(exc)
        finally:
            enqueue(eof)

    reader = threading.Thread(
        target=read_output, name="annolid-yolo-output", daemon=True
    )
    tail = deque(maxlen=tail_lines)
    completed = False
    lingering_descendants = False
    try:
        reader.start()
        reached_eof = False
        exited_at: Optional[float] = None
        post_exit_drain_s = 3.0
        while not reached_eof or proc.poll() is None:
            check_cancelled()
            if proc.poll() is not None and not reached_eof:
                if exited_at is None:
                    exited_at = time.monotonic()
                elif time.monotonic() - exited_at >= post_exit_drain_s:
                    # A lingering descendant still holds stdout open; stop waiting.
                    lingering_descendants = True
                    _terminate_process_tree(proc)
                    break
            try:
                item = output.get(timeout=0.1)
            except Empty:
                continue
            if item is eof:
                reached_eof = True
            elif isinstance(item, Exception):
                raise item
            else:
                assert isinstance(item, str)
                output_sink(item)
                tail.append(item.rstrip("\n"))
        check_cancelled()
        completed = True
        return YOLOCLICompleted(
            command=cmd_list, returncode=proc.wait(), output_tail=list(tail)
        )
    finally:
        reader_stop.set()
        if not completed:
            _terminate_process_tree(proc)
        if proc.poll() is None:
            try:
                proc.wait(timeout=_SIGTERM_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                _force_kill_process_tree(proc)
                try:
                    proc.wait(timeout=_SIGTERM_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    logger.warning(
                        "YOLO CLI subprocess pid=%s did not exit after SIGKILL",
                        getattr(proc, "pid", None),
                    )
        elif lingering_descendants or not completed:
            if reader.ident is not None:
                reader.join(timeout=0.5)
            if reader.is_alive() or not completed:
                # Ensure orphaned descendants in the process group/tree are also stopped.
                _force_kill_process_tree(proc)
        if reader.ident is not None:
            reader.join(timeout=1)
        # An inherited pipe held by another process must not block cleanup.
        if not reader.is_alive() and proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                logger.debug("Failed closing YOLO CLI stdout pipe", exc_info=True)
        if process_callback is not None:
            try:
                process_callback(None)
            except Exception:
                logger.debug("YOLO CLI process_callback(None) failed", exc_info=True)


def format_yolo_cli_error(
    completed: YOLOCLICompleted,
    *,
    model: Optional[str] = None,
    device: Optional[str] = None,
) -> str:
    """Format an actionable diagnostic message for a failed YOLO CLI invocation."""
    tail_lines = completed.output_tail[-50:]
    tail = "\n".join(tail_lines)
    header = f"YOLO CLI failed (exit {completed.returncode})"
    if model:
        header += f" while training {model!r}"
    header += "."

    hints: List[str] = []
    tail_lower = tail.lower()
    device_lower = str(device or "").strip().lower()
    if device_lower == "mps" or any(
        token in tail_lower
        for token in (
            "not currently implemented for the mps",
            "mps backend out of memory",
            "placeholder storage has not been allocated on mps",
            "mpsgraph",
        )
    ):
        hints.append(
            "Apple MPS backend error detected. Re-run with --device cpu (or select CPU in Device), "
            "or reduce batch size / image size."
        )
    elif "out of memory" in tail_lower or "cuda out of memory" in tail_lower:
        hints.append(
            "GPU out-of-memory detected. Try a smaller batch size (e.g. --batch 4) "
            "or smaller image size (e.g. --imgsz 640)."
        )

    parts = [header, f"Command: {' '.join(completed.command)}"]
    if hints:
        parts.append("Suggestion:\n- " + "\n- ".join(hints))
    parts.append(f"Last output:\n{tail}")
    return "\n\n".join(parts)


def ensure_parent_dir(path_str: str) -> str:
    """Best-effort mkdir for parent directories when a CLI argument is an output or weight path."""
    try:
        p = Path(path_str).expanduser()
        parent = p.parent
        if parent and str(parent) not in {".", ""}:
            parent.mkdir(parents=True, exist_ok=True)
        return str(p)
    except Exception:
        return str(path_str)
