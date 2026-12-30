"""Deterministic sandbox execution helper for generated analysis code."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import threading
from typing import Any


class SandboxExecutionError(RuntimeError):
    pass


_FORBIDDEN_ATTRS = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "tb_frame",
        "tb_next",
        "func_globals",
        "func_code",
        "func_closure",
        "format",
        "format_map",
    }
)
_MAX_SANDBOX_INPUT_BYTES = 8 * 1024 * 1024
_MAX_SANDBOX_STDOUT_BYTES = 4 * 1024 * 1024
_MAX_SANDBOX_STDERR_BYTES = 256 * 1024
_MAX_SANDBOX_MEM_BYTES = 512 * 1024 * 1024
_MAX_SANDBOX_CONST_POW = 10_000
_MAX_SANDBOX_CONST_REPEAT = 1_000_000
_STREAM_READ_CHUNK_BYTES = 8192

_CHILD_RUNNER = r"""
import ast, json, sys
sys.setrecursionlimit(200)
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(4300)
max_stdout_bytes = int(sys.argv[2]) if len(sys.argv) > 2 else 4 * 1024 * 1024
max_mem_bytes = int(sys.argv[3]) if len(sys.argv) > 3 else 512 * 1024 * 1024
try:
    import resource
    cpu_limit = max(1, int(float(sys.argv[1]))) if len(sys.argv) > 1 else 5
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
    except (OSError, ValueError):
        pass
    if hasattr(resource, "RLIMIT_NOFILE"):
        try:
            soft_f, hard_f = resource.getrlimit(resource.RLIMIT_NOFILE)
            cap_f = min(64, hard_f) if hard_f != resource.RLIM_INFINITY else 64
            if soft_f == resource.RLIM_INFINITY or soft_f > cap_f:
                resource.setrlimit(resource.RLIMIT_NOFILE, (cap_f, hard_f))
        except (OSError, ValueError):
            pass
    if sys.platform.startswith("linux") and hasattr(resource, "RLIMIT_AS"):
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard == resource.RLIM_INFINITY or hard > max_mem_bytes:
            resource.setrlimit(resource.RLIMIT_AS, (max_mem_bytes, max_mem_bytes))
        else:
            resource.setrlimit(resource.RLIMIT_AS, (min(soft, max_mem_bytes), hard))
    elif hasattr(resource, "RLIMIT_DATA"):
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
            if hard == resource.RLIM_INFINITY or hard > max_mem_bytes:
                resource.setrlimit(resource.RLIMIT_DATA, (max_mem_bytes, max_mem_bytes))
            elif soft == resource.RLIM_INFINITY or soft > max_mem_bytes:
                resource.setrlimit(resource.RLIMIT_DATA, (min(hard, max_mem_bytes), hard))
        except (OSError, ValueError):
            pass
except (ImportError, OSError, ValueError):
    pass

payload = json.loads(sys.stdin.read())
code = payload["code"]
inputs = payload["inputs"]
tree = ast.parse(code, mode="exec")
safe_builtins = {
    "len": len,
    "min": min,
    "max": max,
    "sum": sum,
    "sorted": sorted,
    "range": range,
    "float": float,
    "int": int,
    "str": str,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "abs": abs,
    "round": round,
    "enumerate": enumerate,
    "zip": zip,
    "any": any,
    "all": all,
}
ns = {"__builtins__": safe_builtins}
exec(compile(tree, "<generated_analysis>", "exec"), ns, ns)
run_callable = ns.get("run")
if not callable(run_callable):
    raise RuntimeError("Generated analysis must define run(inputs).")
result = run_callable(dict(inputs))
if not isinstance(result, dict):
    result = {"result": result}
encoded = json.dumps(result)
if len(encoded.encode("utf-8", errors="replace")) > max_stdout_bytes:
    raise RuntimeError("Sandboxed analysis output exceeded size limit.")
sys.stdout.write(encoded)
"""


def _is_forbidden_identifier(name: str) -> bool:
    return name.startswith("__") or name.endswith("__")


def _validate_sandbox_ast(tree: ast.AST) -> None:
    match_class_cls = getattr(ast, "MatchClass", None)
    match_as_cls = getattr(ast, "MatchAs", None)
    match_star_cls = getattr(ast, "MatchStar", None)
    match_mapping_cls = getattr(ast, "MatchMapping", None)
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            if (
                isinstance(node.op, ast.Pow)
                and isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, (int, float))
                and abs(float(node.right.value)) > _MAX_SANDBOX_CONST_POW
            ):
                raise SandboxExecutionError(
                    "Excessive constant exponentiation is not allowed in sandboxed analysis."
                )
            if isinstance(node.op, ast.Mult):
                for side in (node.left, node.right):
                    if (
                        isinstance(side, ast.Constant)
                        and isinstance(side.value, int)
                        and abs(side.value) > _MAX_SANDBOX_CONST_REPEAT
                    ):
                        other = node.right if side is node.left else node.left
                        if isinstance(
                            other, (ast.Constant, ast.List, ast.Tuple)
                        ) and not (
                            isinstance(other, ast.Constant)
                            and isinstance(other.value, (int, float))
                        ):
                            raise SandboxExecutionError(
                                "Excessive sequence repetition is not allowed in sandboxed analysis."
                            )
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise SandboxExecutionError(
                "Imports are not allowed in sandboxed analysis."
            )
        if isinstance(node, ast.Attribute):
            attr = str(node.attr or "")
            if _is_forbidden_identifier(attr) or attr in _FORBIDDEN_ATTRS:
                raise SandboxExecutionError(
                    f"Disallowed attribute access in sandboxed analysis: {attr!r}"
                )
        if isinstance(node, ast.Name):
            name = str(node.id or "")
            if _is_forbidden_identifier(name):
                raise SandboxExecutionError(
                    f"Disallowed identifier in sandboxed analysis: {name!r}"
                )
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            def_name = str(node.name or "")
            if _is_forbidden_identifier(def_name):
                raise SandboxExecutionError(
                    f"Disallowed definition name in sandboxed analysis: {def_name!r}"
                )
        if isinstance(node, ast.arg):
            arg_name = str(node.arg or "")
            if _is_forbidden_identifier(arg_name):
                raise SandboxExecutionError(
                    f"Disallowed parameter name in sandboxed analysis: {arg_name!r}"
                )
        if isinstance(node, ast.keyword) and node.arg is not None:
            kw_name = str(node.arg or "")
            if _is_forbidden_identifier(kw_name) or kw_name in _FORBIDDEN_ATTRS:
                raise SandboxExecutionError(
                    f"Disallowed keyword name in sandboxed analysis: {kw_name!r}"
                )
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            for bound_name in node.names:
                if _is_forbidden_identifier(str(bound_name or "")):
                    raise SandboxExecutionError(
                        f"Disallowed identifier in sandboxed analysis: {bound_name!r}"
                    )
        if isinstance(node, ast.ExceptHandler) and node.name:
            if _is_forbidden_identifier(str(node.name)):
                raise SandboxExecutionError(
                    f"Disallowed identifier in sandboxed analysis: {node.name!r}"
                )
        if match_class_cls is not None and isinstance(node, match_class_cls):
            for kwd_attr in getattr(node, "kwd_attrs", ()) or ():
                attr_name = str(kwd_attr or "")
                if _is_forbidden_identifier(attr_name) or attr_name in _FORBIDDEN_ATTRS:
                    raise SandboxExecutionError(
                        f"Disallowed match attribute in sandboxed analysis: {attr_name!r}"
                    )
        if match_as_cls is not None and isinstance(node, match_as_cls) and node.name:
            if _is_forbidden_identifier(str(node.name)):
                raise SandboxExecutionError(
                    f"Disallowed match binding name in sandboxed analysis: {node.name!r}"
                )
        if (
            match_star_cls is not None
            and isinstance(node, match_star_cls)
            and node.name
        ):
            if _is_forbidden_identifier(str(node.name)):
                raise SandboxExecutionError(
                    f"Disallowed match star binding name in sandboxed analysis: {node.name!r}"
                )
        if (
            match_mapping_cls is not None
            and isinstance(node, match_mapping_cls)
            and node.rest
        ):
            if _is_forbidden_identifier(str(node.rest)):
                raise SandboxExecutionError(
                    f"Disallowed match mapping rest name in sandboxed analysis: {node.rest!r}"
                )


def execute_generated_analysis(
    code: str,
    inputs: dict[str, Any],
    *,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Execute generated code under strict AST and subprocess isolation.

    Allowed contract:
    - code may define a function named `run(inputs)` (plus pure helper functions)
    - no imports or dunder/frame introspection are allowed
    - executes in an isolated child process with a strict wall-clock timeout
    """
    source = str(code or "")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise SandboxExecutionError(
            f"Syntax error in generated analysis: {exc}"
        ) from exc
    _validate_sandbox_ast(tree)

    try:
        encoded_payload = json.dumps({"code": source, "inputs": dict(inputs)})
    except (TypeError, ValueError) as exc:
        raise SandboxExecutionError(
            f"Sandbox inputs must be JSON-serializable: {exc}"
        ) from exc

    effective_timeout = max(0.5, float(timeout_s))
    payload_bytes = encoded_payload.encode("utf-8")
    if len(payload_bytes) > _MAX_SANDBOX_INPUT_BYTES:
        raise SandboxExecutionError(
            f"Sandbox payload exceeds maximum size ({_MAX_SANDBOX_INPUT_BYTES} bytes)."
        )
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stdout_overflow = False
    stderr_overflow = False

    def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def _drain_stream(
        stream: Any,
        buf: bytearray,
        cap: int,
        proc: subprocess.Popen[bytes],
        *,
        is_stdout: bool,
    ) -> None:
        nonlocal stdout_overflow, stderr_overflow
        total = 0
        try:
            while True:
                chunk = stream.read(_STREAM_READ_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                remaining = cap - len(buf)
                if remaining > 0:
                    buf.extend(chunk[:remaining])
                if total > cap:
                    if is_stdout:
                        stdout_overflow = True
                        _terminate_proc(proc)
                        break
                    stderr_overflow = True
                    if total > cap * 2:
                        _terminate_proc(proc)
                        break
        except (OSError, ValueError):
            pass

    def _write_stdin(stream: Any) -> None:
        try:
            stream.write(payload_bytes)
            stream.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    with tempfile.TemporaryDirectory(prefix="annolid_sandbox_") as tmp_dir:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-c",
                _CHILD_RUNNER,
                str(int(effective_timeout + 1)),
                str(int(_MAX_SANDBOX_STDOUT_BYTES)),
                str(int(_MAX_SANDBOX_MEM_BYTES)),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=tmp_dir,
            env={"PYTHONHASHSEED": "0"},
        )
        assert proc.stdin is not None
        assert proc.stdout is not None
        assert proc.stderr is not None

        writer_thread = threading.Thread(
            target=_write_stdin, args=(proc.stdin,), daemon=True
        )
        stdout_thread = threading.Thread(
            target=_drain_stream,
            args=(proc.stdout, stdout_buf, _MAX_SANDBOX_STDOUT_BYTES, proc),
            kwargs={"is_stdout": True},
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=_drain_stream,
            args=(proc.stderr, stderr_buf, _MAX_SANDBOX_STDERR_BYTES, proc),
            kwargs={"is_stdout": False},
            daemon=True,
        )
        writer_thread.start()
        stdout_thread.start()
        stderr_thread.start()

        try:
            try:
                returncode = proc.wait(timeout=effective_timeout)
            except subprocess.TimeoutExpired as exc:
                _terminate_proc(proc)
                raise SandboxExecutionError(
                    f"Sandboxed analysis timed out after {float(timeout_s):.1f}s."
                ) from exc
        finally:
            _terminate_proc(proc)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    stream.close()
                except OSError:
                    pass
            writer_thread.join(timeout=1.0)
            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)

    if stdout_overflow or len(stdout_buf) > _MAX_SANDBOX_STDOUT_BYTES:
        raise SandboxExecutionError("Sandboxed analysis output exceeded size limit.")

    stdout_text = stdout_buf.decode("utf-8", errors="replace")
    stderr_text = stderr_buf.decode("utf-8", errors="replace")
    if stderr_overflow:
        stderr_text += "\n... (stderr truncated)"

    if returncode != 0:
        err_msg = (stderr_text or stdout_text or "").strip()
        if "Generated analysis must define run(inputs)." in err_msg:
            raise SandboxExecutionError("Generated analysis must define run(inputs).")
        if "Sandboxed analysis output exceeded size limit." in err_msg:
            raise SandboxExecutionError(
                "Sandboxed analysis output exceeded size limit."
            )
        raise SandboxExecutionError(
            f"Sandboxed analysis failed (exit {returncode}): {err_msg[-500:]}"
        )

    stdout_text = stdout_text or "{}"
    try:
        parsed = json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        raise SandboxExecutionError(
            f"Sandboxed analysis returned invalid JSON output: {exc}"
        ) from exc
    if isinstance(parsed, dict):
        return parsed
    return {"result": parsed}


__all__ = ["SandboxExecutionError", "execute_generated_analysis"]
