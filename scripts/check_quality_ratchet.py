#!/usr/bin/env python3
"""Preventive repository quality and architecture ratchet for Annolid.

Runs using Python's standard library only so it can execute in fast lint jobs
and pre-commit hooks without installing optional runtime dependencies.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Iterable, List, Sequence

VENDORED_PREFIXES: tuple[str, ...] = (
    "annolid/detector/countgd/",
    "annolid/detector/yolov5/",
    "annolid/segmentation/SAM/",
    "annolid/segmentation/cutie_vos/",
    "annolid/segmentation/yolact/",
    "annolid/segmentation/MEDIAR/",
    "annolid/depth/video_depth_anything/",
    "annolid/tracker/cowtracker/cowtracker/thirdparty/",
    "annolid/gui/assets/pdfjs/",
)

FORBIDDEN_GUI_EAGER_TOP_LEVEL: tuple[str, ...] = (
    "pandas",
    "matplotlib",
    "torch",
    "torchvision",
    "ultralytics",
    "scipy",
    "sklearn",
    "skimage",
    "h5py",
    "onnxruntime",
    "annolid.core.agent",
)

_QT_CHECKED_CMP_RE = re.compile(r"==\s*Qt\.(CheckState\.)?Checked\b")

FORBIDDEN_INFRA_IMPORTS: tuple[str, ...] = (
    "annolid.gui",
    "qtpy",
    "PySide6",
    "PyQt5",
    "PyQt6",
)

FORBIDDEN_DOMAIN_IMPORTS: tuple[str, ...] = (
    "qtpy",
    "PySide6",
    "PyQt5",
    "PyQt6",
    "annolid.gui",
    "annolid.services",
    "annolid.interfaces",
    "torch",
    "ultralytics",
    "cv2",
    "pandas",
    "matplotlib",
)


@dataclass
class RatchetViolation:
    rule: str
    path: str
    line: int
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _is_vendored(rel_posix: str) -> bool:
    return any(rel_posix.startswith(prefix) for prefix in VENDORED_PREFIXES)


def _iter_top_level_imports(tree: ast.Module) -> Iterable[tuple[int, str]]:
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.lineno, node.module


def _iter_all_imports(tree: ast.AST) -> Iterable[tuple[int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.lineno, node.module


def _matches_module(mod: str, forbidden: Sequence[str]) -> str | None:
    for prefix in forbidden:
        if mod == prefix or mod.startswith(f"{prefix}."):
            return prefix
    return None


def _is_sys_modules_annolid_get(node: ast.Call) -> bool:
    if not (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "modules"
        and isinstance(node.func.value.value, ast.Name)
        and node.func.value.value.id == "sys"
    ):
        return False
    if not node.args:
        return False
    first = node.args[0]
    return (
        isinstance(first, ast.Constant)
        and isinstance(first.value, str)
        and first.value.startswith("annolid.")
    )


_TEXT_MODE_CHARS = frozenset("waxrt+")
_TEXT_READ_MODES = frozenset({"r", "rt", "tr", "r+", "+r", "rt+", "r+t"})
_REQUESTS_HTTP_METHODS = frozenset(
    {"get", "post", "put", "delete", "head", "patch", "request"}
)
_SAFE_YAML_LOADERS = frozenset({"SafeLoader", "CSafeLoader", "BaseLoader"})
_IO_AND_SECURITY_CALL_NAMES = (
    frozenset(
        {
            "open",
            "write_text",
            "read_text",
            "load",
            "loads",
            "system",
            "extractall",
            "mktemp",
            "urlopen",
        }
    )
    | _REQUESTS_HTTP_METHODS
)
_WATCHED_CALL_NAMES = _IO_AND_SECURITY_CALL_NAMES | frozenset(
    {
        "QThread",
        "get",
        "set_grad_enabled",
        "run",
        "eval",
        "exec",
    }
)


def _is_text_write_mode_literal(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    if not (1 <= len(value) <= 3):
        return None
    if not set(value).issubset(_TEXT_MODE_CHARS):
        return None
    if any(ch in value for ch in ("w", "a", "x")) and "b" not in value:
        return value
    return None


def _is_text_read_mode_literal(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    if value in _TEXT_READ_MODES:
        return value
    return None


def _extract_open_mode(
    node: ast.Call,
) -> tuple[bool, bool, ast.AST | None]:
    """Return ``(is_open_call, is_builtin_or_io, mode_node)`` for open/Path.open calls."""
    fn = node.func
    is_builtin_open = isinstance(fn, ast.Name) and fn.id == "open"
    is_io_open = (
        isinstance(fn, ast.Attribute)
        and fn.attr == "open"
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "io"
    )
    is_path_open = (
        isinstance(fn, ast.Attribute)
        and fn.attr == "open"
        and not is_io_open
        and not any(kw.arg in {"name", "file"} for kw in node.keywords)
    )
    if not (is_builtin_open or is_io_open or is_path_open):
        return False, False, None

    mode_node: ast.AST | None = None
    if is_builtin_open or is_io_open:
        mode_node = node.args[1] if len(node.args) >= 2 else None
        for kw in node.keywords:
            if kw.arg == "mode":
                mode_node = kw.value
        return True, True, mode_node

    # Path.open(mode='r', ...) passes mode as args[0] or keyword mode= with
    # zero positional args; multi-arg calls like zf.open(member, 'w') or
    # zarr.open(path, mode='w') pass a path/member as args[0] and are excluded.
    if len(node.args) == 1:
        mode_node = node.args[0]
    elif len(node.args) == 0:
        for kw in node.keywords:
            if kw.arg == "mode":
                mode_node = kw.value
    return True, False, mode_node


def _is_text_write_open_missing_encoding(node: ast.Call) -> str | None:
    if any(kw.arg == "encoding" for kw in node.keywords):
        return None
    is_open, _is_builtin_or_io, mode_node = _extract_open_mode(node)
    if not is_open or not isinstance(mode_node, ast.Constant):
        return None
    return _is_text_write_mode_literal(mode_node.value)


def _is_text_read_open_missing_encoding(node: ast.Call) -> str | None:
    if any(kw.arg == "encoding" for kw in node.keywords):
        return None
    is_open, is_builtin_or_io, mode_node = _extract_open_mode(node)
    if not is_open:
        return None
    if mode_node is None:
        # Builtin open(path) defaults to text mode 'r'; zero-arg obj.open()
        # (e.g. QDialog.open()) is not a file read and is excluded.
        return "r" if is_builtin_or_io else None
    if not isinstance(mode_node, ast.Constant):
        return None
    return _is_text_read_mode_literal(mode_node.value)


def _yaml_loader_is_safe(node: ast.Call) -> bool:
    loader_expr: ast.AST | None = node.args[1] if len(node.args) >= 2 else None
    for kw in node.keywords:
        if kw.arg == "Loader":
            loader_expr = kw.value
    if isinstance(loader_expr, ast.Name):
        return loader_expr.id in _SAFE_YAML_LOADERS
    if isinstance(loader_expr, ast.Attribute):
        return loader_expr.attr in _SAFE_YAML_LOADERS
    return False


def _check_io_and_security_call(node: ast.Call, rel: str) -> List[RatchetViolation]:
    violations: List[RatchetViolation] = []
    fn = node.func
    kw_names = {kw.arg for kw in node.keywords}

    missing_write_mode = _is_text_write_open_missing_encoding(node)
    if missing_write_mode is not None:
        violations.append(
            RatchetViolation(
                rule="text_write_missing_encoding",
                path=rel,
                line=node.lineno,
                message=(
                    f"Pass encoding='utf-8' to text-mode open(..., {missing_write_mode!r}) "
                    "to avoid locale-dependent encoding corruption."
                ),
            )
        )
    elif (
        isinstance(fn, ast.Attribute)
        and fn.attr == "write_text"
        and "encoding" not in kw_names
    ):
        violations.append(
            RatchetViolation(
                rule="text_write_missing_encoding",
                path=rel,
                line=node.lineno,
                message=(
                    "Pass encoding='utf-8' to Path.write_text() "
                    "to avoid locale-dependent encoding corruption."
                ),
            )
        )

    missing_read_mode = _is_text_read_open_missing_encoding(node)
    if missing_read_mode is not None:
        violations.append(
            RatchetViolation(
                rule="text_read_missing_encoding",
                path=rel,
                line=node.lineno,
                message=(
                    f"Pass encoding='utf-8' to text-mode open(..., {missing_read_mode!r}) "
                    "to avoid locale-dependent decoding failures."
                ),
            )
        )
    elif (
        isinstance(fn, ast.Attribute)
        and fn.attr == "read_text"
        and "encoding" not in kw_names
    ):
        violations.append(
            RatchetViolation(
                rule="text_read_missing_encoding",
                path=rel,
                line=node.lineno,
                message=(
                    "Pass encoding='utf-8' to Path.read_text() "
                    "to avoid locale-dependent decoding failures."
                ),
            )
        )

    if (
        isinstance(fn, ast.Attribute)
        and fn.attr == "load"
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "yaml"
        and not _yaml_loader_is_safe(node)
    ):
        violations.append(
            RatchetViolation(
                rule="unsafe_yaml_load",
                path=rel,
                line=node.lineno,
                message="Use yaml.safe_load() (or Loader=yaml.SafeLoader) instead of unsafe yaml.load().",
            )
        )

    if (
        isinstance(fn, ast.Attribute)
        and fn.attr == "system"
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "os"
    ):
        violations.append(
            RatchetViolation(
                rule="unsafe_os_system",
                path=rel,
                line=node.lineno,
                message="Avoid os.system(); use subprocess.run([...], timeout=...) with an explicit argument list.",
            )
        )

    for kw in node.keywords:
        if (
            kw.arg == "shell"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
        ):
            violations.append(
                RatchetViolation(
                    rule="subprocess_shell_true",
                    path=rel,
                    line=node.lineno,
                    message="Avoid shell=True; pass an explicit argv list with timeout=.",
                )
            )
            break

    if isinstance(fn, ast.Attribute) and fn.attr == "extractall":
        violations.append(
            RatchetViolation(
                rule="unsafe_extractall",
                path=rel,
                line=node.lineno,
                message="Avoid archive .extractall(); validate each member against path traversal before writing.",
            )
        )

    if (
        isinstance(fn, ast.Attribute)
        and fn.attr == "mktemp"
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "tempfile"
    ):
        violations.append(
            RatchetViolation(
                rule="unsafe_mktemp",
                path=rel,
                line=node.lineno,
                message="Avoid tempfile.mktemp() (TOCTOU race); use NamedTemporaryFile or TemporaryDirectory.",
            )
        )

    if (
        isinstance(fn, ast.Attribute)
        and fn.attr in {"load", "loads"}
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "pickle"
    ):
        violations.append(
            RatchetViolation(
                rule="unsafe_pickle_load",
                path=rel,
                line=node.lineno,
                message="Avoid pickle.load()/pickle.loads(); use JSON/NDJSON or safe_torch_load().",
            )
        )

    fn_attr = (
        fn.attr
        if isinstance(fn, ast.Attribute)
        else (fn.id if isinstance(fn, ast.Name) else "")
    )
    if fn_attr == "urlopen" and "timeout" not in kw_names and len(node.args) < 3:
        violations.append(
            RatchetViolation(
                rule="network_missing_timeout",
                path=rel,
                line=node.lineno,
                message="Pass an explicit timeout= argument to urlopen().",
            )
        )
    elif (
        isinstance(fn, ast.Attribute)
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "requests"
        and fn.attr in _REQUESTS_HTTP_METHODS
        and "timeout" not in kw_names
    ):
        violations.append(
            RatchetViolation(
                rule="network_missing_timeout",
                path=rel,
                line=node.lineno,
                message=f"Pass an explicit timeout= argument to requests.{fn.attr}().",
            )
        )

    return violations


def _is_broad_silent_except_handler(node: ast.ExceptHandler) -> bool:
    """Return True for broad ``except Exception/BaseException: pass`` (or ``...``)."""
    if node.type is None:
        return False
    is_broad = (
        isinstance(node.type, ast.Name)
        and node.type.id in {"Exception", "BaseException"}
    ) or (
        isinstance(node.type, ast.Tuple)
        and any(
            isinstance(elt, ast.Name) and elt.id in {"Exception", "BaseException"}
            for elt in node.type.elts
        )
    )
    if not is_broad or len(node.body) != 1:
        return False
    stmt = node.body[0]
    return isinstance(stmt, ast.Pass) or (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def _is_premature_worker_delete_later(node: ast.Call, rel: str) -> bool:
    """Return True for non-QThread ``worker.finished*.connect(worker.deleteLater)``."""
    if rel == "annolid/gui/controllers/inference_controller.py":
        return False
    func = node.func
    if not (
        isinstance(func, ast.Attribute)
        and func.attr == "connect"
        and isinstance(func.value, ast.Attribute)
        and func.value.attr.startswith("finished")
        and len(node.args) >= 1
        and isinstance(node.args[0], ast.Attribute)
        and node.args[0].attr == "deleteLater"
    ):
        return False
    sig_obj = ast.unparse(func.value.value)
    del_obj = ast.unparse(node.args[0].value)
    return sig_obj == del_obj and "thread" not in sig_obj.lower()


def _check_file(
    py_path: Path,
    *,
    repo_root: Path,
    max_function_loc: int,
    max_module_loc: int = 2500,
) -> List[RatchetViolation]:
    rel = py_path.relative_to(repo_root).as_posix()
    violations: List[RatchetViolation] = []
    source = py_path.read_text(encoding="utf-8")
    source_lines = source.splitlines()
    if max_module_loc > 0 and len(source_lines) > max_module_loc:
        violations.append(
            RatchetViolation(
                rule="module_too_long",
                path=rel,
                line=1,
                message=(
                    f"Module has {len(source_lines)} LOC "
                    f"(must be <= {max_module_loc} LOC)."
                ),
            )
        )
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        violations.append(
            RatchetViolation(
                rule="syntax_error",
                path=rel,
                line=int(exc.lineno or 1),
                message=f"SyntaxError: {exc.msg}",
            )
        )
        return violations

    # 1. Architecture & lean-install import boundaries.
    is_gui = rel.startswith("annolid/gui/")
    is_engine = rel.startswith("annolid/engine/")
    is_infra = rel.startswith("annolid/infrastructure/")
    is_domain = rel.startswith("annolid/domain/")
    check_all_imports = is_gui or is_engine or is_infra or is_domain

    if is_gui:
        for lineno, mod in _iter_top_level_imports(tree):
            hit = _matches_module(mod, FORBIDDEN_GUI_EAGER_TOP_LEVEL)
            if hit is not None:
                violations.append(
                    RatchetViolation(
                        rule="gui_forbidden_eager_import",
                        path=rel,
                        line=lineno,
                        message=f"Forbidden eager top-level import {mod!r} in annolid/gui/.",
                    )
                )
        if "Checked" in source:
            for lineno, line in enumerate(source_lines, 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if _QT_CHECKED_CMP_RE.search(stripped):
                    violations.append(
                        RatchetViolation(
                            rule="pyside6_checked_comparison",
                            path=rel,
                            line=lineno,
                            message=(
                                "Avoid '== Qt.Checked' in PySide6; use "
                                "checkbox.isChecked() instead."
                            ),
                        )
                    )

    has_shell_token = "shell" in source
    has_delete_later = "deleteLater" in source
    is_safe_torch_loader = rel == "annolid/utils/safe_torch_load.py"

    # 2. Single-pass AST structural, layer-import, concurrency, and safety ratchets.
    for node in ast.walk(tree):
        node_type = type(node)
        if check_all_imports and (
            node_type is ast.Import or node_type is ast.ImportFrom
        ):
            if node_type is ast.Import:
                mods = [alias.name for alias in node.names]
            elif node.module:
                mods = [node.module]
            else:
                mods = []
            for mod in mods:
                if is_gui and _matches_module(mod, ("annolid.interfaces",)) is not None:
                    violations.append(
                        RatchetViolation(
                            rule="gui_imports_interfaces",
                            path=rel,
                            line=node.lineno,
                            message=f"Concrete GUI module must not import {mod!r}.",
                        )
                    )
                if (
                    is_engine
                    and _matches_module(mod, ("annolid.interfaces",)) is not None
                ):
                    violations.append(
                        RatchetViolation(
                            rule="engine_imports_interfaces",
                            path=rel,
                            line=node.lineno,
                            message=f"Concrete engine/CLI module must not import {mod!r}.",
                        )
                    )
                if (
                    is_infra
                    and _matches_module(mod, FORBIDDEN_INFRA_IMPORTS) is not None
                ):
                    violations.append(
                        RatchetViolation(
                            rule="infrastructure_imports_gui",
                            path=rel,
                            line=node.lineno,
                            message=f"Infrastructure module must not import GUI/Qt module {mod!r}.",
                        )
                    )
                if (
                    is_domain
                    and _matches_module(mod, FORBIDDEN_DOMAIN_IMPORTS) is not None
                ):
                    violations.append(
                        RatchetViolation(
                            rule="domain_layer_violation",
                            path=rel,
                            line=node.lineno,
                            message=f"Domain module must stay framework-agnostic (imported {mod!r}).",
                        )
                    )
        elif node_type is ast.FunctionDef or node_type is ast.AsyncFunctionDef:
            end_lineno = node.end_lineno or node.lineno
            span = end_lineno - node.lineno + 1
            if span >= max_function_loc:
                violations.append(
                    RatchetViolation(
                        rule="function_too_long",
                        path=rel,
                        line=node.lineno,
                        message=(
                            f"Function {node.name!r} is {span} LOC "
                            f"(must be < {max_function_loc} LOC)."
                        ),
                    )
                )
            defaults = node.args.defaults
            kw_defaults = node.args.kw_defaults
            if defaults or kw_defaults:
                for default_node in defaults:
                    if isinstance(default_node, (ast.List, ast.Dict, ast.Set)):
                        violations.append(
                            RatchetViolation(
                                rule="mutable_default_arg",
                                path=rel,
                                line=default_node.lineno,
                                message=(
                                    f"Function {node.name!r} uses a mutable default argument; "
                                    "use None and initialize inside the function."
                                ),
                            )
                        )
                for default_node in kw_defaults:
                    if default_node is not None and isinstance(
                        default_node, (ast.List, ast.Dict, ast.Set)
                    ):
                        violations.append(
                            RatchetViolation(
                                rule="mutable_default_arg",
                                path=rel,
                                line=default_node.lineno,
                                message=(
                                    f"Function {node.name!r} uses a mutable default argument; "
                                    "use None and initialize inside the function."
                                ),
                            )
                        )
        elif node_type is ast.ExceptHandler:
            if node.type is None:
                violations.append(
                    RatchetViolation(
                        rule="bare_except",
                        path=rel,
                        line=node.lineno,
                        message="Bare 'except:' clause is disallowed.",
                    )
                )
            elif _is_broad_silent_except_handler(node):
                violations.append(
                    RatchetViolation(
                        rule="broad_silent_except_pass",
                        path=rel,
                        line=node.lineno,
                        message=(
                            "Broad silent 'except Exception: pass' is disallowed; "
                            "narrow the exception or log at debug level."
                        ),
                    )
                )
        elif node_type is ast.Call:
            fn = node.func
            fn_type = type(fn)
            if fn_type is ast.Attribute:
                fn_name = fn.attr
            elif fn_type is ast.Name:
                fn_name = fn.id
            else:
                fn_name = ""

            if (
                has_delete_later
                and fn_name == "connect"
                and _is_premature_worker_delete_later(node, rel)
            ):
                violations.append(
                    RatchetViolation(
                        rule="premature_worker_delete_later",
                        path=rel,
                        line=node.lineno,
                        message=(
                            "Avoid connecting worker.finished directly to worker.deleteLater; "
                            "retire workers via annolid.gui.qt_threads after thread.finished."
                        ),
                    )
                )

            if fn_name not in _WATCHED_CALL_NAMES:
                if has_shell_token and node.keywords:
                    for kw in node.keywords:
                        if (
                            kw.arg == "shell"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                        ):
                            violations.append(
                                RatchetViolation(
                                    rule="subprocess_shell_true",
                                    path=rel,
                                    line=node.lineno,
                                    message="Avoid shell=True; pass an explicit argv list with timeout=.",
                                )
                            )
                            break
                continue

            if fn_name == "QThread" and (node.args or node.keywords):
                violations.append(
                    RatchetViolation(
                        rule="parented_qthread",
                        path=rel,
                        line=node.lineno,
                        message=(
                            "QThread() must be constructed without a parent; "
                            "manage teardown via annolid.gui.qt_threads."
                        ),
                    )
                )
            if fn_name == "get" and _is_sys_modules_annolid_get(node):
                violations.append(
                    RatchetViolation(
                        rule="sys_modules_backpatch",
                        path=rel,
                        line=node.lineno,
                        message=(
                            "Avoid sys.modules.get('annolid.*') runtime back-patching; "
                            "pass collaborators explicitly."
                        ),
                    )
                )
            if (
                fn_name == "load"
                and not is_safe_torch_loader
                and fn_type is ast.Attribute
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "torch"
            ):
                violations.append(
                    RatchetViolation(
                        rule="raw_torch_load",
                        path=rel,
                        line=node.lineno,
                        message=(
                            "Use annolid.utils.safe_torch_load.safe_torch_load() "
                            "instead of direct PyTorch checkpoint loading."
                        ),
                    )
                )
            if (
                fn_name == "set_grad_enabled"
                and fn_type is ast.Attribute
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "torch"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value is False
            ):
                violations.append(
                    RatchetViolation(
                        rule="global_grad_disabled",
                        path=rel,
                        line=node.lineno,
                        message=(
                            "Never call global torch.set_grad_enabled(False); "
                            "use 'with torch.inference_mode():'."
                        ),
                    )
                )
            if (
                fn_name == "run"
                and fn_type is ast.Attribute
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "subprocess"
                and not any(kw.arg == "timeout" for kw in node.keywords)
            ):
                violations.append(
                    RatchetViolation(
                        rule="subprocess_missing_timeout",
                        path=rel,
                        line=node.lineno,
                        message=(
                            "Pass an explicit timeout= argument to subprocess.run() "
                            "so external commands cannot hang indefinitely."
                        ),
                    )
                )
            if fn_type is ast.Name and fn_name in {"eval", "exec"}:
                violations.append(
                    RatchetViolation(
                        rule="unsafe_eval_exec",
                        path=rel,
                        line=node.lineno,
                        message=(
                            f"Direct builtin {fn_name}() is disallowed; use ast.literal_eval() "
                            "or the subprocess sandbox."
                        ),
                    )
                )
            if fn_name in _IO_AND_SECURITY_CALL_NAMES or (
                has_shell_token and node.keywords
            ):
                violations.extend(_check_io_and_security_call(node, rel))

    violations.sort(key=lambda v: (v.path, v.line, v.rule))
    return violations


def run_quality_ratchet(
    repo_root: Path,
    *,
    max_function_loc: int = 470,
    max_module_loc: int = 2500,
) -> tuple[int, List[RatchetViolation]]:
    """Scan all non-vendored Python files under ``repo_root / 'annolid'``."""
    pkg_root = repo_root / "annolid"
    if not pkg_root.is_dir():
        return 0, [
            RatchetViolation(
                rule="missing_package_root",
                path=str(pkg_root),
                line=1,
                message=f"Expected package directory {pkg_root} does not exist.",
            )
        ]

    files_checked = 0
    violations: List[RatchetViolation] = []
    for py_path in sorted(pkg_root.rglob("*.py")):
        rel = py_path.relative_to(repo_root).as_posix()
        if _is_vendored(rel):
            continue
        files_checked += 1
        violations.extend(
            _check_file(
                py_path,
                repo_root=repo_root,
                max_function_loc=max_function_loc,
                max_module_loc=max_module_loc,
            )
        )
    return files_checked, violations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Annolid architectural and code-quality ratchets."
    )
    parser.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Repository root containing annolid/.",
    )
    parser.add_argument(
        "--max-function-loc",
        type=int,
        default=470,
        help="Strict upper bound on function/method line span (default: 470).",
    )
    parser.add_argument(
        "--max-module-loc",
        type=int,
        default=2500,
        help="Strict upper bound on non-vendored module line count (default: 2500).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    repo_root = Path(args.root).expanduser().resolve()
    files_checked, violations = run_quality_ratchet(
        repo_root,
        max_function_loc=int(args.max_function_loc),
        max_module_loc=int(args.max_module_loc),
    )

    if args.json:
        print(
            json.dumps(
                {
                    "ok": len(violations) == 0,
                    "files_checked": files_checked,
                    "max_function_loc": int(args.max_function_loc),
                    "max_module_loc": int(args.max_module_loc),
                    "violation_count": len(violations),
                    "violations": [v.to_dict() for v in violations],
                },
                indent=2,
            )
        )
    else:
        if not violations:
            print(
                f"Quality ratchet passed ({files_checked} files checked, "
                f"max_function_loc<{args.max_function_loc}, 0 violations)."
            )
        else:
            print(
                f"Quality ratchet FAILED ({len(violations)} violation(s) across "
                f"{files_checked} files):"
            )
            for item in violations:
                print(f"  - [{item.rule}] {item.path}:{item.line}: {item.message}")

    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
