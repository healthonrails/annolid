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
    "annolid.core.agent",
)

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


def _check_file(
    py_path: Path,
    *,
    repo_root: Path,
    max_function_loc: int,
) -> List[RatchetViolation]:
    rel = py_path.relative_to(repo_root).as_posix()
    violations: List[RatchetViolation] = []
    source = py_path.read_text(encoding="utf-8")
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
    if rel.startswith("annolid/gui/"):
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
        for lineno, mod in _iter_all_imports(tree):
            if _matches_module(mod, ("annolid.interfaces",)) is not None:
                violations.append(
                    RatchetViolation(
                        rule="gui_imports_interfaces",
                        path=rel,
                        line=lineno,
                        message=f"Concrete GUI module must not import {mod!r}.",
                    )
                )

    if rel.startswith("annolid/engine/"):
        for lineno, mod in _iter_all_imports(tree):
            if _matches_module(mod, ("annolid.interfaces",)) is not None:
                violations.append(
                    RatchetViolation(
                        rule="engine_imports_interfaces",
                        path=rel,
                        line=lineno,
                        message=f"Concrete engine/CLI module must not import {mod!r}.",
                    )
                )

    if rel.startswith("annolid/infrastructure/"):
        for lineno, mod in _iter_all_imports(tree):
            hit = _matches_module(mod, FORBIDDEN_INFRA_IMPORTS)
            if hit is not None:
                violations.append(
                    RatchetViolation(
                        rule="infrastructure_imports_gui",
                        path=rel,
                        line=lineno,
                        message=f"Infrastructure module must not import GUI/Qt module {mod!r}.",
                    )
                )

    if rel.startswith("annolid/domain/"):
        for lineno, mod in _iter_all_imports(tree):
            hit = _matches_module(mod, FORBIDDEN_DOMAIN_IMPORTS)
            if hit is not None:
                violations.append(
                    RatchetViolation(
                        rule="domain_layer_violation",
                        path=rel,
                        line=lineno,
                        message=f"Domain module must stay framework-agnostic (imported {mod!r}).",
                    )
                )

    # 2. AST structural, concurrency, and safety ratchets.
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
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
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            violations.append(
                RatchetViolation(
                    rule="bare_except",
                    path=rel,
                    line=node.lineno,
                    message="Bare 'except:' clause is disallowed.",
                )
            )
        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else (fn.id if isinstance(fn, ast.Name) else "")
            )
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
            if _is_sys_modules_annolid_get(node):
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
                rel != "annolid/utils/safe_torch_load.py"
                and isinstance(fn, ast.Attribute)
                and fn.attr == "load"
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
                isinstance(fn, ast.Attribute)
                and fn.attr == "set_grad_enabled"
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
                isinstance(fn, ast.Attribute)
                and fn.attr == "run"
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

    return violations


def run_quality_ratchet(
    repo_root: Path,
    *,
    max_function_loc: int = 500,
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
        default=500,
        help="Strict upper bound on function/method line span (default: 500).",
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
    )

    if args.json:
        print(
            json.dumps(
                {
                    "ok": len(violations) == 0,
                    "files_checked": files_checked,
                    "max_function_loc": int(args.max_function_loc),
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
