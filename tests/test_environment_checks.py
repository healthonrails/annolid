"""Regression tests for Annolid runtime and CI environment checks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest
import yaml

from annolid.engine.cli import main as cli_main
from annolid.infrastructure.environment_check import (
    check_cli_entrypoints,
    check_core_imports,
    check_external_tools,
    check_gui_smoke,
    check_lean_boundary,
    check_pip_consistency,
    check_python_version,
    format_environment_report,
    run_runtime_environment_checks,
)
from scripts.check_environment import (
    check_conda_environment_manifests,
    check_config_manifests,
    check_docker_manifests,
    check_pyproject_metadata,
    check_python_min_syntax,
    check_requirements_txt_sync,
    check_toolchain_sync,
    run_repo_environment_checks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_check_python_version_enforces_minimum_310() -> None:
    ok_item = check_python_version(version_info=(3, 10, 0))
    assert ok_item.status == "pass"

    fail_item = check_python_version(version_info=(3, 9, 18))
    assert fail_item.status == "fail"
    assert ">=3.10" in fail_item.summary


def test_check_core_imports_reports_missing_modules() -> None:
    pass_item = check_core_imports(check_gui=True, importer=lambda _name: object())
    assert pass_item.status == "pass"
    assert "core/GUI" in pass_item.summary

    def _failing_qt_importer(name: str):
        if name in {"qtpy", "PySide6.QtWidgets"}:
            raise ModuleNotFoundError(f"No module named '{name}'")
        return object()

    headless_item = check_core_imports(check_gui=False, importer=_failing_qt_importer)
    assert headless_item.status == "pass"
    assert "core/GUI" not in headless_item.summary
    assert "core module(s)" in headless_item.summary

    fail_item = check_core_imports(check_gui=True, importer=_failing_qt_importer)
    assert fail_item.status == "fail"
    assert "qtpy" in fail_item.details["failures"]
    assert "PySide6.QtWidgets" in fail_item.details["failures"]


def test_check_lean_boundary_detects_leaked_optional_packages_and_import_errors() -> (
    None
):
    clean = check_lean_boundary(
        find_spec=lambda _name: None,
        importer=lambda _name: object(),
    )
    assert clean.status == "pass"

    leaked = check_lean_boundary(
        find_spec=lambda name: object()
        if name in {"torch", "PySide6.QtWebEngineWidgets"}
        else None,
        importer=lambda _name: object(),
    )
    assert leaked.status == "fail"
    assert set(leaked.details["unexpected_optional_modules"]) == {
        "torch",
        "PySide6.QtWebEngineWidgets",
    }

    broken_entrypoint = check_lean_boundary(
        find_spec=lambda _name: None,
        importer=lambda name: (_ for _ in ()).throw(ImportError("boom"))
        if name == "annolid.colab.service"
        else object(),
    )
    assert broken_entrypoint.status == "fail"
    assert "annolid.colab.service" in broken_entrypoint.details["entrypoint_failures"]


def test_check_pip_consistency_prefers_uv_and_reports_failures() -> None:
    seen_cmds: list[list[str]] = []

    def _fake_ok(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd,
            returncode=0,
            stdout="All checked packages are compatible.\n",
            stderr="",
        )

    ok_item = check_pip_consistency(runner=_fake_ok, uv_binary="/usr/local/bin/uv")
    assert ok_item.status == "pass"
    assert seen_cmds[0][:4] == ["/usr/local/bin/uv", "pip", "check", "--python"]

    def _fake_fail(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            returncode=1,
            stdout="pkg-a 1.0 requires pkg-b>=2.0, which is not installed.\n",
            stderr="",
        )

    fail_item = check_pip_consistency(runner=_fake_fail, uv_binary="/usr/local/bin/uv")
    assert fail_item.status == "fail"
    assert "pkg-b>=2.0" in fail_item.details["output"]


def test_check_cli_entrypoints_and_gui_smoke_use_isolated_offscreen_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.version import __version__ as expected_version

    monkeypatch.setattr(
        "annolid.infrastructure.environment_check._find_console_script",
        lambda name: f"/fake/venv/bin/{name}",
    )

    observed_envs: list[dict[str, str]] = []

    def _fake_runner(cmd, **kwargs):
        env = kwargs.get("env") or {}
        observed_envs.append(dict(env))
        if "--version" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"{expected_version}\n", stderr=""
            )
        if "status" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"environment": {}, "capabilities": []}),
                stderr="",
            )
        if "list-models" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps([{"name": "yolo"}]),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    cli_item = check_cli_entrypoints(runner=_fake_runner)
    assert cli_item.status == "pass", cli_item.details
    assert observed_envs
    for env in observed_envs:
        assert env["QT_QPA_PLATFORM"] == "offscreen"
        assert env["ANNOLID_DISABLE_BOT_AUTOSTART"] == "1"
        assert env["HOME"] != os.environ.get("HOME")

    gui_envs: list[dict[str, str]] = []

    def _fake_gui_runner(cmd, **kwargs):
        gui_envs.append(dict(kwargs.get("env") or {}))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    gui_item = check_gui_smoke(runner=_fake_gui_runner, exit_ms=150)
    assert gui_item.status == "pass"
    assert gui_envs[0]["ANNOLID_SMOKE_TEST_EXIT_MS"] == "150"
    assert gui_envs[0]["QT_QPA_PLATFORM"] == "offscreen"


def test_check_external_tools_respects_require_ffmpeg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "annolid.infrastructure.environment_check.shutil.which",
        lambda _name: None,
    )
    monkeypatch.setattr(
        "annolid.infrastructure.docker_runtime.shutil.which",
        lambda _name: None,
    )
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)

    warn_item = check_external_tools(require_ffmpeg=False)
    assert warn_item.status == "warn"
    assert warn_item.details["docker"]["available"] is False

    fail_item = check_external_tools(require_ffmpeg=True)
    assert fail_item.status == "fail"


def test_runtime_check_cli_command_emits_valid_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli_main(["runtime", "check", "--skip-cli-smoke", "--json"])
    captured = capsys.readouterr()
    assert rc == 0, captured.out + captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["mode"] == "runtime"
    names = {item["name"] for item in payload["checks"]}
    assert {
        "python_version",
        "package_metadata",
        "core_imports",
        "external_tools",
    }.issubset(names)

    report = run_runtime_environment_checks(skip_cli_smoke=True)
    rendered = format_environment_report(report)
    assert "Result: PASSED" in rendered


def test_repo_environment_checks_pass_on_repository_root() -> None:
    report = run_repo_environment_checks(REPO_ROOT)
    assert report.ok, format_environment_report(report)
    statuses = {item.name: item.status for item in report.checks}
    assert statuses == {
        "pyproject_metadata": "pass",
        "requirements_txt_sync": "pass",
        "capabilities_sync": "pass",
        "conda_environment_manifests": "pass",
        "config_manifests": "pass",
        "docker_manifests": "pass",
        "toolchain_sync": "pass",
        "python_min_syntax": "pass",
    }


def test_check_docker_manifests_detects_insecure_and_obsolete_patterns(
    tmp_path: Path,
) -> None:
    docker_dir = tmp_path / "docker"
    docker_dir.mkdir()
    (docker_dir / "Dockerfile").write_text(
        textwrap.dedent(
            """
            FROM pytorch/pytorch:2.4.1-cuda11.8-cudnn9-devel
            LABEL maintainer "test"
            RUN apt-get install -y python3-pyqt5
            RUN echo '%sudo ALL=(ALL) NOPASSWD:ALL' >> /etc/sudoers
            RUN git clone https://github.com/healthonrails/annolid.git
            RUN pip install numpy==1.24.4
            RUN rm -rf /home/u/.local/lib/python3.11/site-packages/cv2/qt/plugins/*
            ENV LANG en-US
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / ".dockerignore").write_text(".git\n", encoding="utf-8")
    (docker_dir / "compose.yaml").write_text(
        "version: '3'\nservices: {}\n", encoding="utf-8"
    )
    (docker_dir / "entrypoint.sh").write_text("exec annolid\n", encoding="utf-8")

    result = check_docker_manifests(tmp_path)
    assert result.status == "fail"
    joined = "\n".join(result.details["issues"])
    assert "NOPASSWD:ALL" in joined
    assert "PyQt5" in joined
    assert "numpy==1.24.4" in joined
    assert "PyTorch <2.5" in joined
    assert "annolid.git" in joined
    assert "LABEL maintainer" in joined
    assert "ENV KEY VALUE" in joined
    assert "Python 3.11" in joined
    assert "non-root USER" in joined
    assert ".venv" in joined
    assert ".env" in joined
    assert "**/*.pt" in joined
    assert "**/*.pth" in joined
    assert "**/*.onnx" in joined
    assert "shebang" in joined
    assert "obsolete top-level 'version'" in joined


def test_repo_environment_checks_detect_manifest_drift(tmp_path: Path) -> None:
    (tmp_path / "annolid").mkdir()
    (tmp_path / "annolid" / "version.py").write_text(
        '__version__ = "9.9.9"\n', encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        textwrap.dedent(
            """
            [project]
            name = "annolid"
            version = "1.7.2"
            requires-python = ">=3.10"
            dependencies = ["numpy>=1.24", "torch>=2.5.0"]

            [project.optional-dependencies]
            gui = ["PySide6-Essentials>=6.7.0"]
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    meta_item = check_pyproject_metadata(tmp_path)
    assert meta_item.status == "fail"
    joined = "\n".join(meta_item.details["issues"])
    assert "annolid/version.py" in joined
    assert "torch" in joined

    (tmp_path / "requirements.txt").write_text("numpy>=1.24\n", encoding="utf-8")
    req_item = check_requirements_txt_sync(tmp_path)
    assert req_item.status == "fail"
    assert req_item.details["missing"]

    (tmp_path / "environment_no_GPU.yml").write_text(
        textwrap.dedent(
            """
            name: annolid-env
            channels:
              - conda-forge
            dependencies:
              - python==3.10
              - cudatoolkit
              - pyqt
              - numpy>=1.18.2
              - pip:
                - pillow>=8.3.1
                - dataclasses>=0.6; python_version < '3.7'
                - e .
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    conda_item = check_conda_environment_manifests(tmp_path)
    assert conda_item.status == "fail"
    conda_issues = "\n".join(conda_item.details["issues"])
    assert "python==3.10" in conda_issues
    assert "cudatoolkit" in conda_issues
    assert "pyqt" in conda_issues
    assert "numpy>=1.18.2" in conda_issues
    assert "pillow>=8.3.1" in conda_issues
    assert "dataclasses" in conda_issues
    assert "malformed editable" in conda_issues


def test_conda_manifests_validate_repo_files_and_detect_regressions(
    tmp_path: Path,
) -> None:
    expected_manifests = {
        "environment.yml": ("annolid-env", "-e .[gui]"),
        "environment_no_GPU.yml": ("annolid-env", "-e .[gui,onnx,scientific]"),
        "environment_gpu.yml": ("annolid-gpu", "-e .[gui,ml,tracking,cutie,training]"),
        "environment_dev.yml": ("annolid-dev", "-e .[gui,test]"),
    }
    actual_names = sorted(p.name for p in REPO_ROOT.glob("environment*.yml"))
    assert actual_names == sorted(expected_manifests)
    assert not (REPO_ROOT / "environment_3.9.16_Ubuntu.yml").exists()

    for filename, (expected_name, expected_editable) in expected_manifests.items():
        data = yaml.safe_load((REPO_ROOT / filename).read_text(encoding="utf-8"))
        assert data["name"] == expected_name
        assert data["channels"] == ["conda-forge", "nodefaults"]
        pip_entries = [
            item
            for dep in data["dependencies"]
            if isinstance(dep, dict) and "pip" in dep
            for item in dep["pip"]
        ]
        assert expected_editable in pip_entries

    (tmp_path / "pyproject.toml").write_text(
        textwrap.dedent(
            """
            [project]
            name = "annolid"
            version = "1.7.2"
            requires-python = ">=3.10"
            dependencies = ["numpy>=1.24"]

            [project.optional-dependencies]
            gui = ["PySide6-Essentials>=6.7.0"]
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "environment_3.9.16_Ubuntu.yml").write_text(
        textwrap.dedent(
            """
            name: annolid
            channels:
              - conda-forge
              - pytorch
              - defaults
            dependencies:
              - python=3.9
              - pyside6
              - opencv
              - bash
              - pytorch::pytorch
              - pip:
                - -e ".[gui]"
                - -e .[does_not_exist]
                - -r missing_reqs.txt
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    bad = check_conda_environment_manifests(tmp_path)
    assert bad.status == "fail"
    joined = "\n".join(bad.details["issues"])
    assert "obsolete Python <3.10 version embedded in filename" in joined
    assert "retired 'pytorch' Conda channel" in joined
    assert "avoid Anaconda 'defaults' channel" in joined
    assert "channels should include 'nodefaults'" in joined
    assert "unsupported legacy Python pin" in joined
    assert "PySide6-Essentials" in joined
    assert "opencv-contrib-python" in joined
    assert "breaks Windows solves" in joined
    assert "retired 'pytorch::'" in joined
    assert "avoid shell quotes" in joined
    assert "undefined extra [does_not_exist]" in joined
    assert "referenced requirements file does not exist: 'missing_reqs.txt'" in joined


def test_check_toolchain_sync_detects_ruff_drift_and_missing_manifest(
    tmp_path: Path,
) -> None:
    (tmp_path / ".pre-commit-config.yaml").write_text(
        "repos:\n  - repo: https://github.com/astral-sh/ruff-pre-commit\n    rev: v0.14.14\n",
        encoding="utf-8",
    )
    ci_dir = tmp_path / ".github" / "workflows"
    ci_dir.mkdir(parents=True)
    (ci_dir / "CI.yml").write_text(
        "steps:\n  - run: pip install ruff==0.14.13\n",
        encoding="utf-8",
    )
    (tmp_path / "environment_dev.yml").write_text(
        "dependencies:\n  - pip:\n    - ruff==0.14.14\n",
        encoding="utf-8",
    )
    (tmp_path / "MANIFEST.in").write_text("include LICENSE\n", encoding="utf-8")

    drift = check_toolchain_sync(tmp_path)
    assert drift.status == "fail"
    joined = "\n".join(drift.details["issues"])
    assert "Mismatched ruff version pins" in joined
    assert "MANIFEST.in should include environment.yml" in joined

    (ci_dir / "CI.yml").write_text(
        "steps:\n  - run: pip install ruff==0.14.14\n",
        encoding="utf-8",
    )
    (tmp_path / "MANIFEST.in").write_text(
        "include LICENSE\ninclude environment.yml\n", encoding="utf-8"
    )
    missing_env = check_toolchain_sync(tmp_path)
    assert missing_env.status == "fail"
    assert any("missing" in issue for issue in missing_env.details["issues"])

    (tmp_path / "environment.yml").write_text("name: annolid-env\n", encoding="utf-8")
    ok = check_toolchain_sync(tmp_path)
    assert ok.status == "pass"
    assert "ruff==0.14.14" in ok.summary


def test_check_config_manifests_detects_invalid_templates_and_local_paths(
    tmp_path: Path,
) -> None:
    cfg_dir = tmp_path / "annolid" / "configs"
    runs_dir = cfg_dir / "runs"
    runs_dir.mkdir(parents=True)
    (cfg_dir / "default_config.yaml").write_text(
        textwrap.dedent(
            """
            validate_label: bad
            shape_color: bogus
            labels: [a, a]
            ai:
              default: ""
            shortcuts:
              open_prev: [A, Ctrl+Shift+A]
              toggle_auto_save: Ctrl+Shift+A
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (runs_dir / "broken.yaml").write_text(
        "train:\n  data: /Users/alice/secret/data.yaml\n",
        encoding="utf-8",
    )
    (cfg_dir / "bad.json").write_text("{not valid json", encoding="utf-8")

    result = check_config_manifests(tmp_path)
    assert result.status == "fail"
    joined = "\n".join(result.details["issues"])
    assert "unexpected validate_label" in joined
    assert "unexpected shape_color" in joined
    assert "labels must be null or a unique list" in joined
    assert "missing non-empty ai.default" in joined
    assert "conflicts with shortcuts.toggle_auto_save" in joined
    assert "machine-local absolute user path" in joined
    assert "missing 'model' key" in joined
    assert "bad.json: invalid syntax" in joined


def test_python_min_syntax_flags_py311_only_constructs_and_allows_guarded_imports(
    tmp_path: Path,
) -> None:
    pkg_dir = tmp_path / "annolid"
    pkg_dir.mkdir()
    (pkg_dir / "guarded_ok.py").write_text(
        textwrap.dedent(
            """
            try:
                import tomllib
            except ImportError:
                import tomli as tomllib
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    assert check_python_min_syntax(tmp_path).status == "pass"

    (pkg_dir / "bad_unguarded.py").write_text("import tomllib\n", encoding="utf-8")
    (pkg_dir / "bad_syntax.py").write_text("type Alias = list[int]\n", encoding="utf-8")

    result = check_python_min_syntax(tmp_path)
    assert result.status == "fail"
    joined = "\n".join(result.details["issues"])
    assert "bad_unguarded.py" in joined
    assert "bad_syntax.py" in joined


def test_check_environment_repo_mode_runs_in_minimal_lint_environment() -> None:
    """scripts/check_environment.py --mode repo must not require GUI/ML deps."""
    probe = textwrap.dedent(
        f"""
        import importlib.abc
        import sys
        from pathlib import Path

        BLOCKED = {{
            "numpy", "cv2", "qtpy", "PySide6", "PyQt6", "PyQt5",
            "torch", "torchvision", "pandas", "matplotlib", "scipy",
        }}

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked: {{fullname}}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        sys.path.insert(0, {str(REPO_ROOT)!r})

        from scripts.check_environment import main
        rc = main(["--mode", "repo"])
        assert rc == 0, f"check_environment --mode repo failed with {{rc}}"
        print("MINIMAL_LINT_ENV_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "MINIMAL_LINT_ENV_OK" in proc.stdout
