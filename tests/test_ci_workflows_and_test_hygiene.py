from __future__ import annotations

import configparser
import os
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
ACTIONS_DIR = REPO_ROOT / ".github" / "actions"


def _workflow_files() -> list[Path]:
    return sorted(WORKFLOWS_DIR.glob("*.yml")) + sorted(WORKFLOWS_DIR.glob("*.yaml"))


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Expected YAML mapping in {path}"
    return data


def test_all_github_workflows_and_actions_are_valid_yaml_with_security_and_timeouts() -> (
    None
):
    workflows = _workflow_files()
    assert len(workflows) >= 7

    for path in workflows:
        text = path.read_text(encoding="utf-8")
        data = _load_yaml(path)

        # Least-privilege permissions and concurrency guards on every workflow.
        assert "permissions" in data, f"{path.name} missing top-level permissions"
        assert "concurrency" in data, f"{path.name} missing concurrency control"

        jobs = data.get("jobs") or {}
        assert jobs, f"{path.name} has no jobs"
        for job_id, job in jobs.items():
            assert isinstance(job, dict)
            timeout = job.get("timeout-minutes")
            assert isinstance(timeout, int) and 1 <= timeout <= 120, (
                f"{path.name}:{job_id} must define a bounded timeout-minutes"
            )
            for step in job.get("steps") or []:
                run_cmd = str(step.get("run") or "")
                if not run_cmd:
                    continue
                if "apt-get install" in run_cmd:
                    assert "--no-install-recommends" in run_cmd, (
                        f"{path.name}:{job_id} apt-get install should pass --no-install-recommends"
                    )
                # Avoid leaking secret tokens in clone URLs written into .git/config.
                assert "x-access-token:${{ secrets." not in run_cmd, (
                    f"{path.name}:{job_id} embeds secret token directly in clone URL"
                )
                # Guard against unsafe expression interpolation of untrusted PR/dispatch inputs in shell.
                assert not re.search(
                    r"\$\{\{\s*(github\.event\.pull_request\.|github\.event\.before|inputs\.)",
                    run_cmd,
                ), (
                    f"{path.name}:{job_id} interpolates untrusted GitHub expression directly in run: "
                    "pass it through env: instead"
                )

        # Avoid slow legacy `pip install uv` boilerplate when composite action exists.
        assert "python -m pip install uv" not in text, (
            f"{path.name} should use ./.github/actions/setup-uv-venv instead of pip install uv"
        )


def test_shared_setup_uv_venv_composite_action_contract() -> None:
    action_path = ACTIONS_DIR / "setup-uv-venv" / "action.yml"
    assert action_path.is_file()
    data = _load_yaml(action_path)
    assert data["runs"]["using"] == "composite"
    steps = data["runs"]["steps"]
    uses_list = [str(step.get("uses") or "") for step in steps]
    assert any(u.startswith("actions/setup-python@") for u in uses_list)
    assert any(u.startswith("astral-sh/setup-uv@") for u in uses_list)
    assert "python-version" in (data.get("inputs") or {})
    assert "cache-dependency-glob" in (data.get("inputs") or {})
    venv_runs = "\n".join(str(step.get("run") or "") for step in steps)
    assert 'uv venv --python "${PYTHON_VERSION}" "${VENV_PATH}"' in venv_runs


def test_ci_workflow_runs_parallel_lint_environment_build_and_docs_jobs() -> None:
    data = _load_yaml(WORKFLOWS_DIR / "CI.yml")
    triggers = data.get(True) or data.get("on") or {}
    assert "workflow_dispatch" in triggers

    jobs = data["jobs"]
    # Keep `build` job ID intact for branch-protection compatibility while
    # splitting fast `lint`, `environment`, and `docs` checks into parallel jobs.
    assert {"lint", "environment", "build", "docs"}.issubset(jobs.keys())
    assert "needs" not in jobs["lint"]
    assert "needs" not in jobs["environment"]
    assert "needs" not in jobs["build"]
    assert "needs" not in jobs["docs"]

    lint_runs = "\n".join(str(s.get("run") or "") for s in jobs["lint"]["steps"])
    assert "ruff check --config pyproject.toml annolid tests scripts" in lint_runs
    assert (
        "ruff format --check --config pyproject.toml annolid tests scripts" in lint_runs
    )
    assert "uv lock --check" in lint_runs
    assert "bash -n" in lint_runs
    assert "python scripts/check_environment.py --mode repo" in lint_runs

    env_job = jobs["environment"]
    matrix_entries = env_job["strategy"]["matrix"]["include"]
    matrix_oses = {entry["os"] for entry in matrix_entries}
    matrix_pythons = {str(entry["python-version"]) for entry in matrix_entries}
    assert {"ubuntu-latest", "macos-latest", "windows-latest"}.issubset(matrix_oses)
    assert {"3.10", "3.11", "3.12", "3.13", "3.14"}.issubset(matrix_pythons)
    assert any(bool(entry.get("check-packaging")) for entry in matrix_entries)

    env_runs = "\n".join(str(s.get("run") or "") for s in env_job["steps"])
    assert 'uv pip install ".[gui]"' in env_runs
    assert "python scripts/check_environment.py" in env_runs
    assert "--expect-lean" in env_runs
    assert "--strict-pip-check" in env_runs
    assert "--gui-smoke" in env_runs
    assert "python -m build --no-isolation" in env_runs
    assert "scripts/check_distribution_artifacts.py" in env_runs
    assert "python -m twine check" in env_runs

    build_steps = jobs["build"]["steps"]
    build_setup = next(
        s for s in build_steps if s.get("uses") == "./.github/actions/setup-uv-venv"
    )
    assert str((build_setup.get("with") or {}).get("python-version")) == "3.14"
    base_test_step = next(
        s for s in build_steps if s.get("name") == "Test with pytest (base)"
    )
    assert (base_test_step.get("env") or {}).get("COVERAGE_CORE") == "sysmon"

    build_runs = "\n".join(str(s.get("run") or "") for s in build_steps)
    assert "pytest -o log_cli=false --durations=25" in build_runs
    assert "pytest-xdist" in build_runs
    assert "-n auto --dist loadfile" in build_runs
    assert "uv pip check" in build_runs
    assert 'uv pip install ".[sam3]"' in build_runs
    # Duplicate smoke rerun removed since those tests already run in base pytest.
    assert "tests/test_agent_skill_precedence.py" not in build_runs


def test_docs_quality_avoids_duplicate_feature_branch_runs() -> None:
    data = _load_yaml(WORKFLOWS_DIR / "docs-quality.yml")
    triggers = data.get(True) or data.get("on") or {}
    assert triggers["push"]["branches"] == ["main"]
    assert triggers["pull_request"]["branches"] == ["main"]


def test_site_sync_workflow_uses_single_job_and_conditional_python_setup() -> None:
    data = _load_yaml(WORKFLOWS_DIR / "healthonrails-site-sync.yml")
    jobs = data["jobs"]
    assert list(jobs.keys()) == ["deploy-site"]
    steps = jobs["deploy-site"]["steps"]
    setup_steps = [
        s for s in steps if s.get("uses") == "./.github/actions/setup-uv-venv"
    ]
    assert len(setup_steps) >= 1
    assert "needs_python == 'true'" in str(setup_steps[0].get("if") or "")


def test_pytest_ini_and_conftest_fixtures_contract(qapp, isolated_home: Path) -> None:
    parser = configparser.ConfigParser()
    parser.read(REPO_ROOT / "pytest.ini", encoding="utf-8")
    section = parser["pytest"]
    addopts = section["addopts"]
    assert "--strict-markers" in addopts
    assert "--strict-config" in addopts
    assert section["log_cli"].strip().lower() == "false"
    assert "sam3:" in section["markers"]
    assert "docs:" in section["markers"]

    assert qapp is not None
    assert isolated_home.is_dir()
    assert Path.home() == isolated_home
    assert os.environ["HOME"] == str(isolated_home)


def test_optional_dependency_tests_guard_collection_with_importorskip() -> None:
    guarded_files = [
        ("tests/test_sam3_prompt_transaction_contract.py", "iopath"),
        ("tests/test_label_image_overlay.py", "tifffile"),
        ("tests/test_large_image_backend.py", "tifffile"),
        ("tests/test_large_image_viewer_switch.py", "tifffile"),
        ("tests/test_viewer_layer_models.py", "tifffile"),
        ("tests/test_mask_rcnn.py", "torchvision"),
    ]
    for rel_path, module_name in guarded_files:
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert f'importorskip("{module_name}' in text, (
            f"{rel_path} should guard optional dependency '{module_name}' with pytest.importorskip"
        )


def test_default_python_314_alignment_across_workflows_docker_and_conda() -> None:
    action_data = _load_yaml(ACTIONS_DIR / "setup-uv-venv" / "action.yml")
    assert str(action_data["inputs"]["python-version"]["default"]) == "3.14"

    for wf_name in (
        "annolid-publish.yml",
        "book-pages.yml",
        "docs-pages.yml",
        "docs-quality.yml",
        "healthonrails-site-sync.yml",
    ):
        wf_text = (WORKFLOWS_DIR / wf_name).read_text(encoding="utf-8")
        assert "3.14" in wf_text, f"{wf_name} should use Python 3.14"

    release_data = _load_yaml(WORKFLOWS_DIR / "release.yml")
    release_matrix = release_data["jobs"]["publish-binaries"]["strategy"]["matrix"][
        "include"
    ]
    assert all(str(e["python-version"]) == "3.14" for e in release_matrix)

    # FlyBody optional workflow pins 3.13 for dm-control/labmaze prebuilt wheel support.
    sim_data = _load_yaml(WORKFLOWS_DIR / "simulation-optional.yml")
    sim_setup = next(
        s
        for s in sim_data["jobs"]["flybody-runtime"]["steps"]
        if s.get("uses") == "./.github/actions/setup-uv-venv"
    )
    assert str((sim_setup.get("with") or {}).get("python-version")) == "3.13"

    dockerfile_text = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG PYTHON_VERSION=3.14" in dockerfile_text

    for env_name in (
        "environment.yml",
        "environment_dev.yml",
        "environment_gpu.yml",
        "environment_no_GPU.yml",
    ):
        env_text = (REPO_ROOT / env_name).read_text(encoding="utf-8")
        assert "python>=3.10,<3.15" in env_text, (
            f"{env_name} should allow Python 3.14 via python>=3.10,<3.15"
        )


def test_conftest_env_isolation_restores_leaked_runtime_vars() -> None:
    import importlib

    conftest_mod = importlib.import_module("tests.conftest")
    probe_keys = (
        "ANNOLID_AUTO_UPDATE_ENABLED",
        "ANNOLID_RUNS_ROOT",
        "SAM3_CKPT_PATH",
        "OPENAI_API_KEY",
    )
    prev_snapshot = {k: os.environ.get(k) for k in probe_keys}
    for k in probe_keys:
        os.environ.pop(k, None)
    try:
        gen = conftest_mod._restore_runtime_settings_env.__wrapped__()
        next(gen)
        os.environ["ANNOLID_AUTO_UPDATE_ENABLED"] = "0"
        os.environ["ANNOLID_RUNS_ROOT"] = "/tmp/leaked_runs"
        os.environ["SAM3_CKPT_PATH"] = "/tmp/leaked_sam3.pt"
        os.environ["OPENAI_API_KEY"] = "sk-leaked-test"
        list(gen)
        for k in probe_keys:
            assert k not in os.environ, f"{k} leaked past _restore_runtime_settings_env"
    finally:
        for k, v in prev_snapshot.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
