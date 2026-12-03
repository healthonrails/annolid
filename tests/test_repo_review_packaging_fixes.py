"""Focused regression tests for packaging, domain/inference exports, spec, installers, lint, and test isolation."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import types
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Domain, datasets, video_clips & lazy inference/interfaces exports
# ---------------------------------------------------------------------------


def test_domain_and_datasets_star_imports_and_video_clips_stay_lean_safe() -> None:
    """`from annolid.domain import *` and `annolid.datasets.video_clips` must work
    without moviepy, hydra, torch, or pandas, and without import-time logging side effects."""
    probe = textwrap.dedent(
        f"""
        import importlib
        import importlib.abc
        import logging
        import sys

        BLOCKED = {{
            "moviepy",
            "hydra",
            "torch",
            "torchvision",
            "pandas",
            "onnxruntime",
        }}

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked optional dep: {{fullname}}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        sys.path.insert(0, {str(REPO_ROOT)!r})

        root_handlers_before = list(logging.getLogger().handlers)

        ns_domain = {{}}
        exec("from annolid.domain import *", ns_domain)
        assert "Config" in ns_domain
        assert "FilePaths" in ns_domain
        assert "ProcessingConfig" in ns_domain
        assert "VideoFrameDataset" not in ns_domain

        ns_datasets = {{}}
        exec("from annolid.domain.datasets import *", ns_datasets)
        assert ns_datasets["Config"] is ns_domain["Config"]

        # Python 3.11+ dataclass mutable defaults must be isolated per instance.
        c1 = ns_datasets["Config"]()
        c2 = ns_datasets["Config"]()
        assert c1.file_paths is not c2.file_paths
        assert c1.processing is not c2.processing

        vc = importlib.import_module("annolid.datasets.video_clips")
        assert vc.Config is ns_datasets["Config"]
        assert list(logging.getLogger().handlers) == root_handlers_before

        # Inference package must not eagerly import onnxruntime.
        inf = importlib.import_module("annolid.inference")
        assert inf.__all__ == ["ONNXBaseModel"]
        assert "onnxruntime" not in sys.modules

        # Interfaces namespace must expose memory.
        ifaces = importlib.import_module("annolid.interfaces")
        assert "memory" in ifaces.__all__
        assert ifaces.memory is importlib.import_module("annolid.interfaces.memory")

        print("LEAN_EXPORTS_OK")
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
    assert "LEAN_EXPORTS_OK" in proc.stdout


def test_inference_predict_imports_without_onnxruntime_and_video_frame_dataset_lazy() -> (
    None
):
    probe = textwrap.dedent(
        f"""
        import importlib
        import importlib.abc
        import sys

        real_meta_path = list(sys.meta_path)

        class HideOrtFinder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname == "onnxruntime" or fullname.startswith("onnxruntime."):
                    return None
                for finder in real_meta_path:
                    if hasattr(finder, "find_spec"):
                        spec = finder.find_spec(fullname, path, target)
                        if spec is not None:
                            return spec
                return None

        sys.meta_path[:] = [HideOrtFinder()]
        sys.path.insert(0, {str(REPO_ROOT)!r})

        import annolid.inference
        assert "onnxruntime" not in sys.modules
        import annolid.inference.predict
        assert hasattr(annolid.inference.predict, "Segmentor")
        assert "onnxruntime" not in sys.modules

        # Accessing ONNXBaseModel lazily attempts to import onnxruntime and fails cleanly.
        try:
            _ = annolid.inference.ONNXBaseModel
        except ModuleNotFoundError as exc:
            assert exc.name == "onnxruntime"
        else:
            raise AssertionError("Expected ModuleNotFoundError for onnxruntime")

        # Backward-compat lazy VideoFrameDataset still resolves via __getattr__.
        from annolid.domain import VideoFrameDataset as DomainVFD
        from annolid.domain.datasets import VideoFrameDataset as DatasetsVFD
        assert DomainVFD is DatasetsVFD
        print("INFERENCE_PREDICT_NO_ORT_OK")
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
    assert "INFERENCE_PREDICT_NO_ORT_OK" in proc.stdout


def test_video_clips_find_gaps_overlap_suffix_and_grouped_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    from annolid.datasets import video_clips as vc

    # Overlapping intervals: A=[10, 30], B=[15, 20], C=[26, 32] -> must NOT emit [20, 26].
    df = pd.DataFrame(
        [
            {"Recording time": 10.0, "Behavior": "A", "Event": "state start"},
            {"Recording time": 15.0, "Behavior": "B", "Event": "state start"},
            {"Recording time": 20.0, "Behavior": "B", "Event": "state stop"},
            {"Recording time": 26.0, "Behavior": "C", "Event": "state start"},
            {"Recording time": 30.0, "Behavior": "A", "Event": "state stop"},
            {"Recording time": 32.0, "Behavior": "C", "Event": "state stop"},
        ]
    )
    gaps = vc.find_gaps(df, video_duration=40.0, gap_duration=5.0)
    assert gaps == [(0.0, 10.0), (32.0, 40.0)]

    # process_dataset must replace only the file suffix, not ".csv" inside a directory name.
    base_dir = tmp_path / "exp.csv_batch"
    sub_dir = base_dir / "session.csv_dir"
    sub_dir.mkdir(parents=True)
    csv_file = sub_dir / "clip01.csv"
    mpg_file = sub_dir / "clip01.mpg"
    csv_file.write_text("Recording time,Behavior,Event\n", encoding="utf-8")
    mpg_file.write_bytes(b"fake-mpg")

    seen_pairs: list[tuple[str, str]] = []

    def _fake_process_video_file(csv_p: str, vid_p: str, *, config=None):
        seen_pairs.append((csv_p, vid_p))
        return [
            vc.create_annotation_entry(
                "groom",
                str(tmp_path / "clip01_groom_1.00-2.00.mp4"),
                source_video="clip01",
            )
        ]

    monkeypatch.setattr(vc, "process_video_file", _fake_process_video_file)
    cfg = vc.Config(
        file_paths=vc.FilePaths(
            base_folder=str(base_dir),
            output_video_folder=str(tmp_path / "out_clips"),
            train_jsonl_path=str(tmp_path / "train_ds.jsonl"),
            test_jsonl_path=str(tmp_path / "test_ds.jsonl"),
        ),
        processing=vc.ProcessingConfig(train_split_ratio=0.8),
    )
    vc.process_dataset(config=cfg)
    assert seen_pairs == [(str(csv_file), str(mpg_file))]

    # Grouped train/test split must keep all clips from a given source video together.
    entries: list[vc.AnnotationEntry] = []
    for vid_idx in range(4):
        vid = f"video_{vid_idx}"
        for beh in ("groom", "rear", "Others"):
            suffix = "other" if beh == "Others" else beh
            for clip_idx in range(3):
                clip_path = (
                    f"clips/{vid}_{suffix}_{clip_idx:.2f}-{clip_idx + 1:.2f}.mp4"
                )
                entries.append(vc.AnnotationEntry("q", beh, [clip_path]))

    train_jsonl = tmp_path / "grouped_train.jsonl"
    test_jsonl = tmp_path / "grouped_test.jsonl"
    vc.stratified_interleaved_split_and_save_annotations(
        entries,
        str(train_jsonl),
        str(test_jsonl),
        train_ratio=0.75,
        seed=42,
    )
    train_rows = [
        json.loads(line)
        for line in train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_rows = [
        json.loads(line)
        for line in test_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(train_rows) + len(test_rows) == len(entries)
    assert train_rows and test_rows
    for row in train_rows + test_rows:
        assert set(row.keys()) == {"query", "response", "videos"}

    train_videos = {
        Path(row["videos"][0]).stem.split("_")[0]
        + "_"
        + Path(row["videos"][0]).stem.split("_")[1]
        for row in train_rows
    }
    test_videos = {
        Path(row["videos"][0]).stem.split("_")[0]
        + "_"
        + Path(row["videos"][0]).stem.split("_")[1]
        for row in test_rows
    }
    assert train_videos.isdisjoint(test_videos)


# ---------------------------------------------------------------------------
# 2. PLE0605 literal __all__ & B033 duplicate set literal guards
# ---------------------------------------------------------------------------


def test_package_all_definitions_are_sorted_literals_and_no_duplicate_tokens() -> None:
    targets = [
        "annolid/domain/__init__.py",
        "annolid/domain/datasets.py",
        "annolid/gui/widgets/__init__.py",
        "annolid/inference/__init__.py",
        "annolid/infrastructure/__init__.py",
        "annolid/interfaces/__init__.py",
        "annolid/interfaces/background/__init__.py",
        "annolid/interfaces/bot/__init__.py",
        "annolid/interfaces/cli/__init__.py",
        "annolid/interfaces/gui/__init__.py",
        "annolid/motion/__init__.py",
        "annolid/services/__init__.py",
        "annolid/services/behavior_agent/__init__.py",
    ]
    for rel in targets:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        all_nodes = [
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
        ]
        assert len(all_nodes) == 1, f"{rel} should define __all__ once"
        all_val = all_nodes[0]
        assert isinstance(all_val, (ast.List, ast.Tuple)), (
            f"{rel}: __all__ must be a literal list/tuple"
        )
        names = [elt.value for elt in all_val.elts if isinstance(elt, ast.Constant)]
        assert len(names) == len(all_val.elts), f"{rel}: non-literal entry in __all__"
        assert names == sorted(set(names)), f"{rel}: __all__ must be sorted and unique"

    # Verify body_part_shapes _SCENE_OR_APPARATUS_TOKENS has no duplicate string literals (B033).
    bps_path = REPO_ROOT / "annolid" / "utils" / "body_part_shapes.py"
    bps_tree = ast.parse(bps_path.read_text(encoding="utf-8"), filename=str(bps_path))
    for node in bps_tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_SCENE_OR_APPARATUS_TOKENS"
            and isinstance(node.value, ast.Call)
            and node.value.args
            and isinstance(node.value.args[0], ast.Set)
        ):
            literals = [
                elt.value
                for elt in node.value.args[0].elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            ]
            assert len(literals) == len(set(literals)), (
                f"Duplicate literals in _SCENE_OR_APPARATUS_TOKENS: {literals}"
            )
            assert "dish" in literals
            break
    else:
        raise AssertionError("_SCENE_OR_APPARATUS_TOKENS definition not found")


# ---------------------------------------------------------------------------
# 3. annolid.configs fixes
# ---------------------------------------------------------------------------


def test_configs_loader_warning_no_side_effect_and_missing_colon_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid import configs
    from annolid.gui.cli import parse_cli

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    labelmerc = tmp_path / ".labelmerc"
    assert not labelmerc.exists()

    # 1. Unexpected keys emit logger.warning (not deprecated logger.warn).
    logged_warnings: list[str] = []
    monkeypatch.setattr(
        configs.logger,
        "warning",
        lambda message, *a, **kw: logged_warnings.append(str(message)),
    )
    cfg = configs.get_config("auto_save: true\nunknown_custom_flag: 123\n")
    assert cfg["auto_save"] is True
    assert any("unknown_custom_flag" in msg for msg in logged_warnings)

    # 2. Explicit config_file_or_yaml must NOT create ~/.labelmerc as a side effect.
    assert not labelmerc.exists()
    explicit_file = tmp_path / "explicit.yaml"
    explicit_file.write_text("auto_save: true\n", encoding="utf-8")
    cfg_explicit = configs.get_config(str(explicit_file))
    assert cfg_explicit["auto_save"] is True
    assert not labelmerc.exists()

    # 3. Nonexistent path strings (even with ": ") must raise FileNotFoundError,
    #    not silently fall through to yaml.safe_load.
    for missing_path in (
        str(tmp_path / "exp: run 1" / "missing.yaml"),
        "exp: run 1/missing.yaml",
        "./exp: run 1/missing.yaml",
        "~/exp: run 1/missing.yaml",
        "C:/exp: run 1/missing.yaml",
    ):
        with pytest.raises(FileNotFoundError):
            configs.get_config(missing_path)
    assert not labelmerc.exists()

    # 4. Default first-run parse_cli([]) still creates and loads ~/.labelmerc cleanly.
    default_cfg, _ns, ver_req = parse_cli([])
    assert ver_req is False
    assert isinstance(default_cfg, dict)
    assert labelmerc.exists()


# ---------------------------------------------------------------------------
# 4. annolid.spec, pyproject.toml & check_distribution_artifacts.py
# ---------------------------------------------------------------------------


def _eval_spec_namespace(spec_path: Path) -> dict[str, object]:
    class _StubObj:
        def __init__(self, *args, **kwargs):
            self.binaries = []
            self.datas = []
            self.pure = []
            self.zipped_data = []
            self.scripts = []
            self.zipfiles = []

    fake_hooks = types.ModuleType("PyInstaller.utils.hooks")
    fake_hooks.copy_metadata = lambda name: [(f"{name}.dist-info", ".")]  # type: ignore[attr-defined]
    fake_utils = types.ModuleType("PyInstaller.utils")
    fake_utils.hooks = fake_hooks  # type: ignore[attr-defined]
    fake_pyi = types.ModuleType("PyInstaller")
    fake_pyi.utils = fake_utils  # type: ignore[attr-defined]

    saved = {
        k: sys.modules.get(k)
        for k in ("PyInstaller", "PyInstaller.utils", "PyInstaller.utils.hooks")
    }
    sys.modules["PyInstaller"] = fake_pyi
    sys.modules["PyInstaller.utils"] = fake_utils
    sys.modules["PyInstaller.utils.hooks"] = fake_hooks
    ns: dict[str, object] = {
        "SPECPATH": str(spec_path.resolve().parent),
        "Analysis": _StubObj,
        "PYZ": _StubObj,
        "EXE": _StubObj,
        "COLLECT": _StubObj,
        "BUNDLE": _StubObj,
    }
    try:
        exec(
            compile(spec_path.read_text(encoding="utf-8"), str(spec_path), "exec"),
            ns,
        )
    finally:
        for k, orig in saved.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig
    return ns


def test_spec_prune_toc_handles_host_cache_paths_ds_store_and_optional_excludes() -> (
    None
):
    import tomllib

    from scripts.check_distribution_artifacts import (
        BUNDLE_FORBIDDEN_RUNTIME_NAMES,
        is_forbidden_member,
    )

    ns = _eval_spec_namespace(REPO_ROOT / "annolid.spec")
    prune_toc = ns["_prune_toc"]
    excluded_modules = set(ns["EXCLUDED_MODULES"])  # type: ignore[arg-type]

    toc = [
        # Host path inside .cache virtualenv MUST be kept!
        (
            "PySide6/QtCore.abi3.so",
            "/home/runner/.cache/uv/venv/lib/python3.11/site-packages/PySide6/QtCore.abi3.so",
            "BINARY",
        ),
        # File whose name contains ".cache" as a substring (not a directory segment) MUST be kept!
        (
            "annolid/configs/my.cache_config.yaml",
            str(REPO_ROOT / "annolid" / "configs" / "my.cache_config.yaml"),
            "DATA",
        ),
        # Actual .cache directory inside repo/bundle MUST be pruned!
        (
            "annolid/.cache/stale.json",
            str(REPO_ROOT / "annolid" / ".cache" / "stale.json"),
            "DATA",
        ),
        # macOS .DS_Store MUST be pruned!
        (
            "annolid/icons/.DS_Store",
            str(REPO_ROOT / "annolid" / "icons" / ".DS_Store"),
            "DATA",
        ),
        # Model artifact MUST be pruned!
        (
            "annolid/models/weights.onnx",
            str(REPO_ROOT / "annolid" / "models" / "weights.onnx"),
            "DATA",
        ),
    ]
    pruned = prune_toc(toc)  # type: ignore[operator]
    kept_dests = [entry[0] for entry in pruned]
    assert kept_dests == [
        "PySide6/QtCore.abi3.so",
        "annolid/configs/my.cache_config.yaml",
    ]

    required_optional_excludes = {
        "fitz",
        "pymupdf",
        "sounddevice",
        "librosa",
        "pocket_tts",
        "ffpyplayer",
        "tifffile",
        "serial",
        "zmq",
        "croniter",
        "websockets",
        "ddgs",
        "omegaconf",
        "hydra",
        "einops",
        "ftfy",
        "qwen_vl_utils",
    }
    assert required_optional_excludes.issubset(excluded_modules)
    assert required_optional_excludes.issubset(BUNDLE_FORBIDDEN_RUNTIME_NAMES)
    for mod_name in ("fitz", "librosa", "zmq", "hydra", "qwen_vl_utils"):
        assert is_forbidden_member(
            f"annolid/_internal/{mod_name}/__init__.py",
            artifact_kind="bundle",
        )

    pyproject_data = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    find_excludes = set(
        pyproject_data["tool"]["setuptools"]["packages"]["find"]["exclude"]
    )
    assert "*openvino_model*" in find_excludes
    assert "*.mlpackage*" in find_excludes


# ---------------------------------------------------------------------------
# 5. capabilities.py & scripts/check_environment.py
# ---------------------------------------------------------------------------


def test_capabilities_bot_parity_python_bounds_uv_strategy_and_unlisted_wheel_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tomllib

    from annolid.infrastructure.capabilities import (
        CAPABILITIES,
        RuntimeDependency,
        _build_smart_install_plan,
        _extract_verified_wheel,
    )

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    bot_extra = set(data["project"]["optional-dependencies"]["bot"])
    bot_cap_specs = {dep.package_spec for dep in CAPABILITIES["bot"].dependencies}
    assert bot_cap_specs == bot_extra

    # Python version upper bounds on remote_video and sleap
    remote_dep = CAPABILITIES["remote_video"].dependencies[0]
    assert remote_dep.max_python_exclusive == (3, 14)
    assert remote_dep.applies_to_current_python((3, 13)) is True
    assert remote_dep.applies_to_current_python((3, 14)) is False

    sleap_dep = CAPABILITIES["sleap"].dependencies[0]
    assert sleap_dep.max_python_exclusive == (3, 15)
    assert sleap_dep.applies_to_current_python((3, 14)) is True
    assert sleap_dep.applies_to_current_python((3, 15)) is False

    # uv pip install with --extra-index-url passes --index-strategy unsafe-best-match,
    # while plain pip does not.
    onnx_deps = (RuntimeDependency("onnxruntime", "onnxruntime>=1.23.2"),)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        "annolid.infrastructure.capabilities.detect_accelerator_summary",
        lambda: {
            "platform": "linux",
            "arch": "x86_64",
            "has_nvidia_gpu": True,
            "has_cuda12": True,
        },
    )
    monkeypatch.setattr(
        "annolid.infrastructure.capabilities._find_uv_binary",
        lambda: "/usr/bin/uv",
    )
    _, uv_steps = _build_smart_install_plan(onnx_deps)
    uv_cmd = uv_steps[0][0]
    assert "--extra-index-url" in uv_cmd
    idx = uv_cmd.index("--index-strategy")
    assert uv_cmd[idx + 1] == "unsafe-best-match"

    monkeypatch.setattr(
        "annolid.infrastructure.capabilities._find_uv_binary",
        lambda: None,
    )
    _, pip_steps = _build_smart_install_plan(onnx_deps)
    assert "--index-strategy" not in pip_steps[0][0]

    # _extract_verified_wheel rejects unlisted files not in PEP 427 RECORD.
    whl_path = tmp_path / "sneaky_pkg-1.0.0-py3-none-any.whl"
    dist_info = "sneaky_pkg-1.0.0.dist-info"
    legit_bytes = b"OK = True\n"
    meta_bytes = b"Metadata-Version: 2.1\nName: sneaky-pkg\nVersion: 1.0.0\n\n"
    wheel_bytes = b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"

    def _rec_line(path: str, content: bytes) -> str:
        b64 = (
            base64.urlsafe_b64encode(hashlib.sha256(content).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        return f"{path},sha256={b64},{len(content)}"

    record_text = (
        "\n".join(
            [
                _rec_line("sneaky_pkg/__init__.py", legit_bytes),
                _rec_line(f"{dist_info}/METADATA", meta_bytes),
                _rec_line(f"{dist_info}/WHEEL", wheel_bytes),
                f"{dist_info}/RECORD,,",
            ]
        )
        + "\n"
    ).encode("utf-8")

    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr("sneaky_pkg/__init__.py", legit_bytes)
        zf.writestr(f"{dist_info}/METADATA", meta_bytes)
        zf.writestr(f"{dist_info}/WHEEL", wheel_bytes)
        zf.writestr(f"{dist_info}/RECORD", record_text)
        zf.writestr("sneaky_pkg/unlisted_backdoor.py", b"PWNED = True\n")

    site_dir = tmp_path / "site"
    with pytest.raises(RuntimeError, match="Unlisted archive member not in RECORD"):
        _extract_verified_wheel(whl_path, site_dir)
    assert not (site_dir / "sneaky_pkg" / "unlisted_backdoor.py").exists()


def test_check_environment_bidirectional_capabilities_and_py311_orelse(
    tmp_path: Path,
) -> None:
    from scripts.check_environment import (
        check_capabilities_sync,
        check_python_min_syntax,
    )

    # Bidirectional check: extra in pyproject with a non-base package absent from CAPABILITIES fails.
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    mutated = pyproject_text.replace(
        'pdf = [\n    # Optional PDF document rendering and page import backend.\n    "pymupdf",\n]',
        'pdf = [\n    "pymupdf",\n    "mystery-extra-pkg>=1.0.0",\n]',
    )
    assert "mystery-extra-pkg" in mutated
    (tmp_path / "pyproject.toml").write_text(mutated, encoding="utf-8")
    cap_res = check_capabilities_sync(tmp_path)
    assert cap_res.status == "fail"
    assert any("mystery-extra-pkg" in issue for issue in cap_res.details["issues"])

    # _find_unguarded_py311_imports must flag unguarded else/elif branches!
    pkg = tmp_path / "annolid"
    pkg.mkdir()
    (pkg / "bad_else.py").write_text(
        textwrap.dedent(
            """
            import sys
            if sys.version_info >= (3, 11):
                import tomllib
            else:
                from datetime import UTC
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (pkg / "bad_typecheck_else.py").write_text(
        textwrap.dedent(
            """
            from typing import TYPE_CHECKING
            if TYPE_CHECKING:
                from typing import Self
            else:
                from typing import Self
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (pkg / "good_lt_else.py").write_text(
        textwrap.dedent(
            """
            import sys
            if sys.version_info < (3, 11):
                import tomli as tomllib
            else:
                import tomllib
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    syn_res = check_python_min_syntax(tmp_path)
    assert syn_res.status == "fail"
    joined = "\n".join(syn_res.details["issues"])
    assert "bad_else.py" in joined
    assert "bad_typecheck_else.py" in joined
    assert "good_lt_else.py" not in joined


# ---------------------------------------------------------------------------
# 6. install.sh & scripts/release.sh fixes
# ---------------------------------------------------------------------------


def test_install_sh_and_release_sh_contracts(tmp_path: Path) -> None:
    install_txt = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
    release_txt = (REPO_ROOT / "scripts" / "release.sh").read_text(encoding="utf-8")

    # install.sh contracts
    assert 'PIP_CMD=("$UV_CMD" pip)' in install_txt
    assert "PIP_CMD=(pip)" in install_txt
    assert '"${PIP_CMD[@]}"' in install_txt
    assert "$PIP_CMD " not in install_txt
    assert "--index-strategy unsafe-best-match" in install_txt
    assert (
        'elif [[ "$HAS_NVIDIA_GPU" == true && "$HAS_CUDA12" == true && "$NO_GPU" == false ]]; then'
        in install_txt
    )
    assert "ONNX_GPU_FALLBACK=true" in install_txt
    assert 'if [[ "$ONNX_GPU_FALLBACK" == true ]]; then' in install_txt
    assert "from annolid.version import __version__" in install_txt

    # Functional bash test: array PIP_CMD handles spaces in UV_CMD path cleanly.
    spaced_dir = tmp_path / "dir with spaces"
    spaced_dir.mkdir()
    fake_uv = spaced_dir / "uv"
    fake_uv.write_text('#!/usr/bin/env bash\necho "UV_ARGS:$*"\n', encoding="utf-8")
    fake_uv.chmod(0o755)
    proc = subprocess.run(
        [
            "/bin/bash",
            "-c",
            f'UV_CMD="{fake_uv}"; PIP_CMD=("$UV_CMD" pip); "${{PIP_CMD[@]}}" install --index-strategy unsafe-best-match onnxruntime-gpu',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (
        "UV_ARGS:pip install --index-strategy unsafe-best-match onnxruntime-gpu"
        in proc.stdout
    )

    # scripts/release.sh contracts
    assert "git rev-parse --show-toplevel" in release_txt
    assert 'if [[ "$NEXT" == "$CURRENT" ]]; then' in release_txt
    ruff_check_idx = release_txt.index("ruff check")
    ruff_fmt_idx = release_txt.index("ruff format --check")
    pytest_idx = release_txt.index("python -m pytest")
    sed_bump_idx = release_txt.index("sed -i.bak")
    assert ruff_check_idx < sed_bump_idx
    assert ruff_fmt_idx < sed_bump_idx
    assert pytest_idx < sed_bump_idx
