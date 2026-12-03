from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess
import sys
import types

import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Shared annolid/core/media/ffmpeg.py + seek_proxy.py + utils/videos.py
# ---------------------------------------------------------------------------


def test_shared_ffmpeg_binary_resolution_and_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.media.ffmpeg as ffmpeg_mod
    import annolid.core.media.seek_proxy as seek_proxy_mod
    import annolid.utils.videos as videos_mod

    env_bin = tmp_path / "custom_ffmpeg"
    env_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    imageio_bin = tmp_path / "imageio_ffmpeg_bin"
    imageio_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    # 1. Explicit FFMPEG_BINARY file path wins over system ffmpeg.
    monkeypatch.setenv("FFMPEG_BINARY", str(env_bin))
    monkeypatch.setattr(
        ffmpeg_mod.shutil,
        "which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )
    assert ffmpeg_mod.resolve_ffmpeg_binary() == str(env_bin)
    assert seek_proxy_mod.resolve_seek_proxy_ffmpeg_binary() == str(env_bin)
    assert videos_mod._resolve_ffmpeg_binary() == str(env_bin)

    # 1b. Explicit FFMPEG_BINARY command name resolves via shutil.which.
    monkeypatch.setenv("FFMPEG_BINARY", "ffmpeg-custom")
    monkeypatch.setattr(
        ffmpeg_mod.shutil,
        "which",
        lambda name: (
            "/opt/bin/ffmpeg-custom"
            if name == "ffmpeg-custom"
            else ("/usr/bin/ffmpeg" if name == "ffmpeg" else None)
        ),
    )
    assert ffmpeg_mod.resolve_ffmpeg_binary() == "/opt/bin/ffmpeg-custom"

    # 2. Sentinel values ("ffmpeg-imageio", "auto-detect", "unset") fall through to system PATH.
    for sentinel in ("ffmpeg-imageio", "auto-detect", "unset"):
        monkeypatch.setenv("FFMPEG_BINARY", sentinel)
        monkeypatch.setattr(
            ffmpeg_mod.shutil,
            "which",
            lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
        )
        assert ffmpeg_mod.resolve_ffmpeg_binary() == "/usr/bin/ffmpeg"
        assert seek_proxy_mod.resolve_seek_proxy_ffmpeg_binary() == "/usr/bin/ffmpeg"
        assert videos_mod._resolve_ffmpeg_binary() == "/usr/bin/ffmpeg"

    # 3. Falls back to imageio_ffmpeg when system ffmpeg is missing.
    monkeypatch.delenv("FFMPEG_BINARY", raising=False)
    monkeypatch.setattr(ffmpeg_mod.shutil, "which", lambda _name: None)
    fake_imageio = types.SimpleNamespace(get_ffmpeg_exe=lambda: str(imageio_bin))
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake_imageio)
    assert ffmpeg_mod.resolve_ffmpeg_binary() == str(imageio_bin)
    assert seek_proxy_mod.resolve_seek_proxy_ffmpeg_binary() == str(imageio_bin)
    assert videos_mod._resolve_ffmpeg_binary() == str(imageio_bin)
    assert ffmpeg_mod.resolve_ffmpeg_binary(allow_imageio_fallback=False) is None

    # 4. When nothing is available, resolve_ffmpeg_binary returns None and utils.videos returns "ffmpeg".
    monkeypatch.setitem(
        sys.modules,
        "imageio_ffmpeg",
        types.SimpleNamespace(get_ffmpeg_exe=lambda: str(tmp_path / "missing")),
    )
    assert ffmpeg_mod.resolve_ffmpeg_binary() is None
    assert seek_proxy_mod.resolve_seek_proxy_ffmpeg_binary() is None
    assert videos_mod._resolve_ffmpeg_binary() == "ffmpeg"


def test_terminate_process_safely_escalates_on_timeout_and_handles_errors() -> None:
    from annolid.core.media.ffmpeg import terminate_process_safely
    import annolid.core.media.seek_proxy as seek_proxy_mod

    events: list[str] = []

    class _StubbornProc:
        def terminate(self) -> None:
            events.append("terminate")

        def wait(self, timeout=None) -> int:
            events.append(f"wait:{timeout}")
            if events.count("kill") == 0:
                raise subprocess.TimeoutExpired(cmd=["ffmpeg"], timeout=timeout or 1.0)
            return -9

        def kill(self) -> None:
            events.append("kill")

    terminate_process_safely(_StubbornProc(), timeout=0.5)
    assert events == ["terminate", "wait:0.5", "kill", "wait:0.5"]

    class _BrokenProc:
        def terminate(self) -> None:
            raise OSError("already dead")

        def wait(self, timeout=None) -> int:
            return 0

        def kill(self) -> None:
            raise AssertionError("should not kill when terminate raises OSError")

    seek_proxy_mod._terminate_process_safely(_BrokenProc())  # type: ignore[arg-type]
    terminate_process_safely(None)


# ---------------------------------------------------------------------------
# 2. Shared atomic_io.install_file() + dataset delegation
# ---------------------------------------------------------------------------


def test_atomic_install_file_samefile_overwrite_and_link_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.datasets.builders.label_index_yolo import (
        _install_file as idx_install,
    )
    from annolid.datasets.coco import _install_file as coco_install
    from annolid.datasets.labelme_collection import _install_file as lm_install
    import annolid.utils.atomic_io as atomic_io

    src = tmp_path / "src.png"
    src.write_bytes(b"source-payload-v1")

    # 1. Unsupported mode raises ValueError everywhere.
    with pytest.raises(ValueError, match="Unsupported install mode"):
        atomic_io.install_file(src, tmp_path / "bad.png", mode="move")
    with pytest.raises(ValueError, match="Unsupported install mode"):
        lm_install(src, tmp_path / "bad.png", mode="move", overwrite=True)
    with pytest.raises(ValueError, match="Unsupported install mode"):
        idx_install(src, tmp_path / "bad.png", mode="move")

    # 2. Atomic copy creates parent dirs and leaves no sibling temp files.
    copied = tmp_path / "nested" / "copied.png"
    atomic_io.install_file(src, copied, mode="copy")
    assert copied.read_bytes() == b"source-payload-v1"
    assert not list(copied.parent.glob("*.tmp"))

    # 3. overwrite=False keeps existing destination intact.
    existing = tmp_path / "existing.png"
    existing.write_bytes(b"original-dest")
    atomic_io.install_file(src, existing, mode="copy", overwrite=False)
    assert existing.read_bytes() == b"original-dest"

    # 4. Failed copy (missing src) must NOT destroy an existing destination.
    with pytest.raises(FileNotFoundError):
        atomic_io.install_file(
            tmp_path / "nonexistent.png", existing, mode="copy", overwrite=True
        )
    assert existing.read_bytes() == b"original-dest"
    assert not list(tmp_path.glob("*.tmp"))

    # 5. samefile protection (same path AND hardlink alias) preserves source.
    hl = tmp_path / "hardlinked.png"
    atomic_io.install_file(src, hl, mode="hardlink")
    assert os.path.samefile(src, hl)
    atomic_io.install_file(src, hl, mode="copy", overwrite=True)
    atomic_io.install_file(src, src, mode="copy", overwrite=True)
    assert src.read_bytes() == b"source-payload-v1"

    # 6. hardlink fallback to atomic copy when os.link fails (e.g. EXDEV).
    hl_fallback = tmp_path / "hl_fallback.png"
    monkeypatch.setattr(
        atomic_io.os,
        "link",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("EXDEV")),
    )
    coco_install(src, hl_fallback, mode="hardlink")
    assert hl_fallback.read_bytes() == b"source-payload-v1"
    assert not os.path.samefile(src, hl_fallback)
    assert not list(tmp_path.glob("*.tmp"))

    # 7. symlink fallback to atomic copy when os.symlink fails.
    sym_fallback = tmp_path / "sym_fallback.png"
    monkeypatch.setattr(
        atomic_io.os,
        "symlink",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("privilege required")),
    )
    idx_install(src, sym_fallback, mode="symlink")
    assert sym_fallback.read_bytes() == b"source-payload-v1"
    assert not sym_fallback.is_symlink()
    assert not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------------------
# 3. Shared annolid/annotation/shape_identity.py
# ---------------------------------------------------------------------------


def test_shared_shape_identity_parsing_and_wrappers() -> None:
    from annolid.annotation.labelme2coco import _resolve_labelme_keypoint_identity
    from annolid.annotation.pose_interop.labelme import (
        _extract_explicit_shape_identity,
        _resolve_point_instance_and_keypoint,
    )
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.annotation.shape_identity import (
        ShapeIdentity,
        parse_shape_identity,
        resolve_keypoint_identity,
        resolve_point_shape_identity,
    )

    schema = PoseSchema(keypoints=["nose", "tail_base"], instances=["mouse_1"])

    # Explicit metadata keys + integer string group_id
    s_explicit = {
        "label": "mouse_1_nose",
        "instance_label": "mouse_1",
        "display_label": "nose",
        "group_id": "3",
    }
    parsed = parse_shape_identity(s_explicit, pose_schema=schema)
    assert parsed == ShapeIdentity(
        instance="mouse_1",
        keypoint="nose",
        group_id=3,
        raw_label="mouse_1_nose",
    )
    assert _extract_explicit_shape_identity(
        s_explicit, payload_instance="", pose_schema=schema
    ) == ("mouse_1", "nose", 3, "mouse_1_nose")
    assert _resolve_point_instance_and_keypoint(
        s_explicit, payload_instance="", pose_schema=schema
    ) == ("mouse_1", "nose", 3)
    assert _resolve_labelme_keypoint_identity(s_explicit, schema) == ("mouse_1", "nose")

    # PoseSchema prefix stripping + boolean group_id ignored
    s_schema = {"label": "mouse_1_tail_base", "group_id": True}
    assert parse_shape_identity(s_schema, pose_schema=schema) == ShapeIdentity(
        instance="mouse_1",
        keypoint="tail_base",
        group_id=None,
        raw_label="mouse_1_tail_base",
    )
    assert _resolve_labelme_keypoint_identity(s_schema, schema) == (
        "mouse_1",
        "tail_base",
    )

    # Colon-separated label with explicit display_label override recovers instance
    s_colon = {"label": "mouse_2:nose", "display_label": "snout"}
    assert resolve_keypoint_identity(s_colon) == ("mouse_2", "snout")
    assert _resolve_labelme_keypoint_identity(s_colon, None) == ("mouse_2", "snout")

    # Payload instance prefix stripping
    s_prefixed = {"label": "ratA_left_ear"}
    assert _resolve_point_instance_and_keypoint(
        s_prefixed, payload_instance="ratA", pose_schema=None
    ) == ("ratA", "left_ear", None)

    # Fallback precedence: group_id -> payload_instance -> default_instance
    assert resolve_point_shape_identity(
        {"label": "nose", "group_id": 7}, payload_instance="fallback_inst"
    ) == ("instance_7", "nose", 7)
    assert resolve_point_shape_identity(
        {"label": "nose"}, payload_instance="fallback_inst"
    ) == ("fallback_inst", "nose", None)
    assert resolve_point_shape_identity({"label": "nose"}) == (
        "instance_0",
        "nose",
        None,
    )

    # Body-part payload metadata extraction
    s_bp = {
        "label": "head",
        "is_body_part": True,
        "other_data": {"parent_instance": "mouse_3", "part_label": "head"},
    }
    assert _extract_explicit_shape_identity(
        s_bp, payload_instance="", pose_schema=None
    ) == ("mouse_3", "head", None, "head")


# ---------------------------------------------------------------------------
# 4. capabilities.py export_wheelhouse_bundle honors ANNOLID_TORCH_INDEX_URL
# ---------------------------------------------------------------------------


def test_export_wheelhouse_bundle_honors_torch_index_url_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.infrastructure.capabilities import (
        TORCH_INDEX_URL_ENV,
        export_wheelhouse_bundle,
    )

    custom_index = "https://mirror.lab.internal/pytorch/cu126"
    monkeypatch.setenv(TORCH_INDEX_URL_ENV, custom_index)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        "annolid.infrastructure.capabilities.detect_accelerator_summary",
        lambda: {
            "platform": "linux",
            "arch": "x86_64",
            "has_nvidia_gpu": False,
            "has_cuda12": False,
        },
    )

    # 1. Native export uses custom TORCH_INDEX_URL_ENV for torch/torchvision only.
    native_dir = tmp_path / "wh_native"
    native_cmds: list[list[str]] = []

    def _fake_runner(target_dir: Path, record: list[list[str]]):
        def _run(cmd, **_kwargs):
            record.append(list(cmd))
            (target_dir / "torch-2.5.0-py3-none-any.whl").write_bytes(b"whl")
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

        return _run

    export_wheelhouse_bundle(
        native_dir,
        capability_names=("cutie",),
        runner=_fake_runner(native_dir, native_cmds),
    )
    torch_cmds = [
        cmd for cmd in native_cmds if any(arg.startswith("torch>=") for arg in cmd)
    ]
    other_cmds = [
        cmd for cmd in native_cmds if not any(arg.startswith("torch>=") for arg in cmd)
    ]
    assert len(torch_cmds) == 1
    assert "--index-url" in torch_cmds[0]
    idx = torch_cmds[0].index("--index-url")
    assert torch_cmds[0][idx + 1] == custom_index
    assert all("--index-url" not in cmd for cmd in other_cmds)

    # 2. Cross-targeting export also splits torch specs onto custom TORCH_INDEX_URL_ENV.
    cross_dir = tmp_path / "wh_cross"
    cross_cmds: list[list[str]] = []
    export_wheelhouse_bundle(
        cross_dir,
        capability_names=("cutie",),
        python_version="3.11",
        platform_tag="manylinux2014_x86_64",
        runner=_fake_runner(cross_dir, cross_cmds),
    )
    cross_torch = [
        cmd for cmd in cross_cmds if any(arg.startswith("torch>=") for arg in cmd)
    ]
    cross_other = [
        cmd for cmd in cross_cmds if not any(arg.startswith("torch>=") for arg in cmd)
    ]
    assert len(cross_torch) == 1
    assert "--index-url" in cross_torch[0]
    assert cross_torch[0][cross_torch[0].index("--index-url") + 1] == custom_index
    assert "--python-version" in cross_torch[0]
    assert "--platform" in cross_torch[0]
    assert cross_other and all("--index-url" not in cmd for cmd in cross_other)


# ---------------------------------------------------------------------------
# 5. install.sh mamba, offline, version floors, onnx --no-deps, dead extras
# ---------------------------------------------------------------------------


def _extract_bash_function(script_text: str, name: str) -> str:
    start = script_text.index(f"{name}() {{")
    lines = script_text[start:].splitlines()
    collected: list[str] = []
    for idx, line in enumerate(lines):
        collected.append(line)
        if idx > 0 and line == "}":
            break
    return "\n".join(collected)


def test_install_sh_mamba_offline_uv_and_onnx_contracts(tmp_path: Path) -> None:
    script = (ROOT / "install.sh").read_text(encoding="utf-8")

    # Static checks for version floors & dead extra removal
    assert 'TORCH_SPEC="torch>=2.5.0"' in script
    assert 'TORCHVISION_SPEC="torchvision>=0.20.0"' in script
    assert 'ONNXRUNTIME_SPEC="onnxruntime>=1.23.2"' in script
    assert 'ONNXRUNTIME_GPU_SPEC="onnxruntime-gpu>=1.23.2"' in script
    assert 'extra_selected "sam"' not in script
    assert 'extra_selected "segment_anything"' not in script

    # No direct hardcoded conda activation inside install/validate/report/summary
    for fn_name in (
        "install_annolid",
        "validate_installation",
        "write_install_report",
        "print_summary",
    ):
        fn_body = _extract_bash_function(script, fn_name)
        assert 'activate_conda_env "annolid-env"' in fn_body
        assert 'eval "$(conda shell.bash hook)"' not in fn_body

    # Behavioral test 1: mamba-only PATH activates & creates offline env with --offline
    bin_dir = tmp_path / "mamba_bin"
    bin_dir.mkdir()
    mamba_log = tmp_path / "mamba.log"
    fake_mamba = bin_dir / "mamba"
    fake_mamba.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "BIN:$*" >> "{mamba_log}"\n'
        'if [[ "$1" == "env" && "$2" == "list" ]]; then exit 0; fi\n'
        'if [[ "$1" == "shell" && "$2" == "hook" ]]; then\n'
        f'  printf \'mamba() {{ echo "FN:$*" >> "%s"; }}\' "{mamba_log}"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_mamba.chmod(fake_mamba.stat().st_mode | stat.S_IXUSR)

    activate_fn = _extract_bash_function(script, "activate_conda_env")
    create_fn = _extract_bash_function(script, "create_venv")
    harness_mamba = tmp_path / "run_mamba.sh"
    harness_mamba.write_text(
        "set -e\n"
        "USE_CONDA=true\n"
        "USE_UV=false\n"
        "OFFLINE=true\n"
        f'INSTALL_DIR="{tmp_path}"\n'
        'VENV_DIR=".venv"\n'
        'CONDA_CMD="conda"\n'
        "print_step() { :; }\n"
        "print_error() { echo ERR:$1 >&2; }\n"
        "print_success() { :; }\n"
        f"{activate_fn}\n"
        f"{create_fn}\n"
        "create_venv\n"
        'echo "ACTIVATE_CMD=$ACTIVATE_CMD"\n'
        'activate_conda_env "annolid-env"\n',
        encoding="utf-8",
    )
    env_mamba = dict(os.environ)
    env_mamba["PATH"] = f"{bin_dir}:/usr/bin:/bin"
    res_mamba = subprocess.run(
        ["/bin/bash", str(harness_mamba)],
        env=env_mamba,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_mamba.returncode == 0, res_mamba.stderr
    assert "ACTIVATE_CMD=mamba activate annolid-env" in res_mamba.stdout
    mamba_lines = mamba_log.read_text(encoding="utf-8").splitlines()
    assert any(
        line.startswith("BIN:create -y --offline -n annolid-env")
        for line in mamba_lines
    ), mamba_lines
    assert "FN:activate annolid-env" in mamba_lines

    # Behavioral test 2: uv venv in --offline mode passes --offline --no-python-downloads
    uv_log = tmp_path / "uv.log"
    fake_uv = tmp_path / "fake_uv"
    fake_uv.write_text(
        f'#!/usr/bin/env bash\necho "$*" >> "{uv_log}"\n',
        encoding="utf-8",
    )
    fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IXUSR)

    harness_uv = tmp_path / "run_uv.sh"
    harness_uv.write_text(
        "set -e\n"
        "USE_CONDA=false\n"
        "USE_UV=true\n"
        "USE_UV_PYTHON=false\n"
        "OFFLINE=true\n"
        'PYTHON_VERSION="3.11"\n'
        f'UV_CMD="{fake_uv}"\n'
        f'INSTALL_DIR="{tmp_path}"\n'
        'VENV_DIR=".offline_venv"\n'
        "print_step() { :; }\n"
        "print_error() { echo ERR:$1 >&2; }\n"
        "print_success() { :; }\n"
        f"{create_fn}\n"
        "create_venv\n",
        encoding="utf-8",
    )
    res_uv = subprocess.run(
        ["/bin/bash", str(harness_uv)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_uv.returncode == 0, res_uv.stderr
    uv_args = uv_log.read_text(encoding="utf-8").strip()
    assert "--offline" in uv_args
    assert "--no-python-downloads" in uv_args
    assert "--python 3.11" in uv_args

    # Behavioral test 3: install_onnx_runtime passes --no-deps and version floors
    pip_log = tmp_path / "pip.log"
    fake_pip = tmp_path / "fake_pip"
    fake_pip.write_text(
        f'#!/usr/bin/env bash\necho "$*" >> "{pip_log}"\n',
        encoding="utf-8",
    )
    fake_pip.chmod(fake_pip.stat().st_mode | stat.S_IXUSR)

    build_idx_fn = _extract_bash_function(script, "build_pip_index_args")
    onnx_fn = _extract_bash_function(script, "install_onnx_runtime")
    harness_onnx = tmp_path / "run_onnx.sh"
    harness_onnx.write_text(
        "set -e\n"
        "OFFLINE=false\n"
        'WHEELHOUSE=""\n'
        "USE_UV=false\n"
        "USE_CONDA=false\n"
        "HAS_NVIDIA_GPU=true\n"
        "HAS_CUDA12=true\n"
        "NO_GPU=false\n"
        f'PIP_CMD=("{fake_pip}")\n'
        'ONNXRUNTIME_SPEC="onnxruntime>=1.23.2"\n'
        'ONNXRUNTIME_GPU_SPEC="onnxruntime-gpu>=1.23.2"\n'
        'ONNXRUNTIME_CUDA12_EXTRA_INDEX_URL="https://example.invalid/simple/"\n'
        "print_step() { :; }\n"
        "print_warning() { :; }\n"
        "print_success() { :; }\n"
        "record_optional_failure() { :; }\n"
        "uninstall_packages() { :; }\n"
        f"{build_idx_fn}\n"
        f"{onnx_fn}\n"
        "install_onnx_runtime\n"
        "HAS_NVIDIA_GPU=false\n"
        "install_onnx_runtime\n",
        encoding="utf-8",
    )
    res_onnx = subprocess.run(
        ["/bin/bash", str(harness_onnx)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_onnx.returncode == 0, res_onnx.stderr
    pip_lines = pip_log.read_text(encoding="utf-8").splitlines()
    assert len(pip_lines) == 2
    assert "--force-reinstall --no-deps onnxruntime-gpu>=1.23.2" in pip_lines[0]
    assert "--force-reinstall --no-deps onnxruntime>=1.23.2" in pip_lines[1]


# ---------------------------------------------------------------------------
# 6. annolid/configs/custom_dataset.yaml
# ---------------------------------------------------------------------------


def test_custom_dataset_yaml_image_dirs_and_config_manifest_check() -> None:
    from scripts.check_environment import check_config_manifests

    cfg_path = ROOT / "annolid" / "configs" / "custom_dataset.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    dataset = data["DATASET"]
    assert dataset["train_info"] == "/path/to/dataset/train/annotations.json"
    assert dataset["train_images"] == "/path/to/dataset/train"
    assert dataset["valid_info"] == "/path/to/dataset/val/annotations.json"
    assert dataset["valid_images"] == "/path/to/dataset/val"
    assert not dataset["train_images"].endswith(".json")
    assert not dataset["valid_images"].endswith(".json")

    result = check_config_manifests(ROOT)
    assert result.status == "pass", result.details


# ---------------------------------------------------------------------------
# 7. LargeImageStatusOverlay relocation & backward-compatible shim
# ---------------------------------------------------------------------------


def test_large_image_status_overlay_relocated_with_compat_shim() -> None:
    from qtpy import QtWidgets

    from annolid.gui.widgets.large_image_status_overlay import (
        LargeImageStatusOverlay as CanonicalOverlay,
    )
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.large_image.gui import LargeImageStatusOverlay as PkgOverlay
    from annolid.large_image.gui.status_overlay import (
        LargeImageStatusOverlay as ShimOverlay,
    )

    assert (
        CanonicalOverlay.__module__ == "annolid.gui.widgets.large_image_status_overlay"
    )
    assert ShimOverlay is CanonicalOverlay
    assert PkgOverlay is CanonicalOverlay

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    view = TiledImageView()
    try:
        assert isinstance(view._status_overlay, CanonicalOverlay)
        view._status_overlay.set_status(
            surface_text="Tiled View",
            details_text="Zoom 100%",
            visible=True,
        )
        assert view._status_overlay.current_text() == "Tiled View\nZoom 100%"
    finally:
        view.close()


# ---------------------------------------------------------------------------
# 8. SegmentTableModel video/FPS mismatch validation
# ---------------------------------------------------------------------------


def test_segment_table_model_rejects_foreign_video_and_fps_mismatch(
    tmp_path: Path,
) -> None:
    from qtpy import QtWidgets

    from annolid.gui.segment_models import SegmentTableModel
    from annolid.jobs.tracking_jobs import TrackingSegment

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    video_a = tmp_path / "video_a.mp4"
    video_b = tmp_path / "video_b.mp4"
    model = SegmentTableModel()
    model.set_active_video_context(video_a, 29.97)

    inserted: list[tuple[int, int]] = []
    changed_count = {"n": 0}
    model.rowsInserted.connect(lambda _p, first, last: inserted.append((first, last)))
    model.model_data_changed.connect(
        lambda: changed_count.__setitem__("n", changed_count["n"] + 1)
    )

    # Foreign video rejected without mutating model or emitting signals.
    foreign_seg = TrackingSegment(
        video_path=video_b,
        fps=29.97,
        annotated_frame=0,
        segment_start_frame=0,
        segment_end_frame=10,
    )
    assert model.add_segment(foreign_seg) is False
    assert model.rowCount() == 0
    assert inserted == []
    assert changed_count["n"] == 0

    # FPS mismatch > 1e-6 rejected.
    bad_fps_seg = TrackingSegment(
        video_path=video_a,
        fps=30.0,
        annotated_frame=0,
        segment_start_frame=0,
        segment_end_frame=10,
    )
    assert model.add_segment(bad_fps_seg) is False
    assert model.rowCount() == 0

    # NaN FPS rejected.
    nan_fps_seg = TrackingSegment(
        video_path=video_a,
        fps=float("nan"),
        annotated_frame=0,
        segment_start_frame=0,
        segment_end_frame=10,
    )
    assert model.add_segment(nan_fps_seg) is False
    assert model.rowCount() == 0

    # Tiny floating-point jitter <= 1e-6 accepted.
    ok_seg = TrackingSegment(
        video_path=video_a,
        fps=29.97 + 1e-9,
        annotated_frame=5,
        segment_start_frame=5,
        segment_end_frame=25,
    )
    assert model.add_segment(ok_seg) is True
    assert model.rowCount() == 1
    assert changed_count["n"] == 1

    # update_segment_at_row also rejects foreign video and FPS mismatch > 1e-6,
    # while accepting tiny jitter <= 1e-6.
    assert model.update_segment_at_row(0, foreign_seg) is False
    assert model.update_segment_at_row(0, bad_fps_seg) is False
    assert model.get_segment_at_row(0) is ok_seg
    assert changed_count["n"] == 1

    ok_updated = TrackingSegment(
        video_path=video_a,
        fps=29.97 - 5e-7,
        annotated_frame=10,
        segment_start_frame=10,
        segment_end_frame=40,
    )
    assert model.update_segment_at_row(0, ok_updated) is True
    assert model.get_segment_at_row(0) is ok_updated
    assert changed_count["n"] == 2
