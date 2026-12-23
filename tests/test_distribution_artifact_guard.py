from __future__ import annotations

import io
import tarfile
import tomllib
import zipfile
from fnmatch import fnmatch
from pathlib import Path

from setuptools import find_namespace_packages

from scripts.check_distribution_artifacts import (
    find_forbidden_members,
    is_forbidden_member,
)


def test_distribution_guard_rejects_model_artifact_suffixes() -> None:
    assert is_forbidden_member("annolid-1.0.0/annolid/models/model.onnx")
    assert is_forbidden_member("annolid/segmentation/SAM/vit_b.pth")
    assert is_forbidden_member("annolid/realtime/yolo11n.mlpackage/Manifest.json")
    assert is_forbidden_member("annolid/tracker/features/checkpoint/ckpt.t7")
    assert is_forbidden_member("annolid-1.6.10/annolid/project.annolid.json")
    assert is_forbidden_member(
        "annolid-1.6.10/annolid/segmentation/MEDIAR/train_tools/models/MEDIARFormer.py"
    )
    assert is_forbidden_member(
        "annolid-1.6.10/annolid/segmentation/SAM/sam3/graphify-out/graph.json"
    )
    assert is_forbidden_member(
        "annolid-1.6.10/annolid/segmentation/SAM/sam3/sam3_agent_out/trace.json"
    )


def test_distribution_guard_allows_normal_package_files() -> None:
    assert not is_forbidden_member("annolid-1.0.0/annolid/gui/app.py")
    assert not is_forbidden_member("annolid/core/output/schema/agent_record.json")
    assert not is_forbidden_member("annolid/configs/runs/yolo_train.yaml")
    assert not is_forbidden_member("annolid/icons/icon.png")


def test_bundle_guard_rejects_heavy_runtime_modules() -> None:
    assert is_forbidden_member(
        "annolid/_internal/torch/lib/libtorch_cpu.dylib",
        artifact_kind="bundle",
    )
    assert is_forbidden_member(
        "annolid/_internal/transformers/models/auto.py",
        artifact_kind="bundle",
    )
    assert is_forbidden_member(
        "annolid/_internal/onnxruntime/capi/libonnxruntime.so",
        artifact_kind="bundle",
    )
    assert is_forbidden_member(
        "annolid/_internal/scipy/optimize/_linear_sum_assignment.so",
        artifact_kind="bundle",
    )
    assert is_forbidden_member(
        "annolid/_internal/pandas/_libs/algos.so",
        artifact_kind="bundle",
    )
    assert is_forbidden_member(
        "Annolid.app/Contents/Resources/matplotlib/__init__.py",
        artifact_kind="bundle",
    )


def test_bundle_guard_allows_runtime_name_fragments_in_required_dependencies() -> None:
    assert not is_forbidden_member(
        "annolid/_internal/cmap/data/matplotlib/_coolwarm.py",
        artifact_kind="bundle",
    )
    assert not is_forbidden_member(
        "annolid/_internal/numpy.libs/libscipy_openblas64_-32a4b2a6.so",
        artifact_kind="bundle",
    )


def test_distribution_guard_does_not_use_bundle_only_runtime_names() -> None:
    assert not is_forbidden_member(
        "annolid-1.0.0/annolid/configs/runs/yolo_train.yaml",
        artifact_kind="distribution",
    )
    assert is_forbidden_member(
        "annolid/_internal/runs/yolo_train.yaml",
        artifact_kind="bundle",
    )


def test_package_discovery_excludes_release_forbidden_source_trees() -> None:
    data = tomllib.loads((Path("pyproject.toml")).read_text(encoding="utf-8"))
    package_find = data["tool"]["setuptools"]["packages"]["find"]
    packages = set(
        find_namespace_packages(
            where=package_find["where"][0],
            include=package_find["include"],
            exclude=package_find["exclude"],
        )
    )

    forbidden_prefixes = (
        "annolid.segmentation.MEDIAR",
        "annolid.segmentation.SAM.segment-anything-2.demo",
        "annolid.segmentation.SAM.segment-anything-2.sav_dataset",
        "annolid.segmentation.SAM.segment-anything-2.training",
        "annolid.segmentation.cutie_vos.weights",
        "annolid.tracker.features.checkpoint",
    )

    assert not any(
        package == prefix or package.startswith(f"{prefix}.")
        for package in packages
        for prefix in forbidden_prefixes
    )
    assert not any(
        "graphify-out" in package or "sam3_agent_out" in package for package in packages
    )


def test_package_data_declares_runtime_assets() -> None:
    data = tomllib.loads((Path("pyproject.toml")).read_text(encoding="utf-8"))
    package_data = data["tool"]["setuptools"]["package-data"]["annolid"]

    required_assets = (
        "annotation/labels.txt",
        "configs/deep_sort.yaml",
        "configs/coco_labels.yaml",
        "configs/pose_schema.json",
        "configs/runs/yolo_train.yaml",
        "gui/assets/pdfjs/annolid_viewer.css",
        "gui/assets/threejs/annolid_threejs_viewer.css",
        "gui/assets/threejs/points_3d.html",
        "tracker/configs/botsort.yaml",
    )

    assert all(
        any(fnmatch(asset, pattern) for pattern in package_data)
        for asset in required_assets
    )


def test_distribution_guard_scans_tar_and_wheel(tmp_path: Path) -> None:
    tar_path = tmp_path / "annolid-1.0.0.tar.gz"
    with tarfile.open(tar_path, "w:gz") as archive:
        payload = b"{}"
        info = tarfile.TarInfo("annolid-1.0.0/annolid/segmentation/SAM/model.onnx")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))

    wheel_path = tmp_path / "annolid-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel_path, "w") as archive:
        archive.writestr("annolid/gui/app.py", "")

    matches = find_forbidden_members([tar_path, wheel_path])

    assert len(matches) == 1
    assert "model.onnx" in matches[0]


def test_bundle_guard_scans_directory(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "dist"
    runtime_dir = bundle_dir / "annolid" / "_internal" / "torch"
    runtime_dir.mkdir(parents=True)
    (runtime_dir / "__init__.py").write_text("", encoding="utf-8")

    matches = find_forbidden_members([bundle_dir], artifact_kind="bundle")

    assert len(matches) == 2
    assert all("torch" in match for match in matches)


def test_git_index_tracks_no_binary_model_weights() -> None:
    import shutil
    import subprocess

    git_bin = shutil.which("git")
    if git_bin is None or not Path(".git").exists():
        return
    tracked = subprocess.check_output(
        [git_bin, "ls-files"], text=True, timeout=10
    ).splitlines()
    forbidden_suffixes = (".pt", ".pth", ".onnx", ".t7", ".ckpt", ".safetensors")
    offenders = [
        path
        for path in tracked
        if path.lower().endswith(forbidden_suffixes)
        or path == "annolid/detector/countgd/models/GroundingDINO/ops.zip"
    ]
    assert offenders == [], f"Binary model weights tracked in git: {offenders}"
