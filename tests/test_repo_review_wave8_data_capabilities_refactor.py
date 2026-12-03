"""Wave 8B regression tests: dino_kpseg/data.py & infrastructure/capabilities.py decompositions."""

from __future__ import annotations

import ast
import base64
from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import types
from typing import Any
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
KPSEG_DIR = REPO_ROOT / "annolid" / "segmentation" / "dino_kpseg"
INFRA_DIR = REPO_ROOT / "annolid" / "infrastructure"

WAVE8B_TOUCHED_AND_CREATED: tuple[Path, ...] = (
    KPSEG_DIR / "data.py",
    KPSEG_DIR / "dataset_specs.py",
    KPSEG_DIR / "augmentations.py",
    INFRA_DIR / "capabilities.py",
    INFRA_DIR / "capabilities_wheelhouse.py",
    INFRA_DIR / "capabilities_installer.py",
)

CAPABILITIES_FILES: tuple[Path, ...] = (
    INFRA_DIR / "capabilities.py",
    INFRA_DIR / "capabilities_wheelhouse.py",
    INFRA_DIR / "capabilities_installer.py",
)

FORBIDDEN_CAPABILITIES_IMPORTS: tuple[str, ...] = (
    "PySide6",
    "PyQt5",
    "PyQt6",
    "qtpy",
    "tkinter",
    "annolid.gui",
    "torch",
    "torchvision",
    "ultralytics",
    "pandas",
    "matplotlib",
    "scipy",
    "sklearn",
    "skimage",
    "h5py",
    "onnxruntime",
    "transformers",
    "diffusers",
    "lancedb",
    "fitz",
    "gdown",
    "tensorboard",
    "openai",
    "anthropic",
    "sounddevice",
    "librosa",
    "pyvips",
    "openslide",
    "ffpyplayer",
)


def _assert_sorted_literal_all(module_path: Path, module_obj: Any) -> list[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    all_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    all_node = node.value
                    break
    assert isinstance(all_node, ast.List), (
        f"{module_path} must define a literal list __all__"
    )
    literals: list[str] = []
    for elt in all_node.elts:
        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str), (
            f"{module_path} __all__ must contain only string literals"
        )
        literals.append(elt.value)
    assert literals == sorted(literals), (
        f"{module_path} __all__ must be sorted: {literals}"
    )
    assert len(literals) == len(set(literals)), (
        f"{module_path} __all__ must not contain duplicates"
    )
    assert list(module_obj.__all__) == literals
    for name in literals:
        assert hasattr(module_obj, name), (
            f"{module_path} __all__ entry {name!r} is not defined"
        )
    return literals


def _make_wheel(
    dest_dir: Path,
    dist_name: str,
    version: str,
    *,
    py_tag: str = "py3",
    abi_tag: str = "none",
    plat_tag: str = "any",
    files: dict[str, bytes] | None = None,
    requires_dist: tuple[str, ...] = (),
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    norm_dist = dist_name.replace("-", "_")
    whl_path = dest_dir / f"{norm_dist}-{version}-{py_tag}-{abi_tag}-{plat_tag}.whl"
    dist_info = f"{norm_dist}-{version}.dist-info"

    meta_lines = [
        "Metadata-Version: 2.1",
        f"Name: {dist_name}",
        f"Version: {version}",
    ]
    for req in requires_dist:
        meta_lines.append(f"Requires-Dist: {req}")
    metadata_bytes = ("\n".join(meta_lines) + "\n\n").encode("utf-8")
    wheel_bytes = (
        "Wheel-Version: 1.0\n"
        "Generator: annolid-wave8b-test\n"
        "Root-Is-Purelib: true\n"
        f"Tag: {py_tag}-{abi_tag}-{plat_tag}\n"
    ).encode("utf-8")

    payload: dict[str, bytes] = dict(files or {})
    payload[f"{dist_info}/METADATA"] = metadata_bytes
    payload[f"{dist_info}/WHEEL"] = wheel_bytes

    record_lines: list[str] = []
    for rel_path, content in payload.items():
        digest = (
            base64.urlsafe_b64encode(hashlib.sha256(content).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        record_lines.append(f"{rel_path},sha256={digest},{len(content)}")
    record_member = f"{dist_info}/RECORD"
    record_lines.append(f"{record_member},,")
    payload[record_member] = ("\n".join(record_lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(whl_path, "w") as zf:
        for rel_path, content in payload.items():
            zf.writestr(rel_path, content)
    return whl_path


# ---------------------------------------------------------------------------
# 1. Structural invariants: __all__, re-export parity, LOC, AST & lean safety
# ---------------------------------------------------------------------------


def test_wave8b_all_reexport_parity_and_loc_reductions() -> None:
    from annolid.infrastructure import (
        capabilities,
        capabilities_installer,
        capabilities_wheelhouse,
    )
    from annolid.segmentation.dino_kpseg import (
        augmentations,
        data,
        dataset_specs,
    )

    # Sorted literal __all__ across all 6 touched/created modules.
    for path, mod in (
        (KPSEG_DIR / "data.py", data),
        (KPSEG_DIR / "dataset_specs.py", dataset_specs),
        (KPSEG_DIR / "augmentations.py", augmentations),
        (INFRA_DIR / "capabilities.py", capabilities),
        (INFRA_DIR / "capabilities_wheelhouse.py", capabilities_wheelhouse),
        (INFRA_DIR / "capabilities_installer.py", capabilities_installer),
    ):
        exported = _assert_sorted_literal_all(path, mod)
        assert exported, f"{path} __all__ must not be empty"

    # Full re-export parity on annolid.segmentation.dino_kpseg.data.
    for sym in dataset_specs.__all__:
        assert getattr(data, sym) is getattr(dataset_specs, sym), (
            f"data.{sym} must re-export dataset_specs.{sym}"
        )
    for sym in augmentations.__all__:
        assert getattr(data, sym) is getattr(augmentations, sym), (
            f"data.{sym} must re-export augmentations.{sym}"
        )

    # Full re-export parity on annolid.infrastructure.capabilities.
    for sym in capabilities_wheelhouse.__all__:
        assert getattr(capabilities, sym) is getattr(capabilities_wheelhouse, sym), (
            f"capabilities.{sym} must re-export capabilities_wheelhouse.{sym}"
        )
    for sym in capabilities_installer.__all__:
        assert getattr(capabilities, sym) is getattr(capabilities_installer, sym), (
            f"capabilities.{sym} must re-export capabilities_installer.{sym}"
        )

    # Core capability contracts live directly on annolid.infrastructure.capabilities.
    for core_sym in (
        "CAPABILITIES",
        "INSTALL_PROFILES",
        "RuntimeDependency",
        "RuntimeCapability",
        "CapabilityStatus",
        "RuntimeInstallCancelledError",
        "check_capability",
        "list_capabilities",
        "ensure_capability",
    ):
        assert hasattr(capabilities, core_sym), f"Missing capabilities.{core_sym}"

    # LOC reduction invariants.
    data_loc = len((KPSEG_DIR / "data.py").read_text(encoding="utf-8").splitlines())
    caps_loc = len(
        (INFRA_DIR / "capabilities.py").read_text(encoding="utf-8").splitlines()
    )
    assert data_loc < 1400, f"Expected dino_kpseg/data.py < 1400 LOC, got {data_loc}"
    assert caps_loc < 1500, f"Expected capabilities.py < 1500 LOC, got {caps_loc}"


def test_wave8b_zero_broad_silent_except_pass_and_clean_imports() -> None:
    # 1. Zero broad silent except-pass across all 6 touched/created files.
    silent_offenders: list[str] = []
    for path in WAVE8B_TOUCHED_AND_CREATED:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name)
                and node.type.id in {"Exception", "BaseException"}
            )
            is_silent_body = len(node.body) == 1 and (
                isinstance(node.body[0], ast.Pass)
                or (
                    isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and node.body[0].value.value is Ellipsis
                )
            )
            if is_broad and is_silent_body:
                silent_offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert silent_offenders == [], (
        f"Found broad silent except-pass handlers: {silent_offenders}"
    )

    # 2. Zero forbidden top-level imports in capabilities*.py.
    import_offenders: list[str] = []
    for path in CAPABILITIES_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(FORBIDDEN_CAPABILITIES_IMPORTS):
                        import_offenders.append(
                            f"{path.relative_to(REPO_ROOT)}:{alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(FORBIDDEN_CAPABILITIES_IMPORTS):
                    import_offenders.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.module}"
                    )
    assert import_offenders == [], (
        f"Found forbidden top-level imports in capabilities*.py: {import_offenders}"
    )

    # 3. Zero raw torch.load calls in data.py / dataset_specs.py / augmentations.py.
    raw_torch_load: list[str] = []
    for path in (
        KPSEG_DIR / "data.py",
        KPSEG_DIR / "dataset_specs.py",
        KPSEG_DIR / "augmentations.py",
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                raw_torch_load.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert raw_torch_load == [], f"Found raw torch.load calls: {raw_torch_load}"


def test_capabilities_modules_lean_install_subprocess_import_safety() -> None:
    """capabilities, capabilities_wheelhouse, and capabilities_installer must import
    with strictly stdlib (blocking GUI and all optional ML/IO extras)."""
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "PySide6", "PyQt5", "PyQt6", "qtpy", "tkinter", "annolid.gui",
            "numpy", "cv2", "PIL", "yaml", "pandas", "matplotlib",
            "torch", "torchvision", "ultralytics", "scipy", "sklearn",
            "skimage", "h5py", "onnxruntime", "transformers", "diffusers",
            "lancedb", "fitz", "gdown", "tensorboard", "openai", "anthropic",
            "sounddevice", "librosa", "pyvips", "openslide", "ffpyplayer",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                for prefix in BLOCKED:
                    if fullname == prefix or fullname.startswith(prefix + "."):
                        raise ModuleNotFoundError(
                            f"Blocked dep during capabilities import: {fullname}",
                            name=fullname,
                        )
                return None

        sys.meta_path.insert(0, Blocker())

        # Import extracted submodules BEFORE capabilities to confirm zero circular imports.
        wh = importlib.import_module("annolid.infrastructure.capabilities_wheelhouse")
        inst = importlib.import_module("annolid.infrastructure.capabilities_installer")
        caps = importlib.import_module("annolid.infrastructure.capabilities")
        assert caps.resolve_wheelhouse_dir is wh.resolve_wheelhouse_dir
        assert caps.detect_accelerator_summary is inst.detect_accelerator_summary
        assert "onnx" in caps.list_capabilities()
        print("WAVE8B_CAPABILITIES_LEAN_OK")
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
    assert "WAVE8B_CAPABILITIES_LEAN_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Direct unit tests for dino_kpseg.dataset_specs & dino_kpseg.augmentations
# ---------------------------------------------------------------------------


def test_dataset_specs_yolo_coco_and_labelme_direct_helpers(tmp_path: Path) -> None:
    from annolid.segmentation.dino_kpseg import dataset_specs as ds

    # 1. YOLO list-file resolution, spec loading, and label summary.
    yolo_root = tmp_path / "yolo_ds"
    img_dir = yolo_root / "images" / "train"
    lbl_dir = yolo_root / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    img_a = img_dir / "a.png"
    img_b = img_dir / "b.png"
    Image.new("RGB", (64, 48), color=(30, 40, 50)).save(img_a)
    Image.new("RGB", (64, 48), color=(60, 70, 80)).save(img_b)
    (lbl_dir / "a.txt").write_text(
        "0 0.5 0.5 0.4 0.4 0.25 0.5 2 0.75 0.5 2\nbad line\n",
        encoding="utf-8",
    )
    # b.txt intentionally missing to verify missing-label reporting.
    list_file = yolo_root / "train.txt"
    list_file.write_text("images/train/a.png\nimages/train/b.png\n", encoding="utf-8")
    yolo_yaml = yolo_root / "data.yaml"
    yolo_yaml.write_text(
        "\n".join(
            [
                f"path: {yolo_root.as_posix()}",
                "train: train.txt",
                "val: [images/train]",
                "kpt_shape: [2, 3]",
                "kpt_names:",
                "  0: [left_ear, right_ear]",
                "",
            ]
        ),
        encoding="utf-8",
    )

    listed = ds._yolo_list_images(list_file)
    assert [p.resolve() for p in listed] == [img_a.resolve(), img_b.resolve()]

    yolo_spec = ds.load_yolo_pose_spec(yolo_yaml)
    assert yolo_spec.kpt_count == 2
    assert yolo_spec.kpt_dims == 3
    assert yolo_spec.keypoint_names == ["left_ear", "right_ear"]
    assert yolo_spec.flip_idx == [1, 0]
    assert len(yolo_spec.train_images) == 2

    yolo_summary = ds.summarize_yolo_pose_labels(
        yolo_spec.train_images, kpt_count=2, kpt_dims=3
    )
    assert yolo_summary.images_total == 2
    assert yolo_summary.label_files_found == 1
    assert yolo_summary.images_with_pose_instances == 1
    assert yolo_summary.pose_instances_total == 1
    assert yolo_summary.invalid_lines_total == 1
    assert any("Missing label file" in msg for msg in yolo_summary.example_issues)

    # 2. COCO spec loading and YOLO materialization (copy mode + auto val split).
    coco_root = tmp_path / "coco_ds"
    (coco_root / "images").mkdir(parents=True)
    (coco_root / "annotations").mkdir(parents=True)
    Image.new("RGB", (80, 60), color=(0, 0, 0)).save(coco_root / "images" / "f0.png")
    Image.new("RGB", (80, 60), color=(0, 0, 0)).save(coco_root / "images" / "f1.png")
    coco_payload = {
        "categories": [
            {"id": 1, "name": "mouse", "keypoints": ["nose", "left_ear", "right_ear"]}
        ],
        "images": [
            {"id": 1, "file_name": "images/f0.png", "width": 80, "height": 60},
            {"id": 2, "file_name": "images/f1.png", "width": 80, "height": 60},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 40, 30],
                "keypoints": [20, 20, 2, 15, 15, 1, 30, 15, 2],
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 1,
                "bbox": [12, 12, 36, 28],
                "keypoints": [24, 22, 2, 18, 16, 2, 32, 16, 2],
            },
        ],
    }
    (coco_root / "annotations" / "train.json").write_text(
        json.dumps(coco_payload), encoding="utf-8"
    )
    coco_yaml = coco_root / "coco.yaml"
    coco_yaml.write_text(
        "\n".join(
            [
                "format: coco",
                f"path: {coco_root.as_posix()}",
                "train: annotations/train.json",
                "val_split: 0.5",
                "val_seed: 7",
                "",
            ]
        ),
        encoding="utf-8",
    )
    coco_spec = ds.load_coco_pose_spec(coco_yaml)
    assert coco_spec.kpt_count == 3
    assert coco_spec.flip_idx == [0, 2, 1]
    mat_yaml = ds.materialize_coco_pose_as_yolo(
        spec=coco_spec, output_dir=tmp_path / "coco_out", link_mode="copy"
    )
    mat_spec = ds.load_yolo_pose_spec(mat_yaml)
    assert len(mat_spec.train_images) == 1
    assert len(mat_spec.val_images) == 1

    # 3. LabelMe spec loading, _load_kpt_names, _labelme_iter_pairs_from_list, and payload extraction.
    assert ds._load_kpt_names({"kpt_labels": {0: "nose", 1: "tail"}}, kpt_count=2) == [
        "nose",
        "tail",
    ]

    lm_root = tmp_path / "labelme_ds"
    lm_root.mkdir()
    lm_img = lm_root / "frame_0001.png"
    Image.new("RGB", (64, 64), color=(15, 15, 15)).save(lm_img)
    lm_json = lm_root / "frame_0001.json"
    lm_payload = {
        "version": "5.0.0",
        "imagePath": lm_img.name,
        "imageHeight": 64,
        "imageWidth": 64,
        "shapes": [
            {
                "label": "mouse_a",
                "shape_type": "polygon",
                "group_id": 1,
                "points": [[4, 4], [60, 4], [60, 60], [4, 60]],
            },
            {
                "label": "nose",
                "shape_type": "point",
                "group_id": 1,
                "points": [[16, 32]],
            },
            {
                "label": "tail",
                "shape_type": "point",
                "group_id": 1,
                "points": [[48, 32]],
            },
        ],
    }
    lm_json.write_text(json.dumps(lm_payload), encoding="utf-8")
    lm_list = lm_root / "train.list"
    lm_list.write_text("# comment\nframe_0001.json\n", encoding="utf-8")
    imgs, jsons = ds._labelme_iter_pairs_from_list(lm_list)
    assert imgs == [lm_img.resolve()]
    assert jsons == [lm_json.resolve()]

    lm_yaml = lm_root / "labelme.yaml"
    lm_yaml.write_text(
        "\n".join(
            [
                "format: labelme",
                f"path: {lm_root.as_posix()}",
                "train: train.list",
                "kpt_shape: [2, 3]",
                "keypoint_names: [nose, tail]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    lm_spec = ds.load_labelme_pose_spec(lm_yaml)
    assert lm_spec.train_images == [lm_img.resolve()]
    insts, polys, ambig = ds._extract_labelme_pose_payload(
        lm_payload, keypoint_names=["nose", "tail"], kpt_dims=3, image_hw=(64, 64)
    )
    assert 1 in insts and 1 in polys and ambig == []
    lm_summary = ds.summarize_labelme_pose_labels(
        lm_spec.train_images,
        label_paths=lm_spec.train_json,
        keypoint_names=lm_spec.keypoint_names,
        kpt_dims=lm_spec.kpt_dims,
    )
    assert lm_summary.images_with_pose_instances == 1
    assert lm_summary.pose_instances_total == 1


def test_augmentations_direct_helpers_and_data_triaged_debug_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from annolid.segmentation.dino_kpseg import augmentations as aug
    from annolid.segmentation.dino_kpseg.data import DinoKPSEGPoseDataset
    from annolid.utils.logger import logger as annolid_logger

    # 1. Color jitter, affine matrix, inverse coeffs, affine keypoints, hflip, pose augs.
    pil = Image.new("RGB", (80, 60), color=(80, 100, 120))
    rng = np.random.default_rng(42)
    jittered = aug._pil_color_jitter(
        pil, rng=rng, brightness=0.2, contrast=0.2, saturation=0.2
    )
    assert jittered.size == pil.size

    m = aug._affine_matrix(
        width=80, height=60, rng=rng, degrees=15.0, translate=0.05, scale=0.1
    )
    assert m is not None and m.shape == (3, 3)
    coeffs = aug._invert_affine_3x3_to_pil_coeffs(m)
    inv_m = np.array(
        [
            [coeffs[0], coeffs[1], coeffs[2]],
            [coeffs[3], coeffs[4], coeffs[5]],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    assert np.allclose(inv_m @ m.astype(np.float64), np.eye(3), atol=1e-5)

    kpts = [np.array([[0.25, 0.5, 2.0], [0.75, 0.5, 2.0]], dtype=np.float32)]
    transformed = aug._apply_affine_to_keypoints(kpts, width=80, height=60, m=m)
    assert len(transformed) == 1 and transformed[0].shape == (2, 3)

    cfg = aug.DinoKPSEGAugmentConfig(
        enabled=True,
        hflip_prob=1.0,
        degrees=10.0,
        translate=0.05,
        scale=0.1,
        brightness=0.1,
        contrast=0.1,
        saturation=0.1,
        seed=99,
    )
    out_pil, out_kpts = aug._apply_pose_augmentations(
        pil, kpts, cfg=cfg, flip_idx=[1, 0], rng=np.random.default_rng(99)
    )
    assert out_pil.size == pil.size
    assert len(out_kpts) == 1 and out_kpts[0].shape == (2, 3)

    # 2. _crop_instance & _build_keypoint_targets (gaussian & disk modes).
    bbox = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    crop_img, crop_kpts = aug._crop_instance(
        pil,
        bbox=bbox,
        keypoints=np.array([[0.5, 0.5, 2.0], [0.98, 0.98, 2.0]], dtype=np.float32),
        bbox_scale=1.0,
    )
    assert crop_img.size == (40, 30)
    assert float(crop_kpts[0, 2]) == pytest.approx(2.0)
    assert float(crop_kpts[1, 2]) == pytest.approx(0.0)

    masks_g, coords_g, cmask_g = aug._build_keypoint_targets(
        [
            np.array(
                [[24.0 / 64.0, 24.0 / 64.0, 2.0], [0.25, 0.25, 2.0]], dtype=np.float32
            )
        ],
        grid_hw=(4, 4),
        patch_size=16,
        resized_hw_px=(64, 64),
        radius_px=8.0,
        original_hw_px=(64, 64),
        mask_type="gaussian",
    )
    masks_d, _, _ = aug._build_keypoint_targets(
        [
            np.array(
                [[24.0 / 64.0, 24.0 / 64.0, 2.0], [0.25, 0.25, 2.0]], dtype=np.float32
            )
        ],
        grid_hw=(4, 4),
        patch_size=16,
        resized_hw_px=(64, 64),
        radius_px=12.0,
        original_hw_px=(64, 64),
        mask_type="disk",
    )
    assert tuple(masks_g.shape) == (2, 4, 4)
    assert float(masks_g[0, 1, 1].item()) == pytest.approx(1.0, abs=1e-5)
    assert set(masks_d.unique().tolist()).issubset({0.0, 1.0})
    assert cmask_g.tolist() == [1.0, 1.0]
    assert coords_g[0].tolist() == pytest.approx([24.0, 24.0], abs=1e-4)

    # 3. Verify all 3 triaged handlers in data.py emit debug logs without crashing.
    @dataclass
    class _Cfg:
        hidden_size: int = 4

    @dataclass
    class _Model:
        config: _Cfg = field(default_factory=_Cfg)

    class _Extractor:
        patch_size = 16
        model_id = "stub"
        cfg = types.SimpleNamespace(short_side=32, layers=(-1,))
        model = _Model()

        def extract(self, _pil: Image.Image, *, return_type: str = "torch"):
            return torch.zeros((4, 2, 2), dtype=torch.float32)

    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    img_path = img_dir / "f.png"
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img_path)
    (lbl_dir / "f.txt").write_text("0 0.5 0.5 0.5 0.5 0.5 0.5 2\n", encoding="utf-8")

    cache_dir = tmp_path / "feat_cache"
    dataset = DinoKPSEGPoseDataset(
        [img_path],
        kpt_count=1,
        kpt_dims=3,
        radius_px=4.0,
        extractor=_Extractor(),  # type: ignore[arg-type]
        cache_dir=cache_dir,
        return_images=True,
    )
    # Plant a corrupt cache file to exercise cache-read debug handler.
    corrupt_cache = dataset._cache_path(img_path)
    corrupt_cache.write_bytes(b"not-a-valid-torch-checkpoint")

    # Force cache-write OSError and PIL resize ValueError to exercise all 3 debug paths.
    monkeypatch.setattr(
        torch,
        "save",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("simulated disk full")),
    )
    orig_resize = Image.Image.resize

    def _bad_resize(self, *args, **kwargs):
        raise ValueError("simulated resize failure")

    monkeypatch.setattr(Image.Image, "resize", _bad_resize)

    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            sample = dataset[0]
    finally:
        annolid_logger.propagate = prev_propagate
        monkeypatch.setattr(Image.Image, "resize", orig_resize)

    assert "feats" in sample and "image" not in sample
    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Ignoring unreadable or incompatible DINO feature cache" in messages
    assert "Failed to persist DINO feature cache" in messages
    assert "Failed to build resized image tensor" in messages


# ---------------------------------------------------------------------------
# 3. Direct unit tests for capabilities_wheelhouse & capabilities_installer
# ---------------------------------------------------------------------------


def test_capabilities_wheelhouse_direct_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.infrastructure import capabilities_wheelhouse as cw

    # resolve_wheelhouse_dir via explicit path and env var
    wh_dir = tmp_path / "wh"
    whl_path = _make_wheel(
        wh_dir,
        "demo-pkg",
        "1.2.3",
        files={"demo_pkg/__init__.py": b"VALUE = 123\n"},
    )
    assert cw.resolve_wheelhouse_dir(wh_dir) == wh_dir.resolve()
    monkeypatch.setenv("ANNOLID_WHEELHOUSE", str(wh_dir))
    assert cw.resolve_wheelhouse_dir() == wh_dir.resolve()
    with pytest.raises(RuntimeError, match="does not exist"):
        cw.resolve_wheelhouse_dir(tmp_path / "does_not_exist")

    # _wheel_compatibility_rank
    maj, min_ = sys.version_info.major, sys.version_info.minor
    rank_exact = cw._wheel_compatibility_rank(
        [f"cp{maj}{min_}"], [f"cp{maj}{min_}"], ["any"]
    )
    rank_abi3 = cw._wheel_compatibility_rank(["cp39"], ["abi3"], ["any"])
    rank_pure = cw._wheel_compatibility_rank(["py3"], ["none"], ["any"])
    rank_bad = cw._wheel_compatibility_rank(["cp27"], ["cp27m"], ["any"])
    assert rank_exact is not None and rank_abi3 is not None and rank_pure is not None
    assert rank_exact > rank_abi3 > rank_pure
    assert rank_bad is None

    # _evaluate_pep508_marker
    assert cw._evaluate_pep508_marker(f"sys_platform == '{sys.platform}'") is True
    assert cw._evaluate_pep508_marker("sys_platform == 'not_a_real_os'") is False
    assert cw._evaluate_pep508_marker("python_version >= '3.10'") is True
    assert cw._evaluate_pep508_marker("python_version < '3.0'") is False
    assert cw._evaluate_pep508_marker("extra == 'dev'") is False
    assert cw._evaluate_pep508_marker("not (sys_platform == 'invalid_os')") is True
    assert cw._evaluate_pep508_marker("??? invalid syntax extra") is False

    # verify_wheelhouse_bundle & _extract_verified_wheel
    report = cw.verify_wheelhouse_bundle(wh_dir)
    assert report["valid"] is True
    assert report["wheel_count"] == 1
    assert report["wheels"] == [whl_path.name]

    site_dir = tmp_path / "site-packages"
    cw._extract_verified_wheel(whl_path, site_dir)
    assert (site_dir / "demo_pkg" / "__init__.py").read_bytes() == b"VALUE = 123\n"


def test_capabilities_installer_monkeypatch_propagation_and_debug_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from annolid.infrastructure import capabilities, capabilities_installer as ci

    # 1. Monkeypatching capabilities.shutil & capabilities.subprocess reaches _probe_nvidia_smi.
    fake_shutil = types.SimpleNamespace(
        which=lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None
    )

    def _fake_run(cmd, **_kwargs):
        if "-L" in cmd:
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="GPU 0: Fake RTX 4090\n", stderr=""
            )
        return subprocess.CompletedProcess(
            cmd,
            returncode=0,
            stdout="| NVIDIA-SMI 550.54   Driver Version: 550.54   CUDA Version: 12.4 |\n",
            stderr="",
        )

    fake_subprocess = types.SimpleNamespace(run=_fake_run)
    capabilities._probe_nvidia_smi.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(capabilities, "shutil", fake_shutil)
        mp.setattr(capabilities, "subprocess", fake_subprocess)
        try:
            probed = ci._probe_nvidia_smi()
            assert probed == (True, "12.4", True, "GPU 0: Fake RTX 4090")
        finally:
            capabilities._probe_nvidia_smi.cache_clear()

    # 2. Monkeypatching capabilities._probe_nvidia_smi reaches detect_accelerator_summary.
    monkeypatch.delenv(capabilities.NO_GPU_ENV, raising=False)
    monkeypatch.setattr(
        capabilities,
        "_probe_nvidia_smi",
        lambda: (True, "12.6", True, "GPU 0: Mock H100"),
    )
    accel = ci.detect_accelerator_summary()
    assert accel["accelerator"] == "cuda-12"
    assert accel["has_nvidia_gpu"] is True
    assert accel["gpu_name"] == "GPU 0: Mock H100"

    # 3. activate_user_runtime_site extends PySide6.__path__ using types.ModuleType stub
    #    and logs debug when configure_qtwebengine_resource_paths fails.
    fake_site = tmp_path / "user_site"
    addon_dir = fake_site / "PySide6"
    addon_dir.mkdir(parents=True)

    fake_pyside = types.ModuleType("PySide6")
    fake_pyside.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PySide6", fake_pyside)

    fake_runtime = types.ModuleType("annolid.infrastructure.runtime")

    def _boom_webengine() -> None:
        raise RuntimeError("simulated webengine config failure")

    fake_runtime.configure_qtwebengine_resource_paths = _boom_webengine  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "annolid.infrastructure.runtime", fake_runtime)

    annolid_logger = logging.getLogger("annolid")
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    resolved_site = str(fake_site.resolve())
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            activated = ci.activate_user_runtime_site(fake_site)
        assert activated == fake_site
        assert str(addon_dir.resolve()) in fake_pyside.__path__
        assert any(
            "Unable to configure QtWebEngine resource paths" in rec.getMessage()
            for rec in caplog.records
        )
    finally:
        annolid_logger.propagate = prev_propagate
        while resolved_site in sys.path:
            sys.path.remove(resolved_site)

    # 4. _run_streaming_command streams lines & logs debug during forced kill on cancel.
    streamed: list[str] = []
    rc, out_text = ci._run_streaming_command(
        [sys.executable, "-c", "print('hello-wave8b')"],
        on_output=streamed.append,
        capability_name="pdf",
    )
    assert rc == 0
    assert "hello-wave8b" in out_text
    assert any("hello-wave8b" in line for line in streamed)

    class _FlakyStream:
        def __init__(self) -> None:
            self._emitted = False

        def readline(self) -> str:
            if not self._emitted:
                self._emitted = True
                return "line-before-cancel\n"
            return ""

        def close(self) -> None:
            raise OSError("simulated close error")

    class _StubbornProc:
        def __init__(self) -> None:
            self.stdout = _FlakyStream()
            self.killed = False

        def terminate(self) -> None:
            raise OSError("simulated terminate failure")

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            self.killed = True
            raise OSError("simulated kill failure")

        def poll(self) -> int | None:
            return None

    stubborn = _StubbornProc()
    cancel_ev = threading.Event()

    def _trigger_cancel_on_line(line: str) -> None:
        if "line-before-cancel" in line:
            cancel_ev.set()

    fake_popen_mod = types.SimpleNamespace(
        Popen=lambda *a, **kw: stubborn,
        PIPE=-1,
        STDOUT=-2,
        SubprocessError=subprocess.SubprocessError,
    )
    monkeypatch.setattr(capabilities, "subprocess", fake_popen_mod)
    caplog.clear()
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            with pytest.raises(capabilities.RuntimeInstallCancelledError):
                ci._run_streaming_command(
                    ["fake-installer"],
                    on_output=_trigger_cancel_on_line,
                    cancel_event=cancel_ev,
                    capability_name="pdf",
                )
    finally:
        annolid_logger.propagate = prev_propagate
    assert stubborn.killed is True
    log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Graceful termination of 'pdf' installer failed" in log_text
    assert "Failed to kill cancelled 'pdf' installer process" in log_text


def test_capabilities_installer_profile_stream_and_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.infrastructure import capabilities, capabilities_installer as ci

    # _guard_installable rejects auto_install=False
    with pytest.raises(RuntimeError, match="missing optional runtime packages"):
        ci._guard_installable("pdf", auto_install=False, find_spec=lambda _n: None)

    # install_profile_stream delegates through capabilities.install_capability_stream
    called: list[str] = []
    monkeypatch.setattr(
        capabilities,
        "install_capability_stream",
        lambda cap_name, **_kw: called.append(cap_name) or (f"pkg-{cap_name}",),
    )
    installed = ci.install_profile_stream("tracking")
    assert called == ["ml", "tracking", "cutie"]
    assert installed == ("pkg-ml", "pkg-tracking", "pkg-cutie")

    with pytest.raises(KeyError, match="Unknown install profile"):
        ci.install_profile_stream("nonexistent_profile")
