"""Optional runtime capability manager for lean and on-demand installations."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from importlib import metadata as importlib_metadata  # noqa: F401
from importlib import util as importlib_util
import os
from pathlib import Path
import platform
import shutil as shutil
import subprocess
import sys
import sysconfig
import threading
from typing import Callable

from annolid.infrastructure.capabilities_installer import (
    _build_smart_install_plan as _build_smart_install_plan,
    _execute_frozen_user_runtime_install as _execute_frozen_user_runtime_install,
    _find_matching_host_python as _find_matching_host_python,
    _find_uv_binary as _find_uv_binary,
    _frozen_bundled_constraints as _frozen_bundled_constraints,
    _guard_installable as _guard_installable,
    _install_command as _install_command,
    _installed_pyside6_version as _installed_pyside6_version,
    _pin_abi_sensitive_specs as _pin_abi_sensitive_specs,
    _probe_nvidia_smi as _probe_nvidia_smi,
    _register_capabilities_namespace as _register_installer_capabilities_namespace,
    _run_streaming_command as _run_streaming_command,
    activate_user_runtime_site as activate_user_runtime_site,
    can_install_in_frozen_user_runtime as can_install_in_frozen_user_runtime,
    detect_accelerator_summary as detect_accelerator_summary,
    install_capability_stream as install_capability_stream,
    install_profile_stream as install_profile_stream,
)
from annolid.infrastructure.capabilities_wheelhouse import (
    _FROZEN_BUNDLED_DIST_IMPORTS as _FROZEN_BUNDLED_DIST_IMPORTS,
    _base_bundled_distributions as _base_bundled_distributions,
    _dir_has_wheels as _dir_has_wheels,
    _evaluate_pep508_marker as _evaluate_pep508_marker,
    _extract_verified_wheel as _extract_verified_wheel,
    _install_wheels_from_wheelhouse_pure_python as _install_wheels_from_wheelhouse_pure_python,
    _normalize_dist_name as _normalize_dist_name,
    _read_wheel_requires_dist as _read_wheel_requires_dist,
    _register_capabilities_namespace as _register_wheelhouse_capabilities_namespace,
    _sha256_file as _sha256_file,
    _spec_dist_name as _spec_dist_name,
    _version_sort_key as _version_sort_key,
    _version_tuple_cmp as _version_tuple_cmp,
    _wheel_compatibility_rank as _wheel_compatibility_rank,
    export_wheelhouse_bundle as export_wheelhouse_bundle,
    resolve_wheelhouse_dir as resolve_wheelhouse_dir,
    verify_wheelhouse_bundle as verify_wheelhouse_bundle,
)

_register_installer_capabilities_namespace(globals())
_register_wheelhouse_capabilities_namespace(globals())


SpecFinder = Callable[[str], object | None]
OutputCallback = Callable[[str], None]

AUTO_INSTALL_OPTIONAL_DEPS_ENV = "ANNOLID_AUTO_INSTALL_OPTIONAL_DEPS"
NO_GPU_ENV = "ANNOLID_NO_GPU"
TORCH_INDEX_URL_ENV = "ANNOLID_TORCH_INDEX_URL"
WHEELHOUSE_ENV = "ANNOLID_WHEELHOUSE"
OFFLINE_ENV = "ANNOLID_OFFLINE"
USER_RUNTIME_DIR_ENV = "ANNOLID_USER_RUNTIME_DIR"
FROZEN_USER_RUNTIME_ENV = "ANNOLID_FROZEN_USER_RUNTIME"
WHEELHOUSE_MANIFEST_NAME = "wheelhouse-manifest.json"

PYTORCH_CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
PYTORCH_CUDA12_INDEX_URL = "https://download.pytorch.org/whl/cu124"
ONNXRUNTIME_CUDA12_EXTRA_INDEX_URL = (
    "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/"
    "onnxruntime-cuda-12/pypi/simple/"
)
INSTALL_DOCS_URL = "https://annolid.com/installation/"


class RuntimeInstallCancelledError(RuntimeError):
    """Raised when an on-demand runtime package installation is cancelled."""


@dataclass(frozen=True)
class RuntimeDependency:
    import_name: str
    package_spec: str
    alternative_imports: tuple[str, ...] = ()
    max_python_exclusive: tuple[int, int] | None = None

    def applies_to_current_python(
        self, version_info: tuple[int, int] | None = None
    ) -> bool:
        if self.max_python_exclusive is None:
            return True
        current = version_info or (sys.version_info.major, sys.version_info.minor)
        return current < self.max_python_exclusive


@dataclass(frozen=True)
class RuntimeCapability:
    name: str
    dependencies: tuple[RuntimeDependency, ...]
    package_specs: tuple[str, ...]
    docs_url: str
    description: str
    title: str = ""
    category: str = "general"
    approx_download_mb: int = 0

    @property
    def display_title(self) -> str:
        return self.title or self.name.replace("_", " ").title()

    @property
    def import_names(self) -> tuple[str, ...]:
        return tuple(dependency.import_name for dependency in self.dependencies)

    @property
    def install_command(self) -> str:
        return "python -m pip install " + " ".join(
            f'"{package}"' for package in self.package_specs
        )


@dataclass(frozen=True)
class CapabilityStatus:
    name: str
    available: bool
    missing_imports: tuple[str, ...]
    install_command: str
    docs_url: str
    description: str
    title: str = ""
    category: str = "general"
    approx_download_mb: int = 0
    missing_package_specs: tuple[str, ...] = ()

    @property
    def state(self) -> str:
        return "available" if self.available else "missing"


CAPABILITIES: dict[str, RuntimeCapability] = {
    "onnx": RuntimeCapability(
        name="onnx",
        title="ONNX Runtime",
        category="inference",
        approx_download_mb=45,
        dependencies=(RuntimeDependency("onnxruntime", "onnxruntime>=1.23.2"),),
        package_specs=("annolid[onnx]",),
        docs_url=INSTALL_DOCS_URL,
        description="ONNX Runtime for interactive SAM, TapNext, VideoMT, and OCRia-nano-1 OCR inference.",
    ),
    "ocr": RuntimeCapability(
        name="ocr",
        title="Local OCR (OCRia-nano-1)",
        category="inference",
        approx_download_mb=45,
        dependencies=(RuntimeDependency("onnxruntime", "onnxruntime>=1.23.2"),),
        package_specs=("annolid[onnx]",),
        docs_url=INSTALL_DOCS_URL,
        description="ONNX Runtime for local CPU OCR (llamaindex/OCRia-nano-1) across images, video frames, and PDFs.",
    ),
    "scientific": RuntimeCapability(
        name="scientific",
        title="Scientific & Clustering Tools",
        category="analysis",
        approx_download_mb=55,
        dependencies=(
            RuntimeDependency("scipy", "scipy>=1.5.2"),
            RuntimeDependency("sklearn", "scikit-learn>=1.7.2"),
            RuntimeDependency(
                "skimage",
                "scikit-image>=0.20.0",
                max_python_exclusive=(3, 15),
            ),
            RuntimeDependency("matplotlib", "matplotlib>=3.7.0"),
        ),
        package_specs=("annolid[scientific]",),
        docs_url=INSTALL_DOCS_URL,
        description="SciPy, scikit-learn, scikit-image, and Matplotlib for K-Means, PCA, morphology, and plots.",
    ),
    "webengine": RuntimeCapability(
        name="webengine",
        title="Embedded Web & 3D Viewers",
        category="gui",
        approx_download_mb=240,
        dependencies=(
            RuntimeDependency(
                "PySide6.QtWebChannel",
                "PySide6-Addons>=6.7.0",
                alternative_imports=(
                    "PyQt6.QtWebChannel",
                    "PyQt5.QtWebChannel",
                ),
            ),
            RuntimeDependency(
                "PySide6.QtWebEngineWidgets",
                "PySide6-WebEngine>=6.12.0",
                alternative_imports=(
                    "PyQt6.QtWebEngineWidgets",
                    "PyQt5.QtWebEngineWidgets",
                ),
            ),
        ),
        package_specs=("annolid[webengine]",),
        docs_url=INSTALL_DOCS_URL,
        description="Qt WebEngine add-ons for embedded PDF.js, Three.js 3D, and web dashboards.",
    ),
    "simulation": RuntimeCapability(
        name="simulation",
        title="3D Digital Twin Physics (MuJoCo)",
        category="3d",
        approx_download_mb=35,
        dependencies=(
            RuntimeDependency(
                "mujoco",
                "mujoco>=3.0.0",
                max_python_exclusive=(3, 15),
            ),
            RuntimeDependency("scipy", "scipy>=1.5.2"),
        ),
        package_specs=("annolid[simulation]",),
        docs_url=INSTALL_DOCS_URL,
        description=(
            "MuJoCo rigid-body & deformable-skin physics runtime for "
            "Mouse Digital Twins, Rat NCAP, and FlyBody behavioral assays."
        ),
    ),
    "ml": RuntimeCapability(
        name="ml",
        title="Core ML & Vision Backbones",
        category="models",
        approx_download_mb=850,
        dependencies=(
            RuntimeDependency("scipy", "scipy>=1.5.2"),
            RuntimeDependency("sklearn", "scikit-learn>=1.7.2"),
            RuntimeDependency("torch", "torch>=2.5.0"),
            RuntimeDependency("torchvision", "torchvision>=0.20.0"),
            RuntimeDependency("transformers", "transformers>=4.45.1"),
            RuntimeDependency("huggingface_hub", "huggingface-hub>=0.22.0"),
            RuntimeDependency("onnx", "onnx>=1.16.0"),
            RuntimeDependency("onnxruntime", "onnxruntime>=1.23.2"),
            RuntimeDependency("omegaconf", "omegaconf>=2.3.0"),
            RuntimeDependency("hydra", "hydra-core>=1.3.2"),
            RuntimeDependency("einops", "einops>=0.6.0"),
        ),
        package_specs=("annolid[ml]",),
        docs_url=INSTALL_DOCS_URL,
        description="General ML inference, DINOv3/Florence-2 backbones, and model tooling.",
    ),
    "tracking": RuntimeCapability(
        name="tracking",
        title="Multi-Animal Tracking",
        category="tracking",
        approx_download_mb=900,
        dependencies=(
            RuntimeDependency("cv2", "opencv-contrib-python>=4.1.2.30"),
            RuntimeDependency("scipy", "scipy>=1.5.2"),
            RuntimeDependency("sklearn", "scikit-learn>=1.7.2"),
            RuntimeDependency("torch", "torch>=2.5.0"),
            RuntimeDependency("torchvision", "torchvision>=0.20.0"),
            RuntimeDependency("omegaconf", "omegaconf>=2.3.0"),
            RuntimeDependency("hydra", "hydra-core>=1.3.2"),
            RuntimeDependency("einops", "einops>=0.6.0"),
            RuntimeDependency("onnx", "onnx>=1.16.0"),
            RuntimeDependency("onnxruntime", "onnxruntime>=1.23.2"),
            RuntimeDependency("ultralytics", "ultralytics>=8.4.0"),
            RuntimeDependency("lap", "lap"),
        ),
        package_specs=("annolid[tracking]",),
        docs_url=INSTALL_DOCS_URL,
        description="Common multi-animal tracking workstation runtime.",
    ),
    "cutie": RuntimeCapability(
        name="cutie",
        title="Cutie Video Segmentation",
        category="tracking",
        approx_download_mb=780,
        dependencies=(
            RuntimeDependency("cv2", "opencv-contrib-python>=4.1.2.30"),
            RuntimeDependency("torch", "torch>=2.5.0"),
            RuntimeDependency("torchvision", "torchvision>=0.20.0"),
            RuntimeDependency("omegaconf", "omegaconf>=2.3.0"),
            RuntimeDependency("hydra", "hydra-core>=1.3.2"),
            RuntimeDependency("PIL", "Pillow>=9.3.0"),
            RuntimeDependency("pycocotools", "pycocotools>=2.0.2"),
            RuntimeDependency("einops", "einops>=0.6.0"),
        ),
        package_specs=("annolid[cutie]",),
        docs_url=INSTALL_DOCS_URL,
        description="Cutie video object segmentation tracking runtime.",
    ),
    "sam3": RuntimeCapability(
        name="sam3",
        title="SAM 2 / SAM 3 Segmentation",
        category="segmentation",
        approx_download_mb=920,
        dependencies=(
            RuntimeDependency("cv2", "opencv-contrib-python>=4.1.2.30"),
            RuntimeDependency("torch", "torch>=2.5.0"),
            RuntimeDependency("torchvision", "torchvision>=0.20.0"),
            RuntimeDependency("scipy", "scipy>=1.5.2"),
            RuntimeDependency("iopath", "iopath>=0.1.9"),
            RuntimeDependency("ftfy", "ftfy>=6.1.1"),
            RuntimeDependency("tokenizers", "tokenizers"),
            RuntimeDependency("timm", "timm>=0.9.7"),
        ),
        package_specs=("annolid[sam3]",),
        docs_url=INSTALL_DOCS_URL,
        description="SAM3 promptable image and video segmentation runtime.",
    ),
    "countgd": RuntimeCapability(
        name="countgd",
        title="CountGD Dense Object Counting",
        category="models",
        approx_download_mb=850,
        dependencies=(
            RuntimeDependency("torch", "torch>=2.5.0"),
            RuntimeDependency("torchvision", "torchvision>=0.20.0"),
            RuntimeDependency("transformers", "transformers>=4.45.1"),
            RuntimeDependency("timm", "timm>=0.9.7"),
        ),
        package_specs=(
            "torch>=2.5.0",
            "torchvision>=0.20.0",
            "transformers>=4.45.1",
            "timm>=0.9.7",
        ),
        docs_url=INSTALL_DOCS_URL,
        description=(
            "CountGD multi-modal text and visual-exemplar dense counting "
            "and open-vocabulary detection runtime."
        ),
    ),
    "yolo": RuntimeCapability(
        name="yolo",
        title="YOLO / YOLOE Detection & Pose",
        category="models",
        approx_download_mb=820,
        dependencies=(
            RuntimeDependency("ultralytics", "ultralytics>=8.4.0"),
            RuntimeDependency("lap", "lap"),
        ),
        package_specs=("annolid[yolo]",),
        docs_url=INSTALL_DOCS_URL,
        description="YOLO/YOLOE detection, segmentation, pose, and training runtime.",
    ),
    "training": RuntimeCapability(
        name="training",
        title="Training Dashboards (TensorBoard)",
        category="training",
        approx_download_mb=35,
        dependencies=(RuntimeDependency("tensorboard", "tensorboard>=2.3.0"),),
        package_specs=("annolid[training]",),
        docs_url=INSTALL_DOCS_URL,
        description="TensorBoard training dashboards and embedding projector workflows.",
    ),
    "image_editing": RuntimeCapability(
        name="image_editing",
        title="DreamLite2 Image Editing",
        category="generative",
        approx_download_mb=1200,
        dependencies=(
            RuntimeDependency("torch", "torch>=2.5.0"),
            RuntimeDependency("diffusers", "diffusers>=0.36.0"),
            RuntimeDependency("transformers", "transformers>=5.16.1"),
            RuntimeDependency("safetensors", "safetensors>=0.4.0"),
            RuntimeDependency("huggingface_hub", "huggingface-hub>=0.22.0"),
        ),
        package_specs=("annolid[image_editing]",),
        docs_url=INSTALL_DOCS_URL,
        description=(
            "ByteDance/DreamLite2 hybrid DiT runtime for text-to-image, "
            "instruction-guided image editing, mask inpainting, and multi-reference composition."
        ),
    ),
    "image_editing_onnx": RuntimeCapability(
        name="image_editing_onnx",
        title="DreamLite2 ONNX Image Editing",
        category="generative",
        approx_download_mb=95,
        dependencies=(
            RuntimeDependency("onnxruntime", "onnxruntime>=1.23.2"),
            RuntimeDependency("tokenizers", "tokenizers"),
        ),
        package_specs=("onnxruntime>=1.23.2", "tokenizers"),
        docs_url=INSTALL_DOCS_URL,
        description=(
            "Lightweight zero-PyTorch ONNX Runtime backend for DreamLite2 canvas "
            "frame editing and inpainting (auto-downloads cached ONNX weights from GitHub Releases)."
        ),
    ),
    "embeddinggemma2_onnx": RuntimeCapability(
        name="embeddinggemma2_onnx",
        title="EmbeddingGemma 2 ONNX Search",
        category="models",
        approx_download_mb=270,
        dependencies=(
            RuntimeDependency("onnxruntime", "onnxruntime>=1.23.2"),
            RuntimeDependency("tokenizers", "tokenizers"),
            RuntimeDependency("huggingface_hub", "huggingface-hub>=0.22.0"),
        ),
        package_specs=("onnxruntime>=1.23.2", "tokenizers", "huggingface-hub>=0.22.0"),
        docs_url=INSTALL_DOCS_URL,
        description=(
            "Lightweight pure-ONNX multimodal EmbeddingGemma 2 runtime for "
            "text-to-frame, frame-to-frame, and clip behavior search."
        ),
    ),
    "qwen3_embedding": RuntimeCapability(
        name="qwen3_embedding",
        title="Qwen3 Multimodal Embeddings",
        category="models",
        approx_download_mb=850,
        dependencies=(
            RuntimeDependency("torch", "torch>=2.5.0"),
            RuntimeDependency("transformers", "transformers>=4.57.0"),
            RuntimeDependency("qwen_vl_utils", "qwen-vl-utils>=0.0.14"),
        ),
        package_specs=("annolid[qwen3_embedding]",),
        docs_url=INSTALL_DOCS_URL,
        description="Qwen3 multimodal vision-language embedding adapter runtime.",
    ),
    "mediapipe": RuntimeCapability(
        name="mediapipe",
        title="MediaPipe Landmarks",
        category="models",
        approx_download_mb=45,
        dependencies=(RuntimeDependency("mediapipe", "mediapipe>=0.10.0"),),
        package_specs=("annolid[mediapipe]",),
        docs_url=INSTALL_DOCS_URL,
        description="MediaPipe pose and landmark estimation runtime.",
    ),
    "cowtracker": RuntimeCapability(
        name="cowtracker",
        title="VGGT / 3D Reconstruction Weights",
        category="3d",
        approx_download_mb=15,
        dependencies=(RuntimeDependency("safetensors", "safetensors>=0.4.0"),),
        package_specs=("annolid[cowtracker]",),
        docs_url=INSTALL_DOCS_URL,
        description="Safetensors loader for VGGT / CowTracker 3D reconstruction.",
    ),
    "audio": RuntimeCapability(
        name="audio",
        title="Audio Recording & Spectrograms",
        category="audio",
        approx_download_mb=85,
        dependencies=(
            RuntimeDependency("sounddevice", "sounddevice>=0.4.6"),
            RuntimeDependency("librosa", "librosa>=0.10.1"),
            RuntimeDependency("numba", "numba>=0.60.0"),
        ),
        package_specs=("annolid[audio]",),
        docs_url=INSTALL_DOCS_URL,
        description="Voice recording, playback, and librosa audio feature extraction.",
    ),
    "text_to_speech": RuntimeCapability(
        name="text_to_speech",
        title="Text-to-Speech & PDF Narration",
        category="audio",
        approx_download_mb=120,
        dependencies=(
            RuntimeDependency("pocket_tts", "pocket-tts>=1.0.0"),
            RuntimeDependency("pymupdf", "pymupdf", alternative_imports=("fitz",)),
            RuntimeDependency("sounddevice", "sounddevice>=0.4.6"),
            RuntimeDependency("librosa", "librosa>=0.10.1"),
            RuntimeDependency("numba", "numba>=0.60.0"),
        ),
        package_specs=("annolid[text_to_speech]",),
        docs_url=INSTALL_DOCS_URL,
        description="Pocket-TTS local speech synthesis and PDF reader narration.",
    ),
    "neutts": RuntimeCapability(
        name="neutts",
        title="NeuTTS On-Device Speech & Voice Cloning",
        category="audio",
        approx_download_mb=35,
        dependencies=(
            RuntimeDependency(
                "neutts",
                "neutts",
                alternative_imports=("neuttsair",),
            ),
        ),
        package_specs=("neutts",),
        docs_url=INSTALL_DOCS_URL,
        description=(
            "Neuphonic NeuTTS on-device multilingual speech synthesis "
            "(9 languages) and instant voice cloning."
        ),
    ),
    "neutts_gguf": RuntimeCapability(
        name="neutts_gguf",
        title="NeuTTS GGUF Runtime (Air / Nano)",
        category="audio",
        approx_download_mb=85,
        dependencies=(
            RuntimeDependency(
                "neutts",
                "neutts",
                alternative_imports=("neuttsair",),
            ),
            RuntimeDependency("llama_cpp", "llama-cpp-python"),
        ),
        package_specs=("neutts[llama]",),
        docs_url=INSTALL_DOCS_URL,
        description=(
            "GGUF quantized backbone runtime (llama-cpp-python) for "
            "NeuTTS Air and NeuTTS Nano voice cloning."
        ),
    ),
    "pdf": RuntimeCapability(
        name="pdf",
        title="PDF Document Rendering",
        category="io",
        approx_download_mb=18,
        dependencies=(
            RuntimeDependency("pymupdf", "pymupdf", alternative_imports=("fitz",)),
        ),
        package_specs=("annolid[pdf]",),
        docs_url=INSTALL_DOCS_URL,
        description="PyMuPDF document rendering, page import, and vector extraction.",
    ),
    "ai_chat": RuntimeCapability(
        name="ai_chat",
        title="Cloud LLM Providers",
        category="agent",
        approx_download_mb=15,
        dependencies=(
            RuntimeDependency("openai", "openai>=1.40.0"),
            RuntimeDependency("anthropic", "anthropic>=0.49.0"),
        ),
        package_specs=("annolid[ai_chat]",),
        docs_url=INSTALL_DOCS_URL,
        description="OpenAI and Anthropic SDKs for hosted AI chat providers.",
    ),
    "bot": RuntimeCapability(
        name="bot",
        title="Annolid Bot & Channels",
        category="agent",
        approx_download_mb=180,
        dependencies=(
            RuntimeDependency("openai", "openai>=1.40.0"),
            RuntimeDependency("anthropic", "anthropic>=0.49.0"),
            RuntimeDependency("croniter", "croniter>=2.0.5"),
            RuntimeDependency("ddgs", "ddgs>=9.5.5,<10.0.0"),
            RuntimeDependency("scrapling", "scrapling>=0.2.96"),
            RuntimeDependency("mcp", "mcp>=1.0.0"),
            RuntimeDependency("websockets", "websockets>=12.0"),
            RuntimeDependency("playwright", "playwright>=1.45.0"),
            RuntimeDependency("qrcode", "qrcode>=7.4.2"),
            RuntimeDependency("googleapiclient", "google-api-python-client>=2.150.0"),
            RuntimeDependency("google.auth", "google-auth>=2.35.0"),
            RuntimeDependency("google_auth_oauthlib", "google-auth-oauthlib>=1.2.1"),
            RuntimeDependency("lancedb", "lancedb>=0.6.0"),
            RuntimeDependency("pyarrow", "pyarrow>=14.0.1"),
            RuntimeDependency("tantivy", "tantivy>=0.21.1"),
        ),
        package_specs=("annolid[bot]",),
        docs_url=INSTALL_DOCS_URL,
        description="Annolid Bot providers, channels, integrations, and memory.",
    ),
    "memory": RuntimeCapability(
        name="memory",
        title="Vector & Full-Text Memory",
        category="agent",
        approx_download_mb=110,
        dependencies=(
            RuntimeDependency("lancedb", "lancedb>=0.6.0"),
            RuntimeDependency("pyarrow", "pyarrow>=14.0.1"),
            RuntimeDependency("tantivy", "tantivy>=0.21.1"),
        ),
        package_specs=("annolid[memory]",),
        docs_url=INSTALL_DOCS_URL,
        description="LanceDB, PyArrow, and Tantivy fast local agent memory.",
    ),
    "large_image": RuntimeCapability(
        name="large_image",
        title="Whole-Slide & Pyramidal TIFF",
        category="io",
        approx_download_mb=45,
        dependencies=(
            RuntimeDependency("tifffile", "tifffile>=2024.8.30"),
            RuntimeDependency("pyvips", "pyvips>=2.2.3"),
            RuntimeDependency("openslide", "openslide-python>=1.3.1"),
        ),
        package_specs=("annolid[large_image]",),
        docs_url=INSTALL_DOCS_URL,
        description="Large TIFF, OME-TIFF, and whole-slide image streaming runtime.",
    ),
    "sleap": RuntimeCapability(
        name="sleap",
        title="SLEAP HDF5 Import",
        category="io",
        approx_download_mb=12,
        dependencies=(
            RuntimeDependency(
                "h5py",
                "h5py>=3.15.1",
                max_python_exclusive=(3, 15),
            ),
        ),
        package_specs=("annolid[sleap]",),
        docs_url=INSTALL_DOCS_URL,
        description="HDF5 (.slp / .h5) reader for SLEAP pose import.",
    ),
    "nwb": RuntimeCapability(
        name="nwb",
        title="NWB & ndx-pose Interoperability",
        category="io",
        approx_download_mb=35,
        dependencies=(
            RuntimeDependency("pynwb", "pynwb>=2.8.0"),
            RuntimeDependency("ndx_pose", "ndx-pose>=0.2.0"),
        ),
        package_specs=("annolid[nwb]",),
        docs_url=INSTALL_DOCS_URL,
        description="Neurodata Without Borders (NWB) + ndx-pose export and DANDI import runtime.",
    ),
    "remote_video": RuntimeCapability(
        name="remote_video",
        title="Remote Stream Video Decoding",
        category="io",
        approx_download_mb=25,
        dependencies=(
            RuntimeDependency(
                "ffpyplayer",
                "ffpyplayer>=4.5.0",
                max_python_exclusive=(3, 14),
            ),
        ),
        package_specs=("annolid[remote_video]",),
        docs_url=INSTALL_DOCS_URL,
        description="Network/remote video stream decoding runtime.",
    ),
    "realtime": RuntimeCapability(
        name="realtime",
        title="Realtime Hardware & ZeroMQ",
        category="hardware",
        approx_download_mb=12,
        dependencies=(
            RuntimeDependency("serial", "pyserial>=3.5"),
            RuntimeDependency("zmq", "pyzmq>=25.1.2"),
        ),
        package_specs=("annolid[realtime]",),
        docs_url=INSTALL_DOCS_URL,
        description="Serial and ZeroMQ closed-loop hardware control runtime.",
    ),
    "model_downloads": RuntimeCapability(
        name="model_downloads",
        title="Google Drive Checkpoint Downloader",
        category="utilities",
        approx_download_mb=5,
        dependencies=(RuntimeDependency("gdown", "gdown"),),
        package_specs=("annolid[model_downloads]",),
        docs_url=INSTALL_DOCS_URL,
        description="gdown helper for Google Drive hosted model checkpoints.",
    ),
}

INSTALL_PROFILES: dict[str, dict[str, object]] = {
    "minimal": {
        "capabilities": (),
        "extras": ("gui",),
        "description": "Fastest lean GUI & annotation shell; optional ML/tracking runtimes install on demand.",
    },
    "gui": {
        "capabilities": (),
        "extras": ("gui",),
        "description": "Default lean desktop GUI install; heavy ML/tracking/viewer packages install when first used.",
    },
    "tracking": {
        "capabilities": ("ml", "tracking", "cutie"),
        "extras": ("gui", "ml", "tracking", "cutie"),
        "description": "Pre-warms PyTorch, YOLO, ONNX, DINOv3, and Cutie multi-animal tracking runtimes upfront.",
    },
    "workstation": {
        "capabilities": (
            "ml",
            "tracking",
            "cutie",
            "sam3",
            "training",
            "webengine",
            "pdf",
        ),
        "extras": (
            "gui",
            "ml",
            "tracking",
            "cutie",
            "sam3",
            "training",
            "webengine",
            "pdf",
        ),
        "description": "Pre-warms tracking, SAM3 segmentation, TensorBoard dashboards, and embedded WebEngine/PDF viewers.",
    },
    "full": {
        "capabilities": tuple(sorted(CAPABILITIES)),
        "extras": ("gui", "all"),
        "description": "Installs every optional Annolid capability upfront.",
    },
}

_INSTALL_LOCKS_GUARD = threading.Lock()
_INSTALL_LOCKS: dict[str, threading.Lock] = {}
_INTERACTIVE_INSTALL_HANDLER: Callable[[str, str], tuple[str, ...] | None] | None = None


def set_interactive_install_handler(
    handler: Callable[[str, str], tuple[str, ...] | None] | None,
) -> None:
    """Register an optional UI-thread install handler (used by the Qt GUI)."""
    global _INTERACTIVE_INSTALL_HANDLER
    _INTERACTIVE_INSTALL_HANDLER = handler


def _capability_lock(key: str) -> threading.Lock:
    with _INSTALL_LOCKS_GUARD:
        lock = _INSTALL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INSTALL_LOCKS[key] = lock
        return lock


def _default_find_spec(import_name: str) -> object | None:
    try:
        return importlib_util.find_spec(import_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None


def list_capabilities() -> tuple[str, ...]:
    return tuple(sorted(CAPABILITIES))


def _dependency_satisfied(
    dependency: RuntimeDependency,
    *,
    finder: SpecFinder,
) -> bool:
    if finder(dependency.import_name) is not None:
        return True
    return any(finder(alt) is not None for alt in dependency.alternative_imports)


def _missing_dependencies(
    capability: RuntimeCapability,
    *,
    find_spec: SpecFinder | None = None,
) -> tuple[RuntimeDependency, ...]:
    if getattr(sys, "frozen", False) and find_spec is None:
        activate_user_runtime_site()
    finder = find_spec or _default_find_spec
    enforce_python_bounds = find_spec is None
    return tuple(
        dependency
        for dependency in capability.dependencies
        if (not enforce_python_bounds or dependency.applies_to_current_python())
        and not _dependency_satisfied(dependency, finder=finder)
    )


def check_capability(
    name: str, *, find_spec: SpecFinder | None = None
) -> CapabilityStatus:
    key = name.strip().lower()
    if key not in CAPABILITIES:
        known = ", ".join(list_capabilities())
        raise KeyError(
            f"Unknown runtime capability '{name}'. Known capabilities: {known}"
        )

    capability = CAPABILITIES[key]
    missing = _missing_dependencies(capability, find_spec=find_spec)
    return CapabilityStatus(
        name=capability.name,
        available=not missing,
        missing_imports=tuple(dependency.import_name for dependency in missing),
        install_command=capability.install_command,
        docs_url=capability.docs_url,
        description=capability.description,
        title=capability.display_title,
        category=capability.category,
        approx_download_mb=capability.approx_download_mb,
        missing_package_specs=tuple(dependency.package_spec for dependency in missing),
    )


def capability_status_dict(status: CapabilityStatus) -> dict[str, object]:
    return {
        "name": status.name,
        "title": status.title or status.name,
        "category": status.category,
        "state": status.state,
        "available": status.available,
        "approx_download_mb": status.approx_download_mb,
        "missing_imports": list(status.missing_imports),
        "missing_package_specs": list(status.missing_package_specs),
        "install_command": status.install_command,
        "docs_url": status.docs_url,
        "description": status.description,
    }


def capability_message(status: CapabilityStatus) -> str:
    if status.available:
        return f"{status.name}: available"
    missing = ", ".join(status.missing_imports)
    return (
        f"{status.name}: missing optional runtime packages ({missing}). "
        f"Install with: {status.install_command}. Docs: {status.docs_url}"
    )


def _auto_install_optional_deps_enabled(value: str | None = None) -> bool:
    raw = os.environ.get(AUTO_INSTALL_OPTIONAL_DEPS_ENV) if value is None else value
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _no_gpu_requested() -> bool:
    raw = os.environ.get(NO_GPU_ENV)
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _truthy_env(var_name: str) -> bool:
    raw = os.environ.get(var_name)
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_offline_mode(explicit: bool | None = None) -> bool:
    """Return True when network package index access is disabled."""
    if explicit is not None:
        return bool(explicit)
    return _truthy_env(OFFLINE_ENV)


def frozen_user_runtime_enabled() -> bool:
    """Return True unless isolated user-space runtime extensions are disabled."""
    raw = os.environ.get(FROZEN_USER_RUNTIME_ENV)
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _frozen_install_opted_in(allow_frozen_user_runtime: bool) -> bool:
    if not frozen_user_runtime_enabled():
        return False
    if allow_frozen_user_runtime:
        return True
    return _truthy_env(FROZEN_USER_RUNTIME_ENV)


def user_runtime_abi_slug() -> str:
    """Return an ABI-isolated slug for user-installed runtime extensions."""
    arch = (platform.machine() or "unknown").strip().lower()
    gil_suffix = "t" if bool(sysconfig.get_config_var("Py_GIL_DISABLED")) else ""
    return (
        f"py{sys.version_info.major}.{sys.version_info.minor}{gil_suffix}"
        f"-{sys.platform}-{arch}"
    )


def user_runtime_site_dir() -> Path:
    """Return the isolated user-space site-packages path (never inside app bundles)."""
    override = (os.environ.get(USER_RUNTIME_DIR_ENV) or "").strip()
    base = (
        Path(override).expanduser()
        if override
        else Path.home() / ".annolid" / "runtime"
    )
    return base / user_runtime_abi_slug() / "site-packages"


def ensure_capability(
    name: str,
    *,
    reason: str = "",
    auto_install: bool | None = None,
    wheelhouse: str | os.PathLike[str] | None = None,
    offline: bool | None = None,
    allow_frozen_user_runtime: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
    find_spec: SpecFinder | None = None,
) -> tuple[str, ...]:
    """Ensure an optional runtime exists, installing missing packages on first use.

    Returns the package specs installed during this call. Frozen desktop bundles
    never mutate the bundled application directory; unless user-space runtime
    installation is explicitly invoked (GUI prompt or ``ANNOLID_FROZEN_USER_RUNTIME=1``),
    headless calls fail fast with an actionable install command.
    """
    key = name.strip().lower()
    if key not in CAPABILITIES:
        known = ", ".join(list_capabilities())
        raise KeyError(
            f"Unknown runtime capability '{name}'. Known capabilities: {known}"
        )
    capability = CAPABILITIES[key]

    if getattr(sys, "frozen", False) and find_spec is None:
        activate_user_runtime_site()

    if (
        runner is None
        and find_spec is None
        and auto_install is not False
        and _INTERACTIVE_INSTALL_HANDLER is not None
        and (not getattr(sys, "frozen", False) or frozen_user_runtime_enabled())
        and _auto_install_optional_deps_enabled()
        and _missing_dependencies(capability)
    ):
        handled = _INTERACTIVE_INSTALL_HANDLER(key, reason)
        if handled is not None:
            return handled

    with _capability_lock(key):
        missing = _missing_dependencies(capability, find_spec=find_spec)
        if not missing:
            return ()

        status = _guard_installable(
            key,
            auto_install=auto_install,
            find_spec=find_spec,
            allow_frozen_user_runtime=allow_frozen_user_runtime,
        )

        # Preserve deterministic single-command injection contract for callers/tests
        # that pass an explicit subprocess runner.
        if runner is not None:
            wh_dir = resolve_wheelhouse_dir(wheelhouse)
            package_specs = tuple(dependency.package_spec for dependency in missing)
            command = _install_command(
                package_specs,
                wheelhouse_dir=wh_dir,
                offline=is_offline_mode(offline),
            )
            completed = runner(command, check=False, capture_output=True, text=True)
            if completed.returncode != 0:
                stderr = str(getattr(completed, "stderr", "") or "").strip()
                detail = f"\n\npip output:\n{stderr}" if stderr else ""
                raise RuntimeError(capability_message(status) + detail)

            importlib.invalidate_caches()
            still_missing = _missing_dependencies(capability, find_spec=find_spec)
            if still_missing:
                refreshed = check_capability(key, find_spec=find_spec)
                raise RuntimeError(capability_message(refreshed))
            return package_specs

        if getattr(sys, "frozen", False):
            effective_specs = _execute_frozen_user_runtime_install(
                missing,
                key=key,
                status=status,
                wheelhouse=wheelhouse,
                offline=offline,
            )
            importlib.invalidate_caches()
            still_missing = _missing_dependencies(capability, find_spec=find_spec)
            if still_missing:
                refreshed = check_capability(key, find_spec=find_spec)
                raise RuntimeError(capability_message(refreshed))
            return effective_specs

        wh_dir = resolve_wheelhouse_dir(wheelhouse)
        if wh_dir is not None and (wh_dir / WHEELHOUSE_MANIFEST_NAME).is_file():
            verify_wheelhouse_bundle(wh_dir)
        effective_specs, steps = _build_smart_install_plan(
            missing,
            wheelhouse=wh_dir,
            offline=offline,
        )
        reason_suffix = f" for {reason.strip()}" if str(reason or "").strip() else ""
        print(
            f"[annolid] Installing optional '{key}' runtime packages{reason_suffix} "
            f"({', '.join(effective_specs)})...",
            file=sys.stderr,
        )
        for primary_cmd, fallback_cmd in steps:
            try:
                completed = subprocess.run(
                    primary_cmd,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=900,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    capability_message(status)
                    + "\n\npip timed out after 900s while installing optional packages."
                ) from exc
            if completed.returncode != 0 and fallback_cmd is not None:
                try:
                    completed = subprocess.run(
                        fallback_cmd,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=900,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError(
                        capability_message(status)
                        + "\n\npip fallback timed out after 900s while installing optional packages."
                    ) from exc
            if completed.returncode != 0:
                stderr = str(
                    getattr(completed, "stderr", "")
                    or getattr(completed, "stdout", "")
                    or ""
                ).strip()
                detail = f"\n\npip output:\n{stderr}" if stderr else ""
                raise RuntimeError(capability_message(status) + detail)

        importlib.invalidate_caches()
        still_missing = _missing_dependencies(capability, find_spec=find_spec)
        if still_missing:
            refreshed = check_capability(key, find_spec=find_spec)
            raise RuntimeError(capability_message(refreshed))

        return effective_specs


def format_capability_report(
    names: tuple[str, ...] | None = None, *, find_spec: SpecFinder | None = None
) -> str:
    selected = names or list_capabilities()
    return "\n".join(
        capability_message(check_capability(name, find_spec=find_spec))
        for name in selected
    )


__all__ = [
    "AUTO_INSTALL_OPTIONAL_DEPS_ENV",
    "CAPABILITIES",
    "CapabilityStatus",
    "FROZEN_USER_RUNTIME_ENV",
    "INSTALL_PROFILES",
    "NO_GPU_ENV",
    "OFFLINE_ENV",
    "RuntimeCapability",
    "RuntimeDependency",
    "RuntimeInstallCancelledError",
    "TORCH_INDEX_URL_ENV",
    "USER_RUNTIME_DIR_ENV",
    "WHEELHOUSE_ENV",
    "WHEELHOUSE_MANIFEST_NAME",
    "activate_user_runtime_site",
    "can_install_in_frozen_user_runtime",
    "capability_message",
    "capability_status_dict",
    "check_capability",
    "detect_accelerator_summary",
    "ensure_capability",
    "export_wheelhouse_bundle",
    "format_capability_report",
    "frozen_user_runtime_enabled",
    "install_capability_stream",
    "install_profile_stream",
    "is_offline_mode",
    "list_capabilities",
    "resolve_wheelhouse_dir",
    "set_interactive_install_handler",
    "user_runtime_abi_slug",
    "user_runtime_site_dir",
    "verify_wheelhouse_bundle",
]
