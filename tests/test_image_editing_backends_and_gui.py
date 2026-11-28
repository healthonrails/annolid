from __future__ import annotations

import base64
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, List

import numpy as np
from PIL import Image
import pytest
from qtpy import QtCore, QtGui, QtWidgets

from annolid.engine.cli import main as annolid_run
from annolid.gui.mixins.media_workflow_mixin import MediaWorkflowMixin
from annolid.gui.mixins.window_lifecycle_mixin import WindowLifecycleMixin
from annolid.gui.widgets.image_editing_widget import (
    ImageEditingConfig,
    ImageEditingDockWidget,
    ImageEditingWidget,
)
from annolid.image_editing import (
    BackendNotAvailableError,
    ExternalCommandError,
    ImageEditingError,
    ImageEditRequest,
    ImageEditResult,
    InvalidRequestError,
    StableDiffusionCppPreset,
    align_size_to_multiple,
    composite_inpaint_result,
    create_backend,
    get_stable_diffusion_cpp_preset,
    list_backends,
    list_stable_diffusion_cpp_presets,
    mask_to_openai_rgba_png,
    pil_to_png_bytes,
    prepare_edit_mask,
    register_backend,
    register_stable_diffusion_cpp_preset,
    resolve_auto_backend,
    unregister_backend,
)
from annolid.image_editing.backends import (
    DiffusersBackend,
    ImageEditingBackend,
    OpenAICompatImageBackend,
    OpenCVInpaintBackend,
    PillowBackend,
    StableDiffusionCppBackend,
)
from annolid.image_editing.backends.diffusers_backend import _resolve_dtype


# ---------------------------------------------------------------------------
# Request validation & mask preprocessing
# ---------------------------------------------------------------------------


def test_request_validation_supports_zero_cfg_and_validates_bounds() -> None:
    req = ImageEditRequest(
        mode="text_to_image",
        prompt="studio photo",
        cfg_scale=0.0,
        strength=0.0,
        mask_dilate=3,
        mask_feather=2,
    )
    assert req.cfg_scale == 0.0
    assert req.strength == 0.0

    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="x", cfg_scale=-0.1)
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="x", strength=1.5)
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="x", mask_dilate=-1)
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="x", mask_feather=-1)


def test_mask_utils_prepare_composite_and_openai_rgba() -> None:
    assert align_size_to_multiple(515, 509, multiple=8) == (512, 512)

    raw_mask = Image.new("L", (40, 40), 0)
    raw_arr = np.asarray(raw_mask).copy()
    raw_arr[15:25, 15:25] = 255
    mask_img = Image.fromarray(raw_arr, mode="L")

    dilated = prepare_edit_mask(mask_img, (40, 40), dilate_px=2, feather_px=0)
    dilated_arr = np.asarray(dilated)
    assert dilated_arr[13, 20] == 255  # expanded by 2 px
    assert dilated_arr[0, 0] == 0

    feathered = prepare_edit_mask(mask_img, (40, 40), dilate_px=0, feather_px=2)
    f_arr = np.asarray(feathered)
    assert np.any((f_arr > 0) & (f_arr < 255))

    orig = Image.new("RGB", (40, 40), (20, 40, 200))
    edited = Image.new("RGB", (40, 40), (220, 30, 10))
    comp = composite_inpaint_result(orig, edited, mask_img)
    assert comp.getpixel((0, 0)) == (20, 40, 200)
    assert comp.getpixel((20, 20)) == (220, 30, 10)

    rgba_bytes = mask_to_openai_rgba_png(mask_img)
    with Image.open(io.BytesIO(rgba_bytes)) as rgba:
        assert rgba.mode == "RGBA"
        assert rgba.getpixel((20, 20))[3] == 0  # white edit region -> transparent
        assert rgba.getpixel((0, 0))[3] == 255  # black keep region -> opaque


# ---------------------------------------------------------------------------
# Model-agnostic factory, auto-selection & preset registry
# ---------------------------------------------------------------------------


def test_factory_custom_backend_registry_and_model_agnostic_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANNOLID_IMAGE_EDIT_MODEL_ID", raising=False)
    monkeypatch.delenv("ANNOLID_IMAGE_EDIT_API_MODEL", raising=False)

    assert {"opencv", "diffusers", "sdcpp", "openai_compat", "pillow"}.issubset(
        set(list_backends())
    )

    # Auto backend defaults to zero-ML opencv when no specific model is configured.
    assert resolve_auto_backend() == "opencv"
    assert (
        resolve_auto_backend(
            api_model="my-custom-model", api_base_url="http://localhost:8080/v1"
        )
        == "openai_compat"
    )

    # Diffusers requires an explicit model_id (no hidden single-model lock-in).
    with pytest.raises(ValueError, match="diffusers_model_id is required"):
        create_backend("diffusers")

    class _CustomBackend(ImageEditingBackend):
        name = "custom_plugin"

        def run(self, request: ImageEditRequest) -> ImageEditResult:
            return ImageEditResult(
                images=[Image.new("RGB", (request.width, request.height), (1, 2, 3))],
                meta={"backend": self.name},
            )

    register_backend("custom_plugin", lambda **_kw: _CustomBackend())
    try:
        assert "custom_plugin" in list_backends()
        be = create_backend("custom_plugin")
        res = be.run(
            ImageEditRequest(mode="text_to_image", prompt="test", width=16, height=16)
        )
        assert res.images[0].getpixel((0, 0)) == (1, 2, 3)
    finally:
        unregister_backend("custom_plugin")


def test_presets_registry_multi_family_and_custom_registration() -> None:
    presets = list_stable_diffusion_cpp_presets()
    assert "flux1-schnell-gguf" in presets
    assert "sdxl-turbo" in presets
    assert "qwen-image-2512-gguf" in presets

    flux = get_stable_diffusion_cpp_preset("flux1-schnell-gguf", quant="Q4-K-M")
    assert flux.family == "flux"
    assert flux.clip_l_filename == "clip_l.safetensors"
    assert flux.t5xxl_filename is not None
    assert "Q4_K_M" in (flux.diffusion_filename or "")

    sdxl = get_stable_diffusion_cpp_preset("sdxl-turbo")
    assert sdxl.family == "sdxl"
    assert sdxl.model_filename is not None
    assert sdxl.diffusion_filename is None

    register_stable_diffusion_cpp_preset(
        "test-custom-model",
        lambda: StableDiffusionCppPreset(
            name="test-custom-model",
            description="Custom monolithic test preset",
            family="custom",
            model_repo_id="org/custom",
            model_filename="custom.safetensors",
        ),
    )
    custom = get_stable_diffusion_cpp_preset("test-custom-model")
    assert custom.model_filename == "custom.safetensors"


# ---------------------------------------------------------------------------
# Zero-ML OpenCV backend & improved Pillow backend
# ---------------------------------------------------------------------------


def test_opencv_backend_real_inpaint_filters_and_color_transfer() -> None:
    backend = OpenCVInpaintBackend(inpaint_method="telea", inpaint_radius=5.0)

    # 1. Object removal inpaint: bright red square on uniform blue background.
    base = Image.new("RGB", (64, 64), (20, 60, 210))
    arr = np.asarray(base).copy()
    arr[24:40, 24:40] = (240, 20, 20)
    init = Image.fromarray(arr, mode="RGB")

    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[24:40, 24:40] = 255
    mask = Image.fromarray(mask_arr, mode="L")

    for method_prompt in ("remove red object", "remove spot navier-stokes"):
        res = backend.run(
            ImageEditRequest(
                mode="inpaint",
                prompt=method_prompt,
                width=64,
                height=64,
                init_image=init,
                mask_image=mask,
                mask_dilate=1,
            )
        )
        out = res.images[0]
        # Outside mask is preserved identically.
        assert out.getpixel((2, 2)) == (20, 60, 210)
        # Center of removed red square is filled with surrounding blue.
        r, g, b = out.getpixel((32, 32))
        assert b > 170 and r < 60

    # 2. Mask-scoped local filter edit ("invert") touches only masked pixels.
    inv_res = backend.run(
        ImageEditRequest(
            mode="inpaint",
            prompt="invert masked region",
            width=64,
            height=64,
            init_image=base,
            mask_image=mask,
            strength=1.0,
        )
    )
    assert inv_res.images[0].getpixel((2, 2)) == (20, 60, 210)
    assert inv_res.images[0].getpixel((32, 32)) == (235, 195, 45)

    # 3. img2img with strength=0.0 returns original unchanged.
    noop = backend.run(
        ImageEditRequest(
            mode="image_to_image",
            prompt="invert",
            width=64,
            height=64,
            init_image=base,
            strength=0.0,
        )
    )
    assert noop.images[0].getpixel((10, 10)) == (20, 60, 210)

    # 4. Reference image color transfer shifts mean color toward reference.
    warm_ref = Image.new("RGB", (64, 64), (210, 140, 40))
    ref_res = backend.run(
        ImageEditRequest(
            mode="ref_image_edit",
            prompt="match lighting",
            width=64,
            height=64,
            init_image=base,
            ref_images=[warm_ref],
            strength=1.0,
        )
    )
    tr, tg, tb = ref_res.images[0].getpixel((32, 32))
    assert tr > tb

    # 5. Seeded text_to_image is deterministic.
    t1 = backend.run(
        ImageEditRequest(mode="text_to_image", prompt="bg", width=32, height=24, seed=7)
    )
    t2 = backend.run(
        ImageEditRequest(mode="text_to_image", prompt="bg", width=32, height=24, seed=7)
    )
    assert np.array_equal(np.asarray(t1.images[0]), np.asarray(t2.images[0]))


def test_pillow_backend_inpaint_respects_mask_and_ref_edit() -> None:
    backend = PillowBackend()
    base = Image.new("RGB", (32, 32), (10, 20, 30))
    mask_arr = np.zeros((32, 32), dtype=np.uint8)
    mask_arr[10:20, 10:20] = 255
    mask = Image.fromarray(mask_arr, mode="L")

    res = backend.run(
        ImageEditRequest(
            mode="inpaint",
            prompt="invert",
            width=32,
            height=32,
            init_image=base,
            mask_image=mask,
            strength=1.0,
        )
    )
    assert res.images[0].getpixel((0, 0)) == (10, 20, 30)
    assert res.images[0].getpixel((15, 15)) == (245, 235, 225)

    ref_res = backend.run(
        ImageEditRequest(
            mode="ref_image_edit",
            prompt="invert",
            width=32,
            height=32,
            ref_images=[base],
        )
    )
    assert ref_res.images[0].size == (32, 32)


# ---------------------------------------------------------------------------
# Model-agnostic DiffusersBackend (AutoPipeline + from_pipe + inference_mode)
# ---------------------------------------------------------------------------


def test_diffusers_backend_auto_pipeline_from_pipe_strength_and_ref_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_events: List[str] = []
    call_records: List[dict[str, Any]] = []
    inference_mode_active: List[bool] = []

    class _FakePipe:
        def __init__(self, kind: str) -> None:
            self.kind = kind
            self.device = "cpu"
            self._interrupt = False

        def to(self, device: str):
            self.device = device
            return self

        def set_progress_bar_config(self, **_kw):
            pass

        def enable_attention_slicing(self):
            pass

        def enable_vae_slicing(self):
            pass

        def __call__(
            self,
            prompt: str,
            height: int = 32,
            width: int = 32,
            num_inference_steps: int = 10,
            guidance_scale: float = 5.0,
            negative_prompt: str | None = None,
            image=None,
            mask_image=None,
            strength: float | None = None,
            ref_images=None,
            generator=None,
            num_images_per_prompt: int = 1,
            callback_on_step_end=None,
        ):
            call_records.append(
                {
                    "kind": self.kind,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "image": image,
                    "mask_image": mask_image,
                    "strength": strength,
                    "ref_images": ref_images,
                    "guidance_scale": guidance_scale,
                }
            )
            if callback_on_step_end is not None:
                callback_on_step_end(self, 0, 0, {})
            return SimpleNamespace(
                images=[Image.new("RGB", (width, height), (200, 10, 10))]
            )

    def _make_loader(kind: str):
        class _Loader:
            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs):
                load_events.append(f"{kind}.from_pretrained:{model_id}")
                return _FakePipe(kind)

            @classmethod
            def from_pipe(cls, existing):
                load_events.append(f"{kind}.from_pipe:{existing.kind}")
                return _FakePipe(kind)

            @classmethod
            def from_single_file(cls, path: str, **kwargs):
                load_events.append(f"{kind}.from_single_file:{path}")
                return _FakePipe(kind)

        return _Loader

    fake_diffusers = ModuleType("diffusers")
    fake_diffusers.AutoPipelineForText2Image = _make_loader("t2i")
    fake_diffusers.AutoPipelineForImage2Image = _make_loader("i2i")
    fake_diffusers.AutoPipelineForInpainting = _make_loader("inpaint")
    fake_diffusers.DiffusionPipeline = _make_loader("generic")

    class _FakeInferenceMode:
        def __enter__(self):
            inference_mode_active.append(True)

        def __exit__(self, *args):
            pass

    class _FakeGenerator:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device

        def manual_seed(self, seed: int):
            self.seed = seed
            return self

    fake_torch = ModuleType("torch")
    fake_torch.float32 = "fp32"
    fake_torch.float16 = "fp16"
    fake_torch.bfloat16 = "bf16"
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
        empty_cache=lambda: None,
    )
    fake_torch.backends = SimpleNamespace(
        mps=SimpleNamespace(is_available=lambda: False)
    )
    fake_torch.Generator = _FakeGenerator
    fake_torch.inference_mode = lambda: _FakeInferenceMode()

    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    backend = DiffusersBackend(
        model_id="any-org/any-model", device="cpu", dtype="float32"
    )

    # 1. Text-to-image loads via AutoPipelineForText2Image (no empty negative_prompt).
    res1 = backend.run(
        ImageEditRequest(
            mode="text_to_image", prompt="lab arena", width=32, height=32, cfg_scale=0.0
        )
    )
    assert res1.meta["model_id"] == "any-org/any-model"
    assert load_events == ["t2i.from_pretrained:any-org/any-model"]
    assert call_records[-1]["negative_prompt"] is None
    assert call_records[-1]["guidance_scale"] == 0.0
    assert inference_mode_active == [True]

    # 2. Switching to inpaint reuses weights via zero-copy from_pipe() + passes strength + composites mask!
    init = Image.new("RGB", (32, 32), (10, 20, 200))
    mask_arr = np.zeros((32, 32), dtype=np.uint8)
    mask_arr[8:24, 8:24] = 255
    mask = Image.fromarray(mask_arr, mode="L")
    res2 = backend.run(
        ImageEditRequest(
            mode="inpaint",
            prompt="replace object",
            width=32,
            height=32,
            init_image=init,
            mask_image=mask,
            strength=0.6,
            preserve_unmasked=True,
        )
    )
    assert load_events[-1] == "inpaint.from_pipe:t2i"
    assert call_records[-1]["strength"] == pytest.approx(0.6)
    assert call_records[-1]["mask_image"] is not None
    # Unmasked corner preserved bit-for-bit, masked center takes edited color.
    assert res2.images[0].getpixel((0, 0)) == (10, 20, 200)
    assert res2.images[0].getpixel((16, 16)) == (200, 10, 10)

    # 3. ref_image_edit forwards reference images properly.
    ref1 = Image.new("RGB", (32, 32), (1, 2, 3))
    ref2 = Image.new("RGB", (32, 32), (4, 5, 6))
    backend.run(
        ImageEditRequest(
            mode="ref_image_edit",
            prompt="combine references",
            width=32,
            height=32,
            ref_images=[ref1, ref2],
        )
    )
    assert len(call_records[-1]["ref_images"]) == 2
    assert isinstance(call_records[-1]["image"], list)

    # 4. Unload releases all cached mode pipelines.
    backend.unload()
    assert backend._pipes == {}
    assert backend._pipe is None


def test_diffusers_single_file_and_cuda_dtype_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "custom_model.safetensors"
    ckpt.write_bytes(b"weights")
    single_file_called: List[str] = []

    class _Loader:
        @classmethod
        def from_single_file(cls, path: str, **kwargs):
            single_file_called.append(path)
            return SimpleNamespace(
                to=lambda d: None,
                __call__=lambda prompt, **kw: SimpleNamespace(
                    images=[Image.new("RGB", (16, 16), (0, 0, 0))]
                ),
            )

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise AssertionError("Should load via from_single_file for .safetensors")

    fake_diffusers = ModuleType("diffusers")
    fake_diffusers.AutoPipelineForText2Image = _Loader
    fake_diffusers.DiffusionPipeline = _Loader

    fake_torch = ModuleType("torch")
    fake_torch.float32 = "fp32"
    fake_torch.float16 = "fp16"
    fake_torch.bfloat16 = "bf16"
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: False,
    )
    fake_torch.backends = SimpleNamespace(
        mps=SimpleNamespace(is_available=lambda: False)
    )
    fake_torch.inference_mode = contextlib.nullcontext

    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # CUDA without bf16 support cleanly selects float16 instead of bfloat16.
    assert _resolve_dtype("auto", device="cuda") == "float16"

    be = DiffusersBackend(model_id=str(ckpt), device="cpu", dtype="float32")
    be.run(ImageEditRequest(mode="text_to_image", prompt="test", width=16, height=16))
    assert single_file_called == [str(ckpt)]


# ---------------------------------------------------------------------------
# Model-agnostic StableDiffusionCppBackend
# ---------------------------------------------------------------------------


def test_sdcpp_monolithic_flux_split_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_cli = tmp_path / "sd-cli"
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
    model = tmp_path / "sdxl.safetensors"
    model.write_bytes(b"m")
    diff = tmp_path / "flux.gguf"
    diff.write_bytes(b"d")
    vae = tmp_path / "ae.safetensors"
    vae.write_bytes(b"v")
    clip_l = tmp_path / "clip_l.safetensors"
    clip_l.write_bytes(b"c")
    t5 = tmp_path / "t5xxl.gguf"
    t5.write_bytes(b"t")

    # Monolithic checkpoint needs neither --diffusion-model nor --llm.
    mono = StableDiffusionCppBackend(sd_cli_path=str(fake_cli), model_path=str(model))
    mono_args = mono._build_context_args()
    assert "--model" in mono_args
    assert "--llm" not in mono_args

    # FLUX-style split encoders work without --llm.
    flux = StableDiffusionCppBackend(
        sd_cli_path=str(fake_cli),
        diffusion_model_path=str(diff),
        vae_path=str(vae),
        clip_l_path=str(clip_l),
        t5xxl_path=str(t5),
    )
    flux_args = flux._build_context_args()
    assert "--diffusion-model" in flux_args
    assert "--clip_l" in flux_args
    assert "--t5xxl" in flux_args
    assert "--llm" not in flux_args

    # Timeout raises ExternalCommandError cleanly and kills child process.
    killed: List[bool] = []

    class _HangingPopen:
        returncode = -9

        def __init__(self, *args, **kwargs) -> None:
            pass

        def communicate(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd=["sd-cli"], timeout=timeout)
            return ("", "killed")

        def kill(self) -> None:
            killed.append(True)

        def poll(self):
            return None

    monkeypatch.setattr(subprocess, "Popen", _HangingPopen)
    mono_timeout = StableDiffusionCppBackend(
        sd_cli_path=str(fake_cli), model_path=str(model), timeout_s=0.1
    )
    with pytest.raises(ExternalCommandError, match="timed out"):
        mono_timeout.run(
            ImageEditRequest(mode="text_to_image", prompt="test", width=32, height=32)
        )
    assert killed == [True]


# ---------------------------------------------------------------------------
# Vendor-agnostic OpenAI-compatible HTTP API backend
# ---------------------------------------------------------------------------


def test_openai_compat_backend_t2i_edits_and_security(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # 1. Rejects non-HTTP URL schemes.
    bad = OpenAICompatImageBackend(model="any-model", base_url="file:///etc/passwd")
    with pytest.raises(ImageEditingError, match="only http:// and https://"):
        bad.run(
            ImageEditRequest(mode="text_to_image", prompt="hi", width=32, height=32)
        )

    # 2. Remote endpoint without API key raises BackendNotAvailableError.
    no_key = OpenAICompatImageBackend(
        model="any-model",
        base_url="https://api.example.com/v1",
        api_key="",
        api_key_env="MISSING_ENV_VAR",
    )
    monkeypatch.setattr(
        "annolid.image_editing.backends.openai_compat_backend._resolve_api_key",
        lambda *_a, **_kw: "",
    )
    with pytest.raises(BackendNotAvailableError, match="API key missing"):
        no_key.run(
            ImageEditRequest(mode="text_to_image", prompt="hi", width=32, height=32)
        )

    # 3. Local server works without API key and sends JSON for T2I & multipart for inpaint.
    captured_requests: List[tuple[str, str, bytes]] = []
    out_png = pil_to_png_bytes(Image.new("RGB", (32, 32), (250, 20, 20)))
    fake_json = json.dumps(
        {"data": [{"b64_json": base64.b64encode(out_png).decode("ascii")}]}
    ).encode("utf-8")

    def _fake_http_post(
        self, url: str, *, body: bytes, headers: dict[str, str]
    ) -> bytes:
        captured_requests.append((url, headers.get("Content-Type", ""), body))
        return fake_json

    monkeypatch.setattr(OpenAICompatImageBackend, "_http_post", _fake_http_post)

    local_api = OpenAICompatImageBackend(
        model="flux-dev-local",
        base_url="http://localhost:8080/v1",
    )
    t2i_res = local_api.run(
        ImageEditRequest(mode="text_to_image", prompt="arena", width=32, height=32)
    )
    assert t2i_res.images[0].getpixel((5, 5)) == (250, 20, 20)
    assert captured_requests[0][0] == "http://localhost:8080/v1/images/generations"
    assert "application/json" in captured_requests[0][1]
    assert "api_key" not in t2i_res.meta

    # Inpaint sends multipart/form-data to /images/edits and respects preserve_unmasked.
    init = Image.new("RGB", (32, 32), (10, 20, 200))
    mask_arr = np.zeros((32, 32), dtype=np.uint8)
    mask_arr[10:22, 10:22] = 255
    mask = Image.fromarray(mask_arr, mode="L")

    edit_res = local_api.run(
        ImageEditRequest(
            mode="inpaint",
            prompt="replace center",
            width=32,
            height=32,
            init_image=init,
            mask_image=mask,
            preserve_unmasked=True,
        )
    )
    assert captured_requests[1][0] == "http://localhost:8080/v1/images/edits"
    assert "multipart/form-data" in captured_requests[1][1]
    assert b'name="mask"' in captured_requests[1][2]
    assert edit_res.images[0].getpixel((0, 0)) == (10, 20, 200)
    assert edit_res.images[0].getpixel((16, 16)) == (250, 20, 20)


# ---------------------------------------------------------------------------
# CLI end-to-end model-agnostic tests
# ---------------------------------------------------------------------------


def test_cli_list_backends_presets_and_auto_opencv_inpaint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_be = annolid_run(["predict", "image-edit", "--list-backends"])
    assert rc_be == 0
    be_json = json.loads(capsys.readouterr().out)
    assert "opencv" in be_json["backends"]
    assert "openai_compat" in be_json["backends"]

    rc_pr = annolid_run(["predict", "image-edit", "--list-presets"])
    assert rc_pr == 0
    pr_json = json.loads(capsys.readouterr().out)
    names = {item["name"] for item in pr_json["presets"]}
    assert {"flux1-schnell-gguf", "sdxl-turbo", "qwen-image-2512-gguf"}.issubset(names)

    init_path = tmp_path / "frame.png"
    mask_path = tmp_path / "mask.png"
    out_path = tmp_path / "inpainted.png"

    arr = np.full((48, 48, 3), (30, 80, 200), dtype=np.uint8)
    arr[18:30, 18:30] = (230, 30, 30)
    Image.fromarray(arr, mode="RGB").save(init_path)
    mask_arr = np.zeros((48, 48), dtype=np.uint8)
    mask_arr[18:30, 18:30] = 255
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    rc = annolid_run(
        [
            "predict",
            "image-edit",
            "--backend",
            "auto",
            "--init-img",
            str(init_path),
            "--mask",
            str(mask_path),
            "--prompt",
            "remove red spot",
            "--width",
            "48",
            "--height",
            "48",
            "--preserve-unmasked",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["backend"] == "opencv"
    assert summary["mode"] == "inpaint"
    assert out_path.exists()
    with Image.open(out_path) as out_im:
        assert out_im.getpixel((2, 2)) == (30, 80, 200)
        assert out_im.getpixel((24, 24))[2] > 150


# ---------------------------------------------------------------------------
# GUI widget, dock LRU cache, multi-image preview & lifecycle tests
# ---------------------------------------------------------------------------


def test_gui_widget_model_agnostic_defaults_validation_and_dock_workflow(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings_shown: List[tuple] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(lambda *args, **kwargs: warnings_shown.append(args)),
    )

    widget = ImageEditingWidget()
    # Zero single-model hardcoding in default UI.
    assert widget.backend_combo.currentData() == "opencv"
    assert widget.model_id_edit.text() == ""

    # Invalid seed warns instead of raising ValueError.
    widget.prompt_edit.setPlainText("remove spot")
    widget.seed_edit.setText("not_an_int")
    emitted: List[ImageEditingConfig] = []
    widget.runRequested.connect(emitted.append)
    widget._emit_request()
    assert emitted == []
    assert len(warnings_shown) == 1

    # Invalid shell quoting in sd-cli extra args warns cleanly.
    widget.seed_edit.setText("42")
    widget.extra_args_edit.setText('--flag "unclosed')
    widget._emit_request()
    assert emitted == []
    assert len(warnings_shown) == 2

    # Valid config emits cleanly.
    widget.extra_args_edit.setText('--flag "value with spaces"')
    widget._emit_request()
    assert len(emitted) == 1
    assert emitted[0].seed == 42
    assert emitted[0].extra_args == ("--flag", "value with spaces")

    # Switching backends updates progressive disclosure stack.
    diff_idx = widget.backend_combo.findData("diffusers")
    widget.backend_combo.setCurrentIndex(diff_idx)
    assert widget.steps_spin.isEnabled() is True
    opencv_idx = widget.backend_combo.findData("opencv")
    widget.backend_combo.setCurrentIndex(opencv_idx)
    assert widget.steps_spin.isEnabled() is False

    # Dock workflow: Match Frame Size, LRU Diffusers eviction, multi-image preview & canvas load.
    loaded_on_canvas: List[str] = []
    ini_path = tmp_path / "dock_settings.ini"

    class _DummyMainWindow(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.settings = QtCore.QSettings(str(ini_path), QtCore.QSettings.IniFormat)

        def _get_pil_image_from_state(self) -> Image.Image:
            return Image.new("RGB", (320, 240), (10, 20, 30))

        def display_generated_image(self, path: str) -> None:
            loaded_on_canvas.append(path)

    win = _DummyMainWindow()
    dock = ImageEditingDockWidget(win)
    dock._match_active_frame_size()
    assert dock.editor_widget.width_spin.value() == 320
    assert dock.editor_widget.height_spin.value() == 240

    # Test bounded Diffusers LRU cache evicts oldest and calls unload().
    unloaded_models: List[str] = []

    class _FakeCachedDiffusers:
        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

        def unload(self) -> None:
            unloaded_models.append(self.model_id)

    monkeypatch.setattr(
        "annolid.gui.widgets.image_editing_widget.create_backend",
        lambda _be, **kw: _FakeCachedDiffusers(kw["diffusers_model_id"]),
    )
    for mid in ("org/m1", "org/m2", "org/m3"):
        dock._get_backend(
            ImageEditingConfig(
                backend="diffusers",
                mode="text_to_image",
                prompt="p",
                negative_prompt="",
                width=64,
                height=64,
                steps=5,
                cfg_scale=5.0,
                seed=None,
                strength=0.75,
                num_images=1,
                model_id=mid,
            )
        )
    assert unloaded_models == ["org/m1"]
    assert len(dock._diffusers_backend_cache) == 2

    # Multi-image preview preserves all outputs and lets user step & apply to canvas.
    result = ImageEditResult(
        images=[
            Image.new("RGB", (32, 32), (200, 0, 0)),
            Image.new("RGB", (32, 32), (0, 200, 0)),
        ],
        meta={"backend": "opencv"},
    )
    dock._handle_finished(result)
    assert dock.editor_widget.preview_group.isHidden() is False
    assert dock.editor_widget.result_counter_label.text() == "1 / 2"
    assert loaded_on_canvas == []  # non-destructive by default!

    dock.editor_widget._step_preview(1)
    assert dock.editor_widget.result_counter_label.text() == "2 / 2"
    dock.editor_widget._apply_current_preview()
    assert len(loaded_on_canvas) == 1
    assert Path(loaded_on_canvas[0]).exists()

    dock.shutdown()
    assert set(unloaded_models) == {"org/m1", "org/m2", "org/m3"}


def test_display_generated_image_respects_dirty_and_window_close_shuts_down_dock(
    qapp, tmp_path: Path
) -> None:
    img_path = tmp_path / "gen.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(img_path)

    loaded_pixmaps: List[object] = []

    class _DummyMediaWindow(MediaWorkflowMixin, QtWidgets.QMainWindow):
        def __init__(self, allow_continue: bool) -> None:
            super().__init__()
            self.dirty = True
            self._allow = allow_continue
            self.canvas = SimpleNamespace(
                loadPixmap=lambda pm, clear_shapes=True: loaded_pixmaps.append(pm)
            )

        def mayContinue(self) -> bool:
            return self._allow

    # Dirty frame where user cancels mayContinue() must NOT be overwritten!
    w_abort = _DummyMediaWindow(allow_continue=False)
    w_abort.display_generated_image(str(img_path))
    assert loaded_pixmaps == []

    # Lifecycle closeEvent shuts down image_editing_dock cleanly.
    shutdown_calls: List[int] = []

    class _DummyLifecycleWindow(WindowLifecycleMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.image_editing_dock = SimpleNamespace(
                shutdown=lambda wait_ms=2000: shutdown_calls.append(wait_ms)
            )
            self.settings = SimpleNamespace(setValue=lambda *a, **kw: None)

        def clean_up(self) -> None:
            pass

        def stop_realtime_inference(self) -> None:
            pass

        def _persist_window_geometry(self, force: bool = False) -> None:
            pass

    lw = _DummyLifecycleWindow()
    lw.closeEvent(QtGui.QCloseEvent())
    assert shutdown_calls == [2000]


# ---------------------------------------------------------------------------
# Hardened security, dimension alignment, OOM recovery & threading tests
# ---------------------------------------------------------------------------


def test_openai_compat_api_key_scoping_and_redirect_ssrf_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from urllib import error as urllib_error
    from urllib import request as urllib_request

    from annolid.image_editing.backends.openai_compat_backend import (
        _SafeRedirectHandler,
        _encode_multipart,
        _resolve_api_key,
    )

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_PROVIDER_KEY", raising=False)
    monkeypatch.setattr(
        "annolid.utils.llm_settings.load_llm_settings",
        lambda: {"openai": {"api_key": "placeholder-value"}},
    )

    # Saved OpenAI key is ONLY used for api.openai.com with OPENAI_API_KEY.
    assert (
        _resolve_api_key(None, "OPENAI_API_KEY", base_url="https://api.openai.com/v1")
        == "placeholder-value"
    )
    assert (
        _resolve_api_key(
            None, "OPENAI_API_KEY", base_url="https://other-vendor.example.com/v1"
        )
        == ""
    )
    assert (
        _resolve_api_key(
            None, "CUSTOM_PROVIDER_KEY", base_url="https://api.openai.com/v1"
        )
        == ""
    )

    # Redirect handler blocks file://, private/loopback SSRF, and strips Authorization cross-origin.
    handler = _SafeRedirectHandler(allow_private_targets=False)
    req = urllib_request.Request(
        "https://api.example.com/v1/images/generations",
        headers={"Authorization": "Bearer secret-token"},
    )
    with pytest.raises(urllib_error.HTTPError, match="disallowed URL scheme"):
        handler.redirect_request(req, None, 302, "Found", {}, "file:///etc/passwd")
    with pytest.raises(urllib_error.HTTPError, match="private/loopback"):
        handler.redirect_request(
            req, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data"
        )
    with pytest.raises(urllib_error.HTTPError, match="private/loopback"):
        handler.redirect_request(
            req, None, 302, "Found", {}, "http://127.0.0.1:9000/admin"
        )

    redirected = handler.redirect_request(
        req, None, 302, "Found", {}, "https://cdn.other-host.example/out.png"
    )
    assert redirected is not None
    assert "Authorization" not in redirected.headers
    assert "Authorization" not in redirected.unredirected_hdrs

    # Public API endpoint cannot force download from loopback/metadata URL in response.
    remote_be = OpenAICompatImageBackend(
        model="any-model",
        base_url="https://api.example.com/v1",
        api_key="tok",
    )
    with pytest.raises(ImageEditingError, match="private/loopback"):
        remote_be._decode_entry(
            {"url": "http://127.0.0.1:8080/internal.png"},
            allow_private_downloads=False,
        )

    # Multipart encoder strips CRLF/quotes from field/file names.
    body, _ct = _encode_multipart(
        [('bad"\r\nX-Injected: 1', "val")],
        [('img"\r\n', 'evil"\r\n.png', b"PNG", "image/png")],
    )
    assert (
        b"X-Injected" not in body.split(b"\r\n\r\n")[0]
        or b"\r\nX-Injected:" not in body
    )


def test_diffusers_aligns_dimensions_recovers_oom_and_dtype_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_sizes: List[tuple[int, int]] = []
    cache_cleared: List[bool] = []
    dtype_kw_seen: List[str] = []

    class _AlignPipe:
        vae_scale_factor = 8

        def to(self, _d: str):
            return self

        def __call__(
            self,
            prompt: str,
            width: int,
            height: int,
            image=None,
            mask_image=None,
            **kw,
        ):
            seen_sizes.append((width, height))
            assert image.size == (width, height)
            assert mask_image.size == (width, height)
            return SimpleNamespace(
                images=[Image.new("RGB", (width, height), (240, 20, 20))]
            )

    class _DtypeFallbackLoader:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs):
            if "torch_dtype" in kwargs:
                dtype_kw_seen.append("torch_dtype")
                raise TypeError("got an unexpected keyword argument 'torch_dtype'")
            dtype_kw_seen.append("dtype")
            return _AlignPipe()

    fake_diffusers = ModuleType("diffusers")
    fake_diffusers.AutoPipelineForInpainting = _DtypeFallbackLoader
    fake_diffusers.DiffusionPipeline = _DtypeFallbackLoader

    fake_torch = ModuleType("torch")
    fake_torch.float32 = "fp32"
    fake_torch.float16 = "fp16"
    fake_torch.bfloat16 = "bf16"
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        empty_cache=lambda: cache_cleared.append(True),
    )
    fake_torch.backends = SimpleNamespace(
        mps=SimpleNamespace(is_available=lambda: False)
    )
    fake_torch.inference_mode = contextlib.nullcontext

    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    be = DiffusersBackend(model_id="org/custom-inpaint", device="cpu", dtype="float32")
    # 50x34 is NOT divisible by 8 -> aligned to 48x32 during inference, restored to 50x34!
    init = Image.new("RGB", (50, 34), (10, 20, 200))
    mask_arr = np.zeros((34, 50), dtype=np.uint8)
    mask_arr[10:24, 10:30] = 255
    mask = Image.fromarray(mask_arr, mode="L")

    res = be.run(
        ImageEditRequest(
            mode="inpaint",
            prompt="edit",
            width=50,
            height=34,
            init_image=init,
            mask_image=mask,
            preserve_unmasked=True,
        )
    )
    assert dtype_kw_seen == ["torch_dtype", "dtype"]
    assert seen_sizes == [(48, 32)]
    assert res.images[0].size == (50, 34)
    assert res.images[0].getpixel((0, 0)) == (10, 20, 200)

    # CUDA OOM produces an actionable error and clears CUDA cache.
    class _OomPipe:
        vae_scale_factor = 8

        def __call__(self, prompt: str, **kw):
            raise RuntimeError("CUDA out of memory. Tried to allocate 4.00 GiB")

    be_oom = DiffusersBackend(model_id="org/big", device="cpu", dtype="float32")
    be_oom._pipe = _OomPipe()
    with pytest.raises(ImageEditingError, match="cpu-offload"):
        be_oom.run(
            ImageEditRequest(mode="text_to_image", prompt="big", width=64, height=64)
        )
    assert cache_cleared == [True]


def test_auto_backend_preserves_explicit_intent_and_opencv_extreme_masks() -> None:
    from annolid.image_editing.factory import StableDiffusionCppPresetConfig

    # Explicit flags NEVER silently fall back to opencv.
    assert resolve_auto_backend(diffusers_model_id="org/model") == "diffusers"
    assert (
        resolve_auto_backend(
            sdcpp_preset=StableDiffusionCppPresetConfig(name="sdxl-turbo")
        )
        == "sdcpp"
    )
    assert resolve_auto_backend(api_model="any-api-model") == "openai_compat"
    assert resolve_auto_backend() == "opencv"

    # OpenCV handles empty mask (no-op) and all-white mask (smooth fill, not black).
    be = OpenCVInpaintBackend()
    init = Image.new("RGB", (32, 32), (60, 120, 180))
    empty_mask = Image.new("L", (32, 32), 0)
    full_mask = Image.new("L", (32, 32), 255)

    res_empty = be.run(
        ImageEditRequest(
            mode="inpaint",
            prompt="remove",
            width=32,
            height=32,
            init_image=init,
            mask_image=empty_mask,
        )
    )
    assert res_empty.images[0].getpixel((10, 10)) == (60, 120, 180)

    res_full = be.run(
        ImageEditRequest(
            mode="inpaint",
            prompt="remove",
            width=32,
            height=32,
            init_image=init,
            mask_image=full_mask,
        )
    )
    assert res_full.images[0].getpixel((10, 10)) == (60, 120, 180)


def test_sdcpp_unpadded_output_and_cancel_terminates_process(tmp_path: Path) -> None:
    # Unpadded output_0.png / output_1.png is collected cleanly.
    Image.new("RGB", (16, 16), (10, 20, 30)).save(tmp_path / "output_0.png")
    Image.new("RGB", (16, 16), (40, 50, 60)).save(tmp_path / "output_1.png")
    imgs = StableDiffusionCppBackend._collect_outputs(
        tmp=tmp_path,
        output_pattern=str(tmp_path / "output_%03d.png"),
        count=2,
        cmd=["sd-cli"],
        stdout="",
        stderr="",
        returncode=0,
    )
    assert len(imgs) == 2
    assert imgs[1].getpixel((0, 0)) == (40, 50, 60)

    terminated: List[bool] = []
    be = StableDiffusionCppBackend(sd_cli_path="sd-cli")
    be._active_proc = SimpleNamespace(
        poll=lambda: None,
        terminate=lambda: terminated.append(True),
    )
    be.cancel()
    assert terminated == [True]


def test_gui_dock_validates_fast_and_cleans_unpinned_temp_previews(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings_shown: List[tuple] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(lambda *args, **kwargs: warnings_shown.append(args)),
    )
    monkeypatch.delenv("ANNOLID_IMAGE_EDIT_MODEL_ID", raising=False)

    loaded: List[str] = []

    class _DummyWin(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.settings = QtCore.QSettings(
                str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat
            )

        def display_generated_image(self, path: str) -> None:
            loaded.append(path)

    win = _DummyWin()
    dock = ImageEditingDockWidget(win)

    # Missing Diffusers model_id fails fast on UI thread without spawning a worker.
    dock._handle_request(
        ImageEditingConfig(
            backend="diffusers",
            mode="text_to_image",
            prompt="hello",
            negative_prompt="",
            width=64,
            height=64,
            steps=5,
            cfg_scale=5.0,
            seed=None,
            strength=0.75,
            num_images=1,
            model_id="",
        )
    )
    assert dock._thread is None
    assert len(warnings_shown) == 1

    # Unpinned temp previews are cleaned up on shutdown, while canvas-loaded ones survive!
    res = ImageEditResult(
        images=[
            Image.new("RGB", (24, 24), (200, 0, 0)),
            Image.new("RGB", (24, 24), (0, 200, 0)),
        ],
        meta={"backend": "opencv"},
    )
    dock._handle_finished(res)
    assert len(dock._owned_temp_paths) == 2
    pinned_path, unpinned_path = dock._owned_temp_paths[0], dock._owned_temp_paths[1]
    assert pinned_path.exists() and unpinned_path.exists()

    # Load first preview onto canvas -> becomes pinned.
    dock._load_result_on_canvas(str(pinned_path))
    dock.shutdown()
    assert pinned_path.exists()
    assert not unpinned_path.exists()
    # Clean up pinned file after test assertion.
    pinned_path.unlink(missing_ok=True)
