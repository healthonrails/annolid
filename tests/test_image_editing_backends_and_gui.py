"""Comprehensive DreamLite2 image editing, model, backend, and GUI tests."""

from __future__ import annotations

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, List

import numpy as np
from PIL import Image
import pytest
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.mixins.media_workflow_mixin import MediaWorkflowMixin
from annolid.gui.mixins.window_lifecycle_mixin import WindowLifecycleMixin
from annolid.gui.widgets.image_editing_widget import (
    ImageEditingConfig,
    ImageEditingDockWidget,
    ImageEditingWidget,
)
from annolid.image_editing import (
    DREAMLITE2_REPO_ID,
    BackendNotAvailableError,
    DreamLite2Backend,
    EditCancelledError,
    ImageEditingError,
    ImageEditRequest,
    ImageEditResult,
    InvalidRequestError,
    align_size_to_multiple,
    composite_inpaint_result,
    create_backend,
    get_variant_spec,
    list_backends,
    list_variants,
    normalize_variant,
    parse_model_source,
    prepare_edit_mask,
    resolve_dreamlite2_dtype,
    resolve_dreamlite2_model_dir,
)


# ---------------------------------------------------------------------------
# Request validation & mask preprocessing
# ---------------------------------------------------------------------------


def test_request_validation_and_bounds() -> None:
    req = ImageEditRequest(
        mode="text_to_image",
        prompt="studio arena photo",
        cfg_scale=0.0,
        text_guidance_scale=0.0,
        image_guidance_scale=0.0,
        mask_dilate=3,
        mask_feather=2,
    )
    assert req.cfg_scale == 0.0
    assert req.width is None and req.height is None

    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="   ")
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="x", width=512)
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="x", cfg_scale=-0.1)
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="x", text_guidance_scale=-1.0)
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="x", image_guidance_scale=-0.5)
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="x", steps=0)
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="text_to_image", prompt="x", mask_dilate=-1)
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="image_to_image", prompt="x")
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(
            mode="inpaint",
            prompt="x",
            init_image=Image.new("RGB", (32, 32)),
        )
    with pytest.raises(InvalidRequestError):
        ImageEditRequest(mode="ref_image_edit", prompt="x")


def test_mask_utils_align_32_prepare_and_composite() -> None:
    assert align_size_to_multiple(515, 509, multiple=32) == (512, 512)
    assert align_size_to_multiple(10, 10) == (32, 32)

    raw_mask = Image.new("L", (40, 40), 0)
    raw_arr = np.asarray(raw_mask).copy()
    raw_arr[15:25, 15:25] = 255
    mask_img = Image.fromarray(raw_arr, mode="L")

    dilated = prepare_edit_mask(mask_img, (40, 40), dilate_px=2, feather_px=0)
    dilated_arr = np.asarray(dilated)
    assert dilated_arr[13, 20] == 255
    assert dilated_arr[0, 0] == 0

    feathered = prepare_edit_mask(mask_img, (40, 40), dilate_px=0, feather_px=2)
    f_arr = np.asarray(feathered)
    assert np.any((f_arr > 0) & (f_arr < 255))

    orig = Image.new("RGB", (40, 40), (20, 40, 200))
    edited = Image.new("RGB", (40, 40), (220, 30, 10))
    comp = composite_inpaint_result(orig, edited, mask_img)
    assert comp.getpixel((0, 0)) == (20, 40, 200)
    assert comp.getpixel((20, 20)) == (220, 30, 10)


# ---------------------------------------------------------------------------
# Variant specs & Hugging Face Hub / local checkpoint resolution
# ---------------------------------------------------------------------------


def test_variant_specs_and_model_source_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANNOLID_DREAMLITE2_MODEL_ID", raising=False)
    monkeypatch.delenv("ANNOLID_IMAGE_EDIT_MODEL_ID", raising=False)

    variants = list_variants()
    assert [v.name for v in variants] == ["mobile", "base"]
    mobile = get_variant_spec("DreamLite2-mobile")
    base = get_variant_spec("DreamLite2-base")
    assert mobile.default_steps == 4 and mobile.cfg_free is True
    assert base.default_steps == 20 and base.cfg_free is False
    assert base.default_guidance_scale == 7.5
    assert base.default_text_guidance_scale == 4.0
    assert base.default_image_guidance_scale == 1.5

    with pytest.raises(ValueError, match="Unknown DreamLite2 variant"):
        normalize_variant("legacy")

    # Default resolves to ByteDance/DreamLite2 mobile subfolder.
    assert parse_model_source(None) == (
        DREAMLITE2_REPO_ID,
        "mobile",
        "DreamLite2-mobile",
    )
    assert parse_model_source(DREAMLITE2_REPO_ID, variant="base") == (
        DREAMLITE2_REPO_ID,
        "base",
        "DreamLite2-base",
    )

    # README notation ByteDance/DreamLite2/DreamLite2-base infers variant='base'.
    assert parse_model_source("ByteDance/DreamLite2/DreamLite2-base") == (
        DREAMLITE2_REPO_ID,
        "base",
        "DreamLite2-base",
    )
    # Conflicting explicit variant raises ValueError cleanly.
    with pytest.raises(ValueError, match="conflicts"):
        parse_model_source("ByteDance/DreamLite2/DreamLite2-base", variant="mobile")

    # Path traversal in HF subfolder is rejected.
    with pytest.raises(ValueError, match="Invalid"):
        parse_model_source("ByteDance/DreamLite2/../escape")

    # Local checkout with nested DreamLite2-base bundle resolves directly.
    local_root = tmp_path / "DreamLite2"
    bundle = local_root / "DreamLite2-base"
    for comp in ("transformer", "text_encoder", "vae"):
        (bundle / comp).mkdir(parents=True)
    resolved_dir, spec = resolve_dreamlite2_model_dir(str(local_root), variant="base")
    assert resolved_dir == bundle.resolve()
    assert spec.name == "base"

    # Direct bundle dir resolves too and infers 'base' from folder name.
    resolved_direct, spec_direct = resolve_dreamlite2_model_dir(str(bundle))
    assert resolved_direct == bundle.resolve()
    assert spec_direct.name == "base"


def test_resolve_model_dir_uses_selective_snapshot_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap = tmp_path / "hf_snapshot"
    bundle = snap / "DreamLite2-mobile"
    for comp in ("transformer", "text_encoder", "vae"):
        (bundle / comp).mkdir(parents=True)

    captured: dict[str, Any] = {}

    def _fake_snapshot_download(**kwargs: Any) -> str:
        captured.update(kwargs)
        return str(snap)

    fake_hf = ModuleType("huggingface_hub")
    fake_hf.snapshot_download = _fake_snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    out_dir, spec = resolve_dreamlite2_model_dir(
        DREAMLITE2_REPO_ID, variant="mobile", local_files_only=True
    )
    assert out_dir == bundle.resolve()
    assert spec.name == "mobile"
    assert captured["repo_id"] == DREAMLITE2_REPO_ID
    assert captured["allow_patterns"] == ["DreamLite2-mobile/*"]
    assert captured["local_files_only"] is True


# ---------------------------------------------------------------------------
# Real PyTorch end-to-end tiny DreamLite2 model + TAEF2 + sampling tests
# ---------------------------------------------------------------------------


def test_dreamlite2_real_tiny_transformer_taef2_and_sampling_cpu() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")

    from annolid.image_editing.dreamlite2.pipeline_common import (
        build_scheduler,
        encode_reference_images,
        sample,
        sample_edit,
        select_image_buckets,
    )
    from annolid.image_editing.dreamlite2.taef2 import (
        TAEF2Wrapper,
        _convert_diffusers_sd_to_taesd,
    )
    from annolid.image_editing.dreamlite2.transformer import (
        DreamLite2Transformer2DModel,
    )

    # Verify diffusers -> TAESD key remapping offsets decoder layers by +1.
    remapped = _convert_diffusers_sd_to_taesd(
        {
            "encoder.layers.0.weight": torch.zeros(1),
            "decoder.layers.0.weight": torch.zeros(1),
        }
    )
    assert "encoder.0.weight" in remapped
    assert "decoder.1.weight" in remapped

    # Verify bucket selection for t2i, edit, and compose.
    t2i_target, t2i_refs = select_image_buckets("t2i", [], height=64, width=64)
    assert t2i_target == (64, 64) and t2i_refs == ()
    edit_target, edit_refs = select_image_buckets("edit", [(640, 480)])
    assert edit_target[0] % 32 == 0 and edit_target[1] % 32 == 0
    assert edit_refs == (edit_target,)
    comp_target, comp_refs = select_image_buckets("compose", [(640, 480), (480, 640)])
    assert len(comp_refs) == 2 and comp_refs[0] == comp_target

    # Build a tiny genuine DreamLite2Transformer2DModel + TAEF2Wrapper on CPU.
    torch.manual_seed(0)
    transformer = DreamLite2Transformer2DModel(
        in_channels=32,
        out_channels=32,
        num_attention_heads=4,
        attention_head_dim=16,
        num_layers=1,
        full_attention_layers_before=1,
        full_attention_layers_after=1,
        num_cross_attention_heads=4,
        cross_attention_head_dim=16,
        cross_attention_dim=64,
        caption_channels=32,
        down_blocks=1,
        up_blocks=1,
        down_width=32,
        down_ffn_ratio=2,
        down_kernel_size=3,
        mlp_ratio=2.0,
        qk_norm="rms_norm",
        use_rope=True,
        rope_axes_dim=(2, 3, 3),
        sample_size=8,
    ).eval()
    vae = TAEF2Wrapper(model_path=None, latent_channels=32).eval()
    scheduler = build_scheduler()

    # 1. T2I CFG sampling (Base mode) with step_callback.
    steps_seen: List[tuple[int, int]] = []
    prompt_emb = torch.randn(1, 4, 32)
    prompt_mask = torch.ones(1, 4, dtype=torch.long)
    neg_emb = torch.zeros(1, 4, 32)
    neg_mask = torch.ones(1, 4, dtype=torch.long)

    t2i_imgs = sample(
        transformer,
        vae,
        scheduler,
        prompt_emb,
        prompt_mask,
        neg_emb,
        neg_mask,
        height=32,
        width=32,
        num_steps=2,
        guidance_scale=3.0,
        seed=42,
        device="cpu",
        dtype=torch.float32,
        step_callback=lambda s, t: steps_seen.append((s, t)),
    )
    assert len(t2i_imgs) == 1
    assert t2i_imgs[0].size == (32, 32)
    assert steps_seen == [(1, 2), (2, 2)]

    # 2. Mobile CFG-free single-image edit + multi-image compose via real TAEF2 encode/decode!
    src_img = Image.new("RGB", (32, 32), (40, 120, 200))
    ref_img = Image.new("RGB", (32, 32), (200, 80, 40))
    ref_latents = encode_reference_images(
        [src_img, ref_img],
        vae,
        height=32,
        width=32,
        device="cpu",
        dtype=torch.float32,
    )
    assert len(ref_latents) == 2
    assert tuple(ref_latents[0].shape) == (32, 4, 4)

    mobile_edit_imgs = sample_edit(
        transformer,
        vae,
        scheduler,
        prompt_emb,
        prompt_mask,
        ref_latents,
        height=32,
        width=32,
        num_steps=2,
        text_guidance_scale=1.0,
        image_guidance_scale=1.0,
        seed=7,
        device="cpu",
        dtype=torch.float32,
        cfg_free=True,
    )
    assert len(mobile_edit_imgs) == 1
    assert mobile_edit_imgs[0].size == (32, 32)

    # 3. Base 3-branch dual-CFG edit & cooperative cancellation!
    prompt_emb_3 = torch.randn(3, 4, 32)
    prompt_mask_3 = torch.ones(3, 4, dtype=torch.long)
    base_edit_imgs = sample_edit(
        transformer,
        vae,
        scheduler,
        prompt_emb_3,
        prompt_mask_3,
        ref_latents[:1],
        height=32,
        width=32,
        num_steps=2,
        text_guidance_scale=4.0,
        image_guidance_scale=1.5,
        seed=7,
        device="cpu",
        dtype=torch.float32,
        cfg_free=False,
    )
    assert base_edit_imgs[0].size == (32, 32)

    # Cooperative cancellation stops before decoding.
    with pytest.raises(EditCancelledError):
        sample_edit(
            transformer,
            vae,
            scheduler,
            prompt_emb,
            prompt_mask,
            ref_latents[:1],
            height=32,
            width=32,
            num_steps=4,
            text_guidance_scale=1.0,
            image_guidance_scale=1.0,
            seed=7,
            device="cpu",
            dtype=torch.float32,
            cfg_free=True,
            cancel_check=lambda: True,
        )


def test_dreamlite2_end_to_end_real_on_disk_bundle_qwen35_and_shims(
    tmp_path: Path,
) -> None:
    """Exercise full DreamLite2 bundle loading (Qwen3.5 + TAEF2 + DiT + Scheduler) on disk."""
    import json

    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")

    from annolid.image_editing.dreamlite2 import (
        DreamLite2MobilePipeline,
        DreamLite2Pipeline,
    )
    from annolid.image_editing.dreamlite2.pipeline_common import (
        _decode_latents,
        build_scheduler,
    )
    from annolid.image_editing.dreamlite2.taef2 import TAEF2Wrapper
    from annolid.image_editing.dreamlite2.transformer import (
        DreamLite2Transformer2DModel,
    )

    # 1. Verify _decode_latents upcasts bfloat16 before rescaling (no >128 2-step banding).
    class _RampVAE:
        dtype = torch.bfloat16
        config = {"scaling_factor": 1.0, "shift_factor": 0.0}

        def decode(self, z, return_dict: bool = False):
            # Values mapping to 128..255 in 8-bit: bf16 loses odd levels if not upcast.
            ramp = torch.linspace(0.0, 1.0, 128, dtype=torch.float32).to(torch.bfloat16)
            img = ramp.view(1, 1, 1, 128).expand(1, 3, 2, 128)
            return (img,)

    decoded_imgs = _decode_latents(_RampVAE(), torch.zeros(1, 32, 1, 1), torch.bfloat16)
    unique_vals = set(np.asarray(decoded_imgs[0])[0, :, 0].tolist())
    assert len(unique_vals) > 90

    # 2. Build a complete on-disk DreamLite2-mobile bundle with real Qwen3.5 + TAEF2 + DiT.
    bundle_dir = tmp_path / "DreamLite2-mobile"
    for sub in ("transformer", "vae", "scheduler", "text_encoder", "tokenizer"):
        (bundle_dir / sub).mkdir(parents=True)

    torch.manual_seed(0)
    transformer_cfg = {
        "in_channels": 32,
        "out_channels": 32,
        "num_attention_heads": 4,
        "attention_head_dim": 16,
        "num_layers": 1,
        "full_attention_layers_before": 1,
        "full_attention_layers_after": 1,
        "num_cross_attention_heads": 4,
        "cross_attention_head_dim": 16,
        "cross_attention_dim": 64,
        "caption_channels": 32,
        "down_blocks": 1,
        "up_blocks": 1,
        "down_width": 32,
        "down_ffn_ratio": 2,
        "down_kernel_size": 3,
        "mlp_ratio": 2.0,
        "qk_norm": "rms_norm",
        "use_rope": True,
        "rope_axes_dim": [2, 3, 3],
        "sample_size": 8,
        "timestep_scale": 1.0,
    }
    transformer = DreamLite2Transformer2DModel(**transformer_cfg).eval()
    (bundle_dir / "transformer" / "config.json").write_text(
        json.dumps(transformer_cfg), encoding="utf-8"
    )
    safetensors_torch.save_file(
        transformer.state_dict(),
        str(bundle_dir / "transformer" / "diffusion_pytorch_model.safetensors"),
    )

    # Save VAE in Diffusers AutoencoderTiny key layout (encoder.layers.i / decoder.layers.i).
    vae = TAEF2Wrapper(model_path=None, latent_channels=32).eval()
    diffusers_vae_sd = {}
    for key, tensor in vae.taesd.state_dict().items():
        encdec, idx_str, *suffix = key.split(".")
        idx = int(idx_str) - (1 if encdec == "decoder" else 0)
        diffusers_vae_sd[".".join([encdec, "layers", str(idx), *suffix])] = tensor
    (bundle_dir / "vae" / "config.json").write_text(
        json.dumps(
            {"latent_channels": 32, "scaling_factor": 1.137, "shift_factor": 0.0}
        ),
        encoding="utf-8",
    )
    safetensors_torch.save_file(
        diffusers_vae_sd,
        str(bundle_dir / "vae" / "diffusion_pytorch_model.safetensors"),
    )

    build_scheduler().save_pretrained(str(bundle_dir / "scheduler"))

    # Minimal real byte-level BPE tokenizer saved in tokenizer.json format (matches ByteDance/DreamLite2).
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    vocab: dict[str, int] = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    for sym in (chr(c) for c in cs):
        if sym not in vocab:
            vocab[sym] = len(vocab)
    tok_backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok_backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok_backend.decoder = decoders.ByteLevel()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    tok.save_pretrained(str(bundle_dir / "tokenizer"))

    # Tiny genuine Qwen3_5ForConditionalGeneration with hidden_size=32 matching caption_channels.
    qwen_cfg = transformers.Qwen3_5Config(
        text_config={
            "vocab_size": max(len(tok) + 16, 320),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 16,
            "layer_types": ["linear_attention", "full_attention"],
            "full_attention_interval": 2,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
        },
    )
    qwen_model = transformers.Qwen3_5ForConditionalGeneration(qwen_cfg).eval()
    qwen_model.save_pretrained(str(bundle_dir / "text_encoder"))

    # 3. Load and execute real DreamLite2MobilePipeline.from_pretrained(..., torch_dtype=...)!
    mobile_pipe = DreamLite2MobilePipeline.from_pretrained(
        bundle_dir, torch_dtype=torch.float32
    ).to("cpu")
    t2i_imgs = mobile_pipe(
        prompt="a bright blue laboratory arena",
        height=32,
        width=32,
        num_inference_steps=1,
        generator=torch.Generator().manual_seed(3),
    )
    assert len(t2i_imgs) == 1 and t2i_imgs[0].size == (32, 32)
    mobile_pipe.unload()

    # 4. Load and execute real DreamLite2Pipeline (Base CFG) on the same bundle!
    base_pipe = DreamLite2Pipeline.from_pretrained(bundle_dir, dtype=torch.float32).to(
        "cpu"
    )
    base_imgs = base_pipe(
        prompt="a bright blue laboratory arena",
        height=32,
        width=32,
        num_inference_steps=1,
        guidance_scale=3.0,
        generator=torch.Generator().manual_seed(3),
    )
    assert len(base_imgs) == 1 and base_imgs[0].size == (32, 32)
    base_pipe.unload()

    # 5. Load via high-level DreamLite2Backend and run real T2I, Edit & Inpaint end-to-end!
    be = create_backend(model_id=str(bundle_dir), device="cpu", dtype="float32")
    assert be.variant == "mobile"
    res = be.run(
        ImageEditRequest(
            mode="text_to_image",
            prompt="a corgi astronaut",
            width=32,
            height=32,
            steps=1,
            seed=9,
        )
    )
    assert len(res.images) == 1 and res.images[0].size == (32, 32)
    assert res.meta["backend"] == "dreamlite2"

    # Also test real single-image edit & mask inpaint through the real loaded bundle.
    from annolid.image_editing.dreamlite2 import pipeline_common as _pc

    orig_buckets = _pc.DEFAULT_IMAGE_BUCKETS
    _pc.DEFAULT_IMAGE_BUCKETS = ((32, 32),)
    try:
        src = Image.new("RGB", (32, 32), (10, 20, 200))
        mask_arr = np.zeros((32, 32), dtype=np.uint8)
        mask_arr[8:24, 8:24] = 255
        mask = Image.fromarray(mask_arr, mode="L")
        inp = be.run(
            ImageEditRequest(
                mode="inpaint",
                prompt="make center warm yellow",
                init_image=src,
                mask_image=mask,
                steps=1,
                seed=5,
                preserve_unmasked=True,
            )
        )
        assert inp.images[0].size == (32, 32)
        assert inp.images[0].getpixel((0, 0)) == (10, 20, 200)
    finally:
        _pc.DEFAULT_IMAGE_BUCKETS = orig_buckets
    be.unload()

    # 6. Verify backward-compatibility shims emit DeprecationWarning and reject removed backends.
    assert list_backends() == ["dreamlite2"]
    with pytest.warns(DeprecationWarning):
        compat_be = create_backend(
            "diffusers",
            diffusers_model_id="ByteDance/DreamLite2/DreamLite2-base",
            diffusers_device="cpu",
            diffusers_dtype="float32",
            diffusers_local_files_only=True,
        )
    assert compat_be.variant == "base"
    assert compat_be.device == "cpu"
    assert compat_be.local_files_only is True

    with pytest.raises(ValueError, match="replaced by ByteDance/DreamLite2"):
        create_backend("sdcpp")


# ---------------------------------------------------------------------------
# High-level DreamLite2Backend tests (T2I, edit, inpaint, compose, OOM, dtype)
# ---------------------------------------------------------------------------


def test_dreamlite2_backend_all_modes_inpaint_composite_and_oom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: List[dict[str, Any]] = []
    progress_events: List[tuple[str, int, int]] = []
    unloaded: List[bool] = []
    cache_cleared: List[bool] = []

    class _FakePipe:
        def __call__(
            self,
            *,
            prompt: str,
            height: int,
            width: int,
            num_inference_steps: int,
            guidance_scale: float,
            generator=None,
            negative_prompt: str = "",
            cancel_check=None,
            step_callback=None,
            **_kw: Any,
        ) -> List[Image.Image]:
            calls.append(
                {
                    "op": "t2i",
                    "prompt": prompt,
                    "size": (width, height),
                    "steps": num_inference_steps,
                    "guidance_scale": guidance_scale,
                    "seed": generator.initial_seed() if generator is not None else None,
                }
            )
            if step_callback is not None:
                step_callback(1, num_inference_steps)
            return [Image.new("RGB", (width, height), (240, 20, 20))]

        def edit(
            self,
            *,
            prompt: str,
            images: List[Image.Image],
            height: int,
            width: int,
            num_inference_steps: int,
            text_guidance_scale: float,
            image_guidance_scale: float,
            generator=None,
            negative_prompt: str = "",
            cancel_check=None,
            step_callback=None,
            **_kw: Any,
        ) -> List[Image.Image]:
            calls.append(
                {
                    "op": "edit",
                    "prompt": prompt,
                    "num_inputs": len(images),
                    "size": (width, height),
                    "steps": num_inference_steps,
                    "text_guidance_scale": text_guidance_scale,
                    "image_guidance_scale": image_guidance_scale,
                    "seed": generator.initial_seed() if generator is not None else None,
                }
            )
            if step_callback is not None:
                step_callback(1, num_inference_steps)
            return [Image.new("RGB", (64, 64), (240, 20, 20))]

        def unload(self) -> None:
            unloaded.append(True)

    class _FakeGenerator:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device
            self._seed = 0

        def manual_seed(self, seed: int) -> _FakeGenerator:
            self._seed = int(seed)
            return self

        def initial_seed(self) -> int:
            return self._seed

    fake_torch = ModuleType("torch")
    fake_torch.Generator = _FakeGenerator
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    backend = create_backend(variant="mobile", device="cpu", dtype="float32")
    backend._pipe = _FakePipe()
    backend._resolved_spec = get_variant_spec("mobile")
    backend._resolved_device = "cpu"
    backend._resolved_dtype = "float32"

    # 1. T2I aligns 50x34 -> 64x32 during inference, restores exact 50x34 output, increments seeds.
    t2i_res = backend.run(
        ImageEditRequest(
            mode="text_to_image",
            prompt="corgi astronaut",
            width=50,
            height=34,
            seed=100,
            num_images=2,
        ),
        progress_callback=lambda s, st, tot: progress_events.append((s, st, tot)),
    )
    assert len(t2i_res.images) == 2
    assert t2i_res.images[0].size == (50, 34)
    assert calls[0]["size"] == (64, 32)
    assert calls[0]["steps"] == 4
    assert calls[0]["seed"] == 100 and calls[1]["seed"] == 101
    assert t2i_res.meta["variant"] == "mobile"
    assert len(progress_events) >= 2

    # 2. Inpaint restores init size and preserves unmasked pixels bit-for-bit.
    init = Image.new("RGB", (50, 34), (10, 20, 200))
    mask_arr = np.zeros((34, 50), dtype=np.uint8)
    mask_arr[10:24, 15:35] = 255
    mask = Image.fromarray(mask_arr, mode="L")

    inpaint_res = backend.run(
        ImageEditRequest(
            mode="inpaint",
            prompt="replace center",
            init_image=init,
            mask_image=mask,
            preserve_unmasked=True,
        )
    )
    assert inpaint_res.images[0].size == (50, 34)
    assert inpaint_res.images[0].getpixel((0, 0)) == (10, 20, 200)
    assert inpaint_res.images[0].getpixel((25, 17)) == (240, 20, 20)

    # 3. Compose passes [init_image, ref1, ref2] in order.
    ref1 = Image.new("RGB", (32, 32), (1, 2, 3))
    ref2 = Image.new("RGB", (32, 32), (4, 5, 6))
    backend.run(
        ImageEditRequest(
            mode="ref_image_edit",
            prompt="combine scenes",
            init_image=init,
            ref_images=[ref1, ref2],
        )
    )
    assert calls[-1]["op"] == "edit"
    assert calls[-1]["num_inputs"] == 3

    # 4. Unload calls pipe.unload() and drops cached pipe.
    backend.unload()
    assert unloaded == [True]
    assert backend._pipe is None

    # 5. OOM triggers cache cleanup and actionable error message.
    class _OomPipe:
        def __call__(self, **_kw: Any):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(
        "annolid.image_editing.backend.clear_device_cache",
        lambda **_kw: cache_cleared.append(True),
    )
    oom_be = DreamLite2Backend(variant="base", device="cpu", dtype="float32")
    oom_be._pipe = _OomPipe()
    oom_be._resolved_spec = get_variant_spec("base")
    oom_be._resolved_device = "cpu"
    oom_be._resolved_dtype = "float32"
    with pytest.raises(ImageEditingError, match="mobile"):
        oom_be.run(ImageEditRequest(mode="text_to_image", prompt="big"))
    assert cache_cleared == [True]


def test_dtype_resolution_and_missing_qwen35_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_bf16_supported=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert resolve_dreamlite2_dtype("auto", device="cuda") == "float16"
    assert resolve_dreamlite2_dtype("auto", device="mps") == "float16"
    assert resolve_dreamlite2_dtype("auto", device="cpu") == "float32"
    assert resolve_dreamlite2_dtype("bf16", device="cpu") == "bfloat16"

    monkeypatch.setitem(sys.modules, "diffusers", ModuleType("diffusers"))
    monkeypatch.setitem(sys.modules, "safetensors", ModuleType("safetensors"))
    fake_transformers = ModuleType("transformers")
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    be = DreamLite2Backend(variant="mobile", device="cpu", runtime="pytorch")
    with pytest.raises(BackendNotAvailableError, match="transformers>=5.16.1"):
        be._get_pipe()


# ---------------------------------------------------------------------------
# GUI widget, dock LRU cache, multi-image preview & lifecycle tests
# ---------------------------------------------------------------------------


def test_gui_widget_dreamlite2_controls_validation_and_dock_workflow(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings_shown: List[tuple] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(lambda *args, **kwargs: warnings_shown.append(args)),
    )

    widget = ImageEditingWidget()
    # Defaults to ByteDance/DreamLite2 Mobile (4 steps, CFG-free).
    assert widget.variant_combo.currentData() == "mobile"
    assert widget.steps_spin.value() == 4
    assert widget.model_id_edit.text() == DREAMLITE2_REPO_ID
    assert widget.negative_prompt_edit.isEnabled() is False
    assert widget.cfg_spin.isEnabled() is False
    assert widget.text_cfg_spin.isEnabled() is False

    # Switching to Base sets 20 steps and enables mode-appropriate CFG controls.
    base_idx = widget.variant_combo.findData("base")
    widget.variant_combo.setCurrentIndex(base_idx)
    assert widget.steps_spin.value() == 20
    assert widget.negative_prompt_edit.isEnabled() is True
    assert widget.text_cfg_spin.isEnabled() is True
    assert widget.image_cfg_spin.isEnabled() is True
    assert widget.cfg_spin.isEnabled() is False  # inpaint mode

    t2i_idx = widget.mode_combo.findData("text_to_image")
    widget.mode_combo.setCurrentIndex(t2i_idx)
    assert widget.cfg_spin.isEnabled() is True
    assert widget.text_cfg_spin.isEnabled() is False

    # Invalid seed warns instead of crashing.
    widget.prompt_edit.setPlainText("a corgi astronaut")
    widget.seed_edit.setText("not_an_int")
    emitted: List[ImageEditingConfig] = []
    widget.runRequested.connect(emitted.append)
    widget._emit_request()
    assert emitted == []
    assert len(warnings_shown) == 1

    # Valid config emits cleanly.
    widget.seed_edit.setText("42")
    widget._emit_request()
    assert len(emitted) == 1
    assert emitted[0].variant == "base"
    assert emitted[0].seed == 42
    assert emitted[0].steps == 20
    assert emitted[0].model_id == DREAMLITE2_REPO_ID

    # Progress bar helper works cleanly.
    widget.set_progress_status("Step 2/4", 2, 4)
    assert widget.progress_bar.maximum() == 4
    assert widget.progress_bar.value() == 2

    # Dock workflow: Match Frame Size, LRU eviction, cancellation, preview & temp cleanup.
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

    # Bounded LRU cache evicts oldest model and calls unload().
    unloaded_keys: List[str] = []

    class _FakeCachedBackend:
        def __init__(self, label: str) -> None:
            self.label = label

        def unload(self) -> None:
            unloaded_keys.append(self.label)

    monkeypatch.setattr(
        "annolid.gui.widgets.image_editing_widget.create_backend",
        lambda **kw: _FakeCachedBackend(f"{kw['variant']}:{kw['model_id']}"),
    )
    for variant, mid in (
        ("mobile", "org/m1"),
        ("base", "org/m2"),
        ("mobile", "org/m3"),
    ):
        dock._get_backend(
            ImageEditingConfig(
                variant=variant,
                mode="text_to_image",
                prompt="p",
                negative_prompt="",
                width=None,
                height=None,
                steps=4,
                cfg_scale=7.5,
                text_guidance_scale=4.0,
                image_guidance_scale=1.5,
                seed=None,
                num_images=1,
                model_id=mid,
            )
        )
    assert unloaded_keys == ["mobile:org/m1"]
    assert len(dock._backend_cache) == 2

    # Cancelled error updates status cleanly without popping up warning dialog.
    prev_warnings = len(warnings_shown)
    dock._handle_finished(EditCancelledError("cancelled"))
    assert dock.editor_widget.status_label.text() == "Cancelled."
    assert len(warnings_shown) == prev_warnings

    # Multi-image preview preserves outputs, pins canvas-loaded image, cleans unpinned on shutdown.
    result = ImageEditResult(
        images=[
            Image.new("RGB", (32, 32), (200, 0, 0)),
            Image.new("RGB", (32, 32), (0, 200, 0)),
        ],
        meta={"backend": "dreamlite2", "variant": "mobile"},
    )
    dock._handle_finished(result)
    assert dock.editor_widget.preview_group.isHidden() is False
    assert dock.editor_widget.result_counter_label.text() == "1 / 2"
    assert loaded_on_canvas == []

    pinned_path, unpinned_path = dock._owned_temp_paths[0], dock._owned_temp_paths[1]
    dock.editor_widget._apply_current_preview()
    assert len(loaded_on_canvas) == 1
    assert Path(loaded_on_canvas[0]) == pinned_path

    dock.editor_widget._step_preview(1)
    assert dock.editor_widget.result_counter_label.text() == "2 / 2"

    dock.shutdown()
    assert set(unloaded_keys) == {"mobile:org/m1", "base:org/m2", "mobile:org/m3"}
    assert pinned_path.exists()
    assert not unpinned_path.exists()
    pinned_path.unlink(missing_ok=True)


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

    w_abort = _DummyMediaWindow(allow_continue=False)
    w_abort.display_generated_image(str(img_path))
    assert loaded_pixmaps == []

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


def test_studio_dock_mode_bar_prompt_chips_slider_and_collapsible_drawers(
    qapp, tmp_path: Path
) -> None:
    widget = ImageEditingWidget()
    widget.show()

    # Advanced drawers start collapsed so tools & primary CTA stay above the fold.
    assert widget.generation_section.is_expanded() is False
    assert widget.video_sequence_group.is_expanded() is False
    assert widget.runtime_section.is_expanded() is False

    # Segmented mode switcher updates mode_combo, card visibility, chips, and CTA text.
    assert widget._mode_buttons["inpaint"].isChecked() is True
    assert widget.mask_card.isVisible() is True
    assert widget.ref_controls_container.isVisible() is False
    assert widget.run_button.text() == "Inpaint Masked Area"

    widget._mode_buttons["image_to_image"].click()
    assert widget.mode_combo.currentData() == "image_to_image"
    assert widget.mask_card.isVisible() is False
    assert widget.run_button.text() == "Edit Current Frame"

    widget._mode_buttons["ref_image_edit"].click()
    assert widget.mode_combo.currentData() == "ref_image_edit"
    assert widget.ref_controls_container.isVisible() is True
    assert widget.run_button.text() == "Compose with References"

    # Reference thumbnail strip renders attached files and clears cleanly.
    ref_img = tmp_path / "ref.png"
    Image.new("RGB", (32, 32), (80, 140, 220)).save(ref_img)
    widget._ref_image_paths = [str(ref_img)]
    widget._update_ref_label()
    assert widget._ref_thumb_widget.isVisible() is True
    assert "1 file(s)" in widget.ref_images_label.text()
    widget._clear_ref_images()
    assert widget._ref_thumb_widget.isVisible() is False

    # Mode-aware quick-prompt chip populates prompt and Ctrl+Enter submits cleanly.
    widget._mode_buttons["inpaint"].click()
    first_chip = widget._prompt_chips_grid.itemAt(0).widget()
    assert isinstance(first_chip, QtWidgets.QPushButton)
    first_chip.click()
    assert widget.prompt_edit.toPlainText().strip() != ""

    emitted: List[ImageEditingConfig] = []
    widget.runRequested.connect(emitted.append)
    submit_ev = QtGui.QKeyEvent(
        QtCore.QEvent.KeyPress, QtCore.Qt.Key_Return, QtCore.Qt.ControlModifier
    )
    widget.prompt_edit.keyPressEvent(submit_ev)
    assert len(emitted) == 1
    assert emitted[0].mode == "inpaint"

    # Brush slider and spinbox stay bidirectionally synchronized.
    radius_events: List[int] = []
    widget.brushSizeChanged.connect(radius_events.append)
    widget.brush_size_slider.setValue(48)
    assert widget.brush_size_spin.value() == 48
    assert radius_events[-1] == 48
    widget.sync_brush_size_spin(18)
    assert widget.brush_size_slider.value() == 18

    # Engine pill updates for ONNX and toggles the Model & Engine drawer on click.
    widget.model_id_edit.setText(str(tmp_path / "dreamlite2-mobile-onnx-int8"))
    widget.runtime_combo.setCurrentIndex(widget.runtime_combo.findData("onnx"))
    assert "ONNX" in widget.engine_pill_button.text()
    assert widget.runtime_section.is_expanded() is False
    widget.engine_pill_button.click()
    assert widget.runtime_section.is_expanded() is True

    # Random seed helper populates a valid integer seed and preview dismiss hides card.
    widget.random_seed_button.click()
    assert widget.seed_edit.text().isdigit()
    widget.set_result_paths([ref_img])
    assert widget.preview_group.isVisible() is True
    widget.dismiss_preview_button.click()
    assert widget.preview_group.isVisible() is False

    widget.close()


def test_empty_canvas_create_auto_loads_enables_canvas_and_hides_unrelated_docks(
    qapp, tmp_path: Path
) -> None:
    from annolid.gui.app import AnnolidWindow
    from annolid.gui.mixins.canvas_workflow_mixin import CanvasWorkflowMixin
    from annolid.gui.mixins.persistence_lifecycle_mixin import (
        PersistenceLifecycleMixin,
    )
    from annolid.gui.widgets.canvas import Canvas

    ini_path = tmp_path / "empty_canvas_dock.ini"

    class _EmptyCanvasHostWindow(
        MediaWorkflowMixin, PersistenceLifecycleMixin, QtWidgets.QMainWindow
    ):
        _qimage_to_bytes = staticmethod(CanvasWorkflowMixin._qimage_to_bytes)

        def __init__(self) -> None:
            super().__init__()
            self.settings = QtCore.QSettings(str(ini_path), QtCore.QSettings.IniFormat)
            self.image = QtGui.QImage()
            self.imageData = None
            self.imagePath = None
            self.filename = None
            self.video_file = None
            self.frame_number = None
            self.num_frames = 0
            self.labelFile = None
            self.dirty = False
            self._other_docks_states = {}
            self._hiding_unrelated_docks = False
            self.caption_widget = None

            self.canvas = Canvas(parent=self)
            self.canvas.setEnabled(False)
            self._placeholder = QtWidgets.QLabel("placeholder")
            self._viewer_stack = QtWidgets.QStackedWidget(self)
            self._viewer_stack.addWidget(self.canvas)
            self._viewer_stack.addWidget(self._placeholder)
            self._viewer_stack.setCurrentWidget(self._placeholder)
            self.setCentralWidget(self._viewer_stack)

            self.actions = SimpleNamespace(saveAs=QtWidgets.QAction(self))
            self.actions.saveAs.setEnabled(False)

            self.toggle_actions_calls: List[bool] = []
            self.adjust_scale_calls: List[bool] = []
            self.paint_canvas_calls: int = 0
            self.clean_calls: int = 0

            self.label_dock = QtWidgets.QDockWidget("Labels", self)
            self.file_dock = QtWidgets.QDockWidget("Files", self)
            self.timeline_dock = QtWidgets.QDockWidget("Timeline", self)
            self.ai_chat_dock = QtWidgets.QDockWidget("Annolid Bot", self)
            self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, self.label_dock)
            self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, self.file_dock)
            self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, self.timeline_dock)
            self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.ai_chat_dock)

            self.ai_chat_dock.visibilityChanged.connect(
                lambda visible: (
                    self.set_unrelated_docks_visible(True) if not visible else None
                )
            )

        def set_unrelated_docks_visible(self, visible: bool, exclude=None) -> None:
            AnnolidWindow.set_unrelated_docks_visible(self, visible, exclude=exclude)

        def toggleActions(self, value: bool = True) -> None:
            self.toggle_actions_calls.append(bool(value))

        def adjustScale(self, initial: bool = False) -> None:
            self.adjust_scale_calls.append(bool(initial))

        def paintCanvas(self) -> None:
            self.paint_canvas_calls += 1

        def setClean(self) -> None:
            self.dirty = False
            self.clean_calls += 1

    win = _EmptyCanvasHostWindow()
    try:
        win.resize(1200, 800)
        win.show()
        win.label_dock.show()
        win.file_dock.show()
        win.timeline_dock.show()
        win.ai_chat_dock.show()
        qapp.processEvents()

        assert win.canvas.isEnabled() is False

        # Opening Image Editing on an empty canvas switches to Create mode
        # and auto-hides all unrelated docks (including timeline and sibling bot).
        win.openImageEditing()
        qapp.processEvents()
        dock = win.image_editing_dock
        assert dock is not None
        assert dock.isVisible() is True
        assert dock.editor_widget.mode_combo.currentData() == "text_to_image"
        assert "Empty Canvas" in dock.editor_widget.frame_status_label.text()
        assert win.label_dock.isVisible() is False
        assert win.file_dock.isVisible() is False
        assert win.timeline_dock.isVisible() is False
        assert win.ai_chat_dock.isVisible() is False

        # Even if user switches mode while canvas is empty, _build_request routes
        # cleanly to text_to_image instead of failing with a missing-frame error.
        for empty_mode in ("image_to_image", "inpaint", "ref_image_edit"):
            req = dock._build_request(
                ImageEditingConfig(
                    variant="mobile",
                    mode=empty_mode,
                    prompt="a sunlit laboratory desk",
                    negative_prompt="",
                    width=512,
                    height=512,
                    steps=4,
                    cfg_scale=1.0,
                    text_guidance_scale=1.0,
                    image_guidance_scale=1.0,
                    seed=7,
                    num_images=1,
                    model_id=DREAMLITE2_REPO_ID,
                )
            )
            assert req.mode == "text_to_image"
            assert req.init_image is None

        # Finishing generation on an empty canvas auto-loads and activates the canvas
        # even when auto_load_canvas_cb is unchecked.
        assert dock.editor_widget.auto_load_canvas_cb.isChecked() is False
        gen_result = ImageEditResult(
            images=[Image.new("RGB", (96, 64), (40, 160, 90))],
            meta={"variant": "mobile", "runtime": "onnx"},
        )
        dock._handle_finished(gen_result)
        qapp.processEvents()

        assert win.canvas.isEnabled() is True
        assert win._viewer_stack.currentWidget() is win.canvas
        assert not win.canvas.pixmap.isNull()
        assert (win.image.width(), win.image.height()) == (96, 64)
        assert isinstance(win.imageData, QtGui.QImage)
        pil_loaded = win._get_pil_image_from_state()
        assert pil_loaded is not None
        assert pil_loaded.size == (96, 64)
        assert win.toggle_actions_calls == [True]
        assert win.adjust_scale_calls == [True]
        assert win.paint_canvas_calls == 1
        assert win.clean_calls == 1
        assert win.actions.saveAs.isEnabled() is True
        assert "Canvas Image" in dock.editor_widget.frame_status_label.text()

        # apply_edited_frame_to_canvas also handles an empty canvas cleanly.
        win.image = QtGui.QImage()
        win.imageData = None
        win.canvas.loadPixmap(QtGui.QPixmap())
        win.canvas.setEnabled(False)
        win._original_frame_qimage = None
        standalone_png = tmp_path / "standalone_gen.png"
        Image.new("RGB", (80, 40), (200, 90, 30)).save(standalone_png)
        assert win.apply_edited_frame_to_canvas(str(standalone_png)) is True
        assert win.canvas.isEnabled() is True
        assert (win.image.width(), win.image.height()) == (80, 40)

        # Closing/hiding Image Editing restores previously visible unrelated docks.
        dock.hide()
        qapp.processEvents()
        assert win.label_dock.isVisible() is True
        assert win.file_dock.isVisible() is True
        assert win.timeline_dock.isVisible() is True

        # When a video IS open, timeline_dock stays visible while other docks hide.
        win.video_file = str(tmp_path / "clip.mp4")
        win.frame_number = 0
        win.openImageEditing()
        qapp.processEvents()
        assert win.timeline_dock.isVisible() is True
        assert win.label_dock.isVisible() is False
        assert win.file_dock.isVisible() is False

        dock.hide()
        qapp.processEvents()
        assert win.label_dock.isVisible() is True
        assert win.file_dock.isVisible() is True

        dock.shutdown()
        for p in list(dock._pinned_temp_paths):
            p.unlink(missing_ok=True)
    finally:
        win.close()


def test_real_annolid_window_empty_canvas_image_editing_and_dock_autohide(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    from annolid.gui.app import AnnolidWindow

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    window = AnnolidWindow(config={})
    try:
        window.show()
        qapp.processEvents()

        # At startup with no file loaded, canvas is empty (and closeFile disables it).
        assert window.image.isNull() is True
        assert window.canvas.pixmap.isNull() is True
        window.closeFile()
        assert window.canvas.isEnabled() is False

        window.openImageEditing()
        qapp.processEvents()
        dock = window.image_editing_dock
        assert dock is not None
        assert dock.isVisible() is True
        assert dock.editor_widget.mode_combo.currentData() == "text_to_image"
        assert "Empty Canvas" in dock.editor_widget.frame_status_label.text()

        # All other docks on the main window should be auto-hidden.
        other_visible_docks = [
            d
            for d in window.findChildren(QtWidgets.QDockWidget)
            if d is not dock and d.isVisible()
        ]
        assert other_visible_docks == []

        # Generating an image on the empty canvas loads & enables the canvas immediately.
        gen_result = ImageEditResult(
            images=[Image.new("RGB", (128, 96), (50, 120, 210))],
            meta={"variant": "mobile", "runtime": "onnx"},
        )
        dock._handle_finished(gen_result)
        qapp.processEvents()

        assert window.canvas.isEnabled() is True
        assert not window.canvas.pixmap.isNull()
        assert (window.image.width(), window.image.height()) == (128, 96)
        pil_img = window._get_pil_image_from_state()
        assert pil_img is not None and pil_img.size == (128, 96)
        assert "Canvas Image" in dock.editor_widget.frame_status_label.text()

        # Closing Image Editing restores previously visible workspace docks.
        dock.hide()
        qapp.processEvents()
        restored_visible = [
            d
            for d in window.findChildren(QtWidgets.QDockWidget)
            if d is not dock and d.isVisible()
        ]
        assert len(restored_visible) > 0

        dock.shutdown()
        for p in list(dock._pinned_temp_paths):
            p.unlink(missing_ok=True)
    finally:
        window.close()


def test_residual_risks_minimize_closefile_create_iteration_and_cleanup(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    from annolid.gui.app import AnnolidWindow

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    window = AnnolidWindow(config={})
    try:
        window.show()
        qapp.processEvents()

        window.openImageEditing()
        qapp.processEvents()
        dock = window.image_editing_dock
        assert dock is not None
        assert (
            dock.editor_widget.auto_load_canvas_cb.text()
            == "Auto-load generated image to canvas"
        )

        # 1. Parent minimize emits visibilityChanged(False) while dock.isHidden() is False:
        #    unrelated docks must remain hidden and _hid_unrelated_docks stays True.
        dock.visibilityChanged.emit(False)
        qapp.processEvents()
        assert dock._hid_unrelated_docks is True
        other_visible = [
            d
            for d in window.findChildren(QtWidgets.QDockWidget)
            if d is not dock and d.isVisible()
        ]
        assert other_visible == []

        # 2. First Create generation loads (64x64) onto empty canvas; iterating in
        #    Create mode with a different aspect ratio (128x64) replaces the clean,
        #    unannotated generated canvas image without squashing dimensions.
        first_res = ImageEditResult(
            images=[Image.new("RGB", (64, 64), (30, 90, 180))],
            meta={"variant": "mobile", "runtime": "onnx", "mode": "text_to_image"},
        )
        dock._handle_finished(first_res)
        qapp.processEvents()
        assert (window.image.width(), window.image.height()) == (64, 64)

        second_res = ImageEditResult(
            images=[Image.new("RGB", (128, 64), (190, 70, 40))],
            meta={"variant": "mobile", "runtime": "onnx", "mode": "text_to_image"},
        )
        dock._handle_finished(second_res)
        qapp.processEvents()
        assert (window.image.width(), window.image.height()) == (128, 64)

        # 3. display_generated_image clears stale labelList items, edit mask, and
        #    compare overlay.
        dock.set_mode("inpaint")
        assert (
            dock.editor_widget.auto_load_canvas_cb.text()
            == "Auto-apply edit to frame (keeps shapes)"
        )
        dock.set_mask_brush_active(True)
        mask_arr = np.zeros((64, 128), dtype=np.uint8)
        mask_arr[10:30, 10:30] = 255
        window.canvas.setEditMaskFromArray(mask_arr)
        window.canvas.setFrameComparePixmap(QtGui.QPixmap.fromImage(window.image))
        window.canvas.setFrameCompareEnabled(True)
        assert window.canvas.hasEditMask() is True
        assert window.canvas.isFrameCompareEnabled() is True
        window.labelList.addItem("stale_label")
        assert window.labelList.count() == 1

        fresh_png = tmp_path / "fresh_generated.png"
        Image.new("RGB", (96, 48), (40, 180, 120)).save(fresh_png)
        window.display_generated_image(str(fresh_png))
        qapp.processEvents()
        assert window.labelList.count() == 0
        assert window.canvas.hasEditMask() is False
        assert window.canvas.isEditMaskModeActive() is False
        assert window.canvas.isFrameCompareEnabled() is False
        assert (window.image.width(), window.image.height()) == (96, 48)

        # 4. File -> Close resets self.image to null, updates dock to Empty Canvas,
        #    and lands back in Create mode ready to generate again.
        window.closeFile()
        qapp.processEvents()
        assert window.image.isNull() is True
        assert dock._has_active_canvas_image() is False
        assert dock.editor_widget.mode_combo.currentData() == "text_to_image"
        assert "Empty Canvas" in dock.editor_widget.frame_status_label.text()

        # 5. Restoring unrelated docks when dock is in _other_docks_states must not
        #    trigger a re-hide feedback loop.
        dock.hide()
        qapp.processEvents()
        assert dock._hid_unrelated_docks is False
        label_dock = window.shape_dock
        label_dock.hide()
        dock.hide()
        window._other_docks_states = {label_dock: True, dock: True}
        window.set_unrelated_docks_visible(True)
        qapp.processEvents()
        assert label_dock.isVisible() is True
        assert dock.isVisible() is True

        dock.shutdown()
        for p in list(dock._pinned_temp_paths):
            p.unlink(missing_ok=True)
    finally:
        window.close()


def test_dreamlite2_unload_delegates_to_clear_device_cache_and_variant_switch_resets_mismatched_onnx(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import annolid.image_editing.backend as backend_mod
    import annolid.utils.devices as devices_mod
    from annolid.gui.widgets.image_editing_panel import ImageEditingWidget

    assert backend_mod.clear_device_cache is devices_mod.clear_device_cache
    clear_calls: list[bool] = []
    monkeypatch.setattr(
        backend_mod,
        "clear_device_cache",
        lambda *_a, collect_gc=False, **_kw: clear_calls.append(bool(collect_gc)),
    )
    backend = backend_mod.DreamLite2Backend(variant="mobile")
    backend.unload()
    assert clear_calls == [True]

    # Switching from a local mobile ONNX dir to base variant resets mismatched path
    onnx_dir = tmp_path / "dreamlite2-mobile-onnx-int8"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    (onnx_dir / "onnx_manifest.json").write_text(
        json.dumps({"variant": "mobile", "precision": "int8"}), encoding="utf-8"
    )
    for fname in (
        "vae_encoder.onnx",
        "vae_decoder.onnx",
        "transformer_down.onnx",
        "transformer_core.onnx",
        "text_encoder.onnx",
    ):
        (onnx_dir / fname).write_bytes(b"onnx")

    # Auto mode refuses to silently reuse a mobile ONNX dir when base is requested
    assert (
        backend_mod.resolve_dreamlite2_onnx_source(
            str(onnx_dir), variant="base", runtime="auto"
        )
        is None
    )

    monkeypatch.setattr(
        "annolid.image_editing.dreamlite2.onnx_export.find_local_dreamlite2_onnx_dir",
        lambda **_kw: None,
    )
    panel = ImageEditingWidget()
    try:
        panel.model_id_edit.setText(str(onnx_dir))
        onnx_idx = panel.runtime_combo.findData("onnx")
        panel.runtime_combo.setCurrentIndex(onnx_idx)
        base_idx = panel.variant_combo.findData("base")
        panel.variant_combo.setCurrentIndex(base_idx)
        qapp.processEvents()
        assert panel.model_id_edit.text().strip() == DREAMLITE2_REPO_ID
        assert panel.runtime_combo.currentData() == "auto"
    finally:
        panel.close()
