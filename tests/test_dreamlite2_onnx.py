"""Tests for DreamLite2 ONNX export, optimization (FP16/INT8/Hybrid), and pure-ORT inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List

import numpy as np
from PIL import Image
import pytest
from qtpy import QtCore, QtWidgets

from annolid.engine.models.image_edit import ImageEditPlugin
from annolid.gui.widgets.image_editing_widget import (
    ImageEditingDockWidget,
    _OnnxExportResult,
)
from annolid.image_editing.backend import (
    DreamLite2Backend,
    create_backend,
    resolve_dreamlite2_onnx_source,
)
from annolid.image_editing.dreamlite2.onnx_export import (
    ONNX_MANIFEST_FILENAME,
    ONNX_REPORT_FILENAME,
    DreamLite2OnnxExportConfig,
    _check_sufficient_disk_space,
    _onnx_unit_lower_solve,
    default_dreamlite2_onnx_dir,
    export_dreamlite2_to_onnx,
    find_local_dreamlite2_onnx_dir,
    is_dreamlite2_onnx_dir,
    quantize_onnx_weight_only_int8,
)
from annolid.image_editing.dreamlite2.onnx_pipeline import (
    DreamLite2OnnxPipeline,
    _ResilientOrtSession,
    build_flow_match_schedule,
    resolve_ort_providers,
)
from annolid.image_editing.errors import (
    BackendNotAvailableError,
    EditCancelledError,
    ImageEditingError,
)
from annolid.image_editing.types import ImageEditRequest


def _make_mini_tokenizer(tmp_path: Path):
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    vocab = {"<pad>": 0, "<unk>": 1, "<|im_start|>": 2, "<|im_end|>": 3}
    for (
        ch
    ) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n:,.-()'\"":
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok_raw = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab, merges=[]))
    tok_raw.pre_tokenizer = tokenizers.pre_tokenizers.Split("", behavior="isolated")
    tok_path = tmp_path / "mini_tok.json"
    tok_raw.save(str(tok_path))
    return transformers.PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path), pad_token="<pad>", unk_token="<unk>"
    )


def _make_mini_pipeline(
    tmp_path: Path,
    *,
    cfg_free: bool = True,
    interleaved: bool = False,
    require_onnx: bool = True,
):
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5Config") or not hasattr(
        transformers, "Qwen3_5ForConditionalGeneration"
    ):
        pytest.skip("transformers>=5.16.1 with Qwen3_5 support required")
    if require_onnx:
        pytest.importorskip("onnx")
        pytest.importorskip("onnxruntime")

    from annolid.image_editing.dreamlite2.pipeline_common import build_scheduler
    from annolid.image_editing.dreamlite2.taef2 import TAEF2Wrapper
    from annolid.image_editing.dreamlite2.transformer import (
        DreamLite2Transformer2DModel,
    )

    tok = _make_mini_tokenizer(tmp_path)
    qcfg = transformers.Qwen3_5Config(
        text_config={
            "vocab_size": len(tok),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
        },
    )
    qwen = transformers.Qwen3_5ForConditionalGeneration(qcfg).eval()
    tr_kw: dict[str, Any] = {
        "in_channels": 32,
        "out_channels": 32,
        "num_attention_heads": 2,
        "attention_head_dim": 16,
        "num_layers": 2,
        "num_cross_attention_heads": 2,
        "cross_attention_head_dim": 16,
        "cross_attention_dim": 32,
        "caption_channels": 32,
        "mlp_ratio": 2.0,
        "qk_norm": "rms_norm",
        "down_blocks": 2,
        "up_blocks": 2,
        "down_width": 32,
        "down_kernel_size": 3,
        "down_ffn_ratio": 2,
        "use_rope": True,
    }
    if interleaved:
        tr_kw["full_attention_layer_indices"] = [0]
    else:
        tr_kw["full_attention_layers_before"] = 1
        tr_kw["full_attention_layers_after"] = 1

    tr = DreamLite2Transformer2DModel(**tr_kw).eval()
    vae = TAEF2Wrapper(model_path=None, latent_channels=32).eval()

    class _MiniPipe:
        def __init__(self) -> None:
            self.cfg_free = cfg_free
            self.default_num_inference_steps = 2
            self.default_guidance_scale = 1.0 if cfg_free else 4.0
            self.default_text_guidance_scale = 1.0 if cfg_free else 3.0
            self.default_image_guidance_scale = 1.0 if cfg_free else 1.5
            self.tokenizer = tok
            self.text_encoder = qwen
            self.transformer = tr
            self.vae = vae
            self.scheduler = build_scheduler()

    return _MiniPipe()


def test_flow_match_scheduler_numpy_matches_diffusers() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from annolid.image_editing.dreamlite2.pipeline_common import (
        _configure_sampling_timesteps,
        build_scheduler,
    )

    sched = build_scheduler()
    for (h, w), steps in [((1024, 1024), 4), ((768, 1280), 8), ((512, 512), 20)]:
        _configure_sampling_timesteps(
            sched,
            num_steps=steps,
            height=h,
            width=w,
            vae_scale_factor=8,
            device="cpu",
        )
        ts_np, sig_np = build_flow_match_schedule(
            num_steps=steps,
            height=h,
            width=w,
            scheduler_config=dict(sched.config),
        )
        assert float(np.max(np.abs(sched.timesteps.numpy() - ts_np))) < 1e-4
        assert float(np.max(np.abs(sched.sigmas.numpy() - sig_np))) < 1e-6


@pytest.mark.parametrize("precision", ["fp32", "fp16", "int8", "hybrid"])
def test_dreamlite2_onnx_export_all_precisions_and_parity(
    tmp_path: Path, precision: str
) -> None:
    mini_pipe = _make_mini_pipeline(
        tmp_path, cfg_free=True, interleaved=(precision == "hybrid")
    )
    out_dir = tmp_path / f"onnx_{precision}"
    stages: List[str] = []

    report = export_dreamlite2_to_onnx(
        DreamLite2OnnxExportConfig(
            output_dir=out_dir,
            variant="mobile",
            precision=precision,  # type: ignore[arg-type]
            verify=True,
            benchmark=(precision == "int8"),
            text_seq_len=96,
        ),
        pipeline=mini_pipe,
        progress_callback=lambda msg, _s, _t: stages.append(msg),
    )

    assert is_dreamlite2_onnx_dir(out_dir) is True
    assert (out_dir / ONNX_MANIFEST_FILENAME).is_file()
    assert (out_dir / ONNX_REPORT_FILENAME).is_file()
    assert (out_dir / "tokenizer" / "tokenizer.json").is_file()
    for comp in (
        "vae_encoder.onnx",
        "vae_decoder.onnx",
        "transformer_down.onnx",
        "transformer_core.onnx",
        "text_encoder.onnx",
    ):
        assert (out_dir / comp).is_file()

    assert stages
    assert report.total_size_mb > 0.0
    for key in (
        "vae_encoder",
        "vae_decoder",
        "transformer_t2i",
        "transformer_edit",
        "text_encoder",
    ):
        metrics = report.parity[key]
        assert metrics["finite"] is True
        assert metrics["cosine_similarity"] > 0.999
        if precision == "fp32":
            assert metrics["max_abs_diff"] < 1e-4

    if precision == "int8":
        assert "transformer_step_onnx_ms" in report.benchmark
        assert "vae_decode_onnx_ms" in report.benchmark
        assert "text_encoder_onnx_ms" in report.benchmark
        # Protected VAE stays FP32; DiT uses A8W8 INT8 and Qwen3.5 text uses W8A32 INT8.
        assert report.components["vae_encoder"]["precision"] == "fp32"
        assert report.components["transformer_core"]["precision"] == "int8"
        assert report.components["transformer_core"]["quantization_scheme"] == "a8w8"
        assert report.components["text_encoder"]["precision"] == "int8"
        assert report.components["text_encoder"]["quantization_scheme"] == "w8a32"
        assert "full_cosine_similarity" in report.parity["text_encoder"]


def test_dreamlite2_onnx_pipeline_modes_cfg_and_prompt_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Export a Base (3-branch dual-CFG) bundle to cover both CFG and multi-ref paths.
    mini_pipe = _make_mini_pipeline(tmp_path, cfg_free=False)
    out_dir = tmp_path / "onnx_base_int8"
    export_dreamlite2_to_onnx(
        DreamLite2OnnxExportConfig(
            output_dir=out_dir,
            variant="base",
            precision="int8",
            verify=False,
            text_seq_len=96,
        ),
        pipeline=mini_pipe,
    )

    # Keep unit test fast by overriding bucket list to compact 64x64 / 96x64 / 64x96 grids.
    import annolid.image_editing.dreamlite2.onnx_pipeline as op

    monkeypatch.setattr(
        op,
        "DEFAULT_IMAGE_BUCKETS",
        ((64, 64), (64, 96), (96, 64)),
    )

    pipe = DreamLite2OnnxPipeline.from_pretrained(out_dir, provider="cpu")
    assert pipe.cfg_free is False
    assert pipe.device == "cpu"

    # Count actual text_encoder ORT invocations to verify prompt LRU cache hits.
    te_calls = 0
    orig_run_te = pipe._run_text_encoder_raw

    def _counting_te(ids, mask):
        nonlocal te_calls
        te_calls += 1
        return orig_run_te(ids, mask)

    monkeypatch.setattr(pipe, "_run_text_encoder_raw", _counting_te)

    # 1. T2I with CFG (positive + negative prompt -> 2 text-encoder calls first time, 0 on repeat!).
    t2i_imgs = pipe(
        prompt="a brown mouse",
        negative_prompt="blurry",
        height=64,
        width=64,
        num_inference_steps=2,
        guidance_scale=3.0,
        seed=11,
    )
    assert len(t2i_imgs) == 1 and t2i_imgs[0].size == (64, 64)
    first_te_calls = te_calls
    assert first_te_calls == 2

    # Repeat same prompt -> 100% prompt cache hit (0 new text-encoder calls)!
    t2i_repeat = pipe(
        prompt="a brown mouse",
        negative_prompt="blurry",
        height=64,
        width=64,
        num_inference_steps=2,
        guidance_scale=3.0,
        seed=12,
    )
    assert len(t2i_repeat) == 1
    assert te_calls == first_te_calls

    # 2. Single-image Edit (exercises batched target+ref Down-wing optimization!).
    base_img = Image.new("RGB", (96, 64), (80, 120, 160))
    edited = pipe.edit(
        prompt="brighten arena",
        images=[base_img],
        height=64,
        width=96,
        num_inference_steps=2,
        seed=13,
    )
    assert len(edited) == 1 and edited[0].size == (96, 64)

    # 3. Multi-reference Compose with DIFFERENT aspect ratios (96x64 + 64x96 -> same M=6 tokens!).
    ref_portrait = Image.new("RGB", (64, 96), (200, 90, 40))
    composed = pipe.edit(
        prompt="place portrait object on floor",
        images=[base_img, ref_portrait],
        height=64,
        width=96,
        num_inference_steps=2,
        seed=14,
    )
    assert len(composed) == 1 and composed[0].size == (96, 64)

    # 4. Cooperative cancellation raises EditCancelledError immediately.
    with pytest.raises(EditCancelledError):
        pipe(
            prompt="cancelled",
            height=64,
            width=64,
            num_inference_steps=2,
            cancel_check=lambda: True,
        )

    pipe.unload()
    assert pipe._ready is False


def test_dreamlite2_backend_auto_detects_onnx_and_inpaint_preserves_unmasked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mini_pipe = _make_mini_pipeline(tmp_path, cfg_free=True)
    out_dir = tmp_path / "onnx_mobile"
    export_dreamlite2_to_onnx(
        DreamLite2OnnxExportConfig(
            output_dir=out_dir,
            variant="mobile",
            precision="int8",
            verify=False,
            text_seq_len=96,
        ),
        pipeline=mini_pipe,
    )

    import annolid.image_editing.dreamlite2.onnx_pipeline as op

    monkeypatch.setattr(op, "DEFAULT_IMAGE_BUCKETS", ((64, 64),))

    # Auto-detect ONNX directory with runtime="auto"
    backend = create_backend(model_id=str(out_dir), runtime="auto", onnx_provider="cpu")
    src = Image.new("RGB", (64, 64), (10, 200, 30))
    mask = Image.new("L", (64, 64), 0)
    for y in range(20, 44):
        for x in range(20, 44):
            mask.putpixel((x, y), 255)

    res = backend.run(
        ImageEditRequest(
            mode="inpaint",
            prompt="remove mark",
            init_image=src,
            mask_image=mask,
            steps=2,
            seed=5,
            preserve_unmasked=True,
        )
    )
    assert res.meta["runtime"] == "onnx"
    assert res.meta["dtype"] == "onnx-int8"
    assert res.images[0].size == (64, 64)
    # Corner pixel outside mask is strictly preserved!
    assert res.images[0].getpixel((2, 2)) == (10, 200, 30)
    backend.unload()

    # Requesting runtime="onnx" with no matching local ONNX bundle fails clearly in offline mode.
    isolated = tmp_path / "empty_home"
    isolated.mkdir()
    monkeypatch.setenv("HOME", str(isolated))
    monkeypatch.setenv("ANNOLID_MODELS_DIR", str(isolated / "models"))
    monkeypatch.delenv("ANNOLID_DREAMLITE2_ONNX_DIR", raising=False)
    monkeypatch.chdir(isolated)
    bad_backend = DreamLite2Backend(
        model_id="ByteDance/DreamLite2", runtime="onnx", local_files_only=True
    )
    with pytest.raises(BackendNotAvailableError, match="onnx_manifest.json"):
        bad_backend.run(
            ImageEditRequest(mode="text_to_image", prompt="hi", width=64, height=64)
        )

    assert resolve_ort_providers("cpu") == ["CPUExecutionProvider"]


def test_dreamlite2_onnx_cli_export_and_onnx_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mini_pipe = _make_mini_pipeline(tmp_path, cfg_free=True)
    onnx_dir = tmp_path / "cli_onnx_bundle"
    plugin = ImageEditPlugin()
    parser = argparse.ArgumentParser()
    plugin.add_predict_args(parser)

    # 1. CLI --export-onnx delegates cleanly and prints JSON report.
    import annolid.image_editing.dreamlite2.onnx_export as oe
    import annolid.infrastructure.capabilities as caps

    monkeypatch.setattr(caps, "ensure_capability", lambda *_a, **_kw: None)
    orig_export = oe.export_dreamlite2_to_onnx
    monkeypatch.setattr(
        oe,
        "export_dreamlite2_to_onnx",
        lambda cfg, **kw: orig_export(
            DreamLite2OnnxExportConfig(
                output_dir=cfg.output_dir,
                variant=cfg.variant or "mobile",
                precision=cfg.precision,
                verify=False,
                text_seq_len=96,
            ),
            pipeline=mini_pipe,
        ),
    )

    export_args = parser.parse_args(
        ["--export-onnx", str(onnx_dir), "--precision", "int8", "--no-verify-onnx"]
    )
    rc = plugin.predict(export_args)
    assert rc == 0
    exported_json = json.loads(capsys.readouterr().out)
    assert exported_json["precision"] == "int8"
    assert is_dreamlite2_onnx_dir(onnx_dir) is True

    # 2. CLI --model-id <onnx_dir> --runtime onnx runs end-to-end and saves output PNG!
    out_png = tmp_path / "cli_out.png"
    run_args = parser.parse_args(
        [
            "--model-id",
            str(onnx_dir),
            "--runtime",
            "onnx",
            "--onnx-provider",
            "cpu",
            "--prompt",
            "a laboratory mouse",
            "--width",
            "64",
            "--height",
            "64",
            "--steps",
            "2",
            "--seed",
            "9",
            "--output",
            str(out_png),
        ]
    )
    rc2 = plugin.predict(run_args)
    assert rc2 == 0
    run_json = json.loads(capsys.readouterr().out)
    assert run_json["meta"]["runtime"] == "onnx"
    assert out_png.is_file()


def test_dreamlite2_gui_dock_onnx_controls_and_export_finish(
    qapp, tmp_path: Path
) -> None:
    class _DummyWindow(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = None
            self.settings = QtCore.QSettings(
                str(tmp_path / "onnx_gui.ini"), QtCore.QSettings.IniFormat
            )

    win = _DummyWindow()
    dock = ImageEditingDockWidget(win)
    ed = dock.editor_widget

    # Runtime & ONNX EP controls propagate into emitted ImageEditingConfig.
    ed.prompt_edit.setPlainText("clean bedding")
    onnx_idx = ed.runtime_combo.findData("onnx")
    assert onnx_idx >= 0
    ed.runtime_combo.setCurrentIndex(onnx_idx)
    cpu_idx = ed.onnx_provider_combo.findData("cpu")
    assert cpu_idx >= 0
    ed.onnx_provider_combo.setCurrentIndex(cpu_idx)

    cfg = ed._collect_config()
    assert cfg is not None
    assert cfg.runtime == "onnx"
    assert cfg.onnx_provider == "cpu"

    # Handling _OnnxExportResult updates model_id_edit, switches to ONNX runtime, and shows summary.
    exported_dir = str(tmp_path / "exported_onnx")
    dock._handle_finished(
        _OnnxExportResult(
            report={
                "output_dir": exported_dir,
                "precision": "int8",
                "total_size_mb": 420.5,
                "compression_ratio": 3.45,
            }
        )
    )
    assert ed.model_id_edit.text() == exported_dir
    assert ed.runtime_combo.currentData() == "onnx"
    assert "INT8" in ed.status_label.text()
    assert "420.5 MB" in ed.status_label.text()
    dock.shutdown()


def test_pytorch_pipeline_prompt_cache_skips_redundant_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    mini = _make_mini_pipeline(tmp_path, cfg_free=True, require_onnx=False)
    from annolid.image_editing.dreamlite2.pipeline import DreamLite2MobilePipeline

    pipe = object.__new__(DreamLite2MobilePipeline)
    pipe.tokenizer = mini.tokenizer
    pipe.text_encoder = mini.text_encoder
    pipe.transformer = mini.transformer
    pipe.vae = mini.vae
    pipe.scheduler = mini.scheduler
    pipe.device = "cpu"
    pipe.dtype = torch.float32
    pipe.negative_embeds = None
    pipe.negative_mask = None
    pipe._negative_prompt_cached = None
    from collections import OrderedDict

    pipe._prompt_cache = OrderedDict()
    pipe._ready = True

    calls = 0
    import annolid.image_editing.dreamlite2.pipeline as pl

    orig_encode = pl.encode_edit_prompts

    def _counting_encode(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(pl, "encode_edit_prompts", _counting_encode)
    e1, m1 = pipe._encode_prompts_cached(["remove floor cable"], edit_mode=True)
    e2, m2 = pipe._encode_prompts_cached(["remove floor cable"], edit_mode=True)
    assert calls == 1
    assert torch.equal(e1, e2) and torch.equal(m1, m2)


def test_quantize_onnx_weight_only_int8_handles_outlier_activations(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    torch.manual_seed(7)
    mlp = torch.nn.Sequential(
        torch.nn.Linear(64, 128),
        torch.nn.GELU(),
        torch.nn.Linear(128, 64),
    ).eval()

    fp32_path = tmp_path / "mlp_fp32.onnx"
    w8_path = tmp_path / "mlp_w8a32.onnx"
    dummy = torch.randn(2, 16, 64, dtype=torch.float32)
    torch.onnx.export(
        mlp,
        (dummy,),
        str(fp32_path),
        opset_version=17,
        input_names=["x"],
        output_names=["y"],
        dynamo=False,
    )

    w8_bytes = quantize_onnx_weight_only_int8(
        fp32_path, w8_path, protect_leaf_heads=False, compress_embeddings_fp16=False
    )
    assert w8_bytes < fp32_path.stat().st_size * 0.45

    model = onnx.load(str(w8_path))
    op_types = {node.op_type for node in model.graph.node}
    assert "DequantizeLinear" in op_types
    assert "DynamicQuantizeLinear" not in op_types

    # Inject a strong 50x outlier channel like Qwen3.5 hidden states; W8A32 keeps >0.999 parity.
    rng = np.random.default_rng(19)
    x_np = rng.standard_normal((2, 16, 64)).astype(np.float32)
    x_np[:, :, 0] *= 50.0
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_w8 = ort.InferenceSession(str(w8_path), providers=["CPUExecutionProvider"])
    y_ref = sess_fp32.run(None, {"x": x_np})[0].ravel().astype(np.float64)
    y_w8 = sess_w8.run(None, {"x": x_np})[0].ravel().astype(np.float64)
    cos = float(np.dot(y_ref, y_w8) / (np.linalg.norm(y_ref) * np.linalg.norm(y_w8)))
    assert cos > 0.999


def test_export_rollback_on_cancel_and_stale_artifact_cleanup(tmp_path: Path) -> None:
    mini_pipe = _make_mini_pipeline(tmp_path, cfg_free=True)

    # 1. Cancellation mid-export rolls back a brand-new output directory cleanly.
    cancelled_dir = tmp_path / "cancelled_bundle"
    seen_steps: List[int] = []

    with pytest.raises(EditCancelledError):
        export_dreamlite2_to_onnx(
            DreamLite2OnnxExportConfig(
                output_dir=cancelled_dir,
                variant="mobile",
                precision="int8",
                verify=False,
                text_seq_len=96,
            ),
            pipeline=mini_pipe,
            progress_callback=lambda _msg, step, _tot: seen_steps.append(step),
            cancel_check=lambda: len(seen_steps) >= 2,
        )
    assert not cancelled_dir.exists()

    # 2. Re-exporting with include_text_encoder=False removes stale text_encoder + work dirs.
    reuse_dir = tmp_path / "reuse_bundle"
    export_dreamlite2_to_onnx(
        DreamLite2OnnxExportConfig(
            output_dir=reuse_dir,
            variant="mobile",
            precision="fp32",
            include_text_encoder=True,
            verify=False,
            text_seq_len=96,
        ),
        pipeline=mini_pipe,
    )
    assert (reuse_dir / "text_encoder.onnx").is_file()
    stale_data = reuse_dir / "text_encoder.onnx.data"
    stale_data.write_bytes(b"stale")
    stale_work = reuse_dir / ".dreamlite2_onnx_work_leftover"
    stale_work.mkdir()
    (stale_work / "junk.onnx").write_bytes(b"junk")

    export_dreamlite2_to_onnx(
        DreamLite2OnnxExportConfig(
            output_dir=reuse_dir,
            variant="mobile",
            precision="fp32",
            include_text_encoder=False,
            verify=False,
            text_seq_len=96,
        ),
        pipeline=mini_pipe,
    )
    assert not (reuse_dir / "text_encoder.onnx").exists()
    assert not stale_data.exists()
    assert not stale_work.exists()


def test_check_sufficient_disk_space_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil as _shutil

    gib = 1024**3
    monkeypatch.setattr(
        _shutil,
        "disk_usage",
        lambda _p: _shutil._ntuple_diskusage(10 * gib, 8 * gib, int(1.2 * gib)),
    )
    with pytest.raises(ImageEditingError, match="Insufficient free disk space"):
        _check_sufficient_disk_space(tmp_path, include_text_encoder=False)

    monkeypatch.setattr(
        _shutil,
        "disk_usage",
        lambda _p: _shutil._ntuple_diskusage(10 * gib, 6 * gib, int(4.0 * gib)),
    )
    _check_sufficient_disk_space(tmp_path, include_text_encoder=False)
    with pytest.raises(ImageEditingError, match="6.0 GiB"):
        _check_sufficient_disk_space(tmp_path, include_text_encoder=True)


def test_resilient_ort_session_runtime_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")

    class _AddOne(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    model_path = tmp_path / "add_one.onnx"
    torch.onnx.export(
        _AddOne().eval(),
        (torch.zeros(1, 4, dtype=torch.float32),),
        str(model_path),
        opset_version=17,
        input_names=["x"],
        output_names=["y"],
        dynamo=False,
    )

    real_cls = ort.InferenceSession

    class _FailingAccelSession:
        def __init__(self, path, sess_options=None, providers=None):
            self._providers = list(providers or ["CPUExecutionProvider"])
            self._real = real_cls(
                path, sess_options=sess_options, providers=["CPUExecutionProvider"]
            )

        def get_providers(self):
            return list(self._providers)

        def get_inputs(self):
            return self._real.get_inputs()

        def get_outputs(self):
            return self._real.get_outputs()

        def run(self, output_names, input_feed, run_options=None):
            if self._providers != ["CPUExecutionProvider"]:
                raise RuntimeError("Simulated CoreML dynamic shape error")
            return self._real.run(output_names, input_feed, run_options=run_options)

    monkeypatch.setattr(ort, "InferenceSession", _FailingAccelSession)
    sess = _ResilientOrtSession(
        model_path,
        sess_options=ort.SessionOptions(),
        providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    assert "CoreMLExecutionProvider" in sess.get_providers()

    out = sess.run(None, {"x": np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)})[0]
    assert np.allclose(out, np.array([[2.0, 3.0, 4.0, 5.0]], dtype=np.float32))
    assert sess.get_providers() == ["CPUExecutionProvider"]


def test_onnx_pipeline_edit_input_validation_parity(tmp_path: Path) -> None:
    pipe = object.__new__(DreamLite2OnnxPipeline)
    pipe._ready = True
    pipe.cfg_free = False
    pipe.default_text_guidance_scale = 4.0
    pipe.default_image_guidance_scale = 1.5
    pipe.default_num_inference_steps = 4
    img = Image.new("RGB", (64, 64), (100, 100, 100))

    with pytest.raises(ValueError, match="guidance"):
        pipe.edit(prompt="x", images=[img], text_guidance_scale=-1.0)
    with pytest.raises(ValueError, match="guidance"):
        pipe.edit(prompt="x", images=[img], image_guidance_scale=-0.5)
    with pytest.raises(TypeError, match="PIL.Image.Image"):
        pipe.edit(prompt="x", images=["not_a_pil_image"])  # type: ignore[list-item]


def test_onnx_unit_lower_solve_block_inversion_numerically_stable_64x64() -> None:
    """Verify 64x64 block-recursive unit lower-triangular solve avoids FP32 cancellation."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    # Entries O(0.5) on a full 64x64 chunk cause L^32 to overflow under Neumann series.
    a = torch.eye(64) + torch.tril(torch.randn(2, 4, 64, 64) * 0.5, diagonal=-1)
    b = torch.randn(2, 4, 64, 128)
    ref = torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
    got = _onnx_unit_lower_solve(a, b)
    rel_err = float((ref - got).norm() / ref.norm())
    assert torch.all(torch.isfinite(got))
    assert rel_err < 1e-5

    # Also cover non-power-of-two chunk sizes (e.g., 50 -> padded to 64 and sliced back).
    a50 = torch.eye(50) + torch.tril(torch.randn(1, 2, 50, 50) * 0.3, diagonal=-1)
    b50 = torch.randn(1, 2, 50, 32)
    ref50 = torch.linalg.solve_triangular(a50, b50, upper=False, unitriangular=True)
    got50 = _onnx_unit_lower_solve(a50, b50)
    assert got50.shape == ref50.shape
    assert float((ref50 - got50).norm() / ref50.norm()) < 1e-5


def test_local_onnx_auto_discovery_backend_gui_and_cli(
    qapp,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify default ByteDance/DreamLite2 auto-discovers ~/.annolid/models ONNX bundles."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("ANNOLID_DREAMLITE2_ONNX_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    mini_pipe = _make_mini_pipeline(tmp_path, cfg_free=True)
    bundle_dir = default_dreamlite2_onnx_dir(variant="mobile", precision="int8")
    assert (
        bundle_dir == fake_home / ".annolid" / "models" / "dreamlite2-mobile-onnx-int8"
    )
    export_dreamlite2_to_onnx(
        DreamLite2OnnxExportConfig(
            output_dir=bundle_dir,
            variant="mobile",
            precision="int8",
            include_text_encoder=True,
            verify=False,
            text_seq_len=96,
        ),
        pipeline=mini_pipe,
    )

    # 1. Discovery finds mobile bundle, skips mismatched variant, and respects runtime='pytorch'.
    assert find_local_dreamlite2_onnx_dir(variant="mobile") == bundle_dir.resolve()
    assert find_local_dreamlite2_onnx_dir(variant="base") is None
    assert resolve_dreamlite2_onnx_source(
        "ByteDance/DreamLite2", variant="mobile", runtime="auto"
    ) == str(bundle_dir.resolve())
    assert (
        resolve_dreamlite2_onnx_source(
            "ByteDance/DreamLite2", variant="mobile", runtime="pytorch"
        )
        is None
    )

    # 2. Backend with default model_id='ByteDance/DreamLite2' & runtime='auto' runs ONNX (no HF download!).
    backend = create_backend(
        model_id="ByteDance/DreamLite2",
        variant="mobile",
        runtime="auto",
        onnx_provider="cpu",
    )
    res = backend.run(
        ImageEditRequest(
            mode="text_to_image",
            prompt="brown mouse",
            width=64,
            height=64,
            steps=2,
            seed=3,
        )
    )
    assert res.meta["runtime"] == "onnx"
    backend.unload()

    # 3. GUI dock auto-populates local ONNX bundle & selects ONNX runtime on fresh settings.
    class _DummyWindow(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = None
            self.settings = QtCore.QSettings(
                str(tmp_path / "autodiscover_gui.ini"), QtCore.QSettings.IniFormat
            )

    win = _DummyWindow()
    dock = ImageEditingDockWidget(win)
    assert dock.editor_widget.model_id_edit.text() == str(bundle_dir.resolve())
    assert dock.editor_widget.runtime_combo.currentData() == "onnx"
    assert "local ONNX" in dock.editor_widget.status_label.text()
    dock.shutdown()

    # 4. CLI with default --model-id & --runtime auto discovers ONNX without ensure_capability('image_editing').
    cap_calls: List[str] = []
    import annolid.infrastructure.capabilities as caps

    monkeypatch.setattr(
        caps, "ensure_capability", lambda name, **_kw: cap_calls.append(name)
    )
    plugin = ImageEditPlugin()
    parser = argparse.ArgumentParser()
    plugin.add_predict_args(parser)
    out_png = tmp_path / "cli_auto_onnx.png"
    args = parser.parse_args(
        [
            "--prompt",
            "brown mouse",
            "--width",
            "64",
            "--height",
            "64",
            "--steps",
            "2",
            "--seed",
            "7",
            "--onnx-provider",
            "cpu",
            "--output",
            str(out_png),
        ]
    )
    assert plugin.predict(args) == 0
    assert cap_calls == ["image_editing_onnx"]
    payload = json.loads(capsys.readouterr().out)
    assert payload["meta"]["runtime"] == "onnx"
    assert out_png.is_file()


def test_onnx_hub_auto_download_resume_checksum_cancel_and_backend_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GitHub Release ONNX auto-download, SHA-256 checks, resume, cancel, and backend wiring."""
    import hashlib
    import io
    import annolid.image_editing.onnx_hub as hub
    from annolid.image_editing.onnx_hub import (
        DreamLite2OnnxAssetSpec,
        DreamLite2OnnxReleaseSpec,
        ensure_dreamlite2_onnx_bundle,
    )

    # Export a tiny real runnable ONNX bundle as our simulated GitHub Release payload.
    mini_pipe = _make_mini_pipeline(tmp_path, cfg_free=True)
    remote_src = tmp_path / "remote_release_src"
    export_dreamlite2_to_onnx(
        DreamLite2OnnxExportConfig(
            output_dir=remote_src,
            variant="mobile",
            precision="int8",
            include_text_encoder=True,
            verify=False,
            text_seq_len=96,
        ),
        pipeline=mini_pipe,
    )

    rel_files = (
        "vae_encoder.onnx",
        "vae_decoder.onnx",
        "transformer_down.onnx",
        "transformer_core.onnx",
        "text_encoder.onnx",
        "tokenizer/tokenizer.json",
        "onnx_manifest.json",
    )
    remote_blobs: dict[str, bytes] = {}
    asset_specs = []
    for rel in rel_files:
        raw = (remote_src / rel).read_bytes()
        asset_name = f"dreamlite2-mobile-onnx-int8--{Path(rel).name}"
        remote_blobs[asset_name] = raw
        asset_specs.append(
            DreamLite2OnnxAssetSpec(
                asset_name=asset_name,
                relative_path=rel,
                size_bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        )

    fake_release = DreamLite2OnnxReleaseSpec(
        variant="mobile",
        precision="int8",
        bundle_dirname="dreamlite2-mobile-onnx-int8",
        repo="healthonrails/annolid",
        tag="dreamlite2-onnx-v1",
        base_url="https://github.com/healthonrails/annolid/releases/download/dreamlite2-onnx-v1",
        license="CC BY-NC 4.0",
        assets=tuple(asset_specs),
    )
    monkeypatch.setitem(hub.PUBLISHED_DREAMLITE2_ONNX_RELEASES, "mobile", fake_release)

    fake_home = tmp_path / "user_home"
    fake_models = fake_home / ".annolid" / "models"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("ANNOLID_MODELS_DIR", str(fake_models))
    monkeypatch.delenv("ANNOLID_DREAMLITE2_ONNX_DIR", raising=False)
    monkeypatch.delenv("ANNOLID_DREAMLITE2_ONNX_NO_AUTO_DOWNLOAD", raising=False)
    monkeypatch.chdir(tmp_path)

    fetched: List[str] = []
    corrupt_next = {"flag": False}

    class _FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._buf = io.BytesIO(payload)
            self.headers = {"Content-Length": str(len(payload))}

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_safe_urlopen(req, **_kw):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        name = url.rsplit("/", 1)[-1]
        fetched.append(name)
        data = remote_blobs[name]
        if corrupt_next["flag"]:
            corrupt_next["flag"] = False
            data = b"CORRUPTED" + data[9:]
        return _FakeResponse(data)

    monkeypatch.setattr(hub, "safe_urlopen", _fake_safe_urlopen)

    # 1. Offline mode refuses to hit network.
    with pytest.raises(ImageEditingError, match="offline"):
        ensure_dreamlite2_onnx_bundle(variant="mobile", local_files_only=True)
    assert fetched == []

    # 2. Checksum mismatch rejects corrupted file and cleans .part.
    corrupt_next["flag"] = True
    with pytest.raises(ImageEditingError, match="Checksum mismatch"):
        ensure_dreamlite2_onnx_bundle(variant="mobile")
    assert not list((fake_models / "dreamlite2-mobile-onnx-int8").glob(".*.part"))

    # 3. Cooperative cancellation aborts cleanly without leaving partial manifest.
    with pytest.raises(EditCancelledError):
        ensure_dreamlite2_onnx_bundle(variant="mobile", cancel_check=lambda: True)
    assert not (
        fake_models / "dreamlite2-mobile-onnx-int8" / ONNX_MANIFEST_FILENAME
    ).exists()

    # 4. End-to-end DreamLite2Backend(runtime="auto") auto-downloads, caches, and runs ONNX!
    fetched.clear()
    progress_msgs: List[str] = []
    backend = create_backend(
        model_id="ByteDance/DreamLite2",
        variant="mobile",
        runtime="auto",
        onnx_provider="cpu",
    )
    res = backend.run(
        ImageEditRequest(
            mode="text_to_image",
            prompt="brown mouse",
            width=64,
            height=64,
            steps=2,
            seed=5,
        ),
        progress_callback=lambda msg, _s, _t: progress_msgs.append(msg),
    )
    assert res.meta["runtime"] == "onnx"
    assert res.meta["resolved_model_dir"] == str(
        (fake_models / "dreamlite2-mobile-onnx-int8").resolve()
    )
    assert len(fetched) == len(rel_files)
    assert any("Downloading DreamLite2 ONNX" in m for m in progress_msgs)
    backend.unload()

    # 5. Second call hits the local cache with ZERO HTTP requests!
    fetched.clear()
    cached_path = ensure_dreamlite2_onnx_bundle(variant="mobile")
    assert cached_path == (fake_models / "dreamlite2-mobile-onnx-int8").resolve()
    assert fetched == []

    # 6. Deleting one file resumes by downloading ONLY that single missing file!
    (cached_path / "vae_encoder.onnx").unlink()
    (cached_path / ONNX_MANIFEST_FILENAME).unlink()
    ensure_dreamlite2_onnx_bundle(variant="mobile")
    assert fetched == [
        "dreamlite2-mobile-onnx-int8--vae_encoder.onnx",
        "dreamlite2-mobile-onnx-int8--onnx_manifest.json",
    ]

    # 7. Concurrent downloads into the same cache dir use unique .part files and succeed.
    from concurrent.futures import ThreadPoolExecutor

    concurrent_dir = tmp_path / "concurrent_bundle"
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [
            pool.submit(
                ensure_dreamlite2_onnx_bundle,
                variant="mobile",
                cache_dir=concurrent_dir,
            )
            for _ in range(2)
        ]
        results = [f.result() for f in futs]
    assert results == [concurrent_dir.resolve(), concurrent_dir.resolve()]
    assert not list(concurrent_dir.rglob(".*.part"))
