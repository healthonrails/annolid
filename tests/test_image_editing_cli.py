"""CLI end-to-end tests for ``annolid-run predict image-edit`` (DreamLite2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

from PIL import Image
import pytest

from annolid.engine.cli import main as annolid_run
from annolid.image_editing.types import (
    DREAMLITE2_REPO_ID,
    ImageEditRequest,
    ImageEditResult,
)


def test_annolid_run_image_edit_list_variants(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = annolid_run(["predict", "image-edit", "--list-variants"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["repo_id"] == DREAMLITE2_REPO_ID
    names = [v["name"] for v in payload["variants"]]
    assert names == ["mobile", "base"]
    by_name = {v["name"]: v for v in payload["variants"]}
    assert by_name["mobile"]["default_steps"] == 4
    assert by_name["mobile"]["cfg_free"] is True
    assert by_name["base"]["default_steps"] == 20
    assert by_name["base"]["cfg_free"] is False


def test_annolid_run_image_edit_dreamlite2_t2i_and_inpaint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recorded_backends: List[dict[str, Any]] = []
    recorded_requests: List[ImageEditRequest] = []

    class _FakeDreamLite2Backend:
        name = "dreamlite2"

        def run(self, request: ImageEditRequest) -> ImageEditResult:
            recorded_requests.append(request)
            w = request.width or (
                request.init_image.width if request.init_image else 64
            )
            h = request.height or (
                request.init_image.height if request.init_image else 48
            )
            imgs = [
                Image.new("RGB", (w, h), (30 * (idx + 1), 80, 160))
                for idx in range(request.num_images)
            ]
            return ImageEditResult(
                images=imgs,
                meta={
                    "backend": "dreamlite2",
                    "variant": "mobile",
                    "mode": request.mode,
                },
            )

    def _fake_create_backend(**kwargs: Any) -> _FakeDreamLite2Backend:
        recorded_backends.append(kwargs)
        return _FakeDreamLite2Backend()

    monkeypatch.setattr(
        "annolid.infrastructure.capabilities.ensure_capability",
        lambda *_a, **_kw: True,
    )
    monkeypatch.setattr(
        "annolid.image_editing.backend.create_backend", _fake_create_backend
    )

    # 1. Text-to-image with multi-image output.
    out_t2i = tmp_path / "t2i.png"
    rc = annolid_run(
        [
            "predict",
            "image-edit",
            "--variant",
            "mobile",
            "--prompt",
            "a corgi astronaut",
            "--width",
            "64",
            "--height",
            "48",
            "--steps",
            "4",
            "--seed",
            "11",
            "--num-images",
            "2",
            "--output",
            str(out_t2i),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["backend"] == "dreamlite2"
    assert summary["mode"] == "text_to_image"
    assert len(summary["outputs"]) == 2
    for path_str in summary["outputs"]:
        p = Path(path_str)
        assert p.exists()
        with Image.open(p) as im:
            assert im.size == (64, 48)
    assert recorded_backends[-1]["variant"] == "mobile"
    assert recorded_requests[-1].seed == 11

    # 2. Mask inpainting auto-infers mode='inpaint' and passes mask/dilation/feather.
    init_path = tmp_path / "frame.png"
    mask_path = tmp_path / "mask.png"
    out_inpaint = tmp_path / "inpainted.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(init_path)
    Image.new("L", (64, 64), 255).save(mask_path)

    rc_inpaint = annolid_run(
        [
            "predict",
            "image-edit",
            "--variant",
            "base",
            "--init-img",
            str(init_path),
            "--mask",
            str(mask_path),
            "--prompt",
            "remove object cleanly",
            "--mask-dilate",
            "2",
            "--mask-feather",
            "3",
            "--text-guidance-scale",
            "4.5",
            "--image-guidance-scale",
            "1.8",
            "--output",
            str(out_inpaint),
        ]
    )
    assert rc_inpaint == 0
    inpaint_summary = json.loads(capsys.readouterr().out)
    assert inpaint_summary["mode"] == "inpaint"
    assert out_inpaint.exists()
    assert recorded_backends[-1]["variant"] == "base"
    assert recorded_requests[-1].mask_dilate == 2
    assert recorded_requests[-1].mask_feather == 3
    assert recorded_requests[-1].text_guidance_scale == 4.5
    assert recorded_requests[-1].image_guidance_scale == 1.8
    assert recorded_requests[-1].preserve_unmasked is True

    # 3. Deprecated --list-backends, --backend auto, and --strength shims work cleanly.
    rc_list_be = annolid_run(["predict", "image-edit", "--list-backends"])
    assert rc_list_be == 0
    list_be_cap = capsys.readouterr()
    assert json.loads(list_be_cap.out)["backends"] == ["dreamlite2"]
    assert "deprecated" in list_be_cap.err.lower()

    out_compat = tmp_path / "compat.png"
    rc_compat = annolid_run(
        [
            "predict",
            "image-edit",
            "--backend",
            "auto",
            "--strength",
            "0.75",
            "--prompt",
            "test compat",
            "--width",
            "32",
            "--height",
            "32",
            "--output",
            str(out_compat),
        ]
    )
    assert rc_compat == 0
    compat_cap = capsys.readouterr()
    assert "deprecated" in compat_cap.err.lower()
    assert out_compat.exists()

    # Removed legacy backend gives an actionable migration error.
    rc_removed = annolid_run(
        ["predict", "image-edit", "--backend", "sdcpp", "--prompt", "hi"]
    )
    assert rc_removed == 2
    assert "replaced by ByteDance/DreamLite2" in capsys.readouterr().err

    # 4. Missing --prompt exits cleanly with code 2.
    rc_missing = annolid_run(["predict", "image-edit"])
    assert rc_missing == 2


def test_annolid_run_image_edit_checks_onnx_and_pytorch_capabilities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checked: list[str] = []

    def _record_capability(cap_name: str, **_kw: Any) -> bool:
        checked.append(cap_name)
        return True

    class _StubBackend:
        name = "dreamlite2"

        def run(self, request: ImageEditRequest) -> ImageEditResult:
            return ImageEditResult(
                images=[Image.new("RGB", (32, 32), (10, 20, 30))],
                meta={
                    "backend": "dreamlite2",
                    "variant": "mobile",
                    "mode": request.mode,
                },
            )

    monkeypatch.setattr(
        "annolid.infrastructure.capabilities.ensure_capability",
        _record_capability,
    )
    monkeypatch.setattr(
        "annolid.image_editing.backend.create_backend",
        lambda **_kw: _StubBackend(),
    )
    monkeypatch.setattr(
        "annolid.image_editing.backend.resolve_dreamlite2_onnx_source",
        lambda *_a, **_kw: None,
    )

    # Explicit --runtime onnx routes to image_editing_onnx capability
    out_onnx = tmp_path / "onnx.png"
    assert (
        annolid_run(
            [
                "predict",
                "image-edit",
                "--runtime",
                "onnx",
                "--prompt",
                "a blue sphere",
                "--output",
                str(out_onnx),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert checked[-1] == "image_editing_onnx"

    # Auto mode without onnxruntime falls back to PyTorch image_editing capability check
    monkeypatch.setattr(
        "annolid.image_editing.backend._is_onnx_runtime_importable",
        lambda: False,
    )
    out_pt = tmp_path / "pt.png"
    assert (
        annolid_run(
            [
                "predict",
                "image-edit",
                "--runtime",
                "auto",
                "--variant",
                "mobile",
                "--prompt",
                "a red cube",
                "--output",
                str(out_pt),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert checked[-1] == "image_editing"
